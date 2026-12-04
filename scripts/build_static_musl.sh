#!/usr/bin/env bash
# Build and strip fully static Linux musl release binaries for `hep-combine`,
# emit SHA-256 checksums, and report unstripped/stripped binary sizes.
#
# Uses the toolchain's built-in `rust-lld` (`RUSTFLAGS="-C linker=rust-lld"`)
# and `rust-objcopy --strip-all` — zero C cross-toolchain, Docker, or network
# access required (proven offline in research/review/06_EXTERNAL_META_REVIEW.md §7.6
# and research/review/06_external_repro/findings/b6adopt.md §2).
#
# Prerequisites (one-time per host):
#   rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
#
# Examples:
#   ./scripts/build_static_musl.sh
#   ./scripts/build_static_musl.sh --targets x86_64-unknown-linux-musl --variants default
#   ./scripts/build_static_musl.sh --out-dir dist/v1.1.0 --jobs 8
#   ./scripts/build_static_musl.sh --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGETS_CSV="x86_64-unknown-linux-musl,aarch64-unknown-linux-musl"
VARIANTS_CSV="default,no-default-features"
OUT_DIR="${REPO_ROOT}/dist/musl"
TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target-musl}"
JOBS="4"
OFFLINE_FLAG="--offline"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/build_static_musl.sh [options]

Build and strip fully static Linux musl binaries of `hep-combine` using the
Rust toolchain's self-contained `rust-lld` linker (no C cross-compiler needed).

Options:
  --targets CSV     Comma-separated musl targets
                    (default: x86_64-unknown-linux-musl,aarch64-unknown-linux-musl)
  --variants CSV    Comma-separated feature variants: default, no-default-features
                    (default: default,no-default-features)
  --out-dir DIR     Output directory for stripped artifacts and SHA256SUMS.txt
                    (default: dist/musl)
  --target-dir DIR  Cargo target directory (default: $CARGO_TARGET_DIR or target-musl)
  --jobs N          Parallel Cargo build jobs (default: 4)
  --online          Allow Cargo network access (default is --offline)
  --dry-run         Print resolved commands and exit without building
  -h, --help        Show this help message

Expected stripped sizes (reference from Rust 1.91 release build):
  x86_64-unknown-linux-musl  (default / plots):       ~15.4 MB (static-pie ELF)
  x86_64-unknown-linux-musl  (no-default-features):   ~10.8 MB (static-pie ELF)
  aarch64-unknown-linux-musl (default / plots):       ~12.1 MB (static ELF)
  aarch64-unknown-linux-musl (no-default-features):    ~8.3 MB (static ELF)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --targets)
            TARGETS_CSV="${2:?--targets requires a comma-separated value}"
            shift 2
            ;;
        --variants)
            VARIANTS_CSV="${2:?--variants requires a comma-separated value}"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="${2:?--out-dir requires a directory}"
            shift 2
            ;;
        --target-dir)
            TARGET_DIR="${2:?--target-dir requires a directory}"
            shift 2
            ;;
        --jobs)
            JOBS="${2:?--jobs requires an integer}"
            shift 2
            ;;
        --online)
            OFFLINE_FLAG=""
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

die() {
    echo "error: $*" >&2
    exit 1
}

file_size_bytes() {
    local path="$1"
    if stat -f%z "$path" >/dev/null 2>&1; then
        stat -f%z "$path"
    else
        stat -c%s "$path"
    fi
}

format_mib() {
    local bytes="$1"
    awk -v b="$bytes" 'BEGIN { printf "%.2f MiB (%d B)", b / 1048576.0, b }'
}

sha256_file() {
    local path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$path" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$path" | awk '{print $1}'
    else
        die "neither sha256sum nor shasum found in PATH"
    fi
}

command -v cargo >/dev/null 2>&1 || die "cargo not found in PATH"
command -v rustc >/dev/null 2>&1 || die "rustc not found in PATH"

RUST_SYSROOT="$(rustc --print sysroot)"
RUST_HOST="$(rustc -vV | awk '/^host:/{print $2}')"
RUST_BIN_DIR="${RUST_SYSROOT}/lib/rustlib/${RUST_HOST}/bin"
RUST_VERSION="$(rustc --version)"
CRATE_VERSION="$(awk -F'"' '/^version[[:space:]]*=/{print $2; exit}' "${REPO_ROOT}/Cargo.toml")"

# Resolve rust-objcopy / llvm-strip / fallback to -C strip=symbols
STRIP_TOOL=""
if [[ -x "${RUST_BIN_DIR}/rust-objcopy" ]]; then
    STRIP_TOOL="${RUST_BIN_DIR}/rust-objcopy"
elif command -v rust-objcopy >/dev/null 2>&1; then
    STRIP_TOOL="$(command -v rust-objcopy)"
elif command -v llvm-objcopy >/dev/null 2>&1; then
    STRIP_TOOL="$(command -v llvm-objcopy)"
fi

if [[ ! -x "${RUST_BIN_DIR}/rust-lld" ]] && ! command -v rust-lld >/dev/null 2>&1; then
    die "rust-lld not found in ${RUST_BIN_DIR} or PATH (install Rust >= 1.91)"
fi

IFS=',' read -r -a TARGETS <<< "${TARGETS_CSV}"
IFS=',' read -r -a VARIANTS <<< "${VARIANTS_CSV}"

# Validate targets and variants
for t in "${TARGETS[@]}"; do
    case "$t" in
        x86_64-unknown-linux-musl|aarch64-unknown-linux-musl) ;;
        *) die "unsupported musl target '$t' (expected x86_64-unknown-linux-musl or aarch64-unknown-linux-musl)" ;;
    esac
done
for v in "${VARIANTS[@]}"; do
    case "$v" in
        default|no-default-features) ;;
        *) die "unsupported variant '$v' (expected default or no-default-features)" ;;
    esac
done

# Check installed rustup targets unless --dry-run
if [[ "${DRY_RUN}" -eq 0 ]] && command -v rustup >/dev/null 2>&1; then
    INSTALLED_TARGETS="$(rustup target list --installed)"
    MISSING_TARGETS=()
    for t in "${TARGETS[@]}"; do
        if ! grep -qx "$t" <<< "${INSTALLED_TARGETS}"; then
            MISSING_TARGETS+=("$t")
        fi
    done
    if [[ ${#MISSING_TARGETS[@]} -gt 0 ]]; then
        die "missing rustup target(s): ${MISSING_TARGETS[*]}. Install with: rustup target add ${MISSING_TARGETS[*]}"
    fi
fi

echo "=== hep-combine static Linux musl release packaging ==="
echo "  Crate version : v${CRATE_VERSION}"
echo "  Toolchain     : ${RUST_VERSION} (host ${RUST_HOST})"
echo "  Linker        : rust-lld (-C linker=rust-lld)"
echo "  Stripper      : ${STRIP_TOOL:-rustc -C strip=symbols}"
echo "  Target dir    : ${TARGET_DIR}"
echo "  Output dir    : ${OUT_DIR}"
echo "  Targets       : ${TARGETS[*]}"
echo "  Variants      : ${VARIANTS[*]}"
echo "  Offline mode  : ${OFFLINE_FLAG:-disabled (--online)}"

if [[ "${DRY_RUN}" -eq 0 ]]; then
    mkdir -p "${OUT_DIR}"
    CHECKSUM_FILE="${OUT_DIR}/SHA256SUMS.txt"
    : > "${CHECKSUM_FILE}"
fi

SUMMARY_ROWS=()

for target in "${TARGETS[@]}"; do
    for variant in "${VARIANTS[@]}"; do
        suffix=""
        feature_args=()
        if [[ "${variant}" == "no-default-features" ]]; then
            suffix="-noplots"
            feature_args=(--no-default-features)
        fi

        artifact_name="hep-combine-v${CRATE_VERSION}-${target}${suffix}"
        artifact_path="${OUT_DIR}/${artifact_name}"
        built_bin="${TARGET_DIR}/${target}/release/hep-combine"

        rustflags="-C linker=rust-lld"
        if [[ -z "${STRIP_TOOL}" ]]; then
            rustflags="${rustflags} -C strip=symbols"
        fi

        cmd=(
            cargo build --release
        )
        if [[ -n "${OFFLINE_FLAG}" ]]; then
            cmd+=("${OFFLINE_FLAG}")
        fi
        cmd+=(
            -j "${JOBS}"
            --target "${target}"
            --bin hep-combine
        )
        if [[ ${#feature_args[@]} -gt 0 ]]; then
            cmd+=("${feature_args[@]}")
        fi

        echo ""
        echo "--- Building ${artifact_name} (${variant}) ---"
        echo "  CARGO_TARGET_DIR=\"${TARGET_DIR}\" RUSTFLAGS=\"${rustflags}\" ${cmd[*]}"

        if [[ "${DRY_RUN}" -eq 1 ]]; then
            if [[ -n "${STRIP_TOOL}" ]]; then
                echo "  \"${STRIP_TOOL}\" --strip-all \"${built_bin}\" \"${artifact_path}\""
            else
                echo "  cp \"${built_bin}\" \"${artifact_path}\""
            fi
            continue
        fi

        (
            cd "${REPO_ROOT}"
            CARGO_TARGET_DIR="${TARGET_DIR}" \
            RUSTFLAGS="${rustflags}" \
            "${cmd[@]}"
        )

        [[ -f "${built_bin}" ]] || die "expected binary not found at ${built_bin}"
        raw_bytes="$(file_size_bytes "${built_bin}")"

        if [[ -n "${STRIP_TOOL}" ]]; then
            "${STRIP_TOOL}" --strip-all "${built_bin}" "${artifact_path}"
        else
            cp "${built_bin}" "${artifact_path}"
        fi
        chmod +x "${artifact_path}"

        stripped_bytes="$(file_size_bytes "${artifact_path}")"
        digest="$(sha256_file "${artifact_path}")"
        printf "%s  %s\n" "${digest}" "${artifact_name}" >> "${CHECKSUM_FILE}"

        file_desc="unknown"
        if command -v file >/dev/null 2>&1; then
            file_desc="$(file -b "${artifact_path}")"
        fi

        echo "  Built    : $(format_mib "${raw_bytes}")"
        echo "  Stripped : $(format_mib "${stripped_bytes}")"
        echo "  SHA-256  : ${digest}"
        echo "  ELF info : ${file_desc}"

        SUMMARY_ROWS+=("$(printf "%-48s | %-18s | %-18s | %s" \
            "${artifact_name}" \
            "$(format_mib "${raw_bytes}")" \
            "$(format_mib "${stripped_bytes}")" \
            "${digest:0:16}...")")
    done
done

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo ""
    echo "Dry run complete (no binaries built)."
    exit 0
fi

echo ""
echo "=== Release Artifact Summary ==="
printf "%-48s | %-18s | %-18s | %s\n" "Artifact" "Unstripped" "Stripped" "SHA-256 (prefix)"
printf "%s\n" "-------------------------------------------------+--------------------+--------------------+-------------------"
for row in "${SUMMARY_ROWS[@]}"; do
    echo "${row}"
done
echo ""
echo "Checksums written to: ${CHECKSUM_FILE}"
echo "Verify with: (cd \"${OUT_DIR}\" && sha256sum -c SHA256SUMS.txt)"
