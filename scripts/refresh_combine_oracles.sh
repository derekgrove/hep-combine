#!/usr/bin/env bash
# Regenerate `tests/vectors/combine_oracle_manifest.json` against the local
# CMS Combine Docker oracle container (`cascades-combine`).
#
# Records full provenance (Combine version, CMSSW release, ROOT version,
# container image name & SHA-256 digest, container OS, exact datacard/workspace
# paths, and exact Combine CLI commands) for every golden oracle tier:
#   - Core counting & shape cards (AsymptoticLimits, Significance, MultiDimFit, FitDiagnostics)
#   - Pinned zero-count Barlow-Beeston-lite cards (`stat01`, `stat01c`, REV-STAT-01)
#   - Single-bin BB-lite post-fit bands (`bb.txt`, REV-STAT-02)
#   - Masked-channel FitDiagnostics (`p0diag_inputs/c`, EXT-13)
#   - Narrow-peak unbinned Asimov cards (`H1`, `N1`, `N4`, `C1`, `C3`, EXT-03/04)
#   - HybridNew toy/asymptotic comparison (`count.txt`, REV-STAT-05)
#   - multiSignalModel 2-POI physics model (`count2poi.txt`, REV-PHYS-02 / REV-ARCH-01)
#   - RooMultiPdf discrete profiling (`t2w_parametric_ws.root`, EXT-01/02)
#
# Always cleans up its temporary scratch directory inside the container on exit.
#
# Usage:
#   ./scripts/refresh_combine_oracles.sh
#   ./scripts/refresh_combine_oracles.sh --dry-run
#   ./scripts/refresh_combine_oracles.sh --container cascades-combine --out tests/vectors/combine_oracle_manifest.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONTAINER="${CONTAINER:-cascades-combine}"
CMSSW_SRC="${CMSSW_SRC:-/cmssw/CMSSW_14_1_0_pre4/src}"
OUT_FILE="${REPO_ROOT}/tests/vectors/combine_oracle_manifest.json"
DRY_RUN=0
ONLY_IDS=""

usage() {
    cat <<'EOF'
Usage: scripts/refresh_combine_oracles.sh [options]

Regenerate the committed CMS Combine golden-vector oracle manifest using the
local Combine Docker container (`cascades-combine`).

Options:
  --container NAME   Docker container name (default: cascades-combine)
  --cmssw-src DIR    CMSSW src directory inside container
                     (default: /cmssw/CMSSW_14_1_0_pre4/src)
  --out FILE         Manifest output JSON path
                     (default: tests/vectors/combine_oracle_manifest.json)
  --only CSV         Optional comma-separated subset of oracle IDs to run
                     (updates matching entries in-place when OUT already exists)
  --dry-run          Print container provenance and planned commands, then exit
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --container)
            CONTAINER="${2:?--container requires a value}"
            shift 2
            ;;
        --cmssw-src)
            CMSSW_SRC="${2:?--cmssw-src requires a value}"
            shift 2
            ;;
        --out)
            OUT_FILE="${2:?--out requires a path}"
            shift 2
            ;;
        --only)
            ONLY_IDS="${2:?--only requires a comma-separated list of IDs}"
            shift 2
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

command -v docker >/dev/null 2>&1 || die "docker not found in PATH"
command -v python3 >/dev/null 2>&1 || die "python3 not found in PATH"

CONTAINER_WORK="/tmp/combine_oracle_refresh_$$"
HOST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/combine_oracle_host_XXXXXX")"

cleanup() {
    rm -rf "${HOST_TMP}" >/dev/null 2>&1 || true
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        docker exec "${CONTAINER}" rm -rf "${CONTAINER_WORK}" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

# Verify container is running and capture Docker image provenance
CONTAINER_RUNNING="$(docker inspect -f '{{.State.Running}}' "${CONTAINER}" 2>/dev/null || echo "false")"
[[ "${CONTAINER_RUNNING}" == "true" ]] || die "container '${CONTAINER}' is not running (start it first)"

CONTAINER_IMAGE="$(docker inspect -f '{{.Config.Image}}' "${CONTAINER}")"
CONTAINER_IMAGE_ID="$(docker inspect -f '{{.Image}}' "${CONTAINER}")"

ALL_ORACLE_IDS=(
    core_count core_counting_gmn_lnu core_shape_plain core_shape_auto
    pinned_bb_stat01 pinned_bb_stat01c postfit_bb_rev_stat_02
    masked_sr_fit_diagnostics_ext13
    asimov_narrow_H1 asimov_narrow_N1 asimov_narrow_N4 asimov_narrow_C1 asimov_narrow_C3
    hybrid_new_count multi_signal_model_2poi discrete_multipdf_t2w
)

if [[ -n "${ONLY_IDS}" ]]; then
    IFS=',' read -r -a _req_ids <<< "${ONLY_IDS}"
    for _rid in "${_req_ids[@]}"; do
        [[ -n "${_rid}" ]] || die "empty oracle ID in --only '${ONLY_IDS}'"
        _found=0
        for _known in "${ALL_ORACLE_IDS[@]}"; do
            if [[ "${_rid}" == "${_known}" ]]; then
                _found=1
                break
            fi
        done
        [[ "${_found}" -eq 1 ]] || die "unknown oracle ID '${_rid}' in --only (known: ${ALL_ORACLE_IDS[*]})"
    done
fi

should_run() {
    local id="$1"
    if [[ -z "${ONLY_IDS}" ]]; then
        return 0
    fi
    [[ ",${ONLY_IDS}," == *",${id},"* ]]
}

# Helper to execute a shell snippet inside CMSSW runtime in the container
cmb_exec() {
    local subdir="$1"
    local cmd="$2"
    docker exec -i "${CONTAINER}" bash -c "
set -euo pipefail
mkdir -p '${CONTAINER_WORK}/${subdir}'
cd '${CMSSW_SRC}'
source /cvmfs/cms.cern.ch/cmsset_default.sh >/dev/null 2>&1
eval \$(scramv1 runtime -sh)
cd '${CONTAINER_WORK}/${subdir}'
ulimit -s unlimited 2>/dev/null || true
${cmd}
"
}

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "=== refresh_combine_oracles.sh (dry-run) ==="
    echo "  Container : ${CONTAINER}"
    echo "  Image     : ${CONTAINER_IMAGE}"
    echo "  Image ID  : ${CONTAINER_IMAGE_ID}"
    echo "  CMSSW src : ${CMSSW_SRC}"
    echo "  Output    : ${OUT_FILE}"
    echo "  Filter    : ${ONLY_IDS:-<all 16 oracles>}"
    echo "  Oracles   :"
    for id in "${ALL_ORACLE_IDS[@]}"; do
        if should_run "${id}"; then
            echo "    - ${id}"
        fi
    done
    exit 0
fi

# Capture live software provenance from the container.
# Never fall back to a hard-coded Combine version: if `combine --help` does not emit
# a genuine CMS Combine `<<< vX.Y.Z >>>` banner (for example, if `combine` points to
# `hep-combine` or is missing), fail loudly instead of fabricating provenance.
PROV_OUT="$(cmb_exec "prov" '
echo "CMSSW_RELEASE=${CMSSW_VERSION:-}"
echo "ROOT_VERSION=$(root-config --version)"
echo "CONTAINER_OS=$(cat /etc/redhat-release 2>/dev/null || uname -a)"
HELP_OUT="$(combine --help 2>&1 || true)"
COMBINE_BANNER="$(printf "%s\n" "${HELP_OUT}" | grep -m1 "<<< v" || true)"
echo "COMBINE_BANNER=${COMBINE_BANNER}"
')"

CMSSW_RELEASE="$(awk -F= '/^CMSSW_RELEASE=/{sub(/^[^=]*=/, ""); print; exit}' <<< "${PROV_OUT}")"
ROOT_VERSION="$(awk -F= '/^ROOT_VERSION=/{sub(/^[^=]*=/, ""); print; exit}' <<< "${PROV_OUT}")"
CONTAINER_OS="$(awk -F= '/^CONTAINER_OS=/{sub(/^[^=]*=/, ""); print; exit}' <<< "${PROV_OUT}")"
COMBINE_BANNER="$(awk -F= '/^COMBINE_BANNER=/{sub(/^[^=]*=/, ""); print; exit}' <<< "${PROV_OUT}")"
COMBINE_VERSION="$(sed -n 's/.*<<< \(v[0-9.a-zA-Z_-]*\) >>>.*/\1/p' <<< "${COMBINE_BANNER}" | head -n1)"
[[ -n "${COMBINE_VERSION}" ]] || die "failed to parse CMS Combine version banner ('<<< v... >>>') from 'combine --help' inside container '${CONTAINER}' (got: '${COMBINE_BANNER}'). Refusing to fabricate provenance."
[[ -n "${CMSSW_RELEASE}" ]] || die "failed to determine CMSSW_VERSION inside container '${CONTAINER}'"
[[ -n "${ROOT_VERSION}" ]] || die "failed to determine ROOT version inside container '${CONTAINER}'"
[[ -n "${CONTAINER_OS}" ]] || die "failed to determine container OS inside container '${CONTAINER}'"
GENERATED_UTC="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

echo "=== Refreshing Combine golden oracles ==="
echo "  Combine   : ${COMBINE_VERSION} (${CMSSW_RELEASE}, ROOT ${ROOT_VERSION})"
echo "  Container : ${CONTAINER} (${CONTAINER_IMAGE}, ${CONTAINER_IMAGE_ID})"
echo "  Scratch   : ${CONTAINER_WORK} (auto-cleaned on exit)"

copy_in() {
    local rel_src="$1"
    local dst_subdir="$2"
    local dst_name="${3:-$(basename "${rel_src}")}"
    docker exec "${CONTAINER}" mkdir -p "${CONTAINER_WORK}/${dst_subdir}"
    docker cp "${REPO_ROOT}/${rel_src}" "${CONTAINER}:${CONTAINER_WORK}/${dst_subdir}/${dst_name}" >/dev/null
}

LOG_DIR="${HOST_TMP}/logs"
mkdir -p "${LOG_DIR}"

run_and_log() {
    local name="$1"
    local subdir="$2"
    local cmd="$3"
    echo "  -> running ${name}..."
    cmb_exec "${subdir}" "${cmd}" > "${LOG_DIR}/${name}.log" 2>&1
}

# 1. core_count
if should_run "core_count"; then
    copy_in "research/review/06_external_repro/live/inputs/count.txt" "core_count"
    run_and_log "core_count" "core_count" '
echo "## ASYMPTOTIC"
combine -M AsymptoticLimits count.txt -m 125 -n .count_lim
echo "## SIGNIFICANCE"
combine -M Significance count.txt -m 125 -n .count_sig
echo "## MULTIDIM"
combine -M MultiDimFit count.txt --algo singles --rMin -2 --rMax 10 -m 125 -n .count_mdf
echo "## FITDIAG"
combine -M FitDiagnostics count.txt --forceRecreateNLL --rMin -2 --rMax 10 -m 125 -n .count_fd
'
fi

# 2. core_counting_gmn_lnu
if should_run "core_counting_gmn_lnu"; then
    copy_in "tests/vectors/inputs/counting.txt" "core_counting"
    run_and_log "core_counting_gmn_lnu" "core_counting" '
echo "## ASYMPTOTIC"
combine -M AsymptoticLimits counting.txt -m 120 -n .counting_lim
echo "## SIGNIFICANCE"
combine -M Significance counting.txt -m 120 -n .counting_sig
echo "## MULTIDIM"
combine -M MultiDimFit counting.txt --algo singles --rMin -5 --rMax 10 -m 120 -n .counting_mdf
'
fi

# 3. core_shape_plain
if should_run "core_shape_plain"; then
    copy_in "tests/vectors/inputs/shape_plain.txt" "core_shape_plain"
    copy_in "tests/vectors/inputs/shapes.root" "core_shape_plain"
    run_and_log "core_shape_plain" "core_shape_plain" '
echo "## ASYMPTOTIC"
combine -M AsymptoticLimits shape_plain.txt -m 120 -n .sp_lim
echo "## SIGNIFICANCE"
combine -M Significance shape_plain.txt -m 120 -n .sp_sig
echo "## MULTIDIM"
combine -M MultiDimFit shape_plain.txt --algo singles --rMin -5 --rMax 10 -m 120 -n .sp_mdf
echo "## FITDIAG"
combine -M FitDiagnostics shape_plain.txt --rMin -5 --rMax 10 -m 120 -n .sp_fd
'
fi

# 4. core_shape_auto
if should_run "core_shape_auto"; then
    copy_in "tests/vectors/inputs/shape_auto.txt" "core_shape_auto"
    copy_in "tests/vectors/inputs/shapes.root" "core_shape_auto"
    run_and_log "core_shape_auto" "core_shape_auto" '
echo "## ASYMPTOTIC"
combine -M AsymptoticLimits shape_auto.txt -m 120 -n .shape_auto_lim
echo "## SIGNIFICANCE"
combine -M Significance shape_auto.txt -m 120 -n .shape_auto_sig
echo "## MULTIDIM"
combine -M MultiDimFit shape_auto.txt --algo singles --rMin -5 --rMax 10 -m 120 -n .shape_auto_mdf
echo "## FITDIAG"
combine -M FitDiagnostics shape_auto.txt --rMin -5 --rMax 10 -m 120 -n .shape_auto_fd
'
fi

# 5. pinned_bb_stat01
if should_run "pinned_bb_stat01"; then
    copy_in "research/review/06_external_repro/live/inputs/stat01/card.txt" "stat01"
    copy_in "research/review/06_external_repro/live/inputs/stat01/shapes.root" "stat01"
    run_and_log "pinned_bb_stat01" "stat01" '
echo "## MULTIDIM"
combine -M MultiDimFit card.txt --algo singles -m 125 -n .single --rMin -2 --rMax 2
echo "## ASYMPTOTIC"
combine -M AsymptoticLimits card.txt -m 125 -n .lim
echo "## SIGNIFICANCE"
combine -M Significance card.txt -m 125 -n .sig
'
fi

# 6. pinned_bb_stat01c
if should_run "pinned_bb_stat01c"; then
    copy_in "research/review/06_external_repro/live/inputs/stat01c/card.txt" "stat01c"
    copy_in "research/review/06_external_repro/live/inputs/stat01c/shapes.root" "stat01c"
    run_and_log "pinned_bb_stat01c" "stat01c" '
echo "## MULTIDIM"
combine -M MultiDimFit card.txt --algo singles -m 125 -n .single --rMin 0 --rMax 20
echo "## ASYMPTOTIC"
combine -M AsymptoticLimits card.txt -m 125 -n .lim
echo "## SIGNIFICANCE"
combine -M Significance card.txt -m 125 -n .sig
'
fi

# 7. postfit_bb_rev_stat_02
if should_run "postfit_bb_rev_stat_02"; then
    copy_in "research/review/06_external_repro/p0diag_inputs/a/bb.txt" "p0diag_a"
    copy_in "research/review/06_external_repro/p0diag_inputs/a/shapes.root" "p0diag_a"
    run_and_log "postfit_bb_rev_stat_02" "p0diag_a" '
combine -M FitDiagnostics bb.txt --saveShapes --saveWithUncertainties --numToysForShapes 2000 -m 125 -n .bb_fd
python3 - <<PY
import ROOT
f = ROOT.TFile.Open("fitDiagnostics.bb_fd.root")
for d in ["shapes_prefit", "shapes_fit_b"]:
    h = f.Get(d + "/ch/total_background")
    print(f"FD_YIELD {d} ch {h.GetBinContent(1):.6f} {h.GetBinError(1):.6f}")
PY
'
fi

# 8. masked_sr_fit_diagnostics_ext13
if should_run "masked_sr_fit_diagnostics_ext13"; then
    copy_in "research/review/06_external_repro/p0diag_inputs/c/card.txt" "p0diag_c"
    copy_in "research/review/06_external_repro/p0diag_inputs/c/shapes_sr61_37.root" "p0diag_c"
    copy_in "research/review/06_external_repro/p0diag_inputs/c/shapes_sr347_263.root" "p0diag_c"
    run_and_log "masked_sr_fit_diagnostics_ext13" "p0diag_c" '
for tag in sr61_37 sr347_263; do
    cp "shapes_${tag}.root" shapes.root
    text2workspace.py card.txt --channel-masks -o "ws_${tag}.root" >/dev/null
    combine -M FitDiagnostics "ws_${tag}.root" --setParameters mask_SR=1 --saveShapes --saveWithUncertainties --numToysForShapes 2000 -m 125 -n ".${tag}" >/dev/null
    python3 - "${tag}" <<PY
import sys, ROOT
tag = sys.argv[1]
f = ROOT.TFile.Open(f"fitDiagnostics.{tag}.root")
for ch in ["CR", "SR"]:
    h = f.Get(f"shapes_fit_b/{ch}/total_background")
    vals = [f"{h.GetBinContent(i):.6f}" for i in range(1, h.GetNbinsX() + 1)]
    errs = [f"{h.GetBinError(i):.6f}" for i in range(1, h.GetNbinsX() + 1)]
    print(f"MASK_FD {tag} {ch} vals={','.join(vals)} errs={','.join(errs)}")
PY
done
'
fi

# 9-13. Narrow-peak unbinned Asimov cards (H1, N1, N4, C1, C3)
for tag in H1 N1 N4 C1 C3; do
    if should_run "asimov_narrow_${tag}"; then
        copy_in "research/review/06_external_repro/live/inputs/asimov/card_${tag}.txt" "asimov_${tag}"
        copy_in "research/review/06_external_repro/live/inputs/asimov/ws_${tag}.root" "asimov_${tag}"
        run_and_log "asimov_narrow_${tag}" "asimov_${tag}" "
echo '## ASYMPTOTIC'
combine -M AsymptoticLimits card_${tag}.txt --run blind -m 125 -n .${tag}
"
    fi
done

# 14. hybrid_new_count
if should_run "hybrid_new_count"; then
    copy_in "research/review/06_external_repro/live/inputs/count.txt" "hybrid_new"
    run_and_log "hybrid_new_count" "hybrid_new" '
echo "## HN_SINGLE_POINT"
combine -M HybridNew count.txt --LHCmode LHC-limits --singlePoint 4.5682 -T 1000 -s 123456 -m 125 -n .hn_sp
echo "## HN_OBS_LIMIT"
combine -M HybridNew count.txt --LHCmode LHC-limits -T 400 --rAbsAcc 0.05 --rRelAcc 0.02 -s 123456 -m 125 -n .hn_obs
'
fi

# 15. multi_signal_model_2poi
if should_run "multi_signal_model_2poi"; then
    copy_in "research/review/06_external_repro/p0diag_inputs/b/count2poi.txt" "multisig"
    run_and_log "multi_signal_model_2poi" "multisig" '
text2workspace.py count2poi.txt \
    -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel \
    --PO "map=.*/sigA:r_A[1,-5,10]" \
    --PO "map=.*/sigB:r_B[1,-5,10]" \
    -o ws_2poi.root >/dev/null
echo "## MULTIDIM"
combine -M MultiDimFit ws_2poi.root --algo singles --redefineSignalPOIs r_A,r_B --floatOtherPOIs 1 -m 125 -n .2poi_mdf
'
fi

# 16. discrete_multipdf_t2w
if should_run "discrete_multipdf_t2w"; then
    copy_in "tests/vectors/wave3/t2w_parametric_ws.root" "multipdf"
    run_and_log "discrete_multipdf_t2w" "multipdf" '
echo "## MULTIDIM"
combine -M MultiDimFit t2w_parametric_ws.root --algo singles --cminDefaultMinimizerStrategy 0 -m 125 -n .mpdf_mdf
echo "## FITDIAG"
combine -M FitDiagnostics t2w_parametric_ws.root --cminDefaultMinimizerStrategy 0 -m 125 -n .mpdf_fd
echo "## SIGNIFICANCE"
combine -M Significance t2w_parametric_ws.root -m 125 -n .mpdf_sig
echo "## ASYMPTOTIC"
combine -M AsymptoticLimits t2w_parametric_ws.root -m 125 -n .mpdf_lim
'
fi

# Parse logs and write updated manifest atomically.
# Fails loudly if any expected numeric field cannot be parsed (never keeps stale values silently).
python3 - \
    "${OUT_FILE}" "${LOG_DIR}" \
    "${COMBINE_VERSION}" "${CMSSW_RELEASE}" "${ROOT_VERSION}" \
    "${CONTAINER}" "${CONTAINER_IMAGE}" "${CONTAINER_IMAGE_ID}" \
    "${CONTAINER_OS}" "${GENERATED_UTC}" "${ONLY_IDS}" <<'PY'
import json, math, os, re, sys

(
    out_file, log_dir,
    combine_version, cmssw_release, root_version,
    container_name, container_image, container_image_id,
    container_os, generated_utc, only_ids_csv,
) = sys.argv[1:12]

if not os.path.exists(out_file):
    raise SystemExit(f"error: base manifest template not found at {out_file}")

with open(out_file, "r", encoding="utf-8") as fh:
    manifest = json.load(fh)

only_ids = {s.strip() for s in only_ids_csv.split(",") if s.strip()}
known_ids = {entry["id"] for entry in manifest.get("oracles", [])}
unknown_ids = sorted(only_ids - known_ids)
if unknown_ids:
    raise SystemExit(f"error: --only referenced unknown manifest oracle ID(s): {', '.join(unknown_ids)}")

def split_sections(text):
    sections = {}
    cur = "DEFAULT"
    sections[cur] = []
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            sections[cur] = []
        else:
            sections.setdefault(cur, []).append(line)
    return {k: "\n".join(v) for k, v in sections.items()}

def parse_finite(raw_num, ctx, errors):
    try:
        val = float(raw_num)
    except ValueError:
        errors.append(f"{ctx}: invalid float '{raw_num}'")
        return None
    if not math.isfinite(val):
        errors.append(f"{ctx}: non-finite float '{raw_num}'")
        return None
    return val

def parse_asymptotic(sec, oid, require_obs, errors):
    obs = None
    m = re.search(r"Observed Limit:\s*r\s*<\s*([0-9.eE+-]+)", sec)
    if m:
        obs = parse_finite(m.group(1), f"{oid}: asymptotic observed", errors)
    elif require_obs:
        errors.append(f"{oid}: failed to parse 'Observed Limit: r < ...' from ASYMPTOTIC output")

    exp = []
    for q in ["2.5%", "16.0%", "50.0%", "84.0%", "97.5%"]:
        mq = re.search(rf"Expected\s+{re.escape(q)}:\s*r\s*<\s*([0-9.eE+-]+)", sec)
        if not mq:
            errors.append(f"{oid}: failed to parse 'Expected {q}: r < ...' from ASYMPTOTIC output")
        else:
            val = parse_finite(mq.group(1), f"{oid}: asymptotic expected {q}", errors)
            if val is not None:
                exp.append(val)
    return obs, exp

def parse_sig(sec, oid, errors):
    m = re.search(r"Significance:\s*([0-9.eE+-]+)", sec)
    if not m:
        errors.append(f"{oid}: failed to parse 'Significance: ...' from SIGNIFICANCE output")
        return None
    return parse_finite(m.group(1), f"{oid}: significance z", errors)

def parse_multidim(sec, poi_names, oid, errors):
    out = []
    for pname in poi_names:
        m = re.search(
            rf"^\s*{re.escape(pname)}\s*:\s*([+-]?[0-9.eE+-]+)\s+([+-]?[0-9.eE+-]+)/([+-]?[0-9.eE+-]+)",
            sec, re.M,
        )
        if not m:
            errors.append(f"{oid}: failed to parse MultiDimFit singles line for POI '{pname}'")
            continue
        best = parse_finite(m.group(1), f"{oid}: MultiDimFit {pname} best_fit", errors)
        elo = parse_finite(m.group(2), f"{oid}: MultiDimFit {pname} err_lo", errors)
        ehi = parse_finite(m.group(3), f"{oid}: MultiDimFit {pname} err_hi", errors)
        if best is not None and elo is not None and ehi is not None:
            out.append({
                "name": pname,
                "best_fit": best,
                "err_lo": elo,
                "err_hi": ehi,
            })
    return out

def parse_fitdiag(sec, oid, errors):
    m = re.search(
        r"Best fit r:\s*([+-]?[0-9.eE+-]+)\s+([+-]?[0-9.eE+-]+)/([+-]?[0-9.eE+-]+)",
        sec,
    )
    if not m:
        errors.append(f"{oid}: failed to parse 'Best fit r: ...' from FITDIAG output")
        return None
    best = parse_finite(m.group(1), f"{oid}: FitDiagnostics best_fit_r", errors)
    elo = parse_finite(m.group(2), f"{oid}: FitDiagnostics err_lo", errors)
    ehi = parse_finite(m.group(3), f"{oid}: FitDiagnostics err_hi", errors)
    if best is None or elo is None or ehi is None:
        return None
    return best, elo, ehi

errors = []
refreshed_ids = []
entry_prov = {
    "combine_version": combine_version,
    "cmssw_release": cmssw_release,
    "root_version": root_version,
    "container_image_id": container_image_id,
    "generated_utc": generated_utc,
}

for entry in manifest["oracles"]:
    oid = entry["id"]
    if only_ids and oid not in only_ids:
        continue
    log_path = os.path.join(log_dir, f"{oid}.log")
    if not os.path.exists(log_path):
        errors.append(f"{oid}: expected Combine log missing at {log_path}")
        continue
    with open(log_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    secs = split_sections(raw)
    ref = entry["reference"]
    before_errs = len(errors)

    if "asymptotic_limits" in ref:
        if "ASYMPTOTIC" not in secs:
            errors.append(f"{oid}: missing '## ASYMPTOTIC' section in Combine log")
        else:
            require_obs = ref["asymptotic_limits"].get("observed") is not None
            obs, exp = parse_asymptotic(secs["ASYMPTOTIC"], oid, require_obs, errors)
            if require_obs and obs is not None:
                ref["asymptotic_limits"]["observed"] = obs
            if len(exp) == 5:
                ref["asymptotic_limits"]["expected"] = exp

    if "significance" in ref:
        if "SIGNIFICANCE" not in secs:
            errors.append(f"{oid}: missing '## SIGNIFICANCE' section in Combine log")
        else:
            z = parse_sig(secs["SIGNIFICANCE"], oid, errors)
            if z is not None:
                ref["significance"]["z"] = z

    if "multidim_singles" in ref:
        if "MULTIDIM" not in secs:
            errors.append(f"{oid}: missing '## MULTIDIM' section in Combine log")
        else:
            pnames = [p["name"] for p in ref["multidim_singles"]["pois"]]
            parsed = parse_multidim(secs["MULTIDIM"], pnames, oid, errors)
            if len(parsed) == len(pnames):
                ref["multidim_singles"]["pois"] = parsed

    if "fit_diagnostics" in ref and "best_fit_r" in ref["fit_diagnostics"]:
        if "FITDIAG" not in secs:
            errors.append(f"{oid}: missing '## FITDIAG' section in Combine log")
        else:
            fd = parse_fitdiag(secs["FITDIAG"], oid, errors)
            if fd is not None:
                ref["fit_diagnostics"]["best_fit_r"] = fd[0]
                ref["fit_diagnostics"]["err_lo"] = fd[1]
                ref["fit_diagnostics"]["err_hi"] = fd[2]

    if oid == "postfit_bb_rev_stat_02":
        seen_dirs = set()
        for line in raw.splitlines():
            if line.startswith("FD_YIELD "):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{oid}: malformed FD_YIELD line: {line!r}")
                    continue
                _, dname, ch, val_s, err_s = parts
                val = parse_finite(val_s, f"{oid}: {dname}/{ch} val", errors)
                err = parse_finite(err_s, f"{oid}: {dname}/{ch} err", errors)
                if val is not None and err is not None:
                    seen_dirs.add((dname, ch))
                    ref["fit_diagnostics"][dname][ch] = {
                        "total_background": [round(val, 4)],
                        "total_background_err": [round(err, 4)],
                    }
        for req in [("shapes_prefit", "ch"), ("shapes_fit_b", "ch")]:
            if req not in seen_dirs:
                errors.append(f"{oid}: missing FD_YIELD output for {req[0]}/{req[1]}")

    if oid == "masked_sr_fit_diagnostics_ext13":
        seen_mask = set()
        sr_errs_seen = []
        for line in raw.splitlines():
            if line.startswith("MASK_FD "):
                parts = line.split()
                if len(parts) != 5 or not parts[3].startswith("vals=") or not parts[4].startswith("errs="):
                    errors.append(f"{oid}: malformed MASK_FD line: {line!r}")
                    continue
                tag, ch = parts[1], parts[2]
                vals_raw = parts[3].split("=", 1)[1].split(",")
                errs_raw = parts[4].split("=", 1)[1].split(",")
                vals = [parse_finite(x, f"{oid}: {tag}/{ch} val", errors) for x in vals_raw]
                errs = [parse_finite(x, f"{oid}: {tag}/{ch} err", errors) for x in errs_raw]
                if not vals or len(vals) != len(errs) or any(v is None for v in vals) or any(e is None for e in errs):
                    errors.append(f"{oid}: invalid numeric arrays in MASK_FD {tag}/{ch}")
                    continue
                vals_r = [round(v, 4) for v in vals]
                errs_r = [round(e, 4) for e in errs]
                seen_mask.add((tag, ch))
                if ch == "CR":
                    ref["fit_b_cr_total_background"] = vals_r
                    ref["fit_b_cr_total_background_err"] = errs_r
                elif ch == "SR":
                    ref["fit_b_sr_total_background"] = vals_r
                    ref["fit_b_sr_total_background_err"] = errs_r
                    sr_errs_seen.append(errs_r)
        for req in [("sr61_37", "CR"), ("sr61_37", "SR"), ("sr347_263", "CR"), ("sr347_263", "SR")]:
            if req not in seen_mask:
                errors.append(f"{oid}: missing MASK_FD output for {req[0]}/{req[1]}")
        if len(sr_errs_seen) == 2:
            ref["invariant_across_hidden_sr_data"] = (sr_errs_seen[0] == sr_errs_seen[1])

    if oid == "hybrid_new_count":
        if "HN_SINGLE_POINT" not in secs:
            errors.append(f"{oid}: missing '## HN_SINGLE_POINT' section in Combine log")
        else:
            m = re.search(r"CLs\s*=\s*([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)", secs["HN_SINGLE_POINT"])
            if not m:
                errors.append(f"{oid}: failed to parse 'CLs = ... +/- ...' from HN_SINGLE_POINT output")
            else:
                cls_v = parse_finite(m.group(1), f"{oid}: single_point_cls", errors)
                cls_e = parse_finite(m.group(2), f"{oid}: single_point_cls_err", errors)
                if cls_v is not None and cls_e is not None:
                    ref["hybrid_new"]["single_point_cls"] = cls_v
                    ref["hybrid_new"]["single_point_cls_err"] = cls_e
        if "HN_OBS_LIMIT" not in secs:
            errors.append(f"{oid}: missing '## HN_OBS_LIMIT' section in Combine log")
        else:
            m = re.search(r"Limit:\s*r\s*<\s*([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)", secs["HN_OBS_LIMIT"])
            if not m:
                errors.append(f"{oid}: failed to parse 'Limit: r < ... +/- ...' from HN_OBS_LIMIT output")
            else:
                lim_v = parse_finite(m.group(1), f"{oid}: observed_limit", errors)
                lim_e = parse_finite(m.group(2), f"{oid}: observed_limit_err", errors)
                if lim_v is not None and lim_e is not None:
                    ref["hybrid_new"]["observed_limit"] = lim_v
                    ref["hybrid_new"]["observed_limit_err"] = lim_e

    if len(errors) == before_errs:
        entry["provenance"] = dict(entry_prov)
        refreshed_ids.append(oid)

if errors:
    print("error: failed to parse one or more Combine oracle outputs; refusing to retain stale manifest values:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    raise SystemExit(1)

if not only_ids:
    manifest["provenance"].update({
        "combine_version": combine_version,
        "cmssw_release": cmssw_release,
        "root_version": root_version,
        "container_name": container_name,
        "container_image": container_image,
        "container_image_id": container_image_id,
        "container_os": container_os,
        "generator_script": "scripts/refresh_combine_oracles.sh",
        "generated_utc": generated_utc,
    })
else:
    global_ver = manifest["provenance"].get("combine_version")
    print(
        f"warning: --only partial refresh ({len(refreshed_ids)}/{len(manifest['oracles'])} entries); "
        f"preserving global provenance.generated_utc={manifest['provenance'].get('generated_utc')!r} "
        f"and recording per-entry provenance timestamps on: {', '.join(refreshed_ids)}",
        file=sys.stderr,
    )
    if global_ver and global_ver != combine_version:
        print(
            f"warning: refreshed entries used Combine {combine_version}, which differs from "
            f"global manifest provenance.combine_version={global_ver}",
            file=sys.stderr,
        )

tmp_out = out_file + ".tmp"
with open(tmp_out, "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
os.replace(tmp_out, out_file)
print(f"Updated {out_file} ({len(refreshed_ids)}/{len(manifest['oracles'])} oracle entries refreshed, Combine {combine_version})")
PY
