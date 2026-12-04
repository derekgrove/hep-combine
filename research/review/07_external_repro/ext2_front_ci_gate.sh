#!/bin/bash
# Runs the .gitlab-ci.yml commands of b58cd41 in the pristine copy, offline, -j 3, --test-threads=3 (load cap).
cd /private/tmp/claude-501/s/838206675021/scratchpad/r2/cf-pristine || exit 1
export RAYON_NUM_THREADS=2
OUT=/private/tmp/claude-501/s/838206675021/scratchpad/r2/tracks/front/ci
mkdir -p $OUT
step() { local tag=$1; shift; local t0=$(date +%s); "$@" > $OUT/$tag.log 2>&1; local rc=$?; echo "$tag rc=$rc wall=$(( $(date +%s) - t0 ))s (under load) :: $*" >> $OUT/summary.txt; }
[ "$1" = "skipclippy" ] || step 1_clippy cargo clippy -j 3 --lib --bins --locked --offline -- -D warnings
step 2_test_all cargo test -j 3 --all-targets --locked --offline -- --test-threads=3
step 3_test_doc cargo test -j 3 --doc --locked --offline -- --test-threads=3
step 4_hardening cargo test -j 3 --locked --offline --test hardening_core --test hardening_discrete --test hardening_parametric --test hardening_inputs --test hardening_cli_plots -- --test-threads=3
step 5_check_nodef cargo check -j 3 --no-default-features --all-targets --locked --offline
step 6_test_nodef cargo test -j 3 --no-default-features --lib --bins --locked --offline -- --test-threads=3
echo DONE >> $OUT/summary.txt
