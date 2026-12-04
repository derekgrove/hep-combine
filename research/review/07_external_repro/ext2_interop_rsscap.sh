#!/bin/bash
# rsscap.sh <secs> <max_rss_MB> cmd... : run cmd, kill if wall > secs or RSS > max; prints peak RSS (MB) and status
secs=$1; cap=$2; shift 2
"$@" & pid=$!
peak=0; t0=$(date +%s)
while kill -0 $pid 2>/dev/null; do
  r=$(ps -o rss= -p $pid 2>/dev/null | tr -d ' '); r=${r:-0}; r=$((r/1024)); [ $r -gt $peak ] && peak=$r
  if [ $r -gt $cap ]; then kill -9 $pid; echo "[rsscap] KILLED: rss ${r} MB > ${cap} MB" >&2; fi
  if [ $(( $(date +%s) - t0 )) -gt $secs ]; then kill -9 $pid; echo "[rsscap] KILLED: timeout ${secs}s" >&2; fi
  sleep 0.1
done
wait $pid; rc=$?
echo "[rsscap] exit=$rc peak_rss_MB=$peak wall_s=$(( $(date +%s) - t0 ))" >&2
exit $rc
