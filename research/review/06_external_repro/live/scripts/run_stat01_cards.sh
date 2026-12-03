#!/bin/bash
# usage: run_stat01_cards.sh <tool...>   e.g.  run_stat01_cards.sh combine        (inside the Combine container)
#                                          or  run_stat01_cards.sh /path/to/combine-fit combine
# Runs the three zero-count Barlow-Beeston cards (A = stat01, B = stat01b, C = stat01c) with identical options.
# Expects ./stat01/{card.txt,shapes.root}, ./stat01b/..., ./stat01c/... below the current directory.
TOOL=("$@")
run() { echo "\$ combine $*"; "${TOOL[@]}" "$@" 2>&1 | grep -E '^ +r :|Best fit r|Observed Limit|Expected +[0-9.]+%|Significance:|ABNORMAL|EDM|arning|not supported|rror' ; echo "exit=${PIPESTATUS[0]}"; }
for spec in "stat01:-2:2" "stat01b:-1:3" "stat01c:0:20"; do
  d=${spec%%:*}; rest=${spec#*:}; lo=${rest%%:*}; hi=${rest#*:}
  echo "##### card $d   (r range for the fit: [$lo, $hi])"
  ( cd "$d" || exit 1
    run -M MultiDimFit card.txt --algo singles -m 125 -n .single --rMin "$lo" --rMax "$hi"
    run -M AsymptoticLimits card.txt -m 125 -n .lim
    run -M Significance card.txt -m 125 -n .sig )
done
