set -x
for c in prune_gmn0 prune_gmn0_pruned; do
  combine -M AsymptoticLimits $c.txt -n _$c 2>&1 | grep -E "Expected|Observed"
done
text2workspace.py prune_sem_pruned.txt -o prune_sem_pruned.root 2>&1 | tail -3; echo "t2w exit=$?"
combine -M AsymptoticLimits prune_sem_pruned.txt -n _sem_pruned 2>&1 | grep -E "Expected|Observed"
combine -M AsymptoticLimits prune_sem.txt -n _sem 2>&1 | grep -E "Expected|Observed"
