#!/bin/sh
# one probe process per file, 120 s timeout each; output to probe/NNNN.txt
SP=<scratch>
W=$SP/work/b1dec
P=$SP/snap/target/release/examples/ext_b1c_probe
export RAYON_NUM_THREADS=2
i=0
while read f; do
  i=$((i+1)); n=$(printf %04d $i)
  ( ulimit -v 8000000 2>/dev/null; perl -e 'alarm 120; exec @ARGV' $P ws "$f" > $W/probe/$n.txt 2> $W/probe/$n.err ); echo "rc=$?" >> $W/probe/$n.err
done < $W/allroot.txt
date > $W/probe.done
