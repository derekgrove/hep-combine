#!/bin/bash
# usage: cmb.sh '<shell commands>'
# Runs the commands in a scratch directory inside the project's Combine oracle container, with the CMSSW
# environment set up. Adjust CONTAINER, CMSSW_SRC and WORK for another installation.
CONTAINER=${CONTAINER:-cascades-combine}
CMSSW_SRC=${CMSSW_SRC:-/cmssw/CMSSW_14_1_0_pre4/src}
WORK=${WORK:-/tmp/extreview}
exec docker exec -i "$CONTAINER" bash -c "mkdir -p $WORK && cd $CMSSW_SRC && source /cvmfs/cms.cern.ch/cmsset_default.sh >/dev/null 2>&1 && eval \$(scramv1 runtime -sh) && cd $WORK && ulimit -s unlimited 2>/dev/null; $1"
