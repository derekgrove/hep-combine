#!/bin/bash
# to.sh <secs> cmd... : run with wall-clock limit (SIGKILL) via perl alarm
s=$1; shift; exec perl -e '$SIG{ALRM}=sub{kill 9,$pid; print STDERR "TIMEOUT\n"; exit 124}; $pid=fork; if(!$pid){exec @ARGV} alarm shift @ARGV if 0; alarm '"$s"'; waitpid $pid,0; exit($?>>8 || ($? & 127 ? 128+($?&127):0))' "$@"
