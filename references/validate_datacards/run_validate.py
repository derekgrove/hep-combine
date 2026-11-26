"""Run CombineHarvester's ValidateDatacards.py, unmodified, against the library built outside CMSSW.

usage: run_validate.py <build dir> <python package dir> <ValidateDatacards.py> [the script's own arguments ...]
"""
import runpy
import sys

build, package, script = sys.argv[1:4]
import ROOT

ROOT.gSystem.AddDynamicPath(build)
# cling runs in C++20, where libc++ has no std::result_of; CombineHarvester.h, which the dictionary makes cling
# parse, names it in four default template arguments.
ROOT.gInterpreter.Declare(
    "namespace std { template <class> struct result_of;"
    " template <class F, class... A> struct result_of<F(A...)> : invoke_result<F, A...> {}; }"
)
sys.path.insert(0, package)
sys.argv = [script] + sys.argv[4:]
runpy.run_path(script, run_name="__main__")
