# `combine-fit validate` against the real `ValidateDatacards.py`

The numbers in the main README ("Compared with `ValidateDatacards.py` itself") come from running CombineHarvester's
own script and `combine-fit validate --official-json` on the same cards and comparing the two `validation.json` files
byte for byte, the printed summaries, and where the real tool stops. The three files here make that run again.

CombineHarvester is built outside CMSSW, unmodified, against an environment that has ROOT, Boost and Combine (the
comparison used CombineHarvester at its commit 54fbb7a, Combine v10.3.1 and ROOT 6.34.10, with that environment's
own compiler):

```sh
git clone https://github.com/cms-analysis/CombineHarvester PARENT/CombineHarvester
cmake -G Ninja -S references/validate_datacards -B BUILD -DCH_PARENT=PARENT -DENV_PREFIX=PREFIX \
      -DCMAKE_PREFIX_PATH=PREFIX -DCMAKE_CXX_COMPILER=PREFIX/bin/<the environment's c++>
cmake --build BUILD
# the script imports CombineHarvester.CombineTools.ch
mkdir -p PKG/CombineHarvester && ln -s PARENT/CombineHarvester/CombineTools/python PKG/CombineHarvester/CombineTools
```

`CMakeLists.txt` says what it had to work around (libc++ without `std::result_of` in C++20, a GNU `strerror_r`).
`run_validate.py` runs the script against that library; `run_vd.py` runs both tools on every card under a
directory, five at a time, each in the card's own directory:

```sh
python3 references/validate_datacards/run_vd.py COMBINE_FIT PREFIX/bin/python references/validate_datacards/run_validate.py \
        BUILD PKG PARENT/CombineHarvester/CombineTools/scripts/ValidateDatacards.py WORK CARDS [MASS]
```

Each card gets one line: `identical` (the same bytes and the same printed summary), `stop` (the real tool stops and
an `officialToolStops` finding says so), or what differs (`DIFF`, a stop combine-fit did not announce as `MISSEDSTOP`,
one it announced wrongly as `FALSESTOP`); the last line gives the totals, and `WORK/results.json` every detail.
Both tools write next to the card: run on a copy of anything you want to keep unchanged.
