# b6adopt: adoption facts for `combine-fit` (snapshot main@8c8e2ba, v0.6.0)

Status: complete (parts 1-4).

Sources. Combine: single files downloaded with `curl` on 2026-12-03 from `cms-analysis/HiggsAnalysis-CombinedLimit` branch `main` (`bin/combine.cpp`, whose tag string is `v11.1.0` at `bin/combine.cpp:36`; `src/Combine.cc`, `src/AsymptoticLimits.cc`, `src/MultiDimFit.cc`, `src/FitDiagnostics.cc`, `src/FitterAlgoBase.cc`, `src/HybridNew.cc`, `src/Significance.cc`, `src/GoodnessOfFit.cc`, `src/CascadeMinimizer.cc`, `src/MarkovChainMC.cc`, `src/BayesianToyMC.cc`, `src/ChannelCompatibilityCheck.cc`, `src/GenerateOnly.cc`, `interface/BayesianFlatPrior.h`, `interface/Significance.h`, `interface/FitDiagnostics.h`). They were read, never run. combine-fit: `$SP/bin/combine-fit` run on `count.txt` (one bin, `sig`=3, `bkg`=5, `bkgsys lnN 1.10`, 12 observed). Code citations `src/...rs:LINE` are in the frozen snapshot.

Labels in the "Kind" column: **ran** = the combine-fit behaviour was observed by running it; **read** = the Combine behaviour comes from reading Combine's source; **Boost** = the Combine behaviour follows from a Boost.Program_options rule (from Boost's documented behaviour, not re-verified by running Boost here).

## 1. Command-line parity of `combine-fit combine` with Combine

How Combine parses. `bin/combine.cpp:130` and `:178` call `po::command_line_parser(argc, argv).options(desc)[.allow_unregistered()|.positional(p)].run()` and never call `.style(...)`, so Boost's `command_line_style::default_style` applies: `allow_short | short_allow_adjacent | short_allow_next | allow_long | long_allow_adjacent | long_allow_next | allow_sticky | allow_guessing | allow_dash_for_short`. No `*_case_insensitive` style is set, so options are case sensitive; `allow_guessing` means unambiguous prefixes of long options are accepted. Combine defines **no** `implicit_value` and no `bool_switch` in any downloaded file (`grep implicit_value|bool_switch` over all of them: 0 hits). Options are either zero-token switches (e.g. `("saveToys", "...")`, `src/Combine.cc:176`) or take exactly one value, including `value<bool>` options (e.g. `uncapped`, `src/Significance.cc:64`). The positional card is `p.add("datacard", -1)` into a `value<string>` (`bin/combine.cpp:90,124`), so a second positional word is a repeated `--datacard`.

combine-fit's parser is a hand-written loop (`src/combine_cli.rs:687-1111`) that matches option names exactly (`match name { ... }`, `src/combine_cli.rs:771`; unknown names fall through to `"{f}: not supported; stopping rather than ignoring it"`, `src/combine_cli.rs:1045`). It errors on any name given twice unless it is in `REPEATABLE` (`src/combine_cli.rs:181-190`, check at `:764-766`). It maps a few short spellings to long names in `long_name` (`src/combine_cli.rs:507-527`), including two hand-coded prefixes: `--toysFreq` and `--algorithm`. Every error goes through `main` in `src/main.rs:3619-3624`: it prints `combine: <message>` on stderr and exits with **1**.

Transcripts: `outputs/b6adopt_cli_parsing.txt` (rows 1-30), `outputs/b6adopt_cli_outputs.txt` (rows 31-41, including the `uproot` dump of each `limit` tree), `outputs/b6adopt_cli_rejections.txt` (methods and options), and `outputs/b6adopt_cli_help.txt`. Case IDs in brackets, e.g. [prefix_nam], name the block in those files.

| # | Behaviour | Combine (source) | combine-fit (command → result) [case] | Verdict |
|---|---|---|---|---|
| 1 | Unambiguous prefix of a long option | Accepted because `allow_guessing` is in `default_style` and no `.style()` is set (`bin/combine.cpp:130,178`, Boost). `--nam Foo` sets `--name`, `--meth` sets `--method`, `--freezePar` sets `--freezeParameters`. | `--nam Foo`, `--meth AsymptoticLimits`, `--freezePar bkgsys` → `combine: --nam: not supported; stopping rather than ignoring it`, exit 1 (likewise for the other two) [prefix_nam, prefix_meth, prefix_freezePar] (ran) | DIFFERS |
| 2 | Ambiguous prefix | Boost error `option '--set' is ambiguous and matches '--setParameterRanges', and '--setParameters'` (wording varies by Boost version), printed as `Invalid options: ...`, `return 999` (`bin/combine.cpp:180-184`, Boost) | `--set r=1` → `--set: not supported; ...`, exit 1 [prefix_ambig] (ran) | DIFFERS (both refuse; the message and exit code differ) |
| 3 | The common prefixes `--algo` for GoodnessOfFit's `--algorithm` and `--toysFreq` | GoodnessOfFit defines only `algorithm` (`src/GoodnessOfFit.cc:57`). `--algo saturated` works by guessing (Boost). | `-M GoodnessOfFit --algo saturated` → exit 0 (aliases at `src/combine_cli.rs:521-522`) [opts] (ran) | MATCH (two hard-coded aliases, not general guessing) |
| 4 | `--opt=value` and `--opt value` | Both accepted (`long_allow_adjacent`, `long_allow_next`, Boost) | `--mass=125` and `--mass 125` → both write `higgsCombineTest.AsymptoticLimits.mH125.root` [eq_mass, sp_mass] (ran) | MATCH |
| 5 | `--opt=` with an empty value | Boost error `the argument for option '--x' should follow immediately after the equal sign` (Boost) | `--uncapped=` → that exact message, exit 1 [bool_uncapped_empty_eq] (ran) | MATCH (text); exit code: see row 41 |
| 6 | Value attached to a short option: `-m125`, `-MAsymptoticLimits` | Accepted (`short_allow_adjacent`, Boost) | Both accepted, file `...mH125.root` [att_m125, att_MAsym] (ran) | MATCH |
| 7 | `-m=125` / `-n=x` | The attached value includes the `=`. `-m=125` is an invalid float, giving `the argument ('=125') for option '--mass' is invalid`; `-n=x` gives the name `=x` (Boost) | `-m=125` → that exact message, exit 1. `-n=x` → `higgsCombine=x.AsymptoticLimits.mH120.root` [att_m_eq, att_n_eq] (ran) | MATCH |
| 8 | Negative values: `-t -1`, `--rMin -5`, `--rMin=-5`, `-m -5` | Accepted. The next word is taken as the value when it is not a known option. `-t -1` is Combine's documented Asimov spelling (`src/Combine.cc` handles `runToys == -1`) | All accepted, exit 0. `-m -5` writes `...mH-5.root` [neg_t, neg_rmin, neg_rmin_eq, neg_m] (ran) | MATCH |
| 9 | A single-valued option given twice (`-m 125 -m 130`) | Boost `multiple_occurrences`: `option '--mass' cannot be specified more than once`, return 999 (Boost; `bin/combine.cpp:106`) | Same message, exit 1 [rep_m] (ran) | MATCH (text); exit code: row 41 |
| 10 | Two positional cards | The second positional also goes to `--datacard` (`value<string>`), giving `option '--datacard' cannot be specified more than once` (`bin/combine.cpp:90,124`, Boost) | Same message, exit 1 [rep_card] (ran) | MATCH |
| 11 | Options after the positional card | Accepted (Boost interleaves positionals and options) | `count.txt -M AsymptoticLimits -m 125` → exit 0, `...mH125.root` [card_first] (ran) | MATCH |
| 12 | `--` | Ends option parsing; later words are positionals (Boost). `-- count.txt -m 125` therefore makes `-m` and `125` extra cards, giving the multiple-occurrence error | `-m 125 -- count.txt` → exit 0. `-- count.txt -m 125` → `option '--datacard' cannot be specified more than once` [dashdash, dashdash_opt] (ran) | MATCH |
| 13 | `-d card` | `datacard,d` (`bin/combine.cpp:90`) | Accepted [d_flag] (ran) | MATCH |
| 14 | Case of option names (`--MASS`, `--rmin`) | Case sensitive, giving `unrecognised option '--MASS'` → 999 (Boost; no case-insensitive style) | Rejected: `--MASS: not supported; ...`, exit 1 [case_MASS, case_rmin] (ran) | MATCH (both refuse; message: row 22) |
| 15 | Case of the method name (`-M asymptoticlimits`) | `methods.find(whichMethod)` is an exact `std::map` lookup, giving `Unsupported method: asymptoticlimits`, `return 1003` (`bin/combine.cpp:168-172`) | `-M asymptoticlimits: not supported yet`, exit 1. It first prints the seed and `>>> Method used is asymptoticlimits` [case_method] (ran) | MATCH (both refuse; message and exit code differ) |
| 16 | Implicit values | None defined in Combine (0 `implicit_value` hits) | No implicit values either, except row 17 | MATCH |
| 17 | A `value<bool>` option given without a value (`--uncapped`, `--do95`, `--qtilde`, `--floatOtherPOIs`, `--floatAllNuisances`, `--alignEdges`, `--useMinos`) | A value is required. `--uncapped count.txt` gives `the argument ('count.txt') for option '--uncapped' is invalid. Valid choices are 'on|off', 'yes|no', '1|0' and 'true|false'`; `--do95` last on the line gives `the required argument for option '--do95' is missing` (Boost; `src/Significance.cc:64`, `src/FitterAlgoBase.cc:74`) | `--uncapped count.txt` → exit 0 (bare `--uncapped` means true, `count.txt` is the card). `--uncapped` last → exit 0. `-M FitDiagnostics --do95` last → exit 0. This comes from `optional_truth`, `src/combine_cli.rs:476-490`, used at `:812,818,819,841,912,960,984,986,987`. `--robustFit` last → `the required argument for option '--robustFit' is missing`, exit 1 [bool_uncapped_noval, bool_uncapped_last, bool_do95_bare, bool_robustFit_bare] (ran) | DIFFERS (combine-fit accepts lines that Combine rejects, and does so inconsistently across `value<bool>` options) |
| 18 | `value<bool>` spellings `1`, `true`, `TRUE`, `yes` (via `=`), `on` | All accepted; Boost lower-cases the value and accepts on/yes/1/true and off/no/0/false (Boost) | All accepted, exit 0 (`truth`, `src/combine_cli.rs:437-443`) [bool_uncapped_*] (ran) | MATCH |
| 19 | A zero-token switch with `=value` (`--saveToys=1`, `--pvalue=1`, `--skipBOnlyFit=1`) | `option '--saveToys' does not take any arguments` (Boost) | Same message, exit 1 [sw_saveToys_eq, pvalue_eq, sw_skipB_eq] (ran) | MATCH |
| 20 | A zero-token switch followed by a separate value (`--useMinos 0`, `--initFromBonly 1`) | The switch takes no value, so `0`/`1` becomes a second positional, giving `option '--datacard' cannot be specified more than once` (`src/Significance.cc:67`, `src/FitDiagnostics.cc:96`, Boost) | Both accepted, exit 0. combine-fit's help advertises `[--useMinos 0|1]` [sw_useMinos0, sw_initFromBonly1] (ran) | DIFFERS |
| 21 | A value missing at the end of the line (`-t`) | `the required argument for option '--toys' is missing` (Boost) | Same message, exit 1 [impl_t] (ran) | MATCH |
| 22 | Unknown option (`--fooBar 3`, `--fooBar`) | The first pass allows unregistered options; the second pass throws. It prints `Invalid options: unrecognised option '--fooBar'` on **stderr and stdout**, then `Use combine --help to get a list of all the allowed options`, and returns 999, which the shell sees as **231** (`bin/combine.cpp:177-184`) | `combine: --fooBar: not supported; stopping rather than ignoring it` on stderr only, exit **1** [unknown, unknown_sw] (ran) | DIFFERS (message, stream, exit code) |
| 23 | Comma list `--setParameters r=1,bkgsys=0.5` | One `value<string>`, split on commas by Combine (`src/Combine.cc:156`) | Accepted, exit 0 [setpar_list] (ran) | MATCH |
| 24 | `--setParameters` / `--freezeParameters` given twice | `value<string>`, so `option '--setParameters' cannot be specified more than once` (`src/Combine.cc:156,160`, Boost) | Same messages, exit 1 [setpar_rep, freeze_rep] (ran) | MATCH |
| 25 | `--PO` (repeated) and `-P <PhysicsModel>` outside MultiDimFit | `combine` defines no `--PO` and no `--physicsModel`: these are text2workspace options, which combine passes on through `--text2workspace "<string>"` (`src/Combine.cc:190`). `-P` exists only as MultiDimFit's `parameters,P` (`src/MultiDimFit.cc:93`). So `--PO verbose` gives `unrecognised option '--PO'` → 999 | `--PO verbose` alone, and `-P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel --PO verbose --PO 'map=...'`, both run with exit 0 (`REPEATABLE`, `src/combine_cli.rs:185`) [PO_alone, PO_rep] (ran) | DIFFERS (a superset of Combine) |
| 26 | `--text2workspace "<opts>"` | Accepted (`src/Combine.cc:190`) | `--text2workspace: not supported; ...`, exit 1 [opts] (ran) | DIFFERS |
| 27 | `-h` / `--help` | `Usage: combine datacard [options]` plus Boost's full option table; with `-M X` only X's options are appended; return 0 (`bin/combine.cpp:143-152`) | Prints its own fixed 46-line summary (`USAGE`, `src/combine_cli.rs:5806-5808`) with exit 0; `-M Significance -h` prints the same text [help_h, help_long, help_M] (ran) | DIFFERS (exit status matches; the content does not, and `-M` does not filter it) |
| 28 | No card | `Missing datacard file`, `return 1002` → shell 234 (`bin/combine.cpp:190-195`) | `combine: no datacard: combine -M <method> card.txt`, exit 1 [nocard] (ran) | DIFFERS (message and exit code) |
| 29 | Unknown method `-M Foo` | `Unsupported method: Foo` → 1003 / 235 (`bin/combine.cpp:168-173`) | `-M Foo: not supported yet`, exit 1 [bad_method] (ran) | DIFFERS (message and exit code) |
| 30 | `-M ProfileLikelihood`, `-M MaxLikelihoodFit` | Not registered. The 12 methods at `bin/combine.cpp:67-78` have the names Significance, BayesianSimple, BayesianToyMC, MarkovChainMC, HybridNew, FeldmanCousins, FitDiagnostics, AsymptoticLimits, GoodnessOfFit, ChannelCompatibilityCheck, MultiDimFit and GenerateOnly (Significance and FitDiagnostics confirmed in `interface/*.h`), so these give `Unsupported method` → 1003 | Accepted as aliases (`src/combine_cli.rs:5811-5822`). `ProfileLikelihood` writes `higgsCombineTest.Significance.mH120.root`; `MaxLikelihoodFit` writes `...FitDiagnostics...` [meth_*] (ran) | DIFFERS (a superset) |
| 31 | Default output file name | `"higgsCombine"+name+"."+method+"."+"mH%g."+toyName+"root"`, with default name `Test` and mass 120 (`bin/combine.cpp:105-106,210,277`) | `higgsCombineTest.AsymptoticLimits.mH120.root` [base] (ran) | MATCH |
| 32 | `-n X -m 125.5 -s 7` | `seed != 123456`, so the seed is added (`bin/combine.cpp:211`): `higgsCombineX.AsymptoticLimits.mH125.5.7.root` | Exactly that name; `mh`=125.5, `iSeed`=7 in the tree [fn_nms] (ran) | MATCH |
| 33 | `-t 2 -s 7` (toys) | `runToys > 0`, so the seed is in the name; one row per toy with `iToy` = 1..N | `higgsCombineT.GenerateOnly.mH120.7.root`, 2 rows, `iToy`=[1,2], `iSeed`=7 [fn_toys] (ran) | MATCH |
| 34 | `-s -1` | Seed from `openssl rand`, which is in the file name (`bin/combine.cpp:197-204,211`) | `...mH120.493823672.root`, from the std hasher (`src/combine_cli.rs:1105-1109`) [fn_seedm1] (ran) | MATCH (format) |
| 35 | `--saveToys` without toys and with the default seed | `vm.count("saveToys")` adds the seed: `higgsCombineTest.AsymptoticLimits.mH120.123456.root` (`bin/combine.cpp:211`) | `higgsCombineTest.AsymptoticLimits.mH120.root`, without the seed. `file_name` tests only `toys > 0 \|\| seed != 123456` (`src/combine_cli.rs:1524-1531`) [sw_saveToys_noToys] (ran) | DIFFERS |
| 36 | Where `--saveToys` puts the toys | Writes RooDataSets (`toy_N`, `toy_asimov`, ...) into the `toys` TDirectory of the output file (`bin/combine.cpp:300`, `src/Combine.cc:937-941,1027,1070`) | The `toys` directory exists but is **empty**; the toys go to a sidecar `<file>.root.toys.json` (format `combine_fit_toys_v1`) [sw_saveToys] (ran) | DIFFERS |
| 37 | `--expectedFromGrid Q` / `--expected Q` in the file name | Adds `quant%.3f.`: `...mH120.quant0.500.root` (`bin/combine.cpp:219-220`) | `-M HybridNew --expectedFromGrid 0.5 -T 20` writes `higgsCombineTest.HybridNew.mH120.root`, without `quant0.500.` [fn_hn_quant] (ran) | DIFFERS |
| 38 | `limit` tree branches and types | `limit/D limitErr/D mh/D syst/I iToy/I iSeed/I iChannel/I t_cpu/F t_real/F quantileExpected/F`, in that order (`bin/combine.cpp:285-294`) | Same 10 names, order and types (double, double, double, int32 ×4, float ×3) in every file inspected with uproot. AsymptoticLimits has 6 rows with `quantileExpected` 0.025, 0.16, 0.5, 0.84, 0.975, -1 [base etc.] (ran) | MATCH |
| 39 | `t_cpu`, `t_real` values | Globals (`src/Combine.cc:79`) whose assignment is commented out (`src/Combine.cc:318`); no other assignment in the downloaded files, so 0 | Always 0 (`src/combine_cli.rs:1710-1711`) (ran) | MATCH (only the downloaded files were searched) |
| 40 | `--trackParameters X` / `--trackErrors X` | Extra branches `trackedParam_X/F`, `trackedError_X/F` (`src/Combine.cc:777-778,1231`) | `trackedParam_bkgsys` (float) and `trackedError_bkgsys` (float) are present [fn_track] (ran) | MATCH |
| 41 | `--keyword-value FOO=3`: file name and branch | Name gets `FOO3.` after `mH120.` (`bin/combine.cpp:233`). The branch is `t->Branch("FOO", &std::string)`, a **std::string** branch (`bin/combine.cpp:295-298`) | Name `higgsCombineTest.AsymptoticLimits.mH120.FOO3.root` (MATCH); branch `FOO` is a **float** (3.0) [fn_kw] (ran) | DIFFERS (branch type) |
| 42 | Exit status on failure | Specific codes: 999 (option parse), 1000, 1002 (no card), 1003 (method), 2001/2002 (configure), 3001 (run error, e.g. missing file: `src/Combine.cc:344` throws `File X does not exist`), 2101/2102 (openssl). The shell sees code mod 256: 231, 232, 234, 235, 209, 210, 185 (`bin/combine.cpp:136-359`) | Always **1** for every failure seen (`src/main.rs:3621-3624`), e.g. a missing card gives `combine: nonexist.txt: No such file or directory (os error 2)`, exit 1 [missing_card] (ran) | DIFFERS |
| 43 | Output file when the run fails | `TFile(fileName,"RECREATE")` is created before `combiner.run` (`bin/combine.cpp:279`) and closed on error (`:356-359`), so a file without a `limit` tree remains | No file is written [missing_card, all failing cases] (ran) | DIFFERS |

**Counts (43 rows):** MATCH 26, DIFFERS 17, UNKNOWN 0. Row 8's Boost negative-value rule and the Boost wordings in rows 2, 5, 7, 9, 14, 17, 19 and 21 come from Boost's documented behaviour, not from running Boost.

The differences that matter most for drop-in use:
- No prefix abbreviation (row 1).
- Every failure exits with 1, where Combine uses 999/1003/3001 etc. (231/235/185 in the shell), and no output file is left behind (rows 22, 28, 29, 42, 43).
- Several lines that Combine rejects are accepted: bare `value<bool>` options, switches followed by a value, `--PO`, `-P` model, and the methods ProfileLikelihood and MaxLikelihoodFit (rows 17, 20, 25, 30).
- `--saveToys` leaves the seed out of the file name and does not store toys in the ROOT file (rows 35, 36).
- The `quant` suffix is missing (row 37).
- The `--keyword-value` branch is a float, not a string (row 41).

### Methods `combine-fit combine` rejects (ran: `outputs/b6adopt_cli_rejections.txt`)

`-M BayesianSimple`, `-M BayesianToyMC`, `-M MarkovChainMC` and `-M ChannelCompatibilityCheck` each give `-M <name>: not supported yet`, exit 1. Accepted: AsymptoticLimits, Significance, FitDiagnostics, MultiDimFit, GoodnessOfFit (`--algo saturated` only; `KS`/`AD` give `only saturated is supported yet`), HybridNew, FeldmanCousins and GenerateOnly, plus the non-Combine aliases ProfileLikelihood and MaxLikelihoodFit. For ROOT-workspace or parametric inputs only FitDiagnostics, MultiDimFit, Significance, AsymptoticLimits and GenerateOnly are allowed (read: `src/combine_cli.rs:5773-5787`; not run).

### Commonly used Combine options rejected (each one exists in Combine's source; each ran on the counting card, exit 1, message `<opt>: not supported; stopping rather than ignoring it` unless noted)

- All methods (Combine.cc / combine.cpp): `--text2workspace`, `--LoadLibrary`/`-L`, `--hintMethod`/`-H`, `--prior`, `--lowerLimit`, `-U`/`--unbinned`, `--generateBinnedWorkaround`, `--optimizeSimPdf`, `--noMCbonly`, `--tempDir`, `--compile`, `--validateModel`/`-V`, `--X-fpeMask`, `--perfCounters`, `--igpMem`. Two `--X-rtd` defines that are on by default in Combine, `TMCSO_AdaptivePseudoAsimov=0` and `OPTIMIZE_BOUNDS=0`, give `not supported; it may change what Combine computes`.
- CascadeMinimizer: `--cminApproxPreFitTolerance`. (`--cminDefaultMinimizerStrategy/Type/Algo/Tolerance`, `--cminFallbackAlgo` and `--cminPreScan` are accepted and, per `--help`, "change nothing here".)
- AsymptoticLimits: `--strictBounds`, `--newExpected`, `--picky`; `-t N` with N>0 gives `AsymptoticLimits with -t 5: not supported yet`.
- Significance: `--bruteForce`, `--maxTries`; `-t N` with N>0 is not supported.
- FitDiagnostics / FitterAlgoBase: `--plots`, `--saveOverallShapes`, `--setRobustFitStrategy`, `--maxFailedSteps`, `--ignoreCovWarning`, `--justFit`, `--noErrors`, `--customStartingPoint`, `--out`; `-t N` with N>0 is not supported. `--saveNormalizations` runs but does not write the `norm_*` RooArgSets (it says so on stderr).
- MultiDimFit: `--saveFitResult`, `--saveSpecifiedNuis`, `--saveSpecifiedFunc`, `--saveSpecifiedIndex`, `--saveInactivePOI`, `--setParametersForGrid`, `--startFromPreFit`, `--pointsRandProf`; `-t N` with N>0 is not supported.
- GoodnessOfFit: `--algo KS`, `--algo AD`, `--setParametersForFit`, `--plots`.
- HybridNew: `--frequentist`, `--fork`, `--iterations`/`-i`, `--adaptiveToys`, `--generateNuisances`, `--generateExternalMeasurements`, `--fitNuisances`, `--interpAcc`.

## 2. Static Linux (musl) builds

All of this was run; the transcript is `outputs/b6adopt_musl_builds.txt`. The host is macOS aarch64 with `rustc 1.91.0 (f8297e351 2025-10-28)` and `cargo 1.91.0`. `Cargo.lock` has no `-sys`, `cc`, `cmake` or `pkg-config` packages, and the crate has no `build.rs`.

- Installed targets **before**: `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`.
- I ran `rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl`.
- Command, run from `$SNAP` for each target, once with default features (`plots`) and once with `--no-default-features`:
  `CARGO_TARGET_DIR=$SP/target-musl RUSTFLAGS="-C linker=rust-lld" cargo build --release --offline -j 4 --target <t> --bin combine-fit [--no-default-features]`.
- Linker: the `rust-lld` that ships with the toolchain (`<sysroot>/lib/rustlib/aarch64-apple-darwin/bin/rust-lld`), together with the musl targets' self-contained CRT and libc. No other linker, C cross toolchain or Docker was needed.

| Target | Features | Result | Size (as built, `debug = 1` per `Cargo.toml` `[profile.release]`) | Size after `rust-objcopy --strip-all` | `file` |
|---|---|---|---|---|---|
| x86_64-unknown-linux-musl | default (`plots`) | success, 2m09s | 122,580,072 B | 15,420,592 B | ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked, with debug_info, not stripped |
| x86_64-unknown-linux-musl | `--no-default-features` | success, 54.8s | 73,831,808 B | 10,829,680 B | ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked, with debug_info, not stripped |
| aarch64-unknown-linux-musl | default (`plots`) | success, 1m43s | 124,887,176 B | 12,079,352 B | ELF 64-bit LSB executable, ARM aarch64, version 1 (SYSV), statically linked, with debug_info, not stripped |
| aarch64-unknown-linux-musl | `--no-default-features` | success, 1m14s | 74,154,496 B | 8,320,792 B | ELF 64-bit LSB executable, ARM aarch64, version 1 (SYSV), statically linked, with debug_info, not stripped |

There were no blockers: all four builds exited 0 offline. The binaries could not be executed on this host, so whether they run on Linux is untested. The x86_64 build is static-pie and the aarch64 build is a plain static executable. Stripping was done on copies only to report sizes; the release profile itself keeps debug info.

Afterwards I ran `rustup target remove x86_64-unknown-linux-musl aarch64-unknown-linux-musl`. Installed targets **after**: `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, identical to the list before.

## 3. Minimum supported Rust version

- `Cargo.toml:11` says `rust-version = "1.91"` (read), with `edition = "2021"` (`Cargo.toml:10`).
- Rust 1.91.0 was released on **2025-10-30**, per the line `Version 1.91.0 (2025-10-30)` in `rust-lang/rust` `RELEASES.md` (fetched with curl on 2026-12-03). The local toolchain is `rustc 1.91.0 (f8297e351 2025-10-28)` (ran `rustc -Vv`).
- conda-forge `rust`: the Anaconda API (`https://api.anaconda.org/package/conda-forge/rust`, fetched 2026-12-03) reports `latest_version: 1.100.1`. That version was uploaded 2026-12-03 with label `main` for linux-64, linux-aarch64, linux-ppc64le, linux-riscv64, osx-64, osx-arm64, win-64 and win-arm64. 1.91.0 itself was uploaded on 2025-11-06. **The current conda-forge `rust` (1.100.1) satisfies the MSRV 1.91**, and so does every conda-forge build from 1.91.0 on.

## 4. Minimal public API for a Python facade

The snapshot has no Python binding: `pyo3` is in neither `Cargo.toml` nor `Cargo.lock` (ran `grep -c pyo3`: 0). The library exports `pub use datacard::{read, Datacard, DatacardError}; pub use fit::{find_minima, fit, FitResult, Minimum}; pub use model::Model;` (`src/lib.rs:60-62`), and every module is `pub`. There are two model families. A **binned text datacard** gives `Model`; a **ROOT workspace, HS3/TOML/JSON or parametric card** gives `CompiledWorkspace`, then `DiscreteModel`. The Combine front end dispatches between them at `src/combine_cli.rs:5864-5868` (read).

Smallest set (all read from source; signatures abbreviated only by dropping the `pub fn`):

| Need | Function | Signature | Location |
|---|---|---|---|
| Load datacard | `combine_fit::load` | `load(path: &str, mass: &str, log: &dyn Fn(&str)) -> Result<(Datacard, Model), String>` | `src/lib.rs:74` |
| Load workspace | `workspace::compile::load_and_compile` | `load_and_compile(path: &Path, ws_name: Option<&str>, opts: &CompileOptions, log: &dyn Fn(&str)) -> Result<CompiledWorkspace, String>` | `src/workspace/compile.rs:264` |
|  | `discrete::DiscreteModel::from_compiled` | `from_compiled(compiled: &CompiledWorkspace) -> Result<DiscreteModel, String>` | `src/discrete.rs:212` |
| Fit (binned) | `fit::fit` | `fit(model: &Model, fixed: &[(String, f64)], start: Option<&[f64]>, log: &dyn Fn(&str)) -> Result<FitResult, String>` | `src/fit.rs:560` |
| Fit (workspace) | `discrete::fit_discrete` | `fit_discrete(model: &DiscreteModel, fixed: &[(String, f64)], strategy: EnvelopeStrategy, log: &dyn Fn(&str)) -> Result<DiscreteFitResult, String>` | `src/discrete.rs:1067` |
| Asymptotic limits (binned) | `stats::limits_with` | `limits_with(model: &Model, opts: &LimitsOptions, log: &dyn Fn(&str)) -> Result<Limits, String>` | `src/stats.rs:759` |
| Asymptotic limits (workspace) | `discrete::envelope_limits` | `envelope_limits(model: &DiscreteModel, opts: &LimitsOptions, strategy: EnvelopeStrategy, log: &dyn Fn(&str)) -> Result<Limits, String>` | `src/discrete.rs:2543` |
| Significance (binned) | `stats::significance_with` | `significance_with(model: &Model, opts: &SignificanceOptions, log: &dyn Fn(&str)) -> Result<Significance, String>` | `src/stats.rs:1088` |
| Significance (workspace) | `discrete::envelope_significance` | `envelope_significance(model: &DiscreteModel, opts: &SignificanceOptions, strategy: EnvelopeStrategy, log: &dyn Fn(&str)) -> Result<Significance, String>` | `src/discrete.rs:2332` |
| Likelihood scan (binned) | `multidim::multi_dim_fit` (with `MultiDimAlgo` grid) | `multi_dim_fit(model: &Model, opts: &MultiDimOptions, log: &dyn Fn(&str)) -> Result<MultiDimResult, String>` | `src/multidim.rs:832` |
| Likelihood scan (workspace) | `discrete::profile_envelope_1d` | `profile_envelope_1d(model: &DiscreteModel, poi: &str, points: &[f64], fixed: &[(String, f64)], strategy: EnvelopeStrategy, log: &dyn Fn(&str)) -> Result<EnvelopeScanResult, String>` | `src/discrete.rs:1840` |

There are simpler wrappers: `stats::limits(model, cl, prefit_asimov, observed, log)` (`src/stats.rs:742`), and `stats::significance(model, expected, expect_signal, log) -> Significance` (`src/stats.rs:1180`). The latter returns no `Result`: it falls back to a zero `Significance` on error.

**`serde::Serialize` on argument and result types.** The derive attributes above each definition were found with a script (`outputs/b6adopt_api_serialize.txt`), and the crate was grepped for `derive(...Serialize...)`: 0 hits. The only hand-written `impl Serialize` is for `snapshot::Snapshot` (`src/snapshot.rs:526`), which is not in the facade set. `Cargo.toml:23` has `serde = "1"` without the `derive` feature, and `nalgebra` is built without `serde-serialize` (`Cargo.toml:21`). JSON output in the CLI is assembled by hand with `serde_json::json!`.

| Type | Defined at | Derives | Serialize |
|---|---|---|---|
| `Datacard` | `src/datacard.rs:176` | Debug, Clone, PartialEq | no |
| `Model` | `src/model.rs:261` | Debug, Clone | no |
| `CompileOptions` | `src/workspace/compile.rs:174` | Debug, Clone, Default, PartialEq | no |
| `CompiledWorkspace` | `src/workspace/compile.rs:71` | Debug, Clone | no |
| `DiscreteModel` | `src/discrete.rs:201` | Debug, Clone | no |
| `FitResult` (holds `nalgebra::DMatrix<f64>` covariance) | `src/fit.rs:27` | Debug, Clone | no |
| `DiscreteFitResult` | `src/discrete.rs:910` | Debug, Clone | no |
| `EnvelopeStrategy` | `src/discrete.rs:874` | Debug, Clone, Copy, PartialEq, Eq, Default | no |
| `LimitsOptions` | `src/stats.rs:315` | Debug, Clone, Copy, PartialEq | no |
| `LimitRule` | `src/stats.rs:305` | Debug, Clone, Copy, PartialEq, Eq, Default | no |
| `Limits` | `src/stats.rs:348` | Debug, Clone, Copy, PartialEq | no |
| `SignificanceOptions` | `src/stats.rs:1024` | Debug, Clone, Copy, PartialEq | no |
| `Significance` | `src/stats.rs:1052` | Debug, Clone, Copy, PartialEq | no |
| `MultiDimOptions` | `src/multidim.rs:158` | Debug, Clone | no |
| `MultiDimAlgo` | `src/multidim.rs:109` | Debug, Clone, PartialEq | no |
| `MultiDimResult` | `src/multidim.rs:361` | Debug, Clone | no |
| `EnvelopeScanResult` | `src/discrete.rs:1747` | Debug, Clone | no |
| Primitive arguments: `&str`, `&Path`, `Option<&str>`, `&[(String, f64)]`, `Option<&[f64]>`, `&[f64]`, and the `String` error | std | n/a | yes (serde's built-in impls) |
| `log: &dyn Fn(&str)` | std | n/a | no (a callback; a facade would pass `combine_fit::quiet` at `src/lib.rs:70` or a Python logger shim) |

Conclusion of the facts: none of the 17 crate-defined argument or result types implements `Serialize`, so a Python facade would have to convert each one field by field, or the crate would need `serde` with `derive` (and `nalgebra/serde-serialize`) added.
