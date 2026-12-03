# b1dec: binary RooWorkspace decoder audit (finishing and re-checking b1a/b1b/b1c)

Tree audited: `SNAP` = frozen main@8c8e2ba (v0.6.0). `<scratch>` = session scratchpad. `~cargo` = `~/.cargo/registry/src/index.crates.io-*/`.
Code references are `src/...` in SNAP unless prefixed `hep-root-0.4.0/`.
Harnesses: `ext_b1a_fuzz` (prebuilt; layers L1-L4 as in its header), `ext_b1c_probe`, `ext_b1b_probe`, new `ext_b1dec_dsdump.rs` (copy in `../ext_b1dec_dsdump.rs`), plus Python drivers `../ext_b1dec_*.py`.
Environment: RAYON_NUM_THREADS=2, fuzz `--jobs 3`, one driver at a time.

---------------------------------------------------------------------------------------------------

## Step 1: payload-level sweep (L3) on every fixture, then L2 and L4

**Level:** RUN

```
X=<scratch>/snap/target/release/examples/ext_b1a_fuzz
$X driver <scratch>/work/b1a/fixtures <scratch>/work/b1dec/sweep_L3  --jobs 3 --random 0 --seed 2842 --layers L3
$X driver <scratch>/work/b1a/fixtures <scratch>/work/b1dec/sweep_L24 --jobs 3 --random 0 --seed 2842 --layers L2,L4
```
Each sweep is exhaustive at full density: every byte offset x {0x7FFFFFFF, 0xFFFFFFFF, 0x40000000, 0x80000000}, plus truncations. No density was reduced.

L3 (decompressed RooWorkspace payload, then `parse_rooworkspace_bytes`), 7 targets, 457,082 mutants, 91.9 s wall
(full table: `outputs/b1dec_L3_summary.txt`):

| target | mutants | ok, same graph | ok, values differ | ok, structure differs | clean error | panics | hangs | allocations >= 512 MiB |
|---|---|---|---|---|---|---|---|---|
| hgg_multipdf_ws | 160,023 | 47,110 | 6,933 | 1,532 | 104,444 | 0 | 0 | 4 |
| simul_2d_ws (*) | 71,021 | 0 | 0 | 0 | 71,021 | 0 | 0 | 0 |
| t2w_parametric_ws | 89,545 | 24,478 | 3,530 | 1,930 | 59,607 | 0 | 0 | 0 |
| ws | 20,918 | 5,764 | 1,514 | 44 | 13,588 | 0 | 0 | 8 |
| ws_pdf (w) | 77,253 | 21,426 | 4,465 | 486 | 50,858 | 0 | 0 | 18 |
| ws_pdf (wsys) | 15,260 | 4,251 | 1,081 | 56 | 9,866 | 0 | 0 | 6 |
| ws_unread (*) | 23,062 | 0 | 0 | 0 | 23,062 | 0 | 0 | 0 |
| **total** | **457,082** | 103,029 | 17,523 | 4,048 | 332,446 | **0** | **0** | **36** |

(*) The unmutated L3 input already fails at graph level (simul_2d: `RooTreeDataStore requires RootFile handle` because L3 has no file to read the out-of-line tree from; ws_unread: `unsupported RooAbsBinning subclass RooParamBinning`). For these two targets the streamer layer is exercised but graph extraction after the failing node is not.

The ws figures reproduce the earlier run exactly (20,918 mutants, 8 oversized requests of 8-16 GiB).
The 36 oversized requests are all 8,589,934,600 or 17,179,869,184 bytes, i.e. `(nbins+1)*8` for nbins = 0x40000000 or 0x7FFFFFFF.

"ok, values differ" (17,523) is expected for a value mutation (for example a RooRealVar value). These outcomes are not defects by themselves and were not triaged further.

L2 (an uncompressed copy of each fixture, then `read_rooworkspace`, so that mutations reach the payload through the whole file path) and L4 (mutated TStreamerInfo list, then decoding of the pristine payload), all 7 targets, full density, **2,696,425 mutants in 683.5 s**. Full table: `outputs/b1dec_L24_summary.txt`.

| layer | mutants | ok same | ok, values differ | ok, structure differs | clean error | contained panics | propagated panics | hangs | allocations >= 512 MiB |
|---|---|---|---|---|---|---|---|---|---|
| L2 (7 targets) | 1,639,851 | 821,602 | 24,223 | 5,262 | 788,452 | **51** (all simul_2d) | 0 | 0 | **261** |
| L4 (7 targets) | 1,056,574 | 451,340 | 1,975 | 316 | 602,909 | 0 | 0 | 0 | 0 |

In L4, 34 inputs of target simul_2d decode OK although the pristine input fails (`ok_where_pristine_errs=34`): a mutated streamer list lets the payload be read in a form that no longer needs the out-of-line tree. Not triaged.

**Totals over L1-L4** (L1 from `b1a/sweep_L1`; L3 re-run here; L2/L4 new): **3,576,221 mutants, 0 hangs, 0 panics that reach the caller, 81 contained panics (30 in L1, 51 in L2), and 504 allocation requests of 512 MiB or more (207 in L1, 36 in L3, 261 in L2, 0 in L4)**. "Contained" means the panic happens on the reader thread and comes back as `Err("RooWorkspace reader thread panicked unexpectedly")` (`src/workspace/streamer.rs:50-61`). That containment depends on unwinding, so it is lost under `panic = "abort"`.

Extra L3 run on two **ROOT 5** fixtures with inline TTree datasets (`simple-shapes-UnbinnedParam.root`, `toy-ZZ-mh140.root`), added to reach the inline-tree code path (G2 in step 3), which the fixtures above do not have:
```
$X driver <scratch>/work/b1dec/fix5 <scratch>/work/b1dec/sweep_L3_root5 --jobs 3 --random 0 --seed 2842 --layers L3
```
**319,364 mutants in 284.8 s: 0 hangs, 0 propagated panics, 6 contained panics (`capacity overflow` at `src/workspace/graph.rs:1694` and `:1706`) and 48 oversized requests (up to 5.8e17 bytes), all at `graph.rs:1694`/`:1706`.** This confirms G2 by running it. The driving field is the inline `TTree::fEntries` (i64 at payload offset 4309 = 85 in UnbinnedParam, and at 66246 = 5 in toy-ZZ). Output: `outputs/b1dec_L3_root5_summary.txt`.

With this run the grand total is **3,895,585 mutants: 0 hangs, 0 propagated panics, 87 contained panics, 552 oversized requests.**

## Step 2: each distinct panic site and oversized-allocation call site (L1-L4)

**Level:** RUN (every event was replayed with `--trace`; driver `../ext_b1dec_replay_all.py`). Stacks: `outputs/b1dec_fuzz_sites.txt`.
Replay needs `--random 0`, because the sweeps were run with `--random 0` and replay assumes 24,000 random mutants by default. Without it the index points at a different mutant; this was the source of the earlier mismatch.

All 504 oversized requests and all 81 contained panics were replayed (`replay_L1.json`, `replay_L3.json`, `replay_L24.json` in `<scratch>/work/b1dec`). Each one falls into exactly one of **5 allocation sites and 2 panic sites**. The ROOT-5 extra run adds the combine-fit site A6/P3 (row at the end of the table):

| # | kind | site (top frame of the crate) | file field that drives it | crate | count (L1/L2/L3/L4) | minimal replay (X = ext_b1a_fuzz, F = `<scratch>/work/b1a/fixtures`) |
|---|---|---|---|---|---|---|
| A1 | alloc | `hep-root-0.4.0/src/file.rs:211` `vec![0u8; directory.nbytes_keys]` in `RootFile::open` | top-directory `fNbytesKeys` (offsets 157-220 depending on the fixture), or a header field that moves the directory record (`fBEGIN` at 8-11, `fNbytesName` at 28-31) | hep-root | 93/101/0/0 | `X replay L1 F/hgg_multipdf_ws.root - 2842 373 /tmp/x --random 0 --trace` (3.19 GB) |
| A2 | alloc | `hep-root-0.4.0/src/streamer_info.rs:396` -> `RootFile::read` (`file.rs:237-238`), called from `src/workspace/mod.rs:114` | header `fNbytesInfo` (offsets 38-41) | hep-root | 70/70/0/0 | `X replay L1 F/hgg_multipdf_ws.root - 2842 483 /tmp/x --random 0 --trace` (4.28 GB) |
| A3 | alloc | `hep-root-0.4.0/src/file.rs:264` `read_object` -> `RootFile::read`, called from `src/workspace/mod.rs:117` | `fNbytes` of the RooWorkspace key in the key list | hep-root | 44/44/0/0 | `X replay L1 F/hgg_multipdf_ws.root - 2842 83919 /tmp/x --random 0 --trace` (2.15 GB) |
| A4 | alloc | **`src/workspace/graph.rs:56`** `RooBinning::edges`, called from `extract_data_hist` `graph.rs:1911` | `RooUniformBinning::_nbins` (L3 ws offset 1519: int32 4, right after `_xlo=0.0` and `_xhi=4.0`) | **combine-fit** | 0/40/36/0 | `X replay L3 F/ws.root - 2842 6158 /tmp/x --random 0 --trace` (17.18 GB) |
| A5 | alloc | `hep-root-0.4.0/src/source.rs:25` `read_ranges` <- `file.rs:463` `read_spans`, called from `src/workspace/graph.rs:1546` (out-of-line RooTreeDataStore tree) | basket byte count of the out-of-line TTree branch (twin offsets 38118-38121; attributed to `TBranch::fBasketBytes` from the call path, not checked byte by byte) | hep-root | 0/6/0/0 | `X replay L2 F/simul_2d_ws.root - 2842 79799 /tmp/x --random 0 --trace` (2.15 GB) |
| A6/P3 | alloc and panic (`capacity overflow`) | **`src/workspace/graph.rs:1694` / `:1706`** `Vec::with_capacity(n_entries)` in `extract_inline_tree_dataset`, called from `graph.rs:1729/1733` | inline `TTree::fEntries` (i64) | **combine-fit** | ROOT-5 L3 run: 48 alloc + 6 panic | `X replay L3 <scratch>/work/b1dec/fix5/simple-shapes-UnbinnedParam.root - 2842 17377 /tmp/x --random 0 --trace` (alloc); `... 17373 ...` (panic) |
| P1 | panic | `hep-root-0.4.0/src/tree.rs:314` `&raw[key_len..]` in `parse_basket` (the only check, at `:311`, is `c.pos() > key_len`; nothing checks `key_len <= raw.len()`) | `fKeylen` of a TBasket key (bytes 427-428 of simul_2d) | hep-root | 30/30/0/0 | `X replay L1 F/simul_2d_ws.root - 2842 2005 /tmp/x --random 0` |
| P2 | panic | `hep-root-0.4.0/src/bulk.rs:99` `&basket.data[from*width..to*width]` in `take` (checks `border` and `data.len()` against `nev_buf`, but not `from`/`to`) | TBranch per-basket entry bookkeeping (start index around 2^43-2^59; attributed to `fBasketEntry` from the code, not checked byte by byte) | hep-root | 0/21/0/0 | `X replay L2 F/simul_2d_ws.root - 2842 79951 /tmp/x --random 0` |

Representative stacks: `outputs/b1dec_fuzz_sites.txt`. Both panics are reached from `src/workspace/graph.rs:1530-1557` (`root_file.read_range` for the out-of-line dataset tree) and are contained by the reader thread.
Only **A4 and A6/P3 are in combine-fit**. A4 appears only in L2 and L3, because in L1 the payload is compressed and a mutation there fails decompression before the graph is built. Across L1-L4 the fuzzer reached no allocation or panic site inside `streamer.rs`.

**Smallest fix:**
- A1-A3, A5: in hep-root, check every length read from the file against the source size before `vec![0; len]` (`file.rs:211`, `file.rs:238`, `source.rs:25`). `RootFile::open` already knows `size`.
- P1: `if key_len > raw.len() { return Err(...) }` before `tree.rs:314`.
- P2: check `to*width <= basket.data.len()` (with `checked_mul`) before `bulk.rs:99`.
- A4: see G1 in step 3.
- In combine-fit, `read_rooworkspace` could also check `key.nbytes <= file size` before `read_object` (`src/workspace/mod.rs:117`).

## Step 3: counts and lengths read from the file that size an allocation or a loop (`streamer.rs`, `graph.rs`)

**Level:** READ, with RUN evidence where the fuzzer reached a site.

`streamer.rs` checks everything I found. Every count goes through `read_count` (`src/workspace/streamer.rs:1969`, which rejects negative values), is compared with `c.remaining()` before `Vec::with_capacity`, and is charged against an allocation budget of 64 bytes per buffer byte plus 2 MiB (`streamer.rs:40-43`, `charge`/`charge_n` at `:673-688`). Checked sites:
`:1002-1010` (fixed array of objects; length comes from the streamer element; capacity is `n.min(remaining)` and the loop checks remaining bytes and charges on every iteration), `:1087` (basic arrays, `n*width <= remaining`), `:1217` (member-wise collections), `:1324`/`:1356` (STL map/sequence), `:1411` (counter-sized object arrays), `:1478` (TList), `:1521` (TObjArray), `:1550` (TRefArray), `:1592` (TArray*), `:1666` (TMatrixTSym: checks the triangle against remaining/8 and allocates rows² doubles, at most about 2x the remaining bytes, all charged), `:1735` (RooLinkedList), `:1802` (class/relation name sections), `:1910`/`:1930` (TBasket offsets via `skip`, buffer via `bytes(n)`, both bounded by the cursor). String lengths are bounded by `hep-root-0.4.0/src/cursor.rs:69-76,119-125`. None of the L1-L4 events landed in `streamer.rs`.

`graph.rs` has 3 unchecked sites (all in combine-fit):

| # | site | count from the file | check present | reached by the fuzzer? |
|---|---|---|---|---|
| G1 | `src/workspace/graph.rs:49-61` `RooBinning::edges` (`Vec::with_capacity(nbins+1)` and a loop of `nbins` iterations) | `RooUniformBinning::_nbins` (`graph.rs:636`), `RooBinning::_nbins` when there are no boundaries (`:643`, `:664-665`), `RooRealVar::fitBins` when `_binning` is absent (`:609`), carried through `RooLinTransBinning` (`:699`) | only `nbins >= 0` | **yes**: all 36 L3 events, via `extract_data_hist` `graph.rs:1911`. Other callers: `graph.rs:1047` (RooParametricShapeBinPdf fallback), `src/workspace/compile.rs:3353` |
| G2 | `graph.rs:1694` and `:1706` `Vec::with_capacity(n_entries)` in `extract_inline_tree_dataset` | inline `TTree::fEntries` (an i64, `graph.rs:1675`) | only `>= 0`. At 2^61 or more this is a `capacity overflow` panic rather than a refused allocation | **yes**, in the extra ROOT-5 L3 run (48 oversized requests, 6 `capacity overflow` panics); not reached with the 6 ROOT-6 fixtures, which have no inline tree |
| G3 | `graph.rs:1641` `idx_col.extend(repeat_n(cat_idx, sub.num_entries))` in the RooCompositeDataStore merge | `num_entries` of each sub-store, equal to the unchecked inline `fEntries` (`graph.rs:1759`) | none | no (the fixtures and the real corpus contain no RooCompositeDataStore, see step 5) |

Related, not an allocation: `extract_inline_tree_dataset` returns `num_entries = fEntries` (`graph.rs:1759`) and uses it as `sum_weights` when the dataset is unweighted (`:1749`), even when the decoded columns are shorter. A wrong `fEntries` therefore gives a dataset whose entry count disagrees with its columns, and the decoder does not report an error.

**Smallest fix (G1):** in `extract_binning` and `extract_var`, reject `nbins` above a sane cap (for example 10^7) or above `remaining` bytes, or have `RooBinning::edges` return `Result` and check the cap. **(G2/G3):** clamp `n_entries` to the number of values the inline baskets actually hold (sum of `fNevBuf`), or reject `fEntries` above `buffer_len`; set `num_entries = columns[0].len()`.

## Step 4: class-coverage probe over all real inputs

**Level:** RUN

```
(find <scratch>/work/b1b/real -type f -name '*.root'; find <scratch>/work/b1c/dl <scratch>/work/b1c/dl_cern <scratch>/work/b1c/dl_src -type f -name '*.root') | sort > allroot.txt
../ext_b1dec_run_probe.sh          # one `ext_b1c_probe ws <file>` process per file, 120 s alarm
python -I ../ext_b1dec_hdr.py / ../ext_b1dec_streamers_all.py   # ROOT version + streamer list via uproot
python -I ../ext_b1dec_analyze.py ; python -I ../ext_b1dec_tables.py
```
Full tables (i), (ii) and (iii): `outputs/b1dec_coverage_tables.txt` (701 lines, one row per file x workspace).

**(iii) Totals**
- Inputs: **604 `.root` files (575 distinct by md5)**. 570 contain at least one RooWorkspace key, 32 have none (TH1/TTree shape files), and 2 cannot be opened by hep-root (see below).
- ROOT versions of the workspace files: **5.22/00 to 6.40/04, 17 distinct versions**. Eleven files are 6.40/04, newer than the "6.37" in the earlier note.
- **Decode: 618 of 618 (file, workspace) pairs OK; 585 of 585 after deduplication by (md5, workspace).** There are 0 decode errors and 0 panics. The 2 non-OK objects in the earlier "64 of 66" figure are not decode failures of a workspace. The only files that fail are `dl_cern/kbtss-zma25_x/datacards/input/datacard_{ele,mu}.root`, which contain only TH1D: hep-root refuses them at open (`header says the file ends at 2.8e14`). Their header fVersion is 0xFFC3EA00, and `hep-root-0.4.0/src/file.rs:499-502` treats any `version >= 1_000_000` as a 64-bit header, while uproot reads them. This is a hep-root robustness issue and does not affect workspaces.
- **Compile (`compile_workspace`, default options): 75 of 618 OK (63 of 585 deduplicated).** The total is dominated by 456 copies of `workspace_signal` (dl_cern/bde8k-b0d65_x), whose only error is `contains no datasets or data_hists`. Without them: **75 of 162 OK, or 63 of 129 deduplicated**, across 114 files (90 unique).
- Of the 63 deduplicated compile successes, **only 1 workspace has a ModelConfig**. The other 62 compiled a PDF/dataset pair that `compile_workspace` picked automatically (for example `bkg_ttbar` in `hzz4l_4muScorr.145.0.input.root`, or `CR1_hzz` against `CR1_data_obs` in `shapes_0L.root`), and **13 of them evaluate to NLL(initial) = inf**. Most of these files are shape inputs meant to be used through a datacard, so "compile OK" here does not mean the analysis model was reproduced. Nine compile successes come from workspaces whose graph contains unsupported nodes that the chosen PDF does not reach (RooFFTConvPdf, RooBifurGauss, RooParametricStepFunction).
- Compile errors after deduplication, by kind: 460 no data in the workspace, 7 no PDFs, 24 unsupported `RooRealSumPdf` (CMSHistFunc/CMSHistErrorPropagator workspaces), 6 `FastVerticalInterpHistPdf2D`, 5 `RooPoisson`, 5 `RooModZPdf`, 2 `RooFermi`, 2 `RooParametricHist`, 1 `RooBifurGauss`, 5 `BinnedParametricData bin N count must be finite >= 0, got -3.7e-4...` (slightly negative data_hist bins in `shapes_RooMultiPdf.root` w45/47/49/51/53), 4 `cannot split single RooDataHist across 14 simultaneous channels`, 1 unresolved function. Every error is a clean `Err` with text.

**(ii) Unsupported C++ classes** (graph nodes decoded as `RooPdfDef/RooFuncDef::Unsupported`):

| class | files | distinct files | workspaces | objects | named in a compile error |
|---|---|---|---|---|---|
| CMSHistFunc | 24 | 24 | 24 | 1,056 | 0 |
| CMSHistFuncWrapper | 24 | 24 | 24 | 1,056 | 0 |
| RooHistFunc | 6 | 5 | 11 | 780 | 0 |
| RooSpline1D | 8 | 4 | 26 | 456 | 0 |
| RooPoisson | 31 | 30 | 31 | 277 | 6 |
| RooUniform | 3 | 3 | 3 | 104 | 0 |
| RooRealSumPdf | 26 | 26 | 26 | 98 | 24 |
| CMSHistErrorPropagator | 24 | 24 | 24 | 96 | 0 |
| RooParametricHist | 8 | 6 | 8 | 72 | 3 |
| FastVerticalInterpHistPdf2D | 1 | 1 | 6 | 48 | 6 |
| RooGamma | 3 | 3 | 3 | 30 | 0 |
| RooFFTConvPdf | 7 | 5 | 7 | 23 | 0 |
| RooRelBWUFParam | 4 | 3 | 4 | 20 | 0 |
| RooBifurGauss | 7 | 5 | 7 | 14 | 2 |
| RooModZPdf | 2 | 1 | 10 | 10 | 10 |
| RooSumTwoExpPdf | 2 | 1 | 10 | 10 | 0 |
| RooFermi | 3 | 2 | 3 | 9 | 3 |
| RooStats::HistFactory::FlexibleInterpVar | 2 | 2 | 2 | 6 | 0 |
| RooParametricStepFunction | 1 | 1 | 1 | 6 | 0 |
| RooggZZPdf_v2 / RooqqZZPdf_v2 | 1 | 1 | 6 | 6 each | 0 |
| RooggZZPdf / RooqqZZPdf | 4 | 3 | 4 | 4 each | 0 |
| RooCB / RooRelBW | 3 | 2 | 3 | 3 each | 0 |
| ParamHistFunc | 2 | 2 | 2 | 2 | 0 |

26 classes in total. "Named in a compile error" is 0 for most classes because compile stops at the first unsupported node, usually its parent (for example RooRealSumPdf over CMSHistFunc), or because the workspace fails earlier for lack of data.

Replacements for the earlier rough figures: "57 files of ROOT 5.22-6.37 decode with 64 of 66 objects OK" becomes **570 workspace files of ROOT 5.22/00-6.40/04, with 618 of 618 workspace objects decoded (585 of 585 unique)**. "About 55 of about 127 compile attempts" becomes **75 of 162 workspace compile attempts outside the 456 `workspace_signal` clones (63 of 129 unique), 1 of which uses a ModelConfig**. Datacard-level compiles (`ext_b1c_probe card`) were not re-run; see "Not done".

## Step 5: RooCompositeDataStore

**Level:** RUN (search) + READ (code)

I listed the streamers of all 604 files with uproot (`../ext_b1dec_streamers_all.py`): **no file contains a `RooCompositeDataStore` streamer**, so no real file among the downloads uses one. SNAP also contains no fixture or test that mentions the class (`grep -rl RooCompositeDataStore` over SNAP outside `target/` finds only `src/workspace/graph.rs`). The decoding branch `graph.rs:1580-1660` is therefore **untested against any input**. What I see on reading it:
- the columns of the sub-stores are merged **by position** (`merged_cols.iter_mut().zip(sub.columns)`, `graph.rs:1627-1629`), not by observable name. If two sub-stores list their observables in different orders or numbers, their columns are mixed silently or come out with different lengths;
- `observables` comes from the first non-empty sub-store only (`:1623-1626`);
- the index column grows by `sub.num_entries`, which is unchecked (G3 above);
- recursion is limited to `depth < 8`.
I could not check the result: there is no real input, and ROOT is not available to make one.

## Step 6: decoded values checked independently against uproot

**Level:** RUN. Output: `outputs/b1dec_value_xcheck.txt`.

Files: ROOT **5.27/06** (`f02 simple-shapes-RooDataHist.root`, `f08 hgg_8cats.inputbkg.root`), **6.22/09** (`f20 parametric-analysis-datacard-input.root`), **6.30/07** (`f28 shapes_RooMultiPdf.root`, 10 workspaces).
- **Variables** (value, error, constant flag, uniform binning lo/hi/nbins): the earlier independent Python streamer scan (`b1b/scripts/pyscan.py`, which uses uproot only to decompress) was re-run on these 4 files: **147 of 147 RooRealVars agree, 13 of 13 workspaces OK, 0 count or name mismatches**. The earlier all-file run (`b1b/probe_out`) gives 1,409 variables with 0 value mismatches. Its 4 "var_mismatch" entries are only `NOTE binning class RooBinning not cross-checked` (variable-width binning is not compared by pyscan).
- **Histogram contents:** the 8 RooDataHists of `f02` (ROOT 5.27) compared with the TH1Fs of the sibling file `simple-shapes-TH1.root`, read with uproot: **80 of 80 bins identical (max |diff| = 0), bin edges identical**. sumw2 was not comparable: the source TH1 `data_obs` has an fSumw2 with bin 0 = 0, while the RooDataHist carries sumw2 = w. That difference is in the inputs, not the decoder.
- **Dataset and RooDataHist arrays**, searched byte for byte in the payload that uproot decompresses (`../ext_b1dec_bytesearch.py`): f20 `data_obs.m` (567 doubles, RooVectorDataStore) was found as one contiguous big-endian run preceded by int32 567. f28 w46 `data_cat0_ggh` (800 weights) was found. In f08 all 9 `databinned_*` weight arrays (120 each) were found.
- **Inline ROOT-5 TTree datasets** (f08, 9 datasets, 16,114 events): each Rust column is covered exactly by contiguous runs of 501 events (one TBasket each) in the payload, and **histogramming each Rust column with the edges of the matching `databinned_*` RooDataHist reproduces that RooDataHist exactly (max |diff| = 0, sums 479 ... 8,057)**.
Result: **no value disagreement found**. Limits: the byte search confirms values and their order but not which field they belong to; variable-width RooBinning edges were checked only indirectly (f08 histogram test).

## Step 7: classes named in the review brief

**Level:** RUN (probe over the real corpus) + READ

| class | status in v0.6.0 | evidence |
|---|---|---|
| `CMSHistFunc` | **clean error** (decoded as an `Unsupported` node; compile fails at its parent `RooRealSumPdf`) | 24 real files (SMP-24-019 `workspace_fm*_run2.root`, 1,056 objects): `unsupported RooFit PDF ... of C++ class 'RooRealSumPdf'` |
| `CMSHistErrorPropagator` | **clean error** (same path) | same 24 files, 96 objects |
| `RooParametricHist` | **clean error** | 8 files (6 distinct), 72 objects. `shapes_RooParametricHist.root` and `param_ws.root`: `unsupported RooFit PDF ... 'RooParametricHist'` (2 distinct workspaces). The other files fail earlier (no data) |
| `RooSpline1D` | **unsupported**, a clean error only if reached | 8 files (4 distinct, YR4/YR5 BR and XS workspaces, 456 objects). These workspaces contain no PDF, so compile stops with `contains no PDFs`. A reached RooSpline1D gives `unsupported RooFit function ...` (`src/workspace/compile.rs:1997-2003`, `:1780`) |
| nested `RooAddition` / `RooProduct` | **supported** (`graph.rs:1165-1175`, both lists of `_compRSet`/`_compCSet`) | 3 real ROOT-5 workspaces using them compile and give a finite NLL (`simple-shapes-UnbinnedParamNorm`, `toy-gg-mh140`, `hgg140-shapes-combined-Unbinned.crop`). Deeper nesting (toy-WW*, 98 Addition / 380 Product) decodes but compile stops at `RooPoisson`. **Numerical correctness was not compared with ROOT** (ROOT is not available). Note that `_compCSet` category factors are appended as ordinary factor names |
| `RooCompositeDataStore` | **implemented, not tested**: no real or fixture file (step 5) | READ concerns in step 5 |

No class in this list gave a silently wrong result in the corpus. The one silent behaviour I found is at the model level (step 4): without a ModelConfig, `compile_workspace` picks a PDF and a dataset itself and reports OK.

## Not done
- Datacard-level compiles (`ext_b1c_probe card`, the 85-line `b1c/probe_cards_all.txt`) were not re-run, so the earlier "about 127 compile attempts" may have included them. My figures cover `compile_workspace` only.
- I did not triage the 17,523 + 26,198 "ok, values differ" and 4,048 + 5,578 "ok, structure differs" fuzz outcomes, or the 34 L4 `ok_where_pristine_errs` cases. These are not defects by themselves, but a wrong-value result that a ROOT-side check would reject could hide among them.
- The fields driving A5 and P2 were inferred from the hep-root code and the call path, not decoded byte by byte in the twin file.
- I made no attempt to fix or patch any code (read-only audit).
- RooCompositeDataStore: no input exists, and without ROOT I could not make one, so its decoding was checked by reading only.
- Numerical correctness of nested RooAddition/RooProduct (and of the models that compile) against ROOT/Combine was not checked: ROOT is unavailable.
- Value cross-check (step 6): variable-width `RooBinning` edges were not compared directly against an independent reader, and sumw2 was not compared. RooCategory states and ModelConfig sets were not compared.
- The 29 duplicate files (604 paths, 575 distinct md5) and the 456 `workspace_signal` clones were run and are reported in the tables as they are; they were not filtered from the per-file table (i).
