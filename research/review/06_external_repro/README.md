# Reproduction bundle for `06_EXTERNAL_META_REVIEW.md`

Harnesses, inputs and raw outputs behind the results marked RUN, AGENT or COMBINE in the report.
Everything was run against `main` @ `8c8e2ba` (`v0.6.0`). Nothing here is part of the build, and none of
it is maintained code: it is evidence.

## Layout

| Path | Content |
|---|---|
| `findings/<key>.md` | One file per review task: verdict, evidence level, commands and a "Not done" list for each claim. Start here. |
| `ext_<key>_*.rs` | Rust harnesses (see "Running a harness"). |
| `ext_<key>_*.py`, `*_mpmath.py` | Reference calculations and helpers. They need numpy, mpmath or uproot. |
| `<key>_inputs/`, `stat01_card/` | Datacards and shape files used by the harnesses. |
| `outputs/<key>_*.txt` | Raw outputs quoted in the findings. First-round outputs use the prefixes `asimov_`, `bnb_`, `fuzz_`, `b4_`, `stat01_` and `workspace_`. |
| `live/` | Comparisons with real Combine: `scripts/`, `inputs/`, `outputs/`. |

## Keys

| Key | Subject | Report sections |
|---|---|---|
| `p0stat` | `REV-STAT-04`, `REV-STAT-05` | 2.3 |
| `p0diag` | `REV-STAT-02`, `REV-ARCH-01` | 2.2 |
| `p0num` | `REV-NUM-03`, `REV-NUM-04`, `REV-NUM-07` | 2.3 |
| `p0physm` | `REV-PHYS-02`, `REV-PHYS-05` | 2.3 |
| `p0physc` | `REV-PHYS-03`, `REV-PHYS-04` | 2.3 |
| `sweepbugs` | The eight P1 bug claims, `REV-UX-10`, `REV-ARCH-05` | 2.4 |
| `sweepstatus` | Status of every backlog item at `v0.6.0`; code metrics | 5, 7.5 |
| `b1dec`, `b1a` | Workspace decoder: corpus, fuzzing, class coverage | 7.1 |
| `b2asi`, `b2a` | Asimov generator | 7.2 |
| `b3bnb`, `b3a` | Branch-and-bound | 7.3 |
| `b4pdf`, `b4` | PDFs and special functions | 7.4 |
| `b6adopt` | Command-line parity, static builds, Python facade | 7.6 |
| `live` | Everything compared with real Combine | 2.1, 2.2, 2.3, 7.2, 8 |

## Running a harness

Copy the `.rs` file into `examples/` on a checkout of `8c8e2ba`, then

    cargo build --release --no-default-features --example <name>
    ./target/release/examples/<name> <args>

| Harness | Arguments used in the report |
|---|---|
| `ext_p0_stat01` | `stat01_card/card.txt` after `python stat01_card/mk_shapes.py stat01_card/shapes.root` |
| `ext_live_stat01_min` | `<card.txt> <r_lo> <r_hi>`: gradient-free minimum of the crate's own NLL, next to the library fit. Used on `live/inputs/stat01*/card.txt` with ranges `-2 2`, `-1 3`, `0 20`. |
| `ext_live_card_exposure` | `<card.txt> <mass> [n_toys] [seed] [r_lo] [r_hi]`: how many bins of a card can trigger `REV-STAT-01`, and library fit against a finite-difference refinement on background-only toys. |
| `ext_b3a_audit` | `two b_bumps=125:-160 count=gmn1 n_a=6 dfa=0.05` (default-path counterexample); the same with `count=none` (control); `two mh_float=1 mh_init=122 siga=1 sa=150 a_bumps=121:80,130:150 sigb=4 sb=600 b_bumps=130:600 fa=0.34` |
| `ext_b3bnb_main` | See `findings/b3bnb.md` (campaign, guards, profile, timing). |
| `ext_b2asi_lab` | `eps1d <shape> <sigma> 40 1e2,1e4,1e6`; `twod`, `threed`, `binned`, `cond` as listed in `findings/b2asi.md`. |
| `ext_b4_probe` | No arguments; pipe to a file and run `python b4_reference_mpmath.py <file>`. |
| `ext_b4pdf_main`, `ext_b4pdf_grad` | No arguments; then `python ext_b4pdf_ref.py`. |
| `ext_b1a_fuzz` | `replay L3 <ws.root> - 2842 6158 <tmpdir> --random 0 --trace` reproduces the 17 GB allocation request. Replays need `--random 0`. |
| others | See the usage comment at the top of each file and the findings file with the same key. |

## Comparisons with real Combine (`live/`)

The project's Combine oracle is a Docker container. `live/scripts/cmb.sh '<commands>'` runs commands in a
scratch directory inside it with the CMSSW environment set up; edit the three variables at the top for a
different installation. Files go in and out with `docker cp`.

| Result | How |
|---|---|
| Zero-count Barlow-Beeston cards A, B, C | Copy `live/inputs/stat01*` into the container; run `live/scripts/run_stat01_cards.sh combine` there, and `run_stat01_cards.sh <path>/combine-fit combine` on the host. Transcripts: `live/outputs/stat01_cards_*_transcript.txt`. |
| Profile-scan agreement | `live/scripts/cmp_grid.py <combine grid file> <combine-fit grid file>`; outputs `live/outputs/stat01_*grid*.txt`. |
| Narrow-peak Asimov cards | `python3 mk_asimov_ws.py` and `mk_asimov_ws2.py` in the container write `ws_<tag>.root` and `card_<tag>.txt` (copies in `live/inputs/asimov/`). Then `combine -M AsymptoticLimits card_<tag>.txt --run blind -m 125` with each tool. `dump_asimov.py` prints the Asimov dataset Combine saves with `-M GenerateOnly -t -1 --saveToys`. |
| Masked channel | `p0diag_inputs/c/`: copy one of the two shape files to `shapes.root`; `text2workspace.py card.txt --channel-masks`; `combine -M FitDiagnostics ws.root --setParameters mask_SR=1 --saveShapes --saveWithUncertainties --numToysForShapes 2000`; read with `read_fd_mask.py`. For `combine-fit` use the card directly and read with `read_fd_uproot.py`. |
| `--rule Pmu` expected bands (`REV-STAT-03`) | `combine -M AsymptoticLimits live/inputs/count.txt --run blind --rule Pmu -m 125` with each tool, then again with `--cl 0.9`. Transcripts: `live/outputs/stat03_pmu_*.txt`. |
| The repository's showcase cards | The commands of `cms_combine_showcase/run_comparison.sh`. Transcripts: `live/outputs/showcase_*.txt`. |
| Exposure of the real card to `REV-STAT-01` | `ext_live_card_exposure <card> 120 60 777 -5 20`; output `live/outputs/realcard_exposure_60toys.txt`. |
| `[nofloat]` | `p0physc_inputs/a_nofloat.txt`, `a_plain.txt`: `combine -M MultiDimFit <card> --algo singles --redefineSignalPOIs bsys --setParameters r=1 --freezeParameters r`. |
| Composite data store | `mk_composite.py` in the container writes `composite.root`; `ext_b1dec_dsdump composite.root w` decodes it. |

## Not included

- The 604 public `.root` files used for the decoder corpus. `findings/b1dec.md` lists where they came from.
- The real analysis card used for the exposure check in section 2.1 of the report. It lives in the repository's
  own `cms_combine_showcase/` directory and was only read.
- Paths in the outputs were rewritten to `<scratch>`.
