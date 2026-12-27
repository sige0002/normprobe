# What was measured

## Motivation and baselines

OpenPI users reported long preprocessing times for [a 100-episode collection](https://github.com/Physical-Intelligence/openpi/issues/688) and [a larger run](https://github.com/Physical-Intelligence/openpi/issues/504). Those historical reports motivated the experiment. All timing numbers below come from our runs.

The [π0 paper](https://arxiv.org/html/2410.24164v1) describes predicting windows of future actions. [π0.5](https://arxiv.org/html/2504.16054v1) uses the 1% and 99% per-dimension quantiles for action scaling. The [training configs](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py) determine the actual horizons, frame transforms and masks used in this benchmark. These papers motivate checking the final inputs. They do not establish any training benefit for this tool.

[OpenPI PR 1028](https://github.com/Physical-Intelligence/openpi/pull/1028) already skips video decoding. [PR 1100](https://github.com/Physical-Intelligence/openpi/pull/1100) also supports process-level parallelism, so we ran that stronger baseline. [OpenTau](https://github.com/TensorAuto/OpenTau/blob/64544b98711534f14c1ba714672e0c490e589063/src/opentau/datasets/delta_action_stats.py) has column-based delta statistics and aggregation. [GigaBrain](https://github.com/open-gigaai/giga-brain-0/blob/main/scripts/compute_norm_stats_fast.py) also includes fast statistics. See [the separate OpenTau benchmark and OpenPI reporting comparison](alternatives.md). The GigaBrain comparison is source-only. NormProbe focuses on reproducing one pinned OpenPI estimator in batch order and verifying existing files while reading only selected columns from the Hub.

## Numeric-only control

The large gap against the default OpenPI command includes the cost of the training input pipeline, image handling and imports. We isolated that effect on the pinned ALOHA sim v2.1 fixture. [A short, independent program](numeric_control.py) projects just state and action, vectorizes the ALOHA conversion, clips future indices within each of 50 known 400-frame episodes, and calls the **unmodified OpenPI RunningStats** in 625 ordered batches. It skips the other four columns, layout validation and audit diagnostics. It assumes this one fixture. All methods produced exactly the 112 JSON values in [the reference](expected/pi0_aloha_sim.json) on every measured run.

| Method | Process median (min–max) | Median after imports |
| --- | ---: | ---: |
| PyArrow + OpenPI RunningStats | 1.821 s (1.794–1.853) | 1.476 s |
| [Earlier NormProbe](https://github.com/sige0002/normprobe/tree/801359e21499b6e5699e1b7857819df3aa3ba0a2) | 1.807 s (1.794–1.865) | 1.525 s |
| NormProbe with direct bin counting | 1.404 s (1.388–1.424) | 1.114 s |

[Raw timings](paired.csv) cover six rounds in rotated order after one unmeasured warm-up per method. Jobs ran sequentially in fresh processes on the same Linux aarch64 host with Python 3.11, CPU affinity 12–19, OMP and OpenBLAS threads set to one. Process time includes Python startup and exit. Both timers include Parquet reads and JSON writing. Caches were warm. The optional empirical quantile audit was disabled. The earlier package and control have overlapping times. The new package used 23% less process time than the control in this test. Neither the speed difference nor the rank is a general bound. A custom implementation can also adopt the same binning optimization.

The revised estimator counts short batches via binary search and large ones using arithmetic on the uniform grid with edge corrections. Rebinning still follows the pinned estimator. [Tests](../tests/test_stats.py) include repeated edges, nearly constant axes and both endpoints. The new code also rechecked all five fixture outputs at zero tolerance, including the two prefix datasets, with the empirical audit enabled.

### Audit cost and a faster alternative

For a new asset that **does not have to reproduce OpenPI**, computing moments and empirical quantiles directly was faster than all three compatible paths on this input. The [direct baseline](cost.py) uses just the [two numeric columns](control_input.py), the known 400-row episode boundaries, all the same future windows and endpoint repetition. It expands and partitions one contiguous action axis at a time. This avoids an expensive dense matrix of windows. The means and population standard deviations use float64 reductions. The linear quantiles use the observed float32 values. It skips schema validation and assumes the layout and transformation of this one fixture.

| Method | Process median (min–max) | Median peak RSS | Values over 1e-6 from OpenPI |
| --- | ---: | ---: | ---: |
| Direct NumPy moments and quantiles | **0.730 s** (0.726–0.747) | 152.1 MiB | 58 / 112 |
| NormProbe | 1.383 s (1.365–1.409) | **123.7 MiB** | 0 / 112 |
| NormProbe with empirical audit and report | 1.507 s (1.489–1.527) | 182.6 MiB | 0 / 112 |
| PyArrow + OpenPI RunningStats | 1.803 s (1.779–1.828) | 164.2 MiB | 0 / 112 |

These are [eight additional rounds](cost.csv) on the same v2.1 fixture, host and CPU set. After one warm-up per method, each method appeared twice in each position across eight rounds. Timing covers fresh process startup through exit, including JSON output. Linux peak resident size is the child process's `ru_maxrss` queried after writing the files, converted from KiB to MiB. Output validation runs in the parent outside the timed interval. Different dependencies also affect memory. No extrapolation to a different machine or dataset is implied.

All 56 empirical q01/q99 values in every audit matched the direct calculation exactly. The direct output differs from the saved reference by up to 0.00430681. The three compatible methods matched all 112 reference values exactly. The audit cost about 0.124 s and 59 MiB extra comparing medians. For this fixture the audit found that even an exact match has an action q99 error above 0.004. [An optional CLI limit](../README.md#check-the-quantiles-as-well-as-the-file) can block writing such an asset. This does not establish any effect on a trained policy.

Run alongside the paired study in the same Linux environment, after setting up OpenPI and the fixture below.

```sh
PYTHONPATH="$PWD/up/src" ARROW_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  taskset -c 12-19 python "$PROJECT/bench/cost.py" ds/lerobot/aloha_sim_transfer_cube_human \
  --rounds 8
```

### Pipeline cross-check

In [another run](reference-repeat.csv) of the **full** pinned OpenPI command we got 112/112 matches again, taking 641.66 s wall time. PR 1100 took 32.45 s with one process and 20.08 s with four. Two numbers differed by over 1e-6 from main in the former and 37 in the latter. The three `keep-counts` runs matched the single-process PR exactly. These pipeline measurements include startup, each OpenPI setting ran once, and other workloads shared the machine. Host load and caching varied. Use the paired study for the numeric-only comparison.

### Reproduce the paired trials

After completing the upstream setup below, run from `bench/work`. Substitute available CPU IDs. The paired runner reads this revision from source and imports OpenPI from the pinned checkout. The earlier revision is optional.

```sh
mkdir previous
git -C "$PROJECT" archive 801359e21499b6e5699e1b7857819df3aa3ba0a2 src | tar -x -C previous
PYTHONPATH="$PWD/up/src" ARROW_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  taskset -c 12-19 python "$PROJECT/bench/paired.py" ds/lerobot/aloha_sim_transfer_cube_human \
  --previous-src previous/src --rounds 6
```

The histogram approximation can be substantially wrong even when every stored number agrees. The [two-batch regression](../tests/test_stats.py) streams 16 zeros, 32 ones and 16 twos. The default histogram loses 16 entries and returns q01 = 0.9996. The empirical q01 is zero. `--audit-quantiles` evaluates the discrepancy on the retained vectors without changing the training asset.

## Earlier pipeline results

Linux aarch64, CPU, CPython 3.11.14, NumPy 1.26.4, PyArrow 20.0.0, Torch 2.7.1, JAX 0.5.3, PyAV 17.0.0. Each local time starts in a fresh interpreter just before importing the implementation and ends after writing JSON. Network, installation and Python interpreter startup are excluded. Defaults include two PyTorch loader workers on the main branch. PR 1100 used `--skip-video-decoding`. Its four-process branch internally uses zero loader workers per process.

| Configuration | Source subset | OpenPI | PR 1100, one process | PR 1100, four processes | NormProbe median | Unequal values vs main |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pi0_aloha_sim | 50 episodes, 20,000 frames, v2.1 | 470.11 s | 29.98 s | 18.69 s | 1.319 s | 0 of 112 |
| pi0_libero | first 6 episodes, 1,646 frames, v2.0 | 16.33 s | — | — | 0.321 s | 0 of 60 |
| pi05_libero | same subset | 17.29 s | 19.02 s | — | 0.248 s | 0 of 60 |
| pi0_aloha_pen_uncap | first episode, 300 frames, v2.0 | 19.59 s | 21.16 s | — | 0.259 s | 0 of 112 |
| pi05_aloha_pen_uncap | same subset | 18.75 s | — | — | 0.240 s | 0 of 112 |

[Raw timings](timings.csv) contain three NormProbe runs per row and one run per measured upstream setting. Dashes indicate unmeasured cases. Jobs shared a host, some overlapped, and the OS and Arrow caches were not flushed. These are indicative wall times. Small slices emphasize import and worker startup. Main includes the normal image and video path. An additional single-process PR run with zero loader workers took 29.93 s on the full simulation case. Training throughput was not measured.

The [five reference files](expected) were generated by the pinned OpenPI entry point. All values in all three local NormProbe runs matched their corresponding reference as parsed JSON numbers, without rounding for the comparison. A second estimator check against the three single-process PR outputs also had zero differing numbers with `--estimator keep-counts`. On the simulation case, the default estimator differed from that PR in two entries by up to 0.004435. With four PR processes, 37 numbers differed from main by over 1e-6. The PR adjusts histogram handling and merges process-local estimates. The [count loss report](https://github.com/Physical-Intelligence/openpi/pull/1041) explains why the original behavior matters for reproducing a previously saved file.

## Network results

[Raw network data](network.csv) count payload bytes consumed by the reader. The larger of the two byte totals below includes dataset metadata, listing and commit lookup. Request counts include redirects. These figures exclude headers, transport overhead and unread redirect bodies. The tool can read bytes adjacent to the selected columns when combining ranges.

| Dataset | Parquet sizes | Parquet bytes read | All payload bytes | HTTP requests |
| --- | ---: | ---: | ---: | ---: |
| [ALOHA pen](https://huggingface.co/datasets/physical-intelligence/aloha_pen_uncap_diverse/tree/e82d8b40b8ac66c0b40273dd80a077dfc40b732e), full | 72,113,570,581 | 4,415,591 | 4,460,811 | 1,480 |
| ALOHA pen, prefix of 1 | 576,308,575 | 35,586 | 80,806 | 16 |
| [LIBERO](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f), prefix of 6 | 197,284,413 | 175,405 | 719,613 | 65 |
| [ALOHA simulation](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/tree/6a43d500f101255823a9d2b9dc244eeb01a2cd31), full v3 | 2,261,480 | 2,261,480 | 2,265,352 | 16 |

The full pen dataset took 142.83 s with six workers and 65.96 s in a later five-worker run, including saving the projected columns for the independent check. Cache and network conditions were uncontrolled. Both runs returned identical statistics. [whole.py](whole.py) tests those 36,900 frames against the actual upstream AlohaInputs, DeltaActions and RunningStats with an independent window loop. It reuses the projected columns and supplies a dummy camera to the transform. This check found zero differences across 112 values. The full image loader comparison was limited to the first pen episode. Across the two transfer cube versions, the v3 run matched the v2.1 main reference exactly.

[HfFileSystem with PyArrow](hfpeer.py) requested the same six columns from the first pen file. With huggingface-hub 0.32.3 and default read-ahead, the 17 range fetches returned 63,042,959 bytes. With `cache_type="none"`, 19 range fetches returned 90,405 bytes. The corresponding NormProbe result is **35,586** Parquet bytes. Compare only Parquet payloads across implementations. The number of HF range fetches does not include metadata or redirects. Pre-existing Parquet projection already avoids most of the file.

## Reproduce

A quick check needs only the NormProbe dependencies. Start in the repository root.

```sh
python -m pip install .
normprobe hf://lerobot/aloha_sim_transfer_cube_human \
  --revision 6a43d500f101255823a9d2b9dc244eeb01a2cd31 --profile pi0_aloha_sim \
  --check bench/expected/pi0_aloha_sim.json --atol 0
normprobe hf://physical-intelligence/aloha_pen_uncap_diverse \
  --revision e82d8b40b8ac66c0b40273dd80a077dfc40b732e --first-files 1 \
  --profile pi0_aloha_pen_uncap --check bench/expected/pi0_aloha_pen_uncap.json --atol 0
```

### Optional upstream environment

Use a new directory. The example uses CPU builds on Linux aarch64. Upstream dependencies can be large on other platforms. Review the pinned sources and data licenses first. The tokenization asset is loaded during configuration even though the statistics pass does not tokenize prompts.

```sh
export PROJECT="$PWD"
mkdir -p bench/work
cd bench/work
uv venv --python 3.11 v
. v/bin/activate
git clone -q https://github.com/Physical-Intelligence/openpi.git up
git -C up checkout -q 215abfb217dbac7d5f1273282331b9b1866c0479
git -C up fetch origin refs/pull/1100/head
git -C up worktree add --detach ../pr eaa5dd466b27b2bcb508cdeb0e09d67e79f32ed6
git clone -q https://github.com/huggingface/lerobot.git old
git -C old checkout -q 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
uv pip install -r "$PROJECT/bench/reference-requirements.txt" ./up/packages/openpi-client "$PROJECT"
export HF_LEROBOT_HOME="$PWD/ds" HF_HOME="$PWD/hf" OPENPI_DATA_HOME="$PWD/cache"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p cache/big_vision
curl -fsSL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o cache/big_vision/paligemma_tokenizer.model
python "$PROJECT/bench/fixtures.py" sim
export PYTHONPATH="$PWD/up/src:$PWD/up/scripts:$PWD/old"
python "$PROJECT/bench/reference.py" pi0_aloha_sim
python "$PROJECT/bench/profile_cli.py" ds/lerobot/aloha_sim_transfer_cube_human \
  --profile pi0_aloha_sim -o candidate.json
normprobe ds/lerobot/aloha_sim_transfer_cube_human --profile pi0_aloha_sim \
  --check reference/pi0_aloha_sim/lerobot/aloha_sim_transfer_cube_human/norm_stats.json --atol 0
python "$PROJECT/bench/whole.py"
export PYTHONPATH="$PWD/pr/src:$PWD/pr/scripts:$PWD/old"
python "$PROJECT/bench/reference.py" pi0_aloha_sim --skip
python "$PROJECT/bench/reference.py" pi0_aloha_sim --skip --processes 4
normprobe ds/lerobot/aloha_sim_transfer_cube_human --profile pi0_aloha_sim \
  --estimator keep-counts --check pr-1/pi0_aloha_sim/lerobot/aloha_sim_transfer_cube_human/norm_stats.json --atol 0
```

[fixtures.py](fixtures.py) verifies a [hash manifest](fixture-hashes.json) and creates a new dataset directory per fixture. `libero` and `pen` are optional downloads of about 197 MB and 576 MB. They retain the unmodified initial Parquet files and trim the local metadata episode list, counts and train split to the prefix. For the file-system comparison prepare `pen`, then run `python "$PROJECT/bench/hfpeer.py"`. To benchmark another config, restore the main checkout on `PYTHONPATH` and pass its name to [reference.py](reference.py). The wrapper redirects output and disables checkpoint asset lookup while preserving the upstream data reader and transforms. [profile_cli.py](profile_cli.py) uses the same timing boundary for NormProbe. The exact numeric checks reflect these builds and inputs. Other NumPy versions, architectures and upstream config changes can affect floating-point behavior.
