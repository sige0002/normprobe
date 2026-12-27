# Comparing the numerical paths

The fastest run here used OpenTau with three workers. NormProbe reproduced
the pinned OpenPI numbers. Changing how the same rows were split between
files changed which estimator came closer to the empirical quantiles.

Both studies use the [same transfer-cube data](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/tree/6a43d500f101255823a9d2b9dc244eeb01a2cd31).
They answer different questions and use different transforms.

## Can the report distinguish two shipped assets?

[OpenPI PR 1026](https://github.com/Physical-Intelligence/openpi/pull/1026)
proposes a read-only compatibility report. Its [CLI](https://github.com/Physical-Intelligence/openpi/blob/1bcc9fc33eb36dc09356610e87be7a4c33dd00e8/scripts/check_norm_stats.py)
loads the training config, supports RLDS and LeRobot, and can count
nonfinite inputs. NormProbe uses explicit local assets, a smaller set of
transforms and rejects nonfinite vectors.

[This comparison](compare_report.py) calls the PR's [analysis and formatting functions](https://github.com/Physical-Intelligence/openpi/blob/1bcc9fc33eb36dc09356610e87be7a4c33dd00e8/src/openpi/training/norm_stats_report.py)
on the same float64 arrays used by NormProbe before normalization. It
bypasses the PR's loader, config lookup and default sample limit. The test
rebuilds the arrays with the official ALOHA transform and checks all
280,000 state and 14 million action values for exact equality. It measures
report coverage only.

| Asset, fixed π0 simulation profile | Input / stored axes | PR fraction outside action q01–q99 | NormProbe fraction outside action q01–q99 | NormProbe action values with absolute z-score above 3 |
| --- | ---: | ---: | ---: | ---: |
| π0 simulation | 14 / 32 | Unavailable | 9.665% | 54,721 |
| π0 pen | 14 / 32 | Unavailable | Unavailable | 4,547,807 |
| π0.5 base Trossen | 14 / 14 | 37.108% | 37.108% | 4,513,033 |
| Simulation, first 14 axes in memory | 14 / 14 | 9.665% | 9.665% | 54,721 |
| Pen, first 14 axes in memory | 14 / 14 | Unavailable | Unavailable | 4,547,807 |

The PR requires equal widths for its quantile metric. The pen file also
lacks quantiles, so removing padding alone cannot produce that metric.
Where the PR computes a fraction, the two raw quantile checks agree
exactly. NormProbe also evaluates the z-score used by this π0 profile.
The π0.5 file is a width control under that same π0 profile. It does not
represent a π0.5 run. See the [state and action rows](report-pr1026.csv)
and [inspection limits](inspection.md). Blank CSV cells mean unavailable.

## How fast are delta statistics on the same rows?

This is a separate **custom** task on the raw 14-axis vectors. All methods
use 20,000 anchors in 50 episodes, offsets 0–49, and 61,250 repeated
terminal actions. They subtract the anchor state on axes 0–5 and 7–12,
keeping both grippers absolute. No ALOHA joint or gripper conversion is
applied. The three files have 9,200, 9,200 and 1,600 rows, each ending at
an episode boundary.

| Method | Process median (range), s | After top-level imports, s | Values over 1e-6 from OpenPI | Max absolute empirical quantile error |
| --- | ---: | ---: | ---: | ---: |
| OpenTau, 3 workers | 0.585 (0.577–0.637) | 0.384 | 56 / 112 | 0.144525 |
| OpenTau, 1 worker | 0.908 (0.887–1.055) | 0.698 | 56 / 112 | 0.144525 |
| NormProbe | 0.976 (0.939–1.054) | 0.680 | 0 / 112 | 0.001551 |
| PyArrow + OpenPI RunningStats | 1.384 (1.371–1.498) | 1.188 | Reference | 0.001551 |

[OpenTau](https://github.com/TensorAuto/OpenTau/blob/64544b98711534f14c1ba714672e0c490e589063/src/opentau/datasets/delta_action_stats.py#L449-L676)
uses a range pre-pass, float64 arithmetic and [count-weighted per-file quantiles](https://github.com/TensorAuto/OpenTau/blob/64544b98711534f14c1ba714672e0c490e589063/src/opentau/datasets/compute_stats.py#L332-L491).
The single-worker run executes inline. The three-worker run uses a process
pool. Both produced identical results. The control feeds two projected
columns to [OpenPI RunningStats](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/shared/normalize.py)
using known episode lengths. NormProbe reads six columns and validates
layout and timing. Both use ordered float32 batches of 32 anchors and
matched all 112 numbers exactly in every measured run.

**One-file control.** Combining the same rows into one temporary file
bypassed OpenTau's cross-file merge. Its largest quantile error fell to
**0.000627**, below NormProbe's **0.001551**. NormProbe's output stayed
identical. File layout matters for this comparison. The independent
reference computes all 56 linear quantiles with NumPy over the same
windows using float64 subtraction. Each maximum spans axes with different
physical units. It does not measure application impact.

[Raw timings](delta-times.csv) cover eight rounds with one unmeasured
warm-up per method and balanced run order. Each method ran in a fresh
process on the same shared Linux aarch64 host, CPU affinity 12–19, warm
file caches. Wall times include startup, numerical work, writing the same
JSON fields and exit. The second timer starts after top-level imports.
Downloads, hash checks, temporary module preparation and output comparison
are excluded. The final two rows are untimed one-file controls. No result
uses a persistent statistics cache or measures training.

## Reproduce

From a clone with Python 3.11, use an isolated environment and substitute
available CPU IDs. Both commands download the [pinned inputs](inspection-pins.json)
and run selected functions from pinned, SHA-256-verified Python sources.
The scripts omit unrelated imports, use simple containers for OpenPI
statistics and skip training loaders. Review the source before opting in.

```sh
python -m pip install . numpy==1.26.4 pyarrow==20.0.0 requests==2.34.2
python bench/compare_report.py bench/work/cache --upstream > report.csv
PYTHONDONTWRITEBYTECODE=1 ARROW_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  taskset -c 12-19 python bench/compare_delta.py bench/work/cache --upstream --rounds 8 > times.csv
```

The exact match applies to the pinned NumPy environment. In a [separate
one-round check](delta-portability.csv) with Python 3.12, NumPy 2.5.5 and
PyArrow 27.0.0 the upstream histogram used different bin edges. Against
that build of OpenPI, NormProbe matched 56 of 112 numbers exactly and a
single value differed by more than 1e-6 (maximum difference 0.000514).
NormProbe preserves the NumPy 1.26.4 convention. Reproduce with the second
environment and `--rounds 1`, then compare the non-timing columns.

## Match the local OpenPI calculation

Use `--estimator openpi-native` for the NumPy scalar and histogram grid
behavior installed in your environment. This follows OpenPI's initial
1e-10 padding and its unpadded grid changes. Very close observations can
land in different bins after a change of NumPy version.

Using `--native --rounds 4` on the second command above, all 112 values
agreed exactly with the local OpenPI control in each of four rounds in
both environments. This also held after the one-file merge. The measured
quantile error relative to the empirical values remains around 0.00155.

- [Python 3.11, NumPy 1.26.4, PyArrow 20](native-numpy-126.csv)
- [Python 3.12, NumPy 2.5.5, PyArrow 27](native-numpy-25.csv)

These follow-ups test numerical compatibility. They were run during
other CPU workloads, so compare wall times using the original balanced
eight-round measurement above.
