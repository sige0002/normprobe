# Inspect the inputs a checkpoint would normalize

A statistics file can have a compatible shape and still give very large
normalized values. The [OpenPI feature request](https://github.com/Physical-Intelligence/openpi/issues/1025)
describes this fine-tuning decision. The upstream
[guide to statistics](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/docs/norm_stats.md)
explains why reusing an asset can be appropriate. `--inspect` makes the
numerical consequences visible for one dataset and a stated profile.

Use this before choosing between candidate assets. To reproduce a
training file and compare matching schemas, use [`--check`](../README.md)
instead. For errors made by the histogram estimator itself, use
[`--audit-quantiles`](../README.md#check-the-quantiles-as-well-as-the-file).

## Example

For a [one-command public comparison](../README.md), repeat `--checkpoint`
with any of `pi0_aloha_sim`, `pi0_aloha_pen_uncap`, `pi0_libero`,
`pi05_libero` and `pi05_base/trossen`. Each selects one
[versioned statistics file](../src/normprobe/checkpoints.json). NormProbe
checks its SHA-256 and records the URL and response size in the report.
These bytes count toward `--budget-mib`. A checkpoint name does not change
the dataset profile or choose a normalization formula. Keep those fixed
when comparing two statistics files. Local `--inspect` files can share the
same run.

Use local paths to your own statistics, or download the public files in
[inspection-pins.json](inspection-pins.json) with the reproduction command below.

```sh
normprobe cache/sim --profile pi0_aloha_sim \
  --inspect cache/assets/pi0_aloha_sim.json \
  --inspect cache/assets/pi0_aloha_pen_uncap.json --report outcomes.json
```

Each `--inspect` reads a local candidate using the same transformed
inputs. This changes only the statistics. Keep the profile fixed to the
pipeline being tested. Switching profiles may also change action units,
the delta mask, batch size and horizon. When using `custom`, explicitly
add `--normalization zscore` or `--normalization quantile`.

### What the counts mean

The units are **scalar occurrences in training windows**, including
overlap and padding. One action may be used in multiple windows. State
is counted once per complete-batch anchor. The data transform follows
the same supported profiles as statistics generation. Inspection preserves
the [ALOHA adapter's](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/aloha_policy.py#L181-L202)
float64 outputs through [normalization](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L136-L149).
The [training transform order](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/data_loader.py#L167-L174)
matters for gripper values near a threshold. Statistics generation still uses float32 batches.

Inspect `discarded_anchors` and `episodes_without_anchors` before trusting a low
outlier count. Incomplete batches do not contribute new anchors. An excluded
frame can still appear as a future action of an earlier anchor in the same
episode. A short final episode can be completely absent.

- π0 presets default to `(x - mean) / (std + 1e-6)`. The diagnostic
  counts absolute values above 3.
- π0.5 presets default to `2 * (x - q01) / (q99 - q01 + 1e-6) - 1`.
  The diagnostic counts absolute values above 1. A separate count uses
  the unmodified q01 and q99 bounds. The two counts can differ near q99.
- The threshold has no effect on the data or the exit code. These
  formulas do not clip. Outliers alone do not determine if a checkpoint
  transfers, and small counts do not establish correct units, joint
  order, training stability or hardware performance.
- Per-axis reports include the largest absolute response with its sign.
  `anchor` is the global row index. `frame_index` is the anchor frame in
  its episode. `offset` is the horizon index. `source_frame_index` is
  the actual frame after terminal repeat padding. Indexing starts at zero.
- `observed_span_le_epsilon` lists axes whose observed maximum minus
  minimum is at most 1e-6. `scale_le_epsilon` checks the checkpoint
  standard deviation or quantile span before adding epsilon.
  `beyond_by_offset` sums the threshold counts over axes and anchors
  for each position in the prediction window.

A checkpoint may store more axes than the input. Inspection accepts a
trailing block of zeros across all supplied fields, reports its width
and evaluates only the active prefix. This is a conservative subset of
OpenPI's prefix behavior. A nonzero unused suffix could belong to a
different robot, so inspect the source configuration separately. Null
or absent q01 and q99 together are supported for z-score assets.
Missing required keys, nonfinite entries, negative standard
deviations, reversed quantiles and invalid widths produce exit 2.

A zero suffix cannot establish the number or order of active joints. In
particular, a padded eight-axis file could have the same stored width as a
padded fourteen-axis file. Check near-zero scales and the source configuration.
The π0 Trossen asset used by the pen checkpoint also appears under
`pi0_base/assets/trossen`. Its name alone cannot establish which data fitted it.
Inspection never writes a training asset. The optional JSON report uses
the input path strings as keys. Review paths before sharing.

## Pinned results

These are controlled file substitutions under a fixed dataset profile.
They do not claim a public checkpoint was shipped with the wrong file.

| Dataset and profile | Asset | Action values beyond threshold | Fraction |
| --- | --- | ---: | ---: |
| Transfer cube · π0 simulation | π0 simulation | 54,721 / 14,000,000 | 0.391% |
| Same | π0 pen | 4,547,807 / 14,000,000 | 32.484% |
| Pen · π0 pen | π0 pen | 435,492 / 25,827,200 | 1.686% |
| Same | π0 simulation | 5,873,360 / 25,827,200 | 22.741% |
| Pen · π0.5 pen | π0.5 base Trossen | 2,488,814 / 25,804,800 | 9.645% |
| First six LIBERO files · π0.5 LIBERO | π0.5 LIBERO | 8,909 / 107,520 | 8.286% |
| Same | π0 LIBERO | 22,784 / 107,520 | 21.190% |

For example, the substituted simulation asset on the pen data reached
an absolute normalized action of 35.001 on axis 0. The peak belongs to
episode 114, anchor frame 0, offset 28. Inspect source frame 28 and
the corresponding measured state before changing a configuration.

The full pen run with two candidates read 4,460,811 response-body
bytes in 1,480 requests, including 4,415,591 Parquet bytes from
72,113,570,581 bytes of remote shards. Range requests save bandwidth
on this dataset with embedded images and can be latency-bound.

The measured mismatch can come from the task, the physical arm, the
normalization method or the representation. The simulation profile
uses absolute actions and the pen profile uses deltas on arm axes.
This test intentionally crosses them. No model weights are loaded.
[Same Weights, Different Robot](https://arxiv.org/abs/2606.03724)
studies related interface differences in deployed action decoders. Here
we measure encoder inputs from a specific dataset.

## Reproduce locally

From a clone with NormProbe installed, choose new report directories.
The first command downloads the small assets, numeric simulation data
and two source files from the pinned revisions. The optional upstream
check runs selected functions from those verified Python files. Omit
`--upstream` to skip execution of the reference code.

```sh
python bench/inspect_assets.py cache --upstream --out example
python bench/inspect_assets.py cache --upstream --hub --out all-results
```

The reference loads every simulation action, reconstructs all 50-step
windows with an independent episode-end calculation, and calls the
official ALOHA and Normalize methods. It verifies the counts per axis
and offset, the signed extrema and their positions for 280,000 state
and 14 million action values per case. It checks two z-score assets and
a separate quantile arithmetic control. No full OpenPI training run is
involved. The extra Hub mode compares the pinned [pen dataset](https://huggingface.co/datasets/physical-intelligence/aloha_pen_uncap_diverse/tree/e82d8b40b8ac66c0b40273dd80a077dfc40b732e)
and six files of [LIBERO](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f).
The LIBERO result is a prefix diagnostic only.
