# NormProbe

**Find the episode, frame and joint behind an extreme normalized action.** Check one or more OpenPI statistics files against your LeRobot dataset in a single read. You can also reproduce `norm_stats.json` from local data or a public Hugging Face dataset.

[Compare checkpoint files](#can-i-reuse-checkpoint-statistics) · [Test on one public episode](#try-it-on-public-data) · [OpenTau and OpenPI comparisons](bench/alternatives.md)

**No PyTorch, JAX, GPU, video decoder or model checkpoint required.** The package depends on NumPy, PyArrow and Requests.

Try one 300-frame public episode with two official statistics files. The command downloads the parameters used to scale the inputs. Model weights stay on the server.

```sh
uvx --from git+https://github.com/sige0002/normprobe.git normprobe \
  hf://physical-intelligence/aloha_pen_uncap_diverse --profile pi0_aloha_pen_uncap \
  --revision e82d8b40b8ac66c0b40273dd80a077dfc40b732e --first-files 1 --budget-mib 2 \
  --checkpoint pi0_aloha_pen_uncap --checkpoint pi0_aloha_sim --report comparison.json
```

We read 80,806 bytes of dataset responses and 8,172 bytes of statistics. The same transformed actions exceeded three standard deviations on **1.349%** of scalar occurrences with the pen checkpoint's asset and **21.453%** with the simulation asset. The report identifies the joint and source frame behind each peak. This is a diagnostic sample with repeated actions and 12 excluded anchors. A high count alone cannot predict a control failure.

## Compare the same joint across checkpoints

[Download the offline example](https://raw.githubusercontent.com/sige0002/normprobe/main/docs/comparison.html) and open the saved HTML. Select **axis 2** on the Actions tab. All 14,400 values cross the threshold with the simulation asset and none do with the pen asset. Switch to State to see the difference on the input side.

[![Two normalization files on the same episode. Action axis 2 changes from zero to 100 percent above the absolute z-score threshold.](docs/comparison.png)](https://raw.githubusercontent.com/sige0002/normprobe/main/docs/comparison.html)

Use **Open inspection JSON** for your own `--report` from `--inspect` or `--checkpoint`. The page reads it locally. To make a standalone version that opens on your own results, run this in the Python environment where you installed NormProbe.

```sh
python -m normprobe.viewer comparison.json --out comparison.html
```

The HTML embeds the entire JSON, including paths, peak inputs and source indices. Check the contents before sharing it. This viewer displays inspection results only. Offline rendering requires JavaScript in the browser. The [browser test](bench/check_viewer.py) checks every axis at three screen widths, invalid inputs and network requests.

## Where it saves work

| Task | Observed on the [benchmark inputs](bench) |
| --- | --- |
| Calculate statistics on [123 real ALOHA recordings](https://huggingface.co/datasets/physical-intelligence/aloha_pen_uncap_diverse) with embedded images | **4.46 MB** of HTTP response bodies for **72.11 GB** of Parquet. All 36,900 frames read. 1,480 HTTP requests |
| Compare like-for-like numeric pipelines on [ALOHA transfer cube](bench/#numeric-only-control) | **1.404 s** vs **1.821 s** for a two-column PyArrow script with OpenPI's RunningStats. Six runs each on 20,000 frames, all 112 values equal |
| Compare against five official configurations | All **456** scalar values matched exactly on the [tested inputs](bench/expected). Check the [scope of each test](bench) |

On a [different v3 test with three shards](bench/alternatives.md), OpenTau with three workers took **0.585 s**, NormProbe **0.976 s** and the OpenPI numerical control **1.384 s**. NormProbe matched all 112 values from OpenPI on NumPy 1.26.4. OpenTau's 56 quantiles differed. OpenTau came closer to the empirical quantiles after merging all rows into one file. Choose according to the estimator and file layout you need.

These are statistics generation measurements on one CPU host. Timing includes imports. The network result applies to embedded camera columns. With separate MP4 files the Parquet itself can be mostly numeric.

When you do not need to reproduce OpenPI, [direct NumPy statistics](bench/#audit-cost-and-a-faster-alternative) took **0.730 s** in a separate eight-round test on the same input. They differed from the OpenPI file by more than 1e-6 in 58 of 112 values. NormProbe took 1.383 s, or 1.507 s with the optional empirical audit. All 56 audited quantiles agreed exactly with direct calculation.

The full OpenPI command also loads the training data pipeline. Its much longer runtime is sensitive to that workload. See the [pipeline cross-check](bench/#pipeline-cross-check) for the default command and the video-skipping PR.

## Can I reuse checkpoint statistics?

Give NormProbe a dataset and one or more existing OpenPI statistics files.
It applies the profile's input transforms, then inspects every consumed
state and action window under all the files in **one dataset pass**.

```sh
normprobe ./my-dataset --profile pi0_aloha_sim \
  --inspect ./robot-a/norm_stats.json --inspect ./robot-b/norm_stats.json \
  --report inspection.json
```

On the same 20,000 simulated ALOHA frames, **0.391%** of transformed
action values exceeded three standard deviations with the transfer-cube
asset. That rose to **32.484%** with the pen asset. In the reverse test on
123 real pen trials it was **1.686%** with the pen asset and **22.741%**
with the simulation asset. These are diagnostic counts. Repeated positions
in overlapping windows count repeatedly. No result measures control success.

Inspect the peak's **episode, anchor frame, offset and actual source frame**.
Read the [pinned comparisons, interpretation and limits](bench/inspection.md)
before interpreting a large value. The mode accepts unused zero padding and
mean/std-only assets in z-score mode. It never writes new statistics.

On the same data, the [OpenPI reporting proposal](https://github.com/Physical-Intelligence/openpi/pull/1026) could not produce a quantile comparison for these two official files. Both have 32 stored axes for 14 inputs, and one lacks quantiles. Where the proposal's input shapes and quantiles were available, both raw interval counts [agreed exactly](bench/alternatives.md). NormProbe additionally reports the values after the profile's actual normalization formula.

## Try it on public data

This reads one 300-frame ALOHA episode. The prefix mode is diagnostic and cannot write a training asset.

```sh
uvx --from git+https://github.com/sige0002/normprobe.git normprobe \
  hf://physical-intelligence/aloha_pen_uncap_diverse \
  --profile pi0_aloha_pen_uncap --first-files 1 --budget-mib 2
```

For repeated use, install with `python -m pip install git+https://github.com/sige0002/normprobe.git`. To write a full file from a pinned dataset, use a fresh filename.

```sh
normprobe hf://lerobot/aloha_sim_transfer_cube_human \
  --revision 6a43d500f101255823a9d2b9dc244eeb01a2cd31 \
  --profile pi0_aloha_sim -o norm_stats.json --report audit.json
```

A local run only needs `meta/info.json` and the Parquet shards under `data/`. Check the statistics that ship with a checkpoint before changing a training or inference pipeline.

```sh
normprobe ./my-dataset --profile pi0_aloha_sim \
  --check ./assets/norm_stats.json --atol 1e-6 --report comparison.json
```

The report lists each differing field, axis, stored value and computed value. A change in horizon, batch size, coordinate signs, gripper convention or action representation can change the result. Check your training config before replacing any file.

| Exit | Meaning |
| --- | --- |
| 0 | Calculation completed. A requested comparison matched within the absolute tolerance |
| 1 | Valid statistics differ. Inspect the report. No new training asset was written |
| 2 | Invalid input, incompatible shape, unsupported data, network or output failure |
| 3 | Quantile error exceeded an explicit limit. No new training asset was written |

Output files must be new. Without `-o` nothing is written except an optional `--report`. Warnings describe the dataset or estimator and are independent of comparison status.

## Check the quantiles as well as the file

```sh
normprobe hf://lerobot/aloha_sim_transfer_cube_human \
  --revision 6a43d500f101255823a9d2b9dc244eeb01a2cd31 \
  --profile pi0_aloha_sim --audit-quantiles --report quantiles.json
```

A file can match [OpenPI](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/shared/normalize.py) exactly and still have an inaccurate q01 or q99. On this input, action axis 7 has q99 **0.29116123** in the saved file and **0.28685442** by direct linear quantile calculation. The histogram lost 467 counts on that axis. Rebinning also approximates the distribution. These numbers alone say nothing about training quality.

The opt-in audit computes empirical quantiles over the **same transformed vectors** as the estimator, including repeated terminal actions and the effects of dropping the last incomplete batch. It records every axis in `actions.quantile_audit` and `state.quantile_audit`. The expected OpenPI document and the exit status of a successful file comparison stay unchanged. `episodes_without_anchors` identifies entire episodes omitted as starting rows. Future rows in an incomplete batch can still contribute to earlier windows.

`--audit-mib 256` limits retained float32 vectors (about 54.5 MiB here). Budget separately for one concatenated axis, NumPy workspace and the ordinary reader. If the buffer cap is exceeded the audit stops before writing. By default, only the streaming estimate and diagnostics are computed.

To block a proposed file in CI, set an explicit error budget. This example uses a deliberately tight limit on the public fixture.

```sh
normprobe hf://lerobot/aloha_sim_transfer_cube_human \
  --revision 6a43d500f101255823a9d2b9dc244eeb01a2cd31 \
  --profile pi0_aloha_sim --check bench/expected/pi0_aloha_sim.json --atol 0 \
  --max-quantile-error 0.004 --report ci-report.json -o proposed.json
```

Run from the repository root. This returns **3** and writes only the report. The existing file matches all 112 numbers exactly, yet the empirical error on action axis 7 exceeds 0.004. A limit of 0.005 passes this fixture. Neither value is a recommended tolerance.

`--max-quantile-error LIMIT` enables the audit. It checks q01 and q99 on every state and action axis, both for the recomputed statistics and for the optional `--check` file. The limit is inclusive, finite and nonnegative. Each violation in `quantile_limit.exceeded` identifies the source, field and absolute error. File mismatch still takes precedence (exit 1). A single absolute budget applies across all transformed axes. For mixed units use the per-axis audit report and your own tolerances instead. This check does not validate window coverage, sensor quality or task success.

## Choose the exact input transform

Presets follow [OpenPI configuration 215abfb](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py). The numbers in the last column are zero-based action axes. Each selected axis subtracts the **current state of the window's first frame** from every future command. Grippers remain absolute.

| `--profile` | Horizon | Batch | State / action widths | Delta axes |
| --- | ---: | ---: | --- | --- |
| `pi0_aloha_sim` | 50 | 32 | 14 / 14 | None |
| `pi0_aloha_pen_uncap` | 50 | 32 | 14 / 14 | 0–5, 7–12 |
| `pi05_aloha_pen_uncap` | 50 | 64 | 14 / 14 | 0–5, 7–12 |
| `pi0_libero` | 50 | 32 | 8 / 7 | 0–5 |
| `pi05_libero` | 10 | 256 | 8 / 7 | None |

ALOHA presets use `observation.state` and `action` with OpenPI's joint sign flips and distinct conversions for measured and commanded grippers. LIBERO uses `state` and `actions`. A matching width alone cannot establish compatible joint order or physical units.

For other arms, specify the transform in your training script. This example uses five relative axes and an absolute gripper, with no ALOHA conversion.

```sh
normprobe ./my-dataset --profile custom --batch-size 32 --horizon 50 \
  --state observation.state --action action --delta 0,1,2,3,4 -o candidate.json
```

Use `--delta none` for absolute values. `--state`, `--action`, `--delta`, `--horizon` and `--batch-size` can also override a preset. The custom mode supports direct dense vectors and optional same-index subtraction. A custom repacking function, unit conversion or different gripper transform requires its own implementation.

## Why raw percentiles differ

1. A frame can appear in many overlapping future windows. A window that reaches the end of an episode repeats the final action. The 20,000-frame example contains **61,250** such repetitions.
2. The pinned training script drops a partial final batch of starting frames. These rows can still appear inside earlier windows. NormProbe keeps those future actions, including across shard boundaries.
3. [OpenPI's estimator](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/shared/normalize.py) updates 5,000 bins in order. As bounds change it can [lose counts](https://github.com/Physical-Intelligence/openpi/pull/1041). Default `--estimator openpi` reproduces that behavior and reports missing counts. `--estimator keep-counts` implements the clipped rebinning in the **single-process** path of [PR 1100](https://github.com/Physical-Intelligence/openpi/pull/1100). The parallel merge has different rounding and quantiles. Use the estimator that produced your training asset.

The report also flags constant axes, collapsed quantile ranges and zero estimated standard deviation despite visible variation. Matching a stored file does not validate its suitability for a robot.

## Reproduce the right NumPy version

OpenPI builds histogram edges with NumPy scalars. [Type promotion changed in NumPy 2](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html#changes-to-numpy-data-type-promotion). The default estimator reproduces the binning convention of the pinned NumPy 1.26.4 run. Use `--estimator openpi-native` in the target NumPy environment for a file generated there.

```sh
normprobe ./my-dataset --profile pi0_aloha_sim --estimator openpi-native \
  --check norm_stats.json --report native-check.json
```

On [one NumPy 2.5.5 control](bench/alternatives.md), 56 of 112 default values matched exactly and one missed by more than 1e-6. The native setting matched all 112 in that environment. A match in one dataset cannot ensure compatibility with an arbitrary training pipeline. Record the profile, estimator, NumPy version and data revision with your run.

## Limits and cost

- LeRobot v2.x with one episode per file, or v3.x with ordered numerical shards. The pinned OpenPI loader itself targets v2. NormProbe applies the same numerical conventions to v3. The pinned v2.1 and v3 transfer cube datasets produced identical values.
- Dense float32 state/action vectors and contiguous `index`, `episode_index` and `frame_index` from zero. Consecutive timestamps within each episode must agree with FPS to 0.0001 s. Row indices and totals drive the check. It does not inspect task, image or episode metadata files.
- Full ordered passes only. Shuffled subsets, weights, RLDS, arbitrary preprocessing and distributed merges are outside scope. `--first-files N` only inspects an ordered prefix of v2 files. The reader keeps projected columns from a bounded number of files in RAM.
- Anonymous public Hub access. Revision names resolve to a commit before reading. `--workers` controls concurrent file reads. `--budget-mib` defaults to 128 MiB of response payloads. This counts consumed Hub metadata, footers and projected bytes. HTTP headers, TLS, transport overhead and unconsumed redirect bodies are excluded. A range may include a small gap or bytes near an image column. NormProbe never decodes images. A server that ignores byte ranges for a file over 64 KiB causes an error.
- Local inputs stay local. Use trusted datasets. Check the upstream licenses before using data. The sample measurements and [reproduction guide](bench) identify the exact revisions, host, limitations and other tools.

[Apache 2.0](LICENSE) · [Attribution](NOTICE)
