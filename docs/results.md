# Lynx-inspired pilot: measured results

The retained main dataset contains 32 sample/draft rows from 8 fixed synthetic inputs. Requested 8 × 4 grid complete: **True**. Final 32-token outputs match the target-cache serial baseline in **32/32** rows.

Identical-target controls accept the entire draft in **32/32** main cases, with **32/32** final outputs matching. The short-sample gate reports **8** anchor cases and **8** identical-target controls across **2** short inputs; gate passed. The independent saved-artifact cross-check and runner completion marker both passed.

| Draft tokens | Accepted prefix, mean (median; range) | Entire draft accepted | Draft (ms) | Parallel verification (ms) | Verify + complete to 32 (ms) | Target serial 32 (ms) | Peak allocated (MiB), max |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 3.38 (4; 1–4) | 5/8 | 174.81 | 49.59 | 1284.16 | 1392.64 | 3236.4 |
| 8 | 5.62 (7; 1–8) | 4/8 | 350.73 | 50.14 | 1184.02 | 1392.64 | 3236.4 |
| 16 | 7.75 (7; 1–16) | 1/8 | 695.99 | 50.04 | 1066.43 | 1392.64 | 3237.8 |
| 32 | 8.12 (7; 1–19) | 0/8 | 1398.94 | 55.61 | 1048.14 | 1392.64 | 3240.0 |

## What a residual-transfer wait would need to hide

These are conditional compute comparisons. There was no network transfer in this run. For an already-completed draft, the possible remaining-time saving is target serial time minus verification, correction and target continuation to 32 tokens. A positive value alone does not establish end-to-end benefit; cache preparation, copy costs, actual transfer timing and runtime scheduling still matter.

| Draft tokens | Draft window needed, mean (ms) | Optimistic post-residual saved time, mean (ms) |
|---:|---:|---:|
| 4 | 174.81 | 108.48 |
| 8 | 350.73 | 208.62 |
| 16 | 695.99 | 326.21 |
| 32 | 1398.94 | 344.50 |

## Model-forward GPU event spans

| Draft tokens | `draft_model_gpu_ms` mean (ms) | `verification_model_gpu_ms` mean (ms) | `target_continue_model_gpu_ms` mean (ms) | `target_serial_model_gpu_ms` mean (ms) |
|---:|---:|---:|---:|---:|
| 4 | 174.49 (n=8) | 49.39 (n=8) | 1232.52 (n=8) | 1390.37 (n=8) |
| 8 | 350.15 (n=8) | 49.93 (n=8) | 1131.86 (n=8) | 1390.37 (n=8) |
| 16 | 694.83 (n=8) | 49.81 (n=8) | 1014.55 (n=8) | 1390.37 (n=8) |
| 32 | 1396.63 (n=8) | 55.34 (n=8) | 990.64 (n=8) | 1390.37 (n=8) |

## Separately measured cache copies

| Draft tokens | `draft_cache_copy_ms` mean (ms) | `target_cache_copy_ms` mean (ms) | `target_serial_cache_copy_ms` mean (ms) |
|---:|---:|---:|---:|
| 4 | 2.42 (n=8) | 2.26 (n=8) | 2.32 (n=8) |
| 8 | 2.43 (n=8) | 2.28 (n=8) | 2.32 (n=8) |
| 16 | 2.45 (n=8) | 2.32 (n=8) | 2.32 (n=8) |
| 32 | 2.43 (n=8) | 2.31 (n=8) | 2.32 (n=8) |

## Separately retained preparation costs

| Recorded field | Mean (ms) | Min–max (ms) | Observations |
|---|---:|---:|---:|
| `anchor_dequantization_ms` | 28.12 | 26.10–34.04 | 8 |
| `prefill_ms` | 902.76 | 822.77–1025.02 | 8 |
| `quantization_ms` | 69.66 | 67.86–74.15 | 8 |
| `target_dequantization_ms` | 29.33 | 27.96–35.14 | 8 |

Separately measured preprocessing peak allocated memory: mean 3557.8 MiB; maximum 3557.8 MiB over 8 inputs.

## Scope and interpretation

- Acceptance is the longest matching prefix beginning at the first draft token. Matching tokens after the first rejection are excluded.
- The reference uses the complete hierarchical encoding reconstructed as floating-point KV, and is not assumed equal to the original FP16 cache.
- The same model weights are used for draft and target. These timings do not show low-precision attention-kernel acceleration.
- Timing variation here is variation across fixed inputs. No repeated-trial confidence interval or general workload estimate is claimed.
- Synchronized phase timing excludes finite-value diagnostic validation checks, separate preprocessing, and separate cache-copy measurements. Model-forward GPU event spans exclude greedy argmax and host token handling.
- The serial 32-token baseline is measured once per input and reused across that input's four draft lengths; repeated table entries do not represent independent serial timing trials.
- Per-cell peak allocated memory includes model weights, base/branch caches and approximately 10 MiB or less of logits retained for finite checks. Preprocessing peak is recorded separately; reserved peak includes allocator history.
- The synthetic inputs do not measure downstream task quality. No network-overlap speedup is reported.
- Raw rows retain full precision in `results/measurements.jsonl` and `results/measurements.csv`; table values are rounded only for display.

![Accepted prefix by draft length](../figures/acceptance.png)

![Measured computation time](../figures/timing.png)
