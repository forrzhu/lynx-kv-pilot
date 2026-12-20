# Experimental method

## Scope

One pinned `Qwen/Qwen2.5-1.5B-Instruct` weight set, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, is loaded in FP16 for both modes. The model uses ordinary floating-point PyTorch SDPA with the explicit MATH backend; its half-input attention intermediates use FP32, as documented by [PyTorch 2.14](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html). Only the previously computed context KV precision changes; newly generated KV remains FP16. No vLLM, service, custom low-precision kernel, or real/simulated network transfer is used.

The experiment contains two short correctness inputs followed by eight fixed, explicitly synthetic 2048-token inputs and draft lengths 4, 8, 16, and 32. Greedy generation always emits 32 final token IDs, even if an EOS token appears. `../data/samples.json` retains the actual model input text and authoritative token IDs, seeds, lengths, and token-list hashes. These invented reports measure mechanism behavior, not benchmark accuracy or real workload generality.

## Encoding and assumptions

The implementation follows the four stages of [Lynx Algorithm 1](https://arxiv.org/html/2607.01831v1#S4.SS1): per-channel page normalization; per-channel chunk centering/scaling; logarithmic magnitude quantization; a biased Anchor/Residual split. Both reconstructions come from **the same encoded object**. Channels are each batch/KV-head/head-dimension coordinate across tokens. Page size is 256 and chunk size is 32. Invalid entries of a trailing page/chunk are masked out of every statistic.

Metadata (`gamma_min`, `gamma_scale`, chunk mean `mu`, chunk max-centered magnitude `sigma`) and codec arithmetic use FP32. The pilot assumes `alpha=100` and `epsilon=1e-8`, which the cited algorithm does not specify. Magnitudes are rounded with PyTorch's nearest, ties-to-even rule into `I ∈ [0,127]`.

The extraction is `a=(I+7)>>4`, `q_anchor=a*S+min(S,0)`, and `q_residual=16*a-I`. Decoding recovers sign and `a` from `q_anchor`; coarse magnitude index is `16*a`, and complete magnitude index is `16*a-q_residual`. The inverse compander is `expm1(index*log1p(alpha)/127)/alpha`. Inverse normalization consistently uses the original epsilon-adjusted denominators. Reconstructions are cast back to FP16.

Two paper ambiguities require explicit treatment:

- Algorithm 1 takes the sign after page normalization, which would discard the negative centered residuals. This pilot takes `S` from the centered value, with +1 for exact zero.
- The displayed +7 extraction produces `a=8` for `I=121..127`, beyond the advertised signed four-bit anchor. This pilot retains that arithmetic without saturation and stores anchors in unpacked int8 (`-9..8`). Residuals use unpacked int8 containers for corrections `[-8,7]`. Endpoint frequency is retained in preprocessing records.

Consequently this is a **Lynx-inspired pilot**, not an exact packed-kernel reproduction. The full target logically recovers one sign plus seven magnitude bits. Physical streams here consume 16 bits/value before metadata and padding; decoded attention caches occupy FP16. These measurements establish no storage compression or low-precision compute acceleration.

## Verification and correctness

Prefill creates the original cache for `prompt[:-1]`. The original prefill prediction is discarded. The coarse and complete caches are independently reconstructed, and every execution branch clones its base before passing it to mutable `DynamicCache`. Each branch reprocesses the last prompt token.

For a draft `d1..dm`, one target pass consumes `[last_prompt, d1, ..., d(m-1)]`; output position `j` predicts `d(j+1)`. Acceptance ends at the first differing greedy token. For `k<m` accepted tokens, the verified target cache is cropped to `base_length+1+k`; the target prediction at the mismatch supplies the correction. Continuation processes that corrected token. If all tokens are accepted, continuation processes `dm`, which was not included in the verifier input. Every retained accepted state therefore comes from the target forward pass.

The baseline is serial greedy decoding with the **complete layered reconstruction**, not the original FP16 KV. Identical-target controls test all four draft lengths on both short inputs and all eight long inputs. Main outputs are compared token by token against the sample's serial 32-token reference. A failed assertion stops the experiment.

## Timing and memory

The model is warmed up before short checks, then all draft shapes are warmed at each actual long context before measurement. `perf_counter` intervals synchronize the GPU before and after each phase. `*_model_gpu_ms` additionally sum CUDA-event spans around model forwards; these exclude greedy argmax and host token handling and are stream spans rather than sums of individual kernel runtimes. Wall phases include normal greedy token handling and its per-token host synchronization.

Raw records separate prefill, quantization, coarse/target dequantization, independent cache copies, draft generation, the single parallel verification, target-cache crop, and target continuation. `verify_and_correct_ms` includes verification plus crop plus target continuation **through final token 32**; `verification_ms` isolates the parallel pass and acceptance check. Small continuation-input construction occurs outside its timed loop. There is one timed observation per main cell and one serial baseline per sample reused for its four rows. Variation across samples is not repeated-trial timing uncertainty.

All loaded parameters, original/reconstructed KV, codec metadata, every forward's logits, and phase-end KV must be finite. These checks occur outside measured intervals. Forward logits are retained until the phase ends to validate them after timing; this adds at most about 10 MiB of memory for a 32-step draft. JSON serialization rejects non-finite numeric values.

Per-cell peak allocated memory includes model weights, base caches, retained validation logits, and generation/verification/continuation. Preprocessing peak is reported separately. Reserved-memory peaks include allocator history; they are not persistent KV size. No timings represent asynchronous launch time alone.

A residual wait would need to cover the measured draft interval to hide its computation. `target_serial_ms - verify_and_correct_ms` is a conditional remaining-compute comparison assuming the draft is already ready. Copies, reconstruction, numerical validation, actual transfer timing, and scheduling must be added before making an end-to-end claim. There is no measured network-overlap speedup here.
