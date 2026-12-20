# Progressive KV Cache Pilot

Can a coarse KV cache draft useful tokens while a fuller reconstruction is pending? This [Lynx-inspired](https://arxiv.org/abs/2607.01831) experiment uses a shared anchor/residual encoding, drafts from the anchor, and checks the draft in one forward pass with the fuller cache.

On one Tesla T4 with Qwen2.5-1.5B-Instruct, **all 32 final sequences matched serial greedy decoding with the reconstructed target cache**. With eight-token drafts, the verifier accepted seven tokens at the median, and four of eight inputs accepted the entire draft.

![Accepted draft prefix across draft lengths](figures/acceptance.png)

The run used eight synthetic 2,048-token prompts. It measured local GPU compute and token agreement. The anchor and residual streams were stored in unpacked arrays, and data was kept on the same device.

[Measured results](docs/results.md) · [Method](docs/method.md) · [Reproduce](docs/reproduce.md)

Forrest Zhu · Columbia Networks for AI
