# KV Cache Lab

Hands-on benchmarks and experiments on the transformer key-value cache — the optimization
that makes LLM inference fast, and the memory bottleneck that decides how many users one
GPU can serve.

Everything lives in a single annotated notebook,
[`kv_cache_lab.ipynb`](kv_cache_lab.ipynb), and runs end-to-end on one CUDA GPU. The
default configuration targets an 80 GB card with **Qwen2.5-7B** (fp16); a `SMALL_GPU`
flag swaps in Qwen2.5-0.5B so every experiment also runs on laptop-class hardware.

## What's measured

1. **Why uncached decoding is quadratic** — a from-scratch greedy decoder that shows each
   step re-running the entire prefix just to read one row of logits.
2. **Latency benchmark** — per-token decode latency, cached vs. uncached, swept across
   context lengths, timed with CUDA events.
3. **Memory accounting** — the closed-form cache-size formula, verified against the live
   `past_key_values` tensors on the GPU, and translated into serving capacity
   (max concurrent sequences per GPU).
4. **Low-bit cache quantization** — why per-vector max-abs quantization breaks on the
   outlier channels of real key vectors, and how incoherence processing (a random
   orthogonal rotation before quantizing, as in QuIP / QuaRot / TurboQuant) fixes it:
   reconstruction error, attention-score fidelity, and end-to-end generation from a
   compressed cache.
5. **Throughput at scale** — vLLM batch-size scaling on the same model, showing what
   PagedAttention + continuous batching buy on top of the cache.

## Headline results

Measured on Qwen2.5-7B (fp16) on an NVIDIA H100 80GB.

### Cache speedup grows with context

| Context | Uncached | Cached | Speedup |
|--------:|---------:|-------:|--------:|
| 512   | 23.3 ms/tok  | 11.6 ms/tok | 2.0× |
| 1024  | 36.4 ms/tok  | 11.6 ms/tok | 3.1× |
| 2048  | 66.7 ms/tok  | 11.6 ms/tok | 5.7× |
| 4096  | 132.0 ms/tok | 11.7 ms/tok | **11.3×** |

Cached per-token latency is flat at every context length; uncached latency doubles with
the context, so the speedup is unbounded.

### The memory bill

```
cache bytes = 2 · layers · kv_heads · head_dim · seq_len · batch · bytes/elem
```

The formula matches live GPU measurement within a few percent (e.g. 58.7 MiB measured vs.
56.0 MiB predicted at 1024 tokens). At scale it is brutal: a 128K-token sequence on a
DeepSeek-V3-shaped model without cache compression would need ~477 GB — for one sequence.
On an H100 serving Qwen2.5-7B, going from a 2K to a 32K context window drops capacity
from ~585 to ~36 concurrent sequences.

### Rotation-based quantization moves the breaking point

Key vectors carry outlier channels up to ~100× the median magnitude, which wreck naive
low-bit quantization. Rotating each vector by a random orthogonal matrix before
quantizing spreads that energy evenly:

- ~4.5–5.4× lower reconstruction error on real K vectors at 2–4 bits
- at **6 bits**, naive quantization collapses generation into repetitive garbage while
  the rotated cache stays coherent — a 2.7× cache-size cut with no visible quality loss,
  i.e. ~2.7× more concurrent users on the same GPU

### Batching is (almost) free

vLLM throughput on the same model and GPU: 108 tok/s at batch 1 → 9,122 tok/s at batch
64 — **84×** more throughput for ~the same wall-clock per batch, because single-sequence
decode is memory-bandwidth-bound, not compute-bound.

## Running it

```bash
pip install -r requirements.txt
jupyter lab kv_cache_lab.ipynb
```

Sections 1–4 need `torch`, `transformers`, and a CUDA GPU. Section 5 additionally needs
`vllm` (installed from within the notebook). On a GPU with less than ~40 GB, set
`SMALL_GPU = True` in the config cell.

## References

- Vaswani et al., *Attention Is All You Need* — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Dettmers et al., *LLM.int8()* — [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
- Chee et al., *QuIP* — [arXiv:2307.13304](https://arxiv.org/abs/2307.13304)
- Kwon et al., *PagedAttention / vLLM* — [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Ashkboos et al., *QuaRot* — [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
- Gu et al., *When Attention Sink Emerges* — [arXiv:2404.10171](https://arxiv.org/abs/2404.10171)
- DeepSeek-AI, *DeepSeek-V2 (Multi-head Latent Attention)* — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- Zandieh et al., *TurboQuant* — [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
