# KV Cache Lab

Hands-on benchmarks and experiments on the transformer key-value cache — the optimization
that makes LLM inference fast, and the memory bottleneck that decides how many users one
GPU can serve.

The story lives in one annotated notebook plus one standalone serving benchmark:

| File | What it does |
|------|--------------|
| [`kv_cache_lab.ipynb`](kv_cache_lab.ipynb) | The full narrative: decode-loop anatomy, latency benchmark, memory accounting, and the low-bit quantization study |
| [`vllm_throughput.py`](vllm_throughput.py) | The vLLM batch-scaling benchmark, as its own module with a disk/VRAM preflight (see below for why it's separate) |

Everything runs on one CUDA GPU. The default configuration targets an 80 GB card with
**Qwen2.5-7B** (fp16); a `SMALL_GPU` flag swaps in Qwen2.5-0.5B so every experiment also
runs on laptop-class hardware.

## The story, section by section

1. **Why uncached decoding is quadratic** — a from-scratch greedy decoder that shows each
   step re-running the entire prefix just to read one row of logits.
2. **Latency benchmark** — per-token decode latency, cached vs. uncached, swept across
   context lengths, timed with CUDA events. *(figure: `latency_benchmark.png`)*
3. **Memory accounting** — the closed-form cache-size formula, verified against the live
   `past_key_values` tensors on the GPU, and translated into serving capacity — max
   concurrent sequences per GPU. *(figure: `memory_analysis.png`)*
4. **Low-bit cache quantization** — the full arc:
   - the outlier channels of real key vectors (up to ~100× the median magnitude), plotted
     from a live forward pass *(figure: `outlier_channels.png`)*;
   - the geometric fix — a random orthogonal rotation spreads outlier energy uniformly on
     the sphere, drawn in 2-D and argued in high-D *(figure: `rotation_intuition.png`)*;
   - a controlled synthetic benchmark: MSE vs. bit width for naive vs. rotated
     quantization *(figure: `synthetic_mse.png`)*;
   - the same comparison on the model's real K/V tensors;
   - attention-score fidelity (score RMSE and total-variation distance of attention rows);
   - end-to-end generation from a compressed prefill cache, sweeping 8 → 6 → 4 bits to
     find each method's breaking point;
   - what the surviving bit width (6) buys in serving capacity.
5. **Throughput at scale** — vLLM batch-size scaling on the same model, showing what
   PagedAttention + continuous batching buy on top of the cache.
   *(figure: `vllm_scaling.png`, produced by the script)*

### Why vLLM is a separate module

Two practical reasons, both learned the hard way:

- **GPU memory.** `del model; torch.cuda.empty_cache()` inside a live Jupyter kernel does
  not reliably hand every byte back to the driver, and vLLM pre-allocates ~90% of the
  card at startup. A fresh process guarantees a clean GPU.
- **Disk.** The vLLM install pulls several GB of wheels (CUDA kernels, compiled attention
  backends). `vllm_throughput.py` runs a non-destructive preflight first — free-disk and
  free-VRAM checks with suggested cleanups (`pip cache purge`,
  `huggingface-cli delete-cache`) — instead of failing halfway through an install.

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

- ~10–20× lower reconstruction error on synthetic spiky vectors at every bit width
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

# the notebook (sections 1-4)
jupyter lab kv_cache_lab.ipynb

# the serving benchmark (section 5) — run AFTER shutting down the notebook kernel
pip install vllm
python vllm_throughput.py
python vllm_throughput.py --model Qwen/Qwen2.5-7B --batches 1 8 32 64 --max-tokens 200
```

The notebook needs `torch`, `transformers`, and a CUDA GPU. On a card with less than
~40 GB, set `SMALL_GPU = True` in the config cell. The vLLM script preflights disk and
VRAM before running and tells you exactly what to clean up if either is short.

## References

- Vaswani et al., *Attention Is All You Need* — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Dettmers et al., *LLM.int8()* — [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
- Chee et al., *QuIP* — [arXiv:2307.13304](https://arxiv.org/abs/2307.13304)
- Kwon et al., *PagedAttention / vLLM* — [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Ashkboos et al., *QuaRot* — [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
- Gu et al., *When Attention Sink Emerges* — [arXiv:2404.10171](https://arxiv.org/abs/2404.10171)
- DeepSeek-AI, *DeepSeek-V2 (Multi-head Latent Attention)* — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- Zandieh et al., *TurboQuant* — [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
