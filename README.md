# KV Cache Lab

Hands-on benchmarks and experiments on the transformer key-value cache — the optimization
that makes LLM inference fast, and the memory bottleneck that decides how many users one
GPU can serve.

All results below are measured on **Qwen2.5-7B (fp16)** on an **NVIDIA H100 80GB**; the
executed notebook with full outputs is checked in.

| File | What it does |
|------|--------------|
| [`kv_cache_lab.ipynb`](kv_cache_lab.ipynb) | The full narrative, executed end-to-end: decode-loop anatomy, latency benchmark, memory accounting, and the low-bit cache-quantization study |
| [`vllm_throughput.py`](vllm_throughput.py) | The vLLM batch-scaling benchmark, as its own module with a disk/VRAM preflight (see below for why it's separate) |

## 1 · The cache turns O(T) per-token cost into O(1)

Without a cache, every decode step re-runs the entire prefix through the model just to
read one row of logits. With the cache, each step processes exactly one token:

| Context | Uncached | Cached | Speedup |
|--------:|---------:|-------:|--------:|
| 512   | 27.1 ms/tok  | 13.6 ms/tok | 2.0× |
| 1024  | 37.9 ms/tok  | 13.1 ms/tok | 2.9× |
| 2048  | 65.3 ms/tok  | 13.2 ms/tok | 5.0× |
| 4096  | 130.3 ms/tok | 13.2 ms/tok | **9.9×** |

![Per-token latency, cached vs uncached](latency_benchmark.png)

Cached latency is pinned at ~13 ms/token regardless of context; uncached latency doubles
whenever the context doubles, so the speedup grows without bound.

## 2 · The memory bill, verified against live GPU tensors

```
cache bytes = 2 · layers · kv_heads · head_dim · seq_len · batch · bytes/elem
```

The formula matches the actual `past_key_values` tensors **exactly** (56.0 MiB measured
vs. 56.0 MiB predicted at 1024 tokens, and so on up to 8K). Scaled up, it is brutal: a
DeepSeek-V3-shaped model without cache compression would need ~477 GB for one 128K-token
sequence, and an H100 serving Qwen2.5-7B holds **585 concurrent sequences at 2K context
but only 36 at 32K** — the cache, not the weights, caps capacity.

![KV cache growth and serving capacity](memory_analysis.png)

## 3 · Low-bit cache quantization: the outlier problem and the rotation fix

Real key vectors are spiky — a few channels run up to ~100× the median magnitude
(rotary embeddings + attention-sink channels), which wrecks naive max-abs quantization:

![Outlier channels in real K vectors](outlier_channels.png)

The fix, shared by QuIP / QuaRot / TurboQuant, is *incoherence processing*: multiply by a
random orthogonal matrix before quantizing and by its transpose after. Rotation preserves
the vectors (and attention scores) exactly, but spreads outlier energy evenly across all
dimensions:

![Rotation intuition in 2D](rotation_intuition.png)

On synthetic spiky vectors the rotation cuts reconstruction error ~11× at 4+ bits:

![Synthetic MSE vs bit width](synthetic_mse.png)

On the model's real cache, the metrics that track what the model actually consumes tell
the story best — at 4 bits the rotation roughly **halves the total-variation distance**
between true and quantized attention distributions, and end-to-end generation from a
compressed prefill cache finds each method's breaking point:

| Bits | Naive max-abs | Rotated |
|-----:|---------------|---------|
| 8 | coherent | coherent |
| 6 | **collapses into repetition** | **still coherent** |
| 4 | at the cliff edge | at the cliff edge |

**6-bit is the headline result**: the same bit budget that sends naive quantization into
`"at the time, at the time, at the time"` loops produces fluent, on-topic text with the
rotated cache. That is a 2.7× cache-size cut with no visible quality loss — i.e. **585 →
1,560 concurrent sequences** at 2K context on the same GPU. At 4 bits a bare rotation is
no longer sufficient (both methods sit one step from collapse, and outcomes are prompt-
and seed-sensitive) — which is exactly why the production methods add more machinery.

### The exact TurboQuant algorithm (§4.7)

The notebook then implements the full three-stage recipe from the TurboQuant paper, not
just the rotation:

1. **Randomize** — $y = Rx$ with a random orthogonal transform, making the coordinates of
   any input vector approximately i.i.d. Gaussian;
2. **Quantize optimally for that known distribution** — a per-coordinate **Lloyd–Max
   codebook for N(0,1)**, scaled by the stored per-vector norm. This is *TurboQuant-MSE*,
   the paper's **value** quantizer;
3. **Debias inner products with a QJL residual sketch** — MSE-optimal dequantization is a
   conditional mean, which *shrinks* every attention logit ⟨q, k̂⟩ toward zero. For
   **keys**, the residual $r = y - \hat{y}$ is encoded with the 1-bit **Quantized
   Johnson–Lindenstrauss transform**: $m$ projection signs plus $\|r\|$, giving the
   unbiased estimator
   $\widehat{\langle q,r\rangle} = \sqrt{\pi/2}\,\frac{\|r\|}{m}\sum_i \mathrm{sign}\langle s_i,r\rangle\langle s_i,q\rangle$
   that is added to the quantized score. This is *TurboQuant-IP*, at +1 bit/coordinate
   for $m = d$.

**Measured, all three stages (this run):**

- The derived Lloyd–Max codebooks recover the theoretical values (±0.80 at 1 bit —
  exactly ±√(2/π), the half-normal mean; −1.52/−0.46/0.44/1.50 at 2 bits).
- The optimal codebook repairs precisely the low-bit regime where a uniform grid fails.
  Relative MSE on real K vectors:

  | Bits | Uniform max-abs | Rot + uniform | Rot + Lloyd–Max |
  |-----:|----------------:|--------------:|----------------:|
  | 2 | 0.318 | 0.673 | **0.122** |
  | 3 | 0.053 | 0.081 | **0.035** |
  | 4 | 0.0126 | 0.0177 | **0.0094** |

- The QJL residual removes the shrinkage bias, as promised. Regression slope of estimated
  vs. true attention scores (1.0 = unbiased), layer-14 keys:

  | Bits | MSE-only | + QJL residual |
  |-----:|---------:|---------------:|
  | 1 | 0.63 | **1.03** |
  | 2 | 0.90 | **1.01** |
  | 4 | 0.99 | **1.00** |

- End-to-end, the proper codebook moves the 4-bit compressed-prefill generation from the
  bare rotation's total collapse to near-coherent text (with occasional stumbles);
  3 bits remains beyond reach for cache-only compression without finetuning.

The section closes with what the production system adds on top (fused randomized
Hadamard transforms, streaming per-row operation, true integer packing, asymmetric
full-precision queries).

## 4 · Throughput at scale: vLLM (separate module)

Production engines add PagedAttention (cache managed in fixed-size blocks, like OS
virtual memory) and continuous batching on top of the cache. Measured with
[`vllm_throughput.py`](vllm_throughput.py) on the same model and GPU:

| Batch | Time | Tokens | Throughput | Per request |
|------:|-----:|-------:|-----------:|------------:|
| 1  | 1.43 s | 155   | 108 tok/s   | 1432 ms |
| 8  | 0.99 s | 1,240 | 1,257 tok/s | 123 ms |
| 32 | 1.13 s | 4,960 | 4,404 tok/s | 35 ms |
| 64 | 1.09 s | 9,920 | 9,122 tok/s | 17 ms |

**84× more throughput** at nearly constant wall-clock per batch — single-sequence decode
is memory-bandwidth-bound, so extra batch slots are almost free.

### Why vLLM is a separate module

- **GPU memory.** `del model; torch.cuda.empty_cache()` inside a live Jupyter kernel does
  not reliably hand every byte back to the driver, and vLLM pre-allocates ~90% of the
  card at startup. A fresh process guarantees a clean GPU.
- **Disk.** The vLLM install pulls several GB of wheels. The script runs a non-destructive
  preflight first — free-disk and free-VRAM checks with suggested cleanups
  (`pip cache purge`, `huggingface-cli delete-cache`) — instead of failing mid-install.

## Running it

```bash
pip install -r requirements.txt

# the notebook (sections 1-4)
jupyter lab kv_cache_lab.ipynb

# the serving benchmark — run AFTER shutting down the notebook kernel
pip install vllm
python vllm_throughput.py --model Qwen/Qwen2.5-7B --batches 1 8 32 64
```

The notebook needs `torch`, `transformers`, and a CUDA GPU; on a card with less than
~40 GB, set `SMALL_GPU = True` in the config cell to swap in Qwen2.5-0.5B. The vLLM
script preflights disk and VRAM and tells you exactly what to clean up if either is short.

## References

- Vaswani et al., *Attention Is All You Need* — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Dettmers et al., *LLM.int8()* — [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
- Chee et al., *QuIP* — [arXiv:2307.13304](https://arxiv.org/abs/2307.13304)
- Kwon et al., *PagedAttention / vLLM* — [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Ashkboos et al., *QuaRot* — [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
- Gu et al., *When Attention Sink Emerges* — [arXiv:2404.10171](https://arxiv.org/abs/2404.10171)
- DeepSeek-AI, *DeepSeek-V2 (Multi-head Latent Attention)* — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- Zandieh et al., *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* — [arXiv:2406.03482](https://arxiv.org/abs/2406.03482)
- Zandieh et al., *TurboQuant* — [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
