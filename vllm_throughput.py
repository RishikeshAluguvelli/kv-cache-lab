"""vLLM throughput benchmark — the serving-engine half of the KV cache story.

Measures generation throughput as a function of batch size. On a single GPU the
decode phase is memory-bandwidth-bound, so vLLM's PagedAttention + continuous
batching turn extra batch slots into nearly free throughput: expect ~80x more
tokens/sec at batch 64 than at batch 1 for a 7B model on an H100.

Kept out of the notebook on purpose: vLLM wants to claim most of the GPU at
startup (a stale Jupyter kernel holding cached tensors breaks that), and its
install pulls several GB of wheels. This script preflights both before touching
anything.

Usage:
    python vllm_throughput.py                                 # defaults
    python vllm_throughput.py --model Qwen/Qwen2.5-7B --batches 1 8 32 64
    python vllm_throughput.py --skip-preflight               # I know what I'm doing
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

MIN_FREE_DISK_GB = 25   # vLLM wheels + model download headroom
MIN_FREE_VRAM_FRAC = 0.85


def preflight() -> bool:
    """Non-destructive environment checks. Prints fixes; never deletes anything."""
    ok = True

    free_gb = shutil.disk_usage(Path.home()).free / 1e9
    print(f"[preflight] free disk: {free_gb:.0f} GB", end="")
    if free_gb < MIN_FREE_DISK_GB:
        ok = False
        print(f"  — LOW (want >= {MIN_FREE_DISK_GB} GB). Suggested cleanup:")
        print("    pip cache purge")
        print("    huggingface-cli delete-cache        # drop stale model snapshots")
        print("    docker system prune                 # if running in a container host")
    else:
        print("  — ok")

    try:
        import torch
        if not torch.cuda.is_available():
            print("[preflight] no CUDA device visible — vLLM needs a GPU")
            return False
        free_b, total_b = torch.cuda.mem_get_info()
        frac = free_b / total_b
        print(f"[preflight] free VRAM: {free_b / 2**30:.1f} / {total_b / 2**30:.0f} GiB "
              f"({frac:.0%})", end="")
        if frac < MIN_FREE_VRAM_FRAC:
            ok = False
            print("  — another process is holding the GPU.")
            print("    Shut down Jupyter kernels / other jobs first (check nvidia-smi);")
            print("    vLLM pre-allocates ~90% of the card and will fail to start.")
        else:
            print("  — ok")
    except ImportError:
        print("[preflight] torch not installed — install requirements.txt first")
        return False

    try:
        import vllm  # noqa: F401
        print("[preflight] vllm is installed")
    except ImportError:
        ok = False
        print("[preflight] vllm not installed. Install with:")
        print("    pip install vllm")

    return ok


def run_benchmark(model: str, batches: list[int], max_tokens: int, max_model_len: int):
    from vllm import LLM, SamplingParams

    engine = LLM(model=model, dtype="float16", max_model_len=max_model_len)
    params = SamplingParams(max_tokens=max_tokens, temperature=0)
    prompt = ("Electricity transformed manufacturing in ways its inventors never "
              "anticipated. Factories reorganized entire production lines around")

    print(f"\n{model} · {max_tokens} tokens/request · greedy\n")
    print(f"{'batch':>6} {'time':>8} {'tokens':>8} {'tok/s':>9} {'ms/req':>8}")
    scaling = []
    for batch in batches:
        t0 = time.perf_counter()
        outs = engine.generate([prompt] * batch, params)
        dt = time.perf_counter() - t0
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        scaling.append((batch, n_tok / dt))
        print(f"{batch:>6} {dt:>7.2f}s {n_tok:>8} {n_tok / dt:>9.0f} {dt / batch * 1000:>7.0f}")

    if len(scaling) > 1:
        print(f"\n{scaling[-1][1] / scaling[0][1]:.0f}x throughput from "
              f"batch {scaling[0][0]} to batch {scaling[-1][0]}.")
    return scaling


def plot(scaling, model: str, out: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed — skipping plot)")
        return
    batches, rates = zip(*scaling)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(batches, rates, "o-", lw=2, color="darkorange", markersize=8)
    for b, r in scaling:
        ax.annotate(f"{r:.0f}", (b, r), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontweight="bold")
    ax.set(xlabel="batch size", ylabel="throughput (tok/s)", xscale="log", yscale="log",
           title=f"vLLM throughput scaling · {model}")
    ax.set_xticks(batches, [str(b) for b in batches])
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"plot saved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--out", default="vllm_scaling.png")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()

    if not args.skip_preflight and not preflight():
        print("\nPreflight failed — fix the issues above (or pass --skip-preflight).")
        sys.exit(1)

    scaling = run_benchmark(args.model, args.batches, args.max_tokens, args.max_model_len)
    plot(scaling, args.model, args.out)


if __name__ == "__main__":
    main()
