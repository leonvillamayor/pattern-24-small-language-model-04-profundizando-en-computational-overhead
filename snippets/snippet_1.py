"""
Episodio 4 - Patrón 24: Small Language Model
Demuestra el "Computational Overhead" al escalar de prototipo a producción.

Requisitos:
    pip install numpy psutil

Conceptos ilustrados:
    1. Cold-start overhead (carga de pesos/tokenizer).
    2. Coste de un forward pass (memoria + FLOPs aproximados).
    3. Latencia p50/p95 frente a carga concurrente (mini stress-test).
    4. Brecha prototipo-vs-producción.
"""

from __future__ import annotations

import asyncio
import statistics
import time
import tracemalloc
from dataclasses import dataclass, field

import numpy as np
import psutil


# ---------------------------------------------------------------------------
# 1. Mini "LLM" didactico: solo para representar el coste de un forward pass.
#    En un LLM real, este paso equivale a self-attention + MLP por capa.
# ---------------------------------------------------------------------------
@dataclass
class MiniLLM:
    """Representacion toy de un transformer denso."""

    vocab_size: int = 32_000
    hidden_dim: int = 768
    n_layers: int = 12
    weights: list[np.ndarray] = field(default_factory=list)

    def load(self) -> None:
        """Simula la carga de pesos desde disco a RAM/VRAM."""
        # ~2 bytes por parametro (bf16). 12 * (768*768*4) ~ 28 MB toy.
        rng = np.random.default_rng(seed=42)
        for _ in range(self.n_layers):
            w = rng.standard_normal(
                (self.hidden_dim, self.hidden_dim * 4)
            ).astype(np.float16)
            self.weights.append(w)

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        """Un forward pass aproximado: O(seq_len * hidden_dim^2 * n_layers)."""
        x = np.asarray(tokens, dtype=np.float16)
        for w in self.weights:
            # Simulacion barata: multiplicacion matricial.
            x = x @ w[:, : x.shape[-1]]
        return x

    @property
    def param_count(self) -> int:
        return sum(w.size for w in self.weights)

    def estimated_gib(self) -> float:
        # 2 bytes por parametro (bf16/fp16).
        return (self.param_count * 2) / (1024**3)


# ---------------------------------------------------------------------------
# 2. Metricas basicas de overhead.
# ---------------------------------------------------------------------------
@dataclass
class LatencyStats:
    p50_ms: float
    p95_ms: float
    mean_ms: float

    def __str__(self) -> str:
        return (
            f"p50={self.p50_ms:7.2f} ms  "
            f"p95={self.p95_ms:7.2f} ms  "
            f"mean={self.mean_ms:7.2f} ms"
        )


def measure_latency(
    model: MiniLLM, batch: np.ndarray, n_runs: int = 30
) -> LatencyStats:
    """Mide latencia de n_runs forward passes single-batch."""
    samples_ms: list[float] = []
    # Warmup: importante en benchmark; la primera iteracion paga JIT/cold cache.
    _ = model.forward(batch)
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model.forward(batch)
        samples_ms.append((time.perf_counter() - t0) * 1000)
    samples_ms.sort()
    return LatencyStats(
        p50_ms=samples_ms[int(0.50 * len(samples_ms))],
        p95_ms=samples_ms[int(0.95 * len(samples_ms))],
        mean_ms=statistics.fmean(samples_ms),
    )


# ---------------------------------------------------------------------------
# 3. Cold start: tracemalloc para RAM peak durante la carga.
# ---------------------------------------------------------------------------
def measure_cold_start() -> tuple[MiniLLM, float, float]:
    tracemalloc.start()
    model = MiniLLM()
    t0 = time.perf_counter()
    model.load()
    load_seconds = time.perf_counter() - t0
    _current, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return model, load_seconds, peak_bytes / (1024**2)


# ---------------------------------------------------------------------------
# 4. Stress test asincrono: prototipo vs "produccion".
# ---------------------------------------------------------------------------
async def serve_one(model: MiniLLM, batch: np.ndarray) -> float:
    t0 = time.perf_counter()
    # En produccion esto seria await model.generate_async(...).
    await asyncio.to_thread(model.forward, batch)
    return (time.perf_counter() - t0) * 1000


async def stress(
    model: MiniLLM, batch: np.ndarray, n_requests: int, concurrency: int
) -> LatencyStats:
    sem = asyncio.Semaphore(concurrency)

    async def one() -> float:
        async with sem:
            return await serve_one(model, batch)

    timings = await asyncio.gather(*(one() for _ in range(n_requests)))
    timings_ms = sorted(t for t in timings if t > 0)
    if not timings_ms:
        raise RuntimeError("No se pudieron medir latencias.")
    return LatencyStats(
        p50_ms=statistics.median(timings_ms),
        p95_ms=timings_ms[int(0.95 * len(timings_ms)) - 1],
        mean_ms=statistics.fmean(timings_ms),
    )


# ---------------------------------------------------------------------------
# 5. Demo end-to-end.
# ---------------------------------------------------------------------------
def main() -> None:
    process = psutil.Process()

    # --- Fase prototipo: una sola consulta ----------------------------------
    print("=" * 70)
    print("FASE PROTOTIPO: 1 consulta unica")
    print("=" * 70)

    model, load_s, peak_mib = measure_cold_start()
    print(
        f"Cold-start load: {load_s:6.2f} s | "
        f"RAM peak (tracemalloc): {peak_mib:7.1f} MiB | "
        f"Parametros: {model.param_count/1e6:6.2f} M "
        f"(~{model.estimated_gib()*1024:6.1f} MiB en fp16)"
    )

    rng = np.random.default_rng(seed=0)
    single = rng.integers(0, model.vocab_size, size=(1, 64))
    proto = measure_latency(model, single, n_runs=20)
    print(f"Latencia prototipo (seq=64, batch=1): {proto}")

    # --- Fase "produccion": N requests con concurrencia limitada ------------
    print()
    print("=" * 70)
    print("FASE PRODUCCION: 200 requests, concurrencia=8")
    print("=" * 70)
    prod = asyncio.run(stress(model, single, n_requests=200, concurrency=8))
    print(f"Latencia produccion: {prod}")
    print(
        f"Degradation p95 vs prototipo: "
        f"{(prod.p95_ms / max(proto.p95_ms, 1e-6)):.1f}x"
    )

    # --- Coste aproximado en FLOPs ------------------------------------------
    seq_len = single.shape[1]
    flops_per_token = 2 * model.param_count  # regla de orden 2*N para forward
    total_flops = flops_per_token * seq_len
    print(
        f"FLOPs aproximados por forward (seq={seq_len}): "
        f"{total_flops/1e9:.2f} GFLOPs"
    )

    rss_mib = process.memory_info().rss / (1024**2)
    print(f"RSS del proceso al terminar: {rss_mib:.1f} MiB")


if __name__ == "__main__":
    main()