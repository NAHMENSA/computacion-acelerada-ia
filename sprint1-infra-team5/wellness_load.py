"""Carga delimitada de Wellness sobre JAX (proxy de inferencia/embedding).

No es el encoder de produccion all-MiniLM-L6-v2 (PyTorch); es un proxy
determinista de una inferencia pequena para medir el procedimiento en CPU/GPU.
"""

from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

SEED = 0
BATCH = 8
IN_DIM = 384
HIDDEN = 256
OUT_DIM = 384


def infer(x, w1, b1, w2, b2):
    hidden = jax.nn.relu(x @ w1 + b1)
    out = hidden @ w2 + b2
    return out / (jnp.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def measure(operation, *args):
    start = perf_counter()
    result = operation(*args).block_until_ready()
    return (perf_counter() - start) * 1000, result


def main():
    rng = np.random.default_rng(SEED)
    host_x = rng.standard_normal((BATCH, IN_DIM)).astype(np.float32)
    host_w1 = (rng.standard_normal((IN_DIM, HIDDEN)) / np.sqrt(IN_DIM)).astype(np.float32)
    host_b1 = np.zeros((HIDDEN,), dtype=np.float32)
    host_w2 = (rng.standard_normal((HIDDEN, OUT_DIM)) / np.sqrt(HIDDEN)).astype(np.float32)
    host_b2 = np.zeros((OUT_DIM,), dtype=np.float32)

    device = jax.devices()[0]
    x = jax.device_put(host_x, device).block_until_ready()
    w1 = jax.device_put(host_w1, device).block_until_ready()
    b1 = jax.device_put(host_b1, device).block_until_ready()
    w2 = jax.device_put(host_w2, device).block_until_ready()
    b2 = jax.device_put(host_b2, device).block_until_ready()

    hidden_ref = np.maximum(host_x @ host_w1 + host_b1, 0.0)
    out_ref = hidden_ref @ host_w2 + host_b2
    reference = out_ref / (np.linalg.norm(out_ref, axis=1, keepdims=True) + 1e-9)

    print("jax", jax.__version__, "backend", jax.default_backend(), "devices", jax.devices())
    print("input", host_x.shape, host_x.dtype, "weights", host_w1.shape, host_w2.shape)
    print("wellness_load: proxy de inferencia/embedding (no MiniLM de produccion)")

    variants = (("sin jit explicito", infer), ("jit", jax.jit(infer)))
    for label, operation in variants:
        first_ms, result = measure(operation, x, w1, b1, w2, b2)
        for _ in range(3):
            measure(operation, x, w1, b1, w2, b2)
        samples = [measure(operation, x, w1, b1, w2, b2)[0] for _ in range(30)]
        np.testing.assert_allclose(np.asarray(result), reference, rtol=1e-4, atol=1e-4)
        max_abs = float(np.max(np.abs(np.asarray(result) - reference)))
        print(label, "primera llamada ms:", first_ms, "mediana ms:", median(samples), "max_abs_diff:", max_abs)
        print("muestras ms:", samples)


if __name__ == "__main__":
    main()
