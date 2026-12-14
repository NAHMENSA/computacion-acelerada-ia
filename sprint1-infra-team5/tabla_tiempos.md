# Tabla de tiempos — Sprint 1 (Team 5)

**SHA de evidencia GPU:** `7cdfb8e8b5c20e5646eee27750dad854fde3d82f`
**SHA de evidencia CPU:** `e7aca60995d15913c3ca251ba7fdf8e6117d503d`

**Entornos medidos**

| Entorno | Hardware | SO | Python | JAX |
| :--- | :--- | :--- | :--- | :--- |
| CPU local | Intel Core i7-5500U, 2 núcleos / 4 hilos, 2.4 GHz, 15.88 GiB RAM | Windows 10 Pro 10.0.19045 | 3.11.4 | 0.10.2 (CPU) |
| GPU RunPod | NVIDIA RTX A4000, 15 352 MiB VRAM · Intel Xeon Gold 6133 · driver 595.112.13 (CUDA 13.2) | Ubuntu 22.04 (contenedor) | 3.10.12 | 0.6.2 (`jax-cuda12-plugin` 0.6.2) |

## Mediciones JAX

| Dispositivo | Backend | Framework | Carga | Variante | Primera llamada (ms) | p50 (ms) | p95 (ms) | N | Equivalencia | Throughput (p50) | Estado |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| CPU | cpu | JAX 0.10.2 | `bench.py` 512×512 | sin jit | 292.6543 | 8.7607 | 23.4290 | 30 | ✅ | ~30.6 GFLOP/s* | Medido |
| CPU | cpu | JAX 0.10.2 | `bench.py` 512×512 | jit | 36.4572 | 6.0622 | 8.0006 | 30 | ✅ | ~44.3 GFLOP/s* | Medido |
| CPU | cpu | JAX 0.10.2 | Wellness 8×384 | sin jit | 577.2481 | 0.8722 | 1.9889 | 30 | ✅ | ~9,172 textos/s | Medido |
| CPU | cpu | JAX 0.10.2 | Wellness 8×384 | jit | 193.8547 | 0.2204 | 0.4682 | 30 | ✅ | ~36,298 textos/s | Medido |
| GPU RTX A4000 | gpu | JAX 0.6.2 | `bench.py` 512×512 | sin jit | 1235.9015 | 0.2565 | 0.2687 | 30 | ✅ | ~1,046 GFLOP/s* | Medido |
| GPU RTX A4000 | gpu | JAX 0.6.2 | `bench.py` 512×512 | jit | 722.4955 | 0.1707 | 0.1974 | 30 | ✅ | ~1,572 GFLOP/s* | Medido |
| GPU RTX A4000 | gpu | JAX 0.6.2 | Wellness 8×384 | sin jit | 1378.0221 | 1.0056 | 1.1436 | 30 | ✅ | ~7,954 textos/s | Medido |
| GPU RTX A4000 | gpu | JAX 0.6.2 | Wellness 8×384 | jit | 539.2799 | 0.1359 | 0.1472 | 30 | ✅ | ~58,855 textos/s | Medido |
| TPU | — | — | — | — | — | — | — | — | — | — | **No disponible** |

\* GFLOP/s aproximado: 2·512³ FLOPs / p50. Es una estimación aritmética, no un roofline.
p95 calculado con `numpy.percentile` (interpolación lineal) sobre las 30 muestras crudas.

## Speed-up GPU vs CPU (p50)

| Carga | p50 CPU | p50 GPU | Speed-up (CPU/GPU) |
| :--- | ---: | ---: | ---: |
| `bench.py` sin jit | 8.7607 ms | 0.2565 ms | **34.2×** |
| `bench.py` jit | 6.0622 ms | 0.1707 ms | **35.5×** |
| Wellness sin jit | 0.8722 ms | 1.0056 ms | **0.87×** (CPU más rápida) |
| Wellness jit | 0.2204 ms | 0.1359 ms | **1.62×** |

## Speed-up JIT vs sin JIT (p50, por dispositivo)

| Carga | CPU sin JIT | CPU JIT | Speed-up CPU | GPU sin JIT | GPU JIT | Speed-up GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bench.py` | 8.7607 ms | 6.0622 ms | **1.45×** | 0.2565 ms | 0.1707 ms | **1.50×** |
| Wellness | 0.8722 ms | 0.2204 ms | **3.96×** | 1.0056 ms | 0.1359 ms | **7.40×** |

> El speed-up corresponde únicamente al componente medido. No se extrapola al sistema Wellness completo (limitación de Amdahl).

## Valor agregado: encoder real `all-MiniLM-L6-v2` (PyTorch)

Medido con `minilm_bench.py` en el mismo Pod: `sentence-transformers` 6.3.0, `torch` 2.14.1, 8 textos, lote 8, embedding de 384 dimensiones, 1 primera llamada + 3 calentamientos + 30 muestras.

| Dispositivo | Framework | p50 (ms) | p95 (ms) | Throughput (p50) | Equivalencia |
| :--- | :--- | ---: | ---: | ---: | :---: |
| CPU (Xeon Gold 6133 del Pod) | torch 2.14.1 | 295.5963 | 494.7405 | ~27.1 textos/s | ✅ |
| GPU RTX A4000 | torch 2.14.1 + CUDA 13.0 | 11.9605 | 18.6819 | ~668.9 textos/s | ✅ |

- **Speed-up GPU vs CPU: 24.7×** sobre el encoder real, no sobre el proxy.
- **Equivalencia:** `max_abs_diff = 1.64e-07` entre embeddings CPU y GPU (`atol=1e-4`).
- La primera llamada incluye carga de pesos y warmup de kernels CUDA (GPU 548.7444 ms vs CPU 1530.2001 ms).

## Muestras crudas

- `salidas/cpu_ejemplo_sintetico.txt` — 30 muestras por variante de `bench.py` en CPU.
- `salidas/wellness_cpu.txt` — 30 muestras por variante de Wellness en CPU.
- `salidas/cpu_info.txt` — CPU, RAM y GPU local.
- `salidas/gpu_ejemplo_sintetico.txt` — 30 muestras por variante de `bench.py` en GPU.
- `salidas/wellness_gpu.txt` — 30 muestras por variante de Wellness en GPU.
- `salidas/minilm_gpu.txt` — salida cruda de CPU vs GPU del encoder MiniLM.
- `salidas/gpu_info.txt` — GPU, driver, CUDA, CPU y RAM del Pod.

## Lectura de resultados

- La primera llamada con `jit` incluye compilación XLA; en GPU además incluye inicialización de cuBLAS/cuDNN. Por eso es cientos de veces mayor que la mediana.
- La variante sin `jit` explícito también tiene una primera llamada costosa por la compilación de operaciones.
- **`bench.py` escala como se espera en GPU** (≈35×), porque la matriz 512×512 amortiza el costo de lanzamiento de kernels.
- **Wellness sin `jit` es más lenta en GPU que en CPU** (1.0056 ms vs 0.8722 ms): el MLP 8×384 es demasiado pequeño y el costo dominante es el *launch overhead* de decenas de kernels. Con `jit` XLA fusiona la operación y la GPU pasa a 1.62×.
- La equivalencia numérica se verificó con `rtol=1e-4, atol=1e-4`; en Wellness JAX el `max_abs_diff` fue `9.16e-05` en GPU y `8.94e-08` en CPU.
- **Las versiones de JAX difieren entre entornos** (0.10.2 en CPU local, 0.6.2 en GPU): `jax[cuda11_pip]` ya no existe y JAX 0.10.2 exige Python ≥ 3.11, mientras la imagen elegida trae Python 3.10. La comparación se reporta por separado según el protocolo; el speed-up interno JIT vs sin JIT es válido dentro de cada entorno.
- El encoder MiniLM se midió en el mismo Pod, por lo que su línea base CPU corresponde al Xeon Gold 6133 y **no** al i7-5500U local.
