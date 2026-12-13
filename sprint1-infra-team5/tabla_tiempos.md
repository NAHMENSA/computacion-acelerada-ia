# Tabla de tiempos — Sprint 1 (Team 5)

**SHA de evidencia:** `e7aca60995d15913c3ca251ba7fdf8e6117d503d`
**Entorno:** Windows 10 Pro · Python 3.11.4 · JAX 0.10.2 · CPU Intel i7-5500U

| Dispositivo | Backend | Framework | Carga | Variante | Primera llamada (ms) | p50 (ms) | p95 (ms) | N | Equivalencia | Throughput (p50) | Estado |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| CPU | cpu | JAX 0.10.2 | `bench.py` 512×512 | sin jit | 292.6543 | 8.7607 | 23.4290 | 30 | ✅ | ~30.6 GFLOP/s* | Medido |
| CPU | cpu | JAX 0.10.2 | `bench.py` 512×512 | jit | 36.4572 | 6.0622 | 8.0006 | 30 | ✅ | ~44.3 GFLOP/s* | Medido |
| CPU | cpu | JAX 0.10.2 | Wellness 8×384 | sin jit | 577.2481 | 0.8722 | 1.9889 | 30 | ✅ | ~9,172 textos/s | Medido |
| CPU | cpu | JAX 0.10.2 | Wellness 8×384 | jit | 193.8547 | 0.2204 | 0.4682 | 30 | ✅ | ~36,298 textos/s | Medido |
| GPU RTX 3090 (RunPod) | — | — | — | — | — | — | — | — | — | — | **No ejecutado** |
| TPU | — | — | — | — | — | — | — | — | — | — | **No disponible** |

\* GFLOP/s aproximado: 2·512³ FLOPs / p50. Es una estimación aritmética, no un roofline.

## Speed-up (JIT vs sin JIT, p50)

| Carga | p50 sin JIT | p50 JIT | Speed-up |
| :--- | ---: | ---: | ---: |
| `bench.py` | 8.7607 ms | 6.0622 ms | **1.45×** |
| Wellness | 0.8722 ms | 0.2204 ms | **3.96×** |

> El speed-up corresponde únicamente al componente medido. No se extrapola al sistema Wellness completo (limitación de Amdahl).

## Muestras crudas

- `salidas/cpu_ejemplo_sintetico.txt` — 30 muestras por variante de `bench.py`.
- `salidas/wellness_cpu.txt` — 30 muestras por variante de Wellness.
- `salidas/cpu_info.txt` — CPU, RAM y GPU local.

## Lectura de resultados

- La primera llamada con `jit` incluye compilación XLA; por eso es mayor que la mediana.
- La variante sin `jit` explícito también tiene una primera llamada costosa por la compilación de operaciones.
- La equivalencia numérica se verificó con `rtol=1e-4, atol=1e-4`; en Wellness el `max_abs_diff` fue `8.94e-08`.
- La GPU no se midió: el MCP de RunPod requiere autenticación y no se creó ningún Pod.
