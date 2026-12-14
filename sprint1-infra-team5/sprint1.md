# Sprint 1 — Preparación de la infraestructura y ejecución acelerada (Team 5)

| Campo | Valor |
| :--- | :--- |
| **Título** | Sprint 1 — Infraestructura y ejecución acelerada |
| **Versión** | 1.0 |
| **Fecha de ejecución** | 2026-12-13 (CPU local) · 2026-12-14 01:39 UTC (GPU RunPod) |
| **Equipo** | Team 5 — Daniel Alejandro Sánchez Ávila · Abdénago Nahmens |
| **Curso** | Computación Acelerada para IA — Dra. Yaskelly Yedra |
| **Estado** | Línea base CPU y GPU completas. TPU no disponible |
| **SHA de evidencia** | `7cdfb8e8b5c20e5646eee27750dad854fde3d82f` (GPU) · `e7aca60995d15913c3ca251ba7fdf8e6117d503d` (CPU) |
| **Fuentes** | `01-ejecutar.md`, `01-ejecucion Laboratorio 1.md`, `01-fundamentos.md`, `protocolo.md`, `README.md`, `Sprint 1 Objetivos alcance y pipeline de ejecución.md`, `Es imprescindible tener el ecosistema SeniorVital 2.0 en producción para desarrollar el Sprint 1.md`, `Sprint 1 Línea base GPU del codificador MiniLM para SeniorVital.md` |

---

## 1. Resumen ejecutivo

Se preparó un entorno reproducible con Python 3.11.4 y JAX 0.10.2 sobre CPU local, y un Pod GPU en RunPod (NVIDIA RTX A4000, JAX 0.6.2 con `jax-cuda12`), se ejecutó el instrumento docente `bench.py` sin alteraciones y se implementó una carga delimitada de Wellness en JAX (`wellness_load.py`). Ambas ejecuciones imprimen el dispositivo antes de medir, usan semilla fija, transfieren los tensores con `device_put` fuera del cronómetro, realizan una primera llamada, tres calentamientos, 30 muestras y mediana, y verifican equivalencia numérica con `rtol=1e-4, atol=1e-4`.

**Resultado principal:** la ruta CPU y la ruta GPU quedaron medidas y verificadas. En `bench.py` (512×512) la GPU es **34–35× más rápida** que la CPU (p50); con `jit` el tiempo baja de 6.06 ms a 0.17 ms. La carga Wellness pequeña (8×384) **no acelera sin `jit`** (0.87× CPU/GPU) por *launch overhead*, y con `jit` queda en **1.62×**. Como valor agregado se midió el encoder real `all-MiniLM-L6-v2` (PyTorch/sentence-transformers), con **24.7× de speed-up GPU vs CPU** y diferencia máxima de `1.64e-07` entre embeddings. El Pod se creó para la evidencia y **se destruyó al terminar**; el costo fue de **$0.23 USD** (56 min a $0.25/h).

---

## 2. Objetivo y alcance

**Sprint Goal:** dejar preparado, ejecutado y documentado un entorno de ejecución acelerada para un componente local de IA de Wellness 2.0, con backend identificado, verificación numérica, evaluación inicial de tiempos y recursos, y decisión de infraestructura justificada.

**Incluido:** entorno aislado, JAX CPU, `bench.py` docente, carga Wellness en JAX, muestras crudas, `pip freeze`, tabla de tiempos, diagrama y limitaciones.

**Excluido:** optimización (Sprint 2), serving/escalado (Sprint 3), despliegue en producción, llamadas a modelos remotos y el encoder MiniLM de producción (PyTorch).

---

## 3. Diseño

### 3.1 Carga sintética de calibración (`bench.py`)

Se copió **íntegro y sin alteraciones** el instrumento del laboratorio:

- Entrada: matriz `512×512` `float32`, generada con `np.random.default_rng(0)` (semilla fija).
- Operación: `matrix @ matrix.T` (producto matricial).
- Transferencia: `jax.device_put(..., jax.devices()[0]).block_until_ready()` **fuera** de la medición.
- Variantes: sin `jit` explícito y con `jax.jit`.
- Medición: primera llamada (incluye compilación cuando corresponde), 3 calentamientos, 30 muestras y mediana.
- Calidad: `np.testing.assert_allclose(..., rtol=1e-4, atol=1e-4)`.

### 3.2 Carga delimitada de Wellness (`wellness_load.py`)

> ⚠️ **Supuesto documentado:** la fuente no fija una carga Wellness única (V-3). Se implementó un **proxy determinista de inferencia/embedding** en JAX, no el encoder de producción `all-MiniLM-L6-v2` (que es PyTorch y requiere CUDA/SentenceTransformers).

- Entrada: lote `8×384` `float32`, semilla fija.
- Pesos: `384→256→384`, ReLU y normalización L2 (simula la salida de un embedding).
- Transferencia de entradas y pesos con `device_put` fuera de la medición.
- Variantes: sin `jit` explícito y con `jax.jit`.
- Medición: primera llamada, 3 calentamientos, 30 muestras, mediana y p95.
- Equivalencia: referencia calculada en NumPy y `assert_allclose(rtol=1e-4, atol=1e-4)`.

### 3.3 Diagrama de flujo de datos y cómputo

```mermaid
flowchart LR
    A["Semilla fija (NumPy)"] --> B["Host: tensores y referencia"]
    B --> C["device_put -> dispositivo"]
    C --> D["Primera llamada (incluye compilacion XLA)"]
    D --> E["3 calentamientos"]
    E --> F["30 muestras con block_until_ready"]
    F --> G["p50 / p95 / mediana"]
    D --> H["assert_allclose rtol=1e-4 atol=1e-4"]
    G --> I["Salida cruda + tabla"]
```

### 3.4 Decisión de infraestructura

| Alternativa | Evaluación para esta carga | Decisión |
| :--- | :--- | :--- |
| **CPU** | Disponible localmente; JAX CPU instalado; carga pequeña y compatible; costo directo $0 | **Seleccionada para la línea base** |
| **GPU NVIDIA** | Comparación acelerada real: Pod en RunPod con RTX A4000 (24 GB de clase, 15 352 MiB), 1 GPU, $0.25/h en Secure Cloud; JAX CUDA instalado y ejecutado | **Seleccionada y medida** |
| **TPU** | No hay acceso a TPU en el entorno local ni en RunPod | **No disponible** |

**Justificación:** la carga sintética mediana (512×512) aprovecha el paralelismo de la GPU y muestra un speed-up de 34–35×; la carga Wellness pequeña (8×384) está dominada por *launch overhead* y solo acelera con `jit` (1.62×). El encoder real MiniLM (24.7×) confirma que la GPU se justifica cuando el lote y el modelo tienen suficiente trabajo por invocación. La TPU seguiría siendo la opción de mayor throughput en teoria, pero no está disponible en el entorno ni en RunPod. No se extrapola el speed-up al sistema Wellness completo.

### 3.5 Ubicación de XLA

XLA se aplica en la compilación de `jax.jit(multiply)` y `jax.jit(infer)`. La primera llamada de cada variante incluye la compilación XLA; las llamadas posteriores usan el ejecutable compilado. En CPU, `jaxlib` provee el cliente XLA CPU; en GPU, el backend CUDA de JAX (`jax-cuda12-plugin`) usa XLA GPU con kernels de cuBLAS/cuDNN. La evidencia de GPU muestra ese costo de compilación en la primera llamada: 1235.90 ms sin `jit` y 722.50 ms con `jit` en `bench.py`, frente a medianas de 0.2565 ms y 0.1707 ms.

---

## 4. Implementación

### 4.1 Versiones

| Componente | Versión |
| :--- | :--- |
| Python | 3.11.4 |
| JAX | 0.10.2 |
| jaxlib | 0.10.2 |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| ml_dtypes | 0.7.0 |
| opt_einsum | 3.4.0 |
| SO | Windows 10 Pro 10.0.19045 |
| **GPU — Python** | 3.10.12 (imagen `runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04`) |
| **GPU — JAX** | 0.6.2 (`jax-cuda12-plugin` 0.6.2, `jaxlib` 0.6.2) |
| **GPU — NumPy** | 1.26.4 (2.2.6 durante la medición JAX) |
| **GPU — hardware** | NVIDIA RTX A4000, 15 352 MiB, driver 595.112.13, CUDA 13.2 del host |
| **GPU — PyTorch** | 2.14.1 (para la medición MiniLM) |

Las versiones completas están en `requirements-lock.txt` (CPU) y `requirements-lock-gpu.txt` (GPU).

### 4.2 Archivos y comandos

- `bench.py` — instrumento docente, sin alteraciones.
- `wellness_load.py` — carga Wellness en JAX (proxy documentado).
- `minilm_bench.py` — valor agregado: encoder real `all-MiniLM-L6-v2` CPU vs GPU.
- `requirements-lock.txt` — `pip freeze` del entorno CPU.
- `requirements-lock-gpu.txt` — `pip freeze` del Pod GPU.
- `salidas/cpu_ejemplo_sintetico.txt` — salida cruda de `bench.py` en CPU.
- `salidas/wellness_cpu.txt` — salida cruda de la carga Wellness en CPU.
- `salidas/cpu_info.txt` — CPU, RAM y GPU local.
- `salidas/gpu_ejemplo_sintetico.txt` — salida cruda de `bench.py` en GPU.
- `salidas/wellness_gpu.txt` — salida cruda de la carga Wellness en GPU.
- `salidas/minilm_gpu.txt` — salida cruda del encoder MiniLM CPU vs GPU.
- `salidas/gpu_info.txt` — GPU, driver, CUDA, CPU y RAM del Pod.
- Comandos exactos en `COMANDOS.md`.

### 4.3 Reproducibilidad

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install jax
$env:JAX_PLATFORMS="cpu"
.\.venv\Scripts\python.exe bench.py
.\.venv\Scripts\python.exe wellness_load.py
.\.venv\Scripts\python.exe -m pip freeze > requirements-lock.txt
```

**SHA de la evidencia:** CPU `e7aca60995d15913c3ca251ba7fdf8e6117d503d`; GPU `7cdfb8e8b5c20e5646eee27750dad854fde3d82f`.

### 4.4 Ruta GPU (RunPod)

```bash
# Dentro del Pod: runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04, RTX A4000
pip install "jax[cuda12]==0.6.2"
cd /workspace && python bench.py > /tmp/bench_gpu.txt 2>&1
cd /workspace && python wellness_load.py > /tmp/wellness_gpu.txt 2>&1

# Valor agregado: encoder real MiniLM
pip install "numpy<2" sentence-transformers && pip install -U torchaudio
cd /workspace && python minilm_bench.py > /tmp/minilm_gpu.txt 2>&1
```

Nota: `jax[cuda11_pip]` **ya no existe** en las versiones actuales de JAX (se retiró tras 0.4.30) y JAX 0.10.2 exige Python ≥ 3.11, mientras la imagen elegida trae Python 3.10. Se usó `jax[cuda12]==0.6.2`, que corre sobre el driver CUDA 13.2 del host. La desviación queda registrada en `limitaciones.md`.

---

## 5. Evaluación inicial

### 5.1 Resultados CPU

| Carga | Variante | Primera llamada (ms) | p50 (ms) | p95 (ms) | N | Equivalencia |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `bench.py` | sin jit | 292.6543 | 8.7607 | 23.4290 | 30 | ✅ |
| `bench.py` | jit | 36.4572 | 6.0622 | 8.0006 | 30 | ✅ |
| Wellness | sin jit | 577.2481 | 0.8722 | 1.9889 | 30 | ✅ |
| Wellness | jit | 193.8547 | 0.2204 | 0.4682 | 30 | ✅ |

- **Equivalencia:** `max_abs_diff = 8.94e-08` en Wellness; `assert_allclose` superado en ambas variantes y en `bench.py`.
- **Speed-up JIT vs sin JIT (p50):** `bench.py` ≈ **1.45×**; Wellness ≈ **3.96×**.
- **Throughput Wellness (lote 8, p50):** ≈ **9,172 textos/s** sin JIT y ≈ **36,298 textos/s** con JIT.
- **Estimación `bench.py`:** ≈ 30.6 GFLOP/s sin JIT y ≈ 44.3 GFLOP/s con JIT (2·512³ FLOPs; estimación, no roofline).

### 5.2 Resultados GPU (RTX A4000)

| Carga | Variante | Primera llamada (ms) | p50 (ms) | p95 (ms) | N | Equivalencia |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `bench.py` | sin jit | 1235.9015 | 0.2565 | 0.2687 | 30 | ✅ |
| `bench.py` | jit | 722.4955 | 0.1707 | 0.1974 | 30 | ✅ |
| Wellness | sin jit | 1378.0221 | 1.0056 | 1.1436 | 30 | ✅ |
| Wellness | jit | 539.2799 | 0.1359 | 0.1472 | 30 | ✅ |

- **Speed-up GPU vs CPU (p50):** `bench.py` **34.2×** sin JIT y **35.5×** con JIT; Wellness **0.87×** sin JIT (la CPU gana por *launch overhead*) y **1.62×** con JIT.
- **Speed-up JIT vs sin JIT en GPU (p50):** `bench.py` **1.50×**; Wellness **7.40×**.
- **Throughput Wellness GPU (lote 8, p50):** ≈ **7,954 textos/s** sin JIT y ≈ **58,855 textos/s** con JIT.
- **Equivalencia:** `max_abs_diff = 9.16e-05` en Wellness (`atol=1e-4`); `assert_allclose` superado en ambas variantes y en `bench.py`.
- **Valor agregado — encoder real `all-MiniLM-L6-v2`:** p50 de **295.5963 ms** en CPU del Pod vs **11.9605 ms** en GPU → **24.7×**; `max_abs_diff = 1.64e-07`.
- **Costo:** Pod RTX A4000 a **$0.25/h** en Secure Cloud, **56 min** de facturación (≈ **$0.23 USD**); destruido al finalizar y verificado con `get-pod` (404) y `list-pods` (vacío).

La tabla consolidada y las muestras están en `tabla_tiempos.md` y `salidas/`.

### 5.3 Recursos

- CPU: Intel Core i7-5500U, 2 núcleos / 4 hilos, 2.4 GHz.
- RAM: 15.88 GiB.
- GPU local: Intel HD Graphics 5500 y AMD FirePro M4150 (sin CUDA; `nvidia-smi` ausente).
- GPU remota: **NVIDIA RTX A4000**, 15 352 MiB VRAM, Xeon Gold 6133, driver 595.112.13 (CUDA 13.2), Pod Secure Cloud en RunPod. Medida y destruida.
- TPU: **no disponible**.

---

## 6. Criterios de aceptación (CA)

| ID | Criterio | Estado |
| :--- | :--- | :---: |
| CA-1 | Backend identificado | ✅ CPU (`cpu`) y GPU (`gpu`, `CudaDevice(id=0)`) |
| CA-2 | Verificación numérica superada | ✅ `rtol=1e-4, atol=1e-4` |
| CA-3 | Muestras por ejecución registradas | ✅ 30 por variante |
| CA-4 | Comando, entorno, salida cruda, tabla, diagrama y limitaciones | ✅ |
| CA-5 | Versiones conservadas (`pip freeze`) | ✅ |
| CA-6 | Commit, dependencias y comandos | ✅ SHA `7cdfb8e…` (GPU) y `e7aca6…` (CPU) |
| CA-7 | Decisión de infraestructura/framework/compilación justificada | ✅ |
| CA-8 | Limitaciones y rutas CPU/GPU documentadas | ✅ |

> La comparación TPU no forma parte de los CA del Sprint 1 técnico y se declara como no disponible en `limitaciones.md`. La GPU quedó cubierta como valor agregado.

---

## 7. Vacíos encontrados (V-2 a V-17)

| ID | Vacío | Estado en esta entrega |
| :--- | :--- | :--- |
| V-2 | `protocolo.md` | **Resuelto:** existe en `docs/laboratorios/protocolo.md`; se usó su criterio de p50/p95, muestras y evidencia. |
| V-3 | Carga Wellness concreta | **Parcial:** proxy JAX documentado + medición complementaria del encoder real `all-MiniLM-L6-v2` (PyTorch) en CPU/GPU. Falta integrarlo al pipeline RAG. |
| V-4 | Tolerancias de equivalencia | **Resuelto:** `rtol=1e-4, atol=1e-4` del laboratorio/protocolo. |
| V-5 | Responsables por etapa | **Pendiente:** no consta asignación formal. |
| V-6 | Hardware disponible | **Resuelto:** CPU local y GPU RTX A4000 en RunPod. Sin GPU NVIDIA local. |
| V-7 | Fecha/versión | **Resuelto:** 2026-12-13, versión 1.0; la fuente fija entrega 10/11/2026 (validar vigencia). |
| V-8 | Ceremonias/artefactos de gestión | **Pendiente.** |
| V-9 | CI para este Sprint | **No requerido por las fuentes; no configurado.** |
| V-10 | Costo/cuota | **Resuelto:** CPU local $0; GPU RTX A4000 a $0.25/h, $0.23 por 56 min de sesión; Pod destruido. |
| V-11 | Versión de framework | **Resuelto:** CPU JAX 0.10.2 / Python 3.11.4; GPU JAX 0.6.2 / Python 3.10.12 (limitación de imagen documentada). |
| V-12 | Modelo local / acceso HF | **Resuelto parcial:** se descargó y midió `all-MiniLM-L6-v2` desde Hugging Face en el Pod; no se versionaron pesos. |
| V-13 | Entrega por GitHub | **Resuelto:** rama `feature/sprint1-infra-team5` en `computacion-acelerada-ia`. |
| V-14 | Repo público/privado | **No confirmado.** |
| V-15 | Rama vs. directorio | **Resuelto:** rama + `sprint1-infra-team5/`. |
| V-16 | Política de tamaño de artefactos | **No aplica:** salidas pequeñas; sin pesos de modelo. |
| V-17 | Medición de recursos | **Parcial:** CPU/RAM medidas; GPU con VRAM y driver documentados; no se capturó utilización ni memoria pico durante la ejecución. |

---

## 8. Limitaciones y conclusiones

La línea base CPU y la línea base GPU quedaron completas y reproducibles. La GPU se aprovisionó en RunPod (RTX A4000, $0.25/h), se midió `bench.py`, la carga Wellness y el encoder real MiniLM, y el Pod se destruyó al terminar. Los límites restantes son: TPU no disponible, la carga Wellness es un proxy JAX (el encoder real se midió aparte como valor agregado), y las versiones de JAX difieren entre CPU (0.10.2) y GPU (0.6.2) porque `jax[cuda11_pip]` ya no existe y la imagen elegida trae Python 3.10. Los detalles están en `limitaciones.md`.

**Conclusión:** el procedimiento de medición, verificación y evidencia está validado en CPU y GPU. La GPU acelera cargas con suficiente trabajo por invocación (34–35× en `bench.py`, 24.7× en MiniLM) y no aporta en cargas minúsculas sin `jit` (0.87× en Wellness), lo que confirma que la decisión de hardware depende del perfil de la carga y no solo de la disponibilidad de GPU.

---

## 9. Trazabilidad

| Elemento | Fuente |
| :--- | :--- |
| `bench.py`, 512×512, 30 muestras, rtol/atol | `01-ejecucion Laboratorio 1.md` |
| Protocolo de p50/p95, muestras y evidencia | `protocolo.md` |
| Carga Wellness y ruta CPU | `01-ejecutar.md`, `Sprint 1 Objetivos...md` |
| MiniLM/PyTorch y Recall@5 | `Sprint 1 Línea base GPU del codificador MiniLM...md` |
| Ruta GPU, costo y entorno del Pod | `salidas/gpu_info.txt`, `requirements-lock-gpu.txt` |
| Política de GitHub, integridad y datos | `docs/politicas/README.md` |
| Recursos y costos | `docs/recursos/infraestructura.md` |
