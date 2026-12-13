# Sprint 1 — Preparación de la infraestructura y ejecución acelerada (Team 5)

| Campo | Valor |
| :--- | :--- |
| **Título** | Sprint 1 — Infraestructura y ejecución acelerada |
| **Versión** | 1.0 |
| **Fecha de ejecución** | 2026-12-13 |
| **Equipo** | Team 5 — Daniel Alejandro Sánchez Ávila · Abdénago Nahmens |
| **Curso** | Computación Acelerada para IA — Dra. Yaskelly Yedra |
| **Estado** | Línea base CPU completa. GPU/TPU pendientes por bloqueo de acceso a RunPod |
| **SHA de evidencia** | `e7aca60995d15913c3ca251ba7fdf8e6117d503d` |
| **Fuentes** | `01-ejecutar.md`, `01-ejecucion Laboratorio 1.md`, `01-fundamentos.md`, `protocolo.md`, `README.md`, `Sprint 1 Objetivos alcance y pipeline de ejecución.md`, `Es imprescindible tener el ecosistema SeniorVital 2.0 en producción para desarrollar el Sprint 1.md`, `Sprint 1 Línea base GPU del codificador MiniLM para SeniorVital.md` |

---

## 1. Resumen ejecutivo

Se preparó un entorno reproducible con Python 3.11.4 y JAX 0.10.2 sobre CPU, se ejecutó el instrumento docente `bench.py` sin alteraciones y se implementó una carga delimitada de Wellness en JAX (`wellness_load.py`). Ambas ejecuciones imprimen el dispositivo antes de medir, usan semilla fija, transfieren los tensores con `device_put` fuera del cronómetro, realizan una primera llamada, tres calentamientos, 30 muestras y mediana, y verifican equivalencia numérica con `rtol=1e-4, atol=1e-4`.

**Resultado principal:** la ruta CPU quedó medida y verificada. La ruta GPU con RTX 3090 **no se ejecutó**: el MCP de RunPod requiere autenticación OAuth y no fue posible crear el Pod. No se creó ningún recurso facturable, por lo que no hay Pod que destruir. La limitación se documenta en `limitaciones.md`.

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
| **GPU NVIDIA** | Necesaria para una comparación acelerada; el Pod RTX 3090 no pudo crearse porque el MCP de RunPod no está autenticado | **Pendiente / no medida** |
| **TPU** | No hay acceso a TPU en el entorno local ni en RunPod | **No disponible** |

**Justificación:** la carga es pequeña (matriz 512×512 y un MLP 8×384), por lo que la CPU permite validar el procedimiento completo con bajo costo. La GPU aportaría paralelismo, pero su evidencia queda pendiente por un bloqueo de acceso, no por incompatibilidad de la carga. No se extrapola el speed-up al sistema Wellness completo.

### 3.5 Ubicación de XLA

XLA se aplica en la compilación de `jax.jit(multiply)` y `jax.jit(infer)`. La primera llamada de cada variante incluye la compilación XLA; las llamadas posteriores usan el ejecutable compilado. En CPU, `jaxlib` provee el cliente XLA CPU; en GPU, el backend CUDA de JAX usaría XLA GPU.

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

Las versiones completas están en `requirements-lock.txt`.

### 4.2 Archivos y comandos

- `bench.py` — instrumento docente, sin alteraciones.
- `wellness_load.py` — carga Wellness en JAX (proxy documentado).
- `requirements-lock.txt` — `pip freeze`.
- `salidas/cpu_ejemplo_sintetico.txt` — salida cruda de `bench.py`.
- `salidas/wellness_cpu.txt` — salida cruda de la carga Wellness.
- `salidas/cpu_info.txt` — CPU, RAM y GPU local.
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

**SHA de la evidencia:** `e7aca60995d15913c3ca251ba7fdf8e6117d503d`.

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

La tabla consolidada y las muestras están en `tabla_tiempos.md` y `salidas/`.

### 5.2 Recursos

- CPU: Intel Core i7-5500U, 2 núcleos / 4 hilos, 2.4 GHz.
- RAM: 15.88 GiB.
- GPU local: Intel HD Graphics 5500 y AMD FirePro M4150 (sin CUDA; `nvidia-smi` ausente).
- GPU remota: **no ejecutada** (RunPod MCP sin autenticación).
- TPU: **no disponible**.

---

## 6. Criterios de aceptación (CA)

| ID | Criterio | Estado |
| :--- | :--- | :---: |
| CA-1 | Backend identificado | ✅ CPU (`jax.default_backend() == cpu`) |
| CA-2 | Verificación numérica superada | ✅ `rtol=1e-4, atol=1e-4` |
| CA-3 | Muestras por ejecución registradas | ✅ 30 por variante |
| CA-4 | Comando, entorno, salida cruda, tabla, diagrama y limitaciones | ✅ |
| CA-5 | Versiones conservadas (`pip freeze`) | ✅ |
| CA-6 | Commit, dependencias y comandos | ✅ SHA `e7aca6…` |
| CA-7 | Decisión de infraestructura/framework/compilación justificada | ✅ |
| CA-8 | Limitaciones y ruta CPU documentadas | ✅ |

> La comparación GPU/TPU no forma parte de los CA del Sprint 1 técnico, pero se declara como pendiente en `limitaciones.md`.

---

## 7. Vacíos encontrados (V-2 a V-17)

| ID | Vacío | Estado en esta entrega |
| :--- | :--- | :--- |
| V-2 | `protocolo.md` | **Resuelto:** existe en `docs/laboratorios/protocolo.md`; se usó su criterio de p50/p95, muestras y evidencia. |
| V-3 | Carga Wellness concreta | **Parcial:** se usó un proxy JAX documentado; el encoder MiniLM de producción queda pendiente. |
| V-4 | Tolerancias de equivalencia | **Resuelto:** `rtol=1e-4, atol=1e-4` del laboratorio/protocolo. |
| V-5 | Responsables por etapa | **Pendiente:** no consta asignación formal. |
| V-6 | Hardware disponible | **Resuelto parcial:** CPU local; no GPU NVIDIA local; RunPod bloqueado. |
| V-7 | Fecha/versión | **Resuelto:** 2026-12-13, versión 1.0; la fuente fija entrega 10/11/2026 (validar vigencia). |
| V-8 | Ceremonias/artefactos de gestión | **Pendiente.** |
| V-9 | CI para este Sprint | **No requerido por las fuentes; no configurado.** |
| V-10 | Costo/cuota | **CPU local $0; GPU no aprovisionada; estimación pendiente.** |
| V-11 | Versión de framework | **Resuelto:** JAX 0.10.2 / Python 3.11.4. |
| V-12 | Modelo local / acceso HF | **No aplica:** no se usó MiniLM local; se usó proxy JAX. |
| V-13 | Entrega por GitHub | **Resuelto:** rama `feature/sprint1-infra-team5` en `computacion-acelerada-ia`. |
| V-14 | Repo público/privado | **No confirmado.** |
| V-15 | Rama vs. directorio | **Resuelto:** rama + `sprint1-infra-team5/`. |
| V-16 | Política de tamaño de artefactos | **No aplica:** salidas pequeñas; sin pesos de modelo. |
| V-17 | Medición de recursos | **Parcial:** CPU/RAM medidas; memoria GPU no disponible. |

---

## 8. Limitaciones y conclusiones

La línea base CPU quedó completa y reproducible. El bloqueo principal es la **falta de autenticación del MCP de RunPod**, que impidió crear el Pod RTX 3090 y ejecutar la comparación GPU; no se creó ningún recurso facturable. El segundo límite es que la carga Wellness es un **proxy JAX**, no el encoder MiniLM de producción. Los detalles están en `limitaciones.md`.

**Conclusión:** el procedimiento de medición, verificación y evidencia está validado en CPU. La comparación GPU queda como el siguiente paso, condicionada a la autenticación de RunPod y a la definición de la carga MiniLM/PyTorch.

---

## 9. Trazabilidad

| Elemento | Fuente |
| :--- | :--- |
| `bench.py`, 512×512, 30 muestras, rtol/atol | `01-ejecucion Laboratorio 1.md` |
| Protocolo de p50/p95, muestras y evidencia | `protocolo.md` |
| Carga Wellness y ruta CPU | `01-ejecutar.md`, `Sprint 1 Objetivos...md` |
| MiniLM/PyTorch y Recall@5 | `Sprint 1 Línea base GPU del codificador MiniLM...md` |
| Política de GitHub, integridad y datos | `docs/politicas/README.md` |
| Recursos y costos | `docs/recursos/infraestructura.md` |
