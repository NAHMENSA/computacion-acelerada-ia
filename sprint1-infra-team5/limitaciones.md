# Limitaciones — Sprint 1 (Team 5)

**SHA de evidencia:** GPU `7cdfb8e8b5c20e5646eee27750dad854fde3d82f` · CPU `e7aca60995d15913c3ca251ba7fdf8e6117d503d`

## 1. GPU medida con versiones distintas de JAX

- La GPU **sí se ejecutó** en un Pod RTX A4000 de RunPod, pero no fue posible igualar la versión de JAX del entorno CPU:
  - `jax[cuda11_pip]` fue retirado (el soporte CUDA 11 terminó en JAX 0.4.30).
  - JAX 0.10.2 (usado en CPU) exige Python ≥ 3.11, y la imagen `runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04` trae Python 3.10.12.
- Se usó **`jax[cuda12]==0.6.2`** sobre el driver CUDA 13.2 del host. El protocolo exige reportar por separado experimentos con versiones distintas: el speed-up CPU↔GPU se reporta, pero el speed-up *JIT vs sin JIT* solo es comparable dentro de cada entorno.
- Al instalar `torch`/`sentence-transformers` con `numpy<2`, JAX dejó de importar (`ml_dtypes` compilado contra NumPy 2). Las mediciones JAX se hicieron **antes** de ese cambio y quedan válidas; repetirlas exige reinstalar NumPy 2.
- El Pod se destruyó al terminar la recolección; no quedan cargos activos.

## 2. Ausencia de GPU local / CUDA

- `nvidia-smi` no existe en el equipo.
- Los adaptadores detectados son Intel HD Graphics 5500 y AMD FirePro M4150 (1 GB cada uno), sin CUDA.
- La única ruta medida es CPU.

## 3. TPU no disponible

- No hay acceso a TPU local ni en RunPod.
- No se ejecutó una comparación TPU.

## 4. Carga Wellness: proxy + medición complementaria del encoder real

- `wellness_load.py` implementa un **proxy determinista de inferencia/embedding** en JAX (lote 8×384, MLP 384→256→384, ReLU y normalización L2).
- **No es** el encoder `all-MiniLM-L6-v2` de producción (PyTorch + `sentence-transformers`), que se midió **por separado como valor agregado** en `minilm_bench.py` (CPU vs GPU, sin Recall@5 sobre un corpus SeniorVital).
- Queda pendiente integrar MiniLM al pipeline RAG y evaluar calidad con Recall@5 sobre datos reales.
- La tolerancia usada es la del laboratorio/protocolo (`rtol=1e-4, atol=1e-4`); la fuente no fija una tolerancia específica para el encoder MiniLM.

## 5. Alcance de la medición

- Se mide un componente local aislado; no se incluye FastAPI, Supabase, Gemini/OpenRouter ni el pipeline RAG completo.
- El speed-up observado no se extrapola al sistema Wellness completo.
- No se midió memoria del dispositivo, uso de CPU por proceso ni tiempo de transferencia por separado; solo se midió el cómputo con `block_until_ready()`.
- En GPU, las cargas pequeñas están dominadas por *launch overhead*: Wellness sin `jit` resultó 0.87× (más lenta que la CPU). El resultado no es un defecto de la GPU sino del tamaño de la operación.

## 6. Fecha y vigencia

- Fecha de ejecución CPU: **2026-12-13**; GPU: **2026-12-14 01:39 UTC**.
- La fuente `01-ejecutar.md` fija entrega el **10/11/2026**; se recomienda validar la vigencia con la docente.

## 7. CI

- Las fuentes no exigen CI para este Sprint 1 técnico (V-9).
- No se configuró un workflow específico en `computacion-acelerada-ia`.

## 8. Reproducibilidad

- El entorno CPU se creó con Python 3.11.4 (no con el Python 3.14 del sistema) para asegurar compatibilidad con JAX.
- Las versiones están congeladas en `requirements-lock.txt` (CPU) y `requirements-lock-gpu.txt` (GPU).
- Las salidas crudas y los comandos están versionados; los pesos de MiniLM no se versionan (se descargan desde Hugging Face en tiempo de ejecución).
