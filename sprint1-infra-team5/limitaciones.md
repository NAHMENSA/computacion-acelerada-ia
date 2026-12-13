# Limitaciones — Sprint 1 (Team 5)

**SHA de evidencia:** `e7aca60995d15913c3ca251ba7fdf8e6117d503d`

## 1. Bloqueo principal: GPU RunPod no ejecutada

- El MCP de RunPod está registrado, pero `opencode mcp list` lo reporta como **needs authentication**.
- No fue posible crear el Pod RTX 3090 ni ejecutar JAX con CUDA.
- **No se creó ningún Pod ni recurso facturable**, por lo que no hay limpieza pendiente en RunPod.
- Al no haber GPU, no se dispone de memoria de GPU, utilización ni comparación acelerada.

**Próximo paso:** ejecutar `opencode mcp auth runpod`, crear el Pod RTX 3090, instalar JAX CUDA, repetir `bench.py` y `wellness_load.py`, y destruir el Pod al terminar.

## 2. Ausencia de GPU local / CUDA

- `nvidia-smi` no existe en el equipo.
- Los adaptadores detectados son Intel HD Graphics 5500 y AMD FirePro M4150 (1 GB cada uno), sin CUDA.
- La única ruta medida es CPU.

## 3. TPU no disponible

- No hay acceso a TPU local ni en RunPod.
- No se ejecutó una comparación TPU.

## 4. Carga Wellness: proxy, no el encoder de producción

- `wellness_load.py` implementa un **proxy determinista de inferencia/embedding** en JAX (lote 8×384, MLP 384→256→384, ReLU y normalización L2).
- **No es** el encoder `all-MiniLM-L6-v2` de producción, que es PyTorch y requiere `sentence-transformers` + CUDA.
- La línea base GPU de MiniLM (PyTorch, Recall@5, `cuda:0`) queda pendiente.
- La tolerancia usada es la del laboratorio/protocolo (`rtol=1e-4, atol=1e-4`); la fuente no fija una tolerancia específica para el encoder MiniLM.

## 5. Alcance de la medición

- Se mide un componente local aislado; no se incluye FastAPI, Supabase, Gemini/OpenRouter ni el pipeline RAG completo.
- El speed-up observado no se extrapola al sistema Wellness completo.
- No se midió memoria del dispositivo, uso de CPU por proceso ni tiempo de transferencia por separado; solo se midió el cómputo con `block_until_ready()`.

## 6. Fecha y vigencia

- Fecha de ejecución: **2026-12-13**.
- La fuente `01-ejecutar.md` fija entrega el **10/11/2026**; se recomienda validar la vigencia con la docente.

## 7. CI

- Las fuentes no exigen CI para este Sprint 1 técnico (V-9).
- No se configuró un workflow específico en `computacion-acelerada-ia`.

## 8. Reproducibilidad

- El entorno se creó con Python 3.11.4 (no con el Python 3.14 del sistema) para asegurar compatibilidad con JAX.
- Las versiones están congeladas en `requirements-lock.txt`.
- Las salidas crudas y los comandos están versionados; los pesos del modelo no se versionan porque no se usó MiniLM.
