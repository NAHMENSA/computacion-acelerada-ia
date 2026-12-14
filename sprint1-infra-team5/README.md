# Sprint 1 — Infraestructura y ejecución acelerada (Team 5)

Paquete de evidencias del Sprint 1 de **Computación Acelerada para IA**.

- **Equipo:** Team 5 — Daniel Alejandro Sánchez Ávila · Abdénago Nahmens
- **SHA de evidencia:** GPU `7cdfb8e8b5c20e5646eee27750dad854fde3d82f` · CPU `e7aca60995d15913c3ca251ba7fdf8e6117d503d`
- **Estado:** línea base **CPU y GPU** completa; TPU no disponible.

## Contenido

| Archivo | Descripción |
| :--- | :--- |
| `bench.py` | Instrumento docente, copiado sin alteraciones. |
| `wellness_load.py` | Carga Wellness en JAX (proxy documentado; no MiniLM de producción). |
| `minilm_bench.py` | Valor agregado: encoder real `all-MiniLM-L6-v2` (PyTorch) CPU vs GPU. |
| `requirements-lock.txt` | Versiones congeladas del entorno CPU (`pip freeze`). |
| `requirements-lock-gpu.txt` | Versiones congeladas del Pod GPU (`pip freeze`). |
| `sprint1.md` | Diseño, implementación, evaluación, XLA y CA. |
| `tabla_tiempos.md` | Tiempos CPU y GPU: primera llamada, p50, p95, speed-up y throughput. |
| `limitaciones.md` | Límites: diferencias de versión JAX, sin GPU local, sin TPU, proxy Wellness. |
| `COMANDOS.md` | Comandos exactos ejecutados en CPU y en el Pod. |
| `diagrama_ejecucion.md` | Diagrama Mermaid del flujo de datos y cómputo. |
| `salidas/` | Salidas crudas de CPU y GPU, información de host y muestras. |

## Reproducción rápida (CPU)

```powershell
cd sprint1-infra-team5
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install jax
$env:JAX_PLATFORMS="cpu"
.\.venv\Scripts\python.exe bench.py
.\.venv\Scripts\python.exe wellness_load.py
```

## Reproducción rápida (GPU)

```bash
pip install "jax[cuda12]==0.6.2"
python bench.py
python wellness_load.py
```

El Pod usado fue una RTX A4000 en RunPod Secure Cloud ($0.25/h) y se destruyó al finalizar la recolección de evidencias. Ver `COMANDOS.md` y `limitaciones.md`.
