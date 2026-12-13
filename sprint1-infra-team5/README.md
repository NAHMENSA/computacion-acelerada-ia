# Sprint 1 — Infraestructura y ejecución acelerada (Team 5)

Paquete de evidencias del Sprint 1 de **Computación Acelerada para IA**.

- **Equipo:** Team 5 — Daniel Alejandro Sánchez Ávila · Abdénago Nahmens
- **SHA de evidencia:** `e7aca60995d15913c3ca251ba7fdf8e6117d503d`
- **Estado:** línea base **CPU** completa; GPU/TPU pendientes.

## Contenido

| Archivo | Descripción |
| :--- | :--- |
| `bench.py` | Instrumento docente, copiado sin alteraciones. |
| `wellness_load.py` | Carga Wellness en JAX (proxy documentado; no MiniLM de producción). |
| `requirements-lock.txt` | Versiones congeladas (`pip freeze`). |
| `sprint1.md` | Diseño, implementación, evaluación, XLA y CA. |
| `tabla_tiempos.md` | Tiempos CPU: primera llamada, p50, p95, speed-up y throughput. |
| `limitaciones.md` | Bloqueos: RunPod sin autenticar, sin GPU local, sin TPU, proxy Wellness. |
| `COMANDOS.md` | Comandos exactos ejecutados y comandos GPU no ejecutados. |
| `diagrama_ejecucion.md` | Diagrama Mermaid del flujo de datos y cómputo. |
| `salidas/` | Salidas crudas de CPU, información del host y muestras. |

## Reproducción rápida (CPU)

```powershell
cd sprint1-infra-team5
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install jax
$env:JAX_PLATFORMS="cpu"
.\.venv\Scripts\python.exe bench.py
.\.venv\Scripts\python.exe wellness_load.py
```

## Bloqueo conocido

El MCP de RunPod requiere autenticación (`opencode mcp auth runpod`). Por eso **no se creó el Pod RTX 3090**, no se ejecutó GPU y no hay recursos facturables que destruir. Ver `limitaciones.md`.
