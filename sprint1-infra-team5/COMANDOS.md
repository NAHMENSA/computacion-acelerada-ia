# Comandos ejecutados — Sprint 1 (Team 5)

**SHA de evidencia:** `e7aca60995d15913c3ca251ba7fdf8e6117d503d`

## Preparación del repositorio destino

```powershell
git clone https://github.com/YaskCode/computacion-acelerada-ia.git E:\computacion-acelerada-ia
cd E:\computacion-acelerada-ia
git checkout -b feature/sprint1-infra-team5
New-Item -ItemType Directory -Force -Path "sprint1-infra-team5\salidas"
```

## Entorno CPU local

```powershell
cd E:\computacion-acelerada-ia\sprint1-infra-team5
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install jax
.\.venv\Scripts\python.exe -c "import jax; print(jax.__version__, jax.default_backend(), jax.devices())"
```

## Ejecución CPU

```powershell
$env:JAX_PLATFORMS="cpu"
.\.venv\Scripts\python.exe bench.py 2>&1 | Out-File -FilePath "salidas\cpu_ejemplo_sintetico.txt" -Encoding utf8
.\.venv\Scripts\python.exe wellness_load.py 2>&1 | Out-File -FilePath "salidas\wellness_cpu.txt" -Encoding utf8
.\.venv\Scripts\python.exe -m pip freeze | Out-File -FilePath "requirements-lock.txt" -Encoding utf8
```

## Recursos del host

```powershell
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM
```

## Estadísticas p50/p95

```powershell
# Se calcularon con numpy.percentile sobre las listas de 30 muestras de las salidas crudas.
```

## Git

```powershell
git add sprint1-infra-team5/.gitignore
git commit -m "chore: crear estructura del sprint 1 y .gitignore"
git add sprint1-infra-team5/bench.py sprint1-infra-team5/wellness_load.py
git commit -m "feat: agregar instrumento bench.py y carga Wellness en JAX"
git add sprint1-infra-team5/requirements-lock.txt sprint1-infra-team5/salidas
git commit -m "feat: registrar salidas CPU y dependencias congeladas"
git rev-parse HEAD
```

## GPU / RunPod — NO EJECUTADO

Los siguientes pasos **no se ejecutaron** porque el MCP de RunPod requiere autenticación (`needs authentication`). No se creó ningún Pod.

```powershell
# Requiere intervención humana:
opencode mcp auth runpod
# Después: crear Pod RTX 3090, instalar JAX CUDA y ejecutar bench.py/wellness_load.py.
# Al finalizar: destruir el Pod para detener la facturación.
```
