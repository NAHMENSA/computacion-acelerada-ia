# Comandos ejecutados — Sprint 1 (Team 5)

**SHA de evidencia:** GPU `7cdfb8e8b5c20e5646eee27750dad854fde3d82f` · CPU `e7aca60995d15913c3ca251ba7fdf8e6117d503d`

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

## GPU / RunPod — EJECUTADO

Pod `sprint1-team5-gpu-a4000` (id `3ccmsqx4pv7vqq`): NVIDIA RTX A4000, Secure Cloud, **$0.25/h**, creado con `create-pod` vía MCP de RunPod y eliminado con `delete-pod` al terminar.

```bash
# Dentro del Pod (imagen runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04)
nvidia-smi
python -V                      # 3.10.12

# Intento inicial (fallido): jax[cuda11_pip] ya no existe y jax 0.10.2 exige Python >= 3.11
# pip install "jax[cuda11_pip]==0.10.2" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install "jax[cuda12]==0.6.2"

cd /workspace && python bench.py > /tmp/bench_gpu.txt 2>&1
cd /workspace && python wellness_load.py > /tmp/wellness_gpu.txt 2>&1

# Valor agregado: encoder real all-MiniLM-L6-v2
pip install "numpy<2" sentence-transformers
pip install -U torchaudio      # el torchaudio 2.1.0 de la imagen no carga con torch 2.14.1
cd /workspace && python minilm_bench.py > /tmp/minilm_gpu.txt 2>&1

pip freeze | grep -Ev '^(nvidia-|triton)' > requirements-lock-gpu.txt
```

## Git (evidencia GPU)

```powershell
git add sprint1-infra-team5/minilm_bench.py sprint1-infra-team5/requirements-lock-gpu.txt sprint1-infra-team5/salidas
git commit -m "feat: registrar salidas reales de GPU en RunPod y linea base MiniLM"
git rev-parse HEAD   # 7cdfb8e8b5c20e5646eee27750dad854fde3d82f
```
