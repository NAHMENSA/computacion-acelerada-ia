"""Valor agregado: linea base GPU real del encoder all-MiniLM-L6-v2.

Sigue el protocolo: primera llamada, 3 calentamientos, 30 muestras, mediana,
p95 y verificacion de equivalencia contra la misma inferencia en CPU.
"""

from statistics import median
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 8
TEXTS = [
    "La paciente de 78 anos reporta mareos al levantarse por la manana.",
    "Recordatorio: caminata de 20 minutos despues del desayuno.",
    "El adulto mayor no presenta fiebre ni dolor toracico hoy.",
    "Su familiar solicita una copia del plan de medicacion.",
    "El nivel de glucosa en ayunas fue de 98 mg/dL.",
    "Se recomienda hidratacion frecuente durante el dia.",
    "La presion arterial registrada es 120 sobre 80.",
    "Llamada de seguimiento programada para el proximo lunes.",
]


def p95(samples):
    return float(np.percentile(samples, 95))


def run(device):
    model = SentenceTransformer(MODEL, device=device)
    with torch.no_grad():
        start = perf_counter()
        first = model.encode(TEXTS, convert_to_numpy=True)
        first_ms = (perf_counter() - start) * 1000
        for _ in range(3):
            model.encode(TEXTS, convert_to_numpy=True)
        samples = []
        for _ in range(30):
            start = perf_counter()
            model.encode(TEXTS, convert_to_numpy=True)
            samples.append((perf_counter() - start) * 1000)
    label = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    print("device:", label, "| torch", torch.__version__, "| model", MODEL)
    if label == "cuda":
        print("gpu:", torch.cuda.get_device_name(0), "| cuda", torch.version.cuda)
    print("batch", BATCH, "| dim", first.shape, "| primera llamada ms:", round(first_ms, 4))
    print("mediana ms:", round(median(samples), 4), "| p95 ms:", round(p95(samples), 4))
    print("throughput textos/s (p50):", round(BATCH / (median(samples) / 1000), 1))
    print("muestras ms:", samples)
    return first, samples


print("=== CPU ===")
emb_cpu, _ = run("cpu")
print("=== GPU ===")
emb_gpu, _ = run("cuda")
diff = float(np.max(np.abs(emb_cpu - emb_gpu)))
print("max_abs_diff CPU vs GPU:", diff, "| dentro de atol=1e-4:", diff <= 1e-4)
