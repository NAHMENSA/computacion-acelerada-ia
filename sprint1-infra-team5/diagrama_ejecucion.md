# Diagrama de ejecución — Sprint 1 (Team 5)

**SHA de evidencia:** GPU `7cdfb8e8b5c20e5646eee27750dad854fde3d82f` · CPU `e7aca60995d15913c3ca251ba7fdf8e6117d503d`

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

## Lectura

1. **Host:** se generan los tensores con semilla fija y se calcula la referencia en NumPy.
2. **Transferencia:** `device_put(...).block_until_ready()` ocurre **fuera** de la medición.
3. **Primera llamada:** incluye compilación XLA cuando corresponde (`jax.jit`).
4. **Calentamiento:** 3 ejecuciones para estabilizar el estado.
5. **Muestreo:** 30 ejecuciones medidas con `perf_counter()` + `block_until_ready()`.
6. **Calidad:** `assert_allclose` contra la referencia del host con `rtol=1e-4, atol=1e-4`.
7. **Salida:** muestras crudas, mediana, p50 y p95.

## Ubicación de XLA

- `jax.jit(multiply)` compila la multiplicación matricial con XLA.
- `jax.jit(infer)` compila el MLP de Wellness con XLA.
- La primera llamada de cada variante incluye la compilación; las siguientes usan el ejecutable compilado.
- En CPU, `jaxlib` usa el cliente XLA CPU. En GPU, `jax-cuda12-plugin` usa XLA GPU sobre cuBLAS/cuDNN.
