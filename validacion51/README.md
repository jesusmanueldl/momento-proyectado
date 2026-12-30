# Controles posteriores de JM-ProMo 5.1 y prueba con PyTorch

[Estudio original](../v5/README.md) · [Código PyTorch](torch_jm.py) · [Piloto](ensayo.py) · [Medición de poda](poda.py)

¿Ayuda mirar dos pasos? ¿Ayuda A* a encontrar la mejor ruta con menos trabajo? Son preguntas distintas. Separamos la política de mirar dos pasos del algoritmo que la calcula. Este suplemento exploratorio mantiene las versiones 4.1 a 5.1 y los resultados del protocolo original. Todas las mediciones publicadas aquí son **CPU**. La ruta de ejecución CUDA queda disponible para su verificación en hardware compatible.

## 1. A* contra enumeración, desde los mismos estados

Repetimos las 50 trayectorias de A* de las dos series de la CNN de dígitos a 240 pasos. Cada 20 pasos, a partir del mismo gradiente, momento y pesos, se compararon A* y las nueve rutas completas, reutilizando las tres primeras ramas. El valor de cada ruta es la suma de las pérdidas medias de los dos estados simulados en una sonda de entrenamiento de 24 ejemplos. Solo se adopta la primera acción. [Definición y cota](../docs/metodo.md).

En **600 de 600 decisiones** coincidieron la primera acción y el coste óptimo local dentro de una tolerancia de 1e−9. Error absoluto máximo de 8.89e−16 redondeado hacia arriba. Las pérdidas finales se cotejaron con los CSV originales. En 50 decisiones (8.33 %) la acción de A* fue distinta de la que habría elegido una búsqueda de un solo paso en esos estados.

| Trabajo en las decisiones | Enumeración | A* | Cambio |
|---|---:|---:|---:|
| Gradientes para el segundo paso | 1,800 | 1,717 | −4.61 % |
| Rutas con la segunda pérdida completa | 5,400 | 1,452 | −73.11 % |
| Evaluaciones de ejemplos de la sonda, ambos pasos | 172,800 | 122,436 | −29.15 % |
| Llamadas a la función de pérdida de la sonda | 7,200 | 8,403 | +16.71 % |

**Interpretación.** Se descartaron muchas rutas después de pagar ya la mitad de la segunda evaluación. La poda ahorra menos en gradientes y divide los cálculos en más llamadas. La mediana del cociente de tiempos A* / enumeración fue 0.942 entre las 600 decisiones. A* fue más rápido en 352. Son tiempos de hilo de la búsqueda en NumPy, con tres repeticiones en orden aleatorio por decisión y mediana de cada método. Se excluyó el recuento de llamadas del cronómetro. No es un ahorro del 5.8 % en el entrenamiento completo. [Datos por decisión](poda.csv.gz).

## 2. Red densa en PyTorch 2.7.1

Dígitos de scikit-learn, 64 entradas, dos capas tanh de 256 y 128 unidades, 10 salidas, 50,826 parámetros. CPU, un hilo de PyTorch, FP32, 120 actualizaciones, lote 64, coseno, decaimiento desacoplado 0.01, cinco pliegues con la misma división del estudio anterior. Por método y pliegue se minimiza la pérdida de validación con semilla 410 y tres tasas (0.001, 0.003, 0.01 para AdamW y 0.03, 0.1, 0.3 para el resto). Evaluación con semillas 510 a 512. En total 120 ajustes y 120 evaluaciones. La cuadrícula pequeña y una única semilla de ajuste por pliegue limitan las conclusiones.

| Método | Exactitud media (%) | Pérdida media | Mediana por entrenamiento (ms) |
|---|---:|---:|---:|
| AdamW | 96.549 | 0.12309 | 125.46 |
| Nesterov | 96.345 | 0.12611 | 101.48 |
| JM-ProMo 4.1 | 96.475 | 0.12668 | 129.23 |
| JM-ProMo 5.0 | 96.401 | 0.12654 | 158.28 |
| JM-ProMo 5.1 | 96.457 | 0.12672 | 205.55 |
| 4.1 + selección inmediata | 96.253 | 0.12582 | 133.84 |
| 4.1 + A* | 96.253 | 0.12557 | 186.03 |
| 4.1 + enumeración | 96.253 | 0.12557 | 170.28 |

A* cambió 2 de 90 decisiones respecto de la acción inmediata en los estados visitados. A* y enumeración produjeron pérdidas finales idénticas en las 15 parejas. Los tiempos de pared miden el bucle de entrenamiento con lotes preparados y un calentamiento previo. El entorno compartido introdujo variación, incluido un valor de 3.82 s de V5.1 conservado en los [datos crudos](torch_cpu.csv). No se deben mezclar esos tiempos con los de hilo de la primera sección.

La [prueba de integración](escala_cpu.csv) también completó cuatro pasos por método con 1,287,946 parámetros, capas ocultas de 1,536 y 768, en CPU. Comprueba ejecución y pérdida finita, sin medir convergencia ni calidad final.

## 3. Ejecutar desde la raíz

Para leer los resultados incluidos basta Python 3.12, sin instalar PyTorch.

```powershell
python -m validacion51.resumen --poda validacion51/poda.csv.gz --torch validacion51/torch_cpu.csv
```

### Windows con GPU NVIDIA

Usa un entorno separado desde la carpeta descomprimida. El ejemplo usa el paquete CUDA 12.8 de la [matriz de PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/). Requiere un controlador compatible. Si ya cuentas con PyTorch 2.7.1 y CUDA funcionales, puedes usar ese intérprete e instalar solo las dependencias faltantes.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $py -c "import torch; print(torch.__version__,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Sin CUDA')"
& $py -m validacion51.pruebas
& $py -m validacion51.escala --device cuda --out replica/escala_gpu.csv
& $py -m validacion51.ensayo --device cuda --width 256 --steps 120 --folds 5 --seeds 3 --tune 1 --enumerate --out replica/gpu.csv
& $py -m validacion51.resumen --torch replica/gpu.csv
```

Para comparar la red grande en vez de solo verificar su ejecución, repite el ensayo con `--width 1536` y otro archivo de salida. Usa primero `--folds 1 --seeds 1` como verificación rápida. El script rechaza CUDA si está ausente. La columna `seconds` incluye espera al final de las operaciones GPU. `peak_MiB` es el pico de memoria de tensores asignada por PyTorch durante el bucle, incluidos pesos y lotes precargados. No incluye toda la memoria del controlador. Los datos se guardan después de cada pliegue. El ensayo usa igual número de pasos. La comparación a igual tiempo en GPU queda pendiente.

### CPU

Instala las dependencias de la raíz y usa el paquete CPU en lugar de CUDA.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m validacion51.pruebas
python -m validacion51.poda --out replica/poda.csv.gz
python -m validacion51.escala --device cpu --out replica/escala_cpu.csv
python -m validacion51.ensayo --device cpu --width 256 --steps 120 --folds 5 --seeds 3 --tune 1 --enumerate --out replica/torch_cpu.csv
python -m validacion51.resumen --poda replica/poda.csv.gz --torch replica/torch_cpu.csv
```

### Usar el optimizador en otra red

```python
from validacion51.torch_jm import JMProMoTorch

opt = JMProMoTorch(model, lr=0.1, version="5.1")
# Dentro del bucle habitual, con el modelo y los datos en el mismo dispositivo
opt.zero_grad(set_to_none=True)
loss = criterion(model(x), y)
loss.backward()
opt.step()
```

La tasa del ejemplo debe ajustarse para cada tarea. Implementación de referencia para parámetros densos FP32 o FP64 con gradiente, sin pesos compartidos, un dispositivo y un bloque por módulo con parámetros propios. Crea vectores temporales planos. Para A* se usa una función separada con `torch.func.functional_call` y una red determinista sin estados mutables. En redes con BatchNorm o dropout hay que controlar los buffers y la aleatoriedad en ramas simuladas. Las conversiones de costes a escalares sincronizan la GPU. Antes de usar modelos de gran tamaño conviene medir esa espera, vectorizar candidatos cuando quepan en memoria y probar un planificador menos frecuente.

## 4. Contexto científico

[AutoLRS](https://arxiv.org/abs/2105.10762) busca tasas durante el entrenamiento. [A*-BS](https://arxiv.org/abs/2607.15745) aplica una puntuación inspirada en A* a la elección de lotes. [Wu y colaboradores](https://arxiv.org/abs/1803.02021) estudian el sesgo de objetivos de horizonte corto. La aportación evaluada aquí usa una cota parcial de la pérdida de dos pasos para planificar multiplicadores de tasa sobre momento proyectado. Resolver ese problema local con exactitud no prueba prioridad bibliográfica ni una ventaja general en precisión o velocidad.
