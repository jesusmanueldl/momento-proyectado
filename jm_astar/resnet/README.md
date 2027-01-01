# JM-ProMo A* en ResNet-18 con CIFAR-10

[Inicio](../../README.md) · [Resumen](datos/resumen.csv) · [Diferencias por semilla](datos/contrastes.csv) · [Análisis](analizar.py) · [Laboratorio Windows](laboratorio.zip)

> **[Control 06 completado](regularizacion/adamw/README.md)** · AdamW con WD 0.15 alcanzó 91.750 % a tasa 0.0018 y 91.783 % a 0.0036. JM-ProMo A\* superó a ambos en las tres semillas, al igual que JM sin búsqueda.
>
> **[Pasos 04 y 05](regularizacion/barrido/README.md)** · El barrido compara 36 configuraciones en validación. El diagnóstico verifica la GPU con datos sintéticos. El [análisis de la sonda](regularizacion/barrido/inferencia.md) aprovecha los registros de 30 épocas de esta página.
>
> **[Controles con decaimiento común](regularizacion/controles/README.md)** · Nesterov desacoplado alcanzó 92.237 %, JM sin búsqueda 92.223 % y JM-ProMo A\* 92.203 %. La menor pérdida de prueba fue de JM-ProMo A\*.
>
> **Actualización de regularización.** En la [repetición con decaimiento 0.005](regularizacion/repeticion/README.md), JM-ProMo A\* alcanzó un 92.203 % en prueba. Las tablas de esta página documentan el estudio original, con decaimiento 0.0005 para JM.

**En el estudio original, Nesterov obtuvo la mayor exactitud, la menor entropía cruzada y el menor tiempo medio por época.** JM-ProMo A\* superó a AdamW en 0.147 puntos porcentuales de media. Al comparar con la misma dirección de momento proyectado sin búsqueda, la diferencia fue de +0.040 puntos y solo una semilla de tres favoreció a la búsqueda.

Se entrenó una ResNet-18 con GroupNorm en una RTX 4060 Ti. Cada método completó 30 épocas por semilla y 21,090 actualizaciones por corrida. La partición es común a los cuatro métodos. Cada semilla empareja los pesos iniciales, los lotes y los aumentos de imagen.

**¿Por qué comparamos con Nesterov si ya lo usamos?** JM-ProMo parte de la fórmula de momento de Nesterov y proyecta la dirección cuando el impulso anterior entra en conflicto con el gradiente. La fila «Nesterov» corresponde a un entrenamiento independiente con SGD y momento de Nesterov de PyTorch. La comparación entre las dos filas JM mantiene la proyección y permite evaluar la búsqueda. [Cómo se introdujo A\* en el optimizador](../README.md#de-nesterov-a-la-búsqueda-de-tasas).

> **Revisión de la comparación.** Las cifras de prueba son las medidas en las corridas originales. El mismo coeficiente nominal 0.0005 produce contracciones muy distintas en Nesterov y JM. [Ver la auditoría y el protocolo de repetición](regularizacion/README.md).

## 1. Resultados en las 10,000 imágenes de prueba

![Exactitud de cada semilla y media por método. Nesterov encabeza la clasificación y los tres métodos restantes tienen rangos superpuestos.](comparacion.png)

El peor resultado individual de Nesterov, 92.08 %, superó al mejor de los otros métodos, 90.73 % de JM-ProMo A\*. La separación entre los otros tres métodos es menor que la variación que se observa al cambiar la semilla. Los segmentos representan los extremos observados, sin estimar intervalos de confianza.

| Método | 820 | 821 | 822 | Media ± DE (%) | CE de prueba ↓ |
|---|---:|---:|---:|---:|---:|
| Nesterov | 92.31 | 92.17 | 92.08 | **92.187 ± 0.116** | **0.2679** |
| JM-ProMo A\* | 90.43 | 90.73 | 90.47 | 90.543 ± 0.163 | 0.3374 |
| JM sin búsqueda | 90.72 | 90.20 | 90.59 | 90.503 ± 0.271 | 0.3344 |
| AdamW | 90.12 | 90.58 | 90.49 | 90.397 ± 0.244 | 0.3922 |

DE es la desviación estándar muestral entre semillas. CE es la entropía cruzada media. Una mayor exactitud y una menor CE son favorables. [Corridas individuales](datos/corridas.csv) · [Resumen](datos/resumen.csv)

## 2. Evolución durante el entrenamiento

![Medias de validación por época con ampliación de las épocas 20 a 30. Nesterov termina con la mayor exactitud y la menor pérdida.](figuras/evolucion.png)

**El orden cambia al final.** AdamW lideró la exactitud media de validación durante las primeras 20 épocas. En la época 20 superaba a Nesterov por 1.69 puntos. Nesterov alcanzó el primer lugar en la 24 y cerró 2.37 puntos por encima de AdamW. Comparar solo las primeras épocas habría dado una clasificación distinta.

| Época | AdamW (%) | Nesterov (%) | JM sin búsqueda (%) | JM-ProMo A\* (%) |
|---:|---:|---:|---:|---:|
| 1 | **45.53** | 39.22 | 38.34 | 38.31 |
| 10 | **83.75** | 81.75 | 82.98 | 83.42 |
| 20 | **89.61** | 87.93 | 88.46 | 88.47 |
| 24 | 89.93 | **90.83** | 89.71 | 89.86 |
| 30 | 90.29 | **92.66** | 90.76 | 90.50 |

**Exactitud y pérdida cuentan cosas distintas.** Entre las épocas 20 y 30, la exactitud media de AdamW subió de 89.61 % a 90.29 % mientras su CE empeoró de 0.3496 a 0.3912. La exactitud cuenta aciertos. La CE también tiene en cuenta la probabilidad asignada a la clase correcta. Los registros agregados no permiten identificar qué imágenes explican la divergencia.

Las curvas muestran **validación durante el entrenamiento** sobre 5,000 imágenes. El laboratorio registró ambas métricas en validación al final de cada época. No guardó series de pérdida o exactitud sobre los lotes de entrenamiento. El conjunto de prueba se evaluó al finalizar cada corrida. [Medias por época](datos/validacion.csv) · [Registros por semilla](datos/curvas.csv)

## 3. Aporte de la búsqueda

![Diferencia de A* menos cada control. A* gana una semilla contra JM sin búsqueda, dos contra AdamW y ninguna contra Nesterov.](figuras/pares.png)

**La semilla 821 explica el signo de la media frente a JM sin búsqueda.** Sus +0.53 puntos compensan los −0.29 y −0.12 de las otras dos. Por eso conviene mostrar las diferencias emparejadas junto al promedio.

Diferencias de exactitud en puntos porcentuales, calculadas antes del redondeo como JM-ProMo A\* menos la referencia. Para CE una diferencia negativa favorece a A\*. El tiempo expresa la razón de medias por época menos uno, en porcentaje.

| Referencia | 820 | 821 | 822 | Promedio | Δ CE | Tiempo adicional |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | +0.31 | +0.15 | −0.02 | +0.147 | −0.0548 | 2.00 % |
| Nesterov | −1.88 | −1.44 | −1.61 | −1.643 | +0.0695 | 4.58 % |
| JM sin búsqueda | −0.29 | +0.53 | −0.12 | +0.040 | +0.0030 | 3.00 % |

La diferencia media frente a JM sin búsqueda equivale a cuatro aciertos netos por cada 10,000 imágenes. La pérdida media de prueba subió ligeramente y en validación la exactitud media bajó de 90.76 % a 90.50 %. El control y A\* usaron la misma tasa, el mismo decaimiento y el mismo calendario. El contraste evalúa la intervención completa de búsqueda, incluida la sonda. Aislar el efecto de anticipar exigiría además un control que eligiera la tasa solo por pérdida inmediata. Las tres semillas son insuficientes para afirmar superioridad o equivalencia general.

[Contrastes por semilla](datos/contrastes.csv)

## 4. Tiempo y memoria de entrenamiento

![Tiempos por época y memoria máxima de PyTorch. Nesterov alcanza los mínimos y A* los máximos de ambas métricas.](figuras/recursos.png)

| Método | Segundos por época | Imágenes por segundo | Pico de memoria (MiB) |
|---|---:|---:|---:|
| Nesterov | 41.03 | 1,097 | 1,119 |
| JM-ProMo A\* | 42.91 | 1,048 | 2,056 |
| JM sin búsqueda | 41.66 | 1,080 | 1,670 |
| AdamW | 42.07 | 1,069 | 1,159 |

Activar la búsqueda añadió **1.25 segundos por época** y elevó el pico de memoria en **386 MiB** frente al control JM. El tiempo medio creció un 3.00 %. La memoria es el máximo asignado por PyTorch durante el entrenamiento, incluidos los datos residentes. La comparación iguala las actualizaciones y permite que cada método consuma un tiempo distinto.

### Incidencia durante la medición de tiempo

En la semilla 822 de JM-ProMo A\*, la época 29 registró 12,597.35 s. Se informó de una suspensión del equipo. Las épocas 28 y 30 duraron unos 43 s. La corrida completó las 30 épocas y 21,090 actualizaciones. El registro de duración no permite separar con precisión la pausa del cómputo activo.

Para el tiempo y las imágenes por segundo se excluye **solo el par (822, 29) en los cuatro métodos**. Esta decisión se tomó después de observar el incidente. Se dividen los segundos restantes entre 89 épocas por método. El rendimiento usa 703 × 64 imágenes de actualización por época. No se imputa la duración perdida. Las comparaciones de exactitud, pérdida y poda conservan todas las observaciones. Se mantienen los tiempos brutos en [curvas](datos/curvas.csv) y [corridas](datos/corridas.csv).

Como comprobación, restringir el tiempo a las semillas completas 820 y 821 da 1,287.61 s para A\*, 1,269.94 s para AdamW, 1,250.97 s para JM sin búsqueda y 1,238.70 s para Nesterov. La ordenación se mantiene. Los tiempos incluyen aumentos y búsqueda, excluyen el ajuste, la validación, la prueba y el guardado. Son mediciones en una máquina concreta.

## 5. Elección de tasas a lo largo del entrenamiento

![La frecuencia de duplicar la primera tasa aumenta del 9.1 % al 46.5 %. La tasa aplicada disminuye al final del calendario.](figuras/tasas.png)

**Duplicar la tasa se volvió más frecuente mientras la tasa aplicada disminuía.** En las primeras cinco épocas, A\* duplicó la primera tasa en 48 de 528 decisiones. En las últimas cinco lo hizo en 244 de 525. El calendario coseno ya había reducido mucho la tasa programada. La tasa media elegida para el primer paso pasó de 0.03655 a 0.00243 entre ambos bloques.

| Épocas | Decisiones | ×2 en el primer paso | Tasa base media | Tasa aplicada media | Rutas omitidas |
|---|---:|---:|---:|---:|---:|
| 1–5 | 528 | 9.09 % | 0.05035 | 0.03655 | 74.31 % |
| 6–10 | 525 | 10.29 % | 0.05344 | 0.04188 | 72.44 % |
| 11–15 | 528 | 20.64 % | 0.04057 | 0.03718 | 73.00 % |
| 16–20 | 525 | 30.48 % | 0.02469 | 0.02518 | 71.37 % |
| 21–25 | 528 | 38.64 % | 0.01046 | 0.01168 | 71.74 % |
| 26–30 | 525 | 46.48 % | 0.00208 | 0.00243 | 70.73 % |

Las dos columnas de tasa corresponden al primer paso de los pares planificados. Se reconstruyó el valor programado para cada decisión a partir de su paso y del calendario del código. Se multiplicó por el factor elegido antes de promediar. Estas cifras describen los pares con búsqueda, no todos los pasos del entrenamiento. [Bloques de cinco épocas](datos/bloques.csv)

| Factor | Primer paso | Segundo paso |
|---|---:|---:|
| ×0.5 | 1,828 | 1,825 |
| ×1 | 512 | 1,334 |
| ×2 | 819 | 0 |

La asimetría observada en Digits aparece también en ResNet-18. En las 3,159 rutas elegidas, el segundo paso nunca duplicó la tasa. Los registros no contienen las pérdidas de todas las rutas descartadas. Esta observación no prueba cuasiconvexidad ni autoriza a eliminar ×2 incondicionalmente. [Condiciones matemáticas](../teoria/demostraciones.md) · [Decisiones](datos/decisiones.csv.gz)

## 6. Trabajo evitado por la poda

![Distribución de gradientes y rutas calculados por decisión. En 2,789 decisiones se calculó un solo gradiente del segundo nivel.](figuras/poda.png)

En **2,789 de 3,159 decisiones (88.29 %)** bastó calcular el segundo gradiente para una sola rama. En 81 decisiones se evaluaron las nueve rutas. El trabajo varía de un estado a otro.

| Trabajo de búsqueda | Enumeración exhaustiva | Ejecutado | Omitido | Reducción |
|---|---:|---:|---:|---:|
| Rutas finales | 28,431 | 7,885 | 20,546 | 72.27 % |
| Gradientes de segundo nivel | 9,477 | 3,610 | 5,867 | 61.91 % |

El denominador es el trabajo teórico de examinar nueve rutas y tres gradientes de segundo nivel por decisión. El contraste de tiempo de la sección 4 usa el entrenamiento sin búsqueda como referencia. La poda puede evitar muchas evaluaciones del árbol y aun así añadir tiempo frente a ese control. [Distribuciones completas](datos/frecuencias.csv)

## 7. Ajuste de tasas y límites del estudio

La tabla muestra la CE de validación después de cinco épocas con la semilla 810. En cada celda aparece la tasa seguida de la pérdida obtenida. Se seleccionó la menor pérdida de cada fila.

| Método | Tasa baja → CE | Tasa media → CE | Tasa alta → CE |
|---|---:|---:|---:|
| AdamW | 0.0002 → 1.0792 | 0.0006 → 0.8594 | **0.0018 → 0.7375** |
| Nesterov | 0.006 → 1.3335 | 0.02 → 0.9572 | **0.06 → 0.6570** |
| JM sin búsqueda | 0.006 → 1.3287 | 0.02 → 0.9852 | **0.06 → 0.7160** |
| JM-ProMo A\* | 0.006 → 1.3331 | 0.02 → 1.0005 | **0.06 → 0.7067** |

Los cuatro métodos eligieron el extremo superior de su [rango de ajuste](datos/ajuste.csv). Conviene ampliar los rangos usando solo validación y comprobar si un ajuste más largo cambia la selección. Las tasas de esta tabla corresponden a entrenamientos cortos con su propio calendario, por lo que no se deben comparar directamente con la época 5 de los entrenamientos largos.

Nesterov usa penalización L2 acoplada y JM aplica decaimiento desacoplado. Los [controles posteriores](regularizacion/controles/README.md) compararon JM sin búsqueda y Nesterov desacoplado con los mismos lotes, calendario y decaimiento de 0.005 para estudiar la proyección. Cualquier adaptación guiada por los resultados de este estudio debe tratar el conjunto de prueba como ya observado.

### Magnitud de la diferencia de regularización

![Retención de un peso con gradiente de datos cero en el calendario de 30 épocas](regularizacion/retencion.png)

Usando un peso inicial unitario y gradientes de datos nulos, la simulación con las tasas históricas de JM-ProMo A\* conserva un 73.18 % en promedio. Para Nesterov con L2 queda un 4.08 %. Cambiar el coeficiente de JM a 0.005 y mantener fijas las decisiones daría 4.41 %. Esta última cifra es un cálculo hipotético. La [repetición en GPU](regularizacion/repeticion/README.md) ya se completó. A\* recalculó las decisiones y obtuvo una mejora media de 1.660 puntos de exactitud de prueba al aumentar el decaimiento.

[Auditoría, controles y límites](regularizacion/README.md) · [Laboratorio de repetición](regularizacion/JM_ResNet_Regularizacion_GPU.zip)

## Reproducción

El laboratorio original usa CIFAR-10 binario con partición estratificada fija 45,000/5,000/10,000 y recorte y reflejo horizontal de entrenamiento. La red tiene 11,173,962 parámetros, GroupNorm y cuatro etapas residuales. Lote 64, FP32, 30 épocas, calentamiento del 5 % y coseno. Se emparejan los pesos iniciales, el orden de lotes y los aumentos. Se selecciona por método la menor CE de validación entre tres tasas, con semilla 810 y cinco épocas. Se excluyen del análisis principal el diagnóstico, la prueba rápida y la corrida de tasas prefijadas que reutiliza la semilla 820.

Cada 20 actualizaciones, si quedan dos lotes en la época, se buscan dos tasas con factores (1, 0.5, 2) y una sonda disjunta de 24 ejemplos de entrenamiento. Se aplican ambos pasos elegidos. El coste es $L_1+\max(L_1,L_2)$. [Código de referencia](https://github.com/jesusmanueldl/momento-proyectado/tree/38e936989cfdb3ab5ff06da281d24b2dfdccd6be/jm_astar).

Equipo registrado NVIDIA GeForce RTX 4060 Ti, PyTorch 2.7.1+cu128, CUDA 12.8 y Python 3.11.0. La huella SHA-256 de los archivos Python ordenados del laboratorio coincide con la de las corridas, `bcc6c6cee6a4945cc3393bfcd349d04aad4937614eb05014c089686531a66e84`. El archivo `laboratorio.zip` contiene el código y las instrucciones de entrenamiento, sin datos ni pesos. Para repetir en Windows, extraer, ejecutar `01_INSTALAR.cmd` y luego `04_ESTUDIO_3_SEMILLAS.cmd`. Su informe original usa tiempos brutos.

### Regenerar las tablas y figuras

Desde la raíz del repositorio, con Python y Matplotlib instalados, ejecutar

```bash
python jm_astar/resnet/analizar.py --grafica
```

Sin `--grafica` solo se necesitan módulos estándar de Python. El [análisis](analizar.py) valida las semillas, las épocas, la selección de tasas y los pasos programados. [series.py](series.py) calcula las medias de validación y reconstruye las tasas a partir del calendario del laboratorio. [figuras.py](figuras.py) dibuja las seis figuras. La exclusión temporal se aplica únicamente a este estudio. Los CSV y la tabla de decisiones se reconstruyeron desde los JSON originales y se cotejaron con las tablas de salida antes de normalizar los saltos de línea y la codificación. Esta revisión reutiliza los entrenamientos registrados.

Datos de Alex Krizhevsky, Vinod Nair y Geoffrey Hinton. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). Referencia de los datos, Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.
