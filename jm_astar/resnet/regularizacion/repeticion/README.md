# JM-ProMo A* con decaimiento 0.005 en CIFAR-10

[Inicio](../../../../README.md) · [Estudio original](../../README.md) · [Diagnóstico de regularización](../README.md) · [Protocolo anterior a la repetición](https://github.com/jesusmanueldl/momento-proyectado/blob/ec45ee5aeeac5b0b4c35255d15b1a30ad63bc0c6/jm_astar/resnet/regularizacion/README.md) · [Datos](datos/)

> **[Controles posteriores](../controles/README.md)** · Al aumentar el decaimiento, JM sin búsqueda también mejoró en las tres semillas. La comparación directa con A\* ya está disponible.

**Al aumentar el decaimiento de 0.0005 a 0.005, la exactitud media de prueba de JM-ProMo A\* pasó de 90.543 % a 92.203 %.** Las tres semillas mejoraron en exactitud y en entropía cruzada, tanto en validación como en prueba. La mejora media en prueba fue de **1.660 puntos porcentuales**, equivalente a 166 aciertos adicionales por cada 10,000 imágenes.

![La exactitud mejora en las tres semillas. Las diferencias respecto a JM original son 1.93, 1.30 y 1.75 puntos.](prueba.png)

## Comparación por semilla

Se repitió únicamente JM-ProMo A\* con el nuevo decaimiento. Los valores de JM original, Nesterov y AdamW se tomaron de las [corridas históricas](../../datos/corridas.csv). Las cuatro filas usan el mismo reparto de CIFAR-10 y los mismos identificadores de semilla. Se comparó la última época a igual número de actualizaciones.

| Método y decaimiento | 820 | 821 | 822 | Prueba, media ± DE (%) | CE de prueba ↓ |
|---|---:|---:|---:|---:|---:|
| JM-ProMo A\* · 0.005 | 92.36 | 92.03 | 92.22 | **92.203 ± 0.166** | **0.2613** |
| Nesterov · L2 0.0005 | 92.31 | 92.17 | 92.08 | 92.187 ± 0.116 | 0.2679 |
| JM-ProMo A\* · 0.0005 | 90.43 | 90.73 | 90.47 | 90.543 ± 0.163 | 0.3374 |
| AdamW · 0.01 | 90.12 | 90.58 | 90.49 | 90.397 ± 0.244 | 0.3922 |

DE es la desviación estándar muestral entre semillas. CE es la entropía cruzada. Los contrastes se calculan antes de redondear y expresan el resultado de JM con 0.005 menos el de la referencia.

| Referencia | Δ 820 (pp) | Δ 821 (pp) | Δ 822 (pp) | Media (pp) | Δ CE | Victorias en exactitud |
|---|---:|---:|---:|---:|---:|---:|
| JM original | +1.93 | +1.30 | +1.75 | **+1.660** | −0.0761 | 3/3 |
| Nesterov | +0.05 | −0.14 | +0.14 | **+0.017** | −0.0066 | 2/3 |
| AdamW | +2.24 | +1.45 | +1.73 | **+1.807** | −0.1309 | 3/3 |

**Frente a Nesterov, la diferencia de prueba es pequeña.** La ventaja neta de JM fue de cinco aciertos sumados entre las tres corridas sobre las mismas 10,000 imágenes. En validación, Nesterov superó a JM en las tres semillas por 0.313 puntos en promedio. Tres semillas y una única partición dejan abierta tanto la superioridad como la equivalencia estadística.

**Frente a AdamW, la mejora se observa en las tres semillas.** Es una comparación con la configuración original. En esta fase solo se repitió JM-ProMo A\* con el nuevo coeficiente. El [ajuste posterior de los cuatro métodos](../barrido/README.md) cubrió cinco épocas de validación. El [control 06](../adamw/README.md) amplió la comparación con AdamW a 30 épocas. El margen de JM frente al AdamW seleccionado en el barrido fue de +0.420 pp. Se conservaron los ajustes previos de JM y Nesterov.

[Resumen](datos/resumen.csv) · [Resultados por corrida](datos/corridas.csv) · [Contrastes emparejados](datos/contrastes.csv)

## Cuándo se consolidó la mejora

![El nuevo ajuste de JM entra por debajo del original en la época 20 y lo supera desde la 23 hasta la 30. La pérdida final es cercana a la de Nesterov.](validacion.png)

En la época 10, JM con 0.005 iba 2.01 puntos por debajo de JM con 0.0005 en validación. En la época 20 seguía 0.48 puntos por debajo. En la 23 lo superó y mantuvo la ventaja hasta la 30. **Una comparación limitada a las primeras diez épocas habría favorecido la configuración anterior.**

| Época | JM 0.0005 (%) | JM 0.005 (%) | Nesterov (%) | AdamW (%) |
|---|---:|---:|---:|---:|
| 10 | 83.42 | 81.41 | 81.75 | 83.75 |
| 20 | 88.47 | 87.99 | 87.93 | 89.61 |
| 23 | 89.28 | 90.11 | 89.47 | 89.75 |
| 30 | 90.50 | 92.35 | 92.66 | 90.29 |

Son [medias de validación por época](datos/validacion.csv) sobre 5,000 imágenes. La exactitud de prueba corresponde a la evaluación final.

## Coste y decisiones de búsqueda

En la RTX 4060 Ti los tres entrenamientos nuevos registraron **65 min 11 s** de entrenamiento acumulado, sin incluir validación, prueba ni guardado. Las 90 épocas suman 63,270 actualizaciones. Ninguna época nueva superó los 47 s. Para comparar tiempos con el estudio anterior conservamos la [exclusión de la época 29 de la semilla 822](../../README.md) en todos los métodos, incluida la nueva configuración. Se usaron las 90 épocas para todas las demás métricas.

| Método | Segundos por época, 89 observaciones | Pico asignado (MiB) |
|---|---:|---:|
| JM 0.005 | 43.42 | 2,056 |
| Nesterov | 41.03 | 1,119 |
| JM 0.0005 | 42.91 | 2,056 |
| AdamW | 42.07 | 1,159 |

Nesterov conservó la ventaja de coste. JM con 0.005 tardó un 5.81 % más por época. La tabla mide tiempo de entrenamiento y máximo de memoria asignada por PyTorch en las sesiones correspondientes.

| Indicador de A\* | JM 0.0005 | JM 0.005 |
|---|---:|---:|
| Decisiones | 3,159 | 3,159 |
| Rutas evaluadas de 28,431 | 7,885 | 7,629 |
| Rutas omitidas | 72.27 % | 73.17 % |
| Gradientes de segundo nivel omitidos | 61.91 % | 62.61 % |
| Primer factor ×2 | 819 | 604 |
| Segundo factor ×2 | 0 | 0 |

La búsqueda volvió a elegir sus acciones durante el entrenamiento. Calculó 3,543 de 9,477 gradientes de segundo nivel posibles. La poda se mide frente al árbol exhaustivo. [Detalle por semilla](datos/busqueda.csv) · [Datos originales de A\*](../../datos/decisiones.csv.gz).

## Qué aportó la búsqueda con el nuevo decaimiento

Esta repetición mantuvo A\* en ambos entrenamientos. Los [controles posteriores](../controles/README.md) reutilizaron las tres corridas con 0.005 y añadieron JM sin búsqueda y Nesterov desacoplado. A igual coeficiente, activar la búsqueda cambió la exactitud de prueba en −0.020 puntos porcentuales de media y la entropía cruzada en −0.006507.

Los resultados son exploratorios. Se eligió ensayar 0.005 tras observar los resultados originales y se reutilizó el conjunto de prueba. Para una evaluación confirmatoria se necesitan datos reservados y presupuestos de ajuste comparables.

## Verificación y reproducción

El laboratorio usó ResNet-18 con GroupNorm, 11,173,962 parámetros, lote de 64, tasa máxima de 0.06, momento de 0.9 y 30 épocas. La partición contiene 45,000 ejemplos de entrenamiento, 5,000 de validación y 10,000 de prueba. Se usaron PyTorch 2.7.1+cu128 y CUDA 12.8.

Se comprobó la coincidencia de la huella de código con el laboratorio publicado, de la referencia histórica con `corridas.csv` y de los registros de cada semilla con las 90 filas por época y los nueve contrastes del informe. El archivo [registros.json.gz](datos/registros.json.gz) contiene los tres registros numéricos con su historial de épocas y decisiones. Las métricas se recalcularon a partir de los registros. No se volvió a entrenar la red durante la auditoría.

Desde la raíz del repositorio, con Python y Matplotlib instalados, ejecutar

```bash
python jm_astar/resnet/regularizacion/repeticion/analizar.py --figuras
```

El [script de análisis](analizar.py) funciona también sin `--figuras` con la biblioteca estándar de Python. El [código de las figuras](figuras.py) utiliza los resultados obtenidos en la misma ejecución.
