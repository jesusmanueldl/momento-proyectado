# ResNet-18 · Barrido de tasas y diagnóstico de GPU

[Inicio](../../../../README.md) · [Diseño anterior al barrido](https://github.com/jesusmanueldl/momento-proyectado/blob/e38f8275ae5fb3db4e7001498e31a2624f1a5859/jm_astar/resnet/regularizacion/README.md) · [Controles de 30 épocas](../controles/README.md) · [Análisis del segundo paso](inferencia.md) · [Datos](datos/)

**El paso 04 seleccionó configuraciones en CIFAR-10. El paso 05 comprobó la ejecución con imágenes sintéticas.** El resultado más favorable a la búsqueda apareció con tasa máxima 0.12 y decaimiento 0.005. En esa combinación, activar A\* añadió 26 aciertos sobre 5,000 imágenes de validación. Al promediar los nueve ajustes emparejados de JM, el cambio fue de −0.298 puntos porcentuales.

## 04 · ¿Qué eligió cada método?

ResNet-18 con GroupNorm, 11,173,962 parámetros, RTX 4060 Ti, PyTorch 2.7.1+cu128 y lote de 64. La partición de CIFAR-10 reservó 45,000 imágenes para entrenamiento, 5,000 para validación y 10,000 para prueba. El barrido utilizó solo entrenamiento y validación. Cada método recibió nueve configuraciones, con la misma semilla 810, inicialización, orden de lotes y aumentos.

Se seleccionó la menor entropía cruzada (CE) de validación al cierre de la quinta época de cada método. Las cuatro configuraciones seleccionadas también maximizaron la exactitud dentro de su familia. WD designa el coeficiente de decaimiento de pesos.

| Método | Tasa máxima | WD | Exactitud ↑ | CE ↓ | s/época |
|---|---:|---:|---:|---:|---:|
| Nesterov con L2 | 0.12 | 0.001 | **81.12 %** | **0.54632** | **40.51** |
| JM sin búsqueda | 0.12 | 0.01 | 80.02 % | 0.58054 | 42.02 |
| JM-ProMo A\* | 0.12 | 0.005 | 79.44 % | 0.59465 | 43.32 |
| AdamW | 0.0036 | 0.15 | 78.02 % | 0.61957 | 41.52 |

Los tiempos de la tabla son medias de entrenamiento de cada configuración elegida. Nesterov incorporó L2 al gradiente. AdamW y JM usaron decaimiento desacoplado. El Nesterov de esta tabla difiere del control desacoplado del paso 03.

JM-ProMo A\* quedó 1.42 pp por encima de AdamW y 1.68 pp por debajo de Nesterov. JM sin búsqueda superó a JM-ProMo A\* por 0.58 pp con un WD distinto. La selección y la comparación usaron los mismos datos. **Las cuatro tasas elegidas están en el extremo superior del rango evaluado.** El óptimo fuera de ese rango sigue abierto.

[36 configuraciones](datos/corridas.csv) · [Cuatro seleccionadas](datos/seleccion.csv) · [Archivo original del paso 04](datos/Resultados_WD_barrido.zip)

### ¿Cuánto cambia la exactitud al activar A\*?

Para cada par se restó la exactitud de JM sin búsqueda a la de JM-ProMo A\* manteniendo la misma tasa base y WD. A\* puede alterar las tasas efectivas de sus dos pasos y con ello la contracción aplicada a los pesos. Se mide el efecto de activar el mecanismo completo.

![Diferencias emparejadas entre JM con y sin búsqueda. A tasa 0.12 el efecto varió entre −0.92 y +0.52 puntos.](pares.png)

| Tasa 0.12 | Con A\* | Sin búsqueda | Diferencia | Δ CE |
|---|---:|---:|---:|---:|
| WD 0.0005 | 77.14 % | 77.58 % | −0.44 pp | +0.00719 |
| WD 0.005 | **79.44 %** | 78.92 % | **+0.52 pp** | **−0.00536** |
| WD 0.01 | 79.10 % | **80.02 %** | −0.92 pp | +0.01575 |

Con la misma tasa de 0.12, la diferencia cambió 1.44 pp entre WD 0.005 y 0.01. En el conjunto de los nueve pares, A\* mejoró la exactitud en cuatro y redujo la CE en tres. La diferencia media de CE fue de +0.00960. La configuración favorable se identificó después de observar los datos. Los nueve pares comparten la semilla y la partición, por lo que no equivalen a nueve réplicas independientes.

### ¿Aprendió más rápido A\* al principio?

![Comparación entre las configuraciones seleccionadas al final y la media de los nueve pares. En los cinco cortes, la diferencia media de exactitud al activar la búsqueda fue negativa.](evolucion.png)

**La aparente ventaja inicial depende de qué filas se comparen.** Entre las cuatro configuraciones elegidas en la época 5, A\* lideró la exactitud en las primeras cuatro épocas. Al revisar las 36 configuraciones, JM sin búsqueda obtuvo el máximo de la época 1 y Nesterov los cuatro siguientes. Al comparar los nueve pares de JM, la diferencia media fue negativa en las cinco épocas.

| Época | Mayor exactitud entre las 36 | Método | Media de A\* menos JM sin búsqueda | Pares favorables a A\* en exactitud |
|---:|---:|---|---:|---:|
| 1 | 51.12 % | JM sin búsqueda | −0.202 pp | 4/9 |
| 2 | 63.66 % | Nesterov | −0.353 pp | 3/9 |
| 3 | 72.28 % | Nesterov | −0.416 pp | 1/9 |
| 4 | 76.64 % | Nesterov | −0.367 pp | 2/9 |
| 5 | 81.12 % | Nesterov | −0.298 pp | 4/9 |

El máximo de cada época puede pertenecer a una configuración diferente. Es un resumen descriptivo. La trayectoria de cinco épocas usa su propio calentamiento y descenso coseno, así que no reproduce las primeras cinco épocas de un entrenamiento de treinta.

[Los 45 contrastes por época](datos/pares.csv) · [Evolución y máximos](datos/evolucion.csv)

### Coste del barrido

Las 36 corridas sumaron 180 épocas, 126,540 actualizaciones y 2 h 06 min 06 s de entrenamiento registrado. Se conservaron todas las duraciones, entre 40.46 y 44.16 s por época. La suma excluye validación, calentamiento previo del equipo y escritura de archivos.

| Medida de JM-ProMo A\* | Resultado |
|---|---:|
| Búsquedas | 1,584 |
| Rutas evaluadas / posibles | 3,910 / 14,256 |
| Rutas omitidas | 10,346 (72.57 %) |
| Tiempo medio por época con / sin búsqueda, nueve ajustes | 43.09 / 41.91 s |
| Tiempo adicional al activar A\* | +2.81 % |

La fracción omitida se calcula frente a completar nueve rutas por decisión. El tiempo adicional compara el entrenamiento completo de los dos JM. El ZIP del barrido informa porcentajes por corrida. De ellos se recuperaron recuentos enteros, sin acceso a las pérdidas individuales de cada rama.

## 05 · Comprobación técnica de la RTX 4060 Ti

**La ejecución se completó y los tres registros JSON concuerdan con los dos CSV.** El laboratorio generó imágenes de píxeles aleatorios con semilla 33 y etiquetas cíclicas. Se reservaron 256 ejemplos sintéticos de entrenamiento, 16 de validación y 16 de prueba. Cada método hizo dos actualizaciones con lote de 64, semilla de entrenamiento 91, tasa base 0.001 y WD 0.005.

| Método | Pasos | Búsquedas | Rutas evaluadas | Pico de memoria asignada |
|---|---:|---:|---:|---:|
| JM-ProMo A\* | 2 | 1 | 9 de 9 | 1,379.16 MiB |
| JM sin búsqueda | 2 | 0 | — | 863.54 MiB |
| Nesterov desacoplado | 2 | 0 | — | 866.17 MiB |

Los tres métodos acertaron 2 de 16 en validación y 1 de 16 en prueba. El 6.25 % procede de imágenes aleatorias y carece de valor para estimar el rendimiento en CIFAR-10. Dos pasos tampoco permiten estimar el coste estable.

La decisión de A\* abrió las tres ramas, completó los nueve pares y eligió **×0.5 seguido de ×0.5** con coste 4.534655. La poda omitió cero rutas en ese estado. El criterio exacto permite recorrer el árbol completo cuando ninguna cota permite descartes anticipados. El registro muestra la ruta elegida y los contadores, sin las nueve pérdidas individuales.

[Registro técnico](datos/diagnostico.csv) · [Archivo original del paso 05](datos/Resultados_WD_diagnostico.zip)

## Análisis adicional y siguiente contraste

La elección anterior motivó una [regla para inferir el signo del cambio de la sonda](inferencia.md). Se contrastó con 600 decisiones que conservan las pérdidas de ambas etapas. En los registros previos de ResNet-18 de 30 épocas y WD 0.005, se infirieron 1,475 aumentos en 3,159 decisiones. Esos registros pertenecen a la repetición anterior.

Para contrastar la interacción observada en el barrido, proponemos fijar antes de entrenar la tasa máxima 0.12 y cruzar WD 0.005 y 0.01 con búsqueda activada y desactivada. Mantener las mismas semillas nuevas por par, 30 épocas y un criterio de evaluación fijado de antemano. Comparar además con AdamW y Nesterov bajo un presupuesto de ajuste equivalente. El conjunto de prueba histórico ya fue consultado. Una afirmación confirmatoria requiere una evaluación independiente.

## Cómo reproducir el análisis

Desde la raíz del repositorio con Python 3.11, ejecutar

```bash
python jm_astar/resnet/regularizacion/barrido/analizar.py
python jm_astar/resnet/regularizacion/barrido/inferencia.py
python jm_astar/resnet/regularizacion/barrido/analizar.py --figuras
```

El [análisis](analizar.py) lee los ZIP originales y comprueba la huella de código declarada frente al [laboratorio publicado](../JM_ResNet_Regularizacion_GPU.zip), el diseño factorial, las métricas finales, la selección y la consistencia de los contadores. [La prueba del buscador](inferencia.py) usa el código Python de este repositorio. Solo el último comando requiere Matplotlib para generar las [figuras](figuras.py). La auditoría recalcula los resultados a partir de los registros sin volver a entrenar la red.

Para repetir los ensayos en Windows, seguir el `LEEME.txt` del laboratorio y ejecutar `04_AMPLIAR_TASAS.cmd` y `05_DIAGNOSTICO.cmd` por separado. El paso 05 se puede ejecutar antes de cualquier entrenamiento.
