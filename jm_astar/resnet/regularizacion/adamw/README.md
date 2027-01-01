# Control 06 · AdamW en ResNet-18 y CIFAR-10

[Descargar JM_AdamW_06.zip](https://raw.githubusercontent.com/jesusmanueldl/momento-proyectado/main/jm_astar/resnet/regularizacion/adamw/JM_AdamW_06.zip) · [Estudio de referencia](../../README.md) · [Barrido de validación](../barrido/README.md) · [Controles JM](../controles/README.md)

**JM-ProMo A\* obtuvo 92.203 % en prueba. AdamW alcanzó 91.750 % y 91.783 % con los dos ajustes previstos.** Las dos versiones de JM superaron a ambos ajustes de AdamW en las tres semillas. Activar la búsqueda redujo la exactitud media de JM en 0.020 puntos porcentuales (pp). La ventaja frente a AdamW también aparece con la búsqueda desactivada.

[Protocolo anterior a las corridas](https://github.com/jesusmanueldl/momento-proyectado/blob/02dda30c8d41e4d3237f3de414dee0b7cd9c7aaf/jm_astar/resnet/regularizacion/adamw/README.md) · [Registros originales](datos/Resultados_AdamW_06.zip) · [Resumen](datos/resumen.csv) · [Diferencias](datos/contrastes.csv) · [Código del análisis](analizar.py)

## Resultados a 30 épocas

| Método | Tasa máx. | WD | 820 (%) | 821 (%) | 822 (%) | Prueba media ± DE (%) | CE de prueba ↓ | Validación (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nesterov desacoplado | 0.06 | 0.005 | 92.21 | 92.17 | 92.33 | **92.237 ± 0.083** | 0.26787 | 92.533 |
| JM sin búsqueda | 0.06 | 0.005 | 92.27 | 92.39 | 92.01 | 92.223 ± 0.194 | 0.26778 | 92.267 |
| JM-ProMo A\* | 0.06 | 0.005 | 92.36 | 92.03 | 92.22 | 92.203 ± 0.166 | **0.26127** | 92.347 |
| AdamW | 0.0036 | 0.15 | 91.71 | 91.77 | 91.87 | 91.783 ± 0.081 | 0.27630 | 91.860 |
| AdamW | 0.0018 | 0.15 | 91.71 | 91.64 | 91.90 | 91.750 ± 0.135 | 0.30654 | 91.700 |
| AdamW original | 0.0018 | 0.01 | 90.12 | 90.58 | 90.49 | 90.397 ± 0.244 | 0.39221 | 90.293 |

Se entrenaron seis modelos nuevos de AdamW con WD 0.15. Las demás filas son referencias previas. DE es la desviación estándar muestral entre semillas y CE es la entropía cruzada. La [tabla completa](datos/resumen.csv) también conserva el Nesterov original con L2 acoplada. Los cálculos usan los valores sin redondear.

![Resultados por semilla. Ambas versiones de JM superan a AdamW en las tres semillas.](prueba.png)

## ¿Qué cambió al ajustar AdamW?

| Diferencia de prueba en pp, primero menos segundo | 820 | 821 | 822 | Media | Δ CE ↓ |
|---|---:|---:|---:|---:|---:|
| AdamW a 0.0018, WD 0.15 − WD 0.01 | +1.59 | +1.06 | +1.41 | **+1.353** | −0.08567 |
| AdamW con WD 0.15, tasa 0.0036 − 0.0018 | 0.00 | +0.13 | −0.03 | +0.033 | −0.03024 |
| JM-ProMo A\* − AdamW 0.0018 con WD 0.15 | +0.65 | +0.39 | +0.32 | +0.453 | −0.04527 |
| JM-ProMo A\* − AdamW 0.0036 con WD 0.15 | +0.65 | +0.26 | +0.35 | **+0.420** | −0.01503 |
| JM sin búsqueda − AdamW 0.0036 con WD 0.15 | +0.56 | +0.62 | +0.14 | +0.440 | −0.00852 |
| JM-ProMo A\* − JM sin búsqueda | +0.09 | −0.36 | +0.21 | **−0.020** | −0.00651 |

**La mayor mejora de AdamW ocurrió al subir el decaimiento.** A tasa fija, el ajuste de WD mejoró las tres corridas. Al duplicar después la tasa, la exactitud ganó en una semilla, empató en otra y retrocedió en la restante. La CE bajó en las tres. Este recorrido por los ajustes permite describir dos cambios sucesivos. Falta la combinación 0.0036 con WD 0.01 a 30 épocas para medir la interacción completa.

**¿Qué aporta la búsqueda?** Frente a AdamW con tasa 0.0036, la ventaja de JM-ProMo A\* se descompone en +0.440 pp de JM sin búsqueda y −0.020 pp del cambio al activar A\*. Es una identidad entre medias observadas. Con A\* hubo 9 y 21 aciertos netos adicionales en dos semillas y 36 menos en la restante sobre las mismas 10,000 imágenes. La CE media de prueba bajó 0.00651, mientras que la de validación subió 0.00436. La búsqueda consumió [2.63 % más tiempo que JM sin búsqueda](../controles/README.md).

## El orden cambia durante el entrenamiento

![Curvas completas de validación y detalle de las últimas once épocas para los tres ajustes de AdamW.](validacion.png)

| AdamW · tasa / WD | Época 5 | Época 20 | Época 25 | Época 30 |
|---|---:|---:|---:|---:|
| 0.0018 / 0.01 | 74.93 % | **89.61 %** | 90.25 % | 90.29 % |
| 0.0018 / 0.15 | 74.64 % | 88.83 % | **91.21 %** | 91.70 % |
| 0.0036 / 0.15 | 73.29 % | 86.45 % | 90.25 % | **91.86 %** |

En la época 20, AdamW con tasa 0.0036 iba 3.16 pp por detrás del AdamW original en validación media. Al cierre quedó 1.57 pp por delante. Encabezó los tres ajustes desde la época 27 hasta la 30. Es una observación posterior al análisis sobre [las curvas de validación](datos/validacion.csv). La época 5 aquí forma parte de un calendario de 30 épocas. El [barrido previo](../barrido/README.md) completaba su propio calendario en cinco épocas con otra semilla. Esta inversión ilustra el riesgo de clasificar ajustes demasiado pronto y por sí sola no explica el comportamiento de A\*.

## Auditoría y alcance

El análisis coteja los seis registros JSON con los CSV, las 180 épocas, las siete medias, los 33 contrastes individuales del informe y las 15 referencias originales. La huella del código declarada coincide con la del paquete publicado. Se comprueban las métricas guardadas, sin reconstruir predicciones individuales ni repetir el entrenamiento.

- [Seis corridas](datos/corridas.csv) con 703 actualizaciones por época, 21,090 por corrida y 126,540 en total.
- [Tiempos por época](datos/epocas.csv) entre 41.08 y 42.56 s. Se conservaron todas las épocas. El entrenamiento acumuló 124 min 10 s en la RTX 4060 Ti, excluidas las evaluaciones y el guardado. El pico de memoria registrado fue de 1,159 MiB en ambos ajustes.
- Tres semillas comunes y las mismas 10,000 imágenes de prueba, ya consultadas en estudios previos. Los resultados son descriptivos. El ajuste de AdamW a 0.0036 y WD 0.15 está en el borde del barrido. Los presupuestos acumulados de selección difieren y se desconoce el óptimo de cada método.

## Diseño fijado antes de la ejecución

En esta fase solo se entrenó AdamW. La red de 11,173,962 parámetros conserva GroupNorm, lote de 64, FP32, la partición 45,000/5,000/10,000, los aumentos, calentamiento del 5 % y descenso coseno. Se comparan pesos finales de la época 30, tras 21,090 actualizaciones por corrida.

| Tasa máxima | WD | Semillas | Pregunta |
|---:|---:|---|---|
| 0.0018 | 0.15 | 820, 821, 822 | ¿Cuánto cambia AdamW al modificar solo el WD frente a su ejecución original con 0.01? |
| 0.0036 | 0.15 | 820, 821, 822 | ¿Cómo se comporta a 30 épocas el ajuste elegido por el barrido de cinco épocas? |

**Comparaciones previstas.** La comparación principal de sensibilidad al WD mantiene la tasa 0.0018. La segunda configuración procede del barrido por mínima entropía cruzada de validación, con semilla 810. Se presentan ambas filas, incluso si el orden se invierte, sin escoger por prueba. Métrica principal descriptiva de cada contraste, diferencia de exactitud de prueba por semilla y su media en puntos porcentuales. Se incluyen también la entropía cruzada, la validación y la dispersión entre semillas. Las referencias históricas provienen de [las corridas originales](../../datos/corridas.csv) y [los controles de WD 0.005](../controles/datos/corridas.csv).

Los resultados frente a otros métodos son exploratorios. El conjunto de prueba ya se observó. Las semillas se emparejan con las referencias para reducir variación. La segunda tasa se eligió en el límite del barrido. Este control no demuestra que los ajustes sean óptimos, ni que el presupuesto total de selección haya sido idéntico para todos.

## Qué significa usar el mismo decaimiento

Con gradiente de datos explícitamente cero y memoria inicial nula, un peso con decaimiento desacoplado conserva una fracción $\prod_t(1-\eta_t\lambda)$. Los siguientes números son **retenciones calculadas sobre el calendario de 30 épocas**. No son exactitudes ni resultados de entrenamiento.

| Tasa máxima AdamW | WD | Retención |
|---:|---:|---:|
| 0.0018 | 0.01 original | 82.562 % |
| 0.0018 | 0.15 del control | 5.644 % |
| 0.0036 | 0.15 del control | 0.318 % |
| 0.0018 | 1/6, solo cálculo | 4.101 % |
| 0.0036 | 1/12, solo cálculo | 4.101 % |

Con la misma forma de calendario, las dos últimas filas igualan la contracción escalar de JM sin búsqueda a tasa 0.06 y WD 0.005. El control usa 0.15 en ambas tasas para conservar la configuración del barrido y cambiar una variable por contraste. La contracción escalar tampoco reproduce el entrenamiento con gradientes ni las tasas efectivas de JM-ProMo A\*.

## Ejecución en Windows

1. Extraer la carpeta `JM_AdamW_06` junto a `JM_WD_GPU` o `JM_ResNet_GPU`, al mismo nivel. Se reutilizan el entorno y el archivo de CIFAR-10 si están disponibles.
2. Abrir `06_ADAMW.cmd`. Si falta el entorno, ejecutar primero `01_INSTALAR.cmd`. Se usa PyTorch 2.7.1 con CUDA 12.8. La estimación basada en los tiempos históricos de la RTX 4060 Ti es de unos 126 minutos de entrenamiento más preparación, validaciones y guardado.
3. Si se interrumpe, volver a ejecutar el mismo archivo en la misma carpeta. Cada tasa y semilla tiene su propio punto de reanudación. Se alterna el orden de las dos tasas entre semillas. El laboratorio guarda los resultados en una carpeta independiente y abre el informe al final.
4. El archivo `resultados/adamw_…/Resultados_AdamW_06.zip` contiene las seis corridas, 180 registros de época, medias, diferencias emparejadas, referencias, configuración e informe. No incluye datos de entrenamiento ni pesos.

## Verificación del paquete

Desde la raíz del repositorio, con Python 3.11, ejecutar

```bash
python jm_astar/resnet/regularizacion/adamw/empaquetar.py
python jm_astar/resnet/regularizacion/adamw/verificar.py
```

El [generador](empaquetar.py) reutiliza el bucle y el modelo del [laboratorio anterior](../JM_ResNet_Regularizacion_GPU.zip) y añade un [controlador exclusivo para AdamW](adamw.py). La [prueba sin GPU](verificar.py) comprueba el contenido del ZIP, la sintaxis de Python, el calendario contra el original y el informe con referencias históricas en un directorio temporal.


Para reproducir la auditoría con la biblioteca estándar de Python 3.11 o posterior y, opcionalmente, las [figuras](figuras.py) con Matplotlib 3.10.8, ejecutar desde la raíz del repositorio

```bash
python jm_astar/resnet/regularizacion/adamw/analizar.py
python jm_astar/resnet/regularizacion/adamw/analizar.py --figuras
```
