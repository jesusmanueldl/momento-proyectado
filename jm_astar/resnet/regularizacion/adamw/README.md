# Control 06 · AdamW en ResNet-18 y CIFAR-10

[Descargar JM_AdamW_06.zip](https://raw.githubusercontent.com/jesusmanueldl/momento-proyectado/main/jm_astar/resnet/regularizacion/adamw/JM_AdamW_06.zip) · [Estudio de referencia](../../README.md) · [Barrido de validación](../barrido/README.md) · [Controles JM](../controles/README.md)

**Estado · Protocolo fijado antes de las seis corridas. Resultados pendientes.** Solo se entrena AdamW. La red de 11,173,962 parámetros conserva GroupNorm, lote de 64, FP32, la partición 45,000/5,000/10,000, los aumentos, calentamiento del 5 % y descenso coseno. Se comparan pesos finales de la época 30, tras 21,090 actualizaciones por corrida.

| Tasa máxima | WD | Semillas | Pregunta |
|---:|---:|---|---|
| 0.0018 | 0.15 | 820, 821, 822 | ¿Cuánto cambia AdamW al modificar solo el WD frente a su ejecución original con 0.01? |
| 0.0036 | 0.15 | 820, 821, 822 | ¿Cómo se comporta a 30 épocas el ajuste elegido por el barrido de cinco épocas? |

**Informe previsto.** La comparación principal de sensibilidad al WD mantiene la tasa 0.0018. La segunda configuración procede del barrido por mínima entropía cruzada de validación, con semilla 810. Se presentan ambas filas, incluso si el orden se invierte, sin escoger por prueba. Métrica principal descriptiva de cada contraste, diferencia de exactitud de prueba por semilla y su media en puntos porcentuales. Se incluyen también la entropía cruzada, la validación y la dispersión entre semillas. Las referencias históricas provienen de [las corridas originales](../../datos/corridas.csv) y [los controles de WD 0.005](../controles/datos/corridas.csv).

Los resultados frente a otros métodos serán exploratorios. El conjunto de prueba ya se observó. Las semillas se emparejan con las referencias para reducir variación. La segunda tasa se eligió en el límite del barrido. Este control no demuestra que los ajustes sean óptimos, ni que el presupuesto total de selección haya sido idéntico para todos.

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
4. El archivo `resultados/adamw_…/Resultados_AdamW_06.zip` contiene las seis corridas, 180 filas por época, medias, diferencias emparejadas, referencias, configuración e informe. No incluye datos de entrenamiento ni pesos.

## Verificación del paquete

Desde la raíz del repositorio, con Python 3.11, ejecutar

```bash
python jm_astar/resnet/regularizacion/adamw/empaquetar.py
python jm_astar/resnet/regularizacion/adamw/verificar.py
```

El [generador](empaquetar.py) reutiliza el bucle y el modelo del [laboratorio anterior](../JM_ResNet_Regularizacion_GPU.zip) y añade un [controlador exclusivo para AdamW](adamw.py). La [prueba sin GPU](verificar.py) comprueba el contenido del ZIP, la sintaxis de Python, el calendario contra el original y el informe con referencias históricas en un directorio temporal. Queda pendiente la ejecución de las seis corridas en la GPU de referencia.
