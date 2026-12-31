# JM-ProMo A* en ResNet-18 con CIFAR-10

[Inicio](../../README.md) · [Resumen](datos/resumen.csv) · [Diferencias por semilla](datos/contrastes.csv) · [Análisis](analizar.py) · [Laboratorio Windows](laboratorio.zip)

**Nesterov obtuvo la mayor exactitud, la menor entropía cruzada y el menor tiempo medio por época.** JM-ProMo A\* superó a AdamW en 0.147 puntos porcentuales de media. Al comparar con la misma dirección de momento proyectado sin búsqueda, la diferencia fue de +0.040 puntos y solo una semilla de tres favoreció a la búsqueda.

![Validación por época y prueba por semilla](comparacion.png)

## Estudio de tres semillas

Se compara la última época a igual número de actualizaciones. Las medias y las desviaciones estándar muestrales describen las semillas 820, 821 y 822 con una sola partición. CE es la entropía cruzada en prueba. La memoria corresponde al máximo asignado por PyTorch durante entrenamiento, incluidos los datos residentes.

| Método | Tasa máxima | Prueba ± DE (%) | CE ↓ | s/época ↓ | Imágenes/s | Pico (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Nesterov | 0.06 | 92.187 ± 0.116 | 0.2679 | 41.03 | 1,097 | 1,119 |
| JM-ProMo A\* | 0.06 | 90.543 ± 0.163 | 0.3374 | 42.91 | 1,048 | 2,056 |
| JM sin búsqueda | 0.06 | 90.503 ± 0.271 | 0.3344 | 41.66 | 1,080 | 1,670 |
| AdamW | 0.0018 | 90.397 ± 0.244 | 0.3922 | 42.07 | 1,069 | 1,159 |

### Incidencia durante la medición de tiempo

En la semilla 822 de JM-ProMo A\*, la época 29 registró 12,597.35 s. Se informó de una suspensión del equipo. Las épocas 28 y 30 duraron unos 43 s. La corrida completó las 30 épocas y 21,090 actualizaciones. El registro de duración no permite separar con precisión la pausa del cómputo activo.

Para el tiempo y las imágenes por segundo se excluye **solo el par (822, 29) en los cuatro métodos**. Esta decisión se tomó después de observar el incidente. Se dividen los segundos restantes entre 89 épocas por método. El rendimiento usa 703 × 64 imágenes de actualización por época. No se imputa la duración perdida. Las comparaciones de exactitud, pérdida y poda conservan todas las observaciones. Se mantienen los tiempos brutos en [curvas](datos/curvas.csv) y [corridas](datos/corridas.csv).

Como comprobación, restringir el tiempo a las semillas completas 820 y 821 da 1,287.61 s para A\*, 1,269.94 s para AdamW, 1,250.97 s para JM sin búsqueda y 1,238.70 s para Nesterov. La ordenación se mantiene. Los tiempos incluyen aumentos y búsqueda, excluyen el ajuste, la validación, la prueba y el guardado. Son mediciones en una máquina concreta.

## ¿Cuánto aporta buscar?

Diferencias de exactitud en puntos porcentuales, calculadas antes del redondeo como JM-ProMo A\* menos la referencia. Para CE una diferencia negativa favorece a A\*. El tiempo expresa la razón de medias por época menos uno, en porcentaje.

| Referencia | 820 | 821 | 822 | Promedio | Δ CE | Tiempo adicional |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | +0.31 | +0.15 | −0.02 | +0.147 | −0.0548 | 2.00 % |
| Nesterov | −1.88 | −1.44 | −1.61 | −1.643 | +0.0695 | 4.58 % |
| JM sin búsqueda | −0.29 | +0.53 | −0.12 | +0.040 | +0.0030 | 3.00 % |

La diferencia media frente a JM sin búsqueda equivale a cuatro aciertos netos por cada 10,000 imágenes. La pérdida media de prueba subió ligeramente y en validación la exactitud media bajó de 90.76 % a 90.50 %. El control y A\* usaron la misma tasa, el mismo decaimiento y el mismo calendario. El contraste evalúa la intervención completa de búsqueda, incluida la sonda. Aislar el efecto de anticipar exigiría además un control que eligiera la tasa solo por pérdida inmediata. Las tres semillas son insuficientes para afirmar superioridad o equivalencia general.

## Comportamiento de la poda

En las 12 corridas finales hubo tres entrenamientos con A\*, con 1,053 decisiones por semilla. Entre las 3,159 decisiones se evaluaron 7,885 de 28,431 rutas finales posibles y se calcularon 3,610 de 9,477 gradientes de segundo nivel. Se omitió el **72.27 % de las rutas** y el **61.91 % de esos gradientes** frente a enumerar las nueve combinaciones. El porcentaje de poda no mide aceleración frente a AdamW.

| Factor | Primer paso | Segundo paso |
|---|---:|---:|
| ×1 | 512 | 1,334 |
| ×0.5 | 1,828 | 1,825 |
| ×2 | 819 | 0 |

La asimetría observada previamente en Digits aparece también en esta ResNet. Con el coste y el desempate actuales, nunca se eligió ×2 al final. El registro guarda la ruta seleccionada y los recuentos de trabajo. No contiene las pérdidas de todas las rutas descartadas. Esta observación no prueba cuasiconvexidad ni autoriza a eliminar ×2 de forma incondicional. [Condiciones matemáticas](../teoria/demostraciones.md) · [Decisiones](datos/decisiones.csv.gz).

## Alcance y siguiente contraste

Los cuatro métodos eligieron el extremo superior de sus respectivas rejillas en [el ajuste de cinco épocas](datos/ajuste.csv). Queda por comprobar si una rejilla más amplia o un ajuste más largo alteran el resultado. Además, Nesterov usa penalización L2 acoplada y JM aplica decaimiento desacoplado. La diferencia frente a Nesterov no identifica por sí sola el efecto de proyectar el momento.

La próxima prueba propuesta es mantener fijos los lotes, el calendario, la norma y el decaimiento entre Nesterov y JM, y ampliar las tasas usando solo validación. Se debe separar la proyección de la búsqueda antes de atribuirles diferencias. Cualquier adaptación guiada por estos resultados debe tratar este conjunto de prueba como ya observado.

## Reproducción

El laboratorio original usa CIFAR-10 binario con partición estratificada fija 45,000/5,000/10,000 y recorte y reflejo horizontal de entrenamiento. La red tiene 11,173,962 parámetros, GroupNorm y cuatro etapas residuales. Lote 64, FP32, 30 épocas, calentamiento del 5 % y coseno. Se emparejan los pesos iniciales, el orden de lotes y los aumentos. Se selecciona por método la menor CE de validación entre tres tasas, con semilla 810 y cinco épocas. Se excluyen del análisis principal el diagnóstico, la prueba rápida y la corrida de tasas prefijadas que reutiliza la semilla 820.

Cada 20 actualizaciones, si quedan dos lotes en la época, se buscan dos tasas con factores (1, 0.5, 2) y una sonda disjunta de 24 ejemplos de entrenamiento. Se aplican ambos pasos elegidos. El coste es $L_1+\max(L_1,L_2)$. [Código de referencia](https://github.com/jesusmanueldl/momento-proyectado/tree/2dd2ce8e2f049b083b0c39a0a75f07d1bf60e507/jm_astar).

Equipo registrado NVIDIA GeForce RTX 4060 Ti, PyTorch 2.7.1+cu128, CUDA 12.8 y Python 3.11.0. La huella SHA-256 de los archivos Python ordenados del laboratorio coincide con la de las corridas, `bcc6c6cee6a4945cc3393bfcd349d04aad4937614eb05014c089686531a66e84`. El archivo `laboratorio.zip` contiene el código y las instrucciones de entrenamiento, sin datos ni pesos. Para repetir en Windows, extraer, ejecutar `01_INSTALAR.cmd` y luego `04_ESTUDIO_3_SEMILLAS.cmd`. Su informe original usa tiempos brutos.

Para recalcular estas tablas desde la raíz del proyecto, ejecutar `python jm_astar/resnet/analizar.py`. La opción `--grafica` añade la figura y requiere Matplotlib. El script aplica la exclusión temporal documentada únicamente a los registros de este estudio. Los CSV y la tabla de decisiones se reconstruyeron desde los JSON originales y se cotejaron con las tablas de salida antes de normalizar los saltos de línea y la codificación. No se volvió a entrenar la red durante la auditoría.

Datos de Alex Krizhevsky, Vinod Nair y Geoffrey Hinton. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). Referencia de los datos, Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.
