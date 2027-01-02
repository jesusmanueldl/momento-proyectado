# JM-ProMo A*

> *Todo empezó por curiosidad. ¿Aprendería mejor una red neuronal si pudiera ensayar sus próximos pasos antes de darlos? ¿Podría usar A\*, un algoritmo para buscar caminos, para que la red decidiera cuánto ajustar sus pesos y llegara a superar a AdamW?*

Para averiguarlo desarrollé **JM-ProMo A\***. Partí del método de Nesterov y añadí una regla para corregir el impulso cuando se opone al descenso. De vez en cuando, el optimizador ensaya dos pasos consecutivos. En cada uno puede mantener, reducir a la mitad o duplicar la tasa de aprendizaje. Así aparecen nueve caminos posibles.

Eso me llevó a otra pregunta. **¿Hace falta recorrer los nueve caminos para saber cuál elegir?** Encontré una regla matemática que permite descartar algunos después del primer paso, cuando ya se puede demostrar que no ganarán. A esta técnica la llamo *poda exacta* porque conserva la decisión que se obtendría al evaluar las nueve opciones.

En [ResNet-18 con CIFAR-10](jm_astar/resnet/regularizacion/adamw/README.md), JM-ProMo A\* superó en exactitud a los dos ajustes de AdamW evaluados y quedó muy cerca de Nesterov. Pero JM también superó a AdamW con la búsqueda desactivada. Al activar A\*, la exactitud media apenas cambió (−0.020 puntos porcentuales) y el entrenamiento tardó un 2.63 % más. **En mis pruebas, anticipar dos pasos no mejoró la exactitud de forma consistente.**

Me queda una pregunta que sigue despertando mi curiosidad. *¿Cuándo elegir los pasos que parecen mejores ahora ayuda a que la red aprenda mejor al final?*

JM corresponde a las iniciales de Jesús Manuel y ProMo a *Projected Momentum* (momento proyectado).

[Guía del método y reproducción](jm_astar/README.md) · [Antecedentes y alcance](docs/antecedentes.md) · [Comparación con Takase et al. (2018)](docs/takase.md) · [Código PyTorch](jm_astar/torch_opt.py) · [Protocolo previo](jm_astar/protocolo.md) · [Datos](jm_astar/datos)

## Artículo de investigación

**[Límites de la búsqueda A\* con poda exacta para elegir tasas de aprendizaje en redes neuronales](articulo/articulo.pdf)**

El manuscrito reúne las demostraciones, los controles en CPU y GPU y los límites de la anticipación. Incluye una declaración sobre el uso de inteligencia artificial y distingue en el apéndice B los experimentos complementarios pendientes de verificación independiente.

[Leer el PDF](articulo/articulo.pdf) · [Fuente LaTeX](articulo/articulo.tex) · [Figuras y reproducción del análisis](articulo/README.md)

## ¿Cómo entró A\* en el entrenamiento?

La pregunta inicial fue si A\* podía ayudar a entrenar una red neuronal y competir con AdamW. Para convertirla en un problema de búsqueda, separamos dos decisiones. **¿Hacia dónde mover los pesos? ¿Qué tamaño deben tener los próximos dos pasos?**

- **Nesterov aporta la dirección de partida.** Combina el gradiente del lote actual con el impulso acumulado en pasos anteriores. Ese impulso se llama *momento*.
- **JM-ProMo ajusta esa dirección.** Si una parte del impulso anterior se opone al gradiente actual, la proyección elimina su contribución a este paso. La memoria conserva el momento actualizado sin proyectar.
- **A\* elige el tamaño de los pasos.** Cada 20 actualizaciones, si quedan dos lotes disponibles, considera mantener, reducir a la mitad o duplicar la tasa prevista para cada paso. Hay nueve pares posibles.

```mermaid
flowchart LR
    A["Gradiente e impulso previo"] --> B["Dirección de Nesterov"]
    B --> C["Proyección de JM-ProMo"]
    C --> D["A* elige dos tasas"]
    D --> E["Se aplican ambos pasos"]
```

Por ejemplo, si la tasa prevista fuera 0.06 en ambos pasos, una ruta posible usaría 0.03 y después 0.06. Cada primer paso puede llevar a pesos distintos, así que el segundo gradiente se calcula desde los pesos de su rama. A\* compara las rutas con una misma muestra de entrenamiento y descarta las que ya no pueden ganar. Entre búsquedas, JM-ProMo sigue el calendario de tasas.

**¿Por qué aparece Nesterov en una fila aparte?** Usamos su fórmula como punto de partida dentro de JM-ProMo y también entrenamos otra red con Nesterov convencional para conocer el rendimiento de esa referencia. Para medir qué cambia al activar A\*, comparamos **JM-ProMo A\*** con **JM sin búsqueda**. AdamW es una referencia externa.

[Origen del método, ejemplo de poda y código](jm_astar/README.md#de-nesterov-a-la-búsqueda-de-tasas)

**[Abrir el simulador interactivo](https://jesusmanueldl.github.io/momento-proyectado/simulador/)** · Gira seis terrenos en 3D, vuelve al mapa 2D y compara cuatro métodos. La [fórmula de JM-ProMo A\*](https://jesusmanueldl.github.io/momento-proyectado/simulador/#metodo) muestra cómo se eligen y aplican dos tasas consecutivas. Explora las nueve rutas de A\* y comprueba por qué algunas se descartan. En [Resultados de GPU](https://jesusmanueldl.github.io/momento-proyectado/simulador/#datos) puedes comparar dos métodos, ampliar las últimas épocas y descargar las mediciones por semilla. [Guía y pruebas](docs/simulador/README.md)

## ResNet-18 en GPU · CIFAR-10

### Comparación a 30 épocas · Tres semillas

**JM-ProMo A\* superó a los dos ajustes de AdamW en las tres semillas. JM sin búsqueda también lo hizo.** Frente a AdamW con tasa 0.0036, las ventajas medias fueron +0.420 y +0.440 puntos porcentuales (pp), respectivamente.

| Método | Tasa máx. | WD | Exactitud de prueba | Pérdida de prueba ↓ | s/época | Pico (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Nesterov desacoplado | 0.06 | 0.005 | **92.237 %** | 0.26787 | **40.39** | **1,117** |
| JM sin búsqueda | 0.06 | 0.005 | 92.223 % | 0.26778 | 42.34 | 1,670 |
| JM-ProMo A\* | 0.06 | 0.005 | 92.203 % | **0.26127** | 43.45 | 2,056 |
| AdamW | 0.0036 | 0.15 | 91.783 % | 0.27630 | 41.39 | 1,159 |
| AdamW | 0.0018 | 0.15 | 91.750 % | 0.30654 | 41.39 | 1,159 |

![Exactitud en prueba por semilla. Se incluye el AdamW original para observar el efecto del reajuste.](jm_astar/resnet/regularizacion/adamw/prueba.png)

**¿Cuánto cambió AdamW?** A tasa 0.0018, subir WD de 0.01 a 0.15 elevó la exactitud de 90.397 % a 91.750 % (+1.353 pp). Duplicar después la tasa añadió 0.033 pp y redujo la entropía cruzada en las tres semillas. Los dos ajustes se fijaron antes del control 06. En validación, el ajuste que iba último entre los tres AdamW en la época 20 terminó primero en la 30.

[Control 06 y curvas de validación](jm_astar/resnet/regularizacion/adamw/README.md) · [Contrastes por semilla](jm_astar/resnet/regularizacion/adamw/datos/contrastes.csv) · [Registros originales](jm_astar/resnet/regularizacion/adamw/datos/Resultados_AdamW_06.zip) · [Reproducción](jm_astar/resnet/regularizacion/adamw/analizar.py)

**¿Cuánto aportó A\*?** Al activarlo sobre JM se ganaron 0.09 y 0.21 pp en dos semillas y se perdieron 0.36 pp en otra. La media fue de **−0.020 pp** y el tiempo aumentó 2.63 %. JM-ProMo A\* obtuvo la menor pérdida de prueba y JM sin búsqueda la menor pérdida de validación. Nesterov desacoplado alcanzó la mayor exactitud media y el menor tiempo por época.

Las medias de Nesterov desacoplado y los dos JM quedaron a 0.033 pp entre extremos. Cada uno encabezó una semilla. Las seis corridas nuevas de AdamW se comparan con controles anteriores en la misma RTX 4060 Ti. Son tres semillas sobre un conjunto de prueba ya observado, con presupuestos de ajuste distintos. El estudio no demuestra superioridad general ni equivalencia estadística.

[Controles con WD 0.005](jm_astar/resnet/regularizacion/controles/README.md) · [Efecto de activar A\*](jm_astar/resnet/regularizacion/controles/efectos.png) · [Datos de los controles](jm_astar/resnet/regularizacion/controles/datos/)

### Paso 04 · Ajuste exploratorio en cinco épocas

Se completaron 36 configuraciones con la semilla 810. Cada método probó tres tasas y tres valores de decaimiento. La tabla muestra el ajuste con menor entropía cruzada de validación en la época 5. **El barrido dejó fuera el conjunto de prueba.**

| Método | Tasa máxima | WD | Exactitud de validación | Pérdida de validación |
|---|---:|---:|---:|---:|
| Nesterov con L2 | 0.12 | 0.001 | **81.12 %** | **0.54632** |
| JM sin búsqueda | 0.12 | 0.01 | 80.02 % | 0.58054 |
| JM-ProMo A\* | 0.12 | 0.005 | 79.44 % | 0.59465 |
| AdamW | 0.0036 | 0.15 | 78.02 % | 0.61957 |

Las dos filas de JM tienen distinto decaimiento. Con la tasa y el WD igualados, activar A\* mejoró la exactitud en cuatro de nueve pares. La diferencia media fue de −0.298 puntos porcentuales. A tasa 0.12 se observó un cambio de +0.52 puntos con WD 0.005 y de −0.92 con WD 0.01. Las cuatro tasas elegidas fueron las mayores probadas. Tres métodos también eligieron el WD máximo. El +0.52 fue el mejor de nueve contrastes observados con una sola semilla, sin confirmación independiente.

![Nueve comparaciones emparejadas de JM. El efecto de buscar varió con la tasa y la regularización.](jm_astar/resnet/regularizacion/barrido/pares.png)

[Resultados, evolución y reproducción del paso 04](jm_astar/resnet/regularizacion/barrido/README.md) · [Paso 05 · Diagnóstico de GPU con imágenes sintéticas](jm_astar/resnet/regularizacion/barrido/README.md#05--comprobación-técnica-de-la-rtx-4060-ti)

### ¿Qué revelan los registros de A\* sobre el segundo paso?

**En el ensayo de 30 épocas con WD 0.005, la pérdida de la sonda subió del primer al segundo paso en 1,475 de 3,159 decisiones (46.69 %).** El orden de evaluación y los contadores de poda permiten deducir el signo del cambio. Comprobamos la regla en 600 decisiones de Digits con ambas pérdidas guardadas. Coincidió en las 600. La sonda es una muestra de entrenamiento y el cambio local no determina la exactitud final.

[Demostración, gráfica y verificación](jm_astar/resnet/regularizacion/barrido/inferencia.md) · [Datos por semilla](jm_astar/resnet/regularizacion/barrido/datos/segundo_paso.csv)

### Repetición con decaimiento 0.005

**JM-ProMo A\* subió de 90.543 % a 92.203 % de exactitud de prueba.** El cambio de decaimiento de 0.0005 a 0.005 mejoró las tres semillas. La ganancia media fue de **1.660 puntos porcentuales** con la misma tasa máxima y el mismo presupuesto de 30 épocas.

![Exactitud de JM-ProMo A* antes y después de cambiar el decaimiento. Las tres semillas mejoraron entre 1.30 y 1.93 puntos.](jm_astar/resnet/regularizacion/repeticion/prueba.png)

La diferencia histórica de JM con 0.005 fue de +1.807 puntos frente a AdamW con 0.01 y de +0.017 frente a Nesterov con L2. Solo se había reajustado JM en esa repetición. Ese último margen fue de cinco aciertos netos sumados entre las tres corridas. Nesterov mantuvo una ventaja de 0.313 puntos en validación y consumió menos tiempo y memoria. El [control posterior](jm_astar/resnet/regularizacion/controles/README.md) midió el aporte de la búsqueda con este ajuste.

[Resultados por semilla y gráficas](jm_astar/resnet/regularizacion/repeticion/README.md) · [Diagnóstico de regularización](jm_astar/resnet/regularizacion/README.md) · [Datos y reproducción](jm_astar/resnet/regularizacion/repeticion/datos/)

### Estudio original con decaimiento 0.0005 en JM

**Nesterov ganó en las tres semillas del estudio original.** JM-ProMo A\* obtuvo 90.543 % de exactitud media de prueba, 0.147 puntos porcentuales más que AdamW. Al activar A\* sobre el mismo optimizador, la diferencia media fue de +0.040 puntos. La búsqueda ganó en una de las tres semillas frente a ese control.

Nesterov aplica L2 dentro del momento y JM-ProMo usa decaimiento desacoplado. El [diagnóstico escalar](jm_astar/resnet/regularizacion/README.md) mostró que un mismo coeficiente nominal de 0.0005 da lugar a contracciones distintas y motivó la repetición.

![Exactitud final de prueba por semilla. Nesterov 92.187 %, JM-ProMo A* 90.543 %, JM sin búsqueda 90.503 % y AdamW 90.397 %.](jm_astar/resnet/comparacion.png)

#### Evolución durante las 30 épocas del estudio original

![Exactitud y entropía cruzada de validación durante 30 épocas y ampliación de las últimas once.](jm_astar/resnet/figuras/evolucion.png)

AdamW lideró la exactitud media de validación durante las primeras 20 épocas. Nesterov pasó al primer lugar en la época 24 y lo conservó hasta el cierre. Las curvas de JM con y sin búsqueda se cruzan varias veces. A igualdad de actualizaciones, la ventaja de buscar sigue siendo incierta.

| Método | Exactitud de prueba | Pérdida de prueba | s/época | Pico de memoria (MiB) |
|---|---:|---:|---:|---:|
| Nesterov | **92.187 %** | **0.2679** | **41.03** | **1,119** |
| JM-ProMo A\* | 90.543 % | 0.3374 | 42.91 | 2,056 |
| JM sin búsqueda | 90.503 % | 0.3344 | 41.66 | 1,670 |
| AdamW | 90.397 % | 0.3922 | 42.07 | 1,159 |

En la RTX 4060 Ti, activar A\* costó un 3.00 % más de tiempo que JM sin búsqueda. Frente a enumerar las nueve rutas posibles, la poda evitó evaluar el 72.27 % de las rutas finales. El tiempo usa 89 épocas emparejadas por método tras una suspensión del equipo. Las demás métricas conservan las tres corridas completas.

[Estudio completo con seis figuras y tablas](jm_astar/resnet/README.md) · [Datos por semilla](jm_astar/resnet/datos/contrastes.csv) · [Laboratorio para Windows](jm_astar/resnet/laboratorio.zip)

## Teoría · ¿Qué cambia al mirar más de dos pasos?

La [generalización a horizontes finitos](jm_astar/teoria/README.md) demuestra una cota de poda para cualquier número de pasos y caracteriza qué factores pueden ganar al final bajo cuasiconvexidad. La misma exclusión puede fallar en pasos intermedios incluso con pérdidas convexas. En 38 de 600 estados de Digits, eliminar ×2 solo en el interior de una ruta de cinco pasos aumentó el coste óptimo.

La búsqueda por cota coincidió con la enumeración exhaustiva en 4,200 comparaciones sobre estados congelados. El optimizador de entrenamiento sigue usando dos pasos. [Demostraciones y contraejemplo](jm_astar/teoria/demostraciones.md) · [Gráfica](jm_astar/teoria/datos/horizontes.png) · [Datos](jm_astar/teoria/datos/)

## Comparación principal a 240 pasos

¿Qué aporta la búsqueda al momento proyectado? Para separar sus efectos comparamos con Nesterov, que usa la misma dirección de partida antes de proyectar, y con el momento proyectado sin búsqueda. Mostramos la exactitud media en prueba. Cada columna tiene su propio ajuste de tasa en validación.

| Estudio de activación | AdamW | Nesterov | Momento proyectado sin búsqueda | JM-ProMo A\* cada 20 pasos | A\* por conflicto |
|---|---:|---:|---:|---:|---:|
| MNIST 5k · MLP | 91.910 % | 92.540 % | 92.626 % | 92.494 % | 92.486 % |
| Digits · CNN | 97.551 % | 97.702 % | 97.668 % | 97.685 % | 97.702 % |

**En MNIST 5k, la regla por conflicto superó a AdamW en 0.576 puntos porcentuales, pero quedó 0.054 puntos por debajo de Nesterov.** El calendario periódico quedó 0.046 puntos por debajo de Nesterov. Estos resultados no permiten atribuir a la búsqueda la ventaja frente a AdamW. En Digits, conflicto y Nesterov coinciden al redondear a tres decimales.

La [revisión de Nesterov](jm_astar/revision/README.md) reproduce la [comparación complementaria](jm_astar/comparacion/README.md) con los mismos cinco pliegues, diez semillas de evaluación, inicializaciones, lotes y calendario. En estas dos tareas, Nesterov y el control proyectado sin búsqueda eligieron las mismas tasas en cada pliegue. La comparación a pasos fijos complementa el presupuesto principal de CPU del protocolo original. La prueba original bajo reloj no incluyó Nesterov. Las gráficas siguientes incluyen otra medición, en serie y con tasas reajustadas para todos los métodos.

## Comparación complementaria con AdamW y Nesterov

![Diferencia de exactitud de JM-ProMo A\* frente a AdamW y frente a Nesterov en cinco pruebas](jm_astar/comparacion/pliegues.png)

A la derecha de la línea gana JM-ProMo A\* y a la izquierda gana el rival. Las barras indican intervalos aproximados entre cinco pliegues que comparten datos. En MNIST con 200 ms de CPU, Nesterov gana por 0.468 puntos y completa más pasos en el mismo tiempo.

![Pérdida en prueba durante 240 pasos para AdamW, JM-ProMo A\* y Nesterov](jm_astar/comparacion/curvas.png)

En MNIST 5k la pérdida de AdamW baja más rápido al inicio. A 240 pasos, JM-ProMo A\* y Nesterov terminan con pérdidas similares, ambas inferiores a la de AdamW. [Tabla, método, límites y datos](jm_astar/comparacion/README.md)

## Limitación matemática de la función de coste

La búsqueda minimiza $J=L_1+\max(L_1,L_2)$. Para una misma primera acción, todas las continuaciones con $L_2\le L_1$ cuestan $2L_1$. El desempate favorece en orden los factores ×1, ×0.5 y ×2. La poda conserva el óptimo de este criterio incluso cuando la ruta elegida deja de aprovechar una mejora de la pérdida final.

**La segunda tasa nunca se duplicó en las 600 decisiones del estudio inicial.** Se mantuvo en 253 y se redujo a la mitad en 347. En 156 casos, ×2 daba la menor pérdida final de la rama ganadora, pero empataba en coste y perdió el desempate. El recuento es empírico y se limita a esos estados.

[Demostración, ejemplo real y plan de corrección](jm_astar/revision/README.md) · [Datos de las nueve rutas](jm_astar/revision/datos/coste.csv.gz) · [Tabla de empates](jm_astar/revision/datos/empates.csv)

## Estudio de activación · ¿Cuándo conviene buscar?

La regla experimental adelanta la búsqueda si se oponen el gradiente actual y el momento anterior. En 240 pasos reduce las búsquedas de doce a seis. En MNIST 5k, elegir el momento de búsqueda al azar alcanzó el 92.482 %.

**Se mantiene el calendario de una búsqueda cada 20 pasos.** La regla por conflicto no cumplió los criterios fijados para sustituirlo. En el presupuesto principal de CPU ganó a AdamW, pero solo superó a la búsqueda periódica y al azar en tres de cinco pliegues. En 24 de las 50 ejecuciones del candidato se agotó el presupuesto antes de llegar a la primera decisión adaptativa. Al repetir en serie, la diferencia con AdamW fue +0.784 puntos en MNIST y −0.323 en Digits.

[Informe, gráficas y prueba de sensibilidad en serie](jm_astar/activacion/README.md) · [Qué puede predecir el signo](jm_astar/activacion/metodo.md) · [Reproducción](jm_astar/activacion/reproduccion.md)

## Estudio inicial · Poda y búsqueda cada 20 pasos

**La poda conservó la ruta óptima en 600 de 600 decisiones auditadas** y evitó 1,111 de 1,800 cálculos de gradiente del segundo paso frente a enumerar las nueve rutas. El ahorro del 61.7 % se refiere a esos cálculos. El entrenamiento completo sigue pagando el coste de evaluar candidatos.

![Diferencia inicial frente a AdamW y ahorro de la poda](jm_astar/datos/comparacion.png)

**La comparación inicial con AdamW quedó abierta.** Con el mismo presupuesto de CPU, la ventaja media fue de 0.022 puntos porcentuales y JM-ProMo A\* ganó en dos de cinco pliegues. El criterio previo exigía al menos +0.20 puntos, cuatro pliegues ganados y una pérdida media igual o menor.

| Digits · 240 pasos | AdamW | Nesterov | Momento proyectado sin búsqueda | JM-ProMo A\* | Δ frente a AdamW | Δ frente a Nesterov |
|---|---:|---:|---:|---:|---:|---:|
| CNN · inicial | 97.484 % | 97.540 % | 97.462 % | 97.752 % | +0.267 pp | +0.211 pp |
| MLP · inicial | 96.983 % | 97.184 % | 97.239 % | 97.251 % | +0.267 pp | +0.067 pp |
| CNN · réplica | 97.457 % | 97.418 % | 97.412 % | 97.490 % | +0.034 pp | +0.072 pp |

Nesterov y el control con ajuste propio se añadieron después. Las diferencias se calculan antes de redondear. La réplica cambia las semillas, conserva los pliegues y congela las tasas elegidas en validación. En el ensayo original de 160 ms de CPU, AdamW obtuvo 97.641 % y JM-ProMo A\* 97.663 %. El criterio es descriptivo.

**Qué significan los +0.200 puntos frente a no buscar.** En la réplica CNN original, el control sin búsqueda **heredó la tasa ajustada para A\*** en cada pliegue. Obtuvo 97.290 % frente a 97.490 %. Al ajustar por separado la tasa del control en validación, alcanzó 97.412 % y el margen bajó a **+0.078 puntos**. El primer contraste mide el efecto de quitar la búsqueda con la tasa de A\*. El segundo compara dos métodos ajustados por separado. La selección inmediata alcanzó 97.518 %.

[Resultados por pliegue y tasas](jm_astar/revision/datos/pliegues.csv) · [Contrastes emparejados](jm_astar/revision/datos/contrastes.csv)

## Probar el optimizador

Desde la raíz del repositorio, con Python 3.12 y un entorno virtual activo, se pueden validar las tablas y regenerar la figura sin entrenar.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m jm_astar.analizar --out jm_astar/datos
python -m jm_astar.revision.analizar --out jm_astar/revision/datos
```

Para entrenar una red pequeña con el optimizador, instala también [PyTorch](https://pytorch.org/get-started/locally/) y ejecuta el ejemplo.

```bash
python -m jm_astar.ejemplo --device cpu
```

La [guía](jm_astar/README.md) incluye el uso con CUDA, la demostración de la cota, los límites y la reproducción de las 1,055 corridas iniciales. El [estudio de ResNet-18](jm_astar/resnet/README.md) documenta la ejecución en GPU con PyTorch y CUDA.

## Alcance y atribución

La línea activa es [JM-ProMo A\*](jm_astar/). Los [experimentos anteriores](https://github.com/jesusmanueldl/momento-proyectado/tree/7e5e66a923299634f68d76aa189d7513caf9cc5e) siguen disponibles para reproducir y contrastar hallazgos. La prioridad científica de la combinación sigue por establecerse.

**Jesús Manuel de Dios López** · [ORCID 0009-0003-7965-5471](https://orcid.org/0009-0003-7965-5471)

Para citar el trabajo, utiliza [CITATION.cff](CITATION.cff) e identifica el commit empleado.

> de Dios López, J. M. (2026). JM-ProMo A\* [Software]. GitHub. https://github.com/jesusmanueldl/momento-proyectado

Copyright © 2026 Jesús Manuel de Dios López. [Apache 2.0](LICENSE) · [Aviso de atribución](NOTICE). Las dependencias y los datos externos conservan sus respectivas licencias.
