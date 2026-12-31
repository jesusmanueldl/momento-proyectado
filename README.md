# JM-ProMo A*

**Un optimizador experimental para redes neuronales que usa momento proyectado y búsqueda local A\* para elegir dos tasas de aprendizaje consecutivas.** JM corresponde a las iniciales de Jesús Manuel y ProMo a *Projected Momentum*.

[Guía del método y reproducción](jm_astar/README.md) · [Código PyTorch](jm_astar/torch_opt.py) · [Protocolo previo](jm_astar/protocolo.md) · [Datos](jm_astar/datos)

Cada 20 actualizaciones, el optimizador considera nueve combinaciones de tasas. Descarta una rama en cuanto puede demostrar que ninguna continuación mejora la mejor ruta encontrada. Aplica los dos pasos ganadores y conserva el momento. La poda reduce el trabajo de la búsqueda y deja intacta la arquitectura de la red.

**[Abrir el simulador interactivo](https://jesusmanueldl.github.io/momento-proyectado/simulador/)** · Muestra paso a paso la proyección del momento y cómo A\* abre y poda rutas. Usa un terreno inventado de dos dimensiones y busca cada 10 pasos para que se vea mejor. Es una explicación, no una prueba de rendimiento.

## Comparación con AdamW y Nesterov

**JM-ProMo A\* supera a AdamW en MNIST 5k, pero no muestra una ventaja clara sobre Nesterov.** Nesterov usa la misma fórmula sin la proyección, por eso es el control que permite saber qué aporta el método.

![Diferencia de exactitud de JM-ProMo A* frente a AdamW y frente a Nesterov en cinco pruebas](jm_astar/comparacion/pliegues.png)

A la derecha de la línea gana JM-ProMo A\* y a la izquierda gana el rival. Si la barra cruza la línea, no se puede afirmar quién ganó. En MNIST con 200 ms de CPU, Nesterov gana por 0.468 puntos porque completa más pasos en el mismo tiempo.

![Pérdida en prueba durante 240 pasos para AdamW, JM-ProMo A* y Nesterov](jm_astar/comparacion/curvas.png)

AdamW aprende más rápido al inicio. JM-ProMo A\* y Nesterov terminan juntos y con menor pérdida. [Tabla, método, límites y datos](jm_astar/comparacion/README.md)

## Estudio más reciente · ¿Cuándo conviene buscar?

Probamos una regla que adelanta la búsqueda si se oponen el gradiente actual y el momento anterior. En 240 pasos, pasó de doce búsquedas a seis. En MNIST 5k alcanzó 92.486 % de exactitud frente a 91.910 % de AdamW y ganó en los cinco pliegues. El control que eligió el momento al azar obtuvo 92.482 % y el mismo momento proyectado sin búsqueda alcanzó 92.626 %.

**Se mantiene el calendario de una búsqueda cada 20 pasos.** La regla por conflicto no cumplió los criterios fijados para sustituirlo. En el presupuesto principal de CPU ganó a AdamW, pero solo superó a la búsqueda periódica y al azar en tres de cinco pliegues. En 24 de las 50 ejecuciones del candidato se agotó el presupuesto antes de llegar a la primera decisión adaptativa. Al repetir en serie, la diferencia con AdamW fue +0.784 puntos en MNIST y −0.323 en Digits.

[Informe, gráficas y prueba de sensibilidad en serie](jm_astar/activacion/README.md) · [Qué puede predecir el signo](jm_astar/activacion/metodo.md) · [Reproducción](jm_astar/activacion/reproduccion.md)

## Estudio inicial · Poda y búsqueda cada 20 pasos

**La poda conservó la ruta óptima en 600 de 600 decisiones auditadas** y evitó 1,111 de 1,800 cálculos de gradiente del segundo paso frente a enumerar las nueve rutas. El ahorro del 61.7 % se refiere a esos cálculos. El entrenamiento completo sigue pagando el coste de evaluar candidatos.

**La comparación inicial con AdamW quedó abierta.** Con el mismo presupuesto de CPU, la ventaja media fue de 0.022 puntos porcentuales y JM-ProMo A\* ganó en dos de cinco pliegues. El criterio previo exigía al menos +0.20 puntos, cuatro pliegues ganados y una pérdida media igual o menor.

| Experimento en Digits | AdamW | JM-ProMo A\* | Diferencia en puntos | Pliegues ganados | Cumple |
|---|---:|---:|---:|---:|---|
| CNN · 160 ms de CPU, principal | 97.641 % | 97.663 % | +0.022 | 2/5 | No |
| CNN · 240 pasos | 97.484 % | 97.752 % | +0.267 | 4/5 | Sí |
| MLP · 240 pasos | 96.983 % | 97.251 % | +0.267 | 2/5 | No |
| CNN · 240 pasos, réplica posterior | 97.457 % | 97.490 % | +0.034 | 2/5 | No |

Las diferencias se calculan antes del redondeo. Ambas redes usan las mismas imágenes. La réplica cambia las semillas, conserva los pliegues y congela las tasas. El criterio es descriptivo y no establece significación estadística.

![Diferencia de exactitud por pliegue frente a AdamW y ahorro de la poda frente a enumeración completa](jm_astar/datos/comparacion.png)

**¿Qué aporta mirar dos pasos?** En la réplica, JM-ProMo A\* mejoró 0.200 puntos frente a la misma dirección sin búsqueda, a la misma tasa base. Elegir únicamente por la pérdida del primer paso obtuvo 0.028 puntos más que JM-ProMo A\*. El estudio de activación amplía esta comparación a MNIST 5k con dos decisiones inmediatas. Estos controles sirven para explicar el efecto de la búsqueda.

## Probar el optimizador

Desde la raíz del repositorio, con Python 3.12 y un entorno virtual activo, se pueden validar las tablas y regenerar la figura sin entrenar.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m jm_astar.analizar --out jm_astar/datos
```

Para entrenar una red pequeña con el optimizador, instala también [PyTorch](https://pytorch.org/get-started/locally/) y ejecuta el ejemplo.

```bash
python -m jm_astar.ejemplo --device cpu
```

La [guía](jm_astar/README.md) incluye el uso con CUDA, la demostración de la cota, los límites y la reproducción de las 1,055 corridas iniciales. Solo se verificó en CPU esta implementación.

## Alcance y atribución

La línea activa es [JM-ProMo A\*](jm_astar/). Los [experimentos anteriores](https://github.com/jesusmanueldl/momento-proyectado/tree/7e5e66a923299634f68d76aa189d7513caf9cc5e) siguen disponibles para reproducir y contrastar hallazgos. La prioridad científica de la combinación sigue por establecerse.

**Jesús Manuel de Dios López** · [ORCID 0009-0003-7965-5471](https://orcid.org/0009-0003-7965-5471)

Para citar el trabajo, utiliza [CITATION.cff](CITATION.cff) e identifica el commit empleado.

> de Dios López, J. M. (2026). *JM-ProMo A\** [Software]. GitHub. https://github.com/jesusmanueldl/momento-proyectado

Copyright © 2026 Jesús Manuel de Dios López. [Apache 2.0](LICENSE) · [Aviso de atribución](NOTICE). Las dependencias y los datos externos conservan sus respectivas licencias.
