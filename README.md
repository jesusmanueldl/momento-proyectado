# JM-ProMo · Momento Proyectado

Optimizador experimental de momento proyectado para redes neuronales. Compara la corrección global y por capa con AdamW, Nesterov y búsqueda A*, con código reproducible, datos y gráficas de exactitud, pérdida y tiempo de CPU.

[Apache 2.0](LICENSE) · [Cómo citar](#cómo-citar) · [Usar el optimizador](#uso-mínimo) · [Fundamento matemático](docs/metodo.md) · [Reproducir el estudio](docs/reproduccion.md) · [Resultados completos](resultados/resumen.csv)

## Versión 5.1 · Selección temporal de la dirección

**JM-ProMo** reúne las iniciales de Jesús Manuel y *Projected Momentum*. El optimizador se implementa con NumPy. V5.0 orienta la actualización por capa manteniendo la longitud de la dirección global. V5.1 usa el gradiente que llega después de cada decisión para evaluar esa elección y orientar las siguientes.

[Estudio completo de V5.1](v5/README.md) · [Demostración](v5/metodo.md) · [Código](jm_promo.py) · [Datos](v5/datos/) · [Protocolo](v5/protocolo.md)

**[Prueba en PyTorch y guía para GPU](validacion51/README.md)** · [Optimizador PyTorch](validacion51/torch_jm.py) · [Resultados del piloto en CPU](validacion51/torch_cpu.csv)

El suplemento compara A* con enumeración en 600 decisiones, prueba una red de 50,826 parámetros y comprueba cuatro pasos por método con 1,287,946 parámetros. Las mediciones de CUDA siguen pendientes.

**Qué usar hoy.** En el nuevo ensayo de dígitos con CNN, AdamW obtuvo 97.65 %, A* sobre V4.1 alcanzó 97.56 % y JM-ProMo 5.1 llegó a 97.12 % en 240 pasos. Con un presupuesto de 160 ms también encabezó AdamW. La ventaja de A* sobre AdamW del estudio anterior cambió al usar nuevas semillas. V5.1 no cumplió el criterio para recomendarla frente a V5.0 en ninguna de las siete tareas.

![Comparación de JM-ProMo 5.1 con V5.0 y AdamW por pliegue de prueba](v5/datos/pliegues.png)

**Hallazgo local.** A igual norma, V5.0 conserva o mejora el coseno con el gradiente del lote. El efecto en datos distintos es mucho menor. En 900 corridas adicionales con etiquetas erróneas, la diferencia entre V5.1 y V4.1 fue inferior a 0.10 puntos porcentuales en cada una de las cuatro tasas probadas.

### Probar JM-ProMo 5.1

```python
import numpy as np
from jm_promo import JMProMo

theta = np.array([1., -2., 3., -4.])
opt = JMProMo(cortes=(2,), modo="V5.1", wd=0.0)
for _ in range(40):
    grad = theta.copy()  # pérdida cuadrática de ejemplo
    theta = opt.step(theta, grad, lr=0.05)
print(theta)
```

Cada corte es el índice donde empieza el siguiente bloque del vector. Para entrenar una red, reemplaza el gradiente del ejemplo por el del lote. Conserva la instancia entre pasos. [Cómo reproducir las siete tareas](v5/README.md#reproducción).

---

## Estudio inicial · Versiones 4.1 y 4.4

Las cifras siguientes pertenecen a la primera serie de experimentos. [Consultar la revisión original](https://github.com/jesusmanueldl/momento-proyectado/tree/42b3f0d0f93fa4e33dd4af68975347e8ea5ffc31).

**¿Qué ocurre cuando el momento ayuda a una capa y perjudica a otra?** V4.1 corrige el momento acumulado si se opone al gradiente del lote en el conjunto de la red. V4.4 hace esa comprobación por capa. Ambas funcionan de manera independiente, con un vector de memoria. La variante V4.1 + A* añade una búsqueda local para elegir el tamaño del paso.

### Recomendaciones iniciales con las primeras semillas

| Objetivo | Recomendación a partir de estos experimentos |
|---|---|
| Entrenar con un límite de CPU | Empezar con AdamW. En la CNN de dígitos obtuvo 97.51 % a 160 ms, muy cerca del 97.48 % de V4.1. |
| Probar un optimizador independiente con un solo vector de estado | Comparar V4.1 con Nesterov. En el MLP de dígitos lograron 97.18 % y 97.27 %, respectivamente. |
| Investigar capas con señales opuestas | Usar V4.4 para aislar el conflicto. Su ventaja matemática local no se tradujo en una mejora consistente de prueba. |
| Maximizar exactitud en la CNN con 240 pasos y margen de cómputo | Probar V4.1 + A* y controlar contra una selección inmediata. A* alcanzó 97.70 %, con un coste de CPU un 40 % mayor que AdamW. |

### Exactitud de prueba a 240 pasos

Medias en porcentaje. Cada celda reúne cinco pliegues y cinco inicializaciones por pliegue. La negrita marca la mayor media observada. Diferencias pequeñas pueden cambiar con la partición de datos.

| Tarea | AdamW | Nesterov | V4.1 global | V4.4 por capa | V4.1 + A* |
|---|---:|---:|---:|---:|---:|
| Dígitos · CNN | 97.47 | 97.35 | 97.31 | 97.37 | **97.70** |
| Dígitos · MLP | 96.78 | **97.27** | 97.18 | 97.03 | 96.88 |
| Sintético · MLP | **79.13** | 78.61 | 78.79 | 78.83 | 78.82 |
| WDBC · MLP | 97.58 | **97.68** | 97.58 | 97.58 | 97.47 |
| Wine · MLP | **97.22** | 97.21 | 97.21 | 97.21 | 96.98 |

**El presupuesto cambia el resultado.** En la CNN, V4.1 + A* superó a AdamW en tres de cinco pliegues, con una diferencia media de +0.223 puntos porcentuales a pasos fijos. Consumió 161.4 ms frente a 115.2 ms. Al reajustar las tasas con un presupuesto de 160 ms, A* completó 216 pasos en promedio y AdamW 272. La diferencia pasó a −0.034 puntos.

![Exactitud, entropía cruzada y tiempo de los cinco métodos en la CNN con ambos presupuestos](figuras/presupuesto.png)

**¿Cuánto aporta mirar dos pasos?** Se comprobó el coste óptimo de las 1,500 decisiones de búsqueda contra las nueve rutas posibles. Solo 71 primeras acciones difirieron de elegir la mejor tasa inmediata. En la CNN, la selección inmediata obtuvo 97.685 % y A* 97.696 % usando las mismas tasas de partida. La diferencia de 0.011 puntos es demasiado pequeña para atribuir toda la mejora frente a AdamW al segundo paso. [Control completo](resultados/control_astar.csv).

### Qué cambia con V4.4

En 30,000 pasos de V4.1, las dos capas mostraron señales opuestas en 5,125. En 2,218 de ellos, la suma global ocultó el conflicto. La [demostración](docs/metodo.md) cuantifica exactamente cuánto aumenta el producto de la dirección con el gradiente al corregir por capa.

Para aislar el efecto, desde los mismos pesos y con la misma tasa se simularon ambos pasos. Entre los 498 casos con señales opuestas que tuvieron una segunda medición, V4.4 dejó menor pérdida en **476 sobre el lote actual** y **235 sobre otro lote de entrenamiento**. En ese segundo lote, la diferencia media de pérdida favoreció a V4.4 (−0.000314), mientras que la mediana fue casi cero. La frecuencia y la magnitud de las mejoras cuentan historias distintas.

![Frecuencia de menor pérdida con V4.4, 95.6 % en el lote actual y 47.2 % en un lote separado](figuras/mecanismo.png)

Al entrenar cada variante por separado, **ninguna de las cinco tareas** cumplió los tres requisitos del [protocolo](protocolo.md) para recomendar V4.4 sobre V4.1. En la CNN ganó 3 de 5 pliegues, mejoró 0.067 puntos y aumentó ligeramente la pérdida. [Ver el criterio por tarea](resultados/criterio.csv).

![Diferencias de exactitud de V4.4 menos V4.1 para cada pliegue de prueba](figuras/pliegues.png)

## Uso mínimo

Con NumPy y [optimizador.py](optimizador.py) en el mismo directorio se puede probar un objetivo cuadrático.

```python
import numpy as np
from optimizador import MomentoProyectado

theta = np.array([1.0, -2.0])
opt = MomentoProyectado(mu=0.9, wd=0.0)  # V4.1
for _ in range(10):
    grad = theta.copy()  # gradiente de ||theta||² / 2
    theta = opt.step(theta, grad, lr=0.1)
print(theta)
```

Para V4.4, especifica `cortes=(1,)` en el ejemplo. En una red, usa como cortes los índices donde comienza cada capa posterior a la primera. Conserva el optimizador entre pasos y toma el vector devuelto por `step`. Los dos vectores deben ser planos, del mismo tamaño y del mismo tipo, `float32` o `float64`.

### Comprobación rápida con Python 3.12

```bash
python -m pip install -r requirements.txt
python ejemplo.py
python -m unittest discover -s tests -v
python analizar.py --out resultados --fig figuras
```

El último comando reconstruye las tablas y las tres gráficas desde las corridas publicadas. Para entrenar de nuevo, consulta la [guía de reproducción](docs/reproduccion.md).

**Alcance.** Estudio exploratorio en CPU, cuatro conjuntos de datos y redes pequeñas. Las dos tareas de dígitos comparten datos. Los resultados no establecen superioridad general, prioridad científica ni rendimiento en GPU o redes grandes. La [discusión de antecedentes](docs/metodo.md#antecedentes-y-alcance) explica qué se está evaluando y qué queda abierto.

## Cómo citar

**Jesús Manuel de Dios López** · [ORCID 0009-0003-7965-5471](https://orcid.org/0009-0003-7965-5471)

Si usas el optimizador o los resultados en una publicación, puedes citar esta versión del software.

> de Dios López, J. M. (2026). *JM-ProMo · Momento Proyectado* (versión 5.1) [Software]. GitHub. https://github.com/jesusmanueldl/momento-proyectado

El archivo [CITATION.cff](CITATION.cff) contiene los datos para generar la referencia en APA o BibTeX. Para identificar la versión utilizada, indica también el commit. La [cita de la versión 4.4](https://github.com/jesusmanueldl/momento-proyectado/blob/533f26aed64adcbe721ed2cbf9a33780cc326ddf/CITATION.cff) sigue disponible.

## Licencia

Copyright © 2026 Jesús Manuel de Dios López. El software se distribuye bajo la [licencia Apache 2.0](LICENSE). Consulta también el [aviso de atribución](NOTICE). Las dependencias y los conjuntos de datos externos conservan sus propias licencias.
