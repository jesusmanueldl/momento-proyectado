# JM-ProMo A* · Método, evidencia y uso

[Resultados principales](../README.md) · [Protocolo previo](protocolo.md) · [Buscador](plan.py) · [Implementación PyTorch](torch_opt.py) · [Auditoría](auditar.py)

En el [estudio posterior de activación](activacion/README.md) comprobamos si el conflicto entre gradiente y momento justifica adelantar la búsqueda. Esta guía conserva el método de referencia y sus resultados originales.

## Una sola regla de actualización

JM-ProMo A\* calcula su propia dirección con momento proyectado global. A\* decide el tamaño de dos actualizaciones consecutivas cada 20 pasos. AdamW interviene únicamente como referencia para medir el rendimiento.

Para el gradiente $g$, el momento anterior $v$, los parámetros $p$, la tasa $\eta$, el momento $\mu=0.9$ y el decaimiento $\lambda=0.01$, se usa

$$
c=\min\left(0,\frac{v^\top g}{g^\top g}\right),\qquad
v'=\mu v+g,\qquad d=g+\mu v'-\mu^2 c g,\qquad
p'=(1-\eta\lambda)p-\eta d.
$$

Tomamos $c=0$ si $g=0$. El término de proyección elimina la componente del momento anterior que se opone al gradiente y mantiene la memoria sin proyectar. Se cumple $g^\top d=(1+\mu)\|g\|^2+\mu^2\max(0,v^\top g)$. Es una propiedad de la dirección para ese lote, antes del decaimiento. Una tasa finita puede aumentar la pérdida.

Los dos lotes de gradiente se fijan antes de buscar. Se reserva una sonda de 24 ejemplos de entrenamiento ajenos a ambos lotes para evaluar las rutas. Esos ejemplos pueden reaparecer después en el entrenamiento. Cada tasa programada se multiplica por uno de los factores $(1,0.5,2)$, en ese orden, con índices de 0 a 2. El primer gradiente se comparte entre las tres opciones. El segundo depende de los pesos alcanzados y puede compartirse entre las tres continuaciones de esa rama.

## Por qué es posible podar antes del siguiente gradiente

Sean $L_1$ y $L_2$ las entropías cruzadas medias de la misma sonda tras cada actualización. Minimizamos

$$
J=L_1+\max(L_1,L_2)=2L_1+\max(0,L_2-L_1).
$$

Así se penaliza un rebote en el segundo paso. Si el segundo paso mejora la sonda, cualquier mejora adicional queda empatada para esa primera acción. En las 600 decisiones auditadas el segundo factor fue ×1 en 253, ×0.5 en 347 y ×2 en ninguna. La [auditoría del coste](revision/README.md) explica los empates y distingue este resultado empírico de la garantía de la poda.

En el árbol de profundidad dos, el primer arco cuesta $L_1$ y el segundo cuesta $\max(L_1,L_2)$. En la raíz y las hojas la heurística es cero. En el nodo intermedio es $h=L_1$. Es admisible y consistente porque el coste restante siempre es al menos $L_1$ y las pérdidas son no negativas. La prioridad intermedia de A\* es $f=L_1+h=2L_1$.

El buscador ordena las ramas por esta cota y conserva la mejor ruta completa. Compara claves lexicográficas $(J,L_1,i,j)$, donde $i,j$ son los índices de los factores. Antes de calcular el segundo gradiente, la clave mínima posible de la rama es $(2L_1,L_1,i,0)$. Si alcanza o supera la mejor clave completa, esa rama y todas las pendientes con cota mayor se pueden descartar. Dentro de una rama se aplica el mismo argumento para el siguiente índice $j$. Se copian los pesos y el momento resultantes de ambos pasos de la mejor ruta.

**Ejemplo.** Si la mejor ruta completa cuesta 0.18 y otra rama ya tiene $L_1=0.10$, terminarla costaría al menos 0.20. Se ahorra su segundo gradiente. Si la cota empata, se comprueban también los desempates.

La garantía cubre las nueve rutas, con los mismos lotes, sonda, estado inicial y evaluaciones deterministas finitas. Quedan fuera la optimalidad global de la red y la exactitud de prueba. El objetivo histórico sumaba $L_1+L_2$ y solo ejecutaba la primera acción. La cota $2L_1$ sería inválida para esa suma cuando $L_2<L_1$. Al recalcular la suma en estos 600 estados con el mismo desempate, la primera acción cambia 34 veces. Separamos el cambio de objetivo del efecto de la poda.

## Qué se midió

El [protocolo](protocolo.md) se publicó [antes de las corridas](https://github.com/jesusmanueldl/momento-proyectado/commit/96e4438dad1e27955ed1cbb412da837d102b8f39). Digits de scikit-learn ya se había usado en exploraciones anteriores. Sus 1,797 imágenes se reutilizan en una CNN de 810 parámetros y una MLP de 64 unidades ocultas. Ambas emplean el mismo reparto estratificado en cinco pliegues, con aproximadamente 60 % de entrenamiento, 20 % de validación y 20 % de prueba por pliegue. Ver [particiones y lotes](../experimento.py) y [redes](../modelos.py).

- Entrenamiento en NumPy, lote de 64, calendario coseno, decaimiento desacoplado de 0.01. Por semilla se comparten inicialización y secuencia de lotes. AdamW utiliza momentos 0.9 y 0.999, corrección de sesgo y épsilon de 1e−8.
- Se elige la tasa por menor pérdida media de validación en cada método, pliegue y presupuesto con semillas 810 y 811. AdamW explora `0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2`. La dirección proyectada explora `0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0`. El control «Inmediata» elige la primera tasa por $L_1$ y usa la segunda programada.
- La evaluación usa semillas 820 a 824. Se promedian primero las semillas en cada pliegue y después los cinco pliegues con igual peso. Para declarar una mejora se exigen +0.20 puntos porcentuales o más, cuatro o cinco pliegues ganados y pérdida media igual o menor. Los pliegues comparten parte del entrenamiento. Las semillas adicionales miden sensibilidad a la aleatoriedad.
- Presupuesto principal de 160 ms de CPU por hilo en CNN. El reloj incluye entrenamiento y búsqueda desde que están preparados los lotes y termina antes de la evaluación final. Los tres métodos comparten la fracción de calendario en los dos primeros pasos de cada bloque y pueden cerrar el par iniciado. AdamW consumió en media 160.345 ms y ejecutó 272.16 pasos. JM-ProMo A\* consumió 160.617 ms y ejecutó 239.96. El rendimiento depende del equipo.
- Presupuesto secundario de 240 pasos por red. En CNN, JM-ProMo A\* tardó 181.18 ms en promedio y AdamW 170.39 ms. La pérdida media fue 0.07493 frente a 0.08054. En el ensayo principal a igual presupuesto de CPU las pérdidas fueron 0.07790 frente a 0.07832.
- En total, 630 entrenamientos de ajuste y 225 de evaluación. Después se añadieron 200 entrenamientos en CNN con 240 pasos y semillas 830 a 839. En esta réplica posterior AdamW mantiene su tasa seleccionada y los tres controles con dirección proyectada comparten la tasa de JM-ProMo A\*. El control «Sin buscar» aplica esa dirección con el calendario original. Ninguno se reajustó para esta réplica.

## Qué parte del trabajo se ahorró

| Auditoría a pasos fijos | CNN | MLP | Total |
|---|---:|---:|---:|
| Rutas ganadoras idénticas a enumerar las nueve | 300/300 | 300/300 | 600/600 |
| Gradientes del segundo paso calculados | 347/900 | 342/900 | 689/1,800 |
| Rutas completas evaluadas | 740/2,700 | 786/2,700 | 1,526/5,400 |
| Bastó abrir una rama | 261 | 269 | 530 |
| La primera tasa cambió frente a decidir por la pérdida inmediata | 3 | 4 | 7 |
| La segunda tasa difirió de la programada | 162 | 185 | 347 |

En cada decisión se comprobó igualdad de acciones, pesos y memoria. El error máximo observado en el coste fue cero. Los 600 pares ganadores ya incluyen su segundo gradiente. Por ello, las 12,000 actualizaciones necesitaron 89 gradientes adicionales y 3,326 evaluaciones extra de la sonda. La contabilidad excluye el trabajo del auditor.

La mediana del cociente entre el tiempo de búsqueda podada y el de enumeración fue 0.396. Se midieron tres repeticiones por método y decisión en orden aleatorio y se dividieron sus medianas. La enumeración también registra el ganador de la suma histórica. Es una medición local aproximada, sensible al coste de Python.

En la réplica, la exactitud fue 97.490 % con planificación, 97.518 % con selección inmediata y 97.290 % sin búsqueda con la tasa elegida para A\*. Por eso los +0.200 puntos de esa comparación miden la retirada de la búsqueda manteniendo su tasa. En la [revisión posterior](revision/README.md), el control sin búsqueda obtuvo 97.412 % con ajuste propio y el margen bajó a +0.078 puntos. Solo 7 de las 600 decisiones originales cambiaron la primera tasa frente a la inmediata. La segunda tasa se ajustó con más frecuencia. Falta aislar el beneficio de anticipar el segundo paso ante un control que también pueda elegir dos tasas sucesivas sin anticipación, a igual presupuesto y en otro conjunto de datos.

## Reproducir desde la raíz

Se utilizó Python 3.12.16 sobre Linux x86-64, CPU Intel Xeon Platinum 8573C, con un hilo de BLAS por proceso. Ejecutar sin `-O` para mantener las comprobaciones. Las ejecuciones nuevas se guardan en `replica/astar`, separadas de los resultados publicados.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m jm_astar.estudio --out replica/astar --jobs 5
python -m jm_astar.auditar --out replica/astar
python -m jm_astar.replicar --out replica/astar --jobs 4
python -m jm_astar.analizar --out replica/astar
```

Para reconstruir las tablas y la figura desde los registros publicados basta con `python -m jm_astar.analizar --out jm_astar/datos`. Los tiempos y los resultados bajo reloj varían al reentrenar. Los ficheros originales son CSV comprimidos con gzip.

| Archivo | Contenido |
|---|---|
| [steps.csv.gz](datos/steps.csv.gz) y [cpu.csv.gz](datos/cpu.csv.gz) | 570 y 285 entrenamientos, incluidos los de validación |
| [replica.csv.gz](datos/replica.csv.gz) | 200 entrenamientos posteriores |
| [rutas.csv.gz](datos/rutas.csv.gz) y [poda.csv](datos/poda.csv) | Decisiones, tiempos locales, errores y conteos |
| [resumen.csv](datos/resumen.csv) | Exactitud como fracción, entropía cruzada, pasos y milisegundos si se midieron |
| [pliegues.csv](datos/pliegues.csv) y [contrastes.csv](datos/contrastes.csv) | Diferencias de JM-ProMo A\* menos cada referencia. `lo` y `hi` son extremos entre pliegues, no intervalos de confianza |

## PyTorch y CUDA

Instala [PyTorch](https://pytorch.org/get-started/locally/) en el mismo entorno. Se verificó PyTorch 2.7.1 en CPU. El [ejemplo](ejemplo.py) ejecuta 120 pasos y seis decisiones con una MLP de 50,826 parámetros. Es una prueba de integración independiente de las tablas. Para probar en CUDA se requiere una instalación compatible y una GPU disponible.

```bash
python -m jm_astar.pruebas_torch
python -m jm_astar.ejemplo --device cpu
python -m jm_astar.ejemplo --device cuda
```

Para incorporarlo a un ciclo de entrenamiento, mueve antes el modelo, los lotes y la sonda al mismo dispositivo. El siguiente fragmento presupone un calendario `lr(t)`, una lista de lotes y un diccionario de sondas disjuntas de los dos lotes usados en cada decisión.

```python
from torch.nn.functional import cross_entropy
from jm_astar.torch_opt import JMProMoAStar

opt = JMProMoAStar(model, lr=lr(0))
t = 0
while t < len(batches):
    opt.param_groups[0]["lr"] = lr(t)
    x, y = batches[t]
    opt.zero_grad(set_to_none=True)
    cross_entropy(model(x), y).backward()
    if t % 20 == 0 and t + 1 < len(batches):
        info = opt.step_pair(batches[t + 1], probes[t], next_lr=lr(t + 1))
        t += 2
    else:
        opt.step()
        t += 1
```

`step_pair` ya aplicó el segundo lote. Usa un único grupo, gradientes densos, parámetros entrenables contiguos sin compartir, un dispositivo, FP32 o FP64 y un modelo determinista sin buffers ni dropout. Se almacenan varios candidatos y se leen pérdidas escalares que pueden sincronizar la GPU. No se midió rendimiento en CUDA, precisión mixta, redes grandes ni entrenamiento distribuido.

## Antecedentes y originalidad

[AutoLRS](https://arxiv.org/abs/2105.10762) estudia la búsqueda de tasas durante el entrenamiento. [A\*-BS](https://arxiv.org/abs/2607.15745) aplica una estrategia inspirada en A\* a la selección de lotes. [Wu y colaboradores](https://arxiv.org/abs/1803.02021) documentan riesgos de optimizar con un horizonte corto. La propuesta que aquí se puede contrastar combina momento proyectado global, una penalización de rebote, poda antes del segundo gradiente y reutilización de ambos pasos. Estos antecedentes y experimentos dejan abierta la prioridad mundial de la combinación.
