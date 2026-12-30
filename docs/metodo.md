# Cómo se corrige el momento

[Inicio](../README.md) · [Código del optimizador](../optimizador.py) · [Protocolo](../protocolo.md)

## Un conflicto que el promedio esconde

Supongamos dos bloques de un parámetro, pérdida $L(x)=\|x\|^2/2$, pesos $x=(1,1)$ y momento anterior $v=(-4,5)$. El gradiente es $g=(1,1)$. Como $g^\top v=1$, V4.1 mantiene intacto el impulso. La primera coordenada por sí sola da $-4$. V4.4 retira la componente que se opone al gradiente en esa coordenada.

Con momento 0.9, tasa 0.1 y decaimiento cero, [ejemplo.py](../ejemplo.py) reproduce el siguiente paso.

| Estado | Pesos | Pérdida del primer bloque | Pérdida total |
|---|---|---:|---:|
| Antes | (1, 1) | 0.500000 | 1.0000000 |
| V4.1 | (1.134, 0.405) | 0.642978 | 0.7249905 |
| V4.4 | (0.810, 0.405) | 0.328050 | 0.4100625 |

Las dos variantes bajan la pérdida total. Solo la corrección local evita que suba la del primer bloque en este ejemplo construido. En una red las capas interactúan y la pérdida normalmente no se separa así.

## Regla de actualización

Sea $v$ el acumulador previo, $g$ el gradiente del lote, $\mu$ el momento y $\eta$ la tasa. Los bloques $B$ son disjuntos y cubren el vector de parámetros. V4.1 usa un bloque global. V4.4 agrupa los pesos y sesgos de cada capa.

$$
c_B=\min\left(0,\frac{v_B^\top g_B}{\|g_B\|^2}\right),\qquad
\tilde v_B=v_B-c_Bg_B.
$$

Si $g_B=0$, se fija $c_B=0$. La corrección es la proyección euclídea de $v_B$ al semiespacio de vectores $u$ que cumplen $u^\top g_B\geq 0$. Cuando el momento queda fuera, desplazarlo en dirección normal hasta el borde es la corrección de menor norma. Cualquier componente tangencial adicional aumentaría la distancia. La suma de distancias cuadráticas se minimiza bloque por bloque.

$$
d_B=(1+\mu)g_B+\mu^2\tilde v_B,\qquad
\theta'=(1-\eta\lambda)\theta-\eta d,\qquad
v'=\mu v+g.
$$

La proyección modifica la dirección de este paso. Se almacena el acumulador original actualizado, sin proyectarlo. Sin conflictos, la dirección coincide con la variante de Nesterov $g+\mu v'$ del experimento. El estado persistente del optimizador almacena un vector de momento por modelo frente a los dos momentos de AdamW. Este recuento excluye gradientes, tensores temporales y la búsqueda opcional.

## Cuánto se gana en alineación

Aquí «alineación» significa el producto interno con el gradiente, sin normalizar. Para el mismo estado, gradiente y momento, definimos

$$
a_B=g_B^\top v_B,\qquad
P=\sum_B\max(a_B,0),\qquad Q=\sum_B\max(-a_B,0).
$$

La proyección recorta cada producto negativo a cero. Con V4.4 se obtiene $g_B^\top d_B=(1+\mu)\|g_B\|^2+\mu^2\max(a_B,0)$. Con V4.1 el recorte ocurre después de sumar los productos. Por tanto,

$$
g^\top d_{4.4}=(1+\mu)\|g\|^2+\mu^2 P,
$$

$$
g^\top d_{4.1}=(1+\mu)\|g\|^2+\mu^2\max(P-Q,0).
$$

Al restar se obtiene la identidad que se comprueba en [mecanismo.py](../mecanismo.py).

$$
\boxed{g^\top(d_{4.4}-d_{4.1})=\mu^2\min(P,Q)\geq 0}
$$

La desigualdad es estricta si $\mu>0$ y coexisten productos positivos y negativos. Igual producto interno no implica direcciones idénticas. Para un lote fijo y una pérdida diferenciable, la derivada en la dirección $-d$ es $-g^\top d$. El decaimiento añade el mismo término en ambas alternativas desde el mismo estado. Con una tasa finita importan también la longitud del paso y la curvatura. El gradiente de otro lote incluso puede apuntar en otra dirección.

### Comprobación y límites

- La identidad tuvo un error absoluto máximo de $1.41\times10^{-15}$ redondeado hacia arriba en 30,000 pasos. Hubo 5,125 con signos mezclados y 2,218 con signos mezclados y suma no negativa.
- En solo 29 pasos se observó al menos un bloque con $g_B^\top d_{4.1,B} < -10^{-12}$. Un momento opuesto suele quedar compensado por el gradiente actual. Contar conflictos exageraría la frecuencia de direcciones locales de ascenso.
- Cada 20 pasos se tomaron dos mediciones desde la trayectoria de V4.1. La alternativa V4.4 se descartó después de medir. De las 3,000 parejas, 498 tenían signos mezclados. Se cuenta victoria si la pérdida de V4.4 menos la de V4.1 es inferior a $-10^{-12}$. Los pasos de una misma trayectoria están correlacionados.
- La sonda es un lote separado de entrenamiento, sin ejemplos compartidos con los dos lotes correspondientes. Puede reaparecer en otros pasos. La generalización se mide por separado al terminar el entrenamiento en los pliegues de prueba.

## Qué busca A*

El [planificador](../experimento.py) usa V4.1 como transición. Cada 20 actualizaciones examina una decisión de horizonte dos. Cada acción multiplica la tasa programada por 0.5, 1 o 2. Los dos gradientes se calculan con los dos próximos lotes de entrenamiento, el segundo desde el estado simulado de cada primera acción. Se quiere minimizar

$$
J(i,j)=\mathrm{CE}_S(\theta_i)+\mathrm{CE}_S(\theta_{ij}),
$$

donde $S$ es una sonda de 24 ejemplos de entrenamiento. La primera pérdida media es una cota inferior porque la segunda es no negativa. Para cada primera acción se ordena la sonda por pérdida individual decreciente. Con los 12 ejemplos más difíciles de esa primera acción se evalúa una cota más informativa para cada ruta.

$$
f(i,j)=\mathrm{CE}_S(\theta_i)+\frac{1}{24}\sum_{x\in S_{12}(i)}\ell_x(\theta_{ij})\le J(i,j).
$$

Se divide por 24 aunque se hayan evaluado solo 12 ejemplos. La cola de prioridad expande primero la menor cota y completa el coste con los otros 12 ejemplos. Cuando la menor cota supera el mejor coste completo más la tolerancia, termina. Es una búsqueda A* en un árbol finito con evaluación parcial. También puede describirse como ramificación y poda por mejor cota. El orden por dificultad ayuda a construir la cota, pero su validez procede de la pérdida no negativa.

Solo se aplica la primera acción. En el paso siguiente se reanuda la tasa programada. En el ensayo cronometrado se aproxima la segunda tasa base con la actual. La exactitud de la búsqueda se refiere al mínimo del objetivo local simulado entre nueve rutas. No garantiza que se ejecute la ruta completa ni un óptimo del entrenamiento.

[control.py](../control.py) enumeró las nueve alternativas en las 1,500 decisiones del ensayo a pasos fijos. Verificó el coste mínimo y que la primera acción elegida admitiese una continuación óptima. Error máximo observado de $8.89\times10^{-16}$ redondeado hacia arriba. La comparación de una sola acción reutilizó las tasas seleccionadas para A*, sin un ajuste propio. Se trata de un control posterior. Falta medir si la poda ahorra tiempo frente a enumerar directamente nueve rutas.

## Antecedentes y alcance

El aporte que se puede revisar aquí es la regla concreta de proyección temporal por bloques con memoria sin corregir, la identidad anterior y la comparación entre el efecto local y la exactitud al terminar. La revisión es orientativa y deja abierta la prioridad bibliográfica de esta combinación.

| Trabajo relacionado | Diferencia relevante |
|---|---|
| [Yu et al., Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782) | PCGrad proyecta gradientes de tareas en conflicto. Aquí se comparan momento anterior y gradiente actual de una tarea. |
| [Heo et al., AdamP](https://arxiv.org/abs/2006.08217) | Estudia la proyección respecto a los pesos en parámetros invariantes a escala. Aquí el semiespacio depende del gradiente. |
| [Liang et al., Cautious Optimizers](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ae03bdef276132fae089692445725635-Abstract-Conference.html) | Examina la concordancia de signos entre actualización y gradiente. Aquí se conserva la parte tangencial del momento dentro de cada bloque. |
| [Loshchilov y Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | Referencia de AdamW y del decaimiento desacoplado empleado en las cinco variantes. |
| [Wu et al., Understanding Short-Horizon Bias in Stochastic Meta-Optimization](https://arxiv.org/abs/1803.02021) | Motiva comprobar si una decisión favorable a corto plazo sigue siéndolo al final. |

La siguiente prueba útil sería comparar A* con selección inmediata y enumeración, ajustando cada método por separado bajo el mismo tiempo en datos nuevos. Para V4.4 conviene separar el efecto del tamaño del paso del de la dirección mediante un control de norma igualada.
