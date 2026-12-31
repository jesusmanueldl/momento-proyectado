# Poda exacta y elección de factores con horizonte finito

[Resultados y reproducción](README.md) · [Buscador](arbol.py) · [Pruebas](../../tests/test_teoria.py)

## 1. Modelo y supuestos

Fijamos un estado inicial, los lotes por profundidad y la sonda. En el paso $t$ se elige un factor de una lista finita ordenada $A_t$. Su índice $i_t$ empieza en cero. Se multiplica por el factor la tasa programada. Dados los índices anteriores, la actualización y la pérdida $L_t$ son deterministas. Suponemos pérdidas no negativas finitas y pesos de coste $w_t>0$. En las pruebas con redes todos los pesos de coste valen uno.

Para $1\le t\le H$, definimos

$$
M_0=0,\qquad M_t=\max(M_{t-1},L_t),\qquad
g_k=\sum_{t=1}^{k}w_tM_t,\qquad J_H=g_H.
$$

La prioridad de una ruta completa es la clave lexicográfica $(J_H,L_1,i_1,\ldots,i_H)$. Menor es mejor. Con dos pasos y pesos unitarios se recuperan el coste y el desempate originales. Esta extensión acumula los peores valores observados desde el primer paso. No es la única posible. Por ejemplo, una suma de máximos de pares consecutivos también coincidiría a dos pasos, pero podría olvidar un pico anterior. Las pruebas que siguen usan el máximo acumulado.

## 2. Cota exacta de prefijo para cualquier horizonte

Sea $W_{k+1}=\sum_{t=k+1}^H w_t$, con $W_{H+1}=0$. Para cualquier prefijo de longitud $k$,

$$
B_k=g_k+M_kW_{k+1}\le J_H.
$$

**Prueba.** Cada máximo futuro es al menos $M_k$. De hecho, restando la cota y reordenando la suma de aumentos se obtiene la identidad

$$
J_H-B_k=\sum_{s=k+1}^H W_s(M_s-M_{s-1})\ge0.
$$

La igualdad se da exactamente cuando ninguna pérdida posterior excede $M_k$. Observando solo el prefijo, en la clase de árboles con futuros arbitrarios no negativos, ninguna cota inferior universal puede ser mayor, pues una continuación de ceros alcanza $B_k$. Con información adicional del modelo sí puede existir una cota más fuerte.

El incremento de la prioridad es

$$
B_{k+1}-B_k=W_{k+1}(M_{k+1}-M_k)\ge0.
$$

Por tanto $h_k=M_kW_{k+1}$ es una heurística admisible y consistente para aristas de coste $w_{k+1}M_{k+1}$. Se guarda el máximo como parte del estado. Se aplica A\* en un árbol finito, sin fusionar nodos que compartan pesos pero tengan distinta memoria o historial.

**Empates.** Completamos los índices desconocidos con ceros y usamos la primera pérdida exacta una vez conocida. En la raíz la sustituimos por cero. Esta clave es una cota lexicográfica de todas las hojas descendientes. Si la cota alcanza o supera la clave de una hoja conocida, la rama ya no puede mejorarla. Cuando la menor clave pendiente satisface esa condición, el óptimo y sus desempates quedan certificados. La cota numérica sola no siempre basta para descartar un empate.

**Qué significa anticipar.** Si la primera acción inmediata ganadora admite una continuación sin superar su pérdida inicial, alcanza $W_1\min L_1$. Con el desempate publicado, ninguna otra primera acción puede desplazarla. Incluso horizontes largos pueden tener exactamente la misma primera decisión. Si se incluye el factor cero en todas las posiciones posteriores y el paso cero deja los pesos y la sonda invariantes, existe siempre tal continuación. En ese caso mirar más pasos no cambia la primera elección. Esto no garantiza que la ruta tenga la menor pérdida final.

## 3. Qué factores son elegibles al final

Fijemos un prefijo de $H-1$ acciones, con $H\ge2$, y sea $M=M_{H-1}$. La pérdida sobre la sonda después de la acción final es $\ell(a)$. Para la actualización con decaimiento desacoplado, tasa cero deja los pesos intactos. Con la misma sonda, $\ell(0)=L_{H-1}\le M$. La elección local minimiza $(q(a_j),j)$ donde $q(a)=\max(M,\ell(a))$. La constante parcial y el peso final positivo no afectan al orden.

**Criterio sin hipótesis geométrica.** El índice $j$ gana si y solo si $q(a_j)$ es estrictamente menor que los valores anteriores y menor o igual que los posteriores. Vacío significa que no hay restricción de ese lado. En particular, si algún factor deja la pérdida por debajo o al nivel de $M$, gana el primero de ellos.

**Caracterización para listas no negativas.** Supongamos que $\ell$ es cuasiconvexa a lo largo del segmento de tasas explorado. Entre todos los perfiles de pérdida que cumplen esta hipótesis, los únicos índices capaces de ganar, y todos los que pueden hacerlo para algún perfil, son

$$
R(A)=\{j:\ a_j<\min_{i<j}a_i\},\qquad\min\varnothing=+\infty.
$$

Es decir, el primero y cada factor que sea estrictamente menor que todos sus predecesores.

**Necesidad.** Si $i<j$ con $0\le a_i\le a_j$, el factor anterior está en el segmento de cero a $a_j$. Por cuasiconvexidad,

$$
\ell(a_i)\le\max\{\ell(0),\ell(a_j)\}\le q(a_j).
$$

Por ello $q(a_i)\le q(a_j)$ y el empate favorece a $i$. Para esta exclusión basta la desigualdad en el segmento concreto. No es necesario suponer convexidad de la red completa.

**Suficiencia en la clase de perfiles.** Si $j\in R(A)$, fijemos $0\le b\le M$ y consideremos $\ell(a)=b+c\max(0,a-a_j)^2$. Es convexa, vale $b$ en cero y en $a_j$. Elegimos $c>0$ para que $\ell(a_i)>M$ en todos los índices anteriores, que tienen factores mayores. Es posible por finitud. Entonces gana $j$. Esto prueba alcanzabilidad para algún perfil, sin afirmar que cada red realice todos esos perfiles.

| Orden de prioridad | Factores que pueden ganar al final bajo la hipótesis |
|---|---|
| 1, 0.5, 2 | 1, 0.5 |
| 1, 0.5, 2, 0.25, 4 | 1, 0.5, 0.25 |
| 0.25, 0.5, 1, 2, 4 | Solo 0.25 |
| 4, 2, 1, 0.5, 0.25 | Todos, según el perfil |

**Consecuencias.** El número de factores por sí solo no determina la libertad de elección final. Si una lista de $m$ factores distintos se permuta uniformemente, el número esperado de índices elegibles es $\sum_{j=1}^m 1/j$, pues cada posición tiene probabilidad $1/j$ de ser el mínimo de las primeras $j$. Es una propiedad combinatoria del orden, no una predicción de tasas aprendidas.

Invertir solamente el desempate final deja fijos el coste óptimo y el prefijo elegido. Cambia el último índice exactamente cuando hay al menos dos mínimos locales en ese prefijo. Si el desempate utiliza también la pérdida final antes del índice, se pierde en general la exclusión por orden. Las garantías de esta sección no autorizan podar por factor en redes sin certificado geométrico.

## 4. Contraejemplo de tres pasos con pérdidas convexas

El teorema terminal no se extiende automáticamente a los pasos interiores. Damos un ejemplo con el momento proyectado global y **una sola coordenada**, verificable con fracciones exactas.

Tomemos $x_0=1$, $v_0=0$, momento $\mu=0.9$, tasas base 1, decaimiento 0, factores $(1,1/2,2)$, sonda $L(x)=x^2$ y gradientes de entrenamiento

$$
g_1(x)=x-1,\qquad g_2(x)=5x/19,\qquad g_3(x)=(x-15)/19.
$$

Son derivadas de cuadráticas convexas. El primer gradiente es cero. Quedan $x_1=1$, $M_1=1$ y $v_1=0$. En el segundo paso $d_2=1/2$ y $x_2=1-a_2/2$. En el tercero, el gradiente negativo y la memoria positiva se oponen. En una dimensión la proyección cancela esa componente anterior, de modo que $d_3=(x_2-15)/10$. Para minimizar $x_3^2$ entre los factores disponibles se usa $a_3=1/2$, que deja $x_3=0.95x_2+0.75$.

| Factor interior | $x_2$ | Mejor $x_3$ | Coste mínimo de la ruta |
|---|---:|---:|---:|
| 1 | 0.5 | 1.225 | 3.500625 |
| 0.5 | 0.75 | 1.4625 | 4.13890625 |
| 2 | 0 | 0.75 | **3** |

En el segundo paso los tres candidatos empatan en máximo acumulado. Solo ×2 deja suficiente margen para absorber el tercer paso sin rebasar 1. Suprimir ×2 en el interior eleva el mínimo a $2+(49/40)^2$. En la última posición sigue siendo descartable. La [prueba racional](../../tests/test_teoria.py) verifica la ruta completa y los dos mínimos.

Una condición suficiente para excluir una acción interior exige más información. Si una alternativa anterior deja un máximo menor o igual y para cada continuación de la candidata existe otra con suma futura de máximos ponderados menor o igual, la alternativa anterior domina también en coste total y desempate. El ejemplo prueba por qué comparar solo las pérdidas inmediatas es insuficiente.

## 5. Cuánto se debilita la cota si se premian las mejoras

Este análisis adicional se refiere a una clase explícita de costes escalares. Con máximo previo $M$ y nueva pérdida $x$, sea $s(M,x)$ el coste de la etapa antes de ponderar. El máximo se sigue actualizando con las pérdidas originales. Supongamos $s(M,M)=M$ y sensibilidad mínima $\alpha\in[0,1]$ por debajo del máximo, es decir,

$$
s(M,x)-s(M,y)\ge\alpha(x-y)\qquad(0\le y\le x\le M).
$$

**Límite.** Una cota universal del coste restante basada solo en el prefijo no puede superar $(1-\alpha)M_kW_{k+1}$ si se permiten futuros arbitrarios no negativos.

**Prueba.** Con $x=M$ e $y=0$ resulta $s(M,0)\le(1-\alpha)M$. Un futuro idénticamente cero conserva el máximo y tiene como mucho ese coste por unidad de peso. Toda cota inferior debe cubrir ese futuro. El límite se alcanza en la clase por

$$
s_\alpha(M,x)=(1-\alpha)\max(M,x)+\alpha x.
$$

En efecto, todo coste futuro unitario es al menos $(1-\alpha)M_k$, con igualdad para el futuro de ceros. Para $\alpha=0$ se recupera el coste estudiado. Con $\alpha=1$ solo queda la cota universal cero para el coste restante. Para un prefijo fijo con $M_kW_{k+1}>0$, el precio mínimo de exigir esa sensibilidad es perder la fracción $\alpha$ de la cota restante original.

El resultado restringe **la fuerza de la cota universal** bajo esas hipótesis. No predice una caída proporcional en la cantidad de ramas podadas, el tiempo o la exactitud. Tampoco cubre un desempate lexicográfico que conserve intacto el coste primario. Es una construcción para delimitar el problema, sin introducir otra versión de entrenamiento.
