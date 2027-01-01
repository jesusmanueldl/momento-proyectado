# Comparación de JM-ProMo A\* con Takase, Oyama y Kurihara (2018)

[Inicio](../README.md) · [Antecedentes](antecedentes.md) · [Buscador de JM](../jm_astar/plan.py) · [Demostraciones](../jm_astar/teoria/demostraciones.md)

T. Takase, S. Oyama y M. Kurihara (2018). *Effective neural network training with adaptive learning rate based on training loss*. Neural Networks, **101**, 68–78. [DOI](https://doi.org/10.1016/j.neunet.2018.01.016) · [Texto completo en el repositorio de la Universidad de Hokkaido](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/77798/NEUNET_takase.pdf). En adelante, ALR.

**Alcance.** Esta comparación examina el diseño de los métodos. Falta entrenar ALR y JM-ProMo A\* en las mismas condiciones. Los datos de ALR se cotejaron con el manuscrito de Hokkaido, en particular con las secciones 3, 4 y 6, el algoritmo 1 y las tablas 4 y 6. Los enlaces a páginas específicas siguen la numeración del visor del PDF.

## 1. Conclusión

**ALR es un antecedente directo de la búsqueda de tasas de aprendizaje en un árbol durante el entrenamiento.** Esa idea y los tres multiplicadores ya aparecen en Takase et al. JM-ProMo A\* cambia la escala de la búsqueda, el modo de aplicar cada tasa y el criterio para comparar rutas. Su poda conserva la decisión de la enumeración exhaustiva dentro del árbol definido, incluidos los desempates.

## 2. Marco común

Ambos métodos ramifican el entrenamiento desde unos pesos conocidos y evalúan los resultados con datos de entrenamiento. En los experimentos principales de ALR y en el buscador de dos pasos de JM, el conjunto de factores es el mismo, $A=\{0.5,1,2\}$.

### ALR conserva varias trayectorias entre épocas

Cada arista entrena una época completa. La tasa de cada hijo se obtiene a partir de la tasa de su padre.

$$
\eta_{t+1} = a_t\,\eta_t,\qquad a_t\in A.
$$

Tras evaluar los hijos, la búsqueda en haz conserva hasta $M$ pares de pesos y tasa con menor pérdida de entrenamiento. Una trayectoria que hoy ocupa el segundo lugar puede producir el mejor estado en la época siguiente. Véanse las [secciones 3.1–3.4](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/77798/NEUNET_takase.pdf#page=5) y el [algoritmo 1](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/77798/NEUNET_takase.pdf#page=8).

### JM-ProMo A\* decide dos actualizaciones y vuelve al calendario

Cada factor multiplica la tasa programada para su propio paso.

$$
\eta'_t = a_t\,\eta_t^{\mathrm{base}},\qquad a_t\in A.
$$

**Ejemplo.** Si la tasa de partida es 0.10 y se elige dos veces la mitad, ALR usa 0.05 y luego 0.025. Si el calendario de JM marca 0.10 en ambos pasos, JM usa 0.05 y luego 0.05.

Cada 20 actualizaciones, si quedan dos lotes disponibles, JM compara nueve pares. Para cada primera rama que sigue en juego, recalcula el segundo gradiente desde los pesos provisionales. Mide ambas pérdidas con una misma sonda de 24 ejemplos de entrenamiento, separada de los dos lotes en los [ensayos descritos](../jm_astar/resnet/README.md).

$$
(a^\star,b^\star)\in\underset{(a,b)\in A^2}{\arg\min}\ J(a,b),
\qquad J(a,b)=L_1(a)+\max\{L_1(a),L_2(a,b)\}.
$$

El [buscador](../jm_astar/plan.py) minimiza la clave $(J,L_1,i,j)$, donde $i$ y $j$ son los índices de los factores en el orden $(1,0.5,2)$, empezando por cero. Se conservan los pesos y el momento tras **los dos pasos** de la ruta ganadora.

### Por qué la poda conserva la decisión

Como $\max\{L_1,L_2\}\ge L_1$, toda continuación de la primera acción $a$ cumple

$$
J(a,b)\ge 2L_1(a).
$$

Si la clave inferior $(2L_1,L_1,i,0)$ ya iguala o supera la mejor clave completa en orden lexicográfico, se omite la rama antes de calcular su segundo gradiente. En una rama abierta también pueden omitirse continuaciones usando el índice $j$ correspondiente. Al comparar las claves completas se preserva el desempate.

La [garantía de exactitud](../jm_astar/teoria/demostraciones.md) se refiere a la ruta elegida con esa sonda y ese coste. Si $L_2\le L_1$, cualquier mejora adicional de $L_2$ deja $J$ en $2L_1$. Por eso la ruta ganadora puede diferir de la que minimiza la pérdida final. Tampoco hay garantía de maximizar la exactitud de prueba.

## 3. Comparación punto por punto

| Aspecto | ALR (2018) | JM-ProMo A\* |
|---|---|---|
| Qué se elige | Un factor de la tasa por rama | Un par de factores de tasa |
| Factores | ×2, ×1 y ×0.5 en el experimento principal | ×1, ×0.5 y ×2 en orden de desempate |
| Frecuencia | Cada época | Cada 20 pasos, si quedan dos lotes |
| Unidad de una arista | Una época | Una actualización |
| Efecto de la elección | La tasa se hereda y se multiplica en cada nivel | Dos ajustes locales sobre el calendario base |
| Criterio | Pérdida de entrenamiento por estado | $L_1+\max(L_1,L_2)$ en una sonda común de 24 ejemplos |
| Estados que continúan | Hasta $M$ por época | Un único estado ganador tras los dos pasos |
| Búsqueda | Haz de ancho limitado, sin garantía general de óptimo | Exacta para el criterio y los desempates del árbol de nueve rutas |
| Descarte | Tras entrenar y ordenar los hijos del nivel | Una cota puede evitar el segundo gradiente o evaluaciones de continuaciones |
| Optimizador base | SGD | Nesterov con proyección del momento |
| Estado que se ramifica | Pesos y tasa | Pesos y momento, con tasas base dadas por el calendario |
| Coste comunicado | Con tres ramas y ancho 20, los autores estiman unas 60 veces el número de modelos entrenados por época frente al método convencional | En ResNet-18, +2.63 % de tiempo por época y de 1,670 a 2,056 MiB de memoria pico frente a JM sin búsqueda |

**Los costes tienen unidades y referencias distintas.** La [estimación de ALR](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/77798/NEUNET_takase.pdf#page=7) cuenta modelos. Las [mediciones de JM](../README.md) corresponden a tiempo y memoria en GPU. Cambian la tarea, el equipo y el protocolo. Estas cifras no permiten calcular una aceleración de JM frente a ALR.

## 4. Qué se puede afirmar

### Ideas que ya aparecen en ALR

- Explorar tasas en un árbol durante el entrenamiento.
- Ensayar la mitad, la misma tasa y el doble.
- Elegir estados según una pérdida de entrenamiento.
- Reutilizar los pesos calculados de las ramas retenidas.

### Diferencias documentadas respecto a ALR

- El coste de JM admite una [cota de prefijo para horizontes finitos](../jm_astar/teoria/demostraciones.md). La ramificación y poda y A\* son técnicas clásicas.
- La búsqueda actúa sobre actualizaciones individuales y conserva el calendario base.
- La dirección incorpora la proyección del momento. Cada rama mantiene la memoria necesaria para continuar desde su propio estado.
- En la implementación secuencial de JM, los [contadores de poda](../jm_astar/resnet/regularizacion/barrido/inferencia.md) permiten deducir si subió la pérdida de la sonda entre ambos pasos bajo las condiciones documentadas.
- El [control sin búsqueda](../jm_astar/resnet/regularizacion/adamw/README.md) mide el efecto conjunto de activar el mecanismo de JM. La diferencia media fue de −0.020 puntos porcentuales de exactitud en tres semillas.

Estas diferencias delimitan la comparación con ALR. Para establecer prioridad científica habría que contrastarlas con el resto de la literatura.

## 5. Resultados de cada trabajo

**ALR.** En MNIST con un perceptrón multicapa, la [tabla 4](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/77798/NEUNET_takase.pdf#page=13) informa, con tasa inicial 1.0, un **1.43 % de error para ALR y 1.53 % para SGD**. Son promedios del mejor error de prueba de cada ensayo. La [tabla 6](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/77798/NEUNET_takase.pdf#page=21) presenta menores pérdidas de prueba para ALR en Car, Wine y Letter entre los ajustes evaluados. En la [sección 4.5](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/77798/NEUNET_takase.pdf#page=15), los autores indican que el entrenamiento con una CNN en CIFAR-10 también falló, sin publicar una cifra de ese ensayo.

**JM-ProMo A\*.** En [ResNet-18 con CIFAR-10](../jm_astar/resnet/regularizacion/adamw/README.md), tras 30 épocas y con tres semillas, la exactitud media de prueba fue **92.203 % con búsqueda y 92.223 % sin ella**. Las diferencias por semilla fueron +0.09, −0.36 y +0.21 puntos porcentuales. El tiempo medio pasó de 42.34 a 43.45 segundos por época.

Los dos ensayos de CIFAR-10 difieren en arquitectura, escala de búsqueda y criterio. La mención de CIFAR-10 en ALR no constituye una referencia numérica para clasificar ambos métodos. Una adaptación local de la búsqueda en haz sobre estados de JM tampoco reproduce el entrenamiento de ALR por épocas.

## 6. Experimento pendiente

Comparar cinco condiciones con el mismo modelo, datos, particiones, semillas y presupuesto de tiempo.

1. **JM sin búsqueda**, con el calendario base.
2. **JM-ProMo A\***, con búsqueda de dos actualizaciones.
3. **Selector inmediato**, con una decisión por menor pérdida inmediata en cada una de las dos actualizaciones, los mismos factores, lotes, sonda, frecuencia de intervención y calendario de JM. Cada factor se aplica solo a su paso.
4. **ALR reducido**, con $M=1$, tasa acumulativa y decisión por época.
5. **ALR con haz**, con $M>1$ fijado de antemano si el presupuesto lo permite.

El contraste 2 frente a 1 mide el efecto conjunto de buscar. El 2 frente a 3 estudia el valor de anticipar frente a decidir paso a paso. El 2 frente a 4 y 5 compara métodos completos, con diferencias adicionales en dirección y calendario.

Antes de ejecutar se fijarán la métrica principal, las semillas, el ancho del haz, el presupuesto de ajuste y el cómputo del tiempo de todas las ramas. Conviene informar también las actualizaciones efectivas, las evaluaciones de pérdida, el pico de memoria y la variabilidad por semilla.

## 7. Texto propuesto para el artículo

> Takase et al. (2018) ajustan la tasa de aprendizaje mediante una búsqueda en árbol con factores multiplicativos. Entrenan cada rama durante una época y conservan en un haz los estados con menor pérdida de entrenamiento. Estudiamos decisiones de dos actualizaciones sobre un calendario fijo, evaluadas en una muestra común de entrenamiento. Para este objetivo derivamos una cota que permite podar sin alterar la ruta elegida por enumeración exhaustiva. En nuestros experimentos, activar la búsqueda no produjo una mejora consistente de la exactitud final frente al mismo optimizador sin búsqueda.
