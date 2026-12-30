# ¿Qué información necesita una regla que decide cuándo buscar?

La decisión de **cuándo abrir el árbol** es distinta de la decisión de **qué rama podar dentro de él**. La segunda tiene una [cota exacta](../README.md). La primera es una predicción. Esta nota deriva una forma de medir su valor. Se aplica teoría elemental de decisión al experimento. La prioridad científica del resultado queda abierta.

## Intervención y presupuesto

Se conserva el mismo optimizador. Al iniciar el entrenamiento se abre una búsqueda. Para cada bloque posterior de 40 actualizaciones, sean $g$ el gradiente del primer lote y $v$ el momento acumulado antes de actualizarlo. Se usa la señal binaria

$$
C=\mathbf{1}\{g^\top v<0\}.
$$

Si $C=1$, se busca al comienzo del bloque. Si $C=0$, se espera 20 pasos. En ambos casos se gastan exactamente una búsqueda y 40 actualizaciones por bloque completo. Se conserva la poda dentro del árbol. En 240 pasos hay seis búsquedas, frente a doce con el calendario original. El ahorro del 50 % se deduce del diseño. Tiempo, gradientes extra y calidad de la solución se miden aparte.

## Dos futuros desde el mismo punto

Se copian parámetros y momento al iniciar cada bloque, excluido el primero. Se ejecutan ambas alternativas manteniendo los mismos lotes, sondas disponibles y calendario. Cada alternativa emplea la sonda de su posición. Al terminar 40 pasos medimos la pérdida de validación $L_P$ si se buscó pronto y $L_T$ si se esperó. Definimos

$$
B=L_T-L_P.
$$

Un valor positivo favorece buscar pronto. Para una regla que busca pronto con probabilidad $q$, la reducción esperada de pérdida frente a decidir con una moneda justa es

$$
G(q)=\frac{L_P+L_T}{2} - [q L_P+(1-q)L_T]
=(q-\tfrac12)B.
$$

Así, el [diagnóstico fijado de antemano](protocolo.md) es la media de $(C-1/2)B$. Se compara con el valor esperado de la moneda en **los mismos estados**. El control de entrenamiento «Azar» genera sus propios estados, por lo que responde a una pregunta diferente. El entrenamiento nunca observa ambas pérdidas.

## Cuánto puede aportar el signo por sí solo

Este análisis adicional se formuló después de registrar el protocolo. En la colección de estados observados, usemos una barra para la media y $p_c$ para la fracción de estados con $C=c$. Las mejores reducciones medias posibles con tres niveles de información son

$$
G_{\rm constante}=\tfrac12|\bar B|,\qquad
G_{\rm signo}=\tfrac12\sum_{c=0}^1 p_c\,|\bar B_c|,\qquad
G_{\rm oráculo}=\tfrac12\overline{|B|}.
$$

**Demostración.** Si la política solo distingue grupos de estados, el aporte medio del grupo $c$ es $p_c(q_c-1/2)\bar B_c$. Como es lineal en $q_c$, basta elegir 1 si la media del grupo es positiva y 0 si es negativa. Con un grupo obtenemos la primera expresión, con dos la segunda y con un grupo por estado la tercera. Por la desigualdad triangular se cumple

$$
\overline{G(C)}\le G_{\rm signo}\le G_{\rm oráculo},
\qquad G_{\rm constante}\le G_{\rm signo}.
$$

**Consecuencia comprobable.** Si ambos grupos tienen observaciones, usar solo el signo puede mejorar estrictamente a la mejor decisión constante en estos estados si y solo si las dos medias condicionadas tienen signos opuestos. Para la regla concreta de buscar ante conflicto, se requiere además que $\bar B_1>0>\bar B_0$. Si una media es cero existe empate con una política constante. En la tabla se omite cualquier grupo vacío al calcular la suma.

Los tres máximos son retrospectivos. Se elige la mejor opción sobre los mismos estados donde se evalúa. No estiman directamente el rendimiento de una política aprendida en datos nuevos ni de una trayectoria completa que cambiaría los estados visitados. La diferencia entre el oráculo y la regla observada coincide con la suma de $|B|$ en sus errores dividida por el número total de bloques. Un acierto de valor ínfimo puede pesar mucho menos que un error grave.

## ¿Se aprovecha el estado o solo cambia la frecuencia?

Como diagnóstico exploratorio, agrupamos por tarea, pliegue y posición del bloque. Sea $p$ la proporción de búsquedas tempranas en las diez semillas del grupo. Si se permutaran las diez decisiones entre semillas, cada estado recibiría una decisión temprana con probabilidad $p$. Por linealidad, sin simular permutaciones,

$$
(C-\tfrac12)B = (C-p)B+(p-\tfrac12)B.
$$

La media del primer término mide la ventaja frente a repartir las mismas decisiones al azar dentro del grupo. La del segundo aísla el efecto de la frecuencia por posición frente a la moneda justa. La comparación es local y descriptiva. Se comprueba la identidad en los [datos](datos/diagnostico.csv).

## Antecedentes y alcance

- [Hindsight-Guided Momentum](https://arxiv.org/abs/2506.22479) emplea la alineación del momento y el gradiente para modular tasas. Aquí el signo decide en qué momento gastar una búsqueda doble.
- [Momentum en búsquedas de línea estocásticas](https://doi.org/10.1007/s10589-026-00776-2) estudia cómo combinar la dirección de momento con elecciones adaptativas de paso.
- [Sesgo de horizonte corto](https://arxiv.org/abs/1803.02021) motiva distinguir entre minimizar la pérdida local y generalizar al final del entrenamiento.
- [AlgoPerf](https://arxiv.org/abs/2306.07179) y su [evaluación de algoritmos con ajustes compartidos](https://arxiv.org/abs/2610.13036) motivan medir el coste junto con los pasos y el ajuste de hiperparámetros. Este experimento usa CPU por hilo y presupuesto fijo. Queda por medir tiempo de pared hasta una calidad objetivo en hardware dedicado.

La hipótesis específica combina una cuota fija de búsquedas A\*, un disparador basado en conflicto y una comprobación de utilidad desde estados idénticos. Los antecedentes no bastan para afirmar novedad mundial.
