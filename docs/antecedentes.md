# Antecedentes y alcance de JM-ProMo A*

[Inicio](../README.md) · [Método](../jm_astar/README.md) · [Teoría](../jm_astar/teoria/README.md) · [Prueba de los contadores](../jm_astar/resnet/regularizacion/barrido/inferencia.md)

**Conclusión de la revisión del 31 de diciembre de 2026, ampliada el 1 de enero de 2027.** La contribución candidata está en la formulación discreta, sus consecuencias matemáticas y la comprobación de sus límites. La prioridad mundial de la combinación sigue abierta. Ni usar A\* durante un entrenamiento ni ajustar tasas en línea basta como afirmación de originalidad.

Se consultaron títulos, resúmenes y pasajes de artículos y prepublicaciones disponibles en arXiv y actas de congresos. Los grupos de búsqueda incluyeron «A-star» y «A*-inspired» junto con entrenamiento y selección de tasas, «tree search» y «branch and bound» con «learning rate schedule», «short-horizon bias», «stochastic line search», «momentum-gradient alignment» y «projection». Se distinguió entre elegir lotes, modificar una dirección, elegir una tasa y planificar una secuencia de tasas. Es una revisión dirigida, sin pretensión de cobertura sistemática ni comprobación de todas las implementaciones.

<a id="antecedente-directo-de-la-búsqueda-de-tasas"></a>

## Selección automática de tasas de aprendizaje

JM-ProMo A\* ensaya pares de tasas sobre un calendario base. Evalúa cada ruta con una misma muestra de entrenamiento y aplica las dos actualizaciones de la ruta ganadora. Los siguientes trabajos permiten comparar **cuándo se elige la tasa, qué señal guía la decisión y cuánto cuesta explorar alternativas**.

| Método | Año | Cómo elige la tasa | Importancia para JM-ProMo A\* |
|---|---|---|---|
| [ALR · Takase, Oyama y Kurihara](https://doi.org/10.1016/j.neunet.2018.01.016) | 2018 | Explora un árbol de tasas por épocas y conserva varias trayectorias mediante búsqueda en haz. | Es el antecedente más directo del árbol de tasas. Los autores ensayan, entre otras opciones, los mismos factores ×0.5, ×1 y ×2. JM descarta rutas por una cota que conserva la decisión local. |
| [AutoLRS · Jin et al.](https://arxiv.org/abs/2105.10762) | 2021 | Usa optimización bayesiana por etapas. Prueba cada tasa durante unos pasos y predice la pérdida de validación al final de la etapa. | Permite comparar el coste de predecir el resultado de ensayos breves con el de evaluar rutas de dos pasos y podarlas por su coste mínimo posible. |
| [AdaLRS · Dong et al.](https://arxiv.org/abs/2506.13274) | 2025 | Ajusta un multiplicador del calendario base según la velocidad de descenso de la pérdida de entrenamiento. Los autores informan de poco cálculo adicional. | Es una referencia para estudiar si JM puede corregir una tasa inicial inadecuada en una sola corrida y cuánto trabajo adicional requiere. |
| [SOLAR · Shang et al.](https://arxiv.org/abs/2609.34681) | 2026, prepublicación | Aprende por refuerzo correcciones acotadas del calendario base para cada grupo de parámetros durante el preentrenamiento de modelos de lenguaje. | Permite contrastar una política que adapta cada grupo con la elección de un único par de factores para toda la red en JM. |

**[Comparación formal con ALR](takase.md)** · Tasas, criterio de selección, poda, resultados publicados y diseño del experimento pendiente.

La tabla compara diseños. Para comparar rendimiento habría que entrenar bajo las mismas condiciones y contabilizar tanto el ajuste previo como los ensayos descartados. En JM, el porcentaje de rutas evitadas se mide frente a enumerar el árbol completo. El tiempo adicional de entrenamiento se mide frente a [JM sin búsqueda](../jm_astar/resnet/regularizacion/controles/README.md).

## Antecedentes de la poda

En [ParamILS (2009)](https://doi.org/10.1613/jair.2861), Hutter et al. presentan una variante de *adaptive capping* que conserva la trayectoria de búsqueda de BasicILS. Al evaluar una configuración en varias instancias, los tiempos ya acumulados dan una cota inferior del coste medio final. Si esa cota supera el valor de referencia, se puede interrumpir la evaluación. El artículo estudia, entre otros casos, solucionadores SAT y CPLEX. [Texto completo, sección 4.1](https://arxiv.org/pdf/1401.3492).

En JM, la cota procede de la forma del objetivo. Tras observar la primera pérdida $L_1$, toda continuación satisface $J=L_1+\max(L_1,L_2)\geq 2L_1$. El [buscador](../jm_astar/plan.py) incorpora también el orden de desempate para decidir si puede descartar una rama. Así conserva la elección que produciría enumerar las nueve rutas desde el mismo estado. Esa garantía se limita a la decisión local y deja abierta la cuestión de la calidad final del entrenamiento.

[BPGrad · Wu, Zhang y Wang (2021)](https://arxiv.org/abs/2104.01730) aplica una aproximación de ramificación y poda al espacio de parámetros de la red. Estima regiones factibles bajo un supuesto de continuidad de Lipschitz y adapta el tamaño de paso. En JM, las ramas representan secuencias discretas de tasas.

## Búsqueda y elección del paso

| Antecedente | Qué se solapa y qué comparar |
|---|---|
| [Hart, Nilsson y Raphael, 1968](https://doi.org/10.1109/TSSC.1968.300136) | A\* ya ordena estados por coste acumulado y una estimación del coste restante. En JM se aplica a prefijos de tasas y se dispone de una cota específica del objetivo. La implementación de dos niveles es también interpretable como ramificación y poda por mejor cota. |
| [Dechter y Pearl, 1985](https://doi.org/10.1145/3828.3830) | Estudian estrategias de búsqueda que puntúan cada camino usando información de toda su trayectoria. En JM, el máximo acumulado de las pérdidas forma parte del coste del camino. |
| [Corrêa, Pereira y Ritt, 2018](https://www.ijcai.org/Proceedings/2018/655) | El desempate en A\* influye en qué nodos se expanden. En JM el orden de factores también decide qué pesos se conservan cuando varios pares tienen el mismo coste. |
| [Shehu, Stastoli y Cela, 2026, prepublicación](https://arxiv.org/abs/2607.15745) | El trabajo puntúa lotes para decidir en qué orden entrenar una CNN. Es un antecedente directo del uso de ideas de A\* durante el entrenamiento. En JM se fijan los lotes y se eligen multiplicadores de tasa en un árbol de estados con pesos y momento. |
| [Vaswani et al., 2019](https://arxiv.org/abs/1905.09997) y [Galli, Rauhut y Schmidt, 2023](https://arxiv.org/abs/2306.12747) | Las búsquedas lineales estocásticas ensayan tamaños de paso. Hay reglas no monótonas que aceptan aumentos. JM compara secuencias, recalcula el segundo gradiente y usa una sonda común por decisión. La mera presencia de aumentos de pérdida no constituye una novedad. |
| [Yehudai et al.](https://arxiv.org/abs/2311.13877) y [Hao et al.](https://arxiv.org/abs/2106.11548) | Selección local del paso y ajuste conjunto de tasa y momento mediante aproximación cuadrática. En JM la tasa se elige entre acciones discretas que generan trayectorias distintas. |
| [Altschuler y Parrilo](https://arxiv.org/abs/2309.07879) | La selección de secuencias de tasas ya se estudia como problema de descenso en varios pasos. Sus resultados para funciones fuertemente convexas no se trasladan directamente al entrenamiento estocástico de ResNet-18. |

## Horizonte y planificación

| Antecedente | Relación con el experimento |
|---|---|
| [Maclaurin, Duvenaud y Adams, 2015](https://arxiv.org/abs/1502.03492) y [Baydin et al.](https://arxiv.org/abs/1703.04782) | Ajustan hiperparámetros por diferenciación del entrenamiento o por hipergradientes en línea. JM evalúa directamente los costes de los candidatos y usa cotas para ahorrar evaluaciones. |
| [Wu et al., 2018](https://arxiv.org/abs/1803.02021) | Analizan el sesgo hacia pasos pequeños al usar horizontes cortos en metaoptimización. Es una explicación candidata. En JM el máximo acumulado y los desempates ya inducen preferencias propias. No se puede identificar la causa del rendimiento final por las frecuencias de ×0.5. |
| [Zhang et al., 2019, Lookahead](https://arxiv.org/abs/1907.08610) | Lookahead combina dos secuencias de pesos a distintas velocidades. JM evalúa trayectorias alternativas y conserva un único estado ganador. |
| [Jaderberg et al., 2017](https://arxiv.org/abs/1711.09846) y [Naganuma et al., 2026, prepublicación](https://arxiv.org/abs/2603.10301) | Se estudian calendarios mediante poblaciones o búsqueda de formas parametrizadas. En JM el calendario base se modifica de forma local en pares de actualizaciones. |

## Calibración inicial y sensibilidad a la tasa

En la prueba de rango de tasas (*LR Range Test*), [Smith (2017)](https://arxiv.org/abs/1506.01186) aumenta la tasa linealmente durante unas pocas épocas para estimar un intervalo útil. [Prodigy · Mishchenko y Defazio (2024)](https://proceedings.mlr.press/v235/mishchenko24a.html) estima la distancia a la solución para adaptar la escala del paso. Ambos ofrecen referencias para estudiar cuánto ajuste manual necesita un método.

[Kasimbeg et al. (2025)](https://arxiv.org/abs/2505.24005) muestran en AlgoPerf que calibrar los demás hiperparámetros cambia el rendimiento de los métodos que prescinden del ajuste explícito de la tasa. [Henheik, Eimer y Lindauer (2025)](https://arxiv.org/abs/2507.01724) observan que el rendimiento de las estrategias de control de tasa varía entre tareas. Para JM conviene informar por separado de los resultados con tasas iniciales bajas, bien ajustadas y altas.

**Hipótesis pendiente de evaluación.** Una posible extensión de JM acumularía los factores elegidos al inicio del entrenamiento y después mantendría fijo el multiplicador del calendario. Para distinguir el efecto de recordar la tasa del efecto de anticipar, habría que comparar esa extensión con un selector de un paso que use la misma memoria, sonda, frecuencia y duración de calibración. El método actual vuelve al calendario base después de cada par.

## Dirección, regularización y controles

| Antecedente | Relación con el experimento |
|---|---|
| [Sutskever et al., 2013](https://proceedings.mlr.press/v28/sutskever13.html) | El momento de Nesterov en redes profundas tiene antecedentes propios. JM usa una dirección derivada de él. |
| [Yu et al., 2020, PCGrad](https://arxiv.org/abs/2001.06782) | Proyectar un vector para quitar conflicto con otro tiene antecedentes en aprendizaje multitarea. JM usa el gradiente actual y la memoria anterior en una misma tarea y conserva la memoria sin proyectar. |
| [Liang et al., Cautious Optimizers](https://arxiv.org/abs/2411.16085) y [MGUP, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/1d769a56c0fd47b03cfa491bdc3be9ba-Paper-Conference.pdf) | Filtrar o modular actualizaciones según alineación con el gradiente es una familia previa de ideas. JM aplica una proyección global cuando el producto interno es negativo. Conviene distinguirla de las máscaras o selecciones por coordenada. |
| [Loshchilov y Hutter, AdamW](https://arxiv.org/abs/1711.05101) | Diferencian L2 y decaimiento desacoplado en métodos adaptativos. Un mismo coeficiente nominal tampoco produce la misma retención si se cambia el calendario de tasas. |
| [Choi et al.](https://arxiv.org/abs/1910.05446) y [Nado et al.](https://arxiv.org/abs/2102.06356) | El espacio de ajuste y la calidad de las referencias pueden cambiar el orden observado. Conviene comunicar el presupuesto, los extremos elegidos y los resultados de todas las corridas previstas. |

## Qué queda defendible

1. **Exactitud local de la poda.** La suma de máximos acumulados permite una cota de prefijo para horizontes finitos. La garantía es relativa al árbol, la sonda y el orden de desempate. [Demostraciones y contraejemplos](../jm_astar/teoria/demostraciones.md).
2. **Información que conserva la ejecución.** Para el algoritmo secuencial de dos niveles, el número de ramas, las rutas evaluadas y el segundo índice pueden revelar si aumentó la pérdida de la sonda. Es una propiedad de esa implementación. [Condiciones y verificación](../jm_astar/resnet/regularizacion/barrido/inferencia.md).
3. **Resultados negativos y límites.** A igualdad de ajustes la activación de A\* no aporta una ventaja consistente en las pruebas del repositorio. Para aislar la anticipación, la comparación más directa sería contra un selector inmediato con las mismas acciones y sonda. La comparación con JM sin búsqueda mide la intervención conjunta. Los [estudios del mecanismo](../jm_astar/revision/README.md) y [controles en GPU](../jm_astar/resnet/regularizacion/controles/README.md) delimitan lo observado.

La revisión no identificó entre estas fuentes un método que coincidiera a la vez en objetivo, estado, orden de poda y lectura de los contadores. La ausencia de coincidencias en esta muestra no acredita prioridad, y la relación entre la cota y la ramificación y poda clásica debe exponerse explícitamente.
