# JM-ProMo A* · ¿Cuándo vale la pena buscar?

[Inicio](../../README.md) · [Protocolo anterior al entrenamiento](https://github.com/jesusmanueldl/momento-proyectado/commit/6340588d4c540813b3778cda5b8503fa264e5795) · [Análisis matemático](metodo.md) · [Reproducción](reproduccion.md) · [Datos](datos)

**Decisión.** Conservar el calendario actual de JM-ProMo A\*, una búsqueda cada 20 pasos. El candidato por conflicto pasó el filtro principal frente a AdamW en la primera medición. Faltó superar de forma consistente a la activación aleatoria y al calendario actual. Los controles de este estudio sirven para evaluar una sola modificación del optimizador.

## Pregunta y diseño

¿Se puede reducir el número de búsquedas a la mitad eligiendo cuándo vale la pena anticipar dos actualizaciones? El primer bloque de 40 pasos comienza con una búsqueda. En los siguientes, si el gradiente tiene producto escalar negativo con el momento anterior, se busca al inicio. Si no, se espera 20 pasos. Los dos lotes que determinan cada par, su sonda, la dirección y la poda siguen las [reglas originales](../README.md).

Se evaluaron una MLP de 50,890 parámetros sobre [MNIST 5k](https://rasbt.github.io/mlxtend/user_guide/data/mnist_data/) y una CNN de 810 en Digits. MNIST 5k aporta 500 imágenes por clase y las 5,000 filas de píxeles son distintas. Las particiones son propias y estratificadas. Cada pliegue de MNIST contiene 3,000 imágenes de entrenamiento, 1,000 de validación y 1,000 de prueba. Es un subconjunto pequeño y no corresponde al banco de prueba oficial de MNIST.

Para cada método, tarea, pliegue y presupuesto se seleccionó una de siete tasas en validación con dos semillas. La evaluación usa otras diez semillas. En total son **1,680 entrenamientos de ajuste y 1,200 de prueba**. Se añadieron 600 evaluaciones de sensibilidad en serie con las tasas congeladas. La auditoría repite las 600 evaluaciones a 240 pasos y simula 500 pares de bloques. Esas comprobaciones no se cuentan como evidencia independiente.

## Resultados del protocolo original frente a AdamW

La tabla siguiente conserva los contrastes previstos. La [revisión a pasos fijos](../revision/README.md) añade Nesterov en la tabla de controles. La [comparación complementaria](../comparacion/README.md) incluye una medición de CPU con Nesterov y con tasas reajustadas para todos los métodos.

El [filtro previo](protocolo.md) exige al menos +0.20 puntos porcentuales (pp) de exactitud, cuatro de cinco pliegues ganados y pérdida media igual o menor. Es una regla descriptiva. La diferencia se calcula antes del redondeo y la pérdida es entropía cruzada.

| Red y presupuesto | AdamW | Conflicto | Δ pp | Pliegues | Δ pérdida | Pasa |
|---|---:|---:|---:|---:|---:|---|
| MNIST 5k · 200 ms, 5 procesos | 84.968 % | 86.958 % | +1.990 | 5/5 | -0.05927 | Sí |
| MNIST 5k · 200 ms, serie | 90.446 % | 91.230 % | +0.784 | 4/5 | -0.02413 | Sí |
| MNIST 5k · 240 pasos | 91.910 % | 92.486 % | +0.576 | 5/5 | -0.01868 | Sí |
| Digits · 160 ms, 5 procesos | 95.687 % | 96.105 % | +0.418 | 4/5 | -0.01650 | Sí |
| Digits · 160 ms, serie | 97.524 % | 97.201 % | -0.323 | 0/5 | +0.00596 | No |
| Digits · 240 pasos | 97.551 % | 97.702 % | +0.150 | 3/5 | -0.00395 | No |

## ¿Qué parte explica la diferencia?

| Tarea a 240 pasos | AdamW | Nesterov | A\* periódico | A\* aleatorio | A\* por conflicto | Dos decisiones inmediatas | Sin búsqueda |
|---|---:|---:|---:|---:|---:|---:|---:|
| MNIST 5k | 91.910 % | 92.540 % | 92.494 % | 92.482 % | 92.486 % | 92.544 % | **92.626 %** |
| Digits | 97.551 % | 97.702 % | 97.685 % | 97.702 % | 97.702 % | **97.790 %** | 97.668 % |

El control aleatorio también busca una vez por bloque. Salvo el bloque inicial, lanza una moneda justa para elegir la posición. El control de dos decisiones usa la señal de conflicto, pero elige primero una tasa por pérdida inmediata y luego la otra tras observar el siguiente gradiente. El control sin búsqueda mantiene la misma fórmula de momento proyectado con su calendario coseno. Estos contrastes evalúan el resultado final de métodos ajustados por separado.

En MNIST a 240 pasos, **los cinco métodos con momento proyectado eligieron la misma tasa base de 0.3 en los cinco pliegues**. La diferencia entre conflicto y azar fue de +0.004 pp y la diferencia frente a la búsqueda periódica fue de −0.008 pp. Al quitar la búsqueda, la exactitud subió 0.140 pp y la pérdida apenas cambió (0.269271 con conflicto, 0.269323 sin búsqueda). Por tanto, atribuir la ventaja frente a AdamW al planificador sería prematuro. El control Nesterov, añadido después, quita la proyección del método sin búsqueda. La tasa coincidió en los cinco pliegues de cada tarea. Proyectar sin buscar cambió la exactitud en +0.086 puntos en MNIST y −0.033 en Digits frente a Nesterov. Ninguna diferencia alcanza el umbral descriptivo.

La regla redujo de 12 a 6 las búsquedas a 240 pasos por construcción. Las evaluaciones medias de la sonda bajaron de 63.06 a 31.34 en MNIST y de 64.20 a 31.68 en Digits. En MNIST fueron necesarios 0.64 gradientes adicionales en promedio frente a 1.16 con búsqueda periódica. Estos conteos excluyen la auditoría. El ahorro de búsquedas no se traduce directamente en el mismo porcentaje de tiempo.

![Diferencias por tarea y presupuesto frente a los cinco controles](datos/comparacion.png)

## Sensibilidad a la duración y al entorno

La medición principal usó cinco procesos independientes, cada uno con un hilo de BLAS. Los 200 ms por hilo en MNIST dieron en promedio 47.86 pasos al candidato frente a 38.76 de AdamW, con tiempos efectivos de 205.75 y 206.91 ms. Hubo entre 16 y 102 pasos para el candidato. **En 24 de 50 entrenamientos el candidato no llegó a tomar una decisión adaptativa** y en 26 terminó con una sola búsqueda. El margen de +1.990 pp describe el entrenamiento completo con esas condiciones.

Frente a los dos controles cruciales, la regla ganó solo 3/5 pliegues en cada caso con +0.582 pp frente al azar y +0.306 pp frente al calendario original. El mismo momento proyectado sin búsqueda obtuvo 87.158 % frente a 86.958 % del candidato. En Digits bajo reloj la diferencia de +1.059 pp frente al calendario periódico incluye un pliegue de +5.153 pp. Los [extremos por pliegue](datos/contrastes.csv) muestran la heterogeneidad.

En el control posterior en serie se repitieron las 600 evaluaciones bajo reloj en un único proceso, conservando las semillas y tasas del ajuste previo. En MNIST, la ventaja sobre AdamW bajó de +1.990 a +0.784 pp. La regla completó 148.10 pasos frente a 121.50 de AdamW. En Digits, la diferencia pasó de +0.418 a −0.323 pp. La regla completó 188.06 pasos frente a 201.66 de AdamW y perdió los cinco pliegues. El entorno influye en las comparaciones de tiempo. Las tasas originales no se reajustaron para el control en serie.

## Qué predice realmente el conflicto

La auditoría reprodujo las métricas y contadores de las 600 evaluaciones a 240 pasos. Además, tomó los 100 entrenamientos del candidato y guardó sus estados en los pasos 40, 80, 120, 160 y 200. Desde cada estado simuló los dos calendarios para los siguientes 40 pasos con los mismos lotes. Los pesos y el momento de la rama aplicada coincidieron con la trayectoria original dentro de las tolerancias [documentadas](reproduccion.md).

Definimos $B$ como la pérdida de validación si se espera menos la pérdida si se busca de inmediato. Por tanto, $B>0$ favorece buscar pronto y $B<0$ favorece esperar. Los números de la tabla están en millonésimas de entropía cruzada para mostrar magnitudes pequeñas.

| Tarea | Sin conflicto · n | Media de B | Con conflicto · n | Media de B | Aciertos / empates / errores |
|---|---:|---:|---:|---:|---:|
| MNIST 5k | 75 | −117.36 | 175 | −9.60 | 130 / 1 / 119 |
| Digits | 92 | −204.89 | 158 | −481.51 | 125 / 1 / 124 |

**Las cuatro medias favorecieron esperar.** En estos estados, una política que solo observe el signo de $g^\top v$ no puede mejorar la pérdida local media de la mejor decisión constante. La [demostración](metodo.md) incluye el caso de una política aleatoria. El resultado se refiere a una decisión aislada desde los estados visitados por la regla. Si siempre esperásemos durante todo el entrenamiento, cambiarían los estados futuros.

Al [retirar un pliegue cada vez](datos/omisiones.csv), las dos medias siguieron siendo negativas en las cinco omisiones de Digits y en tres de cinco de MNIST. En las otras dos de MNIST el signo sí apuntó en la dirección esperada. La conclusión es sensible a la composición de la muestra de MNIST.

| Reducción media de pérdida local, en millonésimas | MNIST 5k | Digits |
|---|---:|---:|
| Regla frente a moneda justa | +14.24 | −114.46 |
| Mejor decisión fija frente a moneda justa, retrospectiva | +20.97 | +189.86 |
| Mejor regla dependiente solo del signo frente a moneda justa, retrospectiva | +20.97 | +189.86 |
| Elegir sabiendo ambos futuros frente a moneda justa, límite retrospectivo | +539.23 | +833.36 |
| Regla frente a permutar las decisiones en la misma posición | +15.12 | +20.72 |

La primera comparación local se fijó de antemano. Las cotas retrospectivas, el control de frecuencia y las omisiones se añadieron como diagnósticos exploratorios. Una política que conociera los dos futuros aprovecharía variación entre bloques que el signo apenas captura. Esta referencia es inaccesible en entrenamiento. Los efectos son pequeños y las observaciones están agrupadas por trayectoria.

![Reducción de pérdida de validación por pliegue frente a dos controles](datos/bloques.png)

## Decisión y siguiente prueba

1. **Conservar una sola implementación de uso.** La activación experimental queda en este directorio. La clase pública de PyTorch y la [poda exacta](../plan.py) no cambiaron.
2. **Separar frecuencia y anticipación.** El siguiente contraste útil es elegir una posición fija diferida frente a una elegida por señal, dentro de un bloque completo y con tasa idéntica. En ambas posiciones se debe comparar anticipar con A\* frente a dos decisiones inmediatas y al mismo momento sin búsqueda. Mantener un conjunto de datos nuevo para comprobación final.
3. **Medir tiempo hasta una calidad acordada.** Reservar presupuesto suficiente para observar varios bloques, con mediciones repetidas, calentamiento y hardware estable. Comparar también AdamW en una implementación optimizada. La evaluación actual solo cubre NumPy en CPU.

Los precedentes, el argumento de decisión y sus límites se detallan en la [nota matemática](metodo.md). Los datos de este repositorio aportan una observación empírica reproducible. La originalidad mundial de la combinación y la superioridad general frente a AdamW quedan abiertas.
