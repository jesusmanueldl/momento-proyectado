# Protocolo previo · JM-ProMo A*

Una línea de desarrollo. Se conserva el momento proyectado global y se interviene en las decisiones de tasa. Las variantes anteriores quedan como referencias históricas. Este plan se publica antes de las corridas de la etapa. Los datos de dígitos ya se usaron en estudios exploratorios.

## Intervención

Cada 20 pasos se evalúa un árbol de dos actualizaciones sobre dos lotes consecutivos. Se prueba multiplicar cada tasa programada por 1, 0.5 o 2. Una sonda de 24 observaciones de entrenamiento, disjunta de los dos lotes, da las entropías cruzadas L1 y L2. Elegir el menor coste J = L1 + max(L1, L2). El coste del primer arco es L1 y el segundo cuesta max(L1, L2). La heurística después del primer arco es L1. Por tanto, 2 L1 es una cota del coste antes de calcular el gradiente siguiente. Desempate por menor L1, orden anterior de la primera acción y luego de la segunda.

Se detiene la búsqueda cuando la primera ruta ganadora ya no puede ser mejorada, respetando los desempates. Se usan los dos pasos elegidos y se guarda el momento correspondiente. No se vuelve a calcular el segundo gradiente ganador. La referencia histórica usaba L1 + L2 y solo aplicaba la primera acción. Se distinguen el cambio de objetivo, la poda y la reutilización. No se podan pesos de la red.

## Comparación con AdamW

- Tarea principal, Digits-CNN de 810 parámetros. Replicación secundaria, Digits-MLP de una capa oculta de 64. Mismos datos, pliegues, partición, lote de 64, inicialización, secuencia de lotes, calendario coseno, momento y decaimiento del [estudio inicial](../docs/reproduccion.md). No son dos conjuntos de datos independientes.
- Comparadores de laboratorio, AdamW y elección inmediata sobre la misma dirección con segundo paso normal. Sin otros candidatos de desarrollo. Misma cuadrícula de siete tasas de la etapa inicial por familia. Selección por menor pérdida media en validación con semillas 810 y 811 por pliegue y presupuesto. Cinco semillas de evaluación 820 a 824 en cada uno de los cinco pliegues.
- Presupuesto fijo de 240 pasos en ambas tareas. En la CNN, presupuesto principal de 160 ms de CPU por hilo y reajuste completo. Para que la segunda tasa se conozca al decidir, en el ensayo de reloj los tres métodos comparten fracción de calendario entre los dos primeros pasos de cada bloque de 20. Se permite cerrar el par iniciado. Se registran tiempo real y pasos. Variación esperable entre equipos.
- Para considerar que se supera a AdamW en la CNN a igual presupuesto de CPU exigimos al menos +0.20 puntos porcentuales de exactitud media, ganar cuatro de cinco pliegues y no elevar la pérdida media. Reportar el mismo filtro por separado para cada comparación a pasos fijos. Son umbrales descriptivos. Si la regla falla, mantener el resultado negativo.
- A pasos fijos se reproducen las decisiones del optimizador y se cotejan con enumeración exhaustiva sin podar. Exigir igualdad de acciones y error de coste inferior a 1e−9. Medir gradientes de segundo nivel evitados sobre tres por decisión y rutas completas evitadas sobre nueve. Objetivo de ingeniería, al menos 30 % menos gradientes de segundo nivel sin cambiar la ruta óptima de este objetivo. Cronometrar aparte la búsqueda con y sin poda. Medir frente al objetivo de suma original desde los mismos estados, sin confundir el cambio de objetivo con un error de búsqueda.
- Se informa todo resultado, incluso empates o pérdidas. No se ajustará la regla a partir de la exactitud de prueba.
