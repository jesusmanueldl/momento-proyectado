# Protocolo de JM-ProMo 5.0 y 5.1

Diseño exploratorio fechado el 30 de diciembre de 2026, después del estudio 4.4 y antes de ejecutar las nuevas comparaciones. El análisis principal compara 5.1 contra 5.0. Se publican también los resultados desfavorables.

## Preguntas

1. Si igualamos la norma de la dirección global, ¿sigue ayudando orientar el paso por capa?
2. ¿Ayuda decidir con una señal del gradiente siguiente observada solo después de haber dado el paso anterior?
3. En una CNN, ¿la búsqueda de dos pasos compensa su coste frente a una selección inmediata con ajuste propio?

## Métodos

- AdamW, Nesterov, V4.1 global y V4.4 por capa, según el estudio inicial.
- Escala conserva la dirección global y usa la norma de la dirección por capa. V5.0 hace lo inverso. Se iguala la dirección antes de aplicar el decaimiento.
- V5.1 parte de V4.1. Cuando las direcciones difieren, usa V5.0 solo si el promedio exponencial de evidencia previa es positivo. Se actualiza antes de decidir con el coseno entre el gradiente actual y la diferencia V5.0 menos V4.1 del paso anterior. Se ignoran diferencias numéricamente insignificantes y gradientes nulos. Promedio inicial cero, retención 0.9. Sin búsqueda, sondas ni derivadas adicionales.
- Control alternado entre proyección global y V5.0 en oportunidades sucesivas para examinar si basta alternar sin aprender.
- En Dígitos CNN se añaden selección inmediata y A* de dos pasos sobre V4.1, con la sonda, multiplicadores y frecuencia del estudio anterior.

## Comparación

Cinco pliegues estratificados comunes por tarea, 240 pasos, lote 64, calendario coseno y ajuste de siete tasas por método según el protocolo inicial. Semillas de validación 50 y 51 y cinco nuevas de prueba 210 a 214. Se elige la menor entropía cruzada media de validación de cada pliegue. Se mantiene la misma secuencia de lotes por semilla. En la CNN se repite con 160 ms de CPU por hilo por corrida y se reajusta cada método. El reloj depende del equipo.

Se conservan las cinco tareas anteriores y se añaden dos pruebas de estrés. Dígitos MLP con cambio forzoso del 20 % de etiquetas solo en entrenamiento y dos lunas ruidosas con 14 variables irrelevantes. Las tres tareas de dígitos comparten observaciones. Las dos pruebas nuevas tampoco constituyen una réplica externa.

Se promedian semillas dentro de cada pliegue y después pliegues por igual. Métrica primaria de exactitud de prueba, secundaria de entropía cruzada. Se informarán diferencias pareadas, dispersión entre pliegues, decisiones y coste. Una tarea solo justificará preferir 5.1 a 5.0 si gana al menos cuatro pliegues, supera o iguala +0.20 puntos porcentuales y no aumenta la pérdida media. Se aplicará el mismo filtro, por separado, contra 4.1 y AdamW. Es un criterio práctico, sin inferencia de significación. Se repetirá el contraste de componentes usando la tasa de 4.1 para separar el ajuste de la regla.
