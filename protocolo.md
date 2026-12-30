# Protocolo de comparación

Definido antes de la primera corrida de esta etapa. El diseño se inspira en resultados exploratorios anteriores de las mismas tareas. No es un registro prospectivo externo.

- Pregunta principal. ¿Corregir por capa el impulso que se opone al gradiente da mayor exactitud media de prueba que proyectar el vector completo?
- Métodos. Nesterov con decaimiento desacoplado, AdamW, V4.1 global, V4.4 por capa, y A* exacto de profundidad dos sobre V4.1 cada 20 pasos. Se prueba cada método por separado.
- Tareas. Dígitos con MLP y CNN, Wine y WDBC con MLP, clasificación sintética de cinco clases con MLP. Misma arquitectura, inicialización y secuencia de lotes por pareja de métodos. Cinco pliegues estratificados de prueba sin solapamiento por tarea. De cada 80 % restante se reserva una cuarta parte para validación.
- 240 actualizaciones, lote 64, calendario coseno, momento 0.9 y decaimiento 0.01. Siete tasas iniciales por método y dos semillas de selección. Elegir la de menor entropía cruzada media de validación. Evaluar cinco semillas nuevas por pliegue. Métricas secundarias de pérdida, F1 macro, tiempo de hilo y fracción de conflictos ocultos. Promediar semillas dentro de pliegue y después los cinco pliegues.
- Control adicional. En CNN dar a cada método 160 ms de CPU por entrenamiento, con nuevo ajuste bajo ese presupuesto. Tratar tiempos como estimaciones específicas del equipo.
- Criterio descriptivo. Considerar V4.4 prometedora en una tarea si gana frente a V4.1 en al menos cuatro pliegues, mejora la media al menos 0.20 puntos porcentuales y no empeora la pérdida media. Informar por separado cuándo un control clásico logra mejor resultado. Este filtro no es una prueba de significación.
