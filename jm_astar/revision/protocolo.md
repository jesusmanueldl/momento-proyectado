# Plan de revisión · controles y saturación del coste

Este análisis es posterior a los [estudios originales](https://github.com/jesusmanueldl/momento-proyectado/tree/68261461242c7df9d87a17e23d5971f6d603c2a7). Conocemos el margen frente a AdamW, el +0.200 frente al control de tasa compartida y el recuento de 0/600 para el segundo factor 2. Se fija aquí el procedimiento para completar los controles que faltan y auditar ese recuento. Se conserva el optimizador publicado.

## Controles a 240 pasos

- Usar Nesterov clásico en la misma convención que `experimento.run`, con momento 0.9, decaimiento desacoplado 0.01, coseno y lotes de 64. Equivale a quitar la proyección del momento sin búsqueda. En cada pliegue seleccionar la tasa que minimiza la pérdida media de validación entre 0.003, 0.01, 0.03, 0.1, 0.3, 0.6 y 1. Desempatar por la menor. Incluir las dos tareas de activación (910–911 para ajuste, 920–929 para prueba), las dos tareas iniciales (810–811, 820–824) y la réplica CNN (ajuste inicial congelado, 830–839).
- Ajustar por separado el momento sin búsqueda en las tareas iniciales e incluir su propia tasa congelada en la réplica CNN. En activación ya dispone de ajuste propio. Conservar el resultado de la ablación a tasa compartida. Si Nesterov y el control proyectado eligieran tasas distintas en activación, evaluar también Nesterov a la tasa del control, como contraste de mecanismo.
- Promediar primero las semillas y después los cinco pliegues con igual peso. Publicar exactitud, entropía cruzada y diferencias emparejadas. Son análisis descriptivos posteriores. No comparar tiempos obtenidos en sesiones distintas ni imputar cifras de Nesterov a filas históricas bajo reloj.

## Auditoría del objetivo

Reproducir los 600 estados iniciales a pasos fijos. Enumerar las nueve rutas, cotejar acciones, pesos y memoria con la poda. En cada primera rama ganadora registrar las tres pérdidas finales. Medir empates del coste, si el factor doble habría sido estrictamente mejor en pérdida final y cuántas acciones cambiarían al desempatar por menor pérdida final dentro de esa rama. Calcular el trabajo que exigiría comprobar las tres continuaciones de la rama ganadora. Es una auditoría de estados fijos. No entrenar una nueva variante ni inferir su exactitud final.
