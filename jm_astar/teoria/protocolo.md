# Protocolo de la generalización a varios pasos

Análisis matemático y diagnóstico de estados congelados. Conocemos los resultados de [dos pasos](../revision/README.md), incluidos los cero factores dobles finales. Este plan precede a los cálculos para horizontes mayores. Se conserva el optimizador público.

## Objetivo

Elegimos una extensión concreta que reproduce el coste original a dos pasos. Sea $M_t$ el máximo de las pérdidas de la sonda desde el primer paso hasta $t$. Estudiamos $J_H=\sum_{t=1}^H M_t$. Se desempata por menor primera pérdida y luego por índices de factores en orden lexicográfico. Comprobar la cota de prefijo $g_k+(H-k)M_k$, con $g_k$ la suma ya acumulada. Estudiar qué factores pueden ganar al final bajo cuasiconvexidad y si la exclusión se puede extender a las acciones interiores.

## Diseño

- Recuperar las 600 decisiones originales de Digits (300 CNN, 300 MLP) sin cambiar sus trayectorias. Comparar horizontes 2, 3, 4 y 5 con factores ordenados (1, 0.5, 2), y 2, 3 y 4 con (1, 0.5, 2, 0.25, 4). Pesos de coste unitarios. No elegir el horizonte ni el orden por exactitud de prueba.
- Mantener sonda, dos lotes iniciales, tasas coseno, dirección, momento y decaimiento históricos. Para posiciones posteriores generar tres lotes adicionales con reemplazo de 64 ejemplos de entrenamiento excluyendo los 24 de la sonda. Usar NumPy default_rng con semilla [17091, pliegue, semilla histórica, paso inicial]. Compartir los lotes por profundidad entre todas las ramas y horizontes. Las ampliaciones son simulaciones locales.
- Enumerar los árboles completos compartiendo prefijos. Ejecutar por separado una búsqueda por cota que solo consulte las pérdidas que abre. Exigir misma ruta y coste en las 4,200 comparaciones por estado, malla y horizonte. Para dos pasos y tres factores verificar también la ruta original. Contar prefijos expandidos y hojas consultadas, sin inferir tiempos de entrenamiento.
- Medir por configuración la frecuencia de cambio de primera acción frente a la elección inmediata, el empate terminal, el uso de factores que no sean mínimos nuevos en el orden de prioridad, tanto al final como en posiciones interiores. Comparar con restringir esos factores solo al final y con restringirlos desde la segunda posición. Distinguir cambio de ruta de aumento estricto de coste. Como sensibilidad, invertir el orden solo de la última posición, dejando fijos los demás desempates.
- Los bloques proceden de las mismas trayectorias y varias configuraciones reutilizan pérdidas. Informar observaciones distintas de afirmaciones universales. Esto no es una comparación de entrenamiento frente a AdamW o Nesterov ni una demostración de novedad mundial.
