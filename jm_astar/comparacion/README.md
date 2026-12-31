# JM-ProMo A\* frente a AdamW y Nesterov

[Inicio](../../README.md) · [Método](../README.md) · [Estudio de activación](../activacion/README.md) · [Tabla completa](datos/resumen.csv)

**Resultado.** JM-ProMo A\* supera a AdamW en las tres pruebas con MNIST 5k. Frente a Nesterov no hay una ventaja clara en ninguna de las cinco pruebas, y Nesterov gana en MNIST a igual tiempo de CPU. La ventaja sobre AdamW no se puede atribuir a la proyección ni a la búsqueda.

Nesterov es el control que quita solo la proyección. Usa la misma fórmula, `d = g + μ·v'`, sin el término que elimina la inercia opuesta al gradiente. Sin búsqueda, ambos métodos dan el mismo paso cuando gradiente y momento no se oponen.

## ¿Quién gana?

![Diferencia de exactitud de JM-ProMo A* frente a AdamW y frente a Nesterov en cinco pruebas](pliegues.png)

Cada fila es una prueba. La línea vertical es el empate. A la derecha gana JM-ProMo A\* y a la izquierda gana el rival. Los círculos son los cinco pliegues, el rombo es su promedio y la barra es el intervalo t del 95 %. Si la barra cruza la línea, no se puede afirmar quién ganó.

| Prueba | AdamW | Nesterov | JM-ProMo A\* | Δ frente a AdamW | Δ frente a Nesterov |
|---|---:|---:|---:|---:|---:|
| MNIST, 240 pasos | 91.910 % | 92.540 % | 92.494 % | **+0.584** | −0.046 |
| MNIST, 960 pasos | 92.100 % | 93.176 % | 93.168 % | **+1.068** | −0.008 |
| MNIST, 200 ms de CPU | 91.606 % | 92.724 % | 92.256 % | **+0.650** | **−0.468** |
| Dígitos, 240 pasos | 97.551 % | 97.702 % | 97.685 % | +0.134 | −0.017 |
| Dígitos, 160 ms de CPU | 97.908 % | 97.919 % | 98.036 % | +0.128 | +0.117 |

Las diferencias están en puntos porcentuales. En negrita, aquellas cuyo intervalo no incluye el cero.

## ¿Cómo aprende cada uno?

![Pérdida en prueba durante 240 pasos para AdamW, JM-ProMo A* y Nesterov](curvas.png)

AdamW baja más rápido en los primeros pasos. Después JM-ProMo A\* lo alcanza y termina con menor pérdida, 0.269 frente a 0.288. La curva de Nesterov queda casi encima de la de JM-ProMo A\* y termina en 0.268. Las franjas son intervalos del 95 % entre pliegues, se omite la de Nesterov para no saturar la figura. Se enciman porque la dificultad cambia de un pliegue a otro para todos los métodos. La figura anterior compara dentro de cada pliegue y es la adecuada para decidir quién gana.

## Cómo se midió

- Mismo entrenador, datos, pliegues y mallas de siete tasas del [estudio de activación](../activacion/protocolo.md). MLP de 50,890 parámetros en MNIST 5k y CNN de 810 en Digits. JM-ProMo A\* es la búsqueda periódica cada 20 pasos, que en los datos aparece como `Periodica`.
- La tasa de cada método se elige por pliegue y presupuesto con la pérdida de validación en las semillas 910 y 911. La prueba usa las semillas 920 a 929, o 920 a 924 en 960 pasos. Se promedian primero las semillas y después los pliegues.
- A 240 pasos, las filas distintas de Nesterov y Nesterov+A\* provienen de los [datos publicados](../activacion/datos/steps.csv.gz). Las pruebas bajo reloj son una medición nueva, en un solo proceso y con todas las tasas reajustadas. No se comparan sus tiempos con los de estudios anteriores.
- Las tasas de las curvas son las ya elegidas en validación. Nesterov usa allí la de JM-ProMo A\*, que coincide con la suya, 0.3 en los cinco pliegues.

**Límites.** Es un análisis posterior a los resultados originales. Son redes pequeñas en CPU con NumPy, y cinco pliegues que comparten datos, por lo que los intervalos son aproximados. No se corrigió por comparaciones múltiples. No se midió GPU.

## Reproducir desde la raíz

Regenerar las figuras y la tabla sin entrenar.

```bash
python -m pip install -r requirements.txt
python -m jm_astar.comparacion.figuras
```

Volver a entrenar requiere MNIST 5k de mlxtend, como en el [estudio de activación](../activacion/reproduccion.md). Las salidas se guardan aparte de los datos publicados.

```bash
python -m pip install --no-deps mlxtend==0.25.0
mkdir -p replica/comparacion
python -m jm_astar.comparacion.controles replica/comparacion/steps.csv steps 2
python -m jm_astar.comparacion.controles replica/comparacion/largo.csv largo 2
python -m jm_astar.comparacion.controles replica/comparacion/cpu.csv cpu 1
python -m jm_astar.comparacion.curvas replica/comparacion/curvas.csv
```

| Archivo | Contenido |
|---|---|
| [corridas.csv.gz](datos/corridas.csv.gz) | 4,220 entrenamientos, incluidos los de ajuste. `budget` es `steps`, `cpu` o `largo` |
| [curvas.csv.gz](datos/curvas.csv.gz) | Pérdida y exactitud de prueba durante 150 entrenamientos |
| [resumen.csv](datos/resumen.csv) | Exactitud, diferencias e intervalos de la primera figura |
