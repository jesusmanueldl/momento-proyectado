# JM-ProMo 5.1 · ¿El gradiente siguiente ayuda a elegir la dirección?

[Inicio](../README.md) · [Protocolo previo](protocolo.md) · [Demostración matemática](metodo.md) · [Implementación](../jm_promo.py) · [Tablas y datos](datos/)

**Resultado principal.** V5.1 obtuvo una media de exactitud mayor que V5.0 en cinco tareas, empató en una y perdió en una. La mayor diferencia positiva fue de 0.111 puntos porcentuales (pp). En ninguna de las siete tareas se cumplió el criterio para preferir V5.1 a V5.0. Tampoco se cumplió frente a V4.1 o AdamW. Para uso general conservaría AdamW como referencia y contrastaría con Nesterov.

## Qué se añadió

V5.0 conserva la longitud de la dirección global V4.1 y usa la orientación de la proyección por capa V4.4. Se demuestra que, en el mismo estado, la proyección así normalizada **nunca reduce el coseno con el gradiente actual**. El control Escala hace el cambio inverso para separar dirección y longitud.

V5.1 utiliza el gradiente del paso siguiente para evaluar la diferencia entre las dos opciones del paso previo. Su promedio reciente determina qué dirección escoge ahora. No requiere AdamW, A* ni una segunda evaluación del gradiente. Alterno cambia de opción en cada oportunidad sin evaluar la señal.

## Las siete tareas a 240 pasos

Porcentajes de exactitud en prueba. Cada celda promedia cinco pliegues y cinco semillas. La última columna indica la diferencia entre las versiones nuevas en pp, calculada antes del redondeo. [Resumen con pérdida, F1 y tiempo](datos/resumen.csv).

| Tarea | AdamW | Nesterov | V4.1 | V4.4 | Escala | Alterno | V5.0 | V5.1 | Δ 5.1 − 5.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dígitos CNN | 97.652 | 97.106 | 97.206 | 97.095 | 97.184 | 97.140 | 97.073 | 97.117 | +0.045 |
| Dígitos MLP | 97.084 | 97.340 | 97.095 | 97.095 | 97.195 | 97.284 | 97.050 | 97.117 | +0.067 |
| Etiquetas con ruido | 90.651 | 90.518 | 88.813 | 89.192 | 90.396 | 90.485 | 90.562 | 90.485 | −0.078 |
| Dos lunas | 87.075 | 87.933 | 86.983 | 86.983 | 86.975 | 86.825 | 86.975 | 87.050 | +0.075 |
| Sintético | 79.313 | 79.240 | 79.333 | 79.220 | 79.353 | 79.213 | 79.240 | 79.247 | +0.007 |
| WDBC | 97.507 | 97.577 | 97.542 | 97.542 | 97.542 | 97.542 | 97.542 | 97.542 | 0.000 |
| Wine | 97.765 | 97.546 | 97.435 | 97.324 | 97.213 | 97.435 | 97.324 | 97.435 | +0.111 |

![Diferencias por pliegue de V5.1 frente a V5.0 y AdamW](datos/pliegues.png)

El filtro práctico exige ganar al menos cuatro pliegues, mejorar la media en 0.20 pp o más y no aumentar la entropía cruzada. En dos lunas V5.1 sí lo cumplió frente al control alternado (+0.225 pp), aunque Nesterov obtuvo una media más alta. [Todos los contrastes](datos/contrastes.csv) · [Diferencias por pliegue](datos/pliegues.csv).

## El efecto de las etiquetas erróneas

Con cambio aleatorio forzoso del 20 % de las etiquetas de entrenamiento, V5.0 superó a V4.1 en 1.749 pp y ganó cuatro pliegues. V5.1 superó a V4.1 en 1.671 pp y ganó tres. En el quinto pliegue la tasa elegida por validación para V4.1 fue 0.6 y para ambas versiones nuevas fue 0.03. Al repetir con la tasa de V4.1 en cada pliegue, la ventaja bajó a 0.378 pp para V5.0 y a 0.245 pp para V5.1.

**Control posterior.** Repetimos con cinco patrones nuevos de corrupción por pliegue y tres nuevas semillas de pesos, a cuatro tasas fijas. Son 900 entrenamientos. Se presentan todas las tasas. Esta prueba reutiliza los mismos ejemplos de prueba y no sirve para elegir la tasa de despliegue.

| Tasa inicial | V4.1 (%) | V5.0 (%) | V5.1 (%) |
|---|---:|---:|---:|
| 0.03 | 92.795 | 92.792 | 92.792 |
| 0.10 | 91.720 | 91.713 | 91.713 |
| 0.30 | 88.184 | 88.091 | 88.088 |
| 0.60 | 85.606 | 85.643 | 85.595 |

En este control la distancia de V5.1 a V4.1 fue inferior a 0.10 pp en cada tasa. Cambiar la tasa de 0.03 a 0.60 movió la media de V5.1 en **7.2 pp**. Conviene ajustar la tasa antes de atribuir robustez al optimizador. [Tabla con pérdidas](datos/sensibilidad.csv).

## ¿Predice algo la señal temporal?

En 175 trayectorias de V5.1 hubo 22,445 pasos con direcciones diferentes según la tolerancia numérica. Se simularon ambos pasos desde los mismos pesos. Se midió la pérdida en una sonda de 24 ejemplos de entrenamiento excluidos del lote actual. Esta sonda solo se usa en el diagnóstico posterior. El entrenamiento original se reconstruyó y se verificó su pérdida final.

| Decisión de V5.1 | Oportunidades | Fracción con menor pérdida por capa en la sonda |
|---|---:|---:|
| Escogió la dirección por capa | 15,737 | 53.85 % |
| Escogió la dirección global | 6,708 | 50.04 % |

![Frecuencia de menor pérdida con la dirección por capa según la decisión tomada](datos/senal.png)

La diferencia agrupada es +3.81 pp. Los estados visitados por ambos grupos son distintos. Para comprobar la sensibilidad a la etapa de entrenamiento se compararon oportunidades dentro de la misma corrida y de intervalos de 60 pasos. Con el mismo peso para cada uno de los 541 intervalos que contienen ambas opciones, la diferencia fue −2.52 pp. Si exigimos cinco casos por opción, quedan 363 intervalos y la diferencia es +0.75 pp. Cambian tanto la ponderación como la muestra. **La capacidad predictiva de la regla sigue abierta.**

En los mismos estados, la pérdida media en la sonda al usar la opción elegida fue 0.000064 menor que al usar siempre la global y 0.000009 mayor que al usar siempre la local. Son comparaciones de un paso. Los entrenamientos completos siguen trayectorias diferentes. [Decisiones](datos/decisiones.csv) · [Intervalos](datos/por_periodo.csv) · [Sensibilidad a la ventana](datos/ventanas.csv).

## ¿Compensa la búsqueda A*?

En la CNN se ajustaron por separado las tasas de cada método, incluida ahora la selección inmediata. Ambas búsquedas parten de V4.1 y actúan cada 20 pasos. El resto de los métodos del estudio está en el [CSV completo](datos/resumen.csv).

| Método | 240 pasos (%) | CPU media a 240 pasos (ms) | Presupuesto de 160 ms (%) | Pasos medios |
|---|---:|---:|---:|---:|
| AdamW | 97.652 | 200.0 | 97.519 | 264.1 |
| V4.1 | 97.206 | 204.3 | 97.040 | 266.5 |
| V5.0 | 97.073 | 225.6 | 96.907 | 230.9 |
| V5.1 | 97.117 | 244.6 | 96.940 | 237.4 |
| Selección inmediata | 97.507 | 199.6 | 97.474 | 268.6 |
| A* | 97.562 | 280.1 | 97.307 | 201.0 |

A* cambió 21 de 300 decisiones respecto al primer paso que habría elegido la estrategia inmediata en los estados de A*. Su ventaja de 0.056 pp sobre la selección inmediata a 240 pasos se invirtió a −0.167 pp bajo reloj. La ventaja sobre AdamW observada en el estudio anterior tampoco se repitió con estas semillas. Los tiempos pertenecen a esta ejecución y no son comparables directamente con los de la etapa previa.

El límite de CPU se comprueba entre pasos. Se conservaron las 250 pruebas cronometradas, incluida una de Escala de 245.4 ms. Su mediana conjunta fue de 160.3 ms. El equipo compartido y la concurrencia añaden variación. Estos tiempos no representan una GPU.

## Reproducción

Desde la raíz con Python 3.12 y [las dependencias fijadas](../requirements.txt), basta con los primeros tres comandos para revisar los resultados publicados. Los cuatro últimos vuelven a entrenar y generan una réplica separada.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m v5.analizar --out v5/datos

python -m v5.estudio --out replica/v5 --jobs 6
python -m v5.diagnostico --out replica/v5 --jobs 5
python -m v5.ruido --out replica/v5 --jobs 3
python -m v5.analizar --out replica/v5
```

Se puede reducir `--jobs` a 1. El código usa comprobaciones con `assert`, por lo que se debe ejecutar sin `-O`. Los CSV comprimidos se leen directamente con `pandas.read_csv`.

- Se conservan los [modelos, pliegues y tasas anteriores](../docs/reproduccion.md). Las semillas de ajuste son 50 y 51, las de evaluación 210 a 214. Dos lunas usa 2,400 ejemplos con ruido 0.25 y 14 variables gaussianas irrelevantes. El control posterior de ruido usa semillas 310 a 312.
- `steps.csv.gz` contiene 4,060 ajustes, 1,450 pruebas y 875 controles de tasa común. `cpu.csv.gz` contiene 700 ajustes y 250 pruebas. `ruido.csv.gz` añade 900 ejecuciones. En total son 8,235 corridas sin contar la repetición diagnóstica. Los campos `phase` distinguen `val`, `test` y `common`.
- Los archivos `diagnostico_*.csv.gz` guardan la elección por capa como 1. Las diferencias restan global a local. Una victoria exige una disminución mayor que 1e−12. En `ventanas.csv` la media ponderada usa el peso n₀n₁/(n₀+n₁) de cada intervalo. Los diagnósticos y la segunda prueba de ruido son análisis posteriores.
- La unidad de comparación es el pliegue. Las semillas, los pasos de una trayectoria y las tareas que comparten dígitos están relacionados. Estas cifras son descriptivas y la validación usa una cuadrícula finita.

La siguiente prueba informativa sería fijar en datos separados un selector con umbral dependiente de la etapa y evaluarlo sin cambios en un conjunto nuevo. La evidencia actual no justifica sustituir AdamW ni presentar la regla como un descubrimiento de prioridad demostrada.
