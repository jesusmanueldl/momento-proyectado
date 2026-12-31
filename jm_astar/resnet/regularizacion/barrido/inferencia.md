# ¿Se puede saber si subió la pérdida de la ruta elegida sin guardar ambas pérdidas?

[Inicio](../../../../README.md) · [Barrido y diagnóstico](README.md) · [Buscador](../../../plan.py) · [Verificación](inferencia.py) · [Recuentos por semilla y época](datos/segundo_paso.csv)

**En los dos estudios de 30 épocas de ResNet-18, el registro de la búsqueda basta para distinguir cuándo la pérdida de la sonda aumentó del paso 1 al 2.** Con decaimiento 0.005 ocurrió en 1,475 de 3,159 decisiones (46.69 %). Es un análisis retrospectivo de la implementación del proyecto.

La sonda contiene 24 imágenes de entrenamiento. Dentro de una decisión, la misma sonda evalúa todas las ramas. L₁ y L₂ corresponden a la ruta elegida después del primer y del segundo paso. No conocemos por estos contadores la magnitud del cambio ni la pérdida antes de empezar el par. Una subida local es compatible con que el par completo mejore sobre el punto de partida.

![Frecuencia de aumento de la pérdida entre los pasos de la ruta elegida en bloques de cinco épocas. La última ventana alcanza 50.29 % para ambos coeficientes.](sonda.png)

| Estudio · tasa máxima 0.06 | Semilla 820 | 821 | 822 | L₂ > L₁ | L₂ ≤ L₁ | Nueve rutas evaluadas |
|---|---:|---:|---:|---:|---:|---:|
| [WD 0.0005](../../datos/decisiones.csv.gz) | 524 | 503 | 521 | 1,548 (49.00 %) | 1,611 | 81 |
| [WD 0.005](../repeticion/datos/registros.json.gz) | 486 | 494 | 495 | 1,475 (46.69 %) | 1,684 | 41 |

Cada semilla contiene 1,053 decisiones. Las tres columnas por semilla cuentan aumentos. La frecuencia bajó 2.31 puntos porcentuales en el agregado. Son trayectorias distintas y las decisiones de una misma red están relacionadas entre sí. La diferencia carece de una interpretación causal directa. El cambio en exactitud sigue requiriendo el [control con y sin búsqueda](../controles/README.md).

## Regla de lectura

Se aplica al buscador de dos niveles de [plan.py](../../../plan.py), que abre ramas por cota creciente, prueba los segundos factores en orden ×1, ×0.5, ×2 y se detiene en cuanto la mejor clave disponible domina las restantes. Sean $R$ las ramas abiertas (`expanded`), $C$ las rutas completas evaluadas (`completed`) y $j$ el índice del segundo factor ganador (`second`, desde cero). El número de rutas examinadas en la última rama es $k=C-3(R-1)$.

| Registro observado | Qué se deduce sobre la ruta elegida |
|---|---|
| $k=1$ o $k=2$ | $L_2 \le L_1$. El segundo índice ganador es $k-1$. |
| $k=3$ y $j<2$ | $L_2 > L_1$. |
| $k=3$ y $j=2$ | Indeterminado. El último candidato pudo alcanzar su cota o quedar por encima. |

En los 6,318 registros de ResNet-18 el segundo índice nunca fue 2. De ahí que todos los casos se puedan clasificar. **Evaluar las nueve rutas, por sí solo, no determina el signo.** En el diagnóstico 05 se evaluaron nueve y ganó el segundo índice 1. Eso permite inferir una subida local en ese ejemplo sintético. El archivo del barrido 04 solo conserva agregados por corrida y no permite aplicar esta regla por decisión.

## Demostración

La clave de una ruta es $(L_1+\max(L_1,L_2),L_1,i,j)$, con $i$ el índice del primer factor. Su cota es $(2L_1,L_1,i,j)$. Las claves se comparan lexicográficamente.

1. **La primera ruta de una rama abierta siempre se evalúa.** La cota con $j=0$ tuvo que superar en prioridad a la mejor ruta conocida para que la rama se abriera.
2. **Si una ruta alcanza su cota, gana y termina la búsqueda.** Al entrar a evaluarla su cota todavía podía ganar. Al alcanzarla, su clave domina todas las continuaciones de mayor índice y las demás ramas en la cola. Estas ya estaban ordenadas por pérdida inicial y primer índice.
3. **Si la rama se corta antes de su tercera ruta, alguna continuación alcanzó la cota.** Una ruta anterior a la apertura no podía bloquear la rama entonces. Si cada candidato evaluado en ella hubiera costado estrictamente más que $2L_1$, el siguiente se habría evaluado. Por el punto 2, solo la última rama puede quedar incompleta. Esto justifica la fórmula de $k$.
4. **Si todas las ramas abiertas se completaron y ganó un índice anterior al último, la ruta ganadora no alcanzó la cota.** De haberla alcanzado habría impedido al menos la evaluación del siguiente índice en su propia rama.

En aritmética exacta, alcanzar la cota equivale a $L_2 \le L_1$. Aquí la entropía cruzada de la sonda es FP32 y `.item()` la convierte a un número de Python antes de sumar en FP64. Dos valores FP32 finitos distintos con $L_2>L_1$ tienen separación suficiente para que su suma en FP64 sea estrictamente mayor que $2L_1$. En otras precisiones debe revisarse el redondeo. La regla también requiere conservar el orden y el criterio de parada del algoritmo. Una implementación que evalúe las nueve rutas en paralelo, aun cuando pudiera podar, tendría otros contadores.

## Comprobación independiente

Se cruzaron las [decisiones de Digits](../../../datos/rutas.csv.gz) y las [pérdidas de las nueve rutas](../../../revision/datos/coste.csv.gz) por modelo, pliegue, semilla y paso. El programa verificó que coinciden los índices ganadores y el número de rutas antes de comparar el signo inferido con el observado.

| Red | Decisiones | Aumentó L₂ respecto a L₁ | Coincidencias |
|---|---:|---:|---:|
| Digits-CNN | 300 | 137 | 300 |
| Digits-MLP | 300 | 175 | 300 |
| **Total** | **600** | **312** | **600** |

El [script](inferencia.py) comprueba además las 4,096 asignaciones de pérdidas con valores 0 o 1 a los tres nodos del primer nivel y las nueve hojas. Llama al buscador del repositorio, verifica las inferencias determinadas y permite el caso indeterminado. En los dos laboratorios de GPU se cotejaron `plan.py` y `torch_opt.py` con las copias del repositorio. En ResNet-18 los signos se infieren, pues no se guardaron ambas pérdidas de cada decisión.

Para repetirlo desde la raíz con la biblioteca estándar de Python, ejecutar

```bash
python jm_astar/resnet/regularizacion/barrido/inferencia.py
```

Una verificación futura puede registrar directamente L₁ y L₂, la pérdida inicial de la sonda y la alternativa sin búsqueda en los mismos estados. El análisis presente no demuestra una ventaja de generalización ni reclama prioridad en la literatura.
