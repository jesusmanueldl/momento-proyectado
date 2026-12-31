# Poda exacta y límites de la búsqueda A\* de horizonte corto en la optimización de redes neuronales

[Inicio](../../README.md) · [Plan registrado antes de completar los controles](https://github.com/jesusmanueldl/momento-proyectado/commit/8ee973a756a034464316b232013af53f97c7bd47) · [Datos y tablas](datos/) · [Código de auditoría](coste.py)

**La poda resolvió exactamente el objetivo publicado en 600 de 600 decisiones. El objetivo dejó empatadas continuaciones con pérdidas finales distintas.** En 189 decisiones, el desempate por orden descartó una continuación con menor pérdida en la misma sonda. La revisión analiza los estados ya visitados y mantiene intacto el optimizador de uso.

## 1. Qué podemos atribuir al método

En el [estudio de activación](../activacion/README.md), la regla experimental obtuvo 92.486 % en MNIST 5k a 240 pasos. Ese resultado gana 0.576 puntos porcentuales (pp) frente a AdamW y pierde 0.054 frente a Nesterov. El método público con búsqueda periódica alcanzó 92.494 % y pierde 0.046 pp frente a Nesterov. Comparar únicamente con AdamW exageraría la evidencia a favor de A\*.

| Prueba a 240 pasos | AdamW | Nesterov | Proyección sin búsqueda | JM-ProMo A\* periódico | A\* por conflicto |
|---|---:|---:|---:|---:|---:|
| MNIST 5k · MLP | 91.910 % | 92.540 % | 92.626 % | 92.494 % | 92.486 % |
| Digits · CNN | 97.551 % | 97.702 % | 97.668 % | 97.685 % | 97.702 % |

En nuestra convención de Nesterov, $v'=0.9v+g$ y $d=g+0.9v'$. Compararlo con el momento proyectado sin búsqueda a la misma tasa aísla la proyección. Comparar este último con JM-ProMo A\* permite estudiar el efecto de buscar. En los cinco pliegues de estas dos tareas, Nesterov y el control proyectado eligieron la misma tasa base, 0.3 en MNIST y 0.6 en Digits. La proyección sin búsqueda obtuvo +0.086 pp en MNIST y −0.033 pp en Digits frente a Nesterov. El primer margen solo fue positivo en dos de cinco pliegues.

Los 240 registros de Nesterov a 240 pasos en estas dos tareas concuerdan con los del [estudio complementario](../comparacion/README.md) dentro de $10^{-12}$ en exactitud y pérdida. Son las mismas semillas y particiones. No se suman como evidencia independiente. El estudio complementario también contiene una comparación separada con reloj y tasas reajustadas. Aquí solo cotejamos pasos fijos.

### La precisión que faltaba en el margen de +0.200 pp

En la [réplica inicial](../replicar.py), todas las direcciones proyectadas compartían la tasa ajustada para A\*. La comparación respondía a qué pasa al apagar la búsqueda conservando su tasa. Completamos la pregunta práctica permitiendo que el control elija su propia tasa en validación.

| Réplica CNN · 50 evaluaciones por método | Tasas base en los pliegues 0 a 4 | Exactitud | Pérdida | A\* menos control |
|---|---|---:|---:|---:|
| JM-ProMo A\* | 1, 1, 1, 0.6, 0.6 | 97.490 % | 0.08308 | — |
| Sin búsqueda, tasa heredada de A\* | 1, 1, 1, 0.6, 0.6 | 97.290 % | 0.08974 | +0.200 pp |
| Sin búsqueda, ajuste propio | 1, 0.6, 0.6, 0.6, 0.6 | 97.412 % | 0.08680 | +0.078 pp |

El ajuste propio cambió la tasa en dos pliegues. La ventaja bajó a +0.078 pp, inferior al umbral descriptivo de +0.20 pp. Se mantienen ambas comparaciones porque responden a preguntas distintas. Las diferencias se calculan antes de redondear. [Tasas y métricas por pliegue](datos/pliegues.csv) · [Contrastes](datos/contrastes.csv).

## 2. El problema matemático de la función de coste

La búsqueda utiliza la pérdida media de una misma sonda de entrenamiento tras el primer y segundo paso. Para una primera acción fija,

$$
J=L_1+\max(L_1,L_2)=2L_1+\max(0,L_2-L_1).
$$

Este objetivo penaliza el rebote. En cuanto $L_2\le L_1$, cualquier mejora adicional recibe el mismo coste. La clave publicada ordena por $(J,L_1,i,j)$, donde $i,j$ son índices de los factores en el orden ×1, ×0.5 y ×2. Si una continuación mantiene o reduce la pérdida, la primera que lo consigue tiene prioridad sobre las posteriores. La [poda](../plan.py) es exacta para esa clave.

### Ejemplo observado

Digits-CNN, pliegue 0, semilla 820, paso 60. La primera acción ganadora eligió ×1 y dejó $L_1=0.03531507$. Al mantener esa primera acción y enumerar las tres continuaciones obtenemos estos valores redondeados.

| Segunda tasa | Pérdida final de la sonda | Coste publicado | Resultado |
|---|---:|---:|---|
| ×1 | 0.02816784 | 0.07063013 | Elegida por orden |
| ×0.5 | 0.03127633 | 0.07063013 | Empate |
| ×2 | 0.02498546 | 0.07063013 | Menor pérdida final |

El enumerador completo elige ×1 igual que el buscador podado. La diferencia se origina en la definición del objetivo y el desempate. Los datos de este ejemplo están en [coste.csv.gz](datos/coste.csv.gz).

### Cuándo es imposible duplicar la segunda tasa

Fijemos el primer paso, el segundo lote y la dirección resultante. Sea $\ell(a)$ la pérdida de la sonda al multiplicar la tasa del segundo paso por $a$. El decaimiento también escala con la tasa, por lo que $\ell(0)=L_1$. Como ×2 es el último factor, necesita superar estrictamente a ambos candidatos anteriores. En aritmética exacta esto equivale a

$$
\max\{\ell(0),\ell(2)\}<\min\{\ell(1),\ell(0.5)\}.
$$

**Demostración.** Restar el término común $L_1$ de los tres costes deja únicamente los máximos. El de ×2 ya es al menos $\ell(0)$. Para que los otros dos máximos lo superen, tanto $\ell(1)$ como $\ell(0.5)$ deben superarlo. Esto prueba ambas direcciones.

En particular, si $\ell(1)\le \max\{\ell(0),\ell(2)\}$, duplicar es imposible. Basta la cuasiconvexidad de la pérdida a lo largo de ese segmento. La convexidad también es suficiente. No se presupone que una red neuronal cumpla esa condición. Por ejemplo, con pérdidas de 0.30, 0.34, 0.38 y 0.31 para factores 0, 0.5, 1 y 2, sí gana ×2. El recuento observado de cero elecciones no es una prohibición universal.

### Qué ocurrió en las 600 decisiones

| Red | ×1 | ×0.5 | ×2 | Empate en el mínimo de la rama elegida | Cambiarían al desempatar por pérdida | ×2 tuvo la menor pérdida estricta |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 138 | 162 | 0 | 138 | 103 | 77 |
| MLP | 115 | 185 | 0 | 115 | 86 | 79 |
| Total | 253 | 347 | **0** | 253 | **189** | **156** |

En 156 decisiones (26 %), ×2 dio la menor pérdida final de las tres alternativas de la rama ganadora y perdió el empate de coste. En otras 33, el desempate por pérdida habría elegido ×0.5. El conjunto de 189 cambios representa el 31.5 %. Son comparaciones locales en la sonda usada para decidir. No miden mejora de generalización. [Tabla regenerable](datos/empates.csv).

## 3. Cómo resolver el empate sin cambiar la primera decisión

La intervención mínima que se propone evaluar consiste en ordenar por $(J,L_1,i,L_2,j)$. Las tres primeras componentes permanecen iguales, de modo que se conserva la primera rama ganadora desde el mismo estado. Dentro de ella se elige la menor pérdida final entre los empates. En una primera rama fija, minimizar $L_2$ también minimiza $J$, porque el máximo es monótono. Esta intervención solo resuelve el desempate dentro de esa rama. Si se pretende premiar las mejoras futuras al elegir **la primera** acción, habrá que revisar el objetivo y demostrar de nuevo la cota correspondiente.

Se puede completar la rama ganadora después de la búsqueda, conservando su segundo gradiente y las pérdidas ya medidas. Así se mantiene la poda entre primeras ramas. El corte temprano entre segundas acciones debe revisarse, pues ahora una continuación empatada puede ganar por pérdida. Contamos 541 evaluaciones adicionales de sonda para completar todas las continuaciones faltantes de las ramas ganadoras. Las rutas completas pasarían de 1,526 a 2,067 sobre 5,400 en esos estados. El ahorro de rutas bajaría de 71.74 % a 61.72 %. Este cálculo presupone que se reutilizan los resultados intermedios y no mide tiempos.

**Plan de comprobación antes de adoptar cambios**

1. Mantener congelado el método actual. Ya se comprobó la selección retrospectiva sobre las nueve rutas de cada estado. El coste primario y la primera acción se conservaron en las 600 decisiones.
2. Antes de entrenar, fijar datos de confirmación, semillas, criterio y presupuesto. Comparar únicamente el desempate propuesto con el publicado, Nesterov, el control proyectado sin búsqueda y AdamW. Ajustar tasas por separado y conservar un contraste a tasa compartida para aislar el desempate.
3. Medir pérdida en datos ajenos a la sonda, exactitud final, tiempo hasta la calidad objetivo, gradientes y evaluaciones de sonda. Conservar el diseño publicado salvo mejora reproducible frente a los controles. No inferir rendimiento a partir de las 189 decisiones locales.

## Reproducción

La revisión es posterior a los resultados originales. El [plan](protocolo.md) se fijó después de conocer la ausencia de ×2. Se realizaron 420 entrenamientos de ajuste y 300 de evaluación. Se utilizaron las mismas siete tasas del momento, dos semillas de validación por pliegue y presupuesto, y el desempate por tasa menor. Se conservaron las semillas originales de prueba. El estudio inicial usa 820–824, su réplica 830–839 y el estudio de activación 920–929.

Desde la raíz, con Python 3.12, estos comandos validan las tablas publicadas y las pruebas sin reentrenar.

```bash
python -m pip install -r requirements.txt
python -m jm_astar.revision.analizar --out jm_astar/revision/datos
python -m unittest discover -s tests
```

Para repetir los controles y las 600 decisiones en una carpeta aparte, ejecutar los siguientes comandos. Se usa el archivo MNIST 5k del paquete mlxtend. Python debe ejecutarse con las comprobaciones activadas.

```bash
python -m pip install --no-deps mlxtend==0.25.0
python -m jm_astar.revision.controles --jobs 3
python -m jm_astar.revision.coste
python -m jm_astar.revision.analizar
```

En [controles.csv.gz](datos/controles.csv.gz) aparecen las ejecuciones añadidas. [resumen.csv](datos/resumen.csv) combina esos registros con los históricos. `NesterovCompartida` reutiliza el resultado de Nesterov cuando las tasas elegidas coinciden. En el archivo de coste, `l1_i` y `l2_i_j` codifican las pérdidas para los índices 0, 1 y 2, correspondientes a los factores 1, 0.5 y 2. `extra_probes` cuenta las continuaciones que faltaba evaluar en la primera rama ganadora.
