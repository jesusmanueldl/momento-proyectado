# JM-ProMo A\* · Hasta dónde se puede generalizar la poda

[Inicio](../../README.md) · [Demostraciones](demostraciones.md) · [Protocolo previo](https://github.com/jesusmanueldl/momento-proyectado/commit/e1abd6cf55c60ffe96a046a714a2bf2361bd2002) · [Tabla completa](datos/resumen.csv) · [Código](arbol.py)

**La cota de poda se extiende a cualquier horizonte finito. La exclusión de factores depende de la posición.** Con el orden original, ×2 nunca cerró una de las 4,200 rutas ganadoras. Al planificar cinco pasos con tres opciones, quitar ×2 solo en las posiciones intermedias aumentó el coste mínimo en 38 de 600 estados. Por tanto, eliminarlo de todo el árbol por lo observado en el último paso sería incorrecto.

En esta investigación se reevalúan estados de las redes ya entrenadas. El optimizador público sigue planificando dos pasos. Los resultados tratan de la solución del árbol local. No se midió una mejora de exactitud de prueba frente a AdamW ni Nesterov.

## Cómo leer los contadores de dos pasos

En el [análisis de la sonda](../resnet/regularizacion/barrido/inferencia.md) se deduce cuándo aumentó la pérdida entre las dos acciones elegidas usando las ramas abiertas, las rutas completas y el índice final. La deducción requiere el orden y la parada de `plan.py`. Se comprobó frente a 600 pares de pérdidas guardadas de Digits y se aplicó a 6,318 decisiones históricas de ResNet-18.

## Resultados matemáticos

1. **Cota de prefijo.** Si $M_t$ es la mayor pérdida desde el primer paso hasta $t$, elegimos $J_H=\sum_{t=1}^H M_t$. Tras $k$ pasos, la suma parcial más $(H-k)M_k$ es una cota inferior admisible, consistente y alcanzable en la clase de futuros no negativos arbitrarios. La [demostración](demostraciones.md) cubre también pesos positivos y distintos números de factores por nivel.
2. **Elección final.** Si la pérdida es cuasiconvexa a lo largo de la dirección y se conserva el desempate por orden, un factor final solo puede ganar si es el primero o es menor que todos los que lo preceden. Cada factor que cumple esa regla gana para algún perfil convexo. Con el orden (1, 0.5, 2, 0.25, 4) solo son elegibles 1, 0.5 y 0.25 bajo esa hipótesis.
3. **Fallo en el interior.** Un contraejemplo con momento proyectado, pérdidas cuadráticas y tres pasos muestra que ×2 puede ser indispensable en el segundo. El mínimo sube de 3 a 3.500625 al quitarlo. Un paso interior cambia el estado desde el cual se afrontará la siguiente actualización.
4. **Sensibilidad y poda.** Para una clase de costes escalares normalizados, exigir sensibilidad mínima $\alpha$ a las mejoras por debajo del máximo reduce la mejor cota universal restante al menos en esa fracción. Es un límite sobre la información disponible antes de evaluar el futuro. El número de ramas que realmente se descartan depende además del árbol.

## Siete comparaciones con enumeración exhaustiva

Las listas de multiplicadores de tasa, en orden de desempate, fueron (1, 0.5, 2) y (1, 0.5, 2, 0.25, 4). Se usaron 300 estados de Digits-CNN y 300 de Digits-MLP en cada fila. La búsqueda por cota y la enumeración coincidieron en **ruta y coste en 4,200 de 4,200 comparaciones**. El enumerador recorrió 681,000 rutas contando cada diseño, con prefijos compartidos. Se recuperaron las 600 decisiones históricas de dos pasos y tres factores.

| Factores | Pasos | Hojas consultadas / posibles | Hojas omitidas | Consultas medias a la sonda | Cambió el primer factor frente a elegir por pérdida inmediata | Cambió el último al invertir solo su desempate |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 1,526 / 5,400 | 71.74 % | 5.54 | 7 | 253 |
| 3 | 3 | 1,607 / 16,200 | 90.08 % | 9.55 | 13 | 296 |
| 3 | 4 | 1,861 / 48,600 | 96.17 % | 15.19 | 23 | 309 |
| 3 | 5 | 2,003 / 145,800 | 98.63 % | 22.71 | 28 | 332 |
| 5 | 2 | 2,376 / 15,000 | 84.16 % | 8.96 | 3 | 275 |
| 5 | 3 | 2,488 / 75,000 | 96.68 % | 15.68 | 10 | 314 |
| 5 | 4 | 3,022 / 375,000 | 99.19 % | 25.36 | 16 | 336 |

**Un porcentaje mayor de poda puede coexistir con más trabajo absoluto.** Con tres factores, de dos a cinco pasos, la búsqueda pasó de 5.54 a 22.71 consultas de pérdida por estado. La media de prefijos expandidos, incluida la raíz, pasó de 2.15 a 7.97. Se cuentan las consultas del buscador a una tabla de pérdidas precomputada para auditarlo. No son tiempos de entrenamiento ni ahorros de GPU. El peor caso sigue siendo exponencial.

![Efecto de excluir factores por posición, hojas omitidas y evaluaciones de la sonda](datos/horizontes.png)

### Por qué importa la posición

Con tres factores y cinco pasos, ×2 se eligió 177, 23, 9, 7 y 0 veces en las posiciones 1 a 5, respectivamente. Esas 39 apariciones interiores se distribuyeron en 38 rutas. Sin ×2 en las posiciones 2 a 4, y manteniendo libre el último paso, el coste mínimo aumentó en esos 38 estados (18 de CNN y 20 de MLP). El mayor incremento fue 0.01337 en unidades del objetivo. En la malla de cinco factores a cuatro pasos, excluir ×2 y ×4 solo en el interior elevó el coste en 14 estados. [Frecuencias por posición](datos/factores.csv).

La exclusión solo en el último paso conservó todas las soluciones globales de estos árboles. **Esto no certifica la cuasiconvexidad en toda la red.** El diagnóstico posterior inspeccionó también las ramas que perdieron. De 165,000 prefijos terminales contados por diseño, en 13 el ganador local fue ×2 o ×4. En 12 la exclusión habría elevado el coste de ese prefijo, y en uno habría cambiado solo el desempate. Ninguno pertenecía a la ruta óptima del árbol completo.

Ejemplo de la [tabla de excepciones](datos/excepciones.csv). En CNN, pliegue 0, semilla 822, paso inicial 0 y prefijo (×2, ×4), el máximo previo fue 33.35065. Terminar con ×4 dio pérdida 28.79215, pero ×0.25 dio 36.73541. Esta última es mayor que ambos extremos de su segmento. Por eso falla la condición geométrica y gana ×4 al terminar esa rama. La poda por la cota del máximo sigue siendo válida.

### Qué se fijó antes y qué se añadió después

El [protocolo](protocolo.md) fijó las mallas, los horizontes, la exclusión solo al final y la exclusión desde la segunda posición, así como la inversión del desempate final. Después se añadieron el control que excluye solo en el interior, el examen de todas las ramas terminales, el contraejemplo y la cota de sensibilidad. Una segunda ejecución con tres procesos reprodujo los campos originales de las 4,200 comparaciones realizadas con cuatro procesos.

En cada estado se preservan pesos, memoria, sonda y lotes históricos de los dos primeros pasos. Los siguientes lotes se generan de forma determinista sin incluir los ejemplos de la sonda y se comparten entre ramas de igual profundidad. Se conserva el calendario coseno. Los pasos simulados adicionales nunca se aplican a las trayectorias originales. Los 600 estados proceden de 50 entrenamientos de la misma colección de dígitos. No son 4,200 ensayos independientes. Se usó NumPy en CPU, en doble precisión. La comprobación de igualdad usa el mismo orden de sumas para evitar diferencias artificiales de redondeo.

## Reproducción desde la raíz

Con Python 3.12 y sin desactivar las comprobaciones de Python, el siguiente bloque regenera la figura y las tablas desde los datos y ejecuta las pruebas.

```bash
python -m pip install -r requirements.txt
python -m jm_astar.teoria.analizar --out jm_astar/teoria/datos
python -m unittest discover -s tests
```

Para reconstruir los árboles y auditar los ejemplos de excepción en `replica/teoria` se usan estos comandos.

```bash
python -m jm_astar.teoria.simular --jobs 4
python -m jm_astar.teoria.analizar
python -m jm_astar.teoria.testigos
```

Cada CSV comprimido `m{m}_h{h}.csv.gz` en [datos](datos/) contiene los 600 estados de una configuración. Las rutas codifican índices separados por puntos desde cero. `expanded` cuenta prefijos con hijos consultados, `leaves` rutas completas consultadas y `queries` todas las pérdidas solicitadas. `terminal_gap`, `restricted_gap` e `inner_only_gap` son incrementos de coste al restringir la última acción, todas desde la segunda, o solo las interiores. `safe` indica que la ruta ganadora se mantuvo por debajo o al nivel de la menor pérdida inicial. `local_exceptions` cuenta prefijos cuyo último factor elegido no era un mínimo nuevo por orden. En `excepciones.csv`, `gap` mide el aumento del máximo final si se impone la restricción dentro del prefijo.

## Relación con trabajos existentes

- [Hart, Nilsson y Raphael](https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf) fundamentan la búsqueda A\* con estimaciones inferiores del coste restante.
- [Jones y Peet](https://control.asu.edu/Publications/2020/Jones_TAC_2020.pdf) tratan la ampliación del estado en problemas de programación dinámica con costes no separables.
- [Boyd y Vandenberghe, sección 3.4](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) presentan la desigualdad de cuasiconvexidad usada en la prueba terminal.
- [Análisis de desempates en A\*, IJCAI 2018](https://www.ijcai.org/proceedings/2018/655) estudia las expansiones bajo distintas estrategias de desempate. Aquí también interesa qué acción acaba ejecutándose al empatar rutas.
- [Wu y colaboradores](https://arxiv.org/abs/1803.02021) estudian el sesgo de horizonte corto en metaoptimización. Cambiar una decisión local no implica mejorar el aprendizaje a largo plazo.

La caracterización de índices elegibles para este coste, el contraejemplo interior y el límite de sensibilidad son la propuesta matemática que conviene someter a revisión. La consulta de antecedentes es acotada. La prioridad científica no está establecida.
