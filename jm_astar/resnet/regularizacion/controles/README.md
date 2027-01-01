# ¿Qué aporta A\* al entrenar ResNet-18 con decaimiento 0.005?

[Inicio](../../../../README.md) · [Protocolo previo](https://github.com/jesusmanueldl/momento-proyectado/blob/f20eba72a6dfb6605ade2a0f9685dc0341c83557/jm_astar/resnet/regularizacion/README.md) · [Estudio original](../../README.md) · [Repetición de JM-ProMo A\*](../repeticion/README.md) · [Datos](datos/)

**La mejora de exactitud se mantuvo al desactivar la búsqueda.** Al subir el decaimiento de 0.0005 a 0.005, JM ganó 1.660 puntos porcentuales con A\* y 1.720 sin búsqueda. Con el nuevo coeficiente, activar A\* supuso en promedio dos aciertos menos por cada 10,000 imágenes. JM-ProMo A\* sí obtuvo la menor entropía cruzada de prueba. Esta ventaja cambió de signo en validación frente a JM sin búsqueda.

## 1. ¿Qué cambió al aumentar la regularización?

| Exactitud media de prueba | WD 0.0005 | WD 0.005 | Cambio |
|---|---:|---:|---:|
| JM-ProMo A\* | 90.543 % | 92.203 % | +1.660 pp |
| JM sin búsqueda | 90.503 % | 92.223 % | +1.720 pp |
| Diferencia al activar A\* | +0.040 pp | −0.020 pp | −0.060 pp |

WD es el coeficiente de decaimiento de pesos. Las diferencias se calculan antes del redondeo y se expresan en puntos porcentuales (pp). La primera columna procede del [estudio original](../../datos/corridas.csv). En ambas columnas se emplearon las mismas tres semillas, el mismo calendario base y 30 épocas.

![A la izquierda, la exactitud sube en ambas configuraciones de JM. A la derecha, activar A* cambia la exactitud en +0.09, −0.36 y +0.21 puntos.](efectos.png)

El panel izquierdo muestra un aumento en los dos grupos. Las seis comparaciones por semilla al subir WD fueron positivas, entre +1.30 y +2.19 pp. En el panel derecho, A\* ganó 9 y 21 aciertos en las semillas 820 y 822, pero perdió 36 en la 821. El saldo fue de seis aciertos menos entre las tres evaluaciones de las mismas imágenes. El cambio de −0.060 pp en el aporte de la búsqueda es descriptivo y varió de signo entre semillas.

[Decaimiento por semilla](datos/decaimiento.csv) · [Resultados de las nueve corridas](datos/corridas.csv)

## 2. ¿Qué aportan la búsqueda y la proyección?

Los tres métodos usan decaimiento **desacoplado** de 0.005. Se evalúan los pesos al final de la época 30. La dispersión es la desviación estándar muestral de las tres exactitudes de prueba.

| Método | Semilla 820 | 821 | 822 | Media ± DE | Entropía cruzada de prueba ↓ |
|---|---:|---:|---:|---:|---:|
| JM-ProMo A\* | **92.36 %** | 92.03 % | 92.22 % | 92.203 ± 0.166 % | **0.26127** |
| JM sin búsqueda | 92.27 % | **92.39 %** | 92.01 % | 92.223 ± 0.194 % | 0.26778 |
| Nesterov desacoplado | 92.21 % | 92.17 % | **92.33 %** | **92.237 ± 0.083 %** | 0.26787 |

Cada método lideró la exactitud en una semilla. Para comparar métodos, restamos el segundo al primero dentro de cada semilla. Una diferencia positiva en exactitud o negativa en pérdida favorece al primero.

| Contraste | 820 (pp) | 821 (pp) | 822 (pp) | Media (pp) | Δ pérdida media | Δ tiempo |
|---|---:|---:|---:|---:|---:|---:|
| Búsqueda · JM con A\* − JM sin búsqueda | +0.09 | −0.36 | +0.21 | −0.020 | −0.006507 | +2.63 % |
| Proyección · JM sin búsqueda − Nesterov desacoplado | +0.06 | +0.22 | −0.32 | −0.013 | −0.000089 | +4.82 % |
| Ambos componentes · JM con A\* − Nesterov desacoplado | +0.15 | −0.14 | −0.11 | −0.033 | −0.006596 | +7.58 % |

- **Búsqueda.** Las dos variantes de JM proyectan el momento. Al activar A\* se modifican las tasas de dos pasos y, con ellas, la contracción efectiva de los pesos. Este contraste mide el efecto total de activar la búsqueda. Para separar la anticipación de la elección inmediata de tasa haría falta un control de un paso.
- **Proyección.** JM sin búsqueda y Nesterov desacoplado comparten la secuencia de tasas y la regla de decaimiento. Bajo estas condiciones, proyectar la dirección ganó en dos semillas y perdió en la media. La desviación estándar de las diferencias fue de 0.277 pp, frente a 0.300 pp para la búsqueda.
- **Coste conjunto.** Para entrenar con este presupuesto escogeríamos Nesterov desacoplado por su tiempo y memoria. La diferencia media de exactitud entre los extremos equivale a unos tres aciertos por cada 10,000 imágenes.

[Contrastes entre los tres métodos](datos/pares.csv) · [Los 18 contrastes del informe del laboratorio, incluidas las referencias históricas](datos/contrastes_informe.csv)

## 3. ¿Cómo evolucionaron la exactitud y la pérdida?

![Las curvas de exactitud de validación casi se superponen. En las últimas épocas JM sin búsqueda termina con menor pérdida media de validación.](validacion.png)

| Método | Exactitud de validación ↑ | Entropía cruzada de validación ↓ | s/época | Pico de memoria (MiB) |
|---|---:|---:|---:|---:|
| JM-ProMo A\* | 92.347 % | 0.25909 | 43.45 | 2,056 |
| JM sin búsqueda | 92.267 % | **0.25473** | 42.34 | 1,670 |
| Nesterov desacoplado | **92.533 %** | 0.26033 | **40.39** | **1,117** |

Las curvas de exactitud casi se superponen. Al final, A\* supera a JM sin búsqueda en 0.080 pp de validación, con una pérdida 0.00436 mayor. En prueba, el orden de esas dos métricas se invierte. La exactitud cuenta aciertos y la entropía cruzada mide cuánta probabilidad recibió la clase correcta. Estas métricas pueden moverse en sentidos distintos. La menor pérdida de prueba de A\* queda como pista para replicar. Por sí sola no demuestra mejor calibración.

El tiempo incluye el entrenamiento y la búsqueda, excluye validación, prueba y guardado. Se promedian las 90 épocas por método y se informa el máximo de memoria asignada por PyTorch. Se conservaron las 270 épocas. La suspensión del equipo correspondió al [ensayo original](../../README.md) con WD 0.0005. Aquí la época más larga duró menos de 47 s. Los tiempos describen estas ejecuciones en una RTX 4060 Ti y pueden variar entre sesiones.

[Medias por época](datos/validacion.csv) · [Resumen sin redondear](datos/resumen.csv)

## 4. Diseño y límites

Se añadieron **seis entrenamientos** a los tres de [JM-ProMo A\* con WD 0.005](../repeticion/README.md). Los tres registros de A\* coinciden con los ya publicados y cuentan una sola vez.

- **Modelo y datos.** ResNet-18 con GroupNorm, 11,173,962 parámetros y CIFAR-10. La partición común contiene 45,000 ejemplos de entrenamiento, 5,000 de validación y 10,000 de prueba. Cada semilla empareja inicialización, lotes y aumentos de imagen.
- **Entrenamiento.** PyTorch 2.7.1+cu128, FP32, lote de 64, 703 actualizaciones por época, 21,090 en total por corrida, momento 0.9 y tasa máxima del calendario base 0.06.
- **Nesterov desacoplado.** El laboratorio calcula el gradiente, multiplica los pesos por `1 − tasa × WD` y aplica SGD con Nesterov y `weight_decay=0` dentro de SGD. El Nesterov original usaba L2 de 0.0005 dentro del momento y alcanzó 92.187 %. La diferencia de +0.050 pp del nuevo control combina un cambio de regla y de coeficiente.
- **JM-ProMo A\*.** Cada 20 actualizaciones, cuando quedan dos lotes en la época, compara pares de factores de tasa entre 0.5, 1 y 2 con una sonda de 24 imágenes de entrenamiento. En 3,159 decisiones la poda evitó completar el 73.17 % de las rutas frente a enumerar las nueve. Ese ahorro se refiere al árbol exhaustivo. Activar A\* costó 2.63 % más tiempo que omitir la búsqueda. [Detalle de las decisiones](../repeticion/datos/busqueda.csv).

**Alcance.** Tres semillas sobre las mismas imágenes dan evidencia exploratoria. No permiten afirmar superioridad ni equivalencia. Se probó 0.005 tras conocer el resultado original. El 90.397 % de AdamW corresponde al estudio anterior y AdamW no recibió un nuevo ajuste en estos controles. El [barrido posterior](../barrido/README.md) dio a los cuatro métodos nueve configuraciones de cinco épocas. El [control 06](../adamw/README.md) añadió seis corridas largas de AdamW y mantuvo las referencias anteriores de JM y Nesterov. Sigue pendiente una confirmación con datos reservados sin consultar.

## 5. Reproducción y auditoría

Desde la raíz del repositorio, el primer comando regenera las cinco tablas de análisis y los contrastes del informe con la biblioteca estándar de Python. El segundo también genera las figuras con Matplotlib.

```bash
python jm_astar/resnet/regularizacion/controles/analizar.py
python jm_astar/resnet/regularizacion/controles/analizar.py --figuras
```

El [análisis](analizar.py) lee [seis historiales nuevos](datos/controles.json.gz), [tres historiales previos de A\*](../repeticion/datos/registros.json.gz) y las [referencias originales](../../datos/corridas.csv). Comprueba las semillas, los pasos, el calendario de decisiones, los tiempos y las métricas finales. Las [figuras](figuras.py) usan las mismas cifras.

Quien conserve el ZIP de resultados puede cotejarlo con el repositorio mediante el comando siguiente, sustituyendo la ruta por la de su copia.

```bash
python jm_astar/resnet/regularizacion/controles/analizar.py --zip "Resultados_WD_controles.zip"
```

Se verificaron la huella del código registrada en la configuración frente al laboratorio publicado, el CSV histórico, los nueve registros JSON, las 270 filas por época y las 18 diferencias del informe. El ZIP de trabajo no es necesario para regenerar las tablas ni las gráficas. La revisión recalculó las métricas de los registros sin volver a entrenar la red.

Para repetir el entrenamiento en Windows, descomprimir el [laboratorio de GPU](../JM_ResNet_Regularizacion_GPU.zip) y seguir su `LEEME.txt`. Ejecutar `01_INSTALAR.cmd`, `02_REPETIR_JM.cmd` y `03_CONTROLES.cmd` en la misma carpeta para reutilizar las tres corridas principales.
