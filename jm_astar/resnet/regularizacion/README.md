# ResNet-18 · Auditoría del decaimiento de pesos

[Estudio en GPU](../README.md) · [Cálculo](auditar.py) · [Datos por semilla](retencion.csv) · [Repetición en Windows](JM_ResNet_Regularizacion_GPU.zip)

**Repetición principal completada.** En la [prueba de ResNet-18 con decaimiento 0.005](repeticion/README.md), JM-ProMo A\* mejoró en las tres semillas y alcanzó 92.203 % de exactitud. Los [controles ya completados](controles/README.md) dieron 92.223 % para JM sin búsqueda y 92.237 % para Nesterov desacoplado. El [barrido de 36 configuraciones y el diagnóstico de GPU](barrido/README.md) también se completaron. La nueva [regla de lectura de la poda](barrido/inferencia.md) permite analizar los registros de 30 épocas. Los porcentajes de retención que siguen miden contracción de un peso aislado y se conservan como diagnóstico previo.

La referencia Nesterov (92.187 % de prueba) y JM-ProMo A\* (90.543 %) utilizaron la misma tasa máxima de 0.06 y el mismo coeficiente nominal de 0.0005. En Nesterov, PyTorch agrega la penalización L2 al gradiente antes de acumular el momento. En JM-ProMo la contracción se aplica directamente al peso. **El contraste de 1.643 puntos mezcla el efecto de la dirección, la búsqueda y la regularización.** Tampoco permite atribuir a A\* la diferencia frente a AdamW.

![Evolución de un peso sin gradientes de datos. Con el calendario original, Nesterov conserva cerca de 4 % del peso inicial y JM-ProMo A* cerca de 73 %.](retencion.png)

## Qué se verificó

Se inicia un parámetro en 1, con memoria cero. En las 21,090 actualizaciones se proporciona un gradiente de datos explícitamente igual a cero. Un gradiente ausente podría hacer que el optimizador omitiese el paso. Se conserva el calendario original de calentamiento y coseno. En las filas de A\* se reutilizan las 1,053 decisiones de cada una de las tres semillas, con los dos factores elegidos en cada par. No se ejecuta una búsqueda sobre una red con gradientes nulos.

| Actualización simulada | Coeficiente | Peso restante |
|---|---:|---:|
| Nesterov con L2 y momento 0.9 | 0.0005 | 4.077 % |
| AdamW, tasa máxima 0.0018 | 0.01 | 82.562 % |
| JM sin búsqueda | 0.0005 | 72.660 % |
| JM-ProMo A\*, factores originales fijos | 0.0005 | 73.184 % |
| JM sin búsqueda, escenario propuesto | 0.005 | 4.101 % |
| JM-ProMo A\*, factores originales fijos, escenario propuesto | 0.005 | 4.406 % |

Al multiplicar por diez el coeficiente de JM, el resultado simulado se aproxima al de Nesterov. Con los factores de A\* congelados harían falta valores entre 0.005116 y 0.005129 para igualar solo el valor terminal. El ensayo usa **0.005** como hipótesis simple, común a las tres semillas, y deja que la búsqueda vuelva a decidir. En entrenamiento, las nuevas decisiones, los gradientes de datos y la memoria modificarán las trayectorias.

### De dónde sale el factor diez

Con decaimiento desacoplado y gradiente de datos cero la retención es $R=\prod_t(1-\eta_t\lambda)$. En el Nesterov del laboratorio, con $v_0=0$, la recurrencia usada por el diagnóstico es

$$
g_t=\lambda w_t,\quad v_{t+1}=\mu v_t+g_t,\quad
w_{t+1}=w_t-\eta_t(g_t+\mu v_{t+1}).
$$

Cuando el peso cambia lentamente, $v_{t+1}$ se aproxima a $\lambda w_t/(1-\mu)$. Por ello el término que multiplica la tasa se aproxima a $\lambda w_t/(1-\mu)$. Para $\mu=0.9$ el multiplicador es 10. La tabla usa la recurrencia completa.

Otra forma de cuantificar el efecto es la intensidad acumulada $-\log R$. Para Nesterov es 3.1998. La media para JM-ProMo A\* con los factores históricos es 0.3122. Su razón es 10.25. **Ese factor corresponde al diagnóstico de contracción**, sin una equivalencia general con la fuerza de regularización durante el aprendizaje, la norma real de la red o la exactitud. La columna final de [retencion.csv](retencion.csv) resuelve por bisección el coeficiente desacoplado que igualaría el valor terminal en cada calendario. No sirve para elegir directamente la regularización de AdamW.

## Protocolo de repetición

Ejecutar [el paquete independiente](JM_ResNet_Regularizacion_GPU.zip) junto a la carpeta original `JM_ResNet_GPU`. El paquete incluye la tabla histórica, el mismo código de red y optimizador, los scripts y las pruebas. Con el entorno anterior disponible, ejecutar `02_REPETIR_JM.cmd`. Si no existe, ejecutar antes `01_INSTALAR.cmd`. Los resultados se guardan en otra carpeta. El proceso solicita a Windows evitar la suspensión por inactividad mientras se ejecuta.

1. **Contraste principal completado.** Repetir JM-ProMo A\* con decaimiento 0.005, sin modificar tasa máxima, calendario, momento, partición, sonda, lotes, semillas ni presupuesto. Comparar por semilla con JM-ProMo A\* original. Reportar la diferencia de exactitud de prueba en la época 30, la entropía cruzada y las diferencias frente a las referencias históricas. Comprobar los resultados individuales, incluida cualquier pérdida. El conjunto de prueba ya fue observado y la comparación será exploratoria.
2. **[Controles completados](controles/README.md).** `03_CONTROLES.cmd` reutiliza la prueba principal y agrega tres corridas de JM sin búsqueda y tres de Nesterov con decaimiento desacoplado. Todos usan 0.005 y tasa máxima 0.06. JM sin búsqueda y Nesterov desacoplado comparten además la secuencia exacta de tasas. Su diferencia permite estudiar la proyección. Comparar los dos JM estima el efecto de activar la búsqueda, incluidos los cambios de tasa que también alteran la contracción. El Nesterov desacoplado es un control nuevo y se identifica por separado.
3. **[Ajuste completado](barrido/README.md).** `04_AMPLIAR_TASAS.cmd` compara 3 tasas × 3 coeficientes × 4 métodos en validación, cinco épocas con semilla 810. Incluye una tasa por encima de los máximos originales. Prueba AdamW con tasas 0.0006, 0.0018 y 0.0036 y decaimientos 0.01, 0.05 y 0.15. Los demás usan tasas 0.02, 0.06 y 0.12. Nesterov con L2 usa 0.0001, 0.0005 y 0.001. Ambos JM usan 0.0005, 0.005 y 0.01. Selecciona por menor CE de validación, sin evaluar prueba ni cambiar la comparación principal. Un ajuste corto no establece el mejor valor a 30 épocas.

4. **Diagnóstico completado.** `05_DIAGNOSTICO.cmd` ejecutó dos pasos por método en una RTX 4060 Ti con imágenes aleatorias. El [registro de la comprobación](barrido/datos/diagnostico.csv) se conserva aparte de las mediciones de CIFAR-10.

5. **[Control 06 completado](adamw/README.md).** AdamW pasó de 90.397 % a 91.750 % al subir WD de 0.01 a 0.15 con tasa 0.0018. Con tasa 0.0036 y WD 0.15 alcanzó 91.783 %.

La [mejora observada](repeticion/README.md) respalda que JM es sensible al decaimiento con este calendario. Para atribuir la brecha original exclusivamente a una causa se necesitarían más controles. El resultado anterior de +0.040 puntos para A\* frente a JM sin búsqueda sigue siendo el medido con 0.0005 en ambos.

## Alcance de las ideas sobre dirección

Se conserva el optimizador de dos pasos. Las direcciones alternativas quedan fuera de este ensayo para evitar modificar simultáneamente dos factores. La separación entre dirección y longitud tiene antecedentes en el [grafting de Agarwal y colaboradores](https://arxiv.org/abs/2002.11803). El [sesgo de horizonte corto estudiado por Wu y colaboradores](https://arxiv.org/abs/1803.02021) es una hipótesis relevante. El estudio de ResNet no identifica ese mecanismo. Ampliar el conjunto de acciones mantendría la cota de coste con el mismo objetivo y pérdidas no negativas, siempre que cada rama conserve su estado y se respeten los desempates. Para anticipar 50 pasos no es obligatorio enumerar todas las acciones futuras. También se podrían comparar continuaciones fijas desde cada decisión inicial.

## Reproducción del diagnóstico

Desde la raíz del repositorio, ejecutar

```bash
python jm_astar/resnet/regularizacion/auditar.py
python jm_astar/resnet/regularizacion/auditar.py --torch
python jm_astar/resnet/regularizacion/figura.py
```

El primer comando usa solo Python y los [factores registrados](../datos/decisiones.csv.gz). El segundo contrasta los diez cálculos escalares con PyTorch 2.7.1 en CPU, FP64, con tolerancia relativa de 1e−11. JM ejecuta `step()` a las tasas reconstruidas. Se verifica así el decaimiento con los factores fijados. La figura requiere Matplotlib. [Trayectorias completas](trayectorias.csv) · [Regularización desacoplada, Loshchilov y Hutter](https://openreview.net/forum?id=Bkg6RiCqY7)
