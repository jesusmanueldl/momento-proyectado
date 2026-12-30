# Cómo reproducir el estudio de activación de JM-ProMo A*

Ejecutar desde la raíz del repositorio, con un entorno virtual de Python 3.12 y sin la opción `-O`. El análisis de las tablas ya publicadas requiere solo las dependencias de la raíz. Las verificaciones usan `assert`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m jm_astar.activacion.analizar --out jm_astar/activacion/datos
```

Para entrenar de nuevo se necesita además el archivo de [MNIST 5k distribuido con mlxtend](https://rasbt.github.io/mlxtend/user_guide/data/mnist_data/). Solo se lee el CSV del paquete. Se valida la huella del archivo comprimido antes de usarlo. No se descarga código de entrenamiento adicional desde el programa.

```bash
python -m pip install --no-deps mlxtend==0.25.0
python -m jm_astar.activacion.ensayo --jobs 5
python -m jm_astar.activacion.auditar --jobs 5
python -m jm_astar.activacion.serie
python -m jm_astar.activacion.analizar
```

La salida por defecto es `replica/activacion`, separada de los resultados publicados. Cada módulo acepta `--out`. La misma carpeta debe usarse en toda la secuencia. Se puede repetir la auditoría sobre los datos publicados copiando los dos archivos de entrenamientos originales a una carpeta nueva y pasando esa ruta a `--out`. Los estudios de tiempo se deben ejecutar de forma consecutiva, sin otras cargas deliberadas.

## Qué queda registrado

| Archivo | Interpretación |
|---|---|
| [cpu.csv.gz](datos/cpu.csv.gz) | 1,440 entrenamientos en cinco procesos, con límite de CPU por hilo |
| [steps.csv.gz](datos/steps.csv.gz) | 1,440 entrenamientos de 240 pasos en cinco procesos |
| [serie.csv.gz](datos/serie.csv.gz) | Control posterior de 600 evaluaciones en un proceso con tasas y semillas de la primera medición de CPU |
| [bloques.csv.gz](datos/bloques.csv.gz) | 500 pares de bloques simulados desde el mismo estado a pasos fijos. La auditoría también repite las 600 evaluaciones fijas |
| [resumen.csv](datos/resumen.csv) y [detalle.csv](datos/detalle.csv) | Medias globales y por pliegue, tasas elegidas y extremos de pasos |
| [contrastes.csv](datos/contrastes.csv) y [pliegues.csv](datos/pliegues.csv) | Diferencias de la regla por conflicto frente a cada control. Los extremos son mínimo y máximo entre pliegues |
| [diagnostico.csv](datos/diagnostico.csv), [senal.csv](datos/senal.csv), [posicion.csv](datos/posicion.csv) y [bloques_pliegues.csv](datos/bloques_pliegues.csv) | Efectos locales y desgloses por señal, posición y pliegue |
| [omisiones.csv](datos/omisiones.csv) | Sensibilidad del signo de las medias al retirar un pliegue por vez |
| [limites.csv](datos/limites.csv) | Máximos retrospectivos explicados en la [nota matemática](metodo.md) |

En los registros, `acc` es una fracción, `pp` se expresa en puntos porcentuales y `ce` es entropía cruzada media con logaritmo natural. `plans` cuenta pares evaluados con búsqueda o dos decisiones inmediatas. `early` cuenta pares al comienzo del bloque. `extra_grad` mide gradientes adicionales, descontando los pasos ejecutados. `probes` cuenta evaluaciones de la sonda. `cpu_ms` usa el tiempo de CPU del hilo que entrena. Los índices de pliegue en los CSV van de 0 a 4, las etiquetas de las figuras de 1 a 5.

## Comprobaciones y límites

- Entorno original en Linux x86-64, Intel Xeon Platinum 8573C, Python 3.12.16, NumPy 2.3.5 y un hilo de BLAS por proceso. Se usa doble precisión y el mismo código de modelos NumPy para todos. La prueba de velocidad compara estas implementaciones concretas.
- Se comparten índices y orden de lotes para cada semilla. Se prepara la secuencia de índices antes del reloj. El reloj incluye la extracción de lotes, los gradientes, la búsqueda y la actualización de pesos. Excluye lectura de datos, inicialización y evaluación final. Una actualización o par en curso puede rebasar el límite. Siempre se conservan las filas originales, incluidos los excesos.
- El presupuesto fijo en CPU no equivale al tiempo de pared de un usuario. Los pasos por segundo y los resultados del ensayo de tiempo pueden cambiar por hardware, carga y librerías. El control en serie prueba sensibilidad a esas condiciones y reutiliza las tasas. Es distinto de reajustar el optimizador en el segundo entorno.
- Se cotejan los índices y sondas con el generador histórico. Las 600 corridas de prueba a 240 pasos se vuelven a entrenar y se comparan métricas y contadores con tolerancia inferior a $10^{-9}$. En cada par de bloques se cotejan todos los parámetros y el momento de la rama efectivamente elegida con el estado original a tolerancia absoluta y relativa de $10^{-10}$. El reloj queda fuera de esas pruebas de igualdad.
- Solo las observaciones de entrenamiento intervienen en las decisiones. La validación escoge la tasa antes de prueba y se reutiliza en un diagnóstico local retrospectivo. Los 500 bloques son mediciones dependientes agrupadas en 100 trayectorias. Las diez semillas comparten los datos de cada pliegue y las dos pruebas de CPU comparten semillas. El filtro de adopción es una regla descriptiva, sin valor de prueba de significación.
