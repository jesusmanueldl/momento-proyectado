# Reproducir los resultados

[Inicio](../README.md) · [Protocolo](../protocolo.md) · [Método](metodo.md)

## Preparación

Se usó Linux, Python 3.12.16, NumPy en doble precisión y CPU Intel Xeon Platinum 8573C. El [archivo de versiones](../requirements.txt) fija las cinco dependencias principales. Los datos vienen con scikit-learn o se generan localmente. No se necesitan GPU, credenciales ni servicios de datos.

```bash
git clone https://github.com/jesusmanueldl/momento-proyectado.git
cd momento-proyectado
python -m venv .venv
```

Activa el entorno con `source .venv/bin/activate` en Linux o macOS, o con `.\.venv\Scripts\Activate.ps1` en PowerShell. En Windows también puedes usar `.\.venv\Scripts\python.exe` en lugar de `python` sin activar el entorno.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python ejemplo.py
```

## Tres niveles de reproducción

### 1. Regenerar las tablas y figuras

```bash
python analizar.py --out resultados --fig figuras
```

Usa los CSV publicados y sobrescribe solo los tres resúmenes y las tres imágenes. Comprueba el número de corridas, la selección de tasas en validación, la separación de semillas y la coherencia de los controles con la prueba original. Ejecuta Python sin la opción `-O` para mantener las comprobaciones.

### 2. Repetir los experimentos a 240 pasos

```bash
python experimento.py --mode steps --out replica --jobs 5
python verificar.py --out replica
```

La segunda ejecución en el mismo entorno reprodujo exactamente las 1,750 filas de ajuste y las 625 de prueba, excluyendo `cpu_s`. El verificador admite pequeñas diferencias de redondeo entre equipos. Si falla, revisa las versiones, la biblioteca BLAS y las tasas elegidas. No sustituyas la referencia con la réplica.

### 3. Completar el estudio con el presupuesto de CPU y los controles

Después del nivel 2, ejecuta lo siguiente. Para empezar desde cero en este nivel, cambia `--mode cpu` por `--mode all`.

```bash
python experimento.py --mode cpu --out replica --jobs 5
python mecanismo.py --out replica --jobs 3
python control.py --out replica --jobs 4
python analizar.py --out replica
```

Los nuevos CSV quedan en `replica/` y las gráficas en `replica/figuras/`. Se puede reducir `--jobs` a 1 en equipos con poca memoria. El análisis completo necesita los dos presupuestos y ambos controles. Cada nueva corrida reemplaza los archivos correspondientes del directorio elegido.

## Diseño experimental

| Tarea | Ejemplos | Entrada | Clases |
|---|---:|---|---:|
| Dígitos, MLP y CNN | 1,797 | imágenes de 8 × 8 | 10 |
| Wine, MLP | 178 | 13 variables | 3 |
| WDBC, MLP | 569 | 30 variables | 2 |
| Sintético, MLP | 3,000 | 32 variables | 5 |

El generador sintético usa 16 variables informativas, 8 redundantes, dos grupos por clase, separación 1.3, `flip_y=0.05` y semilla 90501. El MLP tiene una capa oculta de 64 unidades tanh. Se ajusta la estandarización solo con el entrenamiento. La CNN usa entradas en [−1, 1], ocho filtros 3 × 3, ReLU, agrupación media 2 × 2 y una capa lineal. Tiene 810 parámetros. Ambas redes usan entropía cruzada con softmax. [Modelos y gradientes](../modelos.py).

1. Se separan cinco pliegues estratificados de prueba con semilla 90502. Se reserva el 25 % del resto para validación con semilla 90503 más el índice de pliegue, de 0 a 4. Proporciones aproximadas de 60/20/20.
2. En cada pliegue y presupuesto se selecciona por método la tasa de menor pérdida media de validación con semillas 30 y 31. Para AdamW se prueban `0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2`. Para los demás, `0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0`. Algunas tasas ganadoras están en el extremo de la cuadrícula.
3. Se evalúan las semillas 110 a 114 desde cero. Cada combinación de semilla, pliegue y tarea comparte inicialización y secuencia de lotes entre métodos. Se muestrean 64 ejemplos con reemplazo. Cada 20 pasos se apartan 24 ejemplos como sonda y se excluyen de los dos lotes siguientes en todos los métodos. Solo A* usa esas sondas para decidir durante el entrenamiento principal.
4. El calendario coseno multiplica la tasa inicial por $(1+\cos(\pi u))/2$, con $u=t/240$ o la fracción de tiempo consumida. Momento 0.9 y decaimiento desacoplado 0.01 sobre pesos y sesgos. AdamW usa coeficientes 0.9 y 0.999, corrección de sesgo y épsilon de $10^{-8}$.
5. El ensayo a 160 ms añade 350 ajustes y 125 pruebas, solo para la CNN. Se mide `time.thread_time()` en el bucle de actualización con BLAS limitado a un hilo por proceso. Se incluye la búsqueda y se excluyen la preparación de lotes y la evaluación final. Se termina el paso iniciado, por lo que el tiempo puede superar ligeramente 160 ms. Cambiar de equipo puede alterar tasas, pasos y resultados.
6. Se promedian cinco semillas en cada pliegue y los cinco pliegues con igual peso. Las 25 corridas por celda tienen el mismo peso con este diseño equilibrado. Los conjuntos de entrenamiento entre pliegues se solapan. No se interpretan las 25 corridas como 25 pruebas independientes.

## Cómo leer los archivos

| CSV en [resultados](../resultados/) | Contenido |
|---|---|
| `ajuste_steps`, `ajuste_cpu` | Una fila de validación por tasa, semilla, método, tarea y pliegue. |
| `prueba_steps`, `prueba_cpu` | Métricas finales de prueba con la tasa elegida. `acc` y `f1` son proporciones, `ce` es la entropía cruzada media y `cpu_s` son segundos. `changes` cuenta discrepancias con la acción inmediata en los estados visitados por A*. |
| `resumen` | Medias por presupuesto, tarea y método. `Astar` significa V4.1 con búsqueda. |
| `por_pliegue`, `criterio` | Diferencias V4.4 menos V4.1. `acc` es una fracción y `delta_pp` está en puntos porcentuales. Se exige ganar al menos cuatro pliegues, mejorar al menos 0.20 puntos y no aumentar la pérdida media. |
| `mecanismo` | Conflictos, conflictos ocultos, bloques con dirección adversa y error de la identidad. Las métricas finales de V4.4 en este control usan la tasa de V4.1. |
| `sondas` | Diferencia de pérdida V4.4 menos V4.1 en el lote actual y el separado desde el mismo estado. Un valor negativo favorece a V4.4. |
| `control_astar` | Comprobaciones contra enumeración y comparación con selección inmediata usando la tasa de A*. |

El criterio es descriptivo. Los controles de mecanismo y de acción inmediata son exploratorios. Al citar una corrida, incluye el enlace al commit, el presupuesto, la tarea, las versiones y el equipo.
