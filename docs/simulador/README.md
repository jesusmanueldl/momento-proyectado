# Simulador de JM-ProMo A*

[Abrir la demo](https://jesusmanueldl.github.io/momento-proyectado/simulador/) · [Método](../../jm_astar/README.md) · [Resultados de GPU](../../jm_astar/resnet/regularizacion/adamw/README.md)

La página funciona sin servidor ni bibliotecas externas. Para usarla localmente, conserva los archivos de esta carpeta y abre `index.html`. [motor.js](motor.js) calcula las trayectorias y [interfaz.js](interfaz.js) las representa. El simulador calcula los 60 pasos al cambiar las condiciones. Reproducirlos solo mueve el cursor. El mapa muestra los pasos aplicados, la gráfica permite consultar todo el recorrido y la columna final conserva el resultado del paso 60.

## Un ejemplo en el que importa el segundo paso

La demo abre en el paso 20, antes de aplicar el siguiente par. Se eligió expresamente la semilla 32, valle sinuoso, tasa 0.12, WD 0.005 y búsqueda cada 20 pasos para ilustrar una decisión con dos ramas abiertas. Tras «Reiniciar» se vuelve al paso cero. «Próxima búsqueda» lleva al mismo ejemplo.

1. En **Ver A\* · 21 y 22**, pulsa **Desde el inicio** y avanza por las etapas. El primer factor ×1 tiene la menor pérdida inmediata de la sonda, 0.03768641. La primera rama prueba sus tres continuaciones.
2. Su mejor coste es 0.07577545. El factor ×0.5 aún puede ganar, porque su cota 0.07571365 es inferior a ese coste.
3. Gana **×0.5 seguido de ×0.5** con coste 0.07571365. Se evalúan cinco pares. Se omiten la última continuación de ×0.5 y las tres de ×2.
4. Activa **Ver las 9** para revelar los costes de auditoría. Tocar una celda solo inspecciona la ruta. La elección conserva el coste, los desempates, los pesos y la memoria del buscador. La ventaja local en este ejemplo no predice el desempeño medio al entrenar una red.

## Qué representa cada comparación

Todos parten de (−4.6, 2.1) y usan el mismo ruido aditivo de gradiente por actualización, la misma función limpia y decaimiento desacoplado. La sonda es una traslación fija de la función dentro de cada decisión. El generador determinista toma su semilla del panel. El mapa ajusta su encuadre y escala de color al recorrido. Las coordenadas x e y tienen la misma escala. Para comparar valores entre terrenos o configuraciones usa la tabla o el CSV.

- JM-ProMo A\* y JM sin búsqueda usan la proyección de [torch_opt.py](../../jm_astar/torch_opt.py). El segundo elimina la selección de tasas y sigue el calendario base.
- Nesterov desacoplado permite comparar la dirección sin proyectar con JM sin búsqueda, manteniendo la misma contracción de pesos. La referencia Nesterov del estudio original de GPU tenía L2 acoplada.
- AdamW usa correcciones de sesgo y permite separar su tasa. La tasa de AdamW empieza separada. La casilla de tasa común permite comparar ambos escenarios. Los optimizadores pueden necesitar tasas óptimas distintas.
- El calendario es `η(t) = η₀ (1 + cos(πt/60)) / 2` para t de 0 a 59. A\* modifica la tasa de cada uno de los dos pasos elegidos y por tanto también su decaimiento. Hay 60 actualizaciones por método, con distinto coste de cálculo.

Los recuentos de A\* excluyen la enumeración de control que realiza la página para auditar cada decisión. Las cifras reales al pie proceden del [control 06 de AdamW](../../jm_astar/resnet/regularizacion/adamw/datos/resumen.csv), del [estudio inicial de GPU](../../jm_astar/resnet/datos/resumen.csv), los [controles](../../jm_astar/resnet/regularizacion/controles/datos/resumen.csv) y el [estudio de activación](../../jm_astar/activacion/README.md). Estas tablas son fijas. El CSV descargable contiene exclusivamente simulaciones, con las cuatro trayectorias y el estado inicial de cada una.

## Ajuste didáctico de AdamW

Al abrir la página, JM y Nesterov conservan 0.12. Para evitar imponer ese valor a AdamW, se eligió una tasa inicial por terreno mediante 25 candidatos de 0.02 a 0.50 con incremento 0.02. El criterio fue la menor media de la pérdida limpia al paso 60 en las semillas 100 a 149, WD 0.005. En caso de empate se conserva la tasa menor. Las semillas 200 a 249 se reservaron para una comprobación descriptiva. La semilla 32 del ejemplo quedó fuera de ambas series.

| Terreno | Tasa de AdamW | Pérdida media a 0.12 en la comprobación | Pérdida media con la tasa elegida |
|---|---:|---:|---:|
| Valle sinuoso | 0.38 | 0.259055 | 0.003472 |
| Valle estrecho | 0.36 | 0.162617 | 0.007610 |
| Mínimos locales | 0.48 | 0.359357 | 0.298820 |

Se ajustó AdamW para ilustrar la sensibilidad de los pasos. Los otros métodos conservan el ejemplo original. Las curvas no constituyen un concurso con el mismo presupuesto de ajuste. Estas tasas pertenecen a las funciones sintéticas de esta página. Al cambiar el WD no se vuelve a calibrar la sugerencia. La opción de tasa compartida y el control manual siguen disponibles.

Para recalcular la tabla ejecutar `node docs/simulador/ajuste.cjs` desde la raíz.

## Pruebas reproducibles

Desde la raíz del repositorio, con Node.js 18 o posterior, Python y NumPy instalados, ejecutar

```sh
node tests/simulador.cjs
python -m unittest discover -s tests -p "test_simulador.py"
```

- [Pruebas de JavaScript](../../tests/simulador.cjs). Tres terrenos, tres frecuencias, cinco tasas, cuatro coeficientes WD y veinte semillas (0 a 19). Las **25,200 decisiones** de 3,600 configuraciones coincidieron con la enumeración de nueve rutas. En 1,379 decisiones se abrió más de una rama. Se verifican también gradientes por diferencias finitas, empates, estado tras el par, repetibilidad y tasa de AdamW.
- [Contraste con Python](../../tests/test_simulador.py). En 48 configuraciones del valle sinuoso se reproducen las cuatro trayectorias con el ruido generado por JavaScript. Se contrasta la selección de factores, las ramas y las rutas con [plan.buscar](../../jm_astar/plan.py). Se comparan pesos, memoria de primer orden y pérdida en cada paso con tolerancias relativa de 1e−9 y absoluta de 1e−10. Este control compara implementaciones, sin volver a entrenar ResNet-18.
