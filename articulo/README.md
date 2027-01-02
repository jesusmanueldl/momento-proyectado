# Límites de la búsqueda A\* con poda exacta para elegir tasas de aprendizaje en redes neuronales

[Leer el artículo en PDF](articulo.pdf) · [Fuente LaTeX](articulo.tex) · [Volver al proyecto](../README.md)

**Jesús Manuel De Dios López** · [ORCID 0009-0003-7965-5471](https://orcid.org/0009-0003-7965-5471) · Enero de 2027

Este manuscrito de investigación reúne los resultados del proyecto JM-ProMo A\*. La versión del repositorio contiene 13 páginas, 5 figuras, 4 tablas numeradas y 2 apéndices. La declaración sobre el uso de inteligencia artificial se encuentra en la página 11. El apéndice B identifica los ensayos procedentes del informe de Claude y las limitaciones de su verificación.

## Material disponible

- [Demostraciones](../jm_astar/teoria/demostraciones.md) y [buscador](../jm_astar/plan.py).
- [Auditoría de las decisiones en Digits](../jm_astar/revision/README.md) y [pérdidas de las nueve rutas](../jm_astar/revision/datos/coste.csv.gz).
- [Controles de ResNet-18](../jm_astar/resnet/regularizacion/controles/README.md) y [comparación con AdamW](../jm_astar/resnet/regularizacion/adamw/README.md).
- [Programa para la figura 4b](sensibilidad.py) y [resultados para los ocho valores de α](sensibilidad.csv).

La [revisión de referencia](https://github.com/jesusmanueldl/momento-proyectado/tree/76278ec65f7c0a6b38c92438961a649371e43ab8) permite consultar la versión de los datos y del método utilizada en el artículo. Los programas y registros por semilla de los cuatro entrenamientos complementarios del apéndice B quedan pendientes de verificación y no se incluyen en esta versión.

## Repetir el análisis de sensibilidad

Desde la raíz del repositorio, con Python 3 y su biblioteca estándar, ejecutar

```bash
python articulo/sensibilidad.py
```

El programa compara la búsqueda podada con la enumeración de nueve rutas en cada uno de los 600 estados para ocho valores de α. Los 4,800 controles reutilizan los estados guardados. El resultado no estima la exactitud de redes reentrenadas con otra función de coste.

La columna `cambia_primera` cuenta las primeras tasas distintas de la elección inmediata. La columna `mejor_omitida` cuenta los estados donde otra continuación de la primera rama elegida tenía menor pérdida final. El ahorro de gradientes se calcula frente a las 1,800 ramas del árbol exhaustivo.

## Compilar el artículo

En la carpeta que contiene `articulo.tex`, usar pdfLaTeX con el soporte de español de Babel. La bibliografía está integrada en el archivo fuente. Las cuatro gráficas vectoriales se encuentran en [figuras](figuras/) y el algoritmo de la figura 1 se compone en LaTeX.

```bash
pdflatex -halt-on-error articulo.tex
pdflatex -halt-on-error articulo.tex
pdflatex -halt-on-error articulo.tex
```

