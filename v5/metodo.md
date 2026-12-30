# JM-ProMo · Dirección, longitud y señal temporal

[Resultados de V5](README.md) · [Implementación](../jm_promo.py) · [Reglas anteriores](../docs/metodo.md)

## 5.0. Igualar la norma para comparar direcciones

Representemos el gradiente del lote por $g$, el momento anterior por $v$ y su coeficiente por $\mu\in[0,1)$. Escribamos $c=1+\mu$. Sean $u$ la proyección de $v$ sobre el semiespacio $g^\top u\ge0$ y $w$ su proyección sobre la intersección de las restricciones por bloque $g_i^\top w_i\ge0$. Las dos direcciones originales antes del decaimiento son

$$
a=cg+\mu^2u,\qquad \ell=cg+\mu^2w.
$$

Desde los mismos pesos y la misma memoria se definen cuatro posibilidades.

| Dirección | Norma global | Norma por capa |
|---|---|---|
| Global | V4.1, $a$ | Escala, $a\|\ell\|/\|a\|$ |
| Por capa | V5.0, $b=\ell\|a\|/\|\ell\|$ | V4.4, $\ell$ |

En la tabla, «norma por capa» es la norma total que resulta de la proyección por capa. El reescalado usa un único factor para toda la red. En caso de norma cero la implementación evita la división. Se almacena $v'=\mu v+g$. Los pesos se actualizan con $\theta'=(1-\eta\lambda)\theta-\eta d$. Igualar $\|d\|$ no iguala la longitud del desplazamiento si se añade decaimiento.

## Proposición local

Para $g\ne0$, bloques disjuntos que cubren el vector, las proyecciones anteriores y aritmética exacta,

$$
\|b\|=\|a\|,\qquad g^\top b\ge g^\top a>0.
$$

Por tanto, el coseno con el gradiente del lote tampoco disminuye. Esto refuerza la [identidad de V4.4](../docs/metodo.md) porque elimina la diferencia de norma del argumento.

**Demostración.** El conjunto admisible por bloques está contenido en el global. En cada proyección la corrección es ortogonal a la parte conservada, por construcción de los semiespacios homogéneos. Como la distancia de $v$ al conjunto más pequeño es al menos la distancia al grande, $\|w\|^2\le\|u\|^2$. Definamos

$$
A=g^\top a,\quad S=\|a\|^2,\quad
D=g^\top(\ell-a),\quad R=\mu^4(\|u\|^2-\|w\|^2).
$$

Se tiene $A\ge c\|g\|^2>0$. La identidad previa da $D\ge0$. También $R\ge0$. Al desarrollar cuadrados,

$$
\|\ell\|^2=S+2cD-R,\qquad
S-cA=c\mu^2g^\top u+\mu^4\|u\|^2\ge0.
$$

De ahí se sigue

$$
S(1+D/A)^2-\|\ell\|^2
=2D(S/A-c)+S(D/A)^2+R\ge0.
$$

Como $A+D>0$, tomar raíces y multiplicar por $A/\|\ell\|$ da el resultado. Es estricto si $D>0$ o $R>0$. Para $g=0$ ambas direcciones coinciden. En [las pruebas](../tests/test_jm_promo.py) se comprueba el desarrollo con 2,000 estados aleatorios y cuatro valores de momento. La derivación es la justificación matemática, las pruebas detectan errores de implementación.

La desigualdad compara derivadas direccionales del lote que generó el gradiente. Nada exige que el gradiente de una segunda muestra tenga el mismo producto interno, ni que un paso finito mejore la exactitud.

## 5.1. Decidir con información del paso anterior

La dirección candidata es $d(\alpha)=a+\alpha(b-a)$ para $\alpha\in\{0,1\}$. Si se relaja el selector a un escalar continuo y se mantienen fijos los pesos de entrada y la memoria, la derivada de la siguiente pérdida respecto a la mezcla anterior es

$$
\frac{\partial L_{t+1}(\theta_{t+1})}{\partial\alpha_t}
=-\eta_t\,g_{t+1}^\top(b_t-a_t).
$$

Dos candidatos que parecían distintos en el lote original pueden ser prácticamente iguales para el siguiente. V5.1 usa la señal normalizada **después** de haber ejecutado la acción. Es una derivada local respecto a una mezcla hipotética y depende del punto visitado. No se deriva a través de toda la trayectoria. La normalización descarta la magnitud y la tasa.

1. Obtener el gradiente actual. Si el paso anterior dejó una diferencia utilizable y el gradiente tiene norma positiva, calcular $z_t=\cos(g_t,b_{t-1}-a_{t-1})$ y $s_t=0.9s_{t-1}+0.1z_t$. En otro caso conservar el valor. La señal inicial es cero.
2. Calcular las direcciones actuales. Se considera oportunidad si $\|b_t-a_t\|>32\,\epsilon_{\rm máquina}\|a_t\|$. Elegir $b_t$ en una oportunidad solo si $s_t>0$. En otro caso usar $a_t$.
3. Guardar la diferencia unitaria únicamente para el paso siguiente si hubo oportunidad y tasa positiva. Mantener la memoria de momento sin proyectar.

La regla requiere un gradiente por paso. Conserva hasta dos vectores y un escalar de decisión, además de contadores para el análisis. El control **Alterno** elige por capa en las oportunidades impares y global en las pares. V5.1 y V5.0 son independientes de AdamW y A*. La búsqueda A* sigue operando sobre V4.1 en este experimento.

## Qué se puede atribuir a la propuesta

- [Baydin et al., Online Learning Rate Adaptation with Hypergradient Descent](https://arxiv.org/abs/1703.04782) estudian derivadas entre pasos para ajustar tasas. Aquí la variable es una mezcla de dos direcciones de igual norma y se usa el signo de una media de cosenos.
- [Liang et al., Cautious Optimizers](https://arxiv.org/abs/2411.16085) estudian concordancia entre gradiente y actualización. JM-ProMo emplea semiespacios por bloque y una señal diferida para escoger entre dos opciones.
- [Yu et al., Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782) proyectan gradientes entre tareas. El conflicto estudiado aquí se da entre memoria y gradiente de una misma tarea.
- [Wu et al., Understanding Short-Horizon Bias in Stochastic Meta-Optimization](https://arxiv.org/abs/1803.02021) motivan separar beneficio local y rendimiento final.

Lo que puede examinarse en este repositorio es la combinación concreta de proyección, normalización y decisión temporal, la desigualdad y sus controles experimentales. La revisión no permite afirmar prioridad mundial, convergencia ni una mejora general sobre otros optimizadores.
