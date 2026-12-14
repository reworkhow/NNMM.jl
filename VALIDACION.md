# Validación de NNMM 0.2.0

La suite completa de la entrega superó **928 de 928 aserciones**, con código de salida 0. Duró 10 min 07 s en Windows con Julia 1.12.6, dos hilos Julia y un hilo OpenBLAS. Se ejecutó `test/runtests.jl` desde un directorio de trabajo temporal con el proyecto extraído de un ZIP limpio. Se usó el entorno de `Manifest-v1.12.toml` y la opción `--compiled-modules=existing`. El panel incluido de 3 534 animales y 1 000 SNP pasó por el lector utilizado por los ajustes. El registro completo se incluye en el ZIP de la entrega.

## Comparación estadística

Los tres ajustes entran por `runNNMM` con tres archivos CSV, una ómica observada y centrada, varianzas conocidas, activación lineal e intercepto ortogonal a la ómica. En el caso de dos caracteres, ambos tienen priors y residuos independientes. La tabla muestra la media y la varianza posterior del peso de la ómica en el primer carácter.

| Modelo | Solución exacta | Histórico, un carácter | Conjunto, un carácter | Conjunto, dos caracteres |
|---|---:|---:|---:|---:|
| RR-BLUP, media | 1,2000 | 1,2053 | 1,2053 | 1,2068 |
| RR-BLUP, varianza | 0,2000 | 0,2107 | 0,2107 | 0,1960 |
| BayesC, media | 1,1530 | 1,1467 | 1,1467 | 1,1573 |
| BayesC, varianza | 0,2463 | 0,2522 | 0,2522 | 0,2450 |

RR-BLUP conservó 2 500 muestras tras 500 de calentamiento. La comprobación adicional de BayesC conservó 4 000 tras 1 000 de calentamiento, con semilla 101 y exclusión fija de 0,4 en ambas conexiones. Para reproducirla se usa el mismo caso público de `test/test_revision_integral.jl`, con `method="BayesC", Pi=0.4, estimatePi=false`. La probabilidad exacta de inclusión en la conexión final es 0,960862. Condicionado a inclusión, el peso sigue una normal con media 1,2 y varianza 0,2. Las 14 comprobaciones de esta ejecución adicional pasaron. El registro BayesC se incluye en el ZIP de la entrega.

## Otras comprobaciones

- GWAS con mapa y efectos permutados, ventanas en fronteras de cromosoma y correlación local parcialmente indefinida.
- Dosis ausentes por matriz, tabla y CSV con ID que conservan ceros iniciales. Comprobación independiente del rechazo de ID repetidos en los scripts de entrenamiento y prueba.
- Ajustes con fenotipos enteramente censurados, imputación, QC y rechazo de clases de prior desconocidas.
- Probabilidades ordinales normalizadas, muestras de categoría y de escala latente, e integración de incertidumbre en predicción no lineal.
- Priors escalares equivalentes, heredabilidad condicional con bloques adicionales y conservación de G en un efecto aleatorio independiente.
- Comparación muestra a muestra del modelo mixto disperso con la solución analítica gaussiana usando el mismo generador.
- La comprobación NumPy de la verosimilitud parcial dio un error de 4,44 × 10⁻¹⁶. El error del Hessiano fue 1,11 × 10⁻¹⁶.

Los hashes identifican los 91 archivos de código, pruebas y configuración de la copia de validación. Al empaquetar se compararon también los demás archivos del candidato con los de la distribución final. [Hashes de fuentes y pruebas](validation/tested-sources.json).

El alcance es la validación de software y de los modelos de referencia descritos. Quedan fuera la matriz completa de versiones de Julia, los benchmarks completos y la convergencia o precisión predictiva en una población ganadera concreta.
