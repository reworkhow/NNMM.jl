# NNMM 0.2.0

## Elección de motor e interpretación genética

Para comparar uno y varios caracteres con los mismos priors, especifica `engine=:joint` en las dos llamadas a `runNNMM`. `engine=:auto` conserva la selección histórica: el motor clásico para un carácter final y el conjunto para varios. La comprobación analítica incluida en `test/test_revision_integral.jl` ajusta tres modelos desde CSV mediante la interfaz pública.

En el motor conjunto, los grados de libertad de `Equation.df_G` y `df_R` describen el prior marginal de cada varianza. Para una covarianza completa de dimensión d se usa ν = df + d − 1. En dimensión uno, activar o desactivar la restricción diagonal da el mismo prior. Un ajuste anterior con matrices completas puede producir resultados distintos al repetirse con esta versión. El constructor de bajo nivel `CovariancePrior(df=...)` continúa recibiendo los grados de libertad de la distribución especificada directamente.

Con activación lineal, `total_genetic` suma las contribuciones mediada y directa de los marcadores en cada muestra posterior. `genetic_scope=:marker_effects` identifica ese alcance. `marker_heritability_conditional` usa la población de referencia elegida y condiciona a los bloques aleatorios adicionales. Cuando existen esos bloques, `heritability` devuelve `nothing`: para obtener una heredabilidad marginal hay que especificar qué componentes son aditivos y cuáles son ambientales. `response_scale` indica la escala de cada carácter en el resumen del ajuste.

El resultado `mediation_prior_dependent` señala la combinación de un nodo ómico enteramente latente y una conexión genómica directa. En el caso lineal, distintos A y D pueden producir el mismo A·W + D. Las inferencias sobre cada vía dependen de las restricciones y de los priors. Para activaciones no lineales, el resumen conjunto ofrece el score `genotypic_score_NonLinear` calculado a partir de los marcadores y pesos. Puede contrastarse con el resultado histórico de igual nombre en un modelo con el mismo diseño, escalas y predicción genética basada en marcadores. `genotipico_esperado` integra la activación sobre el residuo ómico e incorpora el diseño ómico ajustado.

## Predicción e imputación

La entrada conjunta por archivos incluye en QC, MAF e imputación los animales que aportan información únicamente por un intervalo de censura. Los límites siguen el orden de ID de la matriz genotípica. `predictNNMM` conserva las medias de dosis del entrenamiento, incluso sin centrar los SNP, y las utiliza para imputar `missing` y el centinela del ajuste. La predicción admite SNP reordenados con nombres únicos. Los ID de los archivos de candidatos se leen como texto.

Para respuestas ordinales, `predictive_samples` contiene categorías 1,…,K. `category_probabilities[nombre]` es una matriz animales × categorías. `conditional.mean` da la esperanza del código de categoría y `liability_predictive_samples` conserva las realizaciones continuas cuando hay caracteres ordinales. En un panel mixto, las columnas gaussianas y censuradas mantienen su escala continua.

Para activaciones no lineales y ómicas ausentes, `conditional` integra la media sobre las ómicas desconocidas. Si hay respuestas gaussianas auxiliares, se usa muestreo condicional por rechazo. `integration_draws` controla las realizaciones internas por muestra posterior (64 por defecto cuando se necesitan). Sin fenotipos auxiliares ni ordinales se emplea cuadratura marginal. `predictive_samples` conserva la variación individual de las ómicas y el residuo fenotípico. Las respuestas ordinales o censuradas observadas como auxiliares durante la predicción siguen requiriendo un muestreador específico.

## GWAS por ventanas

El mapa, las cabeceras de efectos y el diseño genotípico se alinean por identificador SNP. El mapa debe cubrir todos los marcadores ajustados y puede contener otros marcadores retirados por QC. Los identificadores deben ser únicos. Las ventanas físicas son intervalos semiabiertos [inicio, fin). Un SNP en la frontera inicia la ventana siguiente. Las ventanas deslizantes empiezan en cada posición distinta del cromosoma y se truncan al llegar a su final. Si se solicita un ancho entero sin mapa, las coordenadas representan índices de marcador empezando por cero.

`estimate_cor` y `std_cor` resumen las muestras en las que ambas varianzas locales son positivas. `probability_undefined` recoge la proporción de muestras con correlación indefinida. Si no hay muestras definidas, el resumen de correlación devuelve NaN.

## Cambios de implementación

- Ambas capas del motor clásico comparten la inicialización BayesL y el traductor de efectos aleatorios. Un efecto independiente conserva su G declarada. Se validan los nombres de clases de `class_priors`.
- Se retiró la rama inaccesible de Metropolis para activaciones personalizadas y un conversor interno sin llamadas.
- El modelo mixto por registros usa la precisión residual por bloques en formato disperso. Se evita la matriz residual densa de orden registros × caracteres. La precisión de los propios coeficientes puede seguir siendo densa.
- Los dos ejemplos de entrenamiento y prueba comparten la lectura y la comprobación de IDs de texto. El ejemplo simple conserva las ómicas medidas de los candidatos y excluye sus fenotipos finales.
- El lector genotípico evita el despacho ambiguo de `findall` que bloqueaba los ajustes con el panel de 3 534 animales en Julia 1.12. El checkpoint reconoce los manifiestos específicos de versión.

El ZIP incluye `Project.toml` y el manifiesto de Julia 1.12 utilizado para validar la entrega. Desde la carpeta del paquete, `julia --project=. -e 'using Pkg; Pkg.instantiate()'` prepara las dependencias. La validación local y sus límites se detallan en [VALIDACION.md](VALIDACION.md).
