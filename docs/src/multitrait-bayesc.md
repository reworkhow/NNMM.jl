# Bayes C multicaracter con grupos ómicos

La entrada pública es `runNNMM(layers, equations; bayesc=opciones, ...)`. Con dos o más destinos finales se usa el muestreador conjunto. Las fórmulas de cada grupo definen su diseño fijo. En las fórmulas finales, escribí todos los grupos que alimentan a ambos caracteres. Agregá el nombre de la capa genotípica en ambas fórmulas finales para incluir D. Declarar `covariate=["edad"]` ajusta una pendiente continua. Los demás términos ambientales se codifican como factores.

```julia
grupos = Dict("met"=>["m1","m2"], "rna"=>["r1","r2"])
eqZ = Equation(from_layer_name="geno", to_layer_name="omics", method="BayesC",
    omics_groups=grupos, covariate=["profundidad"], constraint_G=false, constraint_R=false,
    equation=["met = intercept + geno + lote", "rna = intercept + geno + profundidad"])
eqY = Equation(from_layer_name="omics", to_layer_name="pheno", method="BayesC",
    omics_groups=grupos, covariate=["edad"], constraint_G=false, constraint_R=false,
    equation=["leche = intercept + met + rna + geno + rebaño",
              "grasa = intercept + met + rna + geno + edad"])
opciones = Dict{Any,Any}(
    (:A,"met") => (Pi=Dict("m1"=>0.8,"m2"=>0.9), estimatePi=true, beta=(2.,1.)),
    (:A,"rna") => (Pi=0.8, estimatePi=true),
    (:W,"met") => (Pi=Dict("leche"=>0.3,"grasa"=>0.6), estimatePi=true),
    (:W,"rna") => (Pi=0.5, estimatePi=Dict("leche"=>true,"grasa"=>false)),
    :D => (Pi=0.9, estimatePi=true))
fit = runNNMM(layers,[eqZ,eqY]; bayesc=opciones, chain_length=1600, burnin=600,
              output_samples_frequency=5, seed=31)
mt = NNMM.NNMMMultitrait
res = mt.summarizeNNMM(fit)
u = mt.predictNNMM(fit, M_candidatos; snps=nombres_SNP, ids=ids_candidatos, target=:genetic)
u.total_genetic.mean
u.total_genetic.lower
u.total_genetic.upper
```

Cada entrada acepta `Pi`, `estimatePi` y `beta`. Usá un valor para todos los destinos de esa entrada o un diccionario con exactamente sus nombres. Para `beta` el valor es una tupla positiva `(a,b)`, por defecto `(1,1)`. El ajuste hereda `Pi` y `estimatePi` de la ecuación o de su prior de clase cuando se omiten. La clave `:A` da valores iniciales para todas las ómicas, que cada grupo puede sobrescribir. Para W, nombrar los grupos en las ecuaciones finales habilita `(:W,grupo)`. Si se usa la capa ómica combinada, la clave es `:W`.

Para cada predictor j se muestrea una fila latente bⱼ con distribución normal multivariante de media cero y covarianza G. El efecto efectivo en el destino k es δⱼₖ bⱼₖ. Condicionalmente a Piₖ los indicadores tienen probabilidad de inclusión 1 − Piₖ. Cada actualización integra una coordenada normal condicionada a las otras coordenadas latentes y utiliza la precisión residual completa. Después muestrea el coeficiente latente bajo el indicador elegido y corrige el residuo con el cambio del efecto efectivo. Un efecto excluido vale exactamente cero. Su coordenada latente sigue su distribución condicional bajo el prior. La actualización de G usa todas las filas latentes. El algoritmo barre los destinos sin enumerar patrones.

Con Pi estimado, la condicional es Beta(a + excluidos, b + incluidos) con recuentos de esa conexión, grupo y destino. Los extremos 0 y 1 fijan la inclusión o la exclusión si `estimatePi=false`. Con estimación activa fijan el valor inicial. Las restricciones `constraint_G` y `constraint_R` conservan su significado. A permite una G completa entre ómicas de grupos distintos. W admite una G entre caracteres finales por clase ómica. La agrupación no bloquea por sí misma la covarianza residual de las ómicas.

Los resúmenes ofrecen `pi_A_by_group`, objetos descriptivos en `pi.A`, `pi.W`, `pi.D` y las matrices `pip_A`, `pip_W`, `pip_D`. En Bayes C independiente se accede a la media de exclusión mediante `.exclusion_probability`. Sus ejes siguen `snps_activos`, `omic_names` y `traits`. Cada muestra conserva los coeficientes efectivos, los latentes, los indicadores y Pi. El archivo `chain.bin` versión 5 conserva además el estado y el generador aleatorio para `loadNNMM` y `resumeNNMM!`. Los archivos de versiones anteriores requieren su versión original.

La predicción genética lineal usa M centrada y escalada como en el ajuste y calcula M(AW+D) por muestra. Multiplica por la escala de cada carácter. El término D vale cero cuando se omite la conexión directa. Para una matriz externa se requieren los SNP del panel poscontrol de calidad, con nombres únicos y dosis finitas. El programa reordena las columnas por nombre. También se puede pasar una lista con solo la capa genotípica. El identificador de un candidato puede aparecer únicamente en el archivo de genotipos. En los resúmenes ambientales del ajuste se usa NaN cuando no hay escenario para el candidato.

Con `target=:phenotype` hay que suministrar los diseños fijos requeridos, mediante las capas con factores y covariables o mediante matrices ya codificadas. Las observaciones auxiliares se interpretan condicionando en ese ambiente. Un animal fenotipado con ómicas latentes sigue necesitando los efectos fijos ómicos. Para activaciones no lineales la predicción genética aditiva está deshabilitada.

Un efecto fijo requerido que contenga un valor ausente o no finito genera un aviso y detiene el ajuste antes del muestreo. Cuando todos sus valores requeridos son inválidos, el aviso indica el nombre del efecto, el carácter y cuántos registros lo requieren. Se permiten ausencias en las covariables fenotípicas de animales donde ese carácter está sin observar.

Para el modelo de patrones explícitos por grupo, se puede usar `(:W,"met") => (patterns=Bool[0 0; 1 0; 0 1; 1 1], estimatePi=true)`. Las columnas siguen el orden de los caracteres y cada fila representa un patrón. En esta parametrización, un vector `Pi` especifica probabilidades por fila. La opción `standardize_markers=true` del ajuste conjunto divide las dosis por la desviación estándar del panel de ajuste.

[Ejemplo ejecutable con datos, tres cadenas y candidatos](../../research/multitrait/example_independent_bayesc.jl)


## Registros parcialmente observados

Una covariable exclusiva de un fenotipo ausente no se exige para ajustar las
otras observaciones de ese animal. Los niveles de cada factor y su referencia
se aprenden para cada destino con sus observaciones. Las columnas no estimables
por ausencia de ese fenotipo no se crean para él. Los diseños con colinealidad
real siguen siendo rechazados.

Para cada animal se utiliza la normal marginal de sus fenotipos observados,
con covarianza `R[O,O]`. Se invierte esa submatriz: tomar el bloque de `inv(R)`
sería incorrecto. Los efectos fijos, conexiones y bloques aleatorios fenotípicos
usan esta misma verosimilitud. Después se generan residuos auxiliares ausentes
condicionados en los residuos observados para actualizar R mediante su prior
conjugado. No se generan fenotipos con medias ambientales inventadas. Los residuos
auxiliares se renuevan después de todos los barridos marginales y antes de R.

Los NaN de diseños no disponibles no participan en las operaciones del muestreador.
Las predicciones ambientales sin escenario conocido se marcan como NaN en el
resumen. La predicción ambiental explícita sigue exigiendo el escenario completo
para todos los destinos solicitados. Los niveles nuevos se rechazan.

Un animal con fenotipo y ómicas latentes sigue necesitando un diseño ómico definido:
la distribución de esas variables latentes entra en el modelo. La interfaz por
ecuaciones rechaza niveles ómicos no estimables; no inventa lotes ni efectos.

## Escalas desde la entrada pública

`runNNMM(layers, equations; center_z, scale_z, center_y, scale_y, ...)` admite
vectores en el orden de `eqZ.traits` y `eqY.traits`. Por defecto son cero y uno.
Se exige longitud correcta, valores finitos y escalas positivas. No se estiman
con candidatos ni se aplican dos veces. El ajuste transforma las respuestas y
la predicción devuelve la escala original. En valores genéticos se multiplica
por `scale_y` sin sumar `center_y`.

## Resúmenes y migración de v4 a v5

Cada objeto de selección contiene `model`, `parameterization`, `group` y
`destinations`. La parametrización determina los otros campos:

| Parametrización | Resultado |
|---|---|
| `:independent` | `exclusion_probability`: vector por destino |
| `:patterns` | `pattern_probability` y matriz `patterns` con el mismo orden |
| `:none` (RR-BLUP) | Probabilidades y patrones `nothing`: no hay selección |

Ejemplo: el antiguo `res.pi.W["met"]` numérico pasa a
`res.pi.W["met"].exclusion_probability` para Bayes C independiente.
`pi_A_by_group` conserva su diccionario de probabilidades de exclusión. Los vectores
crudos de cada muestra conservan la parametrización indicada por su configuración.

`fit.cfg.efectiva_A`, `.efectiva_W` y `.efectiva_D` incluyen los nombres de destino,
`pi_initial`, `estimate_by_output` y `beta_by_output` efectivos, además del método,
parametrización y prior de covarianza. Para patrones incluyen su prior Dirichlet.
Los grupos A están identificados por `fit.cfg.omics_groups` en la API pública.

`Connection.beta_prior=nothing` significa el prior Beta(1,1) predeterminado del
Bayes C independiente. Dar un prior Beta o indicadores de estimación por destino
junto con `patterns`, BayesB o RR-BLUP provoca un error explícito. Los patrones
siguen admitiendo `pi` vectorial y `alpha` Dirichlet. RR-BLUP rechaza opciones de mezcla.

Los checkpoints usan encabezado `NNMM5` y formato `NNMM-5.0.0`. Los formatos
anteriores se rechazan antes de deserializar: reanudarlos requiere su código
original. La codificación fija también cambió y se guarda con el nuevo estado.

En la entrada por matrices, `weight_groups` requiere nombres e índices únicos,
filas válidas, bloques no vacíos y ausencia de solapamiento. Las filas de W omitidas
del conjunto de bloques permanecen a cero. Si no se proporciona ningún bloque,
se ajusta la conexión W completa, como antes.

[Ejemplo pequeño con datos parciales y escalas](../../research/multitrait/example_partial_records.jl).
El ejemplo se ejecutó con Julia 1.10.10. Consulta las notas de implementación
en la raíz para los resultados de las pruebas y sus límites. Los resultados
históricos de v4 no verifican automáticamente esta versión.
