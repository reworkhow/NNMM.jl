# Cambios de la adaptación multitrait — esquema v5

Esta entrega parte de la versión suministrada en `01-NNMM-paralelizado-BayesC-multitrait.zip`.
El número v5 identifica el esquema del estado multitrait y sus checkpoints; no cambia
la versión del paquete NNMM declarada en Project.toml.

## Cambios implementados

1. **Efectos fijos por destino y registros parciales.** La codificación de factores
   aprende niveles y referencia de las observaciones de cada destino. Una covariable
   fenotípica solo es obligatoria donde se observa el trait que la utiliza. Los
   coeficientes inactivos permanecen en cero. El predictor usa únicamente las columnas
   activas, evitando que un `NaN` de otro trait contamine una observación válida.
2. **Verosimilitud multivariada con fenotipos ausentes.** Las actualizaciones de
   efectos fijos, conexiones W/D y efectos aleatorios usan la distribución marginal
   de los traits observados. Admiten R completa. Para el individuo i se incrusta
   `inv(R[O_i,O_i])` en una matriz de ceros; no se toma el bloque de `inv(R)`.
   Después de actualizar los parámetros se simulan los residuos ausentes,
   condicionados a los residuos observados, y se actualiza R. Estos residuos auxiliares
   se regeneran en cada iteración; no se inventa una media fenotípica ni una covariable
   ambiental para los traits ausentes. Los paneles fenotípicos completos siguen usando
   los kernels anteriores.
3. **Candidatos y ómicas latentes.** La predicción `target=:genetic` con activación
   lineal sigue requiriendo solo genotipos. No asigna a los candidatos un ambiente
   ficticio ni un nivel nuevo. Para predicciones fenotípicas se exige un escenario
   ambiental explícito con niveles estimados. Los resúmenes de medias fenotípicas
   dejan `NaN` donde falta ese escenario. Un animal usado en el ajuste, con ómicas
   latentes, sí necesita el diseño fijo de esas ómicas: es parte de su modelo latente.
   Los factores ómicos con niveles sin observaciones propias se rechazan explícitamente.
4. **Grupos W validados en la API matricial.** Nombres únicos; grupos no vacíos;
   filas enteras, válidas, sin repetición ni solapamiento; conexiones de tipo
   `Connection`. Si se suministran grupos, las filas W omitidas quedan en cero.
5. **Pi y configuración efectiva.** Se conservan Pi y Beta por destino y por
   conexión/grupo. Los resúmenes ahora indican modelo, parametrización, nombres de
   destinos y grupo. Diferencian exclusión independiente, probabilidad de patrones y
   ausencia de selección en RR-BLUP. La configuración guarda Pi inicial, banderas de
   estimación por destino, Beta efectivos, patrones/Dirichlet cuando corresponda y
   prior de covarianza. La partición ómica se conserva también en `chain.cfg`.
6. **Opciones incompatibles.** Los priors Beta y las opciones por destino solo se
   aceptan con Bayes C independiente. RR-BLUP rechaza opciones de selección y
   Dirichlet; Bayes C independiente rechaza Dirichlet. Bayes C con patrones explícitos
   y Bayes B conservan su parametrización de mezcla.
7. **Transformaciones públicas.** `runNNMM(layers,equations; ...)` transmite
   `center_z`, `scale_z`, `center_y`, `scale_y`. Se aplican una vez; los resultados
   predictivos vuelven a las unidades originales. El orden debe coincidir con
   `equations[1].traits` y `equations[2].traits`. Los valores predeterminados son
   centros cero y escalas uno. Las escalas deben ser positivas y finitas.
8. **Documentación y ejemplo.** Se actualizan README, página del manual y navegación;
   se añade `research/multitrait/example_partial_records.jl`: dos grupos ómicos,
   distintos efectos fijos, dos traits parcialmente observados, Bayes C y candidatos.

9. **Ejecución de la suite.** Se declara `Test` en `[extras]` de `Project.toml`,
   como exige el objetivo `[targets].test`. La versión suministrada impedía iniciar
   `Pkg.test()` con Julia 1.10 por esa omisión.

## Migración

- `summary.pi.A`, `summary.pi.W` (o cada grupo de W) y `summary.pi.D` son ahora
  objetos con metadatos. En Bayes C independiente se accede a los valores mediante
  `.exclusion_probability`; con patrones, mediante `.pattern_probability` y
  `.patterns`. RR-BLUP usa `parameterization=:none` y ambas probabilidades son `nothing`.
  La conexión D ausente se sigue representando con `nothing`.
- `summary.pi_A_by_group` mantiene su diccionario numérico por ómica.
- Las muestras crudas mantienen sus arrays/diccionarios Pi; su interpretación
  corresponde a la parametrización registrada en la configuración.
- En la configuración efectiva, `pi_inicial` pasa a llamarse `pi_initial`.
- `Connection.beta_prior=nothing` selecciona Beta(1,1) para Bayes C independiente.
  La distinción permite detectar un Beta suministrado por error a otro modelo.
- La codificación guardada incluye niveles y máscaras por destino. El nuevo encabezado
  de checkpoint es `NNMM5`; los archivos v4 se rechazan antes de deserializarlos.
  Para continuar una cadena v4 hay que usar su código y versión de Julia originales.
  Para usar estos cambios hay que iniciar un ajuste nuevo. La reanudación v5 sigue
  exigiendo la misma versión de Julia y los mismos hashes de código.
- Las trayectorias aleatorias con registros parciales pueden cambiar respecto a v4,
  incluso con la misma semilla, debido al nuevo orden y tipo de actualizaciones.

## Comprobaciones y estado real

Se instaló Julia 1.10.10 desde su distribuidor oficial y se verificó el checksum.
Se cargó el módulo multitrait y se ejecutó el ejemplo público de registros parciales
con dos hilos: terminó correctamente, guardó su checkpoint y produjo valores genéticos
finitos para sus cuatro candidatos. Este ejemplo corto comprueba integración; no es
una validación científica de convergencia, sesgo o precisión predictiva.

Las dependencias para la ejecución se resolvieron en un entorno temporal con Julia
1.10.10, desarrollando esta copia del paquete mediante `Pkg.develop(path=...)`.
El `Manifest.toml` original (generado con Julia 1.12.6) se conserva sin modificar.
Entre las versiones usadas: CSV 0.10.17, DataFrames 1.8.3, Distributions 0.25.136,
ForwardDiff 0.10.39, ProgressMeter 1.13.0 y StatsBase 0.34.14.

Se añadió `test/test_partial_designs.jl` a `test/runtests.jl`. Cubre la precisión marginal
correcta con R completa; una actualización normal analítica; conservación de residuos;
Bayes C independiente, Bayes C por patrones, Bayes B y RR-BLUP; efectos aleatorios;
grupos inválidos; opciones incompatibles; referencias de factores por destino;
registros parciales; transformaciones; candidatos; resúmenes Pi y reanudación.
**Suite completa ejecutada: 608 pruebas aprobadas, cero fallos, en 6 min 18,9 s**,
con Julia 1.10.10 y dos hilos. Se ejecutó `Pkg.test("NNMM"; julia_args=["--threads=2"])`
en el entorno temporal descrito arriba. Las pruebas nuevas están incluidas en ese total.
Aparecieron avisos de obsolescencia de `missingstrings` (CSV) y de una forma del
constructor `Progress`; no impidieron completar la suite.

Se ejecutó `python test/check_observed_likelihood.py` con NumPy. Es una implementación
independiente de las ecuaciones, no una llamada al código Julia. Resultados:

| Comprobación independiente | Resultado |
| --- | --- |
| Diferencia entre log-verosimilitud marginal y forma cuadrática | 2.22e-16 |
| PIP exacta de dos destinos | [0.569907, 0.309662] |
| PIP del muestreador coordenado, 50 000 muestras retenidas | [0.570600, 0.309920] |
| Media exacta de efectos | [-0.104461, 0.161934] |
| Media del muestreador | [-0.103121, 0.161151] |
| Error de Hessiano de efectos aleatorios | 1.11e-16 |

El informe `research/multitrait/validation_independent_bayesc.md` se conserva como
antecedente de v4, con aviso explícito: sus resultados no validan esta entrega.

Desde la raíz del paquete, ejecutar en un entorno con Julia y sus dependencias:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. test/test_partial_designs.jl
julia --project=. research/multitrait/example_partial_records.jl
```

Si se usa Julia 1.10 y se desea resolver dependencias sin reutilizar el Manifest de
Julia 1.12.6, esta es la alternativa utilizada para verificar la suite:

```julia
using Pkg
source = pwd()  # raíz de esta copia de NNMM
Pkg.activate(; temp=true)
Pkg.develop(path=source)
Pkg.test("NNMM"; julia_args=["--threads=2"])
```

El segundo comando de consola permite ejecutar solo las nuevas pruebas; ya están incluidas en
`Pkg.test()`. El ejemplo usa una cadena corta para comprobar integración, no para
convergencia o evaluación predictiva. Para repetir la comprobación externa:

```bash
python test/check_observed_likelihood.py
```

No se incluyeron optimizaciones de memoria, unificación de rutas single/multitrait
ni selección conjunta obligatoria. La inclusión Bayes C permanece por destino.
