# Semillas reproducibles y ejecuciones aleatorias

Esta revisión corrige la asignación de generadores en la ruta de un carácter
final. Las funciones `megaBayesABC!`, `megaBayesC0!`, `megaBayesL!` y
`megaGBLUP!` reciben un generador por destino, no por hilo. Durante el ajuste,
los generadores se crean una vez por capa, clase de marcadores y destino y
conservan su estado entre iteraciones. El hilo que ejecute una ómica no elige
su secuencia aleatoria. No se modifican las distribuciones condicionales.

## Uso público, idéntico en ambas rutas

Las llamadas siguientes son alternativas. Cada ajuste requiere capas y ecuaciones
recién construidas desde los mismos archivos, especialmente en la ruta de un carácter.

```julia
# Aleatoriedad reproducible: repetir con los mismos datos y configuración.
fit = runNNMM(layers, equations; seed=42, output_folder="ajuste_42")

# Aleatoriedad nueva: se toma una semilla de la entropía del sistema operativo.
fit = runNNMM(layers, equations; seed=false, output_folder="ajuste_random")

# Para repetir ese ajuste, reconstruir Layer y Equation desde los mismos datos.
semilla = parse(Int, strip(read("ajuste_random/seed.txt", String)))
fit = runNNMM(layers_nuevas, equations_nuevas;
              seed=semilla, output_folder="repeticion")
```

`seed=false` sigue siendo el valor predeterminado. Una semilla fija también
produce muestras aleatorias de la posterior: permite repetir la misma
realización de esa aleatoriedad. Una semilla distinta produce otra cadena.

Se acepta `false` o un entero no negativo hasta `typemax(Int)`, incluido cero.
`true`, números negativos y valores no enteros se rechazan. La semilla efectiva
se muestra al iniciar y se escribe en `seed.txt` dentro de la carpeta de salida
real (si la carpeta solicitada existe, NNMM sigue creando otra con un sufijo).
La ruta conjunta también la conserva en `fit.cfg.seed` y en el checkpoint.

La inicialización de la ruta de un carácter se realiza después de fijar la
semilla. Se elimina el bloque que intentaba sembrar tareas por número de hilo.
En las llamadas internas a los muestreadores, `rngs` ahora debe tener exactamente
un generador explícito distinto por destino. Si se omite, se crean generadores
antes de entrar en el bucle paralelo, usando el RNG de la tarea que llama.

## Alcance y compatibilidad

- Repetir requiere los mismos datos y su orden, modelo, priors, opciones,
  versión de código, Julia y dependencias. BLAS y la plataforma pueden afectar
  al redondeo; no se promete identidad binaria entre plataformas o versiones.
- Cambiar la semilla no sustituye evaluar convergencia y tamaño efectivo de muestra.
- En la ruta de un carácter, reconstruir las capas y ecuaciones: el ajuste
  modifica esos objetos. Reutilizar objetos ya ajustados no inicia la misma cadena.
- Las trayectorias de la ruta antigua cambian respecto al ZIP original incluso
  usando el mismo entero, porque la asignación de secuencias era distinta.
- `seed=false` ahora solicita entropía nueva aunque el usuario haya llamado
  previamente a `Random.seed!`. Para repetir un ajuste hay que pasar `seed=N`.
- Los checkpoints conjuntos siguen sujetos a los hashes de código existentes.
  Para reanudar uno anterior a esta revisión debe usarse su código original.
- Esta revisión no cambia la política de preprocesado ni la definición genética
  del modelo. La referencia de genotipos sigue siendo todos los individuos en la
  ruta de un carácter y los que tienen alguna respuesta ómica/fenotípica en la conjunta.

## Pruebas

`test/test_random_streams.jl` compara los cuatro muestreadores con un barrido
secuencial que visita destinos en orden inverso, comprueba la conservación de
residuos y el estado posterior de los generadores, repite 20 veces cada caso y
comprueba ajustes Bayes C completos con uno y dos caracteres finales, ómicas
ausentes, semilla fija, distinta y aleatoria recuperada desde `seed.txt`.

```bash
julia --project=. --threads=4 test/test_random_streams.jl
julia --project=. --threads=1 test/test_random_streams.jl
julia --project=. --threads=4 test/runtests.jl
```

Para comparar las salidas entre procesos, definir `NNMM_RNG_SNAPSHOT` con una
ruta distinta en cada ejecución (por ejemplo `uno.bin` y `cuatro.bin`). El test
guarda allí los estados de los muestreadores y los ajustes de semilla fija.
Compararlos con `Serialization.deserialize` e `isequal`. Mantener la misma
configuración de BLAS; las comprobaciones de esta revisión usan un hilo BLAS.
