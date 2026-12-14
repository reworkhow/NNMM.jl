# Reproducible random seeds

Both single-trait and multitrait fits accept a fixed seed or a fresh seed drawn from operating-system entropy. Build fresh layers and equations from the same files for each fit.

```julia
fit = runNNMM(layers, equations; seed=42, output_folder="fit_42")

fit_random = runNNMM(random_layers, random_equations;
                    seed=false, output_folder="fit_random")

saved_seed = parse(Int, strip(read("fit_random/seed.txt", String)))
fit_repeat = runNNMM(fresh_layers, fresh_equations;
                     seed=saved_seed, output_folder="fit_repeat")
```

Use the actual output path when reading `seed.txt`. NNMM adds a suffix if the requested directory already exists. The joint engine also records the effective seed in `fit.cfg.seed` and in its checkpoint.

The default `seed=false` requests fresh entropy even after calling `Random.seed!`. Valid integer seeds range from zero through `typemax(Int)`. A fixed seed reproduces the same realization of posterior sampling under the same conditions. A different seed gives a different chain.

## Reproducing a fit

- Match the data and its order, model, priors, settings, code, Julia version, and dependencies. Platform and BLAS differences can affect rounding.
- Rebuild the layer and equation objects before refitting. The single-trait engine mutates them during a fit.
- The single-trait samplers `megaBayesABC!`, `megaBayesC0!`, `megaBayesL!`, and `megaGBLUP!` use one random number generator per destination. Streams are initialized by layer, marker class, and destination and persist across iterations. Thread scheduling does not select a destination's stream. Older code assigned streams differently and may produce a different trajectory with the same seed.
- Resume a joint checkpoint with the matching code and Julia version. Evaluate convergence and effective sample size separately.

## Tests

`test/test_random_streams.jl` checks sampler state and residuals against a serial sweep in reverse destination order. It also exercises single-trait and multitrait Bayes C fits with missing omics, fixed and distinct seeds, and replay from `seed.txt`.

```bash
julia --project=. --threads=1 test/test_random_streams.jl
julia --project=. --threads=4 test/test_random_streams.jl
```

To compare separate processes, set `NNMM_RNG_SNAPSHOT` to a different output path for each run. Read the snapshots using `Serialization.deserialize` and compare with `isequal`. Keep the BLAS thread count fixed.
