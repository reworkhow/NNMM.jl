# NNMM.jl

**Versión revisada 0.2.0.** [Cambios de modelo y compatibilidad](CAMBIOS_0.2.0.md) · [Resultados de validación](VALIDACION.md).

[![CI](https://github.com/reworkhow/NNMM.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/reworkhow/NNMM.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/reworkhow/NNMM.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/reworkhow/NNMM.jl)
[![](https://img.shields.io/badge/docs-stable-blue.svg)](https://reworkhow.github.io/NNMM.jl/stable)
[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://reworkhow.github.io/NNMM.jl/dev)
[![Julia](https://img.shields.io/badge/Julia-1.9%2B-blue?logo=julia)](https://julialang.org/)

**NNMM.jl** is an open-source Julia package for **Neural Network Mixed Models** that extend traditional linear mixed models to multilayer neural networks for genomic prediction and genome-wide association studies.

* **Documentation**: [https://reworkhow.github.io/NNMM.jl/stable](https://reworkhow.github.io/NNMM.jl/stable)
* **Authors**: [Hao Cheng](https://qtl.rocks), [Tianjing Zhao](https://animalscience.unl.edu/person/tianjing-zhao/)

## Key Features

- **Neural Network Architecture**: Extend linear mixed models to multilayer neural networks
- **Intermediate Omics Integration**: Incorporate gene expression, metabolomics, and other omics data
- **Flexible Missing Data**: Handle any pattern of missing data in intermediate layers
- **Bayesian Framework**: Full Bayesian inference using MCMC and Hamiltonian Monte Carlo
- **Multiple Bayesian Methods**: BayesA, BayesB, BayesC, BayesL, RR-BLUP, GBLUP
- **Multi-threaded**: Parallel computing support for large-scale analyses

## Joint multi-trait models

Use the same NNMM layers, equations and fitting call for one or more final
traits. List the phenotype columns in the second equation, for example
`traits=["DMI"]` or `traits=["DMI","ADG"]`. Both use
`fit = runNNMM(layers, equations; chain_length=100, burnin=20, seed=42)`.

Una semilla entera permite repetir el ajuste; `seed=false` elige una semilla
nueva y la guarda en `seed.txt`. Véase [reproducibilidad y modo aleatorio](REPRODUCIBILIDAD_SEMILLA.md).

A single phenotype uses the original package workflow and returns its results
dictionary. Multiple phenotypes use the joint latent-node and residual updates
and return a chain. Use `NNMM.NNMMMultitrait.summarizeNNMM(fit)` for posterior
summaries. A checkpoint is written to `chain.bin` in the output directory.

The joint model supports one genotype file and RR-BLUP, BayesA, BayesB, BayesC and BayesL.
BayesA estimates a covariance per predictor. BayesL multiplies a shared covariance
by a local scale per predictor. Both retain all predictors in each equation.
BayesC uses one inclusion indicator per predictor and destination, with separate
exclusion probabilities. BayesB retains its pattern-based parameterization;
explicit BayesC patterns select that legacy parameterization. `Pi` in independent
BayesC is the probability of excluding an effect from a destination.
Covariance constraints apply to effect sizes. The joint model uses the
prototype's covariance priors and proper normal prior for fixed effects.
Partial genotype networks are unsupported
in the joint file interface. Fit all models with `NNMM.runNNMM(layers, equations; ...)`.
For joint models, a missing or nonfinite fixed effect in a required record emits a
warning and stops the fit before sampling. If every required value is missing or
nonfinite, the warning identifies the empty effect and its destination. A phenotype
covariate may be missing where its destination phenotype is unobserved.

### Groups of omics measured at different times

Store one row per animal and one column per metabolite and week. Each group
formula expands to one equation per member, with separate coefficients for
each metabolite. The group inherits its source layer from `from_layer_name`.
Factors such as laboratory batch belong in the omics table.

```julia
using CSV, DataFrames
columns = names(CSV.read("omics.csv", DataFrame; limit=0))
# Metabolite columns use names such as met_lactate_w4 and met_lactate_w12.
groups = Dict("group_1" => filter(n -> startswith(n, "met_") && endswith(n, "_w4"), columns),
              "group_2" => filter(n -> startswith(n, "met_") && endswith(n, "_w12"), columns))
eq1 = Equation(from_layer_name="geno", to_layer_name="omics", omics_groups=groups,
    covariate=["age"],
    equation=["group_1 = intercept + sex + age",
              "group_2 = intercept + sex + age + batch12"])
eq2 = Equation(from_layer_name="omics", to_layer_name="phenotypes",
    equation="phenotypes = intercept + group_1 + group_2", traits=["y1","y2"],
    omics_groups=groups, class_priors=Dict(
        "group_1" => (method="BayesC", Pi=0.5, estimatePi=true),
        "group_2" => (method="RR-BLUP",)))
fit = runNNMM(layers, [eq1,eq2])
```

Use the combined omics term for a single prior across all columns, or list
named groups to estimate their connections separately. A joint phenotype
model uses the same selected groups for all final traits. Joint models
support the same five methods for named groups, with explicit G on the marker scale
(`G_is_marker_variance=true`). Samples store group inclusion probabilities and covariances in
`pi_W` and `G_W`, keyed by group name.

### Trait-specific fixed effects

Write one formula per final trait. The left side is the phenotype column name.
Each formula lists the predictors for that trait. Use the omics layer name
exactly as it appears in the layer definition. Declare continuous fixed effects
in `covariate`. Other fixed effects are treated as categorical.

```julia
eq2 = Equation(
    from_layer_name="omics", to_layer_name="phenotypes",
    equation=[
        "phenotype1 = intercept + omics + sex + age",
        "phenotype2 = intercept + omics + sex + age + sequencing_depth",
    ],
    covariate=["age", "sequencing_depth"],
)
fit = runNNMM(layers, [eq1, eq2])
```

The existing shared-equation syntax with `traits` and `fixed_effects_by_trait`
is also supported.

## Installation

Start Julia from the extracted NNMM-final directory with `julia --project=. --threads=auto`.

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

The bundled Manifest uses Julia 1.12.6. Resume each checkpoint with the same source code and Julia version that produced it.

## Quick Start

```julia
using NNMM
using NNMM.Datasets
using DataFrames
using CSV

# Load built-in simulated data (3534 individuals, 1000 SNPs, 10 omics)
geno_path = Datasets.dataset("genotypes_1000snps.txt", dataset_name="simulated_omics_data")
pheno_path = Datasets.dataset("phenotypes_sim.txt", dataset_name="simulated_omics_data")

# Read phenotype file and prepare separate omics/trait files
pheno_df = CSV.read(pheno_path, DataFrame)

# Create omics file (10 omics features)
omics_df = pheno_df[:, vcat(:ID, [Symbol("omic$i") for i in 1:10])]
CSV.write("omics.csv", omics_df; missingstring="NA")

# Create trait file
CSV.write("traits.csv", pheno_df[:, [:ID, :trait1]]; missingstring="NA")

# Define network layers
layers = [
    Layer(layer_name="geno", data_path=[geno_path]),
    Layer(layer_name="omics", data_path="omics.csv", missing_value="NA"),
    Layer(layer_name="phenotypes", data_path="traits.csv", missing_value="NA")
]

# Define equations between layers
equations = [
    Equation(
        from_layer_name="geno",
        to_layer_name="omics",
        equation="omics = intercept + geno",
        traits=["omic$i" for i in 1:10],
        method="BayesC"
    ),
    Equation(
        from_layer_name="omics",
        to_layer_name="phenotypes",
        equation="phenotypes = intercept + omics",
        traits=["trait1"],
        method="BayesC",
        activation_function="linear"
    )
]

# Run NNMM
results = runNNMM(layers, equations; chain_length=5000, burnin=1000)

# Get estimated breeding values
ebv = results["EBV_NonLinear"]
```

## Network Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Genotypes  │ ──► │   Omics     │ ──► │ Phenotypes  │
│  (Layer 1)  │     │  (Layer 2)  │     │  (Layer 3)  │
└─────────────┘     └─────────────┘     └─────────────┘
     SNPs           Gene Expression        Traits
                    Metabolomics
                    (can be missing)
```

NNMM supports:
- **Fully-connected** neural networks
- **Activation functions**: `linear`, `sigmoid`, `tanh`, `relu`, `leakyrelu`
- **Any pattern of missing data** in intermediate layers (sampled via HMC)

## Help

```julia
using NNMM
?NNMM      # Show package info
?runNNMM   # Help on specific function
?Layer     # Help on Layer type
?Equation  # Help on Equation type
```

## Multitrait Bayes C

The v5 chain schema adds observed-response likelihood updates for partial phenotype
records, trait-specific factor coding, typed selection summaries and public scale
transforms. See [migration and verification status](IMPLEMENTATION_NOTES_v5.md).
Verification with Julia 1.10.10: all 608 tests passed, and the public partial-record
example completed. The linked notes record the environment and limits; the historical
validation report describes v4.


[Group and trait equations, exclusion probabilities and genotype-only prediction](docs/src/multitrait-bayesc.md)

## Citation

If you use NNMM.jl in your research, please cite:

> Zhao, T., Zeng, J., & Cheng, H. (2022). Extend mixed models to multilayer neural networks for genomic prediction including intermediate omics data. *GENETICS*, iyac034. https://doi.org/10.1093/genetics/iyac034

> Zhao, T., Fernando, R., & Cheng, H. (2021). Interpretable artificial neural networks incorporating Bayesian alphabet models for genome-wide prediction and association studies. *G3 Genes|Genomes|Genetics*, jkab228. https://doi.org/10.1093/g3journal/jkab228

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute.

## License

MIT License - see [LICENSE](LICENSE) for details.


### Correcciones y compatibilidad single/multitrait

Ver [los cambios de la versión 0.2.0](CAMBIOS_0.2.0.md). Para usar el mismo motor con uno o varios caracteres finales, indicar `engine=:joint` en `runNNMM`. El valor predeterminado `:auto` conserva la selección histórica de motores. EPV single trait ahora incluye los efectos de la ecuación final; no añadir el intercepto otra vez.
