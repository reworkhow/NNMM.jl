# Multitrait implementation and checkpoint migration

These notes document the historical v5 multitrait adaptation. The v5 identifier refers to the checkpoint schema. See the [Multitrait Bayes C manual](../multitrait-bayesc.md) for usage and the repository's validation report for NNMM 0.2.0 results.

## Model and API changes

- **Fixed effects with partial records.** Factor levels and references are learned separately for each response. A phenotype covariate is required wherever its response is observed. Inactive coefficients remain zero, and the predictor uses only active columns.
- **Observed-data likelihood.** Fixed effects, W and D connections, and random effects use the marginal likelihood of observed traits. For individual `i`, the precision on the observed traits `O_i` is `inv(R[O_i,O_i])`. After parameter updates, missing residuals are drawn conditional on observed residuals and used to update `R`. The draws are regenerated each iteration. Complete panels retain the complete-data kernels.
- **Prediction and latent omics.** With linear activation, `target=:genetic` requires candidate genotypes only. Phenotype prediction requires an explicit environmental scenario using fitted levels and returns `NaN` where a scenario is missing. Animals in the fitted model with latent omics still require the corresponding fixed-effect design. Omics factor levels with no observations of their own are rejected.
- **W groups.** The matrix API requires unique names, nonempty groups, valid integer row indices without repetition or overlap, and `Connection` objects. With explicit groups, unassigned W rows remain zero.
- **Selection priors and configuration.** Independent Bayes C supports destination-specific Pi and Beta settings; pattern-based Bayes C and Bayes B retain their mixture parameterizations. RR-BLUP rejects selection options. Dirichlet settings apply to pattern probabilities. Effective settings record initial Pi, estimation flags, Beta or pattern/Dirichlet settings where applicable, covariance priors, and the omics partition.
- **Transformations.** `runNNMM` forwards `center_z`, `scale_z`, `center_y`, and `scale_y` in equation trait order. Defaults are zero centers and unit scales. Scales must be positive and finite. Predictions are returned in original units.

## Migration

- `summary.pi.A`, `summary.pi.W` (or each W group), and `summary.pi.D` contain metadata. Use `.exclusion_probability` for independent Bayes C and `.pattern_probability` with `.patterns` for pattern models. RR-BLUP uses `parameterization=:none` with both probabilities set to `nothing`. An absent D connection remains `nothing`.
- `summary.pi_A_by_group` retains its numeric dictionary. The raw Pi samples retain their array or dictionary layout. Interpret them using the recorded parameterization.
- The effective configuration uses `pi_initial`. In independent Bayes C, `Connection.beta_prior=nothing` selects Beta(1,1).
- Checkpoints store destination-specific levels and masks. The `NNMM5` header identifies the new format, and v4 checkpoints are rejected before deserialization. Resume a v4 chain with its original code and Julia version, or start a fresh fit with v5. Resuming v5 requires matching Julia and code hashes. The update order for partial records can change the trajectory even with the same seed.

## Historical verification

The v5 adaptation passed 608 tests on Julia 1.10.10 with two threads. The short example in `research/multitrait/example_partial_records.jl` wrote a checkpoint and produced finite breeding values for four candidates. The independent NumPy check in `test/check_observed_likelihood.py` compared the marginal likelihood, posterior inclusion probabilities, effect means, and random-effect Hessian. These results describe the historical adaptation. The short example exercises integration. Convergence and predictive accuracy require separate evaluation.
