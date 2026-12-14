using Test, Random, CSV, DataFrames, LinearAlgebra, NNMM

@testset "Joint RR-BLUP preserves the reference sweep and RNG order" begin
    mt = NNMM.NNMMMultitrait
    data_rng = Xoshiro(72)
    X = randn(data_rng, 37, 71) # Includes a partial final marker batch.
    cols = eachcol(X)
    for h in (2, 7), full_R in (false, true), full_G in (false, true)
        prior = mt.CovariancePrior(df=h + 3)
        c = mt.preparar_conexion(mt.Connection(covariance=prior), size(X, 2), h, 0.1)
        R = Matrix(Diagonal(1.0 .+ rand(data_rng, h)))
        G = only(c.G)
        full_R && (R[1, 2] = R[2, 1] = 0.2)
        full_G && (G[1, 2] = G[2, 1] = 0.01)
        randn!(data_rng, c.efecto)
        E = randn(data_rng, size(X, 1), h)
        ref_E, ref_effects = copy(E), copy(c.efecto)
        rng, ref_rng = Xoshiro(15), Xoshiro(15)
        NNMM.MTBayesL!(cols, cols, [dot(x,x) for x in cols], eachcol(ref_E),
                       eachcol(ref_effects), [1.0], R, G; rng=ref_rng)
        mt.sample_marker_rows!(rng, c, X, E, R, Val(:RRBLUP))
        @test E ≈ ref_E
        @test c.efecto ≈ ref_effects
        @test c.latente == c.efecto
        @test all(c.indicadores)
        @test rand(rng, UInt64) == rand(ref_rng, UInt64)
    end
end

@testset "Common NNMM entry point for one or two final traits" begin
    mktempdir() do dir
        rng = Xoshiro(12)
        ids = lpad.(string.(1:32), 3, '0')
        paths = [joinpath(dir, name * ".csv") for name in ("geno","omics","phenotypes")]
        CSV.write(paths[1], DataFrame(ID=ids, s1=rand(rng,0:2,32), s2=rand(rng,0:2,32)))
        CSV.write(paths[2], DataFrame(ID=ids, z1=randn(rng,32), z2=randn(rng,32)))
        for (traits, method) in ((["y1"], "BayesC"), (["y1","y2"], "BayesC"),
                                 (["y1","y2"], "BayesA"), (["y1","y2"], "BayesL"),
                                 (["y1","y2"], "BayesB"), (["y1","y2"], "RR-BLUP"))
            pheno = DataFrame(ID=ids)
            for trait in traits
                pheno[!,trait] = randn(rng,32)
            end
            if length(traits) == 2
                allowmissing!(pheno, :y2)
                pheno[1,:y2] = missing
            end
            specific = length(traits) == 2 && method == "BayesC"
            if specific
                pheno.sex = repeat(["F","M"],16)
                pheno.age = rand(rng,32)
                pheno.depth = rand(rng,32)
            end
            CSV.write(paths[3],pheno; missingstring="NA")
            layers = [Layer(layer_name=name, data_path=path, missing_value=name=="geno" ? 9.0 : "NA") for (name,path) in
                      zip(("geno","omics","phenotypes"),paths)]
            equations = [Equation(from_layer_name="geno",to_layer_name="omics",
                             equation="omics = intercept + geno",traits=["z1","z2"],method=method),
                         Equation(from_layer_name="omics",to_layer_name="phenotypes",
                             equation=specific ? ["y1 = intercept + omics + sex + age",
                                                  "y2 = intercept + omics + sex + age + depth"] : "phenotypes = intercept + omics",
                             covariate=specific ? ["age","depth"] : false,
                             constraint_R=!specific, traits=specific ? false : traits,method=method)]

            fit = runNNMM(layers,equations; chain_length=6,burnin=2,seed=22,
                          output_folder=joinpath(dir,method * string(length(traits))))
            if length(traits) == 1
                @test haskey(fit,"EBV_NonLinear")
            else
                if method in ("BayesA","BayesL")
                    for c in (fit.A,fit.W)
                        @test all(c.indicadores)
                        if method == "BayesA"
                            @test length(c.G) == size(c.efecto,1) && first(c.G) != last(c.G)
                        else
                            @test all(>(0),c.local_scales) && !allequal(c.local_scales)
                        end
                    end
                end
                if specific
                    @test fit.data.codificacion.nombres_y == ["sex=M","age","depth"]
                    @test all(s -> iszero(s.By[end,1]), fit.samples)
                    @test any(s -> !iszero(s.By[end,2]), fit.samples)
                    file_prediction = NNMM.NNMMMultitrait.predictNNMM(fit,layers)
                    @test file_prediction.ids == ids
                    X = fit.data.Xy[:,2:end]
                    X2 = copy(X)
                    X2[:,end] .+= 1
                    predict(x) = NNMM.NNMMMultitrait.predictNNMM(fit,fit.data.M; covariates_y=x).predictive_samples
                    a, b = predict(X), predict(X2)
                    for (old,new,sample) in zip(a,b,fit.samples)
                        @test new[:,1] ≈ old[:,1]
                        @test new[:,2] ≈ old[:,2] .+ sample.By[end,2]
                    end
                end
                @test fit.data.traits == traits
                @test fit.data.ids == ids
                @test ismissing(fit.data.original_Y[1,2])
                saved = NNMM.NNMMMultitrait.loadNNMM(joinpath(dir,method * "2","chain.bin"))
                @test isequal(saved.samples, fit.samples)
                @test length(fit.samples) == 4
                @test all(isfinite,last(fit.samples).R)
            end
        end
    end
end

@testset "Named phenotype formulas" begin
    eq(formulas; kwargs...) = Equation(;from_layer_name="omics", to_layer_name="phenotypes",
                                       equation=formulas, kwargs...)
    single = eq(["y = intercept + omics + age"])
    @test single.traits == ["y"]
    @test single.equation == "phenotypes = intercept + omics + age"
    @test_throws ArgumentError eq(["y = intercept + omics", "y = intercept + omics + age"])
    @test_throws ArgumentError eq(["y = intercept + omics"]; traits=["different"])
    @test_throws ArgumentError eq(["y = intercept + age"])
end
@testset "Stable joint inclusion probabilities" begin
    rng = Xoshiro(45)
    ntraits = 4
    priors = Dict(zeros(ntraits)=>0.0, ones(ntraits)=>1.0)
    x = [[1.0, -1.0]]
    columns() = [zeros(1) for _ in 1:ntraits]
    beta, delta, alpha = columns(), columns(), columns()
    # The covariance is well conditioned but det(inv(G)) overflows.
    G = [Matrix(1e-100I,ntraits,ntraits)]
    NNMM.MTBayesABC_samplerII!(x,x,[2.0],[zeros(2) for _ in 1:ntraits],
        beta,delta,alpha,Matrix(1.0I,ntraits,ntraits),G,priors; rng)
    @test all(v -> only(v)==1, delta)
    @test all(v -> isfinite(only(v)), alpha)
end
