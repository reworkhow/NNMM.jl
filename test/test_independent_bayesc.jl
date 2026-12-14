using Test, NNMM, Random, LinearAlgebra
include("../research/multitrait/example_independent_bayesc.jl")

@testset "BayesC conditional update with full precisions" begin
    rng=Xoshiro(98)
    X=randn(rng,28,5)
    Y=randn(rng,28,2)
    R=[1.2 .35; .35 1.]
    G=[.8 -.42; -.42 .9]
    cfg=MT.Connection(model=:BayesC,pi=[.45,.55],estimate_pi=true,
        beta_by_output=[(2.,5.),(4.,1.)],
        covariance=MT.CovariancePrior(initial=G,estimate=false))
    c=MT.preparar_conexion(cfg,5,2,1.)
    E=copy(Y)
    for step in 1:15
        rng2=copy(rng)
        copy_c=deepcopy(c)
        MT.independent_bayesc!(rng2,copy_c,X,copy(E),R)
        MT.barrer_conexion!(rng,c,X,E,R)
        @test E ≈ Y-X*c.efecto
        @test all(iszero,c.efecto[.!c.indicadores])
        for j in 1:2
            n=count(c.indicadores[:,j])
            a,b=cfg.beta_by_output[j]
            x=MT.gamma_nn(rng2,a+5-n)
            @test c.pi[j]==x/(x+MT.gamma_nn(rng2,b+n))
        end
    end
    # Compare the first coordinate of a sweep with direct Gaussian integration.
    x=ones(1,1); y=[1.8 -.8]; other=.9
    mu=G[1,2]*other/G[2,2]; v=G[1,1]-G[1,2]^2/G[2,2]
    residual=vec(y)-[0.,other]
    lpdf(e,V)=-.5*(logdet(V)+dot(e,V\e))
    enlarged=R+Diagonal([v,0.])
    logodds=log(.55/.45)+lpdf(residual-[mu,0.],enlarged)-lpdf(residual,R)
    probability=1/(1+exp(-logodds))
    state=MT.preparar_conexion(cfg,1,2,1.)
    successes=0
    for _ in 1:5000
        state.latente[1,:]=state.efecto[1,:]=[0.,other]
        MT.independent_bayesc!(rng,state,x,reshape(copy(residual),1,2),R)
        successes+=state.indicadores[1,1]
    end
    @test abs(successes/5000-probability)<.03
end

@testset "Genetic prediction uses the fitted panel and trait scales" begin
    rng=Xoshiro(93)
    M=rand(rng,0:2,18,4)
    Z=randn(rng,18,2)
    Y=randn(rng,18,2)
    fit=MT._fit_joint_matrices(M,Z,Y;iterations=8,burnin=3,thin=1,scale_y=[2.,5.])
    new=M[1:3,[4,2,1,3]]
    prediction=MT.predictNNMM(fit,new;snps=fit.data.snps[[4,2,1,3]],target=:genetic)
    for (sample,draw) in zip(fit.samples,prediction.samples)
        @test all(iszero,sample.D)
        @test draw ≈ (fit.data.X[1:3,:]*sample.A*sample.W).*[2. 5.]
    end
    mktempdir() do dir
        g=DataFrame(ID=["a","b","c","new"],s1=[0,2,9,2],s2=[0,0,0,2])
        geno=NNMM.nnmm_get_genotypes(g;reference_ids=Set(["a","b","c"]),
                                      center=false,output_folder=dir)
        @test geno.markerID==["s1"]
        @test vec(geno.genotypes)==[0.,2.,1.,2.]
    end
end

@testset "Named A/W/D indicators and genotype-only candidates" begin
    mktempdir() do dir
        s=simulate_panel(dir)
        fixed(p)= (;Pi=p,estimatePi=false)
        destinations=Dict("milk"=>0.,"fat"=>1.)
        opposite=Dict("milk"=>1.,"fat"=>0.)
        opts=Dict{Any,Any}((:A,"met")=>fixed(0.),(:A,"rna")=>fixed(1.),
            (:W,"met")=>fixed(destinations),(:W,"rna")=>fixed(opposite),:D=>fixed(destinations))
        run(o)=runNNMM(s.layers,deepcopy(s.equations);bayesc=o,chain_length=8,burnin=3,
            seed=711,output_folder=joinpath(dir,"fit"))
        f=run(opts)
        rows=s.candidates
        pred=MT.predictNNMM(f,s.M[rows,:];target=:genetic)
        @test all(isfinite,pred.total_genetic.mean)
        @test pred.samples==MT.predictNNMM(f,s.M[rows,:];target=:genetic,covariates_y=ones(length(rows),2)).samples
        @test_throws ArgumentError MT.predictNNMM(f,s.M[rows,:])
        for (d,u) in zip(f.samples,pred.samples)
            @test all(d.inclusion_A[:,1:3]) && !any(d.inclusion_A[:,4:6])
            @test all(d.inclusion_W[1:3,1]) && !any(d.inclusion_W[1:3,2])
            @test !any(d.inclusion_W[4:6,1]) && all(d.inclusion_W[4:6,2])
            @test all(d.inclusion_D[:,1]) && !any(d.inclusion_D[:,2])
            @test d.pi_D==[0.,1.]
            @test all(iszero,d.A[.!d.inclusion_A]) && all(iszero,d.W[.!d.inclusion_W]) && all(iszero,d.D[.!d.inclusion_D])
            @test all(isnan,d.Z[rows,:])
            @test u ≈ f.data.X[rows,:]*(d.A*d.W+d.D)
        end
        summary=MT.summarizeNNMM(f)
        @test summary.pi_A_by_group["met"]["m2"]==0.
        @test summary.total_genetic.mean[rows,:] ≈ pred.total_genetic.mean
        @test all(isnan,summary.phenotypic_predictor.mean[rows,:])
        geno_only=[Layer(layer_name="geno",data_path=s.layers[1].data_path)]
        @test MT.predictNNMM(f,geno_only;target=:genetic).ids==s.ids
        @test_throws ArgumentError MT.predictNNMM(f,geno_only;target=:phenotype)
        legacy=joinpath(dir,"old.bin")
        write(legacy,"old format")
        @test_throws ArgumentError MT.loadNNMM(legacy)
        saved=MT.loadNNMM(joinpath(dir,"fit","chain.bin"))
        MT.resumeNNMM!(saved,2); MT.resumeNNMM!(f,2)
        @test isequal(saved.samples,f.samples)
        opts[:D]=fixed(opposite)
        opts[(:A,"met")]=fixed(1.)
        opts[(:A,"rna")]=fixed(0.)
        rev=last(run(opts).samples)
        @test !any(rev.inclusion_D[:,1]) && all(rev.inclusion_D[:,2])
        @test !any(rev.inclusion_A[:,1:3]) && all(rev.inclusion_A[:,4:6])
        opts[:D]=fixed(Dict("unknown"=>.5))
        @test_throws ArgumentError run(opts)
        opts[:D]=fixed(destinations)
        path=s.layers[2].data_path
        z=CSV.read(path,DataFrame)
        allowmissing!(z,:depth)
        z[1,:depth]=missing
        for trait in ("m1","m2","m3","r1","r2","r3")
            allowmissing!(z,trait)
            z[1,trait]=missing
        end
        CSV.write(path,z;missingstring="NA")
        @test_throws ArgumentError run(opts)  # Phenotyped animal needs its latent omics design.
        z[1,:depth]=0.25
        CSV.write(path,z;missingstring="NA")
        partial=run(opts)
        @test 1 in partial.data.train
        @test all(isfinite,last(partial.samples).Z[1,:])
    end
end
