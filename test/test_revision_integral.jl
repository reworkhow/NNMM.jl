using Test, NNMM, CSV, DataFrames, LinearAlgebra, Statistics, Random
using NNMM.NNMMMultitrait: predictNNMM, summarizeNNMM
const revision_mt = NNMM.NNMMMultitrait

@testset "GWAS joins by SNP and respects chromosome boundaries" begin
    mktempdir() do dir
        cd(dir) do
            X = [0. 1. 0.; 1. 0. 0.; 2. 1. 1.]
            model = (;M=[(;markerID=["001","b","c"],output_genotypes=X)])
            write("map.csv","id,chr,pos\nb,1,5\nc,1,1000000\n001,2,7\n")
            write("one.csv","c,001,b\n0,1,0\n0,1,0\n")
            write("two.csv","b,c,001\n0,0,1\n0,0,0\n")
            variances,_,correlations = GWAS(model,"map.csv","one.csv","two.csv";genetic_correlation=true)
            @test variances[variances.chr.=="2",:estimateGenVar] == [1.]
            @test sum(variances.numSNP)==3
            row = only(eachrow(correlations[correlations.chr.=="2",:]))
            @test row.estimate_cor ≈ 1
            @test row.probability_undefined == 0.5
            sliding = only(GWAS(model,"map.csv","one.csv";sliding_window=true))
            @test sliding[sliding.chr.=="2",:estimateGenVar] == [1.]
            write("bad.csv","001,001,c\n1,0,0\n")
            @test_throws ArgumentError GWAS(model,"map.csv","bad.csv")
        end
    end
end

@testset "Public single and multitrait posterior against conjugate solution" begin
    mktempdir() do dir
        ids = ["a$i" for i in 1:6]
        x = [0.,1.,2.,1.,0.,2.]
        z = [-1.,0.,1.,1.,0.,-1.]
        y = [-1.,0.,2.,1.,0.,-2.]
        for (name,df) in (("g",DataFrame(ID=ids,x=x)),("z",DataFrame(ID=ids,z1=z)),("y",DataFrame(ID=ids,y1=y,y2=reverse(y))))
            CSV.write(joinpath(dir,name*".csv"),df)
        end
        for (engine,traits) in ((:single,["y1"]),(:joint,["y1"]),(:joint,["y1","y2"]))
            layers = [Layer(layer_name=k,data_path=joinpath(dir,k*".csv")) for k in ("g","z","y")]
            # A proper Gaussian prior on each weight, with independent destinations.
            eq(a,b,ts) = Equation(from_layer_name=a,to_layer_name=b,equation=b*" = intercept + "*a,
                traits=ts,method="RR-BLUP",estimatePi=false,G=1.,G_is_marker_variance=true,
                R=1.,estimate_variance_R=false,estimate_variance_G=false)
            equations=[eq("g","z",["z1"]),eq("z","y",traits)]
            fit=runNNMM(layers,equations;engine,chain_length=3000,burnin=500,output_samples_frequency=1,
                double_precision=true,seed=101,printout_model_info=false,output_folder=joinpath(dir,"out"))
            if engine===:single
                result=fit["neural_networks_bias_and_weights"]
                m=only(result.Estimate)
                v=only(result.SD)^2
            else
                samples=[s.W[1,1] for s in fit.samples]
                m,v=mean(samples),var(samples)
                means=predictNNMM(fit,reshape([1.,9.,missing],:,1);target=:genetic).total_genetic.mean
                @test means[1,:]==means[2,:]==means[3,:]
                pred_layers=[Layer(layer_name="g",data=DataFrame(ID=["a","b"],x=[1.,missing]))]
                by_layer=predictNNMM(fit,pred_layers;target=:genetic).total_genetic.mean
                @test by_layer[1,:]==by_layer[2,:]
                file=joinpath(dir,"candidates.csv")
                write(file,"ID,x\n009,1\n9,9\n")
                from_file=predictNNMM(fit,[Layer(layer_name="g",data_path=file)];target=:genetic)
                @test from_file.ids==["009","9"]
                @test from_file.total_genetic.mean==by_layer
            end
            @info "Analytic RR-BLUP comparison" engine traits posterior_mean=m posterior_variance=v
            @test abs(m-1.2)<0.055
            @test abs(v-0.2)<0.035
        end
    end
end

@testset "Prior, ordinal scale, random blocks and nonlinear uncertainty" begin
    mt=revision_mt
    for diag in (true,false)
        eq=Equation(from_layer_name="z",to_layer_name="y",equation="y=intercept+z",
                    traits=["y1"],R=1.,df_R=4.,constraint_R=diag)
        _,r=NNMM.joint_priors(eq)
        p=mt.preparar_cov(r,1,1.)
        @test (p.nu,only(p.S))==(4.,2.)
    end
    X=reshape([0.,1.,2.,1.,0.,2.],:,1)
    Z=reshape([-1.,0.,1.,1.,0.,-1.],:,1)
    R=mt.CovariancePrior(diagonal=true,estimate=false,initial=1.)
    common=(;iterations=12,burnin=4,thin=1,seed=123,residual_y=R,printout_model_info=false)
    y=reshape([1.,2.,1.,2.,1.,2.],:,1)
    f=mt._fit_joint_matrices(X,Z,y;common...,response_types=[:ordinal])
    pred=predictNNMM(f,X)
    @test all(m->all(in((1,2)),m),pred.predictive_samples)
    @test all(m->all(isfinite,m),pred.liability_predictive_samples)
    @test all(x->isapprox(x,1),sum(pred.category_probabilities["y1"];dims=2))
    @test pred.conditional.mean[:,1] ≈ 1 .+ pred.category_probabilities["y1"][:,2]
    for name in (:environment,:animal)
        b=mt.RandomEffect(name=name,designs=[ones(6,1)],relationship=ones(1,1))
        fit=mt._fit_joint_matrices(X,Z,y;common...,random_y=[b])
        summary=summarizeNNMM(fit)
        @test isnothing(summary.heritability)
        @test all(isfinite,summary.marker_heritability_conditional.mean)
    end
    f=mt._fit_joint_matrices(X,Z,y;common...,activation=:relu)
    @test predictNNMM(f,X;seed=1).conditional.mean == predictNNMM(f,X;seed=2).conditional.mean
end

@testset "Censor-only records enter genotype QC" begin
    mktempdir() do dir
        ids=["a","b","c","d"]
        paths=[joinpath(dir,k*".csv") for k in ["g","z","y"]]
        CSV.write(paths[1],DataFrame(ID=ids,x=[0,0,1,2]))
        write(paths[2],"ID,z1\na,0.1\nb,0.2\nc,NA\nd,NA\n")
        write(paths[3],"ID,y1\na,NA\nb,NA\nc,NA\nd,NA\n")
        layers=[Layer(layer_name=k,data_path=p) for (k,p) in zip(["g","z","y"],paths)]
        eqs=[Equation(from_layer_name=a,to_layer_name=b,equation=b*"=intercept+"*a,
             traits=[b*"1"],method="RR-BLUP") for (a,b) in [("g","z"),("z","y")]]
        fit=runNNMM(layers,eqs;engine=:joint,response_types=[:censored],
            upper=reshape([Inf,Inf,1.,1.],:,1),chain_length=8,output_samples_frequency=1,
            seed=101,printout_model_info=false,output_folder=joinpath(dir,"fit"))
        @test fit.data.snps==["x"]
        @test fit.data.imputation_mean==[0.75]
        @test fit.data.train==1:4
        eqs[2].class_priors=Dict("typo"=>(method="BayesC",))
        @test_throws ArgumentError NNMM.validate_prior_classes(eqs[2],["z"])
    end
end

@testset "Independent random-effect G and mixed-model precision" begin
    term=NNMM.ModelTerm("animal",1,"y")
    model=NNMM.MME(1,AbstractString["y = animal"],[term],
        Dict{AbstractString,NNMM.ModelTerm}("y:animal"=>term),[:y],
        NNMM.Variance(1.,false,false,true,false,false))
    NNMM.configure_random_effects!(model,[(name="animal",G=4.)])
    @test only(only(model.rndTrmVec).Gi.val)==0.25
    mt=revision_mt
    Y=[1. 0.;2. 3.;3. 1.]
    R=[1. .3;.3 2.]
    prior=mt.CovariancePrior(initial=R,estimate=false)
    result=mt.runMixedModel(Y;residual=prior,iterations=8,burnin=0,thin=1,seed=73)
    # With one intercept per trait, X' (R^-1 kron I) X = n*R^-1.
    Q=size(Y,1)*inv(R)+0.01I
    mu=Q\(R\vec(sum(Y;dims=1)))
    U=cholesky(Symmetric(Q)).U
    rng=Xoshiro(73)
    for sample in result.samples
        @test sample.beta ≈ mu + U\randn(rng,2)
    end
end
