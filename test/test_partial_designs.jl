using Test, NNMM, Random, LinearAlgebra, Statistics, CSV, DataFrames
const MT_PARTIAL=NNMM.NNMMMultitrait
@test !isdefined(MT_PARTIAL,:runNNMM)
@test :runNNMM ∉ names(MT_PARTIAL)
@testset "Empty inactive covariate is diagnosed before sampling" begin
    rng = Xoshiro(14)
    @test_logs (:warn, r"column 1 for phenotypes has no finite values") begin
        @test_throws ArgumentError MT_PARTIAL._fit_joint_matrices(randn(rng,8,2),
            randn(rng,8,2), randn(rng,8,2); covariates_y=fill(NaN,8,1),
            fixed_mask=Bool[1 1; 0 0], iterations=2, burnin=0, thin=1)
    end
end

@testset "Observed likelihood with full residual covariance" begin
    mt=MT_PARTIAL
    R=[1.4 .6; .6 .9]
    obs=Bool[1 0; 1 1; 0 1]
    Ps=mt.observed_precisions(R,obs)
    @test Ps[1][1,1] ≈ 1/R[1,1]
    @test Ps[1][1,1] != inv(R)[1,1]
    @test Ps[2] ≈ inv(R)
    x=[.3,1.2,-.4];E=[.7 0.;-.1 .8;0. -.5]
    L,r=mt.observed_information(x,E,Ps)
    direct(b)=sum(begin
        O=findall(obs[i,:]); e=E[i,O]-x[i]*b[O]
        -.5dot(e,R[O,O]\e)
    end for i in 1:3)
    b=[.2,-.3]
    @test direct(b)-direct(zeros(2)) ≈ dot(r,b)-.5dot(b,L*b)
    # An analytical Gaussian draw validates the fixed update, including NaN
    # for a covariate of an unobserved response (never read by the likelihood).
    Y=[.7 0.;-.1 .8;0. -.5];X=reshape([.3,1.2,NaN],:,1)
    B=zeros(1,2);mask=Bool[1 0];rng=Xoshiro(8);ref=copy(rng)
    q=.2+sum(X[i,1]^2*Ps[i][1,1] for i in 1:2)
    rhs=sum(X[i,1]*(Ps[i]*Y[i,:])[1] for i in 1:2)
    expected=mt.normal_precision(ref,reshape([q],1,1),[rhs])[1]
    mt.fixed_observed!(rng,B,X,E,obs,Ps,.2,mask)
    @test B[1,1] ≈ expected
    @test B[1,2]==0
    @test E[obs] ≈ (Y-mt.fixed_predictor(X,B,mask))[obs]
    @test all(iszero,E[.!obs])

    rng=Xoshiro(18);X=randn(rng,3,2);Y=copy(Y)
    prior=mt.CovariancePrior(initial=[.8 .2;.2 1.],estimate=false)
    configs=[mt.Connection(model=:BayesC,pi=[.3,.7],estimate_pi=true,covariance=prior),
             mt.Connection(covariance=prior),
             mt.Connection(model=:BayesC,patterns=Bool[0 0;1 0;0 1;1 1],covariance=prior),
             mt.Connection(model=:BayesB,covariance=mt.CovariancePrior(initial=[.8 .2;.2 1.]))]
    for cfg in configs
        c=mt.preparar_conexion(cfg,2,2,1.);E=copy(Y)
        for _ in 1:6
            mt.connection_observed!(rng,c,X,E,obs,Ps)
            @test E[obs] ≈ (Y-X*c.efecto)[obs]
            @test all(iszero,E[.!obs])
            @test all(iszero,c.efecto[.!c.indicadores])
        end
    end
    # Missing-residual augmentation does not alter observed residuals.
    E=copy(Y); completed=mt.complete_residuals(rng,E,obs,R)
    @test completed[obs]==E[obs]
    @test all(isfinite,completed)
    effect=mt.RandomEffect(name=:block,designs=[ones(3,1),ones(3,1)],relationship=ones(1,1))
    blocks=mt.prepare_random_blocks([effect],3,2)
    E=copy(Y)
    mt.random_observed!(rng,blocks,E,obs,Ps,1:3)
    @test E[obs] ≈ (Y-mt.random_contribution(blocks,3,2))[obs]
end

@testset "Weight groups, incompatible options and selection summaries" begin
    mt=MT_PARTIAL;c=mt.Connection()
    b(name,rows)=(;name,rows,connection=c)
    @test isnothing(mt.validate_weight_groups([b("a",[1])],3)) # Omitted rows allowed.
    for groups in ([b("a",[1]),b("b",[1,2])], [b("a",[1]),b("a",[2])],
                   [b("a",Int[])], [b("a",[1,1])], [b("a",[0])],
                   [b("a",[4])], [b("a",[1.5])], [b("a",[true])])
        @test_throws ArgumentError mt.validate_weight_groups(groups,3)
    end
    for cfg in (mt.Connection(beta_prior=(1.,1.)),mt.Connection(alpha=[1.]),
                mt.Connection(estimate_by_output=[false,false]),
                mt.Connection(model=:BayesB,beta_by_output=[(1.,1.),(1.,1.)]),
                mt.Connection(model=:BayesC,patterns=Bool[0 0;1 1],estimate_by_output=[true,false]),
                mt.Connection(model=:BayesC,patterns=Bool[0 0;1 1],beta_prior=(1.,1.)),
                mt.Connection(model=:BayesC,alpha=[1.,1.]))
        @test_throws ArgumentError mt.preparar_conexion(cfg,3,2,1.)
    end
    rr=mt.preparar_conexion(c,3,2,1.)
    info=mt.selection_summary(rr,[rr.pi],["y1","y2"])
    @test info.parameterization===:none && isnothing(info.exclusion_probability)
    pat=mt.preparar_conexion(mt.Connection(model=:BayesC,patterns=Bool[0 0;1 1]),3,2,1.)
    info=mt.selection_summary(pat,[pat.pi],["y1","y2"])
    @test info.parameterization===:patterns && info.patterns==Bool[0 0;1 1]
    @test isnothing(info.exclusion_probability)
end

@testset "Shared factor learns levels for each observed destination" begin
    mt=MT_PARTIAL
    ids=string.(1:6)
    response=Union{Missing,Float64}[1 missing;2 missing;3 1;4 2;missing 3;missing 4]
    table=(;ids,columnas=Dict("herd"=>["A","A","B","B","C","C"]))
    terms,X,names,encoding,mask,known=mt.trait_design(["herd"],Dict(),["y1","y2"],
        false,[table],ids,1:6,response,["geno","omics","pheno"])
    @test encoding.levels[1]["herd"]==["A","B"]
    @test encoding.levels[2]["herd"]==["B","C"]
    @test names==["herd=B","herd=C"]
    @test mask==Bool[1 1;1 0;0 1]
    @test known==Bool[1 0;1 0;1 1;1 1;0 1;0 1]
    @test_throws ArgumentError mt.trait_design(["herd"],Dict(),["y1","y2"],
        false,[table],ids,1:6,response,["geno","omics","pheno"];require_latent=true)
    mktempdir() do dir
        old=joinpath(dir,"v4.bin");write(old,"NNMM4\n")
        @test_throws ArgumentError mt.loadNNMM(old)
    end
end

@testset "Public partial records, per-trait factors, scales and checkpoint" begin
    mt=MT_PARTIAL
    mktempdir() do dir
        rng=Xoshiro(123);n=24;ids=string.(1:n+2)
        M=rand(rng,0:2,n+2,3)
        paths=joinpath.(dir,["g.csv","z.csv","y.csv"])
        CSV.write(paths[1],DataFrame(ID=ids,s1=M[:,1],s2=M[:,2],s3=M[:,3]))
        z=DataFrame(ID=ids[1:n],z1=randn(rng,n),z2=randn(rng,n),
                    batch_z=repeat(["A","B"],12),depth_z=randn(rng,n))
        allowmissing!(z,[:z1,:z2]);z[2,:z1]=missing;z[20,:z2]=missing
        CSV.write(paths[2],z;missingstring="NA")
        y=DataFrame(ID=ids[1:n],y1=randn(rng,n),y2=randn(rng,n),
                    age=randn(rng,n),lote=vcat(fill("unused",8),repeat(["A","B"],8)))
        allowmissing!(y,[:y1,:y2,:age,:lote]);y[17:24,:y1].=missing
        y[1:8,:y2].=missing;y[17:24,:age].=missing
        # Both an unused level and a missing factor outside its response rows.
        y[1,:lote]=missing
        CSV.write(paths[3],y;missingstring="NA")
        layers=[Layer(layer_name=name,data_path=path,missing_value=name=="geno" ? 9.0 : "NA",quality_control=false)
                for (name,path) in zip(["geno","omics","pheno"],paths)]
        groups=Dict("met"=>["z1"],"rna"=>["z2"])
        eqz=Equation(from_layer_name="geno",to_layer_name="omics",omics_groups=groups,
            equation=["met = intercept + geno + batch_z","rna = intercept + geno + depth_z"],
            covariate=["depth_z"],constraint_G=false,constraint_R=false)
        eqy=Equation(from_layer_name="omics",to_layer_name="pheno",omics_groups=groups,
            equation=["y1 = intercept + met + rna + geno + age","y2 = intercept + met + rna + geno + lote"],
            covariate=["age"],constraint_G=false,constraint_R=false,
            class_priors=Dict("rna"=>(method="RR-BLUP",)))
        options=Dict{Any,Any}((:W,"met")=>(Pi=Dict("y1"=>.2,"y2"=>.6),
            estimatePi=Dict("y1"=>false,"y2"=>true),beta=(2.,3.)))
        fit=runNNMM(layers,[eqz,eqy];bayesc=options,chain_length=10,burnin=4,seed=12,
            center_z=[.4,-.2],scale_z=[2.,3.],center_y=[10.,20.],scale_y=[4.,5.],
            output_folder=joinpath(dir,"fit"))
        @test fit.data.scale_y==[4.,5.] && fit.data.scale_z==[2.,3.]
        @test fit.data.Yo[1,1] ≈ (y[1,:y1]-10)/4
        @test !any(name->occursin("unused",name),fit.data.codificacion.nombres_y)
        @test all(s->all(isfinite,s.A)&&all(isfinite,s.W)&&isposdef(s.R),fit.samples)
        @test all(s->all(iszero,s.By[.!fit.data.fixed_mask]),fit.samples)
        @test all(s->all(iszero,s.Bz[.!fit.data.mask_z]),fit.samples)
        config=fit.cfg.efectiva_W["met"]
        @test config.beta_by_output==[(2.,3.),(2.,3.)]
        @test config.estimate_by_output==[false,true]
        summary=mt.summarizeNNMM(fit)
        @test summary.pi.W["rna"].parameterization===:none
        @test isnothing(summary.pi.W["rna"].exclusion_probability)
        @test summary.pi.W["met"].exclusion_probability[1] ≈ .2
        @test isnan(summary.phenotypic_predictor.mean[1,2])
        @test isfinite(summary.phenotypic_predictor.mean[1,1])
        @test isnan(summary.phenotypic_predictor.mean[20,1])
        @test isfinite(summary.phenotypic_predictor.mean[20,2])
        pred=mt.predictNNMM(fit,M[end-1:end,:];target=:genetic)
        for (s,u) in zip(fit.samples,pred.samples)
            @test u ≈ (fit.data.X[end-1:end,:]*(s.A*s.W+s.D)).*[4. 5.]
        end
        # Explicit environmental prediction restores the original response scale.
        i=9
        Xz=fit.data.Xz[i:i,2:end];Xy=fit.data.Xy[i:i,2:end]
        env=mt.predictNNMM(fit,M[i:i,:];covariates_z=Xz,covariates_y=Xy)
        expected=[(mt.fixed_predictor(fit.data.Xy[i:i,:],s.By,fit.data.fixed_mask)+
            (mt.fixed_predictor(fit.data.Xz[i:i,:],s.Bz,fit.data.mask_z)+fit.data.X[i:i,:]*s.A)*s.W+
            fit.data.X[i:i,:]*s.D).*[4. 5.].+[10. 20.] for s in fit.samples]
        @test env.conditional.mean ≈ mean(expected)
        @test_throws ArgumentError mt.predictNNMM(fit,M[end-1:end,:])
        restored=mt.loadNNMM(joinpath(dir,"fit","chain.bin"))
        mt.resumeNNMM!(fit,2);mt.resumeNNMM!(restored,2)
        @test isequal(fit.samples,restored.samples)
        @test_throws ArgumentError runNNMM(layers,[eqz,eqy];scale_y=[0.,1.],
            chain_length=5,burnin=2,output_folder=joinpath(dir,"invalid_scale"))
        # An actually observed y2 still requires its own fixed covariates.
        original_age = copy(y.age)
        for empty_value in (missing, NaN)
            y.age .= empty_value
            CSV.write(paths[3],y;missingstring="NA")
            @test_logs (:warn, r"'age'.*no usable values for y1") begin
                @test_throws ArgumentError runNNMM(layers,[eqz,eqy];chain_length=5,burnin=2,
                    output_folder=joinpath(dir,"empty_covariate"))
            end
        end
        y.age .= original_age
        y[9,:lote]=missing;CSV.write(paths[3],y;missingstring="NA")
        @test_throws ArgumentError runNNMM(layers,[eqz,eqy];chain_length=5,burnin=2,
            output_folder=joinpath(dir,"invalid_covariate"))
    end
end
