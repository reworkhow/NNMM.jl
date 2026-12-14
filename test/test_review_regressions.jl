using Test, NNMM, Random, LinearAlgebra, Statistics, CSV, DataFrames

@testset "Review regressions" begin
    @testset "BayesL scalar and one-column kernels" begin
        a = [2., -3.]; qs=zeros(2); qm=zeros(2)
        NNMM.calcSTQ!(qs,2,a,.25)
        NNMM.calcMTQ!(qm,2,1,[a],reshape([.25],1,1))
        @test qs == qm == a.^2/4
        draw(scale) = begin
            alpha=zeros(1); x=[[1.,-1.]]
            NNMM.BayesL!(x,x,[2.],[2.,-1.],alpha,[scale],1.,2.;rng=Xoshiro(42))
            only(alpha)
        end
        @test draw(1.) != draw(100.)
    end
    @testset "GBLUP with a prediction-only row" begin
        L=[cos(.6) sin(.6);-sin(.6) cos(.6)];D=[.7,1.4];w=[1.,0.];y=[2.,0.]
        Q=L'*Diagonal(w)*L+Diagonal(1 ./ D);expected_mean=Q\(L'*(w.*y))
        alpha=zeros(2);residual=copy(y);rng=Xoshiro(51);samples=zeros(2,15000)
        for i=1:16000
            NNMM.GBLUP!(L,alpha,D,residual,1.,1.,w,2;rng=rng)
            i>1000 && (samples[:,i-1000]=alpha)
        end
        @test vec(mean(samples,dims=2)) ≈ expected_mean atol=.04
        @test cov(samples;dims=2) ≈ inv(Q) atol=.05
        @test residual ≈ y-L*alpha
    end
    @testset "Alignment and contrasts" begin
        ids=["a","b","c","d"]
        z=DataFrame(ID=ids[1:3],z1=[1.,2.,3.],sex=["F","M","F"])
        y=DataFrame(ID=ids,y1=[1.,2.,3.,4.],sex=["F","M","F","M"])
        d=NNMM.align_layer_tables(ids,z,y)
        @test ismissing(d.z1[4])
        @test d.sex == y.sex
        @test_throws ArgumentError NNMM.align_layer_tables(ids,z,transform(y,:sex => (_->fill("X",4)) => :sex))
        terms=[NNMM.ModelTerm(s,1,"y1") for s in ["intercept","sex"]]
        mme=NNMM.MME(1,["y1=intercept+sex"],terms,Dict(t.trmStr=>t for t in terms),[:y1],NNMM.Variance(1.,4.,.5,true,false,true))
        NNMM.getMME(mme,d)
        @test size(mme.X,2) == rank(Matrix(mme.X)) == 2
        term=NNMM.ModelTerm("intercept",1,"z1")
        m=NNMM.MME(1,["z1=intercept"],[term],Dict(term.trmStr=>term),[:z1],NNMM.Variance(1.,4.,.5,true,false,true))
        m.nonlinear_function=identity;m.latent_traits=["z1"];m.yobs=Union{Missing,Float64}[1,2,3,missing]
        m.missingPattern=reshape(Bool[1,1,1,0],4,1)
        NNMM.getMME(m,DataFrame(ID=ids,z1=[1.,2.,3.,2.]))
        @test m.invweights == [1.,1.,1.,0.]
        @test only(m.mmeLhs) == 3.
    end
    @testset "Independent Pi initialization is bounded" begin
        h=64
        m=NNMM.Genotypes(["a","b"],["s"],2,1,reshape([.5],1,1),.5,true,reshape([0.,1.],2,1),false)
        m.ntraits=h;m.method="BayesC";m.π=0.;m.G=NNMM.Variance(Matrix{Float64}(I,h,h),4.,false,true,false,true)
        mme=NNMM.MME(h,["z$i=intercept" for i=1:h],NNMM.ModelTerm[],Dict{AbstractString,NNMM.ModelTerm}(),[Symbol("z$i") for i=1:h],NNMM.Variance(Matrix{Float64}(I,h,h),4.,false,true,false,true))
        mme.M=[m];mme.MCMCinfo=(;RRM=false,printout_model_info=false)
        NNMM.set_marker_hyperparameters_variances_and_pi(mme)
        @test m.π == 0.
        @test NNMM.missing_tokens(9.) == ["NA","9.0","9"]
    end
    mktempdir() do dir
        rng=Xoshiro(53); n=20; ids=["a$i" for i=1:n]
        paths=joinpath.(dir,["g.csv","z.csv","y.csv"])
        g=DataFrame(ID=ids,s1=rand(rng,0:2,n),s2=rand(rng,0:2,n))
        z=DataFrame(ID=ids,z1=randn(rng,n),z2=randn(rng,n))
        y=DataFrame(ID=ids,y1=100 .+randn(rng,n),y2=80 .+randn(rng,n))
        write_data(zz=z,yy=y) = foreach(p->CSV.write(p[1],p[2];missingstring="NA"),zip(paths,(g,zz,yy)))
        function setup(t=1; method="BayesC", pi=.8, fixed=false)
            layers=[Layer(layer_name=k,data_path=p) for (k,p) in zip(["g","z","y"],paths)]
            eq=[Equation(from_layer_name="g",to_layer_name="z",equation="z=intercept+g",traits=["z1","z2"],method=method,Pi=pi,estimatePi=false),
                Equation(from_layer_name="z",to_layer_name="y",equation=fixed ? "y=intercept+z+age" : "y=intercept+z",traits=["y$i" for i=1:t],method="RR-BLUP",covariate=fixed ? ["age"] : false)]
            layers,eq
        end
        fit(l,e;kw...)=runNNMM(l,e;seed=90,chain_length=6,burnin=1,output_folder=joinpath(dir,"out"),kw...)
        write_data()
        @testset "Fixed Pi, finite EPV and full stage summaries" begin
            for t in (1,2), pi in (0.,.8,1.)
                l,e=setup(t;pi)
                e[1].G=.5*Matrix{Float64}(I,2,2);e[1].G_is_marker_variance=true
                f=fit(l,e)
                if t==1
                    @test l[1].data[1].π == fill(pi,2)
                    @test all(isfinite,f["EPV_NonLinear"].EPV)
                    @test abs(mean(f["EPV_NonLinear"].EPV)-mean(y.y1)) < 5
                    @test haskey(f,"residual variance 2->3")
                    @test f["neural_networks_bias_and_weights"].weights == ["z1","z2"]
                    pi==1 && @test all(iszero,vcat(l[1].data[1].α...))
                else
                    @test f.A.pi == fill(pi,2)
                    pi==1 && @test all(iszero,f.A.efecto)
                end
            end
        end
        @testset "Absent rows equal explicitly missing omics" begin
            za=z[1:16,:];write_data(za)
            l,e=setup();a=fit(l,e)
            @test l[1].data[1].obsID == ids
            zz=NNMM.align_layer_tables(ids,za);write_data(zz)
            l,e=setup();b=fit(l,e)
            @test isequal(a,b)
            for t in (1,2)
                write_data(za);l,e=setup(t);c=fit(l,e;engine=:joint,printout_model_info=false)
                write_data(zz);l,e=setup(t);d=fit(l,e;engine=:joint,printout_model_info=false)
                @test c.data.train == collect(1:n)
                @test isequal(c.samples,d.samples)
                @test all(s -> s.Z[1:16,:] == Matrix(z[1:16,2:3]),c.samples)
            end
        end
        @testset "Overrides, validation and BayesL scales" begin
            write_data();l,e=setup();e[1].class_priors=Dict("g"=>(method="RR-BLUP",))
            fit(l,e);@test l[1].data[1].method == "RR-BLUP"
            l,e=setup();@test_throws ArgumentError runNNMM(l,e;chain_length=3,burnin=3)
            @test_throws ArgumentError fit(l,e;update_priors_frequency=1)
            e[1].activation_function="tanh";@test_throws ArgumentError fit(l,e)
            yy=copy(y);yy.age=Union{Missing,Float64}[missing;ones(n-1)];write_data(z,yy)
            for t in (1,2)
                l,e=setup(t;fixed=true);@test_throws ArgumentError fit(l,e)
            end
            write_data()
            gammas=[]
            for iterations in (1,2)
                l,e=setup(1;method="BayesL")
                e[1].G=.5*Matrix{Float64}(I,2,2);e[1].G_is_marker_variance=true;e[1].estimate_variance_G=false
                runNNMM(l,e;seed=90,chain_length=iterations,output_folder=joinpath(dir,"scale"))
                push!(gammas,copy(l[1].data[1].gammaArray))
            end
            @test gammas[1] != gammas[2]
        end
        @testset "Shared engine supports one response and core controls" begin
            write_data();l,e=setup()
            c=fit(l,e;engine=:joint,scale_y=[2.],fixed_precision=.02,printout_model_info=false)
            @test c.data.scale_y == [2.]
            @test c.cfg.fixed_precision == .02
            file=joinpath(dir,"checkpoint.bin");NNMM.NNMMMultitrait.saveNNMM(file,c)
            @test isequal(NNMM.NNMMMultitrait.loadNNMM(file).samples,c.samples)
            b=NNMM.NNMMMultitrait.RandomEffect(name=:animal,designs=[Matrix{Float64}(I,n,n)],relationship=Matrix{Float64}(I,n,n))
            l,e=setup();c=fit(l,e;engine=:joint,random_y=[b],printout_model_info=false)
            @test c.samples[1].random_y[1].designs === c.samples[2].random_y[1].designs
            @test c.samples[1].random_y[1].B !== c.samples[2].random_y[1].B
        end
        @testset "Partial BayesL and prediction-only animals" begin
            write_data();l,e=setup(1;method="BayesL");l[1].data_path=[paths[1],paths[1]]
            f=fit(l,e)
            @test length(l[1].data) == 2
            @test all(isfinite,f["EPV_NonLinear"].EPV)
            write_data();l,e=setup();e[1].traits=["z1"]
            fit(l,e);prior_A=copy(l[1].data[1].G.scale);prior_W=copy(l[2].data[1].G.scale)
            gp=vcat(g[[1],:],g);gp.ID[1]="candidate"
            CSV.write(paths[1],gp);l,e=setup();e[1].traits=["z1"]
            f=fit(l,e)
            @test l[1].data[1].G.scale ≈ prior_A
            @test l[2].data[1].G.scale ≈ prior_W
            @test "candidate" in f["EPV_Output_NonLinear"].ID
            yy=copy(y);yy.age=collect(range(0.;step=.1,length=n));CSV.write(paths[3],yy)
            l,e=setup(1;fixed=true);e[1].traits=["z1"]
            f=fit(l,e)
            @test isnan(only(f["EPV_Output_NonLinear"].EPV[f["EPV_Output_NonLinear"].ID .== "candidate"]))
            write_data()
        end
    end
end
