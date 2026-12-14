using Test, NNMM, CSV, DataFrames, Random

@testset "Fixed effects and priors by omics group" begin
    mktempdir() do dir
        rng = Xoshiro(19)
        ids = string.(1:40)
        groups = Dict("group_1"=>["a4","b4"], "group_2"=>["a12"])
        files = joinpath.(dir, ["g.csv","z.csv","y.csv"])
        CSV.write(files[1],DataFrame(ID=ids,s1=rand(rng,0:2,40),s2=rand(rng,0:2,40)))
        CSV.write(files[2],DataFrame(ID=ids,a4=randn(rng,40),b4=randn(rng,40),a12=randn(rng,40),
            batch4=repeat(["a","b"],20), batch12=repeat(["x","x","y","y"],10)))
        CSV.write(files[3],DataFrame(ID=ids,y1=randn(rng,40),y2=randn(rng,40)))
        for traits in (["y1","y2"], ["y1"])
            layers = [Layer(layer_name=n,data_path=p,missing_value=n=="geno" ? 9.0 : "NA")
                      for (n,p) in zip(["geno","omics","phenotypes"],files)]
            eq1 = Equation(from_layer_name="geno",to_layer_name="omics",omics_groups=groups,
                equation=["group_1 = intercept + batch4","group_2 = intercept + geno + batch12"])
            eq2 = Equation(from_layer_name="omics",to_layer_name="phenotypes",traits=traits,
                equation="phenotypes = intercept + group_2 + group_1",omics_groups=groups,
                class_priors=Dict("group_1"=>(method="BayesC",Pi=(length(traits)==2 ? 1.0 : 0.5),estimatePi=false),
                                  "group_2"=>(method="RR-BLUP",)))
            fit = runNNMM(layers,[eq1,eq2];chain_length=5,burnin=1,seed=3,output_folder=joinpath(dir,"fit"))
            if length(traits)==2
                @test fit.data.mask_z == Bool[1 1 1;1 1 0;0 0 1]
                @test all(s -> all(iszero,s.W[1:2,:]) && any(!iszero,s.W[3,:]), fit.samples)
                @test all(s -> all(iszero,s.Bz[.!fit.data.mask_z]),fit.samples)
                @test last(fit.samples).pi_W["group_1"] == [1,1]
                resumed = NNMM.NNMMMultitrait.loadNNMM(joinpath(dir,"fit","chain.bin"))
                NNMM.NNMMMultitrait.resumeNNMM!(resumed,1)
                NNMM.NNMMMultitrait.resumeNNMM!(fit,1)
                @test isequal(last(resumed.samples),last(fit.samples))
            else
                @test haskey(fit,"EBV_NonLinear")
            end
        end
    end
end
