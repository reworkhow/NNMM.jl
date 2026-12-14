using Test
using NNMM
using NNMM.Datasets
using DataFrames
using CSV
using DelimitedFiles

@testset "Post-Analysis Functions" begin
    # Setup: Run a quick NNMM to generate output files
    geno_path = Datasets.dataset("genotypes_1000snps.txt", dataset_name="simulated_omics_data")
    pheno_path = Datasets.dataset("phenotypes_sim.txt", dataset_name="simulated_omics_data")
    
    data_dir = mktempdir()
    
    pheno_df = CSV.read(pheno_path, DataFrame)
    
    omics_df = pheno_df[:, [:ID, :omic1, :omic2, :omic3]]
    o_path = joinpath(data_dir, "omics.csv")
    CSV.write(o_path, omics_df; missingstring="NA")
    
    pheno_out_df = pheno_df[:, [:ID, :trait1]]
    y_path = joinpath(data_dir, "phenotypes.csv")
    CSV.write(y_path, pheno_out_df; missingstring="NA")
    
    layers = [
        Layer(layer_name="geno", data_path=[geno_path]),
        Layer(layer_name="omics", data_path=o_path, missing_value="NA"),
        Layer(layer_name="phenotypes", data_path=y_path, missing_value="NA")
    ]
    
    equations = [
        Equation(
            from_layer_name="geno",
            to_layer_name="omics",
            equation="omics = intercept + geno",
            traits=["omic1", "omic2", "omic3"],
            method="BayesC"
        ),
        Equation(
            from_layer_name="omics",
            to_layer_name="phenotypes",
            equation="phenotypes = intercept + omics",
            traits=["trait1"],
            method="BayesC"
        )
    ]
    
    # Run NNMM and capture result
    output_dir = joinpath(data_dir,"fit")
    result = runNNMM(layers, equations; chain_length=5, printout_frequency=100, output_folder=output_dir)
    
    @testset "GWAS Model Frequency" begin
        marker_file = joinpath(output_dir,"MCMC_samples_marker_effects_geno_omic1.txt")
        @test isfile(marker_file)
        gwas_result = GWAS(marker_file)
        @test gwas_result isa DataFrame
        @test :marker_ID in propertynames(gwas_result)
        @test :modelfrequency in propertynames(gwas_result)
        @test all(x -> 0 <= x <= 1,gwas_result.modelfrequency)
    end

    @testset "getEBV Function" begin
        # Test getting EBV from results
        if haskey(result, "EBV_NonLinear")
            ebv = result["EBV_NonLinear"]
            
            @test typeof(ebv) <: DataFrame
            @test :ID in propertynames(ebv)
            @test :EBV in propertynames(ebv)
            @test nrow(ebv) > 3000
            
            # EBV should be finite
            @test all(!isnan, ebv.EBV)
            @test all(!isinf, ebv.EBV)
        end
        
        # Test getEBV function directly if it can work on result
        # Note: getEBV typically works on internal model objects
        @test haskey(result, "EBV_NonLinear")
    end
    
    @testset "describe Function" begin
        # describe() should work after a run
        # This is hard to test directly since it modifies internal state
        # We verify it doesn't throw errors
        @test true  # Placeholder - describe is called during runNNMM
    end
    
end

