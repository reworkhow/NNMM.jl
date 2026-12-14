# Small executable usage example; not a scientific validation study.
# Run from the package root: julia --project=. research/multitrait/example_partial_records.jl
using NNMM, CSV, DataFrames, Random, Statistics
const PartialMT=NNMM.NNMMMultitrait

function example_partial_records(output_dir)
    mkpath(output_dir)
    rng=Xoshiro(180);n=40;ids=string.(1:n+4)
    M=rand(rng,0:2,n+4,6)
    geno=DataFrame(M,:auto);insertcols!(geno,1,:ID=>ids)
    omics=DataFrame(ID=ids[1:n],m1=randn(rng,n),m2=randn(rng,n),
        r1=randn(rng,n),r2=randn(rng,n),batch=repeat(["A","B"],20),depth=randn(rng,n))
    pheno=DataFrame(ID=ids[1:n],milk=randn(rng,n),fat=randn(rng,n),
        age=randn(rng,n),herd=repeat(["H1","H2"],20))
    allowmissing!(pheno,[:milk,:fat,:age,:herd])
    # No herd is needed where only milk is observed; no age where only fat is observed.
    pheno[1:10,:fat].=missing;pheno[1:10,:herd].=missing
    pheno[31:40,:milk].=missing;pheno[31:40,:age].=missing
    layers=[begin
        path=joinpath(output_dir,name*".csv");CSV.write(path,table;missingstring="NA")
        Layer(layer_name=name,data_path=path,missing_value=name=="geno" ? 9.0 : "NA")
    end for (name,table) in zip(("geno","omics","pheno"),(geno,omics,pheno))]
    groups=Dict("met"=>["m1","m2"],"rna"=>["r1","r2"])
    eqz=Equation(from_layer_name="geno",to_layer_name="omics",omics_groups=groups,
        equation=["met = intercept + geno + batch","rna = intercept + geno + depth"],
        covariate=["depth"],method="BayesC",constraint_G=false,constraint_R=false)
    eqy=Equation(from_layer_name="omics",to_layer_name="pheno",omics_groups=groups,
        equation=["milk = intercept + met + rna + geno + age","fat = intercept + met + rna + geno + herd"],
        covariate=["age"],method="BayesC",constraint_G=false,constraint_R=false)
    options=Dict{Any,Any}((:A,"met")=>(Pi=.8,estimatePi=true,beta=(2.,1.)),
        (:A,"rna")=>(Pi=.7,estimatePi=true),
        (:W,"met")=>(Pi=Dict("milk"=>.3,"fat"=>.6),estimatePi=true),
        (:W,"rna")=>(Pi=.5,estimatePi=true),:D=>(Pi=.8,estimatePi=true))
    # These transforms use only the fitting responses, never the candidates.
    oz=["m1","m2","r1","r2"];oy=["milk","fat"]
    cz=[mean(skipmissing(omics[!,k])) for k in oz];sz=[std(skipmissing(omics[!,k])) for k in oz]
    cy=[mean(skipmissing(pheno[!,k])) for k in oy];sy=[std(skipmissing(pheno[!,k])) for k in oy]
    fit=runNNMM(layers,[eqz,eqy];bayesc=options,chain_length=40,burnin=10,
        output_samples_frequency=2,seed=14,center_z=cz,scale_z=sz,center_y=cy,scale_y=sy,
        output_folder=joinpath(output_dir,"fit"))
    summary=PartialMT.summarizeNNMM(fit)
    println(summary.pi.W["met"])
    println(fit.cfg.efectiva_W["met"])
    # The fit may remove markers during QC: match the retained panel explicitly.
    panel=Matrix(geno[n+1:end,fit.data.snps])
    prediction=PartialMT.predictNNMM(fit,panel;snps=fit.data.snps,ids=ids[n+1:end],target=:genetic)
    println("Candidate marker-derived genetic values: ",prediction.total_genetic.mean)
    fit,prediction
end

if abspath(PROGRAM_FILE)==@__FILE__
    directory=isempty(ARGS) ? mktempdir() : only(ARGS)
    example_partial_records(directory)
    println("Example files: ",directory)
end
