using NNMM, Random, Statistics, CSV, DataFrames, LinearAlgebra
const MT = NNMM.NNMMMultitrait

function simulate_panel(dir; seed=217)
    rng = Xoshiro(seed)
    n, p, h = 280, 16, 6
    train = 1:220
    candidates = 221:n
    ids = ["id$i" for i in 1:n]
    M = rand(rng, 0:2, n, p)
    X = M .- mean(M[train,:], dims=1)
    A, W, D = zeros(p,h), zeros(h,2), zeros(p,2)
    for k in 1:h
        A[k,k] = 1.4
        k <= 3 && (A[k+6,k] = -1.1)
    end
    W[1,1], W[2,1], W[3,2], W[4,1], W[5,2] = 1.4, -.9, 1.1, .75, -1.3
    D[13,1], D[14,2], D[15,2] = 1.3, -1.2, .9
    batch = rand(rng, Bool,n)
    age, depth = randn(rng,n), randn(rng,n)
    sex = rand(rng,Bool,n)
    Z = X*A + .55randn(rng,n,h)
    Z[:,1:3] .+= batch
    Z[:,4:6] .+= depth
    Y = Z*W + X*D + .65randn(rng,n,2)
    Y[:,1] .+= sex
    Y[:,2] .+= age
    groups = Dict("met"=>["m1","m2","m3"],"rna"=>["r1","r2","r3"])
    g = DataFrame(M,:auto)
    insertcols!(g,1,:ID=>ids)
    z = DataFrame(Z[train,:],vcat(groups["met"],groups["rna"]))
    insertcols!(z,1,:ID=>ids[train])
    z.batch = string.(batch[train])
    z.depth = depth[train]
    y = DataFrame(ID=ids[train], milk=Y[train,1], fat=Y[train,2],
                  sex=string.(sex[train]), age=age[train])
    layers = [begin
        path=joinpath(dir,name*".csv")
        CSV.write(path,table)
        Layer(layer_name=name,data_path=path,missing_value=name=="geno" ? 9.0 : "NA")
    end for (name,table) in zip(("geno","omics","pheno"),(g,z,y))]
    eq1 = Equation(from_layer_name="geno",to_layer_name="omics",omics_groups=groups,
        equation=["met = intercept + geno + batch","rna = intercept + geno + depth"],
        covariate=["depth"],method="BayesC",constraint_G=false,constraint_R=false)
    eq2 = Equation(from_layer_name="omics",to_layer_name="pheno",omics_groups=groups,
        equation=["milk = intercept + met + rna + geno + sex","fat = intercept + met + rna + geno + age"],
        covariate=["age"],method="BayesC",constraint_G=false,constraint_R=false)
    opts=Dict{Any,Any}(
        (:A,"met")=>(Pi=.65,estimatePi=true,beta=(2.,1.)),
        (:A,"rna")=>(Pi=.8,estimatePi=true,beta=(2.,1.)),
        (:W,"met")=>(Pi=Dict("milk"=>.3,"fat"=>.6),estimatePi=true,beta=(1.,1.)),
        (:W,"rna")=>(Pi=.5,estimatePi=true,beta=(1.,1.)),
        :D=>(Pi=.8,estimatePi=true,beta=(2.,1.)))
    (;layers,equations=[eq1,eq2],opts,M,ids,candidates,A,W,D,truth=X*(A*W+D))
end

function validate_example(dir; iterations=1600, burnin=600)
    s=simulate_panel(dir)
    fits=[runNNMM(s.layers,deepcopy(s.equations);bayesc=s.opts,chain_length=iterations,
        burnin,output_samples_frequency=5,seed,output_folder=joinpath(dir,"chain$seed"))
        for seed in (31,52,73)]
    rows=s.candidates
    predictions=[MT.predictNNMM(f,s.M[rows,:];snps=names(DataFrame(s.M,:auto)),
        ids=s.ids[rows],target=:genetic) for f in fits]
    u=mean([v.total_genetic.mean for v in predictions])
    println("Candidate genetic correlations ",[cor(u[:,j],s.truth[rows,j]) for j in 1:2])
    draws=reduce(vcat,[f.samples for f in fits])
    for (field,truth) in ((:inclusion_A,s.A),(:inclusion_W,s.W),(:inclusion_D,s.D))
        pip=mean([Float64.(getproperty(d,field)) for d in draws])
        println(field," mean PIP nonzero / null ",(mean(pip[truth.!=0]),mean(pip[truth.==0])))
    end
    for (label,extract) in (("A",d->d.pi_A),("W.met",d->d.pi_W["met"]),
            ("W.rna",d->d.pi_W["rna"]),("D",d->d.pi_D))
        println(label," posterior mean Pi ",mean(extract.(draws)))
        println(label," split Rhat ",[MT.chainDiagnostics([[extract(d)[j] for d in f.samples]
            for f in fits]).rhat for j in eachindex(extract(first(draws)))])
    end
    println("Candidate 1 split Rhat ",[MT.chainDiagnostics([[m[1,j] for m in v.samples]
        for v in predictions]).rhat for j in 1:2])
end

if abspath(PROGRAM_FILE)==@__FILE__
    mktempdir(validate_example)
end
