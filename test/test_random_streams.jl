using Test, Random, LinearAlgebra, Serialization, CSV, DataFrames, NNMM

# Use the actual kernels with independent residual columns. The serial
# reference deliberately visits destinations in reverse order.
function rng_sampler_fixture(method)
    r = Xoshiro(81)
    n, h = 37, 8
    p = method == :GBLUP ? n : 23
    X = method == :GBLUP ? Matrix(qr(randn(r,n,n)).Q) : randn(r,n,p)
    g = NNMM.Genotypes(AbstractString[string(i) for i in 1:n], string.(1:p),
        n, p, fill(0.5,1,p), 0.5p, true, X, false)
    g.ntraits = h
    g.mArray = collect(eachcol(X)); g.mRinvArray = g.mArray
    g.mpRinvm = [dot(x,x) for x in g.mArray]
    g.α = [0.1randn(r,p) for _ in 1:h]
    g.β = deepcopy(g.α); g.δ = [ones(p) for _ in 1:h]
    g.π = collect(range(0.1,0.8,length=h))
    g.G.val = Matrix(Diagonal(0.5 .+ rand(r,h)))
    g.gammaArray = 0.5 .+ rand(r,p); g.D = 0.5 .+ rand(r,p)
    E = [randn(r,n) for _ in 1:h]
    R = Matrix(Diagonal(0.5 .+ rand(r,h)))
    g, E, R
end

function rng_sweep!(method, g, E, R, streams; serial=false)
    if serial
        for k in reverse(eachindex(E))
            if method == :BayesC
                NNMM.BayesABC!(g.mArray,g.mRinvArray,g.mpRinvm,E[k],g.α[k],g.β[k],g.δ[k],
                    R[k,k],fill(g.G.val[k,k],g.nMarkers),g.π[k]; rng=streams[k])
            elseif method == :GBLUP
                NNMM.GBLUP!(g.genotypes,g.α[k],g.D,E[k],R[k,k],g.G.val[k,k],ones(g.nObs),g.nObs; rng=streams[k])
            else
                gamma = method == :RRBLUP ? [1.0] : g.gammaArray
                NNMM.BayesL!(g.mArray,g.mRinvArray,g.mpRinvm,E[k],g.α[k],gamma,R[k,k],g.G.val[k,k]; rng=streams[k])
            end
        end
    elseif method == :BayesC
        NNMM.megaBayesABC!(g,E,R,fill(g.G.val,g.nMarkers); rngs=streams)
    elseif method == :GBLUP
        NNMM.megaGBLUP!(g,E,R,ones(g.nObs); rngs=streams)
    elseif method == :RRBLUP
        NNMM.megaBayesC0!(g,E,R; rngs=streams)
    else
        NNMM.megaBayesL!(g,E,R; rngs=streams)
    end
end

rng_snapshots = Dict{String,Any}()
@testset "Destination-owned random streams" begin
    @test NNMM.resolve_nnmm_seed(0) == 0
    @test NNMM.resolve_nnmm_seed(42) == 42
    for invalid in (true, -1, 1.5, "42", nothing)
        @test_throws ArgumentError NNMM.resolve_nnmm_seed(invalid)
    end
    r = NNMM.destination_rngs(8; rng=Xoshiro(9))
    @test_throws ArgumentError NNMM.sampler_destination_rngs(r[1:4],8)
    @test_throws ArgumentError NNMM.sampler_destination_rngs(fill(r[1],8),8)
    @test_throws ArgumentError NNMM.sampler_destination_rngs(fill(Random.default_rng(),8),8)
    fresh = [NNMM.resolve_nnmm_seed(false) for _ in 1:8]
    @test allunique(fresh)

    for method in (:BayesC, :RRBLUP, :BayesL, :GBLUP)
        g, E, R = rng_sampler_fixture(method)
        refg, refE = deepcopy(g), deepcopy(E)
        initial = hcat(E...) + g.genotypes*hcat(g.α...)
        streams = NNMM.destination_rngs(8; rng=Xoshiro(72))
        refstreams = deepcopy(streams)
        for _ in 1:4
            rng_sweep!(method,g,E,R,streams)
            rng_sweep!(method,refg,refE,R,refstreams; serial=true)
            @test g.α == refg.α
            @test E == refE
            @test g.β == refg.β && g.δ == refg.δ
            @test hcat(E...) + g.genotypes*hcat(g.α...) ≈ initial
        end
        @test rand.(streams,UInt64) == rand.(refstreams,UInt64)
        rng_snapshots[string(method)] = deepcopy((g.α,g.β,g.δ,E))
        for _ in 1:20
            again, residual, R = rng_sampler_fixture(method)
            sr = NNMM.destination_rngs(8; rng=Xoshiro(72))
            for _ in 1:4; rng_sweep!(method,again,residual,R,sr); end
            @test (again.α,again.β,again.δ,residual) == rng_snapshots[string(method)]
        end
        # Omitted rngs still allocate streams serially before launching tasks.
        function implicit_stream_run()
            gg, ee, rr = rng_sampler_fixture(method)
            Random.seed!(93)
            rng_sweep!(method,gg,ee,rr,nothing)
            (gg.α,gg.β,gg.δ,ee)
        end
        @test implicit_stream_run() == implicit_stream_run()
        rng_snapshots[string(method)*"_implicit"] = implicit_stream_run()
    end
end

function rng_fit_fixture(dir)
    r = Xoshiro(301)
    n, p, h = 40, 13, 8
    ids = string.(1:n)
    M = rand(r,0:2,n,p)
    Z = (M .- 1)*randn(r,p,h)/sqrt(p) + randn(r,n,h)
    Y = Z*randn(r,h,2)/sqrt(h) + randn(r,n,2)
    z = DataFrame(Z,"z".*string.(1:h)); insertcols!(z,1,:ID=>ids)
    allowmissing!(z); z[1,:z1] = missing; z[2,:z4] = missing
    y = DataFrame(ID=ids,y1=Y[:,1],y2=Y[:,2]); allowmissing!(y); y[3,:y2] = missing
    geno = DataFrame(M,:auto); insertcols!(geno,1,:ID=>ids)
    paths = [joinpath(dir,s*".csv") for s in ("geno","omics","pheno")]
    for (path,table) in zip(paths,(geno,z,y)); CSV.write(path,table; missingstring="NA"); end
    paths
end

function rng_fit_snapshot(paths, dir, seed, ntraits)
    layers = [Layer(layer_name=name,data_path=path,missing_value=name=="geno" ? 9.0 : "NA")
              for (name,path) in zip(("geno","omics","pheno"),paths)]
    equations = [Equation(from_layer_name="geno",to_layer_name="omics",
        equation="omics = intercept + geno",traits="z".*string.(1:8),method="BayesC",Pi=0.6),
        Equation(from_layer_name="omics",to_layer_name="pheno",
        equation="pheno = intercept + omics",traits="y".*string.(1:ntraits),method="BayesC",Pi=0.4)]
    fit = runNNMM(layers,equations; chain_length=8,burnin=3,output_samples_frequency=1,
        seed,output_folder=dir,double_precision=true)
    used_seed = parse(Int,strip(read(joinpath(dir,"seed.txt"),String)))
    if ntraits == 1
        files = sort(filter(f->startswith(f,"MCMC_samples"),readdir(dir)))
        @test !isempty(files)
        return used_seed, [(f,read(joinpath(dir,f),String)) for f in files]
    end
    @test used_seed == fit.cfg.seed
    used_seed, fit.samples
end

@testset "Public seed replay: single and joint routes" begin
    mktempdir() do dir
        paths = rng_fit_fixture(dir)
        for nt in (1,2)
            # Disturb the caller RNG to check the run owns its seed.
            Random.seed!(100)
            used, baseline = rng_fit_snapshot(paths,joinpath(dir,"base$nt"),31,nt)
            @test used == 31
            for rep in 1:3
                rand(100rep)
                _, again = rng_fit_snapshot(paths,joinpath(dir,"repeat$(nt)_$rep"),31,nt)
                @test isequal(again,baseline)
            end
            _, different = rng_fit_snapshot(paths,joinpath(dir,"different$nt"),32,nt)
            @test !isequal(different,baseline)
            random_seed, random_run = rng_fit_snapshot(paths,joinpath(dir,"random$nt"),false,nt)
            _, replay = rng_fit_snapshot(paths,joinpath(dir,"replay$nt"),random_seed,nt)
            @test isequal(random_run,replay)
            rng_snapshots["fit$nt"] = baseline
        end
    end
end

# Optional snapshot for comparison in separate Julia processes with -t1/-t4.
if haskey(ENV,"NNMM_RNG_SNAPSHOT")
    serialize(ENV["NNMM_RNG_SNAPSHOT"],rng_snapshots)
end
