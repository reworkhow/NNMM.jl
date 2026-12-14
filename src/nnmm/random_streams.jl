# Random streams belong to destinations, never to execution threads.
# Keep these streams alive across sweeps; drawing seeds inside @threads would
# make the result depend on scheduling again.
function destination_rngs(n::Integer; rng=Random.default_rng())
    n >= 0 || throw(ArgumentError("The number of destinations must be nonnegative"))
    [Random.Xoshiro(rand(rng, UInt64)) for _ in 1:n]
end

function sampler_destination_rngs(rngs, n::Integer)
    isnothing(rngs) && return destination_rngs(n)
    rngs isa AbstractVector && length(rngs) == n ||
        throw(ArgumentError("Supply exactly one RNG per destination, not per thread"))
    all(r -> r isa Random.AbstractRNG && !(r isa Random.TaskLocalRNG), rngs) ||
        throw(ArgumentError("Destination RNGs must have explicit, independent state"))
    allunique(objectid.(rngs)) ||
        throw(ArgumentError("Destinations must not share the same RNG object"))
    rngs
end

# seed=false requests fresh system entropy, even if the caller seeded its task.
# Record the resolved seed so an initially random run can be repeated later.
function resolve_nnmm_seed(seed)
    seed === false && return Int(rand(Random.RandomDevice(), UInt64) >> 1)
    seed isa Integer && !(seed isa Bool) && 0 <= seed <= typemax(Int) ||
        throw(ArgumentError("seed must be false or a nonnegative integer <= $(typemax(Int))"))
    Int(seed)
end

function record_nnmm_seed(folder, seed)
    write(joinpath(folder, "seed.txt"), string(seed, '\n'))
    println("NNMM effective random seed (saved in seed.txt): ", seed)
    nothing
end
