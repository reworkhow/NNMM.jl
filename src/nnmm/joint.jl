append!(NNMMMultitrait.checkpoint_sources, [@__FILE__, joinpath(@__DIR__, "check.jl"),
    joinpath(@__DIR__, "..", "markers", "MTBayesABC.jl"),
    joinpath(@__DIR__, "..", "core", "variance_components.jl"),
    joinpath(@__DIR__, "..", "markers", "MTBayesC0L.jl")])

# Bridge the joint residual and latent-node updates to NNMM's marker sampler.
function joint_column_norms(X)
    columns = eachcol(X)
    if Threads.nthreads() == 1 || length(X) < 100_000 || size(X, 2) < Threads.nthreads()
        return [dot(x, x) for x in columns]
    end
    norms = Vector{eltype(X)}(undef, size(X, 2))
    Threads.@threads for j in axes(X, 2)
        x = columns[j]
        norms[j] = dot(x, x)
    end
    return norms
end

function NNMMMultitrait.sample_marker_rows!(rng, c::NNMMMultitrait.EstadoConexion,
                                            X, E, R, ::Union{Val{:BayesA},Val{:BayesB},Val{:BayesC}})
    isempty(axes(X, 2)) && return
    patterns = [Float64.(row) for row in eachrow(c.patterns)]
    probabilities = Dict(p => weight for (p, weight) in zip(patterns, c.pi) if weight > 0)
    indices = Dict(p => k for (k, p) in enumerate(patterns))
    columns = eachcol(X)
    MTBayesABC_samplerII!(columns, columns, joint_column_norms(X),
        eachcol(E), eachcol(c.latente), eachcol(c.indicadores), eachcol(c.efecto),
        R, c.G, probabilities; rng)
    for (j, pattern) in enumerate(eachrow(c.indicadores))
        c.indices[j] = indices[pattern]
    end
end

# Both precisions are diagonal, so each response owns its residual column.
# Draw in the original marker-major order, in bounded batches, before threading.
function diagonal_rrblup!(rng, effects, X, E, R, G, norms)
    markers, responses = size(effects)
    residual_precision = 1 ./ diag(R)
    effect_precision = 1 ./ diag(G)
    batch_size = min(64, markers)
    noise = Matrix{eltype(effects)}(undef, responses, batch_size)
    for first_marker in 1:batch_size:markers
        batch = first_marker:min(first_marker + batch_size - 1, markers)
        for k in eachindex(batch), trait in 1:responses
            noise[trait, k] = randn(rng)
        end
        Threads.@threads for trait in 1:responses
            residual = view(E, :, trait)
            for (k, marker) in enumerate(batch)
                x = view(X, :, marker)
                old = effects[marker, trait]
                precision = norms[marker] * residual_precision[trait] + effect_precision[trait]
                rhs = (dot(x, residual) + norms[marker] * old) * residual_precision[trait]
                variance = inv(precision)
                updated = variance * (rhs - precision * old) + old + noise[trait, k] * sqrt(variance)
                effects[marker, trait] = updated
                BLAS.axpy!(old - updated, x, residual)
            end
        end
    end
end

function NNMMMultitrait.sample_marker_rows!(rng, c::NNMMMultitrait.EstadoConexion,
                                            X, E, R, ::Union{Val{:RRBLUP},Val{:BayesL}})
    isempty(axes(X, 2)) && return
    columns = eachcol(X)
    # MTBayesC0! (RR-BLUP) uses this kernel with a common unit scale.
    norms = joint_column_norms(X)
    G = only(c.G)
    if c.cfg.model === :RRBLUP && size(E, 2) > 2 && isdiag(R) && isdiag(G)
        diagonal_rrblup!(rng, c.efecto, X, E, R, G, norms)
    else
        scales = c.cfg.model === :BayesL ? c.local_scales : [1.0]
        MTBayesL!(columns, columns, norms, eachcol(E), eachcol(c.efecto), scales, R, G; rng)
    end
    copyto!(c.latente, c.efecto)
    fill!(c.indicadores, true)
end


joint_missing_tokens(layer) = missing_tokens(layer.missing_value)

function NNMMMultitrait.leer_tabla_csv(layer::Layer)
    path = layer.data_path isa AbstractVector ? only(layer.data_path) : layer.data_path
    table = CSV.File(path; delim=layer.separator, types=Dict(1=>String),
                     missingstring=joint_missing_tokens(layer))
    NNMMMultitrait.columnas_tabla(table, layer.layer_name)
end

# Preserve candidate IDs verbatim, including IDs equal to a numeric dosage
# sentinel. The fitted genotype decoder applies missing tokens only to SNPs.
function NNMMMultitrait.tabla_genotipos_prediccion(layer::Layer)
    if !(isnothing(layer.data) || (layer.data isa AbstractVector && isempty(layer.data)))
        return NNMMMultitrait.columnas_tabla(layer.data,layer.layer_name)
    end
    layer.header || throw(ArgumentError("Candidate genotypes require named SNPs"))
    path = layer.data_path isa AbstractVector ? only(layer.data_path) : layer.data_path
    table = CSV.File(path;delim=layer.separator,types=String,missingstring=nothing)
    NNMMMultitrait.columnas_tabla(table,layer.layer_name)
end

function joint_priors(eq)
    for option in (:random, :starting_value, :partial_connect_structure,
                   :estimate_scale_G, :estimate_scale_R)
        getproperty(eq, option) === false || throw(ArgumentError("Joint NNMM does not support $option"))
    end
    eq.G === false || eq.G_is_marker_variance ||
        throw(ArgumentError("Joint NNMM requires marker-scale G when specifying G"))
    dim = length(eq.traits)
    # NNMM uses df for the marginal prior. The joint IW parameter includes the trait dimension.
    prior(diagonal, estimate, value, df) = NNMMMultitrait.CovariancePrior(;
        diagonal, estimate, initial=value === false ? nothing : value,
        df=df + (diagonal ? 0 : dim-1))
    covariance = prior(eq.constraint_G, eq.estimate_variance_G, eq.G, eq.df_G)
    residual = prior(eq.constraint_R, eq.estimate_variance_R, eq.R, eq.df_R)
    model = eq.method == "RR-BLUP" ? :RRBLUP : Symbol(eq.method)
    mixture = model in (:BayesB, :BayesC)
    connection = NNMMMultitrait.Connection(; model, covariance,
        pi=model===:BayesC ? eq.Pi : mixture ? [eq.Pi, 1-eq.Pi] : nothing, estimate_pi=mixture && eq.estimatePi)
    return connection, residual
end

# Join named group settings into destination vectors while retaining one full G for A.
function configured_bayesc(connection, names, partitions, options, used)
    connection.model===:BayesC || return connection
    pi = fill(Float64(connection.pi),length(names))
    estimate = fill(connection.estimate_pi,length(names))
    beta = fill((1.0,1.0),length(names))
    for (key, rows) in partitions
        haskey(options,key) || continue
        push!(used,key)
        settings = options[key]
        settings isa Union{NamedTuple,AbstractDict} || throw(ArgumentError("Expected named BayesC settings for $key"))
        if haskey(settings,:patterns)
            length(partitions)==1 || throw(ArgumentError("Pattern probabilities require one setting for the entire connection"))
            all(in((:patterns,:Pi,:estimatePi,:alpha)),keys(settings)) || throw(ArgumentError("Invalid BayesC pattern setting for $key"))
            return NNMMMultitrait.Connection(model=:BayesC,covariance=connection.covariance,
                patterns=settings[:patterns],pi=get(settings,:Pi,nothing),
                estimate_pi=get(settings,:estimatePi,connection.estimate_pi),alpha=get(settings,:alpha,nothing))
        end
        all(in((:Pi,:estimatePi,:beta)),keys(settings)) || throw(ArgumentError("Unknown BayesC setting for $key"))
        for (field,values) in ((:Pi,pi),(:estimatePi,estimate),(:beta,beta))
            haskey(settings,field) || continue
            spec = settings[field]
            if spec isa AbstractDict
                Set(keys(spec))==Set(names[rows]) || throw(ArgumentError("Wrong destination names for $key.$field"))
            end
            for i in rows
                value = spec isa AbstractDict ? spec[names[i]] : spec
                if field===:Pi
                    value isa Real && 0<=value<=1 || throw(ArgumentError("Invalid exclusion probability"))
                elseif field===:estimatePi
                    value isa Bool || throw(ArgumentError("estimatePi must be boolean"))
                else
                    value isa Tuple && length(value)==2 && all(x->x isa Real && isfinite(x) && x>0,value) || throw(ArgumentError("Expected positive Beta shapes"))
                end
                values[i]=value
            end
        end
    end
    NNMMMultitrait.Connection(model=:BayesC,covariance=connection.covariance,pi=pi,
        estimate_by_output=estimate,beta_by_output=beta)
end

function sample_joint_posterior(layers, equations; chain_length, burnin,
                        output_samples_frequency,
                        seed, output_folder, double_precision,
                        center_z=nothing,scale_z=nothing,center_y=nothing,scale_y=nothing,standardize_markers=false,
                        bayesc=Dict(), fixed_effects_by_trait=Dict(), random_z=[], random_y=[], response_types=fill(:gaussian,length(equations[2].traits)), kwargs...)
    length(layers) == 3 || throw(ArgumentError("Joint NNMM requires three layers"))
    g, z, y = layers
    eq1, eq2 = equations
    groups = _normalize_omics_groups(eq2.omics_groups === false ? eq1.omics_groups : eq2.omics_groups)
    _validate_omics_groups(groups, eq1.traits)
    function class_equation(eq, name, fallback=name)
        copy_eq = deepcopy(eq)
        for (field,value) in pairs(_resolve_marker_prior(eq,name; fallback_class_name=fallback))
            setproperty!(copy_eq,field,value)
        end
        copy_eq
    end
    eq1 = class_equation(eq1,g.layer_name)
    base_eq = eq2
    eq2 = class_equation(base_eq,z.layer_name)
    a, rz = joint_priors(eq1)
    w, ry = joint_priors(eq2)
    blocks = NamedTuple[]
    terms = String.(strip.(split(last(split(eq2.equation,'=')), '+')))
    if groups !== false
        isempty(intersect(keys(groups),[g.layer_name,z.layer_name,y.layer_name])) || throw(ArgumentError("Group name conflicts with a layer"))
        selected = filter(in(keys(groups)),terms)
        for extra in values(fixed_effects_by_trait)
            isempty(intersect(extra,keys(groups))) || throw(ArgumentError("Use the same omics groups for all final traits"))
        end
        if !isempty(selected)
            z.layer_name in terms && throw(ArgumentError("Use either named groups or the combined omics layer"))
            allunique(selected) || throw(ArgumentError("Duplicate group in phenotype equation"))
            column_index = Dict(name => i for (i,name) in enumerate(eq1.traits))
            for name in selected
                connection,_ = joint_priors(class_equation(base_eq,name,z.layer_name))
                rows = [column_index[col] for col in groups[name]]
                push!(blocks,(;name,rows,connection))
            end
            eq2.equation = y.layer_name * " = " * join([filter(!in(selected),terms); z.layer_name]," + ")
        end
    end
    bayesc isa AbstractDict || throw(ArgumentError("bayesc must map connections to settings"))
    used = Set()
    apart = Any[:A => eachindex(eq1.traits)]
    if groups !== false
        for (name,columns) in groups
            push!(apart,(:A,name)=>findall(in(columns),eq1.traits))
        end
    end
    a = configured_bayesc(a,eq1.traits,apart,bayesc,used)
    if isempty(blocks)
        w = configured_bayesc(w,eq2.traits,[:W=>eachindex(eq2.traits)],bayesc,used)
    else
        blocks = [merge(b,(;connection=configured_bayesc(b.connection,eq2.traits,
            [(:W,b.name)=>eachindex(eq2.traits)],bayesc,used))) for b in blocks]
    end
    direct = g.layer_name in terms
    validate_prior_classes(eq1,[g.layer_name])
    validate_prior_classes(base_eq,[z.layer_name; [b.name for b in blocks]; direct ? [g.layer_name] : String[]])
    d = direct ? configured_bayesc(first(joint_priors(class_equation(base_eq,g.layer_name))),
        eq2.traits,[:D=>eachindex(eq2.traits)],bayesc,used) : nothing
    Set(keys(bayesc))==used || throw(ArgumentError("Unknown or unused BayesC connection or group"))
    equations = [eq1,eq2]
    path = g.data_path isa AbstractVector ? only(g.data_path) : g.data_path
    folder = output_folder
    omics = nnmm_get_omics(z.data_path; omics_name=eq1.traits, separator=z.separator,
        header=z.header, missing_value=joint_missing_tokens(z), output_folder=folder)
    pheno = read_phenotypes(y.data_path; separator=y.separator, header=y.header,
        missing_value=joint_missing_tokens(y), output_folder=folder)
    reference_ids = observed_ids((omics.data, pheno), (eq1.traits, eq2.traits))
    geno = nnmm_get_genotypes(path; separator=g.separator, header=g.header,
        quality_control=g.quality_control, MAF=g.MAF, missing_value=g.missing_value,
        center=false, reference_ids, informative_bounds=[kwargs[k] for k in (:lower,:upper) if haskey(kwargs,k)], double_precision=true, output_folder=folder)
    markers = String.(geno.markerID)
    frame = DataFrame(geno.genotypes, Symbol.(markers))
    insertcols!(frame, 1, :ID => geno.obsID)
    joint_layer(layer, data) = Layer(layer_name=layer.layer_name, data_path=layer.data_path, data=data)
    joint_layers = [joint_layer(g,frame), joint_layer(z,omics.data), joint_layer(y,pheno)]
    chain = NNMMMultitrait._fit_joint_layers(joint_layers, equations; snps=markers,
        connection_A=a, connection_W=w, weight_groups=blocks,
        connection_D=d,
        residual_z=rz, residual_y=ry, iterations=chain_length, burnin,
        thin=output_samples_frequency, seed=seed,
        fixed_effects_by_trait, random_z, random_y, response_types,
        center_z=isnothing(center_z) ? zeros(length(eq1.traits)) : center_z,
        scale_z=isnothing(scale_z) ? ones(length(eq1.traits)) : scale_z,
        center_y=isnothing(center_y) ? zeros(length(eq2.traits)) : center_y,
        scale_y=isnothing(scale_y) ? ones(length(eq2.traits)) : scale_y,
        center_markers=g.center, marker_missing_value=g.missing_value, standardize_markers, kwargs...)
    chain.data = merge(chain.data,(;omics_groups=deepcopy(groups)))
    chain.cfg = merge(chain.cfg,(;omics_groups=deepcopy(groups)))
    NNMMMultitrait.saveNNMM(joinpath(folder,"chain.bin"), chain)
    return chain
end
