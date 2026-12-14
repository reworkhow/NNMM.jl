module NNMMMultitrait
using LinearAlgebra, Random, Statistics
using SparseArrays: sparse, spdiagm
using Distributions: Normal, cdf
import ..NNMM: bayesl_scale, sampleGammaArray!, nnbayes_activation, scalar_activation_derivative

function alinear(tabla, ids_tabla, indice, name)
    size(tabla, 1) == length(ids_tabla) || throw(DimensionMismatch("Filas e ID de $name"))
    allunique(ids_tabla) || throw(ArgumentError("ID repetido en $name"))
    salida = Matrix{Union{Missing,Float64}}(missing, length(indice), size(tabla, 2))
    for (fila, id) in enumerate(ids_tabla)
        haskey(indice, id) || throw(ArgumentError("ID de $name sin genotipo: $id"))
        for k in axes(tabla, 2)
            v = tabla[fila, k]
            ismissing(v) && continue
            v isa Real && isfinite(Float64(v)) || throw(ArgumentError("Valor inválido en $name, ID $id, columna $k"))
            salida[indice[id], k] = v
        end
    end
    return salida
end

function normal_precision(rng, Q, d)
    C = cholesky(Symmetric(Q))
    return C \ d + C.U \ randn(rng, length(d))
end

import ..NNMM: Layer, Equation

function tabla_capa(layer)
    data = layer.data
    if isnothing(data) || (data isa AbstractVector && isempty(data))
        isempty(layer.data_path) && throw(ArgumentError("Faltan data de $(layer.layer_name)"))
        layer.header || throw(ArgumentError("Los archivos deben tener cabecera con nombres de columnas"))
        return leer_tabla_csv(layer)
    end
    return columnas_tabla(data,layer.layer_name)
end

function leer_tabla_csv end
function tabla_genotipos_prediccion end

function columnas_tabla(data,name)
    nombres = String.(propertynames(data))
    isempty(nombres) && throw(ArgumentError("Tabla vacía en $name"))
    columnas = Dict(n=>collect(getproperty(data,Symbol(n))) for n in nombres)
    ids = columnas[first(nombres)]
    allunique(ids) && !any(ismissing,ids) || throw(ArgumentError("ID inválidos en $name"))
    all(c->length(c)==length(ids),values(columnas)) || throw(DimensionMismatch("Columnas de distinta longitud"))
    return (;ids,nombres,columnas)
end

function terminos_ecuacion(eq; ampliado=false)
    lados = split(eq.equation,'=')
    length(lados)==2 && strip(first(lados))==eq.to_layer_name || throw(ArgumentError("Ecuación inválida: $(eq.equation)"))
    terminos = strip.(split(last(lados),'+'))
    allunique(terminos) && "intercept" in terminos && eq.from_layer_name in terminos ||
        throw(ArgumentError("La ecuación debe incluir intercept y $(eq.from_layer_name), sin términos repetidos"))
    (ampliado ? eq.method in ("RR-BLUP","BayesA","BayesB","BayesC","BayesL") : eq.method=="RR-BLUP") || throw(ArgumentError("Método no admitido en esta interfaz"))
    return terminos
end

function matriz_respuestas(tabla,nombres)
    isempty(nombres) && throw(ArgumentError("traits debe contener al menos una columna"))
    allunique(nombres) || throw(ArgumentError("traits contiene columnas repetidas"))
    all(n->haskey(tabla.columnas,n),nombres) || throw(ArgumentError("Falta alguna columna de traits"))
    return hcat((tabla.columnas[n] for n in nombres)...)
end



using Serialization, SHA
export predictNNMM, saveNNMM, loadNNMM, resumeNNMM!
export CovariancePrior, Connection, Residual, HMC, summarizeNNMM, chainDiagnostics

Base.@kwdef struct CovariancePrior
    diagonal::Bool = false
    estimate::Bool = true
    initial::Any = nothing
    df::Float64 = 6.0
    scale::Any = nothing
end

# Encode each factor using the levels observed for its own destination. Columns
# may be shared, but the reference level and active columns are trait-specific.
function invalid_fixed_effect(message)
    @warn message
    throw(ArgumentError(message))
end

unusable_fixed_value(v) = ismissing(v) || (v isa Real && !isfinite(v))

function trait_design(fy, fixed_effects_by_trait, traits, covariate, tables, ids, rows, response, nombres; require_latent=false)
    fixed_effects_by_trait isa AbstractDict || throw(ArgumentError("fixed_effects_by_trait must be a dictionary"))
    all(in(traits),keys(fixed_effects_by_trait)) || throw(ArgumentError("Unknown destination in fixed effects"))
    terms_by_trait = map(traits) do trait
        extra=get(fixed_effects_by_trait,trait,String[])
        extra isa AbstractVector{<:AbstractString} || throw(ArgumentError("Expected fixed terms for $trait"))
        isempty(intersect(extra,[nombres; "intercept"])) || throw(ArgumentError("Layers and intercept are not additional fixed terms"))
        union(fy,extra)
    end
    terms=union(fy,terms_by_trait...)
    continuous=covariate === false ? String[] : covariate isa AbstractString ? [String(covariate)] : String.(covariate)
    all(in(terms),continuous) || throw(ArgumentError("Unknown continuous covariate"))
    n,t=length(ids),length(traits)
    values_by_term=Dict{String,Vector{Any}}()
    for term in terms
        vals=Dict{Any,Any}()
        required=Set(ids[rows])
        for table in tables
            haskey(table.columnas,term) || continue
            for (id,v) in zip(table.ids,table.columnas[term])
                (ismissing(v) || !(id in required)) && continue
                haskey(vals,id) && !isequal(vals[id],v) && throw(ArgumentError("Conflicting $term for $id"))
                vals[id]=v
            end
        end
        values_by_term[term]=Any[get(vals,id,missing) for id in ids]
    end
    observed=[findall(!ismissing,view(response,:,k)) for k in 1:t]
    required_rows=[require_latent ? collect(rows) : observed[k] for k in 1:t]
    levels=[Dict{String,Vector{Any}}() for _ in 1:t]
    specs=Any[]; names=String[]; columns=Vector{Vector{Float64}}(); active=Vector{BitVector}()
    known=trues(n,t)
    for term in terms
        v=values_by_term[term]
        users=findall(k->term in terms_by_trait[k],1:t)
        for k in users
            required = required_rows[k]
            if !isempty(required) && all(i -> unusable_fixed_value(v[i]), required)
                invalid_fixed_effect("Fixed effect '$term' has no usable values for $(traits[k]) in the $(length(required)) required records. Check the input column.")
            end
            for i in required_rows[k]
                unusable_fixed_value(v[i]) && invalid_fixed_effect("Missing or nonfinite fixed effect '$term' for ID $(ids[i]), destination $(traits[k])")
                term in continuous && !(v[i] isa Real) && throw(ArgumentError("Continuous covariate $term must be numeric"))
            end
            if !(term in continuous)
                isempty(observed[k]) && throw(ArgumentError("Cannot learn levels of $term for entirely latent $(traits[k]); use an explicit matrix design"))
                levels[k][term]=filter(lev->any(isequal(lev),v[observed[k]]),unique(filter(!ismissing,v)))
                all(i->v[i] in levels[k][term],required_rows[k]) ||
                    throw(ArgumentError("Unestimated level of $term for latent destination $(traits[k]); supply an explicitly defined model"))
            end
            for i in 1:n
                valid=!ismissing(v[i]) && (!(v[i] isa Real) || isfinite(v[i]))
                valid = valid && (term in continuous ? v[i] isa Real : any(isequal(v[i]),levels[k][term]))
                known[i,k] &= valid
            end
        end
        candidates=term in continuous ? [nothing] : unique(Any[lev for k in users for lev in levels[k][term][2:end]])
        for lev in candidates
            mask=BitVector([k in users && (term in continuous || lev in levels[k][term][2:end]) for k in 1:t])
            col=fill(NaN,n)
            for i in 1:n
                ismissing(v[i]) && continue
                if term in continuous
                    v[i] isa Real && isfinite(v[i]) && (col[i]=Float64(v[i]))
                else
                    col[i]=Float64(isequal(v[i],lev))
                end
            end
            push!(specs,(;term,continuous=term in continuous,level=lev))
            push!(names,term in continuous ? term : "$term=$lev")
            push!(columns,col);push!(active,mask)
        end
    end
    X=isempty(columns) ? zeros(n,0) : hcat(columns...)
    mask=vcat(trues(1,t),isempty(active) ? falses(0,t) : permutedims(hcat(active...)))
    for k in 1:t
        obs=observed[k]
        # Entirely latent numeric designs are permitted only through the proper
        # prior/scale controls in runNNMM; categorical levels cannot be inferred.
        isempty(obs) && continue
        design=hcat(ones(length(obs)),X[obs,mask[2:end,k]])
        all(isfinite,design) && rank(design)==size(design,2) || throw(ArgumentError("Rank-deficient fixed design for $(traits[k])"))
    end
    encoding=(;columns=specs,levels,terms_by_trait,traits=collect(traits))
    return terms,X,names,encoding,mask,known
end

# Never multiply unknown covariates by zero coefficients in inactive traits.
function fixed_predictor(X,B,mask=nothing,known=nothing)
    out=zeros(size(X,1),size(B,2))
    for k in axes(B,2)
        a=isnothing(mask) ? collect(axes(B,1)) : findall(view(mask,:,k))
        out[:,k]=X[:,a]*B[a,k]
    end
    isnothing(known) || (out[.!known].=NaN)
    out
end

is_model_layer(x) = x isa Layer
is_model_equation(x) = x isa Equation

function _fit_joint_layers(layers::AbstractVector,equations::AbstractVector;snps, fixed_effects_by_trait,
    connection_A=nothing,connection_W=nothing,connection_D=nothing,residual_z=nothing,residual_y=nothing,kwargs...)
    length(layers)==3&&length(equations)==2||throw(ArgumentError("Tres capas y dos ecuaciones requeridas"))
    all(is_model_layer,layers)&&all(is_model_equation,equations)||throw(ArgumentError("Usa Layer y Equation de NNMMMultitrait"))
    e1,e2=equations
    e1.activation_function in ("linear","lineal")||throw(ArgumentError("Primera ecuación lineal requerida"))
    e1.to_layer_name==e2.from_layer_name||throw(ArgumentError("Las ecuaciones deben compartir capa ómica"))
    nombres=[e1.from_layer_name,e1.to_layer_name,e2.to_layer_name]
    allunique(nombres)&&Set(nombres)==Set(l.layer_name for l in layers)||throw(ArgumentError("Capas incompatibles"))
    t1=terminos_ecuacion(e1;ampliado=true);t2=terminos_ecuacion(e2;ampliado=true)
    tablas=Dict(l.layer_name=>tabla_capa(l) for l in layers);geno,omics,pheno=(tablas[n] for n in nombres)
    ids=geno.ids;ix=Dict(id=>i for (i,id) in enumerate(ids))
    Z=alinear(matriz_respuestas(omics,e1.traits),omics.ids,ix,"ómicas")
    Y=alinear(matriz_respuestas(pheno,e2.traits),pheno.ids,ix,"fenotipos")
    observed_y = .!ismissing.(Y)
    for key in (:lower,:upper)
        haskey(kwargs,key) || continue
        bounds=kwargs[key]
        size(bounds)==size(Y) || throw(DimensionMismatch("Censoring bounds must follow master IDs"))
        observed_y .|= isfinite.(bounds)
    end
    cy=findall(vec(any(observed_y,dims=2)))
    train=findall(vec(any(.!ismissing.(Z),dims=2).|any(observed_y,dims=2)))
    fz=filter(n->!(n in ("intercept",nombres[1])),t1);fy=filter(n->!(n in ("intercept",nombres[1],nombres[2])),t2)
    zterms = hasproperty(e1,:trait_fixed_terms) && !isnothing(e1.trait_fixed_terms) ? e1.trait_fixed_terms : Dict()
    fz,Xz,nz,lz,mask_z,known_z = trait_design(fz,zterms,e1.traits,e1.covariate,values(tablas),ids,train,Z,nombres;require_latent=true)
    fy,Xy,ny,ly,fixed_mask,known_y = trait_design(fy,fixed_effects_by_trait,e2.traits,e2.covariate,values(tablas),ids,cy,ifelse.(observed_y,1.,missing),nombres)
    isempty(intersect(snps,union(fz,fy))) && !(first(geno.nombres) in union(snps,fz,fy)) || throw(ArgumentError("SNP, ID and fixed effects must be distinct"))
    metodo(e)=e.method=="RR-BLUP" ? :RRBLUP : Symbol(e.method)
    ca=isnothing(connection_A) ? Connection(model=metodo(e1),covariance=CovariancePrior(diagonal=e1.constraint_G,df=max(6.,length(e1.traits)+2.))) : connection_A
    cw=isnothing(connection_W) ? Connection(model=metodo(e2),covariance=CovariancePrior(diagonal=e2.constraint_G,df=max(6.,length(e2.traits)+2.))) : connection_W
    ca.model==metodo(e1)&&cw.model==metodo(e2)||throw(ArgumentError("method y Connection.model deben coincidir"))
    ca.covariance.diagonal==e1.constraint_G&&cw.covariance.diagonal==e2.constraint_G||throw(ArgumentError("Restricciones de Equation y Connection incompatibles"))
    rz=isnothing(residual_z) ? CovariancePrior(diagonal=e1.constraint_R,df=max(6.,length(e1.traits)+2.)) : residual_z
    ry=isnothing(residual_y) ? CovariancePrior(diagonal=e2.constraint_R,df=max(6.,length(e2.traits)+2.)) : residual_y
    rz.diagonal==e1.constraint_R&&ry.diagonal==e2.constraint_R||throw(ArgumentError("Restricciones residuales incompatibles"))
    directo=nombres[1] in t2
    !directo&&!isnothing(connection_D)&&throw(ArgumentError("connection_D requiere + $(nombres[1]) en ecuación final"))
    cd=directo ? (isnothing(connection_D) ? Connection(covariance=CovariancePrior(diagonal=e2.constraint_G,df=max(6.,length(e2.traits)+2.))) : connection_D) : nothing
    st=_fit_joint_matrices(matriz_respuestas(geno,snps),Z,Y;ids,snps,omics=e1.traits,traits=e2.traits,
        covariates_z=Xz,covariates_y=Xy, fixed_mask, mask_z,known_z,known_y,connection_A=ca,connection_W=cw,connection_D=cd,residual_z=rz,residual_y=ry,activation=e2.activation_function,kwargs...)
    st.data=merge(st.data,(;codificacion=(;capas=nombres,nombres_z=nz,nombres_y=ny,niveles_z=lz,niveles_y=ly,terminos_z=fz,terminos_y=fy,covariate_z=e1.covariate,covariate_y=e2.covariate)))
    st
end
Base.@kwdef struct Connection
    model::Symbol = :RRBLUP
    covariance::CovariancePrior = CovariancePrior()
    patterns::Any = nothing
    pi::Any = nothing
    estimate_pi::Bool = false
    estimate_by_output::Union{Nothing,Vector{Bool}} = nothing
    beta_by_output::Union{Nothing,Vector{Tuple{Float64,Float64}}} = nothing
    beta_prior::Union{Nothing,Tuple{Float64,Float64}} = nothing
    alpha::Any = nothing
end
const Residual = CovariancePrior
Base.@kwdef struct HMC
    step_size::Float64 = 0.08
    steps::Int = 12
    adapt::Bool = false
    target::Float64 = 0.8
    mass::Any = nothing
    force::Bool = false
end

function gamma_nn(rng, a)
    a > 0 && isfinite(a) || throw(ArgumentError("shape Gamma positivo y finito"))
    a < 1 && return gamma_nn(rng,a+1)*rand(rng)^(1/a)
    d=a-1/3; c=inv(sqrt(9d))
    while true
        x=randn(rng); v=1+c*x
        v<=0 && continue
        v=v^3; u=rand(rng)
        (u < 1-0.0331*x^4 || log(u)<x*x/2+d*(1-v+log(v))) && return d*v
    end
end
function iw_nn(rng, S, nu)
    d=size(S,1); T=zeros(d,d)
    for j in 1:d
        T[j,j]=sqrt(2gamma_nn(rng,(nu-j+1)/2))
        T[j+1:end,j]=randn(rng,d-j)
    end
    H=cholesky(Symmetric(S)).L/UpperTriangular(T')
    Matrix(Symmetric(H*H'))
end
function matriz_cov(x,d,name)
    C=x isa Number ? Matrix{Float64}(I,d,d)*x : Matrix{Float64}(x)
    size(C)==(d,d) && all(isfinite,C) && issymmetric(C) && isposdef(C) ||
        throw(ArgumentError("$name debe ser $d × $d, simétrica definida positiva y finita"))
    C
end
function preparar_cov(c::CovariancePrior,d,valor)
    nu=c.df
    nu > (c.diagonal ? 2 : d+1) && isfinite(nu) ||
        throw(ArgumentError("df debe superar $(c.diagonal ? 2 : d+1) para un prior con mean finita"))
    G=matriz_cov(isnothing(c.initial) ? valor : c.initial,d,"covariance initial")
    S=matriz_cov(isnothing(c.scale) ? G*(nu-(c.diagonal ? 2 : d+1)) : c.scale,d,"scale prior")
    c.diagonal && (!isdiag(G)||!isdiag(S)) && throw(ArgumentError("Una restricción diagonal requiere initial y scale diagonales"))
    (;G,S,nu,diagonal=c.diagonal,estimate=c.estimate)
end
function sortear_cov(rng,c,C,n)
    !c.estimate && return copy(c.G)
    c.diagonal ? Matrix(Diagonal([(c.S[k,k]+C[k,k])/(2gamma_nn(rng,(c.nu+n)/2)) for k in axes(C,1)])) : iw_nn(rng,c.S+C,c.nu+n)
end
mutable struct EstadoConexion
    cfg::Connection
    prior::Any
    efecto::Matrix{Float64}
    latente::Matrix{Float64}
    indicadores::BitMatrix
    patterns::BitMatrix
    indices::Vector{Int}
    pi::Vector{Float64}
    alpha::Vector{Float64}
    G::Vector{Matrix{Float64}}
    local_scales::Vector{Float64}
end
effective_beta(c)=isnothing(c.beta_prior) ? (1.,1.) : c.beta_prior
function preparar_conexion(c::Connection,p,d,valor)
    c.model in (:RRBLUP,:BayesA,:BayesB,:BayesC,:BayesL) || throw(ArgumentError("Unsupported connection model: $(c.model)"))
    dense = c.model in (:RRBLUP,:BayesA,:BayesL)
    independent=c.model===:BayesC && isnothing(c.patterns)
    if !independent && (!isnothing(c.estimate_by_output) || !isnothing(c.beta_by_output) || !isnothing(c.beta_prior))
        throw(ArgumentError("Per-output flags and Beta priors require independent BayesC without patterns"))
    end
    dense && (!isnothing(c.alpha)||!isnothing(c.patterns)||c.estimate_pi||!isnothing(c.pi)) && throw(ArgumentError("$(c.model) does not use mixture options"))
    c.model in (:BayesA,:BayesB) && !c.covariance.estimate && throw(ArgumentError("$(c.model) requiere covariances por locus estimadas"))
    if c.model === :BayesC && isnothing(c.patterns)
        isnothing(c.alpha) || throw(ArgumentError("Independent BayesC uses beta_prior"))
        pi = isnothing(c.pi) ? fill(0.5,d) : c.pi isa Real ? fill(Float64(c.pi),d) : Float64.(collect(c.pi))
        pi isa Vector && length(pi)==d && all(x -> 0<=x<=1,pi) || throw(ArgumentError("Expected one exclusion probability per destination"))
        all(x -> isfinite(x) && x>0,effective_beta(c)) || throw(ArgumentError("Invalid Beta parameters"))
        isnothing(c.estimate_by_output) || length(c.estimate_by_output)==d || throw(DimensionMismatch("estimate flags"))
        isnothing(c.beta_by_output) || (length(c.beta_by_output)==d && all(v->all(x->isfinite(x)&&x>0,v),c.beta_by_output)) || throw(ArgumentError("Invalid per-output Beta prior"))
        prior=preparar_cov(c.covariance,d,valor)
        return EstadoConexion(c,prior,zeros(p,d),zeros(p,d),falses(p,d),falses(0,d),Int[],pi,Float64[],[copy(prior.G)],Float64[])
    end
    raw=isnothing(c.patterns) ? (dense ? trues(1,d) : vcat(falses(1,d),trues(1,d))) : c.patterns
    raw isa AbstractMatrix && size(raw,2)==d && size(raw,1)>0 && all(x->x in (0,1),raw) || throw(ArgumentError("Patrones binarios con $d columnas"))
    pat=BitMatrix(raw); k=size(pat,1)
    allunique([Tuple(r) for r in eachrow(pat)]) || throw(ArgumentError("Patrones repetidos"))
    isnothing(c.pi) || c.pi isa AbstractVector || throw(ArgumentError("Pattern probabilities must be a vector, one entry per pattern"))
    isnothing(c.alpha) || c.alpha isa AbstractVector || throw(ArgumentError("Dirichlet shapes must be a vector"))
    pi=isnothing(c.pi) ? fill(1/k,k) : Float64.(c.pi)
    length(pi)==k && all(x->isfinite(x)&&x>=0,pi) && sum(pi)≈1 || throw(ArgumentError("pi: probabilidades no negativas de suma uno"))
    alpha=isnothing(c.alpha) ? ones(k) : Float64.(c.alpha)
    length(alpha)==k && all(x->isfinite(x)&&x>0,alpha) || throw(ArgumentError("alpha Dirichlet debe ser positivo"))
    prior=preparar_cov(c.covariance,d,valor)
    # NNMM BayesL uses Gamma((d+1)/2, scale=8) local scales.
    scales = c.model === :BayesL ? fill(Float64(bayesl_scale(d)),p) : Float64[]
    if c.model === :BayesL
        prior = merge(prior, (;G=prior.G/bayesl_scale(d), S=prior.S/bayesl_scale(d)))
    end
    EstadoConexion(c,prior,zeros(p,d),zeros(p,d),falses(p,d),pat,ones(Int,p),pi,alpha,
        [copy(prior.G) for _ in 1:(c.model in (:BayesA,:BayesB) ? p : 1)], scales)
end

function validate_weight_groups(groups,h)
    all(b->hasproperty(b,:name) && hasproperty(b,:rows) && hasproperty(b,:connection),groups) ||
        throw(ArgumentError("Each weight group needs name, rows and connection"))
    allunique(string(b.name) for b in groups) || throw(ArgumentError("Weight-group names must be unique"))
    seen=Set{Int}()
    for b in groups
        b.rows isa AbstractVector || throw(ArgumentError("Rows of group $(b.name) must be a vector or range"))
        isempty(b.rows) && throw(ArgumentError("Weight group $(b.name) is empty"))
        all(i->i isa Integer && !(i isa Bool) && 1<=i<=h,b.rows) || throw(ArgumentError("Invalid row in weight group $(b.name)"))
        allunique(b.rows) || throw(ArgumentError("Repeated row in weight group $(b.name)"))
        isempty(intersect(seen,b.rows)) || throw(ArgumentError("Overlapping weight groups: $(b.name)"))
        union!(seen,b.rows)
        b.connection isa Connection || throw(ArgumentError("Invalid Connection in group $(b.name)"))
    end
    nothing
end

parameterization(c)=c.cfg.model in (:RRBLUP,:BayesA,:BayesL) ? :none : isempty(c.patterns) ? :independent : :patterns
function effective_connection(c,destinations;group=nothing)
    isnothing(c) && return nothing
    mode=parameterization(c); k=length(destinations)
    flags=mode===:independent ? (isnothing(c.cfg.estimate_by_output) ? fill(c.cfg.estimate_pi,k) : copy(c.cfg.estimate_by_output)) : nothing
    beta=mode===:independent ? (isnothing(c.cfg.beta_by_output) ? fill(effective_beta(c.cfg),k) : copy(c.cfg.beta_by_output)) : nothing
    (;model=c.cfg.model,parameterization=mode,group,destinations=collect(destinations),prior=c.prior,
      pi_initial=mode===:none ? nothing : copy(c.pi),estimate_pi=mode===:patterns ? c.cfg.estimate_pi : nothing,
      estimate_by_output=flags,beta_by_output=beta,
      patterns=mode===:patterns ? copy(c.patterns) : nothing,
      alpha=mode===:patterns ? copy(c.alpha) : nothing)
end
function selection_summary(c,draws,destinations;group=nothing)
    mode=parameterization(c)
    (;model=c.cfg.model,parameterization=mode,group,destinations=collect(destinations),
      exclusion_probability=mode===:independent ? mean(draws) : nothing,
      pattern_probability=mode===:patterns ? mean(draws) : nothing,
      patterns=mode===:patterns ? copy(c.patterns) : nothing)
end

function sample_marker_rows! end

# Integrate one latent slab coordinate conditional on all other coordinates.
function independent_bayesc!(rng,c,X,E,R)
    P = Matrix(inv(cholesky(Symmetric(R))))
    Q = inv(cholesky(Symmetric(only(c.G))))
    for j in axes(X,2)
        x = view(X,:,j)
        latent = view(c.latente,j,:)
        norm2 = dot(x,x)
        score = P * (E' * x)
        for k in eachindex(latent)
            old = c.efecto[j,k]
            q = Q[k,k]
            mu = latent[k] - dot(view(Q,k,:),latent)/q
            precision = q + norm2*P[k,k]
            rhs = q*mu + score[k] + norm2*P[k,k]*old
            post_mean = rhs/precision
            logbf = (log(q/precision) + rhs*post_mean - q*mu^2)/2
            pi = c.pi[k]
            u = rand(rng)
            included = pi==0 || (pi<1 && log(u)-log1p(-u)<log1p(-pi)+logbf-log(pi))
            latent[k] = included ? post_mean+randn(rng)/sqrt(precision) : mu+randn(rng)/sqrt(q)
            c.indicadores[j,k] = included
            c.efecto[j,k] = included ? latent[k] : 0.
            delta = old-c.efecto[j,k]
            BLAS.axpy!(delta,x,view(E,:,k))
            BLAS.axpy!(norm2*delta,view(P,:,k),score)
        end
    end
end

function barrer_conexion!(rng,c::EstadoConexion,X,E,R)
    independent = c.cfg.model === :BayesC && isempty(c.patterns)
    if independent
        independent_bayesc!(rng,c,X,E,R)
    else
        sample_marker_rows!(rng,c,X,E,R,Val(c.cfg.model))
    end
    update_connection_prior!(rng,c,size(X,2))
end
function update_connection_prior!(rng,c,p)
    independent=c.cfg.model===:BayesC && isempty(c.patterns)
    if independent && (c.cfg.estimate_pi || !isnothing(c.cfg.estimate_by_output))
        for k in eachindex(c.pi)
            !isnothing(c.cfg.estimate_by_output) && !c.cfg.estimate_by_output[k] && continue
            a,b = isnothing(c.cfg.beta_by_output) ? effective_beta(c.cfg) : c.cfg.beta_by_output[k]
            included = count(view(c.indicadores,:,k))
            x = gamma_nn(rng,a+p-included)
            c.pi[k] = x/(x+gamma_nn(rng,b+included))
        end
    elseif c.cfg.estimate_pi
        cuentas=[count(==(k),c.indices) for k in eachindex(c.pi)]
        c.pi .= [gamma_nn(rng,c.alpha[k]+cuentas[k]) for k in eachindex(c.pi)]
        c.pi ./= sum(c.pi)
    end
    if c.prior.estimate
        if c.cfg.model in (:BayesA,:BayesB)
            for j in axes(c.latente,1)
                v=c.latente[j,:]; c.G[j]=sortear_cov(rng,c.prior,v*v',1)
            end
        else
            weighted = c.cfg.model === :BayesL ? c.latente ./ c.local_scales : c.latente
            c.G[1]=sortear_cov(rng,c.prior,c.latente'*weighted,size(c.latente,1))
        end
    end
    if c.cfg.model === :BayesL
        sampleGammaArray!(c.local_scales,eachcol(c.latente),only(c.G); rng)
    end
end
# P_i embeds inv(R[O_i,O_i]); it is NOT the O_i block of inv(R).
function observed_precisions(R,observed)
    t=size(R,1); cache=Dict{Tuple,Matrix{Float64}}(); out=Matrix{Float64}[]
    for row in eachrow(observed)
        key=Tuple(row)
        if !haskey(cache,key)
            O=findall(row); P=zeros(t,t)
            isempty(O) || (P[O,O]=inv(cholesky(Symmetric(R[O,O]))))
            cache[key]=P
        end
        push!(out,cache[key])
    end
    out
end

function observed_information(x,E,precisions)
    t=size(E,2); L=zeros(t,t); r=zeros(t)
    for i in axes(E,1)
        P=precisions[i]
        L .+= abs2(x[i]).*P
        r .+= x[i].*(P*view(E,i,:))
    end
    L,r
end

function adjust_observed!(E,x,effect,observed,sign)
    for k in axes(E,2),i in axes(E,1)
        observed[i,k] && (E[i,k]+=sign*x[i]*effect[k])
    end
end

function connection_observed!(rng,c,X,E,observed,precisions)
    independent=c.cfg.model===:BayesC && isempty(c.patterns)
    prior_precisions=[inv(cholesky(Symmetric(G))) for G in c.G]
    for j in axes(X,2)
        x=view(X,:,j)
        adjust_observed!(E,x,view(c.efecto,j,:),observed,1.)
        L,r=observed_information(x,E,precisions)
        Q=prior_precisions[length(prior_precisions)==1 ? 1 : j]
        c.cfg.model === :BayesL && (Q = Q / c.local_scales[j])
        if independent
            b=view(c.latente,j,:); a=view(c.efecto,j,:)
            for k in eachindex(a)
                q=Q[k,k]; mu=b[k]-dot(view(Q,k,:),b)/q
                precision=q+L[k,k]
                rhs=q*mu+r[k]-dot(view(L,k,:),a)+L[k,k]*a[k]
                m=rhs/precision
                logbf=(log(q/precision)+rhs*m-q*mu^2)/2
                pi=c.pi[k];u=rand(rng)
                included=pi==0 || (pi<1 && log(u)-log1p(-u)<log1p(-pi)+logbf-log(pi))
                b[k]=included ? m+randn(rng)/sqrt(precision) : mu+randn(rng)/sqrt(q)
                c.indicadores[j,k]=included;a[k]=included ? b[k] : 0.
            end
        else
            # Integrate the entire latent row for each allowed pattern. This
            # preserves legacy BayesB/pattern BayesC and full-G RR-BLUP priors.
            factors=Any[]; rhses=Vector{Float64}[]; lp=log.(c.pi)
            for k in axes(c.patterns,1)
                delta=Float64.(c.patterns[k,:]); rhs=delta.*r
                C=cholesky(Symmetric(Q+L.*(delta*delta')))
                push!(factors,C);push!(rhses,rhs)
                lp[k]+=(dot(rhs,C\rhs)-logdet(C))/2
            end
            w=exp.(lp.-maximum(lp)); u=rand(rng)*sum(w)
            k=min(searchsortedfirst(cumsum(w),u),length(w))
            C=factors[k];b=C\rhses[k]+C.U\randn(rng,size(E,2))
            c.latente[j,:]=b;c.indicadores[j,:]=c.patterns[k,:]
            c.efecto[j,:]=b.*c.patterns[k,:];c.indices[j]=k
        end
        adjust_observed!(E,x,view(c.efecto,j,:),observed,-1.)
    end
    update_connection_prior!(rng,c,size(X,2))
end

function fixed_observed!(rng,B,X,E,observed,precisions,precision,mask)
    for j in axes(X,2)
        active=isnothing(mask) ? collect(axes(B,2)) : findall(view(mask,j,:))
        isempty(active) && continue
        L=zeros(length(active),length(active)); r=zeros(length(active))
        for i in axes(E,1)
            any(view(observed,i,active)) || continue
            x=X[i,j]
            isfinite(x) || throw(ArgumentError("Unknown covariate in an observed fixed-effect update"))
            for k in active
                observed[i,k] && (E[i,k]+=x*B[j,k])
            end
            P=precisions[i]
            L .+= x^2 .* P[active,active]
            r .+= x.*(P*view(E,i,:))[active]
        end
        B[j,active]=normal_precision(rng,L+precision*I,r)
        for i in axes(E,1)
            any(view(observed,i,active)) || continue
            for k in active
                observed[i,k] && (E[i,k]-=X[i,j]*B[j,k])
            end
        end
    end
end

function random_observed!(rng,blocks,E,observed,precisions,rows)
    for b in blocks
        q,t=size(b.B); designs=[X[rows,:] for X in b.designs]
        for k in 1:t,i in axes(E,1)
            observed[i,k] && (E[i,k]+=dot(view(designs[k],i,:),view(b.B,:,k)))
        end
        Q=kron(inv(cholesky(Symmetric(b.G))),b.precision);rhs=zeros(q,t)
        for i in axes(E,1)
            P=precisions[i]; weighted=P*view(E,i,:)
            for j in 1:t
                x=view(designs[j],i,:); jr=(j-1)*q+1:j*q
                rhs[:,j] .+= x.*weighted[j]
                for k in 1:t
                    P[j,k]==0 && continue
                    kr=(k-1)*q+1:k*q
                    Q[jr,kr] .+= P[j,k].*(x*view(designs[k],i,:)')
                end
            end
        end
        b.B[:]=normal_precision(rng,Q,vec(rhs))
        for k in 1:t,i in axes(E,1)
            observed[i,k] && (E[i,k]-=dot(view(designs[k],i,:),view(b.B,:,k)))
        end
        b.G[:,:]=sortear_cov(rng,b.prior,b.B'*b.precision*b.B,q)
    end
end

# Parameter sweeps use the marginal observed likelihood. Only afterwards do we
# augment missing RESIDUALS for the conjugate R update. No absent phenotype mean
# or unobserved environmental covariate is assigned. Refresh on every sweep.
function complete_residuals(rng,E,observed,R)
    complete=copy(E)
    for i in axes(E,1)
        O=findall(view(observed,i,:));U=findall(.!view(observed,i,:))
        isempty(U) && continue
        m,V=condicional_nn(zeros(size(E,2)),R,O,U,E[i,O])
        complete[i,U]=m+cholesky(Symmetric(V)).L*randn(rng,length(U))
    end
    complete
end

function condicional_nn(mu,V,O,U,observado)
    isempty(O) && return copy(mu[U]),Matrix(V[U,U])
    K=cholesky(Symmetric(V[O,O]))\V[O,U]
    mu[U]+K'*(observado-mu[O]),Matrix(Symmetric(V[U,U]-V[U,O]*K))
end
function densidad_nn(z,mu,Q,C,y,g)
    r=y-C*g.(z); d=z-mu
    -0.5*(dot(d,Q*d)+dot(r,r)), -Q*d+scalar_activation_derivative.(Ref(g),z).*(C'*r)
end
function trayectoria_nn(rng,z,mu,Q,C,y,g,hmc,step_size,mass)
    lp,grad=densidad_nn(z,mu,Q,C,y,g)
    isfinite(lp)&&all(isfinite,grad) || throw(ArgumentError("Estado initial HMC no finito"))
    p=sqrt.(mass).*randn(rng,length(z)); H0=-lp+sum(abs2.(p)./mass)/2
    q=copy(z); p .+= step_size/2 .*grad
    for l in 1:hmc.steps
        q .+= step_size.*p./mass
        lp,grad=densidad_nn(q,mu,Q,C,y,g)
        if !isfinite(lp)||!all(isfinite,grad)
            return z,false,Inf,true,0.0
        end
        p .+= (l==hmc.steps ? step_size/2 : step_size).*grad
    end
    dh=-lp+sum(abs2.(p)./mass)/2-H0
    a=isfinite(dh) ? exp(min(0.0,-dh)) : 0.0
    ok=rand(rng)<a
    ok ? q : z,ok,dh,!isfinite(dh),a
end
function imputar_z!(rng,Z,Zo,Yo,mu,base,S,R,W,g,hmc,step_size,filas)
    diag=Tuple{Bool,Float64,Bool,Float64}[]
    for i in filas
        U=findall(ismissing,Zo[i,:]); isempty(U)&&continue
        D=findall(!ismissing,Zo[i,:]); O=findall(!ismissing,Yo[i,:])
        m,V=condicional_nn(mu[i,:],S,D,U,Z[i,D]); Q=inv(cholesky(Symmetric(V)))
        if isempty(O)
            Z[i,U]=m+cholesky(Symmetric(V)).L*randn(rng,length(U)); continue
        end
        LR=cholesky(Symmetric(R[O,O])).L
        y=LR\(Float64.(Yo[i,O])-base[i,O]-W[D,O]'*g.(Z[i,D])); C=LR\W[U,O]'
        if g===identity && !hmc.force
            Z[i,U]=normal_precision(rng,Q+C'*C,Q*m+C'*y)
        else
            mass=isnothing(hmc.mass) ? ones(length(U)) : hmc.mass[U]
            z,ok,dh,nf,a=trayectoria_nn(rng,Z[i,U],m,Q,C,y,g,hmc,step_size,mass)
            Z[i,U]=z; push!(diag,(ok,dh,nf,a))
        end
    end
    diag
end
function barrer_fijos!(rng,B,X,E,R,precision,mask=nothing)
    P=inv(cholesky(Symmetric(R)))
    for j in axes(X,2)
        x=view(X,:,j); E .+= x*view(B,j,:)'
        active = isnothing(mask) ? axes(B,2) : findall(view(mask,j,:))
        rhs = P * (E' * x)
        B[j,active] = normal_precision(rng,dot(x,x)*P[active,active]+precision*I,rhs[active])
        E .-= x*view(B,j,:)'
    end
end

mutable struct NNMMChain
    data::Any
    cfg::Any
    rng::Xoshiro
    rng_pred::Xoshiro
    A::EstadoConexion
    W::EstadoConexion
    D::Union{Nothing,EstadoConexion}
    S::Matrix{Float64}
    R::Matrix{Float64}
    Bz::Matrix{Float64}
    By::Matrix{Float64}
    Z::Matrix{Float64}
    iteration::Int
    step_size::Float64
    samples::Vector{Any}
    diagnostics::Vector{Any}
end


function _fit_joint_matrices(M::AbstractMatrix,Zobs::AbstractMatrix,Yobs::AbstractMatrix;
    ids=collect(axes(M,1)),ids_z=ids,ids_y=ids,
    snps=["snp$j" for j in axes(M,2)],omics=["z$j" for j in axes(Zobs,2)],
    traits=["y$j" for j in axes(Yobs,2)],
    connection_A=Connection(covariance=CovariancePrior(diagonal=true)),connection_W=Connection(),connection_D=nothing,
    residual_z=CovariancePrior(diagonal=true),residual_y=CovariancePrior(),
    covariates_z=zeros(size(M,1),0),covariates_y=zeros(size(M,1),0), fixed_mask=nothing, mask_z=nothing, known_z=nothing, known_y=nothing, weight_groups=[],
    activation=:linear,hmc=HMC(),fixed_precision=0.01, printout_model_info=true, printout_frequency=0, center_markers=true, marker_missing_value=9., standardize_markers=true,
    iterations=1200,burnin=400,thin=4,seed=123,
    center_z=zeros(size(Zobs,2)),scale_z=ones(size(Zobs,2)),
    center_y=zeros(size(Yobs,2)),scale_y=ones(size(Yobs,2)),
    random_z=[],random_y=[],response_types=fill(:gaussian,size(Yobs,2)),
    thresholds=[[-Inf,0.,Inf] for _ in axes(Yobs,2)],lower=fill(-Inf,size(M,1),size(Yobs,2)),upper=fill(Inf,size(M,1),size(Yobs,2)))
    n,p=size(M); h=size(Zobs,2); t=size(Yobs,2)
    min(n,p,h,t)>0 || throw(ArgumentError("Dimensiones vacías"))
    for (v,k,name) in ((ids,n,"ids"),(snps,p,"snps"),(omics,h,"omics"),(traits,t,"traits"))
        length(v)==k && allunique(v)&&!any(ismissing,v) || throw(ArgumentError("$name inválidos"))
    end
    all(v->v isa Real&&isfinite(v),M)||throw(ArgumentError("Genotipos finitos requeridos"))
    all(x->x isa Integer&&!(x isa Bool),(iterations,burnin,thin)) && 0<=burnin<iterations && 0<thin<=iterations-burnin || throw(ArgumentError("Longitudes de cadena inválidas"))
    hmc.steps>0 && isfinite(hmc.step_size)&&hmc.step_size>0 && 0<hmc.target<1 || throw(ArgumentError("HMC inválido"))
    isnothing(hmc.mass)||(length(hmc.mass)==h&&all(x->isfinite(x)&&x>0,hmc.mass))||throw(ArgumentError("mass HMC: h valores positivos"))
    isfinite(fixed_precision)&&fixed_precision>0||throw(ArgumentError("fixed_precision debe ser positiva (prior propio)"))
    nnbayes_activation(activation)
    ix=Dict(id=>i for (i,id) in enumerate(ids)); Zo=alinear(Zobs,ids_z,ix,"ómicas"); Yo=alinear(Yobs,ids_y,ix,"fenotipos")
    for (c,s,d,name) in ((center_z,scale_z,h,"z"),(center_y,scale_y,t,"y"))
        length(c)==length(s)==d&&all(isfinite,c)&&all(x->isfinite(x)&&x>0,s)||throw(ArgumentError("Transformación $name inválida"))
    end
    original_Y=copy(Yo)
    # Keep the union element type when an entire response matrix is censored.
    Zo .= (Zo .- center_z') ./ scale_z'
    Yo .= (Yo .- center_y') ./ scale_y'
    length(response_types)==t&&all(in((:gaussian,:ordinal,:censored)),response_types)||throw(ArgumentError("Response types must be gaussian, ordinal or censored"))
    size(lower)==size(upper)==(n,t)||throw(DimensionMismatch("Censoring bounds must follow master IDs"))
    length(thresholds)==t||throw(DimensionMismatch("Supply thresholds for each response"))
    any(!=(:gaussian),response_types)&&!residual_y.diagonal&&throw(ArgumentError("Non-Gaussian neural responses currently require diagonal residual covariance"))
    liability=falses(n,t);lo=Float64.(lower);hi=Float64.(upper)
    for j in 1:t,i in 1:n
        if response_types[j]===:ordinal
            center_y[j]==0&&scale_y[j]==1||throw(ArgumentError("Ordinal responses require identity response scaling"))
            th=thresholds[j]
            length(th)>=3&&first(th)==-Inf&&last(th)==Inf&&all(diff(th).>0)||throw(ArgumentError("Ordinal thresholds must strictly increase from -Inf to Inf"))
            if !ismissing(Yo[i,j])
                y=Yo[i,j];isinteger(y)&&1<=y<length(th)||throw(ArgumentError("Ordinal categories must be integers from 1 to K"))
                lo[i,j]=th[Int(y)];hi[i,j]=th[Int(y)+1];liability[i,j]=true
            end
        elseif response_types[j]===:censored
            lo[i,j]=(lo[i,j]-center_y[j])/scale_y[j];hi[i,j]=(hi[i,j]-center_y[j])/scale_y[j]
            if ismissing(Yo[i,j])&&(isfinite(lo[i,j])||isfinite(hi[i,j]))
                liability[i,j]=true
            elseif !ismissing(Yo[i,j])
                lo[i,j]<=Yo[i,j]<=hi[i,j]||throw(ArgumentError("Exact response lies outside censoring bounds"))
            end
        elseif lo[i,j]!=-Inf||hi[i,j]!=Inf
            throw(ArgumentError("Finite bounds require a censored response"))
        end
        lo[i,j]<hi[i,j]||throw(ArgumentError("Response interval must have positive width"))
        liability[i,j]&&(Yo[i,j]=truncada_nn(Xoshiro(UInt64(seed)+UInt64(i+n*j)),0.,1.,lo[i,j],hi[i,j]))
    end

    train=findall(vec(any(.!ismissing.(Zo),dims=2).|any(.!ismissing.(Yo),dims=2)))
    cy=findall(vec(any(.!ismissing.(Yo),dims=2)))
    !isempty(train)&&all(vec(any(.!ismissing.(Yo),dims=1)))||throw(ArgumentError("Cada carácter requiere observaciones"))
    any(.!vec(any(.!ismissing.(Zo),dims=1)))&&residual_z.estimate&&throw(ArgumentError("Nodos totalmente latentes: fijar residual_z.estimate=false para anclar scale"))
    Xz=hcat(ones(n),Float64.(covariates_z)); Xy=hcat(ones(n),Float64.(covariates_y))
    size(Xz,1)==size(Xy,1)==n || throw(DimensionMismatch("Fixed designs must follow master IDs"))
    for (mask,X,k,name) in ((mask_z,Xz,h,"omics"),(fixed_mask,Xy,t,"phenotypes"))
        isnothing(mask) || (mask isa AbstractMatrix{Bool} && size(mask)==(size(X,2),k)) || throw(DimensionMismatch("Invalid $name fixed mask"))
        rows = name == "omics" ? train : cy
        for j in 2:size(X,2)
            if all(i -> !isfinite(X[i,j]), rows)
                invalid_fixed_effect("Fixed covariate column $(j-1) for $name has no finite values in the fitting records.")
            end
            if !isnothing(mask) && !any(view(mask,j,:)) && any(i -> !isfinite(X[i,j]), rows)
                invalid_fixed_effect("Inactive fixed covariate column $(j-1) for $name contains nonfinite values in the fitting records.")
            end
        end
    end
    function available(X,mask,k)
        BitMatrix([all(isfinite,X[i,isnothing(mask) ? collect(axes(X,2)) : findall(view(mask,:,j))]) for i in 1:n,j in 1:k])
    end
    kz=available(Xz,mask_z,h); ky=available(Xy,fixed_mask,t)
    isnothing(known_z) || (size(known_z)==(n,h) && eltype(known_z)<:Bool) || throw(DimensionMismatch("known_z"))
    isnothing(known_y) || (size(known_y)==(n,t) && eltype(known_y)<:Bool) || throw(DimensionMismatch("known_y"))
    isnothing(known_z) || (kz .&= known_z)
    isnothing(known_y) || (ky .&= known_y)
    all(kz[train,:]) || throw(ArgumentError("Omics fixed designs must be defined for fitted animals, including latent omics"))
    observed_y=.!ismissing.(Yo)
    all(ky[observed_y]) || throw(ArgumentError("Missing fixed covariates for an observed phenotype"))
    center=vec(mean(M[train,:],dims=1)); scale=vec(sqrt.(mean(abs2,M[train,:].-center',dims=1)))
    active=findall(>(0),scale)
    imputation_mean = copy(center)
    center_markers || fill!(center,0.0)
    standardize_markers || fill!(scale,1.0)
    X=zeros(n,p)
    X[:,active]=(M[:,active].-center[active]')./scale[active]'
    Xa=X[:,active]; pa=length(active)
    A=preparar_conexion(connection_A,pa,h,1/max(pa,1)); W=preparar_conexion(connection_W,h,t,1/h)
    D=isnothing(connection_D) ? nothing : preparar_conexion(connection_D,pa,t,1/max(pa,1))
    ps=preparar_cov(residual_z,h,1.0); pr=preparar_cov(residual_y,t,1.0)
    all(j->pr.G[j,j]==1,findall(==(:ordinal),response_types))||throw(ArgumentError("Ordinal residual variance must start at one and remains fixed"))
    Z=Float64.(coalesce.(Zo,0.0))
    for k in 1:h
        obs=collect(skipmissing(Zo[:,k])); Z[ismissing.(Zo[:,k]),k].=isempty(obs) ? 0.0 : mean(obs)
    end
    rz=prepare_random_blocks(random_z,n,h); ry=prepare_random_blocks(random_y,n,t)
    if !isnothing(fixed_mask)
        fixed_mask isa AbstractMatrix{Bool} && size(fixed_mask)==(size(Xy,2),t) || throw(DimensionMismatch("Invalid phenotype coefficient mask"))
    end
    validate_weight_groups(weight_groups,h)
    blocks = [(;name=b.name,rows=collect(b.rows),state=preparar_conexion(b.connection,length(b.rows),t,1/length(b.rows))) for b in weight_groups]
    data=(;imputation_mean,marker_missing_value,blocks,mask_z,fixed_mask,known_z=kz,known_y=ky,response_types,thresholds,original_Y,liability,lo,hi,rz,ry,M=Float64.(M),X=Xa,Xz,Xy,Zo,Yo,train,cy,ids=collect(ids),snps=collect(snps),omics=collect(omics),traits=collect(traits),center,scale,active,
        center_z=copy(center_z),scale_z=copy(scale_z),center_y=copy(center_y),scale_y=copy(scale_y))
    cfg=(;version="5.0.0",julia=string(VERSION),activation=Symbol(activation),hmc,fixed_precision,printout_frequency,burnin,thin,seed,ps,pr,connection_A,connection_W,connection_D,
        efectiva_A=effective_connection(A,omics;group=:A),
        efectiva_W=isempty(blocks) ? effective_connection(W,traits;group=:W) : Dict(b.name=>effective_connection(b.state,traits;group=b.name) for b in blocks),
        efectiva_D=effective_connection(D,traits;group=:D))
    printout_model_info && @info "Configuración efectiva NNMM ampliado" cfg
    st=NNMMChain(data,cfg,Xoshiro(seed),Xoshiro(UInt64(seed)⊻0xabc731),A,W,D,copy(ps.G),copy(pr.G),zeros(size(Xz,2),h),zeros(size(Xy,2),t),Z,0,hmc.step_size,Any[],Any[])
    resumeNNMM!(st,iterations)
end

function resumeNNMM!(st::NNMMChain,iterations::Integer)
    iterations>0||throw(ArgumentError("iterations adicionales debe ser positivo"))
    d=st.data; c=st.cfg; rng=st.rng; g=nnbayes_activation(c.activation)
    Xtrain = d.X[d.train,:]
    Xpheno = isnothing(st.D) ? nothing : d.X[d.cy,:]
    Zdesign = d.Xz[d.train,:]
    Ydesign = d.Xy[d.cy,:]
    liabilities = findall(d.liability)
    candidates = setdiff(axes(st.Z,1), d.train)
    for _ in 1:iterations
        st.iteration+=1
        c.printout_frequency > 0 && st.iteration % c.printout_frequency == 0 && @info "NNMM iteration" iteration=st.iteration
        E=st.Z[d.train,:]-fixed_predictor(Zdesign,st.Bz,d.mask_z)-Xtrain*st.A.efecto-random_contribution(d.rz,size(st.Z,1),size(st.Z,2))[d.train,:]
        barrer_fijos!(rng,st.Bz,Zdesign,E,st.S,c.fixed_precision,get(d,:mask_z,nothing))
        barrer_conexion!(rng,st.A,Xtrain,E,st.S)
        sample_random_blocks!(rng,d.rz,E,st.S,d.train)
        st.S=sortear_cov(rng,c.ps,E'*E,length(d.train))
        mu=fixed_predictor(d.Xz,st.Bz,d.mask_z,d.known_z)+d.X*st.A.efecto+random_contribution(d.rz,size(st.Z,1),size(st.Z,2))
        base=fixed_predictor(d.Xy,st.By,d.fixed_mask,d.known_y)+random_contribution(d.ry,size(st.Z,1),size(st.R,1))
        !isnothing(st.D)&&(base .+= d.X*st.D.efecto)
        diag=imputar_z!(rng,st.Z,d.Zo,d.Yo,mu,base,st.S,st.R,st.W.efecto,g,c.hmc,st.step_size,d.train)
        warm=st.iteration<=c.burnin
        for (ok,dh,nf,a) in diag
            push!(st.diagnostics,(;iteration=st.iteration,burnin=warm,aceptado=ok,error_energia=dh,no_finito=nf,probabilidad=a,step_size=st.step_size))
        end
        if warm&&c.hmc.adapt&&!isempty(diag)
            st.step_size=clamp(st.step_size*exp((mean(x[4] for x in diag)-c.hmc.target)/sqrt(st.iteration)),1e-6,2.0)
        end
        F=g.(st.Z[d.cy,:]); pred=base[d.cy,:]+F*st.W.efecto
        observed=.!ismissing.(d.Yo[d.cy,:])
        Y=Float64.(coalesce.(d.Yo[d.cy,:],0.0))
        partial=!all(observed)
        E=zeros(size(Y))
        E[observed]=Y[observed]-pred[observed]
        if partial
            precisions=observed_precisions(st.R,observed)
            fixed_observed!(rng,st.By,Ydesign,E,observed,precisions,c.fixed_precision,d.fixed_mask)
            !isnothing(st.D) && connection_observed!(rng,st.D,Xpheno,E,observed,precisions)
        else
            barrer_fijos!(rng,st.By,Ydesign,E,st.R,c.fixed_precision,d.fixed_mask)
            !isnothing(st.D) && barrer_conexion!(rng,st.D,Xpheno,E,st.R)
        end
        if isempty(d.blocks)
            partial ? connection_observed!(rng,st.W,F,E,observed,precisions) : barrer_conexion!(rng,st.W,F,E,st.R)
        else
            for block in d.blocks
                b=block.state
                partial ? connection_observed!(rng,b,F[:,block.rows],E,observed,precisions) : barrer_conexion!(rng,b,F[:,block.rows],E,st.R)
                st.W.efecto[block.rows,:]=b.efecto
                st.W.latente[block.rows,:]=b.latente
                st.W.indicadores[block.rows,:]=b.indicadores
            end
        end
        if partial
            random_observed!(rng,d.ry,E,observed,precisions,d.cy)
            ER=complete_residuals(rng,E,observed,st.R)
        else
            sample_random_blocks!(rng,d.ry,E,st.R,d.cy)
            ER=E
        end
        st.R=sortear_cov(rng,c.pr,ER'*ER,length(d.cy))
        for j in findall(==(:ordinal),d.response_types);st.R[j,j]=1.;end
        # Refresh constrained liabilities after parameter updates. The next
        # omics update conditions on these liabilities rather than category codes.
        if !isempty(liabilities)
            response_mean=fixed_predictor(d.Xy,st.By,d.fixed_mask,d.known_y)+g.(st.Z)*st.W.efecto+random_contribution(d.ry,size(st.Z,1),size(st.R,1))
            !isnothing(st.D) && (response_mean += d.X*st.D.efecto)
            for index in liabilities
                j = index[2]
                d.Yo[index] = truncada_nn(rng,response_mean[index],sqrt(st.R[j,j]),d.lo[index],d.hi[index])
            end
        end

        if !warm&&(st.iteration-c.burnin)%c.thin==0
            Z=copy(st.Z)
            Z[candidates,:] .= NaN
            push!(st.samples,merge(deepcopy((;A=st.A.efecto,W=st.W.efecto,D=isnothing(st.D) ? zeros(size(d.X,2),size(st.R,1)) : st.D.efecto,
                latente_A=st.A.latente,latente_W=st.W.latente,latente_D=isnothing(st.D) ? nothing : st.D.latente,
                inclusion_A=st.A.indicadores,inclusion_W=st.W.indicadores,inclusion_D=isnothing(st.D) ? nothing : st.D.indicadores,
                pi_A=st.A.pi,pi_W=isempty(d.blocks) ? st.W.pi : Dict(b.name=>b.state.pi for b in d.blocks),pi_D=isnothing(st.D) ? nothing : st.D.pi,
                G_A=st.A.G,G_W=isempty(d.blocks) ? st.W.G : Dict(b.name=>b.state.G for b in d.blocks),G_D=isnothing(st.D) ? nothing : st.D.G,
                response_latents=copy(d.Yo),S=st.S,R=st.R,Bz=st.Bz,By=st.By,Z)),
                (;random_z=snapshot_random(d.rz),random_y=snapshot_random(d.ry))))
        end
    end
    st
end

const checkpoint_sources = [@__FILE__]

function hashes_codigo_nn()
    Dict(basename(f) => bytes2hex(sha256(read(f))) for f in checkpoint_sources)
end
function runtime_signature_nn()
    project = Base.active_project()
    manifests = isnothing(project) ? String[] : [joinpath(dirname(project),name) for name in
        ("Manifest-v$(VERSION.major).$(VERSION.minor).toml","Manifest.toml")]
    manifest = findfirst(isfile,manifests)
    (;dependencies=isnothing(manifest) ? nothing : bytes2hex(sha256(read(manifests[manifest]))),
      blas=string(BLAS.get_config()), blas_threads=BLAS.get_num_threads(), julia_threads=Threads.nthreads())
end
function saveNNMM(path,st::NNMMChain)
    temporal,io=mktemp(dirname(abspath(path)))
    try
        write(io,"NNMM5\n"); serialize(io,(;format="NNMM-5.0.0",julia=string(VERSION),code=hashes_codigo_nn(),runtime=runtime_signature_nn(),state=st))
        close(io);mv(temporal,path;force=true)
    finally
        isopen(io)&&close(io)
        isfile(temporal)&&rm(temporal)
    end
    path
end
function loadNNMM(path)
    x=open(path) do io
        String(read(io,6))=="NNMM5\n" || throw(ArgumentError("Incompatible checkpoint: resume with the original NNMM version"))
        deserialize(io)
    end
    x.format=="NNMM-5.0.0"||throw(ArgumentError("Formato de checkpoint incompatible"))
    x.julia==string(VERSION)||throw(ArgumentError("Reanudar requiere Julia $(x.julia)"))
    hasproperty(x,:runtime) && x.runtime==runtime_signature_nn() || throw(ArgumentError("Checkpoint runtime/dependencies differ; use the original environment"))
    x.code==hashes_codigo_nn()||throw(ArgumentError("El código cambió desde el checkpoint: conservar la versión original para reanudación exacta"))
    x.state
end

function resumen_array_nn(x;level=0.95)
    0<level<1||throw(ArgumentError("level debe estar entre cero y uno"))
    a=cat(x...;dims=3); m=dropdims(mean(a,dims=3),dims=3)
    v=length(x)>1 ? dropdims(var(a,dims=3),dims=3) : fill(NaN,size(m))
    lo=similar(m); hi=similar(m);finite_fraction=similar(m)
    for j in axes(m,2),i in axes(m,1)
        valores=a[i,j,:];finite_fraction[i,j]=count(isfinite,valores)/length(valores)
        if all(isfinite,valores)
            lo[i,j],hi[i,j]=quantile(valores,[(1-level)/2,(1+level)/2])
        else
            lo[i,j]=hi[i,j]=NaN
        end
    end
    (;mean=m,variance=v,lower=lo,upper=hi,level,finite_fraction)
end
function esperanza_activacion_nn(mu,S,g;nodos=32)
    g===identity&&return copy(mu)
    eig=eigen(SymTridiagonal(zeros(nodos),sqrt.(Float64.(1:nodos-1))))
    pesos=eig.vectors[1,:].^2;out=zeros(size(mu))
    for j in axes(mu,2),i in axes(mu,1)
        out[i,j]=sum(pesos.*g.(mu[i,j].+sqrt(S[j,j]).*eig.values))
    end
    out
end
function summarizeNNMM(st::NNMMChain;level=0.95,reference=st.data.train)
    isempty(st.samples)&&throw(ArgumentError("No hay samples posteriores"))
    d=st.data; lineal=nnbayes_activation(st.cfg.activation)===identity; g=nnbayes_activation(st.cfg.activation)
    z=[s.Z.*d.scale_z'.+d.center_z' for s in st.samples]
    pred=[(fixed_predictor(d.Xy,s.By,d.fixed_mask,d.known_y)+g.(s.Z)*s.W+d.X*s.D+random_contribution(s.random_y,size(d.X,1),size(s.R,1))).*d.scale_y'.+d.center_y' for s in st.samples]
    directo=[(d.X*s.D).*d.scale_y' for s in st.samples]
    pipA=mean([Float64.(s.inclusion_A) for s in st.samples]); pipW=mean([Float64.(s.inclusion_W) for s in st.samples])
    pipD=isnothing(st.D) ? nothing : mean([Float64.(s.inclusion_D) for s in st.samples])
    pi=(;A=selection_summary(st.A,[s.pi_A for s in st.samples],d.omics;group=:A),
        W=isempty(d.blocks) ? selection_summary(st.W,[s.pi_W for s in st.samples],d.traits;group=:W) :
          Dict(b.name=>selection_summary(b.state,[s.pi_W[b.name] for s in st.samples],d.traits;group=b.name) for b in d.blocks),
        D=isnothing(st.D) ? nothing : selection_summary(st.D,[s.pi_D for s in st.samples],d.traits;group=:D))
    groups=get(d,:omics_groups,false)
    pi_A_by_group = if groups !== false && st.A.cfg.model===:BayesC && isempty(st.A.patterns)
        by_name=Dict(zip(d.omics,pi.A.exclusion_probability))
        Dict(group=>Dict(name=>by_name[name] for name in names) for (group,names) in groups)
    else
        nothing
    end
    response_scale = [kind===:ordinal ? :liability : :response for kind in d.response_types]
    comunes=(;response_scale,pi,pi_A_by_group,omic_names=d.omics,ids=d.ids,traits=d.traits,configuration=st.cfg, mediation_prior_dependent=!isnothing(st.D) && any(k->all(ismissing,d.Zo[:,k]),axes(d.Zo,2)),omics=resumen_array_nn(z;level),phenotypic_predictor=resumen_array_nn(pred;level),
        direct_genetic=resumen_array_nn(directo;level),pip_A=pipA,pip_W=pipW,pip_D=pipD,snps_activos=d.snps[d.active],
        diagnostico_hmc=(burnin=filter(x->x.burnin,st.diagnostics),posterior=filter(x->!x.burnin,st.diagnostics)))
    if !lineal
        expected = map(st.samples) do s
            mu=d.X*s.A + fixed_predictor(d.Xz,s.Bz,d.mask_z,d.known_z) + random_contribution(s.random_z,size(d.X,1),size(s.A,2))
            mu[setdiff(axes(mu,1),d.train),:] .= NaN
            (esperanza_activacion_nn(mu,s.S,g)*s.W+d.X*s.D).*d.scale_y'
        end
        marker_score = [(g.(d.X*s.A)*s.W+d.X*s.D).*d.scale_y' for s in st.samples]
        return merge(comunes,(;genotypic_score_NonLinear=resumen_array_nn(marker_score;level),total_genetic=nothing,mediated_genetic=nothing,B=nothing,
        genotipico_esperado=resumen_array_nn(expected;level),
        integracion="Gauss-Hermite marginal, 32 nodos; aproxima E_U[g(c+MA+U)]W+MD, con diseño ómico ajustado; no es EBV",
        nota="Activación no lineal: el predictor no es un EBV; no se ofrece estimando aditivo implícito"))
    end
    B=[s.A*s.W+s.D for s in st.samples]
    med=[(d.X*s.A*s.W).*d.scale_y' for s in st.samples]; total=med.+directo
    length(reference)>=2&&allunique(reference)&&all(in(axes(d.X,1)),reference)||throw(ArgumentError("Población de reference: al menos dos filas únicas"))
    cg=[cov(v[reference,:]) for v in total]
    corr=[C./sqrt.(diag(C)*diag(C)') for C in cg]
    h2=[reshape(diag(C)./(diag(C)+diag((s.W'*s.S*s.W+s.R).* (d.scale_y*d.scale_y'))),1,:) for (C,s) in zip(cg,st.samples)]
    h2_summary = resumen_array_nn(h2;level)
    merge(comunes,(;total_genetic=resumen_array_nn(total;level),mediated_genetic=resumen_array_nn(med;level),B=resumen_array_nn(B;level),
        B_per_dosage=resumen_array_nn([b.*d.scale_y'./d.scale[d.active] for b in B];level),
        genetic_covariance=resumen_array_nn(cg;level),genetic_correlation=resumen_array_nn(corr;level),heritability=isempty(d.rz) && isempty(d.ry) ? h2_summary : nothing,
        marker_heritability_conditional=h2_summary, genetic_scope=:marker_effects,
        reference=d.ids[reference],PEV="Varianza posterior del valor genético individual; no incluye U ni E"))
end


function predictNNMM(st::NNMMChain,M::AbstractMatrix;snps=st.data.snps,ids=collect(axes(M,1)),
    Zobs=fill(missing,size(M,1),length(st.data.omics)),Yobs=fill(missing,size(M,1),length(st.data.traits)),
    target=:phenotype,covariates_z=nothing,covariates_y=nothing,seed=912,level=0.95,rejection_limit=100000,integration_draws=64,
    random_z_designs=nothing,random_y_designs=nothing)
    isempty(st.samples)&&throw(ArgumentError("No hay samples posteriores"))
    d=st.data;n=size(M,1);h=length(d.omics);t=length(d.traits)
    any(!=(:gaussian),d.response_types)&&any(!ismissing,Yobs)&&throw(ArgumentError("Observed ordinal/censored auxiliary responses require a constrained prediction sampler; supply omics only"))
    length(ids)==n&&allunique(ids)&&!any(ismissing,ids)||throw(ArgumentError("ids inválidos"))
    length(snps)==size(M,2)&&allunique(snps)&&Set(snps)==Set(d.snps)||throw(ArgumentError("Se requieren todos y solo los SNP del ajuste, con nombres únicos"))

    index = Dict(name => i for (i,name) in enumerate(snps))
    sentinel = d.marker_missing_value isa AbstractString ? tryparse(Float64,d.marker_missing_value) : d.marker_missing_value
    MM = Matrix{Float64}(undef,n,length(d.snps))
    for (j,name) in enumerate(d.snps), i in 1:n
        value = M[i,index[name]]
        if value isa AbstractString
            token = strip(value)
            value = token in ("","NA",string(d.marker_missing_value)) ? missing : tryparse(Float64,token)
        end
        if ismissing(value) || (sentinel !== nothing && isequal(value,sentinel))
            MM[i,j] = d.imputation_mean[j]
        elseif value isa Real && isfinite(value)
            MM[i,j] = value
        else
            throw(ArgumentError("Invalid dosage for SNP $name, ID $(ids[i])"))
        end
    end
    X=(MM[:,d.active].-d.center[d.active]')./d.scale[d.active]'
    if target===:genetic
        nnbayes_activation(st.cfg.activation)===identity || throw(ArgumentError("Additive genetic prediction requires linear activation"))
        all(ismissing,Zobs) && all(ismissing,Yobs) || throw(ArgumentError("Genetic prediction accepts genotypes only"))
        draws = [(X*(s.A*s.W+s.D)).*d.scale_y' for s in st.samples]
        return (;ids,traits=d.traits,genetic_scope=:marker_effects,total_genetic=resumen_array_nn(draws;level),samples=draws)
    end
    target===:phenotype || throw(ArgumentError("Unknown prediction target"))
    for j in setdiff(axes(MM,2),d.active)
        any(!=(d.M[first(d.train),j]),view(MM,:,j)) && throw(ArgumentError("El SNP $(d.snps[j]) era constante durante el ajuste y cambia en el escenario fenotípico"))
    end
    function environment(c,p)
        !isnothing(c) && return c
        p==1 || throw(ArgumentError("Environmental prediction requires fitted covariates"))
        zeros(n,0)
    end
    covariates_z=environment(covariates_z,size(st.Bz,1))
    covariates_y=environment(covariates_y,size(st.By,1))
    size(Zobs)==(n,h)&&size(Yobs)==(n,t)||throw(DimensionMismatch("Auxiliares"))
    ix=Dict(id=>i for (i,id) in enumerate(ids))
    Zo=(alinear(Zobs,ids,ix,"ómicas").-d.center_z')./d.scale_z'
    Yo=(alinear(Yobs,ids,ix,"fenotipos").-d.center_y')./d.scale_y'
    Xz=hcat(ones(n),Float64.(covariates_z));Xy=hcat(ones(n),Float64.(covariates_y))
    size(Xz)==(n,size(st.Bz,1))&&size(Xy)==(n,size(st.By,1))&&all(isfinite,Xz)&&all(isfinite,Xy)||throw(DimensionMismatch("Diseño fijo de predicción"))
    g=nnbayes_activation(st.cfg.activation)
    rejection_limit isa Integer&&rejection_limit>0||throw(ArgumentError("rejection_limit positivo requerido"))
    rng=Xoshiro(seed); medias=Matrix{Float64}[]; draws=Matrix{Float64}[]; zs=Matrix{Float64}[]
    integration_draws isa Integer && integration_draws>0 || throw(ArgumentError("Positive integration_draws required"))
    ordinal = findall(==(:ordinal),d.response_types)
    probabilities = Dict(j=>zeros(n,length(d.thresholds[j])-1) for j in ordinal)
    latent_draws = Matrix{Float64}[]
    function category_probs(j,location,variance)
        dist = Normal(location,sqrt(variance))
        diff(cdf.(Ref(dist),d.thresholds[j]))
    end
    for s in st.samples
        mu=fixed_predictor(Xz,s.Bz,d.mask_z)+X*s.A+prediction_random_contribution(s.random_z,random_z_designs,ids,d.ids,n,h)
        base=fixed_predictor(Xy,s.By,d.fixed_mask)+X*s.D+prediction_random_contribution(s.random_y,random_y_designs,ids,d.ids,n,t)
        Z=copy(mu);Y=zeros(n,t); EY=zeros(n,t)
        if g===identity
            V=[s.S s.S*s.W; s.W'*s.S s.W'*s.S*s.W+s.R]
            joint=hcat(mu,base+mu*s.W); obs=hcat(Zo,Yo)
            for i in 1:n
                O=findall(!ismissing,obs[i,:]); U=findall(ismissing,obs[i,:])
                m,C=condicional_nn(joint[i,:],V,O,U,Float64.(obs[i,O]))
                ex=copy(joint[i,:]);ex[O]=Float64.(obs[i,O]);ex[U]=m
                dr=copy(ex); !isempty(U)&&(dr[U]=m+cholesky(Symmetric(C)).L*randn(rng,length(U)))
                EY[i,:]=ex[h+1:end];Y[i,:]=dr[h+1:end];Z[i,:]=dr[1:h]
                for j in ordinal
                    k = findfirst(==(h+j),U)
                    p = category_probs(j,EY[i,j],C[k,k])
                    probabilities[j][i,:] .+= p
                    EY[i,j] = dot(eachindex(p),p)
                end
            end
        else
            for i in 1:n
                Dz=findall(!ismissing,Zo[i,:]);Uz=findall(ismissing,Zo[i,:]);Oy=findall(!ismissing,Yo[i,:]);Uy=findall(ismissing,Yo[i,:])
                Z[i,Dz]=Float64.(Zo[i,Dz]);mz,Vz=condicional_nn(mu[i,:],s.S,Dz,Uz,Z[i,Dz])
                Lz=isempty(Uz) ? zeros(0,0) : cholesky(Symmetric(Vz)).L
                Ly=isempty(Oy) ? zeros(0,0) : cholesky(Symmetric(s.R[Oy,Oy])).L
                # Integrate over missing omics given auxiliary phenotypes. Preserve
                # one independent predictive realization per parameter draw.
                repeats = !isempty(Uz) && (!isempty(Oy) || !isempty(ordinal)) ? integration_draws : 1
                for rep in 1:repeats
                    accepted=false
                    for attempt in 1:rejection_limit
                        z=copy(view(Z,i,:))
                        z[Uz]=mz+Lz*randn(rng,length(Uz))
                        ey=base[i,:]+s.W'*g.(z)
                        if !isempty(Uz) && !isempty(Oy) && log(rand(rng)) > -sum(abs2,Ly\(Float64.(Yo[i,Oy])-ey[Oy]))/2
                            continue
                        end
                        cm,Vy=condicional_nn(ey,s.R,Oy,Uy,Float64.(Yo[i,Oy]))
                        if rep==1
                            Z[i,:]=z
                            Y[i,Oy]=Float64.(Yo[i,Oy])
                            isempty(Uy) || (Y[i,Uy]=cm+cholesky(Symmetric(Vy)).L*randn(rng,length(Uy)))
                        end
                        EY[i,Oy]=Float64.(Yo[i,Oy])
                        for j in ordinal
                            k=findfirst(==(j),Uy)
                            p=category_probs(j,cm[k],Vy[k,k])
                            probabilities[j][i,:] .+= p./repeats
                            cm[k]=dot(eachindex(p),p)
                        end
                        EY[i,Uy] .+= cm./repeats
                        accepted=true
                        break
                    end
                    accepted || error("Conditional prediction exceeded rejection_limit for ID $(ids[i])")
                end
                if isempty(Oy) && !isempty(Uz) && isempty(ordinal)
                    ez=g.(Z[i,:])
                    ez[Uz]=vec(esperanza_activacion_nn(reshape(mz,1,:),Vz,g))
                    EY[i,:]=base[i,:]+s.W'*ez
                end
            end
        end
        if !isempty(ordinal)
            push!(latent_draws,Y.*d.scale_y'.+d.center_y')
            for j in ordinal
                Y[:,j] = searchsortedlast.(Ref(d.thresholds[j]),Y[:,j])
            end
        end
        push!(medias,EY.*d.scale_y'.+d.center_y');push!(draws,Y.*d.scale_y'.+d.center_y');push!(zs,Z.*d.scale_z'.+d.center_z')
    end
    (;ids,traits=d.traits,conditional=resumen_array_nn(medias;level),predictive=resumen_array_nn(draws;level),omics=resumen_array_nn(zs;level),
        predictive_samples=draws,liability_predictive_samples=latent_draws,
        category_probabilities=Dict(d.traits[j]=>p./length(st.samples) for (j,p) in probabilities),
        seed,nota="Observaciones conservadas. Varianza predictive incluye U y E; no es PEV genética.")
end

function diseno_guardado_nn(terminos,encoding,tablas,ids)
    values=Dict{String,Vector{Any}}()
    for term in terminos
        vals=Dict{Any,Any}()
        for table in tablas
            haskey(table.columnas,term) || continue
            for (id,v) in zip(table.ids,table.columnas[term])
                ismissing(v) && continue
                haskey(vals,id) && !isequal(vals[id],v) && throw(ArgumentError("Conflicting $term"))
                vals[id]=v
            end
        end
        all(id->haskey(vals,id),ids) || throw(ArgumentError("Environmental prediction requires $term"))
        values[term]=Any[vals[id] for id in ids]
    end
    for k in eachindex(encoding.traits),term in encoding.terms_by_trait[k]
        v=values[term]
        if haskey(encoding.levels[k],term)
            all(in(encoding.levels[k][term]),v) || throw(ArgumentError("Unestimated level of $term for $(encoding.traits[k])"))
        else
            all(x->x isa Real && isfinite(x),v) || throw(ArgumentError("Invalid covariate $term"))
        end
    end
    cols=[spec.continuous ? Float64.(values[spec.term]) : Float64.(isequal.(values[spec.term],Ref(spec.level))) for spec in encoding.columns]
    isempty(cols) ? zeros(length(ids),0) : hcat(cols...)
end

function predictNNMM(st::NNMMChain,layers::AbstractVector;target=:phenotype,kwargs...)
    hasproperty(st.data,:codificacion)||throw(ArgumentError("El ajuste no contiene codificación de ecuaciones"))
    cd=st.data.codificacion;d=st.data
    all(is_model_layer,layers)&&allunique(l.layer_name for l in layers)||throw(ArgumentError("Capas inválidas"))
    tablas=Dict(l.layer_name=>(l.layer_name==cd.capas[1] ? tabla_genotipos_prediccion(l) : tabla_capa(l)) for l in layers)
    haskey(tablas,cd.capas[1])||throw(ArgumentError("Falta capa genotípica"))
    geno=tablas[cd.capas[1]];ids=geno.ids;ix=Dict(id=>i for (i,id) in enumerate(ids))
    Z=haskey(tablas,cd.capas[2]) ? alinear(matriz_respuestas(tablas[cd.capas[2]],d.omics),tablas[cd.capas[2]].ids,ix,"ómicas") : fill(missing,length(ids),length(d.omics))
    Y=haskey(tablas,cd.capas[3]) ? alinear(matriz_respuestas(tablas[cd.capas[3]],d.traits),tablas[cd.capas[3]].ids,ix,"fenotipos") : fill(missing,length(ids),length(d.traits))
    if target===:genetic
        return predictNNMM(st,matriz_respuestas(geno,d.snps);snps=d.snps,ids,target,Zobs=Z,Yobs=Y,kwargs...)
    end
    Xz=diseno_guardado_nn(cd.terminos_z,cd.niveles_z,values(tablas),ids);Xy=diseno_guardado_nn(cd.terminos_y,cd.niveles_y,values(tablas),ids)
    predictNNMM(st,matriz_respuestas(geno,d.snps);snps=d.snps,ids,target,Zobs=Z,Yobs=Y,covariates_z=Xz,covariates_y=Xy,kwargs...)
end

function chainDiagnostics(cadenas::AbstractVector{<:AbstractVector})
    length(cadenas)>=2||throw(ArgumentError("Se requieren al menos dos cadenas"))
    n=minimum(length,cadenas)÷2;n>=4||throw(ArgumentError("Al menos ocho samples por cadena"))
    x=hcat([Float64.(part) for c in cadenas for part in (c[1:n],c[end-n+1:end])]...)
    all(isfinite,x)||throw(ArgumentError("Cadenas no finitas"))
    m=size(x,2);W=mean(vec(var(x,dims=1)));B=n*var(vec(mean(x,dims=1)));V=(n-1)/n*W+B/n
    W>0||return (;rhat=Inf,ess=NaN,metodo=:clasico_partido)
    rho=Float64[]
    for lag in 1:n-1
        ac=mean([sum((x[1:n-lag,j].-mean(x[:,j])).*(x[1+lag:n,j].-mean(x[:,j])))/n for j in 1:m])
        push!(rho,1-(W-ac)/V)
    end
    suma=0.0;prev=Inf
    for k in 1:2:length(rho)-1
        pair=rho[k]+rho[k+1];pair<0&&break;pair=min(prev,pair);suma+=pair;prev=pair
    end
    (;rhat=sqrt(V/W),ess=min(n*m,n*m/(1+2suma)),metodo=:clasico_partido)
end
export RandomEffect, runMixedModel, singleStepRelationship, repeatedDesign, randomRegressionDesign

Base.@kwdef struct RandomEffect
    name::Symbol
    designs::Vector{Matrix{Float64}}
    relationship::Matrix{Float64}
    covariance::CovariancePrior = CovariancePrior()
end
function repeatedDesign(ids_registros,ids_niveles)
    allunique(ids_niveles)&&!any(ismissing,ids_niveles)||throw(ArgumentError("Niveles únicos requeridos"))
    ix=Dict(id=>i for (i,id) in enumerate(ids_niveles)); X=zeros(length(ids_registros),length(ids_niveles))
    for (i,id) in enumerate(ids_registros)
        haskey(ix,id)||throw(ArgumentError("Nivel desconocido $id"));X[i,ix[id]]=1
    end
    X
end
function randomRegressionDesign(ids_registros,ids_niveles,base)
    size(base,1)==length(ids_registros)&&all(isfinite,base)||throw(ArgumentError("Base temporal inválida"))
    Z=repeatedDesign(ids_registros,ids_niveles)
    hcat([Z.*base[:,k] for k in axes(base,2)]...)
end

function singleStepRelationship(A,G,genotipados)
    n=size(A,1);K=matriz_cov(A,n,"A pedigree")
    allunique(genotipados)&&all(in(1:n),genotipados)&&!isempty(genotipados)||throw(ArgumentError("Índices genotipados inválidos"))
    G=matriz_cov(G,length(genotipados),"G genómica")
    Q=inv(cholesky(Symmetric(K)))
    Q[genotipados,genotipados]+=inv(cholesky(Symmetric(G)))-inv(cholesky(Symmetric(K[genotipados,genotipados])))
    isposdef(Symmetric(Q))||throw(ArgumentError("H no definida positiva: revisar compatibilidad de A y G"))
    Matrix(inv(cholesky(Symmetric(Q))))
end
function bloque_diseno(xs)
    n=size(first(xs),1);cols=sum(size(X,2) for X in xs);B=zeros(n*length(xs),cols);off=0
    for (k,X) in enumerate(xs)
        B[(k-1)*n+1:k*n,off+1:off+size(X,2)]=X;off+=size(X,2)
    end
    B
end
function truncada_nn(rng,mu,sd,lo,hi)
    lo<hi&&sd>0||throw(ArgumentError("Intervalo de truncamiento vacío"))
    a=(lo-mu)/sd;b=(hi-mu)/sd
    b<0&&return -truncada_nn(rng,-mu,sd,-hi,-lo)
    for _ in 1:1000000
        if isfinite(a)&&isfinite(b)&&b-a<1
            x=a+(b-a)*rand(rng);mode=clamp(0.,a,b)
            log(rand(rng))<=-(x*x-mode*mode)/2&&return mu+sd*x
        elseif a>0
            rate=(a+sqrt(a*a+4))/2;x=a+randexp(rng)/rate
            x<=b&&log(rand(rng))<=-(x-rate)^2/2&&return mu+sd*x
        else
            x=randn(rng);a<=x<=b&&return mu+sd*x
        end
    end
    error("Normal truncada: límite numérico de propuestas excedido")
end


function runMixedModel(Yobs::AbstractMatrix;designs=[ones(size(Yobs,1),1) for _ in axes(Yobs,2)],
    random_effects=RandomEffect[],residual=CovariancePrior(),types=fill(:gaussian,size(Yobs,2)),
    thresholds=[[-Inf,0.,Inf] for _ in axes(Yobs,2)],lower=fill(-Inf,size(Yobs)),upper=fill(Inf,size(Yobs)),
    iterations=1200,burnin=400,thin=4,seed=123,fixed_precision=0.01)
    n,t=size(Yobs);min(n,t)>0||throw(ArgumentError("Respuesta vacía"))
    0<=burnin<iterations&&0<thin<=iterations-burnin||throw(ArgumentError("Cadena inválida"))
    length(types)==t&&all(in((:gaussian,:ordinal,:censored)),types)||throw(ArgumentError("Tipos inválidos"))
    size(lower)==size(upper)==size(Yobs)||throw(DimensionMismatch("Límites"))
    all(x->ismissing(x)||(x isa Real&&isfinite(x)),Yobs)||throw(ArgumentError("Respuestas inválidas"))
    length(designs)==t&&all(X->size(X,1)==n&&all(isfinite,X),designs)||throw(ArgumentError("Diseños fijos inválidos"))
    allunique(a.name for a in random_effects)||throw(ArgumentError("Nombres random_effects repetidos"))
    fixed_precision>0&&isfinite(fixed_precision)||throw(ArgumentError("Prior fijo propio requerido"))
    pr=preparar_cov(residual,t,1.);R=copy(pr.G)
    ord=findall(==(:ordinal),types)
    !isempty(ord)&&(!residual.diagonal||any(R[k,k]!=1 for k in ord))&&throw(ArgumentError("Probit ordinal requiere R diagonal y varianzas ordinales iniciales 1; permanecen fijas"))
    length(thresholds)==t||throw(ArgumentError("Umbrales por carácter"))
    lower=Float64.(lower);upper=Float64.(upper);observado=.!ismissing.(Yobs)
    for k in 1:t,i in 1:n
        if types[k]===:ordinal
            th=thresholds[k]
            length(th)>=3&&first(th)==-Inf&&last(th)==Inf&&all(diff(th).>0)||throw(ArgumentError("Umbrales ordenados desde -Inf hasta Inf"))
            if observado[i,k]
                y=Yobs[i,k];isinteger(y)&&1<=y<length(th)||throw(ArgumentError("Ordinal debe usar categorías 1,...,K"))
                lower[i,k]=th[Int(y)];upper[i,k]=th[Int(y)+1]
            end
            observado[i,k]=false
        elseif types[k]!==:censored
            (lower[i,k]!=-Inf||upper[i,k]!=Inf)&&throw(ArgumentError("Límites solo en censurados"))
        elseif observado[i,k] && !(lower[i,k]<=Yobs[i,k]<=upper[i,k])
            throw(ArgumentError("Observación fuera de sus límites"))
        end
        lower[i,k]<upper[i,k]||throw(ArgumentError("Intervalo inválido"))
    end
    X=bloque_diseno(designs);beta=zeros(size(X,2));Hs=Matrix{Float64}[];Ks=Matrix{Float64}[];priors=Any[];Gs=Matrix{Float64}[];bs=Matrix{Float64}[]
    for a in random_effects
        q=size(a.relationship,1);K=matriz_cov(a.relationship,q,"relación $(a.name)")
        length(a.designs)==t&&all(Z->size(Z)==(n,q)&&all(isfinite,Z),a.designs)||throw(ArgumentError("Diseños random_effects incompatibles"))
        push!(Hs,bloque_diseno(a.designs));push!(Ks,inv(cholesky(Symmetric(K))))
        pc=preparar_cov(a.covariance,t,1.);push!(priors,pc);push!(Gs,copy(pc.G));push!(bs,zeros(q,t))
    end
    rng=Xoshiro(seed);Y=Float64.(coalesce.(Yobs,0.));draws=Any[]
    for it in 1:iterations
        mu=X*beta
        for k in eachindex(bs);mu+=Hs[k]*vec(bs[k]);end
        MU=reshape(mu,n,t)
        P=inv(cholesky(Symmetric(R)))
        for j in 1:t,i in 1:n
            observado[i,j]&&continue
            others=setdiff(1:t,[j]);sd=sqrt(inv(P[j,j]))
            cm=MU[i,j]-dot(P[j,others],Y[i,others]-MU[i,others])/P[j,j]
            Y[i,j]=truncada_nn(rng,cm,sd,lower[i,j],upper[i,j])
        end
        Pe=kron(sparse(P),spdiagm(0=>ones(n)));e=vec(Y)-mu
        e+=X*beta;beta=normal_precision(rng,X'*Pe*X+fixed_precision*I,X'*Pe*e);e-=X*beta
        for k in eachindex(bs)
            H=Hs[k];e+=H*vec(bs[k]);Q=kron(inv(cholesky(Symmetric(Gs[k]))),Ks[k])
            bs[k]=reshape(normal_precision(rng,H'*Pe*H+Q,H'*Pe*e),size(bs[k]))
            e-=H*vec(bs[k]);Gs[k]=sortear_cov(rng,priors[k],bs[k]'*Ks[k]*bs[k],size(bs[k],1))
        end
        E=reshape(e,n,t);R=sortear_cov(rng,pr,E'*E,n)
        for k in ord;R[k,k]=1.;end
        if it>burnin&&(it-burnin)%thin==0
            push!(draws,deepcopy((;beta,effects=bs,covariances=Gs,R,liabilities=Y,predictor=Y-E)))
        end
    end
    (;samples=draws,types,thresholds,observaciones=copy(Yobs),nombres=[a.name for a in random_effects],seed,
        configuration=(;residual,fixed_precision,iterations,burnin,thin),
        nota="Modelo mixto por registros separado del núcleo neuronal; ordinales en scale de liability. No acoplado a Z/W.")
end

# Correlated random effects are updated inside the NNMM Gibbs sweep.
# For each block, vec(B) ~ N(0, G kron K); designs may differ by trait.
function prepare_random_blocks(specs,n,t)
    out=Any[]
    allunique(x.name for x in specs)||throw(ArgumentError("Random-effect names must be unique within each layer"))
    for spec in specs
        q=size(spec.relationship,1)
        K=matriz_cov(spec.relationship,q,"relationship")
        length(spec.designs)==t&&all(X->size(X)==(n,q)&&all(isfinite,X),spec.designs)||throw(ArgumentError("Random-effect designs must be n by q for each trait"))
        prior=preparar_cov(spec.covariance,t,1.)
        push!(out,(;name=spec.name,designs=deepcopy(spec.designs),precision=inv(cholesky(Symmetric(K))),prior,G=copy(prior.G),B=zeros(q,t)))
    end
    out
end
snapshot_random(blocks) = [merge(b, (;B=copy(b.B), G=copy(b.G))) for b in blocks]

function random_contribution(blocks,n,t)
    out=zeros(n,t)
    for b in blocks,j in 1:t
        out[:,j]+=b.designs[j]*b.B[:,j]
    end
    out
end
function prediction_random_contribution(blocks,designs,ids,training_ids,n,t)
    isempty(blocks)&&return zeros(n,t)
    if isnothing(designs)
        ids==training_ids||throw(ArgumentError("Supply random-effect designs for new IDs, in the fitted level order"))
        designs=[b.designs for b in blocks]
    end
    length(designs)==length(blocks)||throw(DimensionMismatch("One design collection per random block is required"))
    result=zeros(n,t)
    for (b,xs) in zip(blocks,designs)
        length(xs)==t&&all(X->size(X)==(n,size(b.B,1))&&all(isfinite,X),xs)||throw(DimensionMismatch("Prediction random designs must use the fitted levels and one matrix per trait"))
        for j in 1:t
            result[:,j]+=xs[j]*b.B[:,j]
        end
    end
    result
end
function sample_random_blocks!(rng,blocks,E,R,rows)
    isempty(blocks)&&return
    residual_precision = inv(cholesky(Symmetric(R)))
    for block in blocks
        q,t = size(block.B)
        designs = [X[rows,:] for X in block.designs]
        for j in 1:t
            mul!(view(E,:,j), designs[j], view(block.B,:,j), 1.0, 1.0)
        end
        weighted = E * residual_precision
        rhs = zeros(q,t)
        Q = kron(inv(cholesky(Symmetric(block.G))), block.precision)
        for j in 1:t
            rhs[:,j] = designs[j]' * view(weighted,:,j)
            jr = (j-1)*q+1:j*q
            for k in 1:t
                kr = (k-1)*q+1:k*q
                mul!(view(Q,jr,kr), designs[j]', designs[k], residual_precision[j,k], 1.0)
            end
        end
        block.B[:] = normal_precision(rng,Q,vec(rhs))
        for j in 1:t
            mul!(view(E,:,j), designs[j], view(block.B,:,j), -1.0, 1.0)
        end
        block.G[:,:]=sortear_cov(rng,block.prior,block.B'*block.precision*block.B,size(block.B,1))
    end
end

end
