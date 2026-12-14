function missing_tokens(value)
    values = value isa AbstractVector ? value : [value]
    unique(["NA"; string.(values); [string(Int(v)) for v in values if v isa Real && !(v isa Bool) && isfinite(v) && isinteger(v) && typemin(Int) <= v <= typemax(Int)]])
end
observed_ids(tables, traits) = Set(string(row[1]) for (table, names) in zip(tables, traits)
    for row in eachrow(table) if any(name -> !ismissing(row[name]), names))

# One row per genotyped animal; shared covariates must agree when both are observed.
function align_layer_tables(ids, tables...)
    allunique(ids) || throw(ArgumentError("Duplicate genotype IDs"))
    out = DataFrame(ID=ids)
    for table in tables
        allunique(table.ID) && !any(ismissing, table.ID) || throw(ArgumentError("Invalid layer IDs"))
        issubset(table.ID, ids) || throw(ArgumentError("Layer contains IDs without genotypes"))
        index = Dict(id => i for (i, id) in enumerate(table.ID))
        rows = [get(index, id, 0) for id in ids]
        for name in names(table)[2:end]
            values = [i == 0 ? missing : table[i, name] for i in rows]
            if name in names(out)
                all(ismissing(a) || ismissing(b) || isequal(a,b) for (a,b) in zip(out[!,name],values)) ||
                    throw(ArgumentError("Conflicting shared column $name"))
                values = coalesce.(out[!,name], values)
            end
            out[!,name] = values
        end
    end
    out
end

#=
================================================================================
Data Reading Functions for NNMM
================================================================================
Functions for reading genotype, omics, and phenotype data files.

Functions:
- nnmm_get_genotypes: Read genotype data from file/matrix
- nnmm_get_omics: Read omics data from file/matrix
- read_phenotypes: Read phenotype data from file

Supported formats:
- CSV files (with configurable delimiter)
- DataFrames
- Numeric matrices

Author: NNMM.jl Team
================================================================================
=#

"""
    nnmm_get_genotypes(file, G=false; kwargs...)

Read genotype data for the NNMM model (layer 1).

# Arguments
- `file`: Genotype data source - can be:
  - `String`: Path to CSV file
  - `DataFrame`: DataFrame with ID column + marker columns
  - `Matrix`: Numeric matrix of genotypes
- `G`: Prior genetic variance (default: estimated from data)

# Keyword Arguments
- `method`: Bayesian method ("BayesA", "BayesB", "BayesC", "RR-BLUP", "GBLUP", "BayesL")
- `Pi`: Prior exclusion probability (probability of a zero effect; default: 0.0)
- `estimatePi`: Whether to estimate Pi (default: true)
- `G_is_marker_variance`: If true, G is marker variance; if false, G is genetic variance
- `df`: Degrees of freedom for prior (default: 4.0)
- `quality_control`: Perform QC filtering (default: true)
- `MAF`: Minor allele frequency threshold (default: 0.01)
- `center`: Center genotypes (default: true)
- `separator`: File delimiter (default: ',')
- `header`: File has header row (default: true)

# Returns
`Genotypes` struct containing processed genotype data and method parameters.
"""
function nnmm_get_genotypes(file::Union{AbstractString,Array{Float64,2},Array{Float32,2},Array{Int64,2}, Array{Int32,2}, Array{Any,2}, DataFrames.DataFrame}, G = false;
                       ## method:
                       method = "BayesC", Pi = 0.0, estimatePi = true, 
                       ## variance:
                       G_is_marker_variance = false, df = 4.0,
                       estimate_variance = true, estimate_scale = false,
                       constraint = true, #for multi-trait only, constraint=true means independent variances (parallelizable)
                       ## format:
                       separator = ',', header = true, double_precision = false,
                       ## quality control:
                       quality_control = true, MAF = 0.01, missing_value = 9.0, reference_ids = nothing, informative_bounds = (),
                       ## others:
                       center = true, starting_value = false,
                       ## output:
                       output_folder = ".")
    #Define data precision
    data_type = double_precision ? Float64 : Float32 #works for both genotypes and GRM
    #Read the genotype file
    if typeof(file) <: AbstractString  #string (path to a file)
        #print info about the file format
        printstyled("The delimiter in ", split(file, ['/', '\\'])[end], " is \'", separator, "\'. ", bold=false, color=:green)
        printstyled("The header (marker IDs) is ", (header ? "provided" : "not provided"), " in ", split(file, ['/', '\\'])[end], ".\n", bold=false, color=:green)
        #get marker IDs
        myfile = open(file)
        row1   = split(readline(myfile), [separator, '\n'], keepempty=false) #read the first row
        if header == true
            markerID = string.(row1[2:end])           #extracts marker IDs from row1
        else
            markerID = string.(1:length(row1[2:end])) #generate default marker IDs if no header
        end
        #set type for each column
        ncol = length(row1)
        etv  = Array{DataType}(undef, ncol)
        fill!(etv, data_type)
        etv[1] = String #individual ID
        close(myfile)
        #read a large genotype file
        data      = CSV.read(file,DataFrame,types=etv,delim = separator,header=false,strict=true,missingstring=(missing_value isa String && isnothing(tryparse(Float64,missing_value)) ? unique(["", "NA",missing_value]) : ["","NA"]),skipto=(header==true ? 2 : 1))
        obsID     = map(string,data[!,1])
        genotypes = data_type.(coalesce.(Matrix(data[!,2:end]),NaN))
        #clean memory
        #data = nothing
        #GC.gc()
        #Note: why we choose to use `genotypes = Matrix(data[!,2:end])` due to limitation of DataFrames.jl
         #- cannot use `genotypes=@view data[!,2:end]` because the view will be copied as a new DataFrame in QC: `genotypes = genotypes[:,select]`
         #- cannot use `select!(genotypes, Not(1))` to simply delete the 1st column of obsID from the DataFrame, because genotypes must be a Matrix used for matrix multiplication (e.g. EBV += Mi.output_genotypes*Mi.α[traiti]).
    elseif typeof(file) == DataFrames.DataFrame #Datafarme
        println("The first column in the dataframe should be individual IDs.")
        println("The remaining columns are markers with the data type Number.")
        if header == true
            markerID = names(file)[2:end]
        else
            markerID = string.(1:(size(file,2)-1))
            printstyled("The marker IDs are set to 1,2,...,#markers\n",bold=true)
        end
        obsID     = map(string,file[!,1])
        genotypes = map(data_type, Matrix(file[!,2:end]))
    elseif typeof(file) <: Union{Array{Float64,2}, Array{Float32,2}, Array{Int64,2}, Array{Int32,2}, Array{Any,2}} #Array (Matrix)
        println("The input data is a genotype matrix, without individual IDs and marker IDs.")
        markerID  = string.(1:size(file,2))
        printstyled("The marker IDs are set to 1,2,...,#markers\n",bold=true)
        obsID     = map(string,string.(1:size(file,1)))
        printstyled("The individual IDs is set to 1,2,...,#observations\n",bold=true)
        genotypes = map(data_type, convert(Matrix,file))
    else
        error("The data type is not supported.")
    end

    isGRM = false
    if method == "GBLUP" #fix and check some parameters in GBLUP
        if issymmetric(genotypes) #a kernel / relationship matrix is provided
            center = false
            quality_control = false
            isGRM = true
            println("A genomic relationship matrix is provided (instead of a genotype covariate matrix).")
        end
        if G_is_marker_variance == true
            error("Genetic variance is required.")
        end
        if starting_value != false
            error("starting values are not supported for GBLUP now.")
        end
    end

    #preliminary summary of genotype
    nObs,nMarkers = size(genotypes)       #number of individuals and molecular markers

    informative = isnothing(reference_ids) ? trues(nObs) : map(id -> id in reference_ids, collect(obsID))
    for bounds in informative_bounds
        size(bounds,1)==nObs || throw(DimensionMismatch("Censoring bounds must follow genotype IDs"))
        informative .|= vec(any(isfinite,bounds;dims=2))
    end
    reference_rows = findall(informative)
    isempty(reference_rows) && throw(ArgumentError("No genotyped individuals with observed responses"))
    #Naive Quality Control 1, replace missing values with column means
    if !isGRM
        sentinel = missing_value isa Real ? missing_value : tryparse(Float64,missing_value)
        for genoi in eachcol(genotypes)
            missing_obs        = findall(x->isnan(x) || x==sentinel,genoi)
            nonmissing_obs     = filter(i -> isfinite(genoi[i]) && genoi[i]!=sentinel,reference_rows)
            genoi[missing_obs] .= (isempty(nonmissing_obs) ? data_type(NaN) : mean(view(genoi,nonmissing_obs)))
            if findfirst(x->(x>2.0||x<0.0),genoi) != nothing #issue71, genotype score
                @warn "genotype scores out of the range 0 to 2 are found."
            end
        end
        printstyled("Missing values ($missing_value) are replaced by column means.\n",bold=true)
    end

    markerMeans = if center && isnothing(reference_ids)
        center!(genotypes)
    else
        means = mean(view(genotypes,reference_rows,:),dims=1)
        center && (genotypes .-= means)
        means
    end
    p             = markerMeans/data_type(2.0)       #allele frequency

    #Naive Quality Control 2, minor allel frequency & fixed loci
    if quality_control == true
         select1   = MAF .< vec(p) .< 1-MAF
         select2   = vec(var(view(genotypes,reference_rows,:),dims=1)) .!= 0
         select    = select1 .& select2
         genotypes = genotypes[:,select]
         p         = p[:,select]
         markerID  = markerID[select]
         printstyled("$(sum(1 .- select)) loci which are fixed or have minor allele frequency < $MAF are removed.\n",bold=true)
    end
    nObs,nMarkers = size(genotypes)       #number of individuals and molecular markers
    sum2pq        = (2*p*(1 .- p)')[1,1]  #∑2pq

    #a kernel / relationship matrix or genotypes are provided in GBLUP
    if method == "GBLUP"
        if !isGRM #calculate the relationship matrix from the genotype covariate matrix
            genotypes  = genotypes ./ sqrt.(2*p.*(1 .- p))
            genotypes  = (genotypes*genotypes'+ I*data_type(0.00001))/nMarkers
            println("A genomic relationship matrix is computed from genotypes.")
            isGRM  = true
        end
        add_small_value_count = 0
        while isposdef(genotypes) == false
            println("The relationship matrix is not positive definite. A very small number is added to the diagonal.")
            genotypes = genotypes + I*data_type(0.00001)
            add_small_value_count += 1
            if add_small_value_count > 10
                error("Please provide a positive-definite relationship matrix.")
            end
        end
    end

    genotypes     = Genotypes(obsID,markerID,nObs,nMarkers,p,sum2pq,center,genotypes,isGRM)

    genotypes.G                = Variance(G_is_marker_variance ? G : false, df,false,estimate_variance,estimate_scale,constraint) 
    genotypes.genetic_variance = Variance(G_is_marker_variance ? false : G, df,false,estimate_variance,estimate_scale,constraint) 
    
    genotypes.method     = method
    genotypes.estimatePi = estimatePi
    genotypes.π          = Pi

    writedlm(joinpath(output_folder, "IDs_for_individuals_with_genotypes.txt"), genotypes.obsID)
    println("Genotype informatin:")
    println("#markers: ",(isGRM ? 0 : size(genotypes.genotypes,2)),"; #individuals: ",size(genotypes.genotypes,1))

    #starting values for marker effects
    if starting_value != false
        printstyled("Starting values are provided for marker efffects. The order of starting values should be\n",
        "markers for each traits (all markers for trait 1 then all markers for trait 2...)\n",bold=false,color=:green)
        nsol = (method != "GBLUP" ? nMarkers : nObs)
        if length(starting_value)%nsol != 0 #work for both single and multiple traits
            error("length of starting values is wrong.")
        end
        genotypes.α = starting_value
    end
    return genotypes
end

"""
    get_genotypes(args...; kwargs...)

Alias for [`nnmm_get_genotypes`](@ref). See that function for full documentation.
"""
get_genotypes(args...; kwargs...) = nnmm_get_genotypes(args...; kwargs...)


"""
    nnmm_get_omics(file, G=false; kwargs...)

Read omics data for the NNMM model (layer 2 / middle layer).

# Arguments
- `file`: Path to CSV file containing omics data
- `G`: Prior genetic variance (default: estimated from data)

# Keyword Arguments
- `omics_name`: Vector of column names to use as omics features (required)
- `method`: Bayesian method ("BayesA", "BayesB", "BayesC", "RR-BLUP", "BayesL")
- `Pi`: Prior exclusion probability (probability of a zero effect; default: 0.0)
- `estimatePi`: Whether to estimate Pi (default: true)
- `G_is_marker_variance`: If true, G is marker variance; if false, G is genetic variance
- `df`: Degrees of freedom for prior (default: 4.0)
- `constraint`: Use independent variances for multi-trait (default: true)
- `separator`: File delimiter (default: ',')
- `header`: File has header row (default: true)
- `missing_value`: String/value representing missing data (default: false)

# Returns
`Omics` struct containing the omics data and method parameters.

# Example
```julia
omics = nnmm_get_omics("omics_data.csv", 
                       omics_name=["gene1", "gene2", "gene3"],
                       missing_value="NA")
```

# Notes
- First column must be individual IDs
- Missing values will be sampled during MCMC (HMC for latent traits)
- Unlike genotypes, no quality control (MAF filtering) is applied
"""
function nnmm_get_omics(file::AbstractString, G = false;
                       ## omics name:
                       omics_name = false,
                       ## method:
                       method = "BayesC", Pi = 0.0, estimatePi = true, 
                       ## variance:
                       G_is_marker_variance = false, df = 4.0,
                       estimate_variance = true, estimate_scale = false,
                       constraint = true, #for multi-trait only, constraint=true means independent variances (parallelizable)
                       # format:
                       separator = ',', header = true, 
                       ## quality control:
                       missing_value = false,
                       ## output:
                       output_folder = ".")

    #Read the genotype file
    if typeof(file) <: AbstractString  #string (path to a file)
        #print info about the file format
        printstyled("The delimiter in ", split(file, ['/', '\\'])[end], " is \'", separator, "\'. ", bold=false, color=:green)
        printstyled("The header (omics IDs) is ", (header ? "provided" : "not provided"), " in ", split(file, ['/', '\\'])[end], ".\n", bold=false, color=:green)
        printstyled("The missing value ", missing_value, " is replaced by  `missing`, and will be sampled in MCMC.\n", bold=false, color=:green)

        if header != true
            error("Please provide header for omics file.")
        end
  
        #read omics file
        data      = CSV.read(file,DataFrame,delim = separator,header=header,types=Dict(1=>String),missingstring=missing_tokens(missing_value)) #include omics and other covariates/random effects data
        data[!,1]  = string.(data[!,1]) #convert the first column to string
        obsID     = data[!,1]

        nObs = length(obsID)
        nOmics = length(omics_name)
    else
        error("The data type is not supported.")
    end


    #Omics(obsID,featureID,nObs,nFeatures,data)
    # omics     = Omics(obsID,omics_name,nObs,nOmics, Matrix(data[!, omics_name]))
    omics     = Omics(obsID,omics_name,nObs,nOmics, data)


    omics.G                = Variance(G_is_marker_variance ? G : false, df,false,estimate_variance,estimate_scale,constraint) 
    omics.genetic_variance = Variance(G_is_marker_variance ? false : G, df,false,estimate_variance,estimate_scale,constraint) 
    
    omics.method     = method
    omics.estimatePi = estimatePi
    omics.π          = Pi

    writedlm(joinpath(output_folder, "IDs_for_individuals_with_omics.txt"), obsID)
    println("Omics informatin:")
    println("#omics: ",nOmics,"; #individuals: ",nObs)
    println("omics name: ",omics_name)

    #show some omics data
    if nObs>5 && nOmics>3
        printstyled("First 5 rows and 3 columns of omics data: \n",bold=false,color=:green)
        display(data[1:5, ["ID", omics_name[1:3]...]])
    end

    # #starting values for marker effects
    # if starting_value != false
    #     printstyled("Starting values are provided for marker efffects. The order of starting values should be\n",
    #     "markers for each traits (all markers for trait 1 then all markers for trait 2...)\n",bold=false,color=:green)
    #     nsol = (method != "GBLUP" ? nMarkers : nObs)
    #     if length(starting_value)%nsol != 0 #work for both single and multiple traits
    #         error("length of starting values is wrong.")
    #     end
    #     genotypes.α = starting_value
    # end
    return omics
end




"""
    read_phenotypes(file; separator=',', header=true, missing_value="NA", output_folder=".")

Read phenotype data from a CSV file.

# Arguments
- `file`: Path to CSV file containing phenotype data

# Keyword Arguments
- `separator`: Column delimiter (default: ',')
- `header`: Whether file has header row (default: true)
- `missing_value`: String representing missing values (default: "NA")
- `output_folder`: Directory for output files (default: current directory)

# Returns
`DataFrame` with phenotype data. First column is individual IDs.

# Example
```julia
pheno_df = read_phenotypes("phenotypes.csv", missing_value="NA")
```

# Notes
- First column must contain individual IDs
- Missing values are converted to Julia's `missing` type
- A file `IDs_for_individuals_with_phenotypes.txt` is written to output_folder
"""
function read_phenotypes(file::AbstractString;
                       ## format:
                       separator = ',', header = true, missing_value = "NA",
                       ## output:
                       output_folder = ".")
    #print info about the file format
    printstyled("The delimiter in ", split(file, ['/', '\\'])[end], " is \'", separator, "\'. ", bold=false, color=:green)
    printstyled("The header (pheno IDs) is ", (header ? "provided" : "not provided"), " in ", split(file, ['/', '\\'])[end], ".\n", bold=false, color=:green)
    printstyled("The missing value ($missing_value) is set to `missing`.\n",bold=false, color=:green)

    #read phenotypes file
    data      = CSV.read(file,DataFrame,delim = separator,header=header,types=Dict(1=>String),missingstring=missing_tokens(missing_value))
    data[!,1]  = string.(data[!,1]) #convert the first column to string
    
    #summary of phenotypes data
    obsID     = data[!,1]
    nObs = size(data,1)       #number of individuals 
    nPheno = size(data,2)-1  #the 1st column is obsID

    writedlm(joinpath(output_folder, "IDs_for_individuals_with_phenotypes.txt"), obsID)
    println("Phenotypes data information:")
    println("#pheno: ", nPheno,"; #individuals: ", nObs)

    return data #DataFrame
end
