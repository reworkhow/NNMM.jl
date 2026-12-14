#=
================================================================================
Genome-Wide Association Study (GWAS) Analysis
================================================================================
Post-MCMC analysis functions for computing marker associations and
window-based genetic variance.

Functions:
- GWAS(marker_effects_file): Compute model frequency per marker
- GWAS(model, map_file, marker_effects_file): Window-based GWAS

Features:
- Model frequency (probability marker included)
- Window-based variance explained
- Sliding or non-overlapping windows
- Genetic correlation between traits

Reference:
  Fernando et al. (2017) A class of Bayesian methods to combine large
  numbers of genotyped and non-genotyped animals for whole-genome analyses.
  Genetics Selection Evolution 49:96.

Author: NNMM.jl Team (adapted from JWAS.jl)
================================================================================
=#

"""
    GWAS(marker_effects_file; header=true)

Compute the model frequency for each marker.

Model frequency is the probability that a marker is included in the model
(i.e., has non-zero effect) across MCMC samples.

# Arguments
- `marker_effects_file`: Path to CSV file with MCMC samples of marker effects
- `header`: Whether file has header row (default: true)

# Returns
DataFrame with columns:
- `marker_ID`: Marker identifier
- `modelfrequency`: Proportion of samples where effect ≠ 0

# Example
```julia
# After running NNMM with BayesB or BayesC
freq = GWAS("nnmm_results/MCMC_samples_marker_effects_genotypes.txt")
```
"""
function GWAS(marker_effects_file;header=true)
    println("Compute the model frequency for each marker (the probability the marker is included in the model).")
    file = marker_effects_file
    if header==true
        samples,markerID =readdlm(file,',',header=true)
    else
        samples=readdlm(file,',')
        markerID = 1:size(samples,2)
    end
    modelfrequency = vec(mean(samples .!= 0.0,dims=1))
    out = DataFrame(marker_ID = vec(markerID), modelfrequency = modelfrequency)
    return out
end

"""
    GWAS(model,map_file,marker_effects_file...;
         window_size = "1 Mb",sliding_window = false,
         GWAS = true, threshold = 0.001,
         genetic_correlation = false,
         header = true)

run genomic window-based GWAS

* MCMC samples of marker effects are stored in **marker_effects_file** with delimiter ','.
* **model** is either the model::MME used in analysis or the genotype cavariate matrix M::Array
* **map_file** has the (sorted) marker position information with delimiter ','. If the map file is not provided,
  i.e., **map_file**=`false`, a fake map file will be generated with **window_size** markers in each 1 Mb window, and
  each 1 Mb window will be tested.
* If two **marker_effects_file** are provided, and **genetic_correlation** = true, genomic correlation for each window is calculated.
* Statistics are computed for nonoverlapping windows of size *window_size* by default.
  If **sliding_window** = true, those for overlapping sliding windows are calculated.
* map file format:

```
markerID,chromosome,position
m1,1,16977
m2,1,434311
m3,1,1025513
m4,2,70350
m5,2,101135
```

"""
function GWAS(mme,map_file,marker_effects_file::AbstractString...;
              #window
              window_size = "1 Mb",sliding_window = false,
              #GWAS
              GWAS = true, threshold = 0.001,
              #genetic correlation
              genetic_correlation = false,
              #local EBV
              local_EBV = false,
              #misc
              header = true, output_winVarProps = false)

    ids = string.(mme.M[1].markerID)
    X = mme.M[1].output_genotypes
    allunique(ids) && size(X,2)==length(ids) || throw(ArgumentError("Invalid genotype marker IDs"))
    index = Dict(id=>j for (j,id) in enumerate(ids))
    if map_file === false && window_size isa Integer
        window_size > 0 || throw(ArgumentError("Positive marker count required"))
        chr = fill("1",length(ids))
        pos = collect(0:length(ids)-1)
        map_ids = ids
        width = window_size
    else
        parts = split(window_size)
        length(parts)==2 && parts[2]=="Mb" || throw(ArgumentError("Expected window width in Mb"))
        width = round(Int,parse(Float64,parts[1])*1_000_000)
        width > 0 || throw(ArgumentError("Positive window width required"))
        table = CSV.read(map_file,DataFrame;header,types=Dict(1=>String,2=>String,3=>Int))
        allunique(table[:,1]) && issubset(ids,table[:,1]) || throw(ArgumentError("Map must cover each fitted marker exactly once"))
        table = table[[haskey(index,id) for id in table[:,1]],:]
        sort!(table,[2,3])
        map_ids,chr,pos = eachcol(table[:,1:3])
        all(>=(0),pos) || throw(ArgumentError("Negative marker position"))
    end
    function aligned_effects(file)
        effects, names = readdlm(file,',',header=true)
        names = vec(string.(names))
        allunique(names) && Set(names)==Set(ids) || throw(ArgumentError("Effect headers must match genotype markers"))
        order = Dict(id=>j for (j,id) in enumerate(names))
        effects[:,[order[id] for id in ids]]
    end
    windows = Vector{Int}[]
    window_chr = String[]
    window_pos_start = Int[]
    window_snp_start = Int[]
    window_snp_end = Int[]
    for chrom in unique(chr)
        rows = findall(==(chrom),chr)
        positions = pos[rows]
        starts = sliding_window ? unique(positions) : unique(fld.(positions,width).*width)
        for start in starts
            range = searchsortedfirst(positions,start):searchsortedfirst(positions,start+width)-1
            push!(windows,[index[map_ids[rows[j]]] for j in range])
            push!(window_chr,chrom)
            push!(window_pos_start,start)
            push!(window_snp_start,positions[first(range)])
            push!(window_snp_end,positions[last(range)])
        end
    end
    window_size_nSNPs = length.(windows)
    window_pos_end = window_pos_start .+ width
    out=[]
    winVarProps_out=[]
    if GWAS == true
        println("Compute the posterior probability of association of the genomic window that explains more than ",threshold," of the total genetic variance.")
        for i in 1:length(marker_effects_file)
            #using marker effect files
            output            = aligned_effects(marker_effects_file[i])
            nsamples,nMarkers = size(output)
            nWindows          = length(window_size_nSNPs)
            winVarProps       = zeros(nsamples,nWindows)
            winVar            = zeros(nsamples,nWindows)
            #window_mrk_start ID and window_mrk_end ID are not provided now
            if local_EBV==true
                nind     = size(X,1)
                localEBV = zeros(nind,nWindows)
            end
            @showprogress "running GWAS..." for i=1:nsamples
                α = output[i,:]
                genVar = var(X*α)
                for winj = eachindex(windows)
                  cols = windows[winj]
                  BV_winj= X[:,cols]*α[cols]
                  var_winj = var(BV_winj)
                  winVar[i,winj]      = var_winj
                  winVarProps[i,winj] = var_winj/genVar
                  if local_EBV == true
                      localEBV[:,winj] += (BV_winj - localEBV[:,winj])/i
                  end
                end
            end
            writedlm("MCMC_samples_local_genomic_variance"*string(i)*".txt",winVar,',')
            if local_EBV == true
                df= DataFrame(localEBV)
                rename!(df,Symbol.("w".*string.(1:nWindows)))
                CSV.write("localEBV"*string(i)*".txt",hcat(DataFrame(ID=mme.output_ID),df))
            end
            winVarProps[isnan.(winVarProps)] .= 0.0 #replace NaN caused by situations no markers are included in the model
            WPPA, prop_genvar = vec(mean(winVarProps .> threshold,dims=1)), vec(mean(winVarProps,dims=1))
            prop_genvar = round.(prop_genvar*100,digits=6)
            winVarmean = vec(mean(winVar,dims=1))
            winVarstd  = vec(std(winVar,dims=1))

            srtIndx = sortperm(WPPA,rev=true)

            outi = DataFrame(trait  = fill(i,length(WPPA))[srtIndx],
                            window = (1:length(WPPA))[srtIndx],
                            chr    = window_chr[srtIndx],
                            wStart = window_pos_start[srtIndx],
                            wEnd   = window_pos_end[srtIndx],
                            start_SNP = window_snp_start[srtIndx],
                            end_SNP   = window_snp_end[srtIndx],
                            numSNP  = window_size_nSNPs[srtIndx],
                            estimateGenVar  = winVarmean[srtIndx],
                            stdGenVar     = winVarstd[srtIndx],
                            prGenVar = prop_genvar[srtIndx],
                            WPPA     = WPPA[srtIndx],
                            PPA_t  = cumsum(WPPA[srtIndx]) ./ (1:length(WPPA)))
             push!(out,outi)
             outfile="GWAS_"*replace(string.(marker_effects_file[i]),"/"=>"_")
             CSV.write(outfile, outi)
             if output_winVarProps
                  push!(winVarProps_out,winVarProps)
             end
        end
    end
    if genetic_correlation == true && length(marker_effects_file) ==2
            #using marker effect files
            output1           = aligned_effects(marker_effects_file[1])
            output2           = aligned_effects(marker_effects_file[2])
            size(output1)==size(output2) || throw(DimensionMismatch("Paired effect samples required"))
            nsamples,nMarkers = size(output1)
            nWindows          = length(window_size_nSNPs)
            gcov              = zeros(nsamples,nWindows)
            gcor              = zeros(nsamples,nWindows)
            #window_mrk_start ID and window_mrk_end ID are not provided now
            @showprogress "calculating genomic correlation..." for i=1:nsamples
                α1 = output1[i,:]
                α2 = output2[i,:]
                for winj = eachindex(windows)
                  cols = windows[winj]
                  Xwinj  = X[:,cols]
                  BV_winj1= Xwinj*α1[cols]
                  BV_winj2= Xwinj*α2[cols]
                  gcov[i,winj] = cov(BV_winj1,BV_winj2)
                  gcor[i,winj] = cor(BV_winj1,BV_winj2)
                end
            end
            valid = [filter(isfinite,col) for col in eachcol(gcor)]
            writedlm("MCMC_samples_local_genomic_covariance"*".txt",gcov,',')

            gcovmean,gcovstd = vec(mean(gcov,dims=1)),vec(std(gcov,dims=1))
            gcormean,gcorstd = [isempty(col) ? NaN : mean(col) for col in valid], [length(col)<2 ? NaN : std(col) for col in valid]
            outi = DataFrame(trait  = fill("cor(t1,t2)",length(gcormean)),
                            window = (1:length(gcormean)),
                            chr    = window_chr,
                            wStart = window_pos_start,
                            wEnd   = window_pos_end,
                            start_SNP = window_snp_start,
                            end_SNP   = window_snp_end,
                            numSNP   = window_size_nSNPs,
                            estimate_cov = gcovmean,
                            std_cov      = gcovstd,
                            estimate_cor = gcormean,
                            probability_undefined = 1 .- length.(valid)./nsamples,
                            std_cor      = gcorstd)
             push!(out,outi)
             outfile="GWAS_"*replace(string.(marker_effects_file[1]),"/"=>"_")*"_"*replace(string.(marker_effects_file[2]),"/"=>"_")
             CSV.write(outfile, outi)
    end
    return output_winVarProps ? (Tuple(out),Tuple(winVarProps_out)) : Tuple(out)
end

function GWAS(marker_effects_file::AbstractString,map_file::AbstractString,mme;
             header=true,
             window_size="1 Mb",
             threshold=0.001,
             sliding_window = false,
             output_winVarProps=false,
             local_EBV = false)
     GWAS(mme,map_file,marker_effects_file,
                  header=header,
                  window_size=window_size,
                  threshold=threshold,
                  sliding_window = sliding_window,
                  output_winVarProps=output_winVarProps,
                  local_EBV = local_EBV)
end


export GWAS
