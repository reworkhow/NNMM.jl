# below function is to define the activation function for neural network
function sigmoide(x)
    e = exp(-abs(x))
    return x >= 0 ? inv(1 + e) : e / (1 + e)
end
relu(x) = max(zero(x), x)
leakyrelu(x) = max(0.01x, x)

function nnbayes_activation(opcion)
    name = opcion isa AbstractString ? Symbol(opcion) : opcion
    (name === :linear || name === :lineal) && return identity
    name === :tanh && return tanh
    name === :sigmoid && return sigmoide
    name === :relu && return relu
    name === :leakyrelu && return leakyrelu
    throw(ArgumentError("Activación desconocida. Usa linear (o lineal), tanh, sigmoid, relu o leakyrelu como texto o símbolo."))
end

scalar_activation_derivative(::typeof(identity), x) = one(x)
scalar_activation_derivative(::typeof(tanh), x) = 1-tanh(x)^2
scalar_activation_derivative(::typeof(sigmoide), x) = sigmoide(x)*(1-sigmoide(x))
scalar_activation_derivative(::typeof(relu), x) = x > 0 ? one(x) : zero(x)
scalar_activation_derivative(::typeof(leakyrelu), x) = x > 0 ? one(x) : oftype(x,0.01)

scalar_activation_derivative(f, x) = ForwardDiff.derivative(f, x)

# below function is to modify essential parameters for partial connected NN
function nnbayes_partial_para_modify2(mme)
    for Mi in mme.M
      Mi.G.scale = Mi.G.scale[1]
      Mi.G.val = Mi.G.val[1,1]
      Mi.genetic_variance.val=Mi.genetic_variance.val[1,1]
    end
end


# below function is to modify essential parameters for partial connected NN
function nnbayes_partial_para_modify3(mme)
    for Mi in mme.M
      Mi.meanVara  = Mi.meanVara[1]
      Mi.meanVara2 = Mi.meanVara2[1]
      Mi.meanScaleVara = Mi.meanScaleVara[1]
      Mi.meanScaleVara2 = Mi.meanScaleVara2[1]
      Mi.π = Mi.π[1]
      Mi.mean_pi = Mi.mean_pi[1]
      Mi.mean_pi2 = Mi.mean_pi2[1]
    end
end



#below function is to initialize missing omics with yobs
function nnlmm_initialize_missing_with_mean(mme,df)
    #define mme.yobs here because ungenotyped inds has been removed from df
    mme.yobs = df[!,mme.yobs_name]  # mme.yobs = DataFrames.recode(df[!,mme.yobs_name], missing => 0.0)  #e.g., mme.lhsVec=[:y1,:y2]
    # if mme.latent_traits != false  #NN-LMM-Omics
      #save omics data missing pattern
      mme.missingPattern = .!ismissing.(Matrix(df[!,mme.lhsVec]))
      #replace missing data with values in yobs
      for i in mme.lhsVec      #for each omics feature
        all_missing_omics_i = all(ismissing.(df[!,i])) #whether all omics i are missing
        if !all_missing_omics_i #not all omics i are missing
            mean_omics_i = mean(filter(isfinite,skipmissing(df[!,i]))) #mean of non-missing omics i
        else #all omics i are missing, change col type from Missing to union of Missing and Float64
            df[!,i] = convert(Vector{Union{Missing,Float64}}, df[!,i])
        end
        for j in 1:size(df,1)  #for each observation
          if ismissing(df[j,i])
            if !all_missing_omics_i
                df[j,i]=mean_omics_i
            else #all omics i are missing
                #if yobs[j] is missing, remove the row from df
                if ismissing(mme.yobs[j])
                    # Allow individuals with no phenotype and no omics: initialize at 0.0 and let MCMC update from the 1->2 model.
                    df[j,i]=0.0
                else
                    df[j,i]=mme.yobs[j]
                end
            end
          end
        end
      end
    # else  #NN-Bayes with hidden nodes (G3 paper)
    #   #all omics should be missing, the missingPattern should be all 0
    #   #but we already set y1,...,y5 as yobs, so we have to build missingPattern
    #   # byhand.
    #   mme.missingPattern = .!ismissing.(Array{Missing}(missing, size(df[!,mme.lhsVec])))
    # end
    # add indicators for individuals with full omics data, so their omics won't be sampled
    n_observed_omics = sum(mme.missingPattern,dims=2) #number of observed omics for each ind
    n_omics          = length(mme.lhsVec)             #number of omics
    full_omics       = n_observed_omics .== n_omics   #indicator for ind with full omics
    mme.incomplete_omics    = vec(.!full_omics)              #indicator for ind with no/partial omics
end


function nnmm_print_info_input_to_middle_layer(mme)
        nThread = Threads.nthreads()
        is_mega_trait = mme.R.constraint==true && mme.M[1].G.constraint==true #is_mega_trait when no residual and marker effect covariances 
        if is_mega_trait
            printstyled(" - Bayesian Alphabet:                multiple independent single-trait Bayesian models are used to sample marker effect. \n",bold=false,color=:green)
            printstyled(" - Multi-threaded parallelism:       $nThread threads are used to run single-trait models in parallel. \n",bold=false,color=:green)
        else
            printstyled(" - Bayesian Alphabet:                multi-trait Bayesian models are used to sample marker effect. \n",bold=false,color=:green)
        end
end
