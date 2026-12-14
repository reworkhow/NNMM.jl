function MTBayesL!(genotypes,ycorr_array,vare)
    MTBayesL!(genotypes.mArray,genotypes.mRinvArray,genotypes.mpRinvm,
            ycorr_array,genotypes.α,genotypes.gammaArray,vare,genotypes.G.val)
end

function MTBayesC0!(genotypes,ycorr_array,vare)
    MTBayesL!(genotypes.mArray,genotypes.mRinvArray,genotypes.mpRinvm,
            ycorr_array,genotypes.α,[1.0],vare,genotypes.G.val)
end

function MTBayesL!(xArray,xRinvArray,xpRinvx,
                   wArray,alphaArray,gammaArray,
                   vare,varEffect; rng=Random.default_rng())
    invR0    = inv(vare)
    invG0    = inv(varEffect)
    nMarkers = length(xArray)
    ntraits  = length(alphaArray)
    Lhs      = zeros(ntraits,ntraits)
    Rhs      = zeros(ntraits)
    newα     = zeros(typeof(alphaArray[1][1]),ntraits)
    oldα     = zeros(typeof(alphaArray[1][1]),ntraits)


    shared_scale = length(gammaArray) == 1
    shared_scale && (invG0 = invG0 / only(gammaArray))
    for marker=1:nMarkers
        x, xRinv = xArray[marker], xRinvArray[marker]
        for trait=1:ntraits #unadjust for locus j
            oldα[trait] = newα[trait] = alphaArray[trait][marker]
            Rhs[trait]  = dot(xRinv,wArray[trait])+xpRinvx[marker]*oldα[trait]
        end
        Rhs = invR0*Rhs
        Lhs = xpRinvx[marker]*invR0 + (shared_scale ? invG0 : invG0 / gammaArray[marker])
        for trait = 1:ntraits
            lhs  = Lhs[trait,trait]
            ilhs = 1/lhs
            rhs  = Rhs[trait] - (Lhs[trait,:]'newα)[1]
            mu   = ilhs*rhs + newα[trait]
            alphaArray[trait][marker] = mu + randn(rng)*sqrt(ilhs)
            newα[trait] = alphaArray[trait][marker]
        end
        for trait = 1:ntraits
            BLAS.axpy!(oldα[trait]-newα[trait],x,wArray[trait])
        end
    end
end
