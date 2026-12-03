
function symul!(y::AbstractVector, A::AbstractMatrix, x::AbstractVector, alpha::Number, beta::Number)
    return mul!(y, Symmetric(A, :L), x, alpha, beta)
end

#=
    Kernels for GPU computation
=#

# Assembly of the condensed matrix of K1sAuglagKKTSystem, from the maps
# (dptr, hptr, jptr) returned by `MadCore.build_condensed_aug_symbolic`.
@kernel function _transfer_hessian_kernel!(y, @Const(ptr), @Const(x))
    index = @index(Global)
    @inbounds i, j = ptr[index]
    @inbounds y[i] += x[j]
end

@kernel function _transfer_jtsj_kernel!(y, @Const(ptr), @Const(ptrptr), @Const(x), @Const(s))
    index = @index(Global)
    @inbounds for index2 in ptrptr[index]:(ptrptr[index + 1] - 1)
        i, (j, k, l) = ptr[index2]
        y[i] += s[j] * x[k] * x[l]
    end
end

@kernel function _remove_diagonal_kernel!(y, Ap, Ai, Az, x, alpha)
    j = @index(Global, Linear)
    @inbounds for k in Ap[j]:Ap[j+1]-1
        if Ai[k] == j
            y[j] -= alpha * Az[k] * x[j]
            break
        end
    end
end


