module MadNCL

import LinearAlgebra: norm
import LinearAlgebra: dot, axpy!, mul!
import LinearAlgebra: Symmetric
import SparseArrays: sparsevec, nonzeros
import SparseArrays: SparseMatrixCSC
import Printf: @printf
import NLPModels
import MadCore
import MadNLPCore
import MadCore: AbstractExecutionStats, getStatus

# GPU kernels
import KernelAbstractions: @kernel, @index, @Const

export madncl

"""
    MadNCL.Optimizer

JuMP optimizer for MadNCL, available when NLPModelsJuMP is loaded.
"""
global Optimizer

include("utils.jl")
include("Models/ncl.jl")
include("Models/scaled.jl")

include("KKT/k1s.jl")
include("KKT/k2r.jl")

include("solver.jl")

MadNLPCore.madsuite(::Val{:madncl}, args...; kwargs...) = madncl(args...; kwargs...)

end
