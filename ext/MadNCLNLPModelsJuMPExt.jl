module MadNCLNLPModelsJuMPExt

import MadNCL
import MadNLPCore
import MathOptInterface as MOI
import NLPModels
import NLPModelsJuMP
import SolverCore

function __init__()
    optimizer = MOI.OptimizerWithAttributes(NLPModelsJuMP.Optimizer, "solver" => madncl)
    setglobal!(MadNCL, :Optimizer, optimizer)
    return
end

const STATUSES = Dict(
    MadNLPCore.SOLVE_SUCCEEDED => :first_order,
    MadNLPCore.INFEASIBLE_PROBLEM_DETECTED => :infeasible,
    MadNLPCore.MAXIMUM_ITERATIONS_EXCEEDED => :max_iter,
)

function madncl(nlp; verbose, print_level=MadNLPCore.INFO, options...)
    level = iszero(verbose) ? MadNLPCore.ERROR : print_level
    if !NLPModels.get_hess_available(nlp)
        options = (; hessian_approximation=MadNLPCore.CompactLBFGS, options...)
    end
    solver = MadNCL.NCLSolver(nlp; print_level=level, options...)
    result = MadNCL.solve!(solver; verbose=!iszero(verbose) && solver.options.verbose)
    stats = SolverCore.GenericExecutionStats(nlp)
    SolverCore.set_status!(stats, STATUSES[result.status])
    SolverCore.set_solution!(stats, result.solution)
    SolverCore.set_objective!(stats, result.objective)
    SolverCore.set_residuals!(stats, result.primal_feas, result.dual_feas)
    SolverCore.set_constraint_multipliers!(stats, result.multipliers)
    if NLPModels.has_bounds(nlp)
        SolverCore.set_bounds_multipliers!(stats, result.multipliers_L, result.multipliers_U)
    end
    SolverCore.set_iter!(stats, result.iter)
    SolverCore.set_time!(stats, result.counters.total_time)
    SolverCore.set_solver_specific!(stats, :native_stats, result)
    return stats
end

end
