module TestNLPModelsJuMP

using Test
import JuMP
import MadNCL
import MadNLP
import NLPModelsJuMP

@testset "MadNCL JuMP optimizer" begin
    model = JuMP.Model(MadNCL.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(
        model, JuMP.MOI.AutomaticDifferentiationBackend(), JuMP.MOI.Nonlinear.SymbolicMode(),
    )
    JuMP.@variable(model, x >= 0, start=0.25)
    JuMP.@variable(model, y, start=0.5)
    c = JuMP.@constraint(model, exp(y) <= exp(1))
    JuMP.@objective(model, Max, y - 2x)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == JuMP.MOI.LOCALLY_SOLVED
    @test JuMP.primal_status(model) == JuMP.MOI.FEASIBLE_POINT
    @test JuMP.dual_status(model) == JuMP.MOI.FEASIBLE_POINT
    @test JuMP.objective_value(model) ≈ 1 atol=1e-5
    @test JuMP.value(x) ≈ 0 atol=1e-5
    @test JuMP.value(y) ≈ 1 atol=1e-5
    @test JuMP.dual(c) ≈ -exp(-1) atol=1e-5
    @test JuMP.dual(JuMP.LowerBoundRef(x)) ≈ 2 atol=1e-5
    @test JuMP.solve_time(model) >= 0
end

@testset "First-derivative oracle" begin
    model = JuMP.Model(MadNCL.Optimizer)
    JuMP.set_silent(model)
    x = JuMP.@variable(model, start=1.5)
    oracle = JuMP.MOI.VectorNonlinearOracle(;
        dimension=1, l=[-Inf], u=[4.0],
        eval_f=(out, x) -> (out[1] = 2x[1]),
        jacobian_structure=[(1, 1)], eval_jacobian=(out, x) -> (out[1] = 2.0),
    )
    c = JuMP.@constraint(model, [x] in oracle)
    JuMP.@objective(model, Max, x)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == JuMP.MOI.LOCALLY_SOLVED
    @test JuMP.value(x) ≈ 2 atol=1e-5
    @test JuMP.dual(c) ≈ [-1.0] atol=1e-5
end

@testset "Infeasible JuMP model" begin
    model = JuMP.Model(MadNCL.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, x)
    JuMP.@constraint(model, 1.0 * x == 0)
    JuMP.@constraint(model, 1.0 * x == 1)
    JuMP.@objective(model, Min, x^2)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == JuMP.MOI.LOCALLY_INFEASIBLE
    @test JuMP.primal_status(model) == JuMP.MOI.INFEASIBLE_POINT

    JuMP.set_attribute(model, "ncl_options", MadNCL.NCLOptions{Float64}(max_auglag_iter=0))
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == JuMP.MOI.ITERATION_LIMIT
end

end
