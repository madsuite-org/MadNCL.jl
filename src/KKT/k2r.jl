
"""
    K2rAuglagKKTSystem

Implement the KKT system (K2r) for the augmented Lagrangian algorithm NCL.
The blocks associated to the variables ``r`` are removed in the left-hand-side, reducing
the size of the KKT matrix.

The original augmented KKT system for augmented Lagrangian is:
```
[ H + Σₓ     0            Jᵀ] [Δx]     [ d1]
[   0     ρI + Σᵣ         I ] [Δr]  =  [ d2]
[   0        0      Σₛ   -I ] [Δs]     [ d3]
[   J        I      -I    0 ] [Δy]     [ d4]
```
By removing the block associated to ``Δr`` and setting ``θ := (ρI + Σᵣ)⁻¹``,
we obtain the K2r formulation:
```
[ H + Σₓ            Jᵀ] [Δx]     [ d1]
[   0      Σₛ      -I ] [Δs]  =  [ d3]
[   J      -I     -θI ] [Δy]     [ d4 - θ d2]
```
and we recover ``Δr = θ * (d2 - Δy)``.

"""
struct K2rAuglagKKTSystem{T, VT, MT, VI, VI32, LS} <: MadCore.AbstractKKTSystem{T, VT, MT, MadCore.ExactHessian{T, VT}}
    hess_callback::VT
    jac_callback::VT
    reg::VT
    pr_diag::VT
    du_diag::VT
    l_diag::VT
    u_diag::VT
    l_lower::VT
    u_lower::VT
    pr_diag_reduced::VT
    du_diag_reduced::VT
    buffer1::VT
    buffer2::VT
    buffer3::VT
    ρk::VT
    θk::VT
    # Augmented system
    aug_raw::MadCore.SparseMatrixCOO{T,Int32,VT, VI32}
    aug_com::MT
    aug_csc_map::Union{Nothing, VI}
    # Hessian
    hess_raw::MadCore.SparseMatrixCOO{T,Int32,VT, VI32}
    hess_com::MT
    hess_csc_map::Union{Nothing, VI}
    # Jacobian
    jac_raw::MadCore.SparseMatrixCOO{T,Int32,VT, VI32}
    jac_com::MT
    jac_csc_map::Union{Nothing, VI}
    # LinearSolver
    linear_solver::LS
    # Info
    ind_ineq::VI
    ind_lb::VI
    ind_ub::VI
    n::Int
    m::Int
    nx::Int
    nr::Int
    nnz_jac::Int
    nnz_hess::Int
end

# Build KKT system directly from SparseCallback
function MadCore.create_kkt_system(
    ::Type{K2rAuglagKKTSystem},
    cb::MadCore.SparseCallback{T,VT},
    linear_solver::Type;
    opt_linear_solver=MadCore.default_options(linear_solver),
    hessian_approximation=MadCore.ExactHessian,
    qn_options=MadCore.QuasiNewtonOptions(),
    kkt_scaler::MadCore.AbstractScaler=MadCore.NoScaler(),
    primal_shift=0.0,
    dual_shift=0.0,
    kkt_ordering::MadCore.AbstractOrdering=MadCore.DefaultOrdering(),
) where {T,VT}
    nlp = cb.nlp
    nr = nlp.nr
    n = cb.nvar
    m = cb.ncon
    n_slack = length(cb.ind_ineq)
    nlb = length(cb.ind_lb)
    nub = length(cb.ind_ub)
    ind_ineq = cb.ind_ineq
    # Remove regularization variables
    n_tot = n + n_slack- nr
    nx = n - nr

    # Evaluate sparsity pattern
    jac_sparsity_I = MadCore.create_array(cb, Int32, cb.nnzj)
    jac_sparsity_J = MadCore.create_array(cb, Int32, cb.nnzj)
    MadCore.jac_sparsity_callback!(cb, jac_sparsity_I, jac_sparsity_J)

    quasi_newton = MadCore.create_quasi_newton(hessian_approximation, cb, n; options=qn_options)
    hess_sparsity_I, hess_sparsity_J = MadCore.build_hessian_structure(cb, hessian_approximation)
    MadCore.force_lower_triangular!(hess_sparsity_I, hess_sparsity_J)

    # Remove regularized variable r from sparsity pattern
    nnz_jac = cb.nnzj - nr
    nnz_hess = cb.nnzh - nr
    # Extract indexes associated to x
    hess_x_I = hess_sparsity_I[1:cb.nnzh - nr]
    hess_x_J = hess_sparsity_J[1:cb.nnzh - nr]

    n_aug_kkt = n_tot+m
    nnz_aug_kkt = n-nr+n_slack+m+nnz_hess+nnz_jac+n_slack

    I = MadCore.create_array(cb, Int32, nnz_aug_kkt)
    J = MadCore.create_array(cb, Int32, nnz_aug_kkt)
    V = VT(undef, nnz_aug_kkt)
    fill!(V, zero(T))  # Need to initiate V to avoid NaN

    offset = n_tot+nnz_jac+n_slack+nnz_hess+m

    index_reg = 1:n_tot
    index_hess = n_tot+1:n_tot+nnz_hess
    index_jacv = n_tot+nnz_hess+1:n_tot+nnz_hess+nnz_jac
    index_jacs = n_tot+nnz_hess+nnz_jac+1:n_tot+nnz_hess+nnz_jac+n_slack
    index_du = n_tot+nnz_hess+nnz_jac+n_slack+1:offset

    # Build augmented KKT system without regularized variable r
    I[index_reg] .= 1:n_tot
    I[index_hess] .= hess_x_I
    I[index_jacv] .= jac_sparsity_I[1:nnz_jac] .+ n_tot
    I[index_jacs] .= ind_ineq .+ n_tot
    I[index_du] .= (n_tot+1:n_tot+m)

    J[index_reg] .= 1:n_tot
    J[index_hess] .= hess_x_J
    J[index_jacv] .= jac_sparsity_J[1:nnz_jac]
    J[index_jacs] .= (nx+1:nx+n_slack)
    J[index_du] .= (n_tot+1:n_tot+m)

    pr_diag_reduced = MadCore._madnlp_unsafe_wrap(V, n_tot)
    du_diag_reduced = MadCore._madnlp_unsafe_wrap(V, m, nnz_jac+n_slack+nnz_hess+n_tot+1)

    pr_diag = VT(undef, n_tot+nr)
    du_diag = VT(undef, m)
    reg = VT(undef, n_tot+nr)
    l_diag = VT(undef, nlb)
    u_diag = VT(undef, nub)
    l_lower = VT(undef, nlb)
    u_lower = VT(undef, nub)

    hess_callback = VT(undef, cb.nnzh)
    jac_callback = VT(undef, cb.nnzj)

    buffer1 = VT(undef, n_tot)
    buffer2 = VT(undef, nr)
    buffer3 = VT(undef, n_tot + m)

    ρk = VT(undef, m)
    θk = VT(undef, m)
    fill!(ρk, zero(T))
    fill!(θk, zero(T))

    # COO matrices
    # Augmented system
    aug_raw = MadCore.SparseMatrixCOO(n_aug_kkt, n_aug_kkt, I, J, V)
    # Jacobian
    jac = MadCore._madnlp_unsafe_wrap(V, nnz_jac+n_slack, nnz_hess+n_tot+1)
    jac_raw = MadCore.SparseMatrixCOO(
        m, n_tot,
        Int32[jac_sparsity_I[1:nnz_jac]; ind_ineq],
        Int32[jac_sparsity_J[1:nnz_jac]; nx+1:nx+n_slack],
        jac,
    )
    # Hessian
    hess = MadCore._madnlp_unsafe_wrap(V, nnz_hess, n_tot+1)
    hess_raw = MadCore.SparseMatrixCOO(
        n_tot, n_tot,
        hess_x_I,
        hess_x_J,
        hess,
    )

    aug_com, aug_csc_map = MadCore.coo_to_csc(aug_raw)
    jac_com, jac_csc_map = MadCore.coo_to_csc(jac_raw)
    hess_com, hess_csc_map = MadCore.coo_to_csc(hess_raw)

    # Saddle point: (x, s) block of size n_tot, then the m dual rows.
    _linear_solver = MadCore.LinearSolverBarrier(MadCore.create_kkt_linear_solver(
        linear_solver, aug_com, n_tot;
        opt = opt_linear_solver, kkt_scaler, primal_shift, dual_shift, kkt_ordering,
    ))

    return K2rAuglagKKTSystem(
        hess_callback, jac_callback,
        reg, pr_diag, du_diag,
        l_diag, u_diag, l_lower, u_lower,
        pr_diag_reduced,
        du_diag_reduced,
        buffer1, buffer2, buffer3,
        ρk, θk,
        aug_raw, aug_com, aug_csc_map,
        hess_raw, hess_com, hess_csc_map,
        jac_raw, jac_com, jac_csc_map,
        _linear_solver,
        ind_ineq, cb.ind_lb, cb.ind_ub,
        n_tot, m, nx, nr, nnz_jac, nnz_hess,
    )

end

MadCore.num_variables(kkt::K2rAuglagKKTSystem) = length(kkt.pr_diag)
MadCore.get_jacobian(kkt::K2rAuglagKKTSystem) = kkt.jac_callback
MadCore.get_hessian(kkt::K2rAuglagKKTSystem) = kkt.hess_callback

function MadCore.is_inertia_correct(kkt::K2rAuglagKKTSystem, num_pos, num_zero, num_neg)
    return (num_zero == 0) && (num_pos == kkt.n)
end

MadCore.block_structure(kkt::K2rAuglagKKTSystem) = (kkt.n, kkt.m)

function MadCore.initialize!(kkt::K2rAuglagKKTSystem{T}) where T
    fill!(kkt.reg, one(T))
    fill!(kkt.pr_diag, one(T))
    fill!(kkt.du_diag, zero(T))
    fill!(kkt.hess_callback, zero(T))
    fill!(kkt.l_lower, zero(T))
    fill!(kkt.u_lower, zero(T))
    fill!(kkt.l_diag, one(T))
    fill!(kkt.u_diag, one(T))
    fill!(nonzeros(kkt.hess_com), zero(T)) # so that mul! in the initial primal-dual solve has no effect
end

function MadCore.compress_jacobian!(kkt::K2rAuglagKKTSystem{T}) where T
    ns = length(kkt.ind_ineq)
    # Update values in COO matrix
    kkt.jac_raw.V[1:kkt.nnz_jac] .= @view kkt.jac_callback[1:kkt.nnz_jac]
    kkt.jac_raw.V[end-ns+1:end] .= -one(T)
    # Transfer to CSC
    MadCore.transfer!(kkt.jac_com, kkt.jac_raw, kkt.jac_csc_map)
end

function MadCore.compress_hessian!(kkt::K2rAuglagKKTSystem)
    nr = kkt.nr
    # Update values in COO matrix
    kkt.hess_raw.V[1:kkt.nnz_hess] .= @view kkt.hess_callback[1:kkt.nnz_hess]
    # Update ρ
    kkt.ρk .= @view kkt.hess_callback[kkt.nnz_hess+1:kkt.nnz_hess+nr]
    # Transfer to CSC
    MadCore.transfer!(kkt.hess_com, kkt.hess_raw, kkt.hess_csc_map)
end

function MadCore.jtprod!(y::AbstractVector, kkt::K2rAuglagKKTSystem, x::AbstractVector)
    nx, nr, ns = kkt.nx, kkt.nr, length(kkt.ind_ineq)
    mul!(kkt.buffer1, kkt.jac_com', x)
    # Unpack results
    y[1:nx] .= @view kkt.buffer1[1:nx]
    y[nx+1:nx+nr] .= x
    y[nx+nr+1:nx+nr+ns] .= @view kkt.buffer1[nx+1:nx+ns]
    return y
end

function MadCore.build_kkt!(kkt::K2rAuglagKKTSystem{T}) where T
    nx, nr, ns = kkt.nx, kkt.nr, length(kkt.ind_ineq)
    Σx = @view kkt.pr_diag[1:nx]
    Σr = @view kkt.pr_diag[nx+1:nx+nr]
    Σs = @view kkt.pr_diag[nx+nr+1:nx+nr+ns]
    kkt.θk .= one(T) ./ (kkt.ρk .+ Σr)
    kkt.du_diag_reduced .= .-kkt.θk
    kkt.pr_diag_reduced[1:nx] .= Σx
    kkt.pr_diag_reduced[nx+1:nx+ns] .= Σs
    MadCore.transfer!(kkt.aug_com, kkt.aug_raw, kkt.aug_csc_map)
end

function MadCore.solve_kkt!(kkt::K2rAuglagKKTSystem, w::MadCore.AbstractKKTVector)
    MadCore.reduce_rhs!(w.xp_lr, MadCore.dual_lb(w), kkt.l_diag, w.xp_ur, MadCore.dual_ub(w), kkt.u_diag)

    nx, nr, ns = kkt.nx, kkt.nr, length(kkt.ind_ineq)
    n, m = kkt.n, kkt.m

    θk = kkt.θk
    d = kkt.buffer3

    # Unpack right-hand-side
    w_ = MadCore.full(w)
    wx = view(w_, 1:nx)
    wr = view(w_, nx+1:nx+nr)
    ws = view(w_, nx+nr+1:nx+nr+ns)
    wy = view(w_, nx+nr+ns+1:nx+nr+ns+m)

    d[1:nx] .= wx
    d[nx+1:nx+ns] .= ws
    d[nx+ns+1:nx+ns+m] .= wy .- θk .* wr

    MadCore.solve_linear_system!(kkt.linear_solver, d)

    # Unpack solution
    copyto!(wx, 1, d, 1, nx)
    copyto!(ws, 1, d, nx+1, ns)
    copyto!(wy, 1, d, nx+ns+1, m)
    wr .= θk .* (wr .- wy)

    MadCore.finish_aug_solve!(kkt, w)
    return w
end

function mul!(w::MadCore.AbstractKKTVector{T}, kkt::K2rAuglagKKTSystem, v::MadCore.AbstractKKTVector, alpha = one(T), beta = zero(T)) where {T}
    n, m = kkt.n, kkt.m
    nx, nr, ns = kkt.nx, kkt.nr, length(kkt.ind_ineq)
    ρk = kkt.ρk
    # Unpack vector x
    vx = view(MadCore.full(v), 1:nx)
    vr = view(MadCore.full(v), nx+1:nx+nr)
    vs = view(MadCore.full(v), nx+nr+1:nx+nr+ns)
    vy = view(MadCore.full(v), nx+nr+ns+1:nx+nr+ns+m)
    # Unpack vector w
    wx = view(MadCore.full(w), 1:nx)
    wr = view(MadCore.full(w), nx+1:nx+nr)
    ws = view(MadCore.full(w), nx+nr+1:nx+nr+ns)
    wy = view(MadCore.full(w), nx+nr+ns+1:nx+nr+ns+m)

    # Load buffers to work in (x, s) space instead of (x, r, s)
    yp = kkt.buffer1
    yp[1:nx] .= beta .* wx
    yp[nx+1:nx+ns] .= beta .* ws
    xp = view(kkt.buffer3, 1:nx+ns)
    xp[1:nx] .= vx
    xp[nx+1:nx+ns] .= vs

    symul!(yp, kkt.hess_com, xp, alpha, one(T))
    mul!(yp, kkt.jac_com', vy, alpha, one(T))

    wx .= @view yp[1:nx]
    ws .= @view yp[nx+1:nx+ns]
    wr .= beta .* wr .+ alpha .* (ρk .* vr .+ vy)

    mul!(wy, kkt.jac_com, xp, alpha, beta)
    wy .+= alpha .* vr

    MadCore.kktmul!(w,v,kkt.reg,kkt.du_diag,kkt.l_lower,kkt.u_lower,kkt.l_diag,kkt.u_diag, alpha, beta)
    return w
end

