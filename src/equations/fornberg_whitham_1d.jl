@doc raw"""
    FornbergWhithamEquation1D(; split_form = true)

The dimensionless Fornberg-Whitham equation in one spatial dimension,
```math
u_t + \frac{1}{2}(u^2)_x + (I - \partial_x^2)^{-1}u_x = 0,
```
with periodic boundary conditions and constant coefficients.

For `split_form = true`, the SBP semidiscretization conserves the integral of
``u`` and, when the first- and second-derivative operators commute, the
quadratic invariant ``\int u^2/2\,dx`` represented by [`entropy`](@ref).
For `split_form = false`, the nonlinear flux is differentiated directly;
quadratic conservation is not guaranteed.

- Hendrik Ranocha, Dimitrios Mitsotakis and David I. Ketcheson (2020)
  A Broad Class of Conservative Numerical Methods for Dispersive Wave Equations,
  Section 4.2
  [DOI: 10.4208/cicp.OA-2020-0119](https://doi.org/10.4208/cicp.OA-2020-0119)
"""
struct FornbergWhithamEquation1D <: AbstractFornbergWhithamEquation1D{1, 1}
    split_form::Bool # whether to use a split-form or not
end

FornbergWhithamEquation1D(; split_form = true) = FornbergWhithamEquation1D(split_form)

varnames(::typeof(prim2prim), ::FornbergWhithamEquation1D) = ("u",)
varnames(::typeof(prim2cons), ::FornbergWhithamEquation1D) = ("u",)

@inline prim2cons(q, ::FornbergWhithamEquation1D) = q
@inline cons2prim(q, ::FornbergWhithamEquation1D) = q


function check_solver(::FornbergWhithamEquation1D, solver, boundary_conditions)
    if isnothing(solver.D2)
        throw(ArgumentError("The Fornberg-Whitham equation requires a second-derivative operator. Explicitly set `D2`."))
    end
end


# Build the interpolant once, rather than reading the profile at every node.
const _fw_traveling_wave_reference = let
    path = joinpath(@__DIR__, "..", "..", "data",
                    "fw_traveling_wave_init_c12_l80_N65536.txt")
    Base.include_dependency(path)
    profile = readdlm(path, Float64; comments = true)
    x = range(profile[1, 1], profile[end, 1]; length = size(profile, 1))
    itp = Interpolations.cubic_spline_interpolation(x, profile[:, 2];
                                                   extrapolation_bc = Interpolations.Periodic())
    (; itp, c = 1.2, xmin = first(x), xmax = last(x))
end

"""
    initial_condition_convergence_test(x, t, equations::FornbergWhithamEquation1D, mesh)

A numerically computed traveling wave with speed `c = 1.2` on the periodic
interval `[-80, 80]`, used in Section 4.2 of Ranocha, Mitsotakis, and Ketcheson
(2020). The reference profile is read from
`data/fw_traveling_wave_init_c12_l80_N65536.txt` from https://github.com/ranocha/Dispersive-wave-schemes-notebooks/tree/master 
and interpolated with a cubic spline. This is a numerical reference solution using Petviashvili's method.
"""
function initial_condition_convergence_test(x, t, equations::FornbergWhithamEquation1D, mesh)
    (; itp, c) = _fw_traveling_wave_reference
    x_min = _fw_traveling_wave_reference.xmin
    x_max = _fw_traveling_wave_reference.xmax
    if !(isapprox(xmin(mesh), x_min) && isapprox(xmax(mesh), x_max))
        throw(ArgumentError("The FW traveling-wave reference requires a mesh on [-80, 80]."))
    end
    x_shift = mod(x - c * t - x_min, x_max - x_min) + x_min
    return SVector(itp(x_shift))
end

"""
    initial_condition_manufactured(x, t, equations::FornbergWhithamEquation1D, mesh)

A smooth manufactured solution in combination with [`source_terms_manufactured`](@ref).
"""
function initial_condition_manufactured(x, t,
                                        equations::FornbergWhithamEquation1D,
                                        mesh)
    eta = exp(t / 2) * sinpi(2 * (x - t / 2))
    return SVector(eta)
end

"""
    source_terms_manufactured(q, x, t, equations::FornbergWhithamEquation1D)

A smooth manufactured solution in combination with [`initial_condition_manufactured`](@ref).
"""
function source_terms_manufactured(q, x, t,
                                  ::FornbergWhithamEquation1D)
    A = exp(t / 2)
    sin_theta = sinpi(2 * x - t)
    cos_theta = cospi(2 * x - t)

    s = (1 + 4 * pi^2) * A *
        (sin_theta / 2 - pi * cos_theta) +
        pi * (1 + 16 * pi^2) * A^2 * sinpi(4 * x - 2 * t) +
        2 * pi * A * cos_theta

    return SVector(s)
end

function create_cache(mesh, equations::FornbergWhithamEquation1D,
                      solver, initial_condition,
                      ::BoundaryConditionPeriodic,
                      RealT, uEltype)
    invImD2 = lu(I - sparse(solver.D2))
    u2 = zeros(uEltype, nnodes(mesh))
    u2_x = similar(u2)
    u_x = similar(u2)

    return (; invImD2, u2, u2_x, u_x, solver.D1, solver.D2)
end

# The split form conserves mass and the quadratic invariant for commuting
# periodic SBP operators (Ranocha, Mitsotakis, and Ketcheson, Section 4.2).
function rhs!(dq, q, t, mesh,
              equations::FornbergWhithamEquation1D,
              initial_condition, ::BoundaryConditionPeriodic,
              source_terms, solver, cache)
    (; invImD2, u2, u2_x, u_x) = cache
    u, = q.x
    du, = dq.x

    mul!(u_x, solver.D1, u)

    # linear part
    @.. du = -u_x
    calc_sources!(dq, q, t, source_terms, equations, solver)
    ldiv!(invImD2, du)

    # nonlinearity part
    @.. u2 = u^2
    mul!(u2_x, solver.D1, u2)

    if equations.split_form
        @.. du = du - (u2_x + u * u_x) / 3
    else
        @.. du = du - u2_x / 2
    end

    return nothing
end

@inline energy_total(q, ::FornbergWhithamEquation1D) =
    q[1]^2 / 2

@inline entropy(q, equations::FornbergWhithamEquation1D) =
    energy_total(q, equations)
