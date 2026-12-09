using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.States: state_length
using Pyrolysis.Assembly: residual!
using Pyrolysis.Integration: setup, integrate, consistent_state!

# A char-forming solid whose gas does not move, at reaction order `n`.
function _wood(; n = 1.0)
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
        n,
    )
    return Material(name = :wood, components = (virgin, char, gas), reactions = (rxn,))
end

_top() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)
const _Ξ = (z -> 450.0, z -> 15.0, z -> 0.5)
const _SLIP = (:left => 1, :right => 1)

# A 1 cm line of `n` cells heated on top.
_line(; n, material = _wood(), tend = 60.0) = PyrolysisProblem(
    mesh = uniform_mesh(0.01, n),
    material = material,
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = AdiabaticBC())),
    T_initial = z -> 300.0,
    ξ_initial = collect(_Ξ),
    tspan = (0.0, tend),
)

# The same line as `M` columns 1 m wide, the sides adiabatic.
_box(; n, M, material = _wood(), tend = 60.0) = PyrolysisProblem(
    mesh = box_mesh(
        collect(range(0.0, M; length = M + 1)),
        collect(range(0.0, 0.01; length = n + 1)),
    ),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _top(),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> f(x[2]) for f in _Ξ],
    tspan = (0.0, tend),
)

_cell(c, l, M) = c + (l - 1) * M
_node(a, b, M) = a + (b - 1) * (M + 1)

# Physical and trial states of the line: its start, a mixed reacting profile,
# a hot state, and the mixed profile with every differential unknown perturbed
# (the nodes by a twentieth of a cell, so they stay ordered).
function _states(cp)
    L = cp.def.layout
    n = n_cells(L)
    s = cp.def.setup
    V = s.reference.volume
    cell(T, ξ) = begin
        u = copy(cp.u0)
        for i = 1:n
            m = Tuple(ξ(i) .* V[i])
            for j in eachindex(m)
                u[mass_index(L, i, j)] = m[j]
            end
            u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T(i), m, i)
        end
        u
    end
    mixed() = cell(
        i -> 450.0 + 300.0 * i / n,
        i -> (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3),
    )
    perturbed = mixed()
    for k in eachindex(perturbed)
        is_differential(L)[k] && (perturbed[k] *= 1 + 0.2 * sin(k))
    end
    if is_moving(L)
        h = minimum(s.reference.thickness)
        for nd = 1:n_nodes(L)
            r = position_index(L, nd)
            perturbed[r] = cp.u0[r] + 0.05h * sin(nd)
        end
    end
    return (;
        start = copy(cp.u0),
        mixed = mixed(),
        hot = cell(i -> 950.0, i -> (300.0, 40.0, 1.0)),
        perturbed,
    )
end

# A state of the line as a state of the box: every column a copy, each level's
# nodes at the line's node.
function _lift(u1, cp1, cp2, M)
    L1, L2 = cp1.def.layout, cp2.def.layout
    u2 = copy(cp2.u0)
    N = n_cells(L1)
    for l = 1:N, c = 1:M
        i = _cell(c, l, M)
        for j = 1:n_components(L1)
            u2[mass_index(L2, i, j)] = u1[mass_index(L1, l, j)]
        end
        u2[energy_index(L2, i)] = u1[energy_index(L1, l)]
    end
    if is_moving(L2)
        for b = 1:(N+1), a = 1:(M+1)
            u2[position_index(L2, _node(a, b, M), 2)] = u1[position_index(L1, b)]
        end
    end
    return u2
end

# The box's rows against the line's at each state, every row kind within
# 1e-12 of its largest entry: the masses and energies of every cell, and on a
# moving mesh the vertical position rows of every node (the node velocities of
# the consistent closure unknowns).
function _same_rows(cp1, cp2, M)
    L1, L2 = cp1.def.layout, cp2.def.layout
    N = n_cells(L1)
    for (name, state) in pairs(_states(cp1))
        @testset "$name" begin
            u1 = copy(state)
            is_moving(L1) && consistent_state!(u1, cp1.def, cp1.ws, 0.5)
            u2 = _lift(u1, cp1, cp2, M)
            is_moving(L2) && consistent_state!(u2, cp2.def, cp2.ws, 0.5)
            d1 = zeros(state_length(L1))
            d2 = zeros(state_length(L2))
            residual!(d1, u1, cp1.def, 0.5, cp1.ws)
            residual!(d2, u2, cp2.def, 0.5, cp2.ws)
            @test all(isfinite, d2)
            rows = Dict{Symbol,Vector{Tuple{Float64,Float64}}}()
            put!(kind, a, b) = push!(get!(rows, kind, Tuple{Float64,Float64}[]), (a, b))
            for l = 1:N, c = 1:M
                i = _cell(c, l, M)
                for j = 1:n_components(L1)
                    put!(:mass, d1[mass_index(L1, l, j)], d2[mass_index(L2, i, j)])
                end
                put!(:energy, d1[energy_index(L1, l)], d2[energy_index(L2, i)])
            end
            if is_moving(L2)
                for b = 1:(N+1), a = 1:(M+1)
                    put!(
                        :position,
                        d1[position_index(L1, b)],
                        d2[position_index(L2, _node(a, b, M), 2)],
                    )
                end
            end
            for (kind, p) in rows
                scale = maximum(abs(a) for (a, _) in p)
                @test maximum(abs(a - b) for (a, b) in p) <= 1e-12 * scale
            end
        end
    end
end

_rot(θ) = @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)]
_anisotropic(θ) = _rot(θ) * (@SMatrix [4.0 0.0; 0.0 1.0]) * _rot(θ)'

# A 2 cm × 1 cm slab, distorted smoothly inside a fixed outline, heated on top.
_inside(x::SVector{2}) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)
_example() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 4);
        transform = _inside,
    ),
    material = _wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
)

@testset "the 2D example through solve, fixed, with a tensor: $(energy) form" for energy in
                                                                                  (
    :temperature,
    :enthalpy,
)
    problem = _example()
    tensor = x -> _anisotropic(0.4)
    sol = solve(problem; energy_state = energy, tensor, dt = 1e-3)
    @test sol.retcode === :Success
    @test sol.t[end] == problem.tspan[2]
    @test all(isfinite, sol.T)
    # `solve` hands the tensor to `setup` as it is.
    cp = setup(problem; energy_state = energy, tensor, time_scale = 1e-3)
    @test integrate(cp; dt = 1e-3).T == sol.T
    @test solve(problem; energy_state = energy, dt = 1e-3).T != sol.T
end

@testset "a line refuses slip and tensor by name and takes only its balance rows" begin
    line = _line(n = 4, tend = 1.0)
    @test_throws "`slip` applies to meshes of two or three dimensions" solve(
        line;
        use_ale = true,
        slip = (:top => 1,),
    )
    @test_throws "`tensor` applies to meshes of two or three dimensions" solve(
        line;
        tensor = x -> 1.0,
    )
    @test_throws "a line's mesh moves by its balance rows" solve(
        line;
        use_ale = true,
        closure = :potential,
    )
    a = solve(line; use_ale = true)
    b = solve(line; use_ale = true, closure = :balance)
    @test a.T == b.T
    @test a.z == b.z
end

@testset "a second-order reaction on N×M against the line: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    material = _wood(n = 2.0)
    @testset "fixed, M = $M" for M in (1, 2)
        cp1 = setup(_line(n = 8; material); energy_state = energy)
        cp2 = setup(_box(n = 8, M = M; material); energy_state = energy)
        _same_rows(cp1, cp2, M)
    end
    @testset "moving, M = $M, slip walls" for M in (1, 2)
        cp1 = setup(_line(n = 8; material); energy_state = energy, use_ale = true)
        cp2 = setup(
            _box(n = 8, M = M; material);
            energy_state = energy,
            use_ale = true,
            slip = _SLIP,
        )
        _same_rows(cp1, cp2, M)
    end
    @testset "moving, one column, balance rows" begin
        cp1 = setup(_line(n = 8; material); energy_state = energy, use_ale = true)
        cp2 = setup(
            _box(n = 8, M = 1; material);
            energy_state = energy,
            use_ale = true,
            closure = :balance,
        )
        _same_rows(cp1, cp2, 1)
    end
    # After integration on a fixed mesh, from a first step long enough that its
    # error estimate is not round-off: the line's steps and temperatures.
    saveat = collect(0.0:10.0:60.0)
    s1 = solve(_line(n = 20; material); energy_state = energy, saveat, dt = 0.1)
    @test s1.retcode === :Success
    @testset "integrated, fixed, M = $M" for M in (1, 2)
        s2 = solve(_box(n = 20, M = M; material); energy_state = energy, saveat, dt = 0.1)
        @test s2.retcode === :Success
        @test s2.t == s1.t
        @test s2.statistics.accepted == s1.statistics.accepted
        @test s2.statistics.rejected == s1.statistics.rejected
        @test maximum(
            abs(s2.T[_cell(c, l, M), k] - s1.T[l, k]) for
            l = 1:20, c = 1:M, k in eachindex(s1.t)
        ) <= 1e-8
    end
end
