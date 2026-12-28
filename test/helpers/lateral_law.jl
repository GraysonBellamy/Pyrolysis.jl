# Decks under a lateral shrinkage law, shared by the tests of the law on meshes of two
# dimensions: a wood that chars, whose cross section follows a law of its conversion,
# on a line and on the sections that reduce to it.
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.States: state_length

# The law of the decks: the cross section falls to 0.7 of its start at full conversion.
lateral_law(χ) = 1.0 - 0.3 * χ

lateral_wood(; law = lateral_law) = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood,
            ρ_intrinsic = 1500.0,
            λ = 0.0,
            ρ = 500.0,
            c = 1500.0,
            k = 0.15,
            ε = 0.9,
        ),
        SolidComponent(
            :char,
            ρ_intrinsic = 1800.0,
            λ = 0.0,
            ρ = 150.0,
            c = 1100.0,
            k = 0.08,
            ε = 0.95,
        ),
        GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
    ),
    reactions = (
        Reaction(
            :pyrolysis,
            1 => (2, 3);
            A = 1e10,
            E = 1.5e5,
            h = -3e5,
            yields = (0.25, 0.75),
        ),
    ),
    lateral_shrinkage_law = law,
)

# The heated face: an imposed flux with reradiation and a film.
lateral_top(q = 5e4) =
    RadiativeFluxBC(q) + RadiativeBC(T_inf = 300.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)

# The line under the law over the node heights `z`, heated at its top.
lateral_line(z; tspan = (0.0, 1.0), law = lateral_law) = PyrolysisProblem(
    mesh = line_mesh(z),
    material = lateral_wood(; law),
    bc_set = BoundaryConditionSet(thermal = (top = lateral_top(), bottom = AdiabaticBC())),
    T_initial = z -> 600.0 + 2e4 * z,
    ξ_initial = [z -> 450.0 - 1e4 * z, z -> 15.0 + 1e3 * z, z -> 0.5],
    tspan = tspan,
)

# A mesh of quadrilaterals under the law, its fields those of the line along its second
# coordinate.
lateral_section(
    mesh;
    tspan = (0.0, 1.0),
    law = lateral_law,
    thermal = (top = lateral_top(),),
    symmetry = (),
) = PyrolysisProblem(
    mesh = mesh,
    material = lateral_wood(; law),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0 - 1e4 * x[2], x -> 15.0 + 1e3 * x[2], x -> 0.5],
    tspan = tspan,
)

# The node heights of the line of `N` cells, 0.01 m thick, finer towards its top.
lateral_heights(N) = [x[1] for x in stretched_mesh(0.01, N, N == 8 ? 1.1 : 1.05).positions]

# The radii between the `M` unequal rings of a meridian section 0.5 m across.
lateral_rings(M) =
    0.5 .* (M == 1 ? [0.0, 1.0] : M == 2 ? [0.0, 0.6, 1.0] : [0.0, 0.3, 0.6, 0.8, 1.0])

# The inner radius of the tube, the meridian section that does not reach its axis.
const TUBE_INNER_RADIUS = 0.004

# The line of `N` cells under the law and the section of `M` copies of it side by side:
# `:slab`, a planar box of copies 1 m wide; `:meridian`, the rings of a meridian section
# from its axis; `:tube`, the same rings from the tube's inner radius. Returns the two
# problems, the lateral coordinates `x` of the lines between the copies, each copy's
# volume `a` over the line's, and the plane `origin` the law shrinks the section towards:
# the middle of the slab, the axis of revolution of the other two.
function lateral_members(geometry::Symbol, N::Int, M::Int; tspan = (0.0, 1.0))
    z = lateral_heights(N)
    line = lateral_line(z; tspan)
    if geometry === :slab
        x = collect(0.0:1.0:M)
        return (;
            line,
            section = lateral_section(box_mesh(x, z); tspan),
            x,
            a = ones(M),
            origin = M / 2,
        )
    end
    x = geometry === :tube ? TUBE_INNER_RADIUS .+ lateral_rings(M) : lateral_rings(M)
    a = [π * (x[c+1]^2 - x[c]^2) for c = 1:M]
    section = lateral_section(box_mesh(x, z; coordinates = Cylindrical()); tspan)
    return (; line, section, x, a, origin = 0.0)
end

# Three states of the prepared line `cp` under the law whose every cell's conversion is
# off zero, so that at the consistent state the cross section is off its start and
# changes: the initial fields, a mixed reacting profile and a hot state. Cell `i` has
# given off `f + sin(i)/10` of its initial dry solid mass as dry gas, `f` a quarter, two
# fifths and three fifths of it. The algebraic unknowns are left for the consistent state.
function lateral_states(@nospecialize(cp))
    L, s = cp.def.layout, cp.def.setup
    n, V = n_cells(L), s.reference.volume
    function state(f, fields)
        u = copy(cp.u0)
        for i = 1:n
            u[history_index(L, i, 1)] = (f + 0.1 * sin(i)) * u[history_index(L, i, 2)]
            fields === nothing && continue
            T, ξ = fields(i)
            m = ntuple(j -> ξ[j] * V[i], 3)
            for j = 1:3
                u[mass_index(L, i, j)] = m[j]
            end
            u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T, m, i)
        end
        return u
    end
    mixed(i) = (450.0 + 300.0 * i / n, (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3))
    hot(i) = (950.0, (300.0, 40.0, 1.0))
    return (;
        initial = state(0.25, nothing),
        mixed = state(0.4, mixed),
        hot = state(0.6, hot),
    )
end

# The state `u1` of the prepared line `cp1` as a state of the prepared section `cp2` of
# copies of it, `member` holding the copies' `x`, `a` and `origin` as `lateral_members`
# returns them: every copy its line's masses, history and enthalpies times its `a` (a
# temperature unchanged), every node at its line node's height and its lateral distance
# from the origin stretched by `√(A/A₀)`, the area in the line's ratio to its start, and
# the line's lateral rate. The multipliers are left at zero.
function lateral_lift(u1, @nospecialize(cp1), @nospecialize(cp2), member)
    (; x, a, origin) = member
    L1, L2 = cp1.def.layout, cp2.def.layout
    N, M = n_cells(L1), length(a)
    e = energy_state(L2) isa EnthalpyState ? a : ones(M)
    u2 = zeros(state_length(L2))
    for l = 1:N, c = 1:M
        i = c + (l - 1) * M
        for j = 1:n_components(L1)
            u2[mass_index(L2, i, j)] = a[c] * u1[mass_index(L1, l, j)]
        end
        for k = 1:2
            u2[history_index(L2, i, k)] = a[c] * u1[history_index(L1, l, k)]
        end
        u2[energy_index(L2, i)] = e[c] * u1[energy_index(L1, l)]
    end
    ratio = u1[area_index(L1)] / cp1.def.setup.topology.cross_section
    for b = 1:(N+1), c = 1:(M+1)
        nd = c + (b - 1) * (M + 1)
        u2[position_index(L2, nd, 1)] = origin + (x[c] - origin) * sqrt(ratio)
        u2[position_index(L2, nd, 2)] = u1[position_index(L1, b)]
    end
    u2[area_index(L2)] = cp2.def.setup.topology.cross_section * ratio
    u2[lateral_rate_index(L2)] = u1[lateral_rate_index(L1)]
    return u2
end
