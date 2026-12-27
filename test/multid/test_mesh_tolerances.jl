using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: cell_extents, cell_corners
using Pyrolysis.States
using Pyrolysis.Integration: setup

# The absolute tolerances of a moving mesh's own unknowns, entry by entry against
# their rule written out: where a closure's multipliers move the mesh the positions
# and the multipliers take `reltol` whole, and where the node velocities are unknowns
# (a line, a prescribed mesh velocity) they take the mass tolerance's share of it,
# `reltol · threshold`.

const _HEAT_CAPACITY = 1000.0

# One inert solid of constant heat capacity: the tolerance vector is read at `setup`,
# and none of its entries needs a reaction.
_inert_problem(mesh; thermal = (top = AdiabaticBC(),)) = PyrolysisProblem(
    mesh = mesh,
    material = Material(
        name = :inert,
        components = (SolidComponent(:s, ρ = 800.0, c = _HEAT_CAPACITY, k = 0.3),),
    ),
    bc_set = BoundaryConditionSet(; thermal),
    T_initial = x -> 500.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 1.0),
)

# `n` intervals over `[0, L]`, each `q` times the one before, so that the cells around a
# node differ along every axis and the rule has to pick the smaller.
function _graded(L, n, q)
    w = q .^ (0:(n-1))
    return L .* vcat(0.0, cumsum(w)) ./ sum(w)
end

# The smallest initial extent along each axis of the cells around each node.
function _node_extents(cp)
    L, topo = cp.def.layout, cp.def.setup.topology
    x = cp.def.setup.reference.positions
    D = Pyrolysis.States.dimension(L)
    h = fill(Inf, D, n_nodes(L))
    for i = 1:n_cells(L)
        e = cell_extents(cell_corners(x, topo, i))
        for nd in topo.cells[i].nodes, k = 1:D
            h[k, nd] = min(h[k, nd], e[k])
        end
    end
    return h
end

# The tolerance vector of a problem of `_inert_problem` by its rule, every row of the
# state written: the positions `share · h`, `h` the node's smallest extent along the
# axis; the node velocities, where they are unknowns, `reltol · threshold · h` over the
# first step; the multipliers, where the state holds them, `share · e²` over the first
# step, `e` the cell's smallest extent; the masses and the history pair the mass
# tolerance of the cell's condensed mass; the deformation gradient `reltol`; the energy
# row the temperature tolerance or, in the enthalpy form, the enthalpy of that
# tolerance over the threshold's share of the condensed mass.
function _tolerances_by_rule(cp, share; reltol, abstol, threshold, time_scale)
    L, ref = cp.def.layout, cp.def.setup.reference
    D = Pyrolysis.States.dimension(L)
    h = _node_extents(cp)
    tol = fill(NaN, state_length(L))
    for nd = 1:n_nodes(L), k = 1:D
        tol[position_index(L, nd, k)] = share * h[k, nd]
        closure_unknowns(L) === :velocities &&
            (tol[velocity_index(L, nd, k)] = reltol * threshold * h[k, nd] / time_scale)
    end
    for i = 1:n_cells(L)
        closure_unknowns(L) === :multipliers &&
            (tol[multiplier_index(L, i)] = share * ref.thickness[i]^2 / time_scale)
        tol[mass_index(L, i, 1)] = ref.solid_mass[i] * reltol * threshold
        if has_history(L)
            for k = 1:2
                tol[history_index(L, i, k)] = ref.solid_mass[i] * reltol * threshold
            end
        end
        if has_deformation(L)
            for b = 1:D, a = 1:D
                tol[deformation_index(L, i, a, b)] = reltol
            end
        end
        c_ref = cp.m0[1, i] * _HEAT_CAPACITY / cp.m0[1, i]
        tol[energy_index(L, i)] =
            energy_state(L) isa TemperatureState ? abstol :
            threshold * ref.solid_mass[i] * c_ref * abstol
    end
    return tol
end

# The entries of `cp.abstol` that differ from the rule's in any bit.
_off(cp, expected) = findall(i -> cp.abstol[i] !== expected[i], eachindex(expected))

# The meshes a closure moves, each with the keywords that pose it and the count of its
# position and multiplier rows: a slab of 20 × 10 graded cells under the column closure
# with the history pair and the deformation gradient, and under the potential closure
# between slip walls; a box of 2 × 2 × 3 hexahedra under each; a meridian section from
# the axis under each.
function _closure_members()
    slab = box_mesh(_graded(0.02, 20, 1.05), _graded(0.01, 10, 1.2))
    box = box_mesh(_graded(0.02, 2, 1.5), _graded(0.02, 2, 0.7), _graded(0.01, 3, 1.3))
    section =
        box_mesh(_graded(0.02, 4, 1.4), _graded(0.01, 8, 0.85); coordinates = Cylindrical())
    walls = (:left => 1, :right => 1)
    walls3 = (:left => 1, :right => 1, :front => 2, :back => 2)
    return (
        (
            "slab, column",
            slab,
            (; closure = :column, history = true, deformation = true),
            462,
            200,
        ),
        ("slab, potential", slab, (; closure = :potential, slip = walls), 462, 200),
        ("hexahedra, column", box, (; closure = :column), 108, 12),
        ("hexahedra, potential", box, (; closure = :potential, slip = walls3), 108, 12),
        ("meridian, column", section, (; closure = :column), 90, 32),
        (
            "meridian, potential",
            section,
            (; closure = :potential, slip = (:right => 1,)),
            90,
            32,
        ),
    )
end

@testset "a mesh a closure moves holds its positions at reltol · h and its multipliers at reltol · h² over the first step: $(energy) form" for energy in
                                                                                                                                               (
    :temperature,
    :enthalpy,
)
    abstol, threshold = 1e-7, 2e-2
    for (name, mesh, keywords, positions, multipliers) in _closure_members(),
        reltol in (1e-6, 1e-8),
        time_scale in (0.01, 1e-3)

        cp = setup(
            _inert_problem(mesh);
            use_ale = true,
            energy_state = energy,
            reltol,
            abstol,
            threshold,
            time_scale,
            keywords...,
        )
        L = cp.def.layout
        D = Pyrolysis.States.dimension(L)
        @test closure_unknowns(L) === :multipliers
        @test (D * n_nodes(L), n_cells(L)) == (positions, multipliers)
        expected = _tolerances_by_rule(cp, reltol; reltol, abstol, threshold, time_scale)
        @test !any(isnan, expected)
        @test length(cp.abstol) == length(expected)
        # Every position's and every multiplier's entry, in every bit.
        h = _node_extents(cp)
        e = cp.def.setup.reference.thickness
        @test all(
            cp.abstol[position_index(L, nd, k)] === reltol * h[k, nd] for
            nd = 1:n_nodes(L), k = 1:D
        )
        @test all(
            cp.abstol[multiplier_index(L, i)] === reltol * e[i]^2 / time_scale for
            i = 1:n_cells(L)
        )
        # The cells around a node differ along every axis, so the rule picks one.
        @test all(k -> length(unique(view(h, k, :))) > 1, 1:D)
        # Every row of the state: the masses, the history pair, the deformation
        # gradient and the energy rows keep the threshold's share.
        @test _off(cp, expected) == Int[]
    end
end

# A graded line of 12 cells in each coordinate system, and the same carrying the
# history pair: the node velocities are the line's unknowns.
@testset "a moving line keeps the mass tolerance's share in its node rows: $(energy) form" for energy in
                                                                                               (
    :temperature,
    :enthalpy,
)
    reltol, abstol, threshold, time_scale = 1e-8, 1e-7, 2e-2, 1e-3
    for coordinates in (Planar(), Cylindrical(), Spherical())
        cp = setup(
            _inert_problem(
                line_mesh(_graded(0.01, 12, 1.2); coordinates);
                thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
            );
            use_ale = true,
            energy_state = energy,
            reltol,
            abstol,
            threshold,
            time_scale,
        )
        L = cp.def.layout
        @test closure_unknowns(L) === :velocities
        x = cp.def.setup.reference.positions
        n = n_cells(L)
        for nd = 1:(n+1)
            h = min(nd > 1 ? x[nd] - x[nd-1] : Inf, nd <= n ? x[nd+1] - x[nd] : Inf)
            @test cp.abstol[position_index(L, nd)] === reltol * threshold * h
            @test cp.abstol[velocity_index(L, nd)] === reltol * threshold * h / time_scale
        end
        expected = _tolerances_by_rule(
            cp,
            reltol * threshold;
            reltol,
            abstol,
            threshold,
            time_scale,
        )
        @test !any(isnan, expected)
        @test _off(cp, expected) == Int[]
    end
end

# A prescribed mesh velocity gives every node's velocity: the node velocities are the
# unknowns, as on a line, and the positions keep the share the velocities keep.
function _prescribed_tolerances(mesh, w, energy)
    abstol, threshold = 1e-7, 2e-2
    for reltol in (1e-6, 1e-8), time_scale in (0.01, 1e-3)
        cp = setup(
            _inert_problem(mesh);
            use_ale = true,
            correction = PrescribedCorrection(w),
            energy_state = energy,
            reltol,
            abstol,
            threshold,
            time_scale,
        )
        L = cp.def.layout
        @test closure_unknowns(L) === :velocities
        h = _node_extents(cp)
        @test all(
            cp.abstol[position_index(L, nd, k)] === reltol * threshold * h[k, nd] for
            nd = 1:n_nodes(L), k = 1:2
        )
        @test all(
            cp.abstol[velocity_index(L, nd, k)] ===
            reltol * threshold * h[k, nd] / time_scale for nd = 1:n_nodes(L), k = 1:2
        )
        @test all(k -> length(unique(view(h, k, :))) > 1, 1:2)
        expected = _tolerances_by_rule(
            cp,
            reltol * threshold;
            reltol,
            abstol,
            threshold,
            time_scale,
        )
        @test !any(isnan, expected)
        @test _off(cp, expected) == Int[]
    end
end

@testset "a prescribed mesh velocity of two dimensions keeps the mass tolerance's share in its node rows: $(energy) form" for energy in
                                                                                                                              (
    :temperature,
    :enthalpy,
)
    swirl(x, t) = 2e-4 * SVector(-(x[2] - 0.005), x[1] - 0.01) * cos(t)
    _prescribed_tolerances(
        box_mesh(_graded(0.02, 4, 1.3), _graded(0.01, 4, 0.8)),
        swirl,
        energy,
    )
    # On a meridian section the radial velocity vanishes on the axis.
    stir(x, t) = 1e-4 * SVector(x[1] * (x[2] - 0.005) / 2e-4, x[1] - 0.01) * sin(2π * t)
    _prescribed_tolerances(
        box_mesh(_graded(0.02, 4, 1.3), _graded(0.01, 4, 0.8); coordinates = Cylindrical()),
        stir,
        energy,
    )
end
