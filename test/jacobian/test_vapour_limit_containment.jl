"""The colored Jacobian of a material whose reactions carry vapour-pressure
limits, with liquid water condensing in its pores: under lumped and dusty-gas
transport, on fixed and moving meshes in both energy forms, its pattern contains
the dense Jacobian's nonzeros and it equals the dense Jacobian per entry. On the
fixed mesh the dense Jacobian also equals central differences. The limits read
the vapour and, through the pore fraction, every condensed mass of their
cell."""

using Test
using ForwardDiff
using SparseArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian
using Pyrolysis.Integration: setup
using Pyrolysis.Materials: R_GAS

# The state of `cp` with cell temperatures `T(i)` and concentrations `ξ(i)`
# [kg/m³]; every other unknown as at the start.
function _cell_state(cp, T, ξ)
    u = copy(cp.u0)
    layout = cp.def.layout
    V = cp.def.setup.reference.volume
    for i = 1:n_cells(layout)
        m = Tuple(ξ(i) .* V[i])
        for j in eachindex(m)
            u[mass_index(layout, i, j)] = m[j]
        end
        u[energy_index(layout, i)] =
            energy_state_value(energy_state(layout), cp.def.setup, T(i), m, i)
    end
    return u
end

# The pattern contains the dense Jacobian's nonzeros and the colored Jacobian
# equals it per entry, at a state where the residual is finite. Returns the
# dense Jacobian.
function _contained(cp, u; t = 1.0)
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    du = zeros(length(u))
    residual!(du, u, def, t, ws)
    @test all(isfinite, du)
    Jd = dense_jacobian(def, ws, u, t)
    @test all(isfinite, Jd)
    @test isempty(missing_entries(Jd, cj.pattern))
    J = jacobian!(jac_prototype(cj), cj, u, t)
    @test same_structure(J, cj.pattern)
    @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
    return Jd
end

# Central differences of the residual over every column, the step a fixed
# fraction of each unknown: a trace of vapour, 1e-7 kg in a cell, needs a step
# far below any absolute floor to resolve the curvature of (p/p_eq)^n. A mass
# step is at least 1e-11 of its cell's solid mass, so that in the enthalpy form
# it moves the temperature recovered from the cell's inventory by many units of
# round-off.
function _central_difference_jacobian(cp, u; t = 1.0)
    layout = cp.def.layout
    steps = [iszero(x) ? 1e-9 : 1e-6 * abs(x) for x in u]
    for i = 1:n_cells(layout), k in eachindex(cp.def.setup.material.components)
        j = mass_index(layout, i, k)
        steps[j] = max(steps[j], 1e-11 * cp.def.setup.reference.solid_mass[i])
    end
    J = zeros(length(u), length(u))
    du_p, du_m, v = similar(u), similar(u), copy(u)
    for j in eachindex(u)
        h = steps[j]
        v[j] = u[j] + h
        residual!(du_p, v, cp.def, t, cp.ws)
        v[j] = u[j] - h
        residual!(du_m, v, cp.def, t, cp.ws)
        J[:, j] .= (du_p .- du_m) ./ (2h)
        v[j] = u[j]
    end
    return J
end

# A gypsum board: two dehydration steps limited with orders and a direct step
# limited plainly, all on the steam the free water condenses from.
function _gypsum(transport)
    dh = SolidComponent(
        :DH;
        ρ = 526.0,
        ρ_intrinsic = 2320.0,
        c = 1100.0,
        k = 0.16,
        λ = 1e-7,
        κ = 5e-14,
    )
    hh = SolidComponent(
        :HH;
        ρ = 447.0,
        ρ_intrinsic = 2630.0,
        c = 900.0,
        k = 0.1,
        λ = 2e-6,
        κ = 8e-14,
    )
    ah = SolidComponent(
        :AH;
        ρ = 421.0,
        ρ_intrinsic = 2580.0,
        c = 800.0,
        k = 0.1,
        λ = 2e-6,
        κ = 8e-14,
    )
    water =
        LiquidComponent(:WATER; ρ = 1e6, ρ_intrinsic = 1000.0, c = 4180.0, k = 0.6, κ = 0.0)
    vapour = GaseousComponent(:VAPOUR; M = 0.018, c = 2000.0, k = 0.025)
    n2 = GaseousComponent(:N2; M = 0.028, c = 1040.0, k = 0.026)
    a1, a2 = log(101325) + 6539 / 372.68, log(101325) + 6940 / 427.10
    arrhenius(T_k, E) = (A = 1e-3 * exp(E / (R_GAS * T_k)), E = E)
    reactions = (
        Reaction(
            :hemihydrate,
            :DH => (:HH, :VAPOUR);
            arrhenius(383.5, 162e3)...,
            h = 4.4e5,
            yields = (0.85, 0.15),
            T_min = 300.0,
            limit = VapourPressureLimit(
                :VAPOUR;
                a = a1,
                b = 6539.0,
                pressure_order = 0.49,
                equilibrium_order = 0.46,
                p_floor = 180.0,
            ),
        ),
        Reaction(
            :anhydrite,
            :HH => (:AH, :VAPOUR);
            arrhenius(379.3, 101.7e3)...,
            h = 1.7e5,
            yields = (0.94, 0.06),
            T_min = 300.0,
            limit = VapourPressureLimit(
                :VAPOUR;
                a = a2,
                b = 6940.0,
                pressure_order = 0.84,
                equilibrium_order = 1.0,
                p_floor = 3190.0,
            ),
        ),
        Reaction(
            :direct,
            :DH => (:AH, :VAPOUR);
            arrhenius(408.3, 274e3)...,
            h = 6e5,
            yields = (0.80, 0.20),
            T_min = 300.0,
            limit = VapourPressureLimit(:VAPOUR; a = 0.75a1 + 0.25a2, b = 6639.25),
        ),
    )
    return Material(
        name = :gypsum,
        components = (dh, hh, ah, water, vapour, n2),
        reactions = reactions,
        phase_changes = (
            PhaseChange(
                :condensation,
                :WATER => :VAPOUR;
                activity = FreeLiquid(),
                sorbents = (:DH, :HH, :AH),
                exchange_rate = 1e3,
            ),
        ),
        gas_transport = transport,
        gas_viscosity = SutherlandProperty(1.227e-5, 373.15, 1064.0),
    )
end

const _transports = (
    lumped = LumpedTransfer(),
    dusty = DustyGas(;
        tortuosity = 3.0,
        D_ref = 2.58e-5,
        T_ref = 298.15,
        P_ref = 101325.0,
        pore_diameter = 1e-6,
    ),
)

_gypsum_column(transport, n) = PyrolysisProblem(
    mesh = uniform_mesh(0.01, n),
    material = _gypsum(transport),
    bc_set = BoundaryConditionSet(
        thermal = (top = HeatFluxBC(50e3), bottom = AdiabaticBC()),
    ),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 526.0, z -> 0.0, z -> 0.0, z -> 0.0, z -> 1e-4, z -> 0.65],
    tspan = (0.0, 100.0),
)

# Steam on both sides of the floors with and without liquid in the pores, steam
# below every floor, a wet cell near saturation, and water and vapour at trace
# levels of either sign.
function _gypsum_states(cp)
    n = n_cells(cp.def.layout)
    φ0 = 1 - 526 / 2320
    ξ_vapour(p, T, φ) = p * φ * 0.018 / (R_GAS * T)
    T_ramp(i) = 330.0 + 90.0 * i / n
    p_ramp(i) = 60.0 * 1000^((i - 1) / (n - 1))
    ramp(water) = _cell_state(
        cp,
        T_ramp,
        i -> (
            526.0 * (1 - 0.6i / n),
            300.0 * i / n,
            50.0 * i / n,
            water(i),
            ξ_vapour(p_ramp(i), T_ramp(i), φ0 - 0.01),
            0.6,
        ),
    )
    return (;
        u0 = cp.u0,
        mixed = ramp(i -> isodd(i) ? 0.0 : 8.0),
        wet = ramp(i -> isodd(i) ? 2.0 : 8.0),
        below = _cell_state(
            cp,
            i -> 370.0 + 5i,
            i -> (500.0, 20.0, 0.0, 0.0, ξ_vapour(100.0, 370.0 + 5i, φ0), 0.6),
        ),
        liquid = _cell_state(
            cp,
            i -> 368.0,
            i -> (450.0, 60.0, 5.0, 20.0, ξ_vapour(80e3, 368.0, φ0 - 0.03), 0.3),
        ),
        trace = _cell_state(
            cp,
            i -> 380.0,
            i -> (
                500.0,
                10.0,
                0.0,
                (isodd(i) ? -1 : 1) * 1e-9,
                (iseven(i) ? -1 : 1) * 1e-9,
                0.6,
            ),
        ),
    )
end

@testset "vapour-pressure limits, $(transport) transport: $(moving ? "moving" : "fixed") mesh, $(energy) form" for transport in
                                                                                                                   keys(
        _transports,
    ),
    moving in (false, true),
    energy in (:temperature, :enthalpy)

    cp = setup(
        _gypsum_column(_transports[transport], 8);
        energy_state = energy,
        use_ale = moving,
    )
    layout = cp.def.layout
    states = _gypsum_states(cp)
    for (state, u) in pairs(states)
        @testset "$state" begin
            Jd = _contained(cp, u)
            if state === :wet
                # the steps' rows reach the cell's vapour and, through the pore
                # fraction, its water
                i = 4
                dh, water, vapour = mass_index(layout, i, 1),
                mass_index(layout, i, 4),
                mass_index(layout, i, 5)
                @test Jd[dh, vapour] != 0
                @test Jd[dh, water] != 0
            end
        end
    end
    # the dense Jacobian against central differences
    if !moving
        for state in (:wet, :liquid)
            @testset "central differences, $state" begin
                u = states[state]
                Jd = dense_jacobian(cp.def, cp.ws, u, 1.0)
                @test compare_entries(Jd, _central_difference_jacobian(cp, u); rtol = 1e-6).passed
            end
        end
    end
end
