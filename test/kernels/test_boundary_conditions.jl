using Test
using Logging
using ForwardDiff
using Pyrolysis
using Pyrolysis.Materials: SURFACE_ABSORPTION, RADIATIVE_TRANSFER
using Pyrolysis.Materials: STEFAN_BOLTZMANN, T_PROPERTY_MAX, R_GAS
using Pyrolysis.Physics: TransportFailure
using Pyrolysis.BoundaryConditions: BoundaryState, solve_boundary_temperature!
using Pyrolysis.Meshes: boundary_faces
using Pyrolysis.States
using Pyrolysis.Kernels: ThermalBoundaryKernel, find_kernel
using Pyrolysis.Kernels: RadiativeTransferKernel, MirrorBack, OpenBack, incoming_radiation
using Pyrolysis.Kernels: entry_face
using Pyrolysis.Assembly: residual!, buffers
using Pyrolysis.Integration
using Pyrolysis.Integration: setup

# A synthetic 40%-porous transporting matrix with emissivity and absorption.
function _bc_material(; α::Real = 0.0)
    solid = SolidComponent(
        :solid,
        ρ = 600.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        α = α,
        λ = 1e-5,
        φ = 0.4,
    )
    gas = GaseousComponent(:gas, M = 0.05, c = 1200.0, k = 0.03)
    return Material(name = :bc, components = (solid, gas), reactions = ())
end

_bc_problem(bc; n = 6, tspan = (0.0, 1.0), α = 0.0, kwargs...) = PyrolysisProblem(;
    mesh = uniform_mesh(0.01, n),
    material = _bc_material(; α),
    bc_set = bc,
    tspan = tspan,
    kwargs...,
)

@testset "the residual carries no surface-balance state between evaluations" begin
    bc = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(50e3) +
                  RadiativeBC(T_inf = 300.0) +
                  ConvectiveBC(h = 10.0, T_inf = 300.0),
            bottom = AdiabaticBC(),
        ),
        mass = (
            top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
            bottom = ImpermeableBC(),
        ),
    )
    # On a fixed and on a moving mesh.
    for energy in (:temperature, :enthalpy), use_ale in (false, true)
        cp = setup(_bc_problem(bc); energy_state = energy, use_ale)
        fresh = setup(_bc_problem(bc); energy_state = energy, use_ale)
        layout = cp.def.layout
        u = copy(cp.u0)
        for i = 1:6
            u[mass_index(layout, i, 2)] = 1e-4 * i
        end
        du_fresh = zeros(length(u))
        residual!(du_fresh, u, fresh.def, 0.0, fresh.ws)
        @test all(isfinite, du_fresh)
        du = zeros(length(u))
        for wild in (-9.1e40, NaN)
            u_wild = copy(u)
            u_wild[energy_index(layout, 6)] = wild
            du_wild = similar(u)
            if isnan(wild)
                @test_throws TransportFailure residual!(du_wild, u_wild, cp.def, 0.0, cp.ws)
            else
                residual!(du_wild, u_wild, cp.def, 0.0, cp.ws)
            end
            residual!(du, u, cp.def, 0.0, cp.ws)
            @test all(isfinite, du)
            @test isapprox(du, du_fresh; rtol = 1e-12)
        end
    end
end

@testset "the surface balance reads the trial clamp: no clamp, no warning, finite derivatives" begin
    material = _bc_material()
    k, d = 0.15, 1e-3
    # The face temperature from the cell temperature `T_cell`.
    function face(bc, T_cell; J = (0.0, 0.0))
        state = BoundaryState(300.0, 0.0, 0.0, 300.0, k, d, false, 0)
        return solve_boundary_temperature!(
            state,
            T_cell,
            k,
            d,
            bc,
            material,
            J,
            0.0,
            0.9;
            trial = trial_temperature,
        )
    end
    # An incident flux the hottest admissible surface cannot reradiate: the
    # balance has no root in the property bracket.
    hot = RadiativeFluxBC(1e7) + RadiativeBC(T_inf = 300.0)
    q_max = 0.9 * 1e7 - 0.9 * STEFAN_BOLTZMANN * (T_PROPERTY_MAX^4 - 300.0^4)
    r = @test_logs min_level = Logging.Warn face(hot, 2500.0)
    @test r.T_s ≈ 2500 + q_max * d / k rtol = 1e-10
    @test r.q_conducted ≈ q_max rtol = 1e-10
    # Beyond the bracket the condition is constant, so the face follows the
    # cell one for one.
    @test ForwardDiff.derivative(T -> face(hot, T).T_s, 2500.0) ≈ 1 rtol = 1e-12
    # A NaN cell temperature: a NaN face, no warning.
    @test_throws TransportFailure face(hot, NaN)
    # Through the residual: a trial state far outside the bracket neither
    # clamps nor warns.
    bc = BoundaryConditionSet(
        thermal = (top = hot, bottom = AdiabaticBC()),
        mass = (
            top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
            bottom = ImpermeableBC(),
        ),
    )
    cp = setup(_bc_problem(bc))
    for wild in (1e5, -1e5, NaN)
        u = copy(cp.u0)
        u[energy_index(cp.def.layout, 6)] = wild
        du = similar(u)
        if isnan(wild)
            @test_throws TransportFailure residual!(du, u, cp.def, 0.0, cp.ws)
        else
            @test_logs min_level=Logging.Warn residual!(du, u, cp.def, 0.0, cp.ws)
            @test all(isfinite, du)
        end
    end
end

@testset "an ambient gas enters a gas-free column through a film condition" begin
    bc = BoundaryConditionSet(
        thermal = (top = HeatFluxBC(0.0), bottom = AdiabaticBC()),
        mass = (
            top = AmbientGasBC(
                GasReservoir(P = 1e5, T = 400.0, mole_fractions = (gas = 1.0,));
                film = MassTransferFilm(0.05),
            ),
            bottom = ImpermeableBC(),
        ),
    )
    problem = _bc_problem(bc; T_initial = z -> 400.0, ξ_initial = [z -> 400.0, z -> 0.0])
    cp = setup(problem)
    layout = cp.def.layout
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    @test du[mass_index(layout, 6, 2)] > 0
    @test all(i -> du[mass_index(layout, i, 1)] == 0, 1:6)
    ds, c = buffers(cp.ws, cp.def, Float64)
    @test all(iszero, c.F_mass[1, :])
    # A pure-gas film transmits bulk flow for every diffusion conductance.
    # The pore wall resistance gives M Λ P/(R T d) at this vacuum start.
    top=only(boundary_faces(cp.def.setup.topology, :top))
    A=ds.geometry.face_area[top]
    expected=-0.05*1e-5*1e5/(R_GAS*400*(0.01/12))
    @test c.F_mass[2, top]≈expected rtol=1e-12
    @test du[mass_index(layout, 6, 2)]≈-A*expected rtol=1e-12
    u=copy(cp.u0)
    for i = 1:6
        u[mass_index(layout, i, 2)]=-1e-12*ds.V[i]
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    @test c.F_mass[2, top]≈expected rtol=1e-9
    for use_ale in (false, true)
        sol=Integration.solve(problem; use_ale)
        @test sol.retcode===:Success
        @test sol.boundary_mass_flux[:top][1]≈expected rtol=1e-12
    end

end

@testset "mass leaving through both faces closes against the inventories" begin
    bc = BoundaryConditionSet(
        thermal = (top = HeatFluxBC(0.0), bottom = AdiabaticBC()),
        mass = (
            top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
            bottom = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
        ),
    )
    problem = _bc_problem(
        bc;
        tspan = (0.0, 40.0),
        T_initial = z -> 400.0,
        ξ_initial = [z -> 400.0, z -> 1.0],
        output_times = collect(0.0:0.01:40.0),
    )
    sol = Integration.solve(problem; reltol = 1e-8, abstol = 1e-10)
    @test sol.retcode === :Success
    m = vec(sum(sol.m; dims = (1, 2)))
    lost = m[1] - m[end]
    @test lost > 0
    # Both faces vent: the bottom flux is outward too and, in the symmetric
    # start, as large as the top one.
    out = sol.boundary_mass_flux[:top] .+ sol.boundary_mass_flux[:bottom]
    @test sol.boundary_mass_flux[:bottom][2] ≈ sol.boundary_mass_flux[:top][2] rtol = 1e-6
    t = sol.t
    ∫out = sum(0.5 * (out[i] + out[i+1]) * (t[i+1] - t[i]) for i = 1:(length(t)-1))
    @test ∫out ≈ lost rtol = 1e-3
    # The mass-loss rate counts both faces (unit cross section).
    @test sol.mass_loss_rate ≈ out rtol = 1e-12
end

@testset "a prescribed face temperature is the reported surface temperature" begin
    bc = BoundaryConditionSet(
        thermal = (top = DirichletThermalBC(600.0), bottom = AdiabaticBC()),
        mass = (
            top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
            bottom = ImpermeableBC(),
        ),
    )
    sol = Integration.solve(
        _bc_problem(bc; tspan = (0.0, 5.0), output_times = [0.0, 2.5, 5.0]),
    )
    @test sol.retcode === :Success
    @test all(==(600.0), sol.surface_T)
    # The face's net flux is the conducted one: finite, and into the column
    # from its 300 K start.
    @test all(isfinite, sol.extras.surface_heat_flux_net)
    @test sol.extras.surface_heat_flux_net[2] > 0
end

# An isothermal slab of emissive power B and optical thickness τ_L behind a
# gray exposed face of emissivity ε, a mirror at its back, facing diffuse
# radiation Q: the rows are exact across each cell, so the net intake is the
# closed form ε(Q − B)(1 − t²)/(1 − (1 − ε)t²), t = e^{−Dτ_L}, on any mesh,
# and zero with q⁻ = q⁺ = B when Q = B. Several diffuse members add.
@testset "radiative transfer: an isothermal slab facing diffuse radiation" begin
    ε, B, τ_L, L, n = 0.8, 1e4, 0.1, 0.01, 10
    T_B = (B / STEFAN_BOLTZMANN)^(1 / 4)
    solid = SolidComponent(
        :solid,
        ρ = 600.0,
        c = 1500.0,
        k = 0.15,
        ε = ε,
        α = τ_L / (600.0 * L),
    )
    mat = Material(name = :gray, components = (solid,), reactions = ())
    function intake(top)
        p = PyrolysisProblem(
            mesh = stretched_mesh(L, n, 1.2),
            material = mat,
            bc_set = BoundaryConditionSet(thermal = (top = top, bottom = AdiabaticBC())),
            T_initial = z -> T_B,
            tspan = (0.0, 1.0),
        )
        cp = setup(p; radiation_model = RADIATIVE_TRANSFER)
        du = zeros(length(cp.u0))
        residual!(du, cp.u0, cp.def, 0.0, cp.ws)
        ds, c = buffers(cp.ws, cp.def, Float64)
        e = n + 1
        @test sum(c.S_energy) / ds.geometry.face_area[e] ≈ ds.q[1, e] - ds.q[2, e] rtol =
            1e-12
        return ds, ds.q[1, e] - ds.q[2, e]
    end
    t = exp(-1.5τ_L)
    B_cell = STEFAN_BOLTZMANN * T_B^4
    Q = 2e4
    _, q = intake(RadiativeFluxBC(1.2e4) + RadiativeFluxBC(0.8e4))
    @test q ≈ ε * (Q - B_cell) * (1 - t^2) / (1 - (1 - ε) * t^2) rtol = 1e-12
    @test round(q; digits = 1) == 2434.1
    ds, q = intake(RadiativeBC(T_inf = T_B))
    @test abs(q) <= 1e-12 * B
    @test maximum(abs, ds.q .- B_cell) <= 1e-12 * B
end

# The same slab facing surroundings at its own temperature and a collimated
# heater q entering at the absorptivity a: the thermal field alone is in
# equilibrium, so the slab gains what the beam leaves behind. The beam reaches
# the mirror attenuated by T_c = e^{−τ_L} and joins q⁺ there; of that diffuse
# flux ε t escapes per crossing and (1 − ε) t² returns, so the net intake is
# a q [1 − ε t T_c/(1 − (1 − ε)t²)]. Under surface absorption the distribution
# changes nothing.
@testset "radiative transfer: a collimated heater through an isothermal slab" begin
    ε, B, τ_L, L, n, a, q = 0.8, 1e4, 0.1, 0.01, 10, 0.6, 2e4
    T_B = (B / STEFAN_BOLTZMANN)^(1 / 4)
    solid = SolidComponent(
        :solid,
        ρ = 600.0,
        c = 1500.0,
        k = 0.15,
        ε = ε,
        α = τ_L / (600.0 * L),
    )
    mat = Material(name = :gray, components = (solid,), reactions = ())
    problem(top) = PyrolysisProblem(
        mesh = stretched_mesh(L, n, 1.2),
        material = mat,
        bc_set = BoundaryConditionSet(thermal = (top = top, bottom = AdiabaticBC())),
        T_initial = z -> T_B,
        tspan = (0.0, 1.0),
    )
    heater = RadiativeFluxBC(q; absorptivity = a, distribution = Collimated())
    cp = setup(
        problem(heater + RadiativeBC(T_inf = T_B));
        radiation_model = RADIATIVE_TRANSFER,
    )
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    ds, c = buffers(cp.ws, cp.def, Float64)
    e = n + 1
    gained = sum(c.S_energy) / ds.geometry.face_area[e]
    t, T_c = exp(-1.5τ_L), exp(-τ_L)
    @test gained ≈ a * q * (1 - ε * t * T_c / (1 - (1 - ε) * t^2)) rtol = 1e-12
    @test round(gained; digits = 1) == 3223.1
    @test ds.q[3, e] ≈ a * q rtol = 1e-14
    @test ds.q[3, 1] ≈ a * q * T_c rtol = 1e-12
    # A beam-only exposed face faces surroundings at 0 K.
    @test incoming_radiation(heater, 0.0) == 0
    @test radiation_rows(
        setup(problem(heater); radiation_model = RADIATIVE_TRANSFER).def.layout,
    ) == 3
    for distribution in (Collimated(), Cone(0.2, 1.2))
        bc(d) =
            RadiativeFluxBC(q; absorptivity = a, distribution = d) +
            RadiativeBC(T_inf = 300.0)
        rate(d) = begin
            sa = setup(problem(bc(d)); radiation_model = SURFACE_ABSORPTION)
            r = zeros(length(sa.u0))
            residual!(r, sa.u0, sa.def, 0.0, sa.ws)
            r
        end
        @test rate(distribution) == rate(Diffuse())
    end
end

# Under radiative transfer the radiation enters and leaves through the
# exposed face, a gray interface at its cell's emissivity, and the back is a
# mirror unless its condition has a radiative member.
@testset "radiative transfer: the face rules" begin
    convective = ConvectiveBC(h = 10.0, T_inf = 300.0)
    rt(problem) = setup(problem; radiation_model = RADIATIVE_TRANSFER)
    sa(problem) = setup(problem; radiation_model = SURFACE_ABSORPTION)
    thermal(top, bottom = AdiabaticBC()) = BoundaryConditionSet(thermal = (; top, bottom))
    # An end of the line needs a radiative member.
    for top in (convective, HeatFluxBC(1e4), AdiabaticBC())
        p = _bc_problem(thermal(top); α = 200.0)
        @test_throws r"needs a RadiativeBC or a RadiativeFluxBC on an end of the line" rt(p)
        @test !has_radiation(sa(p).def.layout)
    end
    # The interface's transmissivity is the cell's emissivity, both ways, and
    # diffuse radiation enters at it.
    for bc in (
        thermal(RadiativeBC(ε = 0.9, T_inf = 300.0)),
        thermal(RadiativeBC(T_inf = 300.0), RadiativeBC(ε = 0.5, T_inf = 300.0)),
    )
        @test_throws r"no ε" rt(_bc_problem(bc; α = 200.0))
        sa(_bc_problem(bc; α = 200.0))
    end
    p = _bc_problem(thermal(RadiativeFluxBC(3e4; absorptivity = 0.8)); α = 200.0)
    @test_throws r"no absorptivity" rt(p)
    absorbing = Material(
        name = :absorbing,
        components = (
            SolidComponent(
                :s,
                ρ = 600.0,
                c = 1500.0,
                k = 0.15,
                α = 0.3,
                absorptivity = 0.7,
            ),
        ),
        reactions = (),
    )
    mesh = uniform_mesh(0.01, 6)
    with_flux = PyrolysisProblem(
        mesh = mesh,
        material = absorbing,
        bc_set = thermal(RadiativeFluxBC(3e4) + RadiativeBC(T_inf = 300.0)),
        tspan = (0.0, 1.0),
    )
    @test_throws r"component :s sets its own absorptivity" rt(with_flux)
    surroundings = PyrolysisProblem(
        mesh = mesh,
        material = absorbing,
        bc_set = thermal(RadiativeBC(T_inf = 900.0)),
        tspan = (0.0, 1.0),
    )
    @test radiation_rows(rt(surroundings).def.layout) == 2
    # Beams enter at an absorptivity: their own, or a component's, unless a
    # diffuse flux on the same deck would have to enter at it too.
    collimated = RadiativeFluxBC(3e4; absorptivity = 0.8, distribution = Collimated())
    cone = RadiativeFluxBC(3e4; distribution = Cone(0.2, 1.2; directions = 2))
    p = _bc_problem(thermal(collimated); α = 200.0)
    @test radiation_rows(rt(p).def.layout) == 3
    beams = PyrolysisProblem(
        mesh = mesh,
        material = absorbing,
        bc_set = thermal(cone + collimated + RadiativeBC(T_inf = 300.0)),
        tspan = (0.0, 1.0),
    )
    @test radiation_rows(rt(beams).def.layout) == 2 + 2 + 1
    with_diffuse = PyrolysisProblem(
        mesh = mesh,
        material = absorbing,
        bc_set = thermal(cone + RadiativeFluxBC(1e3)),
        tspan = (0.0, 1.0),
    )
    @test_throws r"component :s sets its own absorptivity" rt(with_diffuse)
    # Beams enter through one end, which is then the entry; with deactivation
    # the entry is the line's last face.
    beam = RadiativeFluxBC(5e3; distribution = Collimated())
    p = _bc_problem(thermal(beam, beam); α = 200.0)
    @test_throws r"beams through one end of the line" rt(p)
    p = _bc_problem(thermal(RadiativeBC(T_inf = 300.0), beam); α = 200.0)
    kernel = find_kernel(RadiativeTransferKernel, rt(p).def.kernels)
    @test entry_face(kernel) == 1
    @test kernel.back isa OpenBack
    @test radiation_rows(rt(p).def.layout) == 3
    @test_throws r"enter the line at its last face" setup(
        p;
        radiation_model = RADIATIVE_TRANSFER,
        deactivation = true,
    )
    sa(p)
    # A cone lies between the normal and the face, its edges in order.
    for (θ₁, θ₂) in ((0.5, 0.5), (0.6, 0.5), (-0.1, 0.5), (0.1, π / 2 + 0.01))
        @test_throws ArgumentError Cone(θ₁, θ₂)
    end
    @test_throws ArgumentError Cone(0.1, 0.5; directions = 0)
    # Two ends radiating diffusely: the entry is the last face, whatever the
    # tags.
    renamed = PyrolysisProblem(
        mesh = line_mesh(collect(range(0.0, 0.01; length = 7)); bottom = :back),
        material = _bc_material(α = 200.0),
        bc_set = BoundaryConditionSet(
            thermal = (top = RadiativeBC(T_inf = 300.0), back = RadiativeBC(T_inf = 300.0)),
        ),
        tspan = (0.0, 1.0),
    )
    kernel = find_kernel(RadiativeTransferKernel, rt(renamed).def.kernels)
    @test entry_face(kernel) == 7
    @test kernel.back isa OpenBack
    # The back: a mirror without a radiative member, open with one, a diffuse
    # incident flux included.
    for (bottom, kind) in (
        (AdiabaticBC(), MirrorBack),
        (convective, MirrorBack),
        (RadiativeBC(T_inf = 300.0), OpenBack),
        (RadiativeFluxBC(5e3) + convective, OpenBack),
    )
        cp = rt(_bc_problem(thermal(RadiativeBC(T_inf = 300.0), bottom); α = 200.0))
        @test find_kernel(RadiativeTransferKernel, cp.def.kernels).back isa kind
    end
end

@testset "a time-varying incident flux is sampled at every evaluation" begin
    bc_of(flux) = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(flux) + ConvectiveBC(h = 10.0, T_inf = 300.0),
            bottom = AdiabaticBC(),
        ),
    )
    q0 = 30e3
    prob(flux) = PyrolysisProblem(
        mesh = uniform_mesh(0.005, 8),
        material = _bc_material(α = 500.0),
        bc_set = bc_of(flux),
        tspan = (0.0, 1.0),
        output_times = [0.0, 0.25, 0.5, 1.0],
    )
    # sin(2π·0) = sin(2π·1) = 0: sampling only the window's ends would freeze
    # the radiation entering at q₀ and make the two runs identical.
    var = Integration.solve(
        prob(t -> q0 * (1 + sin(2π * t)));
        radiation_model = RADIATIVE_TRANSFER,
    )
    con = Integration.solve(prob(q0); radiation_model = RADIATIVE_TRANSFER)
    @test var.retcode === :Success && con.retcode === :Success
    @test var.surface_T[3] > con.surface_T[3] + 1.0
    x, y = var.extras, con.extras
    @test all(isfinite, x.radiation_absorbed) && all(isfinite, x.radiation_emitted)
    # At 0.25 s the incident flux is 2q₀ and twice as much enters; the face
    # rows carry it into the column.
    @test x.radiation_absorbed[2] ≈ 2 * y.radiation_absorbed[2] rtol = 1e-12
    intake(e) = e.radiation_absorbed[2] - e.radiation_emitted[2]
    # The net intake, read from the rows' unknowns, doubles with it, less the
    # little more the hotter face emits (observed 2.008).
    @test intake(x) ≈ 2 * intake(y) rtol = 0.02
end

@testset "blowing lowers the convective loss of an outgassing surface" begin
    function run(model)
        solid = SolidComponent(:solid, ρ = 1000.0, c = 1500.0, k = 0.2, λ = 1e-5, φ = 0.4)
        gas = GaseousComponent(:gas, M = 0.03, c = 1100.0, k = 0.03)
        mat = Material(
            name = :outgas,
            components = (solid, gas),
            reactions = (Reaction(:g, 1 => 2; A = 1e6, E = 1e5, h = 0.0),),
        )
        bc = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(50e3) +
                      ConvectiveBC(h = 15.0, T_inf = 300.0, blowing = model),
                bottom = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        )
        problem = PyrolysisProblem(
            mesh = uniform_mesh(0.005, 8),
            material = mat,
            bc_set = bc,
            T_initial = z -> 600.0,
            ξ_initial = [z -> 1000.0, z -> 0.0],
            tspan = (0.0, 5.0),
        )
        return Integration.solve(problem; saveat = [0.0, 2.5, 5.0])
    end
    off = run(NoBlowing())
    on = run(CouetteFilm())
    @test off.retcode === :Success && on.retcode === :Success
    @test on.surface_T[end] > off.surface_T[end]
    @test on.extras.surface_mass_flux[end] > off.extras.surface_mass_flux[end]
    @test all(==(1.0), off.extras.surface_blowing_ratio)
    @test on.extras.surface_blowing_ratio[end] < 1.0
end

# A heated convective face over a gas-free column, with a prescribed gas flux
# through the same face out of the column, into it, or none.
@testset "blowing reads the outward gas flux of its face, at :top and at :bottom" begin
    exposed =
        HeatFluxBC(3e4) + ConvectiveBC(h = 20.0, T_inf = 300.0, blowing = CouetteFilm())
    conditions = (
        outflow = MassFluxBC(fluxes = (gas = 0.01,)),
        none = ImpermeableBC(),
        inflow = MassFluxBC(fluxes = (gas = -0.01,), inflow_temperature = (gas = 300.0,)),
    )
    for (tag, other) in ((:top, :bottom), (:bottom, :top))
        face = map(conditions) do mass
            bc = BoundaryConditionSet(
                thermal = NamedTuple{(tag, other)}((exposed, AdiabaticBC())),
                mass = NamedTuple{(tag, other)}((mass, ImpermeableBC())),
            )
            problem = _bc_problem(
                bc;
                T_initial = z -> 700.0,
                ξ_initial = [z -> 600.0, z -> 0.0],
            )
            cp = setup(problem)
            residual!(zeros(length(cp.u0)), cp.u0, cp.def, 0.0, cp.ws)
            ds, c = buffers(cp.ws, cp.def, Float64)
            f = only(boundary_faces(cp.def.setup.topology, tag))
            thermal = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
            (J = c.F_mass[2, f], χ = thermal.states[f].blowing_ratio, T_s = c.T_face[f])
        end
        # The flux leaves along the face's outward normal at either face.
        @test face.outflow.J ≈ 0.01 rtol = 1e-14
        @test face.none.J == 0
        @test face.inflow.J ≈ -0.01 rtol = 1e-14
        # Outflow suppresses the convective coefficient, inflow enhances it, so
        # the heated face runs hotter under outflow and cooler under inflow.
        @test face.none.χ == 1
        @test face.outflow.χ < 1 < face.inflow.χ
        @test face.outflow.T_s > face.none.T_s > face.inflow.T_s
    end
end
