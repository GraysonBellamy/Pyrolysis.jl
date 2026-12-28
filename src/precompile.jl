"""
Precompile workload — solve the configurations most runs start from while the
package image is built, so a session's first solve of such a problem reuses
cached native code instead of compiling the solver.

A solve compiles two layers. The integrator (OrdinaryDiffEq's stepper, its
linear solve and the callbacks) compiles for the solver configuration only:
whether the mesh moves, whether radiative transfer adds algebraic rows on a
fixed mesh, whether cells are deactivated, and the policy's linear solver,
which by default is the mesh's (`StructuredKLU` on a line; on a mesh of two or
three dimensions `SplitUMFPACK` where it moves under a closure's multipliers and
`StructuredUMFPACK` otherwise). `solve` hands it
problem-independent function and callback types (`ErasedRHS`,
`ErasedJacobian`), so the problem's types do not enter. The kernels, the state
mapping, the colored Jacobian and the solution's reconstruction compile for the
types of the problem: the component, property, reaction and boundary-condition
types, the component count, the radiation model, the gas transport and the
energy state. A workload therefore caches the integrator for every problem
solved in its configuration, and the kernels for the problems whose types it
shares.

The workloads are lines. They cover fixed and moving meshes, both radiation
models (the heater diffuse and, once, collimated),
lumped transfer with closed or open Darcy channels, deactivation, and both
energy formulations. Multispecies dusty-gas workloads exercise an external
mass film coupled to a thermal film. Each workload is also executed by the
test suite. A failed precompile workload reports a warning. A mesh of two or
three dimensions compiles its integrator, its linear solve and its kernels at
its first solve.
"""

using PrecompileTools: @setup_workload, @compile_workload

const _WORKLOAD_CELLS = 8

# Constant-property materials in the constructors' plain forms. A permeable
# solid (`darcy`) opens the Darcy channel. The two-component solid absorbs
# strongly, so that under radiative transfer its residue keeps absorbing and
# the 1 mm decks burn out within their horizon.
function _workload_material_2(; darcy::Bool)
    return Material(
        name = :workload_2,
        gas_transport = LumpedTransfer(
            endpoint = LumpedEndpoint(λ = 1e-5, κ = 0.0, max_skeletal_occupancy = 0.01),
        ),
        components = (
            SolidComponent(
                :solid,
                ρ = 1190.0,
                c = 1420.0,
                k = 0.21,
                ε = 0.86,
                α = 200.0,
                κ = darcy ? 1e-14 : 0.0,
                ρ_intrinsic = 1500.0,
                λ = 1e-6,
            ),
            GaseousComponent(:gas, M = 0.1, c = 1500.0, k = 0.02),
        ),
        reactions = (Reaction(:pyrolysis, 1 => 2, A = 8.5e12, E = 188e3, h = 870e3),),
    )
end

function _workload_material_3(; darcy::Bool)
    return Material(
        name = :workload_3,
        gas_transport = LumpedTransfer(
            endpoint = LumpedEndpoint(λ = 1e-5, κ = 0.0, max_skeletal_occupancy = 0.01),
        ),
        components = (
            SolidComponent(
                :virgin,
                ρ = 500.0,
                c = 1500.0,
                k = 0.15,
                ε = 0.9,
                α = 5.0,
                κ = darcy ? 1e-14 : 0.0,
                ρ_intrinsic = 1500.0,
                λ = 1e-5,
            ),
            SolidComponent(
                :char,
                ρ = 150.0,
                c = 1100.0,
                k = 0.08,
                ε = 0.95,
                α = 5.0,
                κ = darcy ? 1e-12 : 0.0,
                ρ_intrinsic = 1500.0,
                λ = 1e-5,
            ),
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
        ),
        reactions = (
            Reaction(
                :pyrolysis,
                1 => (2, 3);
                A = 1e10,
                E = 150e3,
                h = 300e3,
                yields = (0.25, 0.75),
            ),
        ),
    )
end

# The cone boundary conditions with an explicit vacuum reservoir, the heater's
# radiation arriving as `distribution`.
function _workload_bcs(q; distribution = Diffuse())
    thermal = (
        top = RadiativeFluxBC(q; distribution) +
              RadiativeBC(T_inf = 300.0) +
              ConvectiveBC(h = 10.0, T_inf = 300.0),
        bottom = AdiabaticBC(),
    )
    top_mass = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0))
    return BoundaryConditionSet(;
        thermal,
        mass = (top = top_mass, bottom = ImpermeableBC()),
    )
end

function _workload_problem(material; L, q, t_end, distribution = Diffuse())
    return PyrolysisProblem(
        mesh = uniform_mesh(L, _WORKLOAD_CELLS),
        material = material,
        bc_set = _workload_bcs(q; distribution),
        tspan = (0.0, t_end),
        dt_initial = 1e-3,
        output_times = collect(range(0.0, t_end, length = 5)),
    )
end

# A 1 cm slab at 50 kW/m² over 20 s, or, with deactivation, a 1 mm slab at
# 100 kW/m² over 80 s, whose cells deactivate within the horizon.
function _workload_deck(material; deactivation::Bool)
    deactivation && return _workload_problem(material; L = 1e-3, q = 100e3, t_end = 80.0)
    return _workload_problem(material; L = 0.01, q = 50e3, t_end = 20.0)
end

function _workload_dusty(energy)
    mat=Material(
        name = :dusty_film,
        components = (
            SolidComponent(:matrix; ρ = 500.0, φ = 0.5, c = 1000.0, k = 0.2, κ = 1e-14),
            GaseousComponent(:a; M = 0.028, c = 1000.0, k = 0.03),
            GaseousComponent(:b; M = 0.044, c = 1200.0, k = 0.03),
        ),
        gas_transport = DustyGas(
            tortuosity = 2.0,
            D_ref = 2e-5,
            T_ref = 300.0,
            P_ref = 1e5,
            pore_diameter = 1e-6,
        ),
    )
    reservoir=GasReservoir(P = 1e5, T = 300.0, mole_fractions = (a = 0.8, b = 0.2))
    bcs=BoundaryConditionSet(
        thermal = (
            top = ConvectiveBC(h = 20.0, T_inf = 300.0, blowing = CouetteFilm()),
            bottom = AdiabaticBC(),
        ),
        mass = (
            top = AmbientGasBC(reservoir; film = MassTransferFilm(0.001)),
            bottom = ImpermeableBC(),
        ),
    )
    ξ=(
        500.0,
        0.5*1.2e5*0.7*0.028/(Materials.R_GAS*500.0),
        0.5*1.2e5*0.3*0.044/(Materials.R_GAS*500.0),
    )
    p=PyrolysisProblem(
        mesh = uniform_mesh(0.01, 4),
        material = mat,
        bc_set = bcs,
        T_initial = z->500.0,
        ξ_initial = [z->ξ[j] for j = 1:3],
        tspan = (0.0, 0.1),
    )
    return solve(p; energy_state = energy)
end

"""
	_precompile_workloads() -> Vector{Pair{String,Function}}

The precompile workloads, by name. Each function runs one solve and returns its
`PyrolysisSolution`; the package's precompile step runs them all, and the
tests check that each one succeeds.
"""
function _precompile_workloads()
    workloads = Pair{String,Function}[]
    function add!(
        material,
        nc;
        moving,
        radiation,
        darcy,
        deactivation,
        energy = :temperature,
    )
        name = join(
            (
                moving ? "moving" : "fixed",
                radiation === RADIATIVE_TRANSFER ? "radiative_transfer" : "surface",
                darcy ? "lumped_darcy" : "lumped_wall",
                (deactivation ? ("deactivation",) : ())...,
                string(nc),
                (energy === :enthalpy ? ("enthalpy",) : ())...,
            ),
            "_",
        )
        run() = solve(
            _workload_deck(material(; darcy); deactivation);
            use_ale = moving,
            radiation_model = radiation,
            deactivation,
            energy_state = energy,
        )
        push!(workloads, name => run)
        return nothing
    end
    for moving in (false, true),
        radiation in (SURFACE_ABSORPTION, RADIATIVE_TRANSFER),
        darcy in (false, true),
        deactivation in (false, true)

        add!(_workload_material_2, 2; moving, radiation, darcy, deactivation)
    end
    add!(
        _workload_material_3,
        3;
        moving = false,
        radiation = SURFACE_ABSORPTION,
        darcy = false,
        deactivation = false,
    )
    add!(
        _workload_material_3,
        3;
        moving = true,
        radiation = RADIATIVE_TRANSFER,
        darcy = true,
        deactivation = false,
    )
    # The heater's radiation as one collimated beam.
    push!(
        workloads,
        "moving_radiative_transfer_collimated_lumped_wall_2" =>
            () -> solve(
                _workload_problem(
                    _workload_material_2(; darcy = false);
                    L = 0.01,
                    q = 50e3,
                    t_end = 20.0,
                    distribution = Collimated(),
                );
                use_ale = true,
                radiation_model = RADIATIVE_TRANSFER,
            ),
    )
    add!(
        _workload_material_2,
        2;
        moving = true,
        radiation = SURFACE_ABSORPTION,
        darcy = false,
        deactivation = true,
        energy = :enthalpy,
    )
    for energy in (:temperature, :enthalpy)
        push!(workloads, "fixed_dusty_film_$(energy)" => ()->_workload_dusty(energy))
    end
    return workloads
end

@setup_workload begin
    workloads = _precompile_workloads()
    @compile_workload begin
        for (name, run) in workloads
            try
                Base.CoreLogging.with_logger(run, Base.CoreLogging.NullLogger())
            catch err
                @warn "Pyrolysis precompile workload `$name` failed; its configuration " *
                      "compiles on first use instead" exception = (err, catch_backtrace())
            end
        end
    end
end
