using Test, Pyrolysis
using StaticArrays: SVector
using Pyrolysis.Materials: R_GAS, T_REF
using Pyrolysis.Integration: setup
using Pyrolysis.Assembly: ResidualWorkspace, buffers
using Pyrolysis.States: derive!
using Pyrolysis.Kernels:
    GasTransportKernel,
    ThermalBoundaryKernel,
    find_kernel,
    dropped_conductance,
    gas_orthogonality,
    exchanging_faces

function exchange_problem()
    mat=Material(
        name = :exchange_ledger,
        components = (
            SolidComponent(
                :matrix;
                ρ = 500.0,
                ρ_intrinsic = 1000.0,
                c = 1000.0,
                k = 0.2,
                λ = 1e-5,
                κ = 1e-13,
            ),
            GaseousComponent(:product; M = 0.044, c = 1200.0, k = 0.03),
            GaseousComponent(:air; M = 0.029, c = 1000.0, k = 0.03),
        ),
    )
    PyrolysisProblem(
        mesh = uniform_mesh(0.01, 4),
        material = mat,
        T_initial = z->500.0,
        ξ_initial = [
            z->500.0,
            z->0.5*0.7*1e5*0.044/(R_GAS*500),
            z->0.5*0.3*1e5*0.029/(R_GAS*500),
        ],
        bc_set = BoundaryConditionSet(
            thermal = (
                top = ConvectiveBC(h = 20.0, T_inf = 300.0, blowing = CouetteFilm()),
                bottom = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 1e5, T = 300.0, mole_fractions = (air = 1.0,)),
                ),
                bottom = ImpermeableBC(),
            ),
        ),
        tspan = (0.0, 0.1),
    )
end
@testset "saved pore state and exact species ledger ($energy)" for energy in
                                                                   (:temperature, :enthalpy)
    rec=ConservationRecorder()
    sol=solve(
        exchange_problem();
        energy_state = energy,
        callback = rec,
        saveat = 0.01,
        reltol = 1e-8,
        pressure_tolerance = 0.01,
    )
    @test completed(sol)
    @test sol.gas.species==[:product, :air]
    @test sol.gas.porosity≈fill(0.5, size(sol.T))
    p=sol.gas.partial_pressure
    @test dropdims(sum(p; dims = 1); dims = 1)≈sol.gas.pressure
    @test dropdims(sum(get_gas_composition(sol); dims = 1); dims = 1)≈ones(size(sol.T))
    for g = 1:2
        @test p[g, :, :]≈sol.gas.intrinsic_density[g, :, :] .* R_GAS .* sol.T ./
                         (g==1 ? 0.044 : 0.029)
    end
    top=get_boundary_exchange(sol, :top)
    @test top.energy≈top.enthalpy .- top.heat atol=1e-10
    @test vec(sum(top.fluxes; dims = 1))≈sol.boundary_mass_flux[:top]
    @test maximum(top.residual)<3e-12
    @test maximum(top.iterations)<60
    # Interior faces carry the cell Péclet number of their gas flux; on equal
    # cells with constant heat capacities the face adds max(0, Pe/2 − 1) face
    # conductivities.
    faces=sol.definition.setup.topology.faces
    interior=findall(f->f.cells[2]!=0, faces)
    boundary=setdiff(eachindex(faces), interior)
    @test size(sol.gas.peclet)==(length(faces), length(sol.t))
    @test all(isnan, sol.gas.peclet[boundary, :])
    @test all(>=(0), sol.gas.peclet[interior, :])
    @test maximum(sol.gas.peclet[interior, :])>0
    @test sol.gas.numerical_diffusion[interior, :]≈max.(
        0,
        sol.gas.peclet[interior, :] ./ 2 .- 1,
    )
    audit=gas_species_audit(sol, rec)
    @test audit.method===:recorder
    @test audit.species.product.escape>0
    @test audit.species.air.ingress>0
    for species in values(audit.species)
        @test abs(species.defect)<1e-7*max(species.initial, species.ingress, species.escape)
        @test species.production==0
        @test species.vented==0
    end
    @test abs(conservation_audit(sol, rec).energy.relative)<1e-6
end

function receding_gas_ledger()
    ρ=1000.0
    T0=300.0
    Tp=700.0
    E=1e5
    v=0.002
    A=v^2*E*(Tp-T0)*exp(E/(R_GAS*Tp))/(1e-6*R_GAS*Tp^2)
    mat=Material(
        name = :receding_species,
        components = (
            SolidComponent(:fuel; ρ = ρ, φ = 0.3, c = 1000.0, k = 1.0, λ = 1e-5),
            GaseousComponent(:product; M = 0.05, c = 1000.0, k = 0.02),
            GaseousComponent(:air; M = 0.029, c = 1000.0, k = 0.02),
        ),
        reactions = (Reaction(:ablate, 1=>2; A = A, E = E, h = 1e6),),
    )
    T=z->T0+1e5*z
    p=PyrolysisProblem(
        mesh = uniform_mesh(0.003, 6),
        material = mat,
        T_initial = T,
        ξ_initial = [
            z->ρ,
            z->0.0,
            z->background_gas_concentration(mat, :air, (ρ, 0.0, 0.0), T(z)),
        ],
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(2.8e6), bottom = AdiabaticBC()),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 1e5, T = 300.0, mole_fractions = (air = 1.0,)),
                ),
                bottom = ImpermeableBC(),
            ),
        ),
        tspan = (0.0, 0.8),
        output_times = collect(0.0:0.02:0.8),
    )
    return p
end
@testset "species and energy through moving and receding faces ($energy, $moving)" for energy in
                                                                                       (
        :temperature,
        :enthalpy,
    ),
    moving in (false, true)

    rec=ConservationRecorder()
    sol=solve(
        receding_gas_ledger();
        energy_state = energy,
        use_ale = moving,
        deactivation = true,
        reltol = 1e-8,
        abstol = 1e-10,
        pressure_tolerance = 0.01,
        dtmin = 1e-14,
        callback = rec,
    )
    @test completed(sol)
    @test !isempty(sol.events)
    @test sol.statistics.pressure_error_evaluations>0
    audit=gas_species_audit(sol, rec)
    @test audit.species.product.production>0
    @test audit.species.air.production==0
    for (name, species) in pairs(audit.species)
        @test abs(species.defect)<2e-5*max(
            species.initial,
            abs(species.production),
            species.ingress,
            species.escape,
            species.vented,
        )
        j=findfirst(c->c.name===name, sol.problem.material.components)
        @test species.vented≈sum(e.lost_mass[j] for e in sol.events) atol=1e-15
    end
    moving || @test audit.species.air.vented>0
    @test abs(conservation_audit(sol, rec).energy.relative)<2e-5
    @test all(x->!isfinite(x) || x>2e-12, sol.gas.porosity)
    # The cells that left hold no pore state; the extrema are the live cells'.
    for k in eachindex(sol.t)
        snap=snapshot(sol, k)
        dead=.!snap.active
        @test all(isnan, snap.P[dead]) && all(isnan, snap.φ[dead])
        @test all(isnan, snap.p[:, dead])
        @test isequal(snap.P, sol.gas.pressure[:, k])
        @test sol.gas.pressure_min[k]==minimum(snap.P[snap.active])
        @test sol.gas.pressure_max[k]==maximum(snap.P[snap.active])
    end
    @test !all(snapshot(sol, length(sol.t)).active)
end

# The smoke probes' wood, which chars and makes a gas into air in its pores,
# under one of the three transport models.
function smoke_wood(model)
    λ, κ, transport = if model===:lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model===:darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0, 1e-13, DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    virgin=SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        λ,
        κ,
    )
    char=SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = 3λ,
        κ = 10κ,
    )
    Material(
        name = :wood,
        components = (
            virgin,
            char,
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
            GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026),
        ),
        reactions = (
            Reaction(
                :pyrolysis,
                1=>(2, 3);
                A = 1e10,
                E = 1.5e5,
                h = -3e5,
                yields = (0.25, 0.75),
            ),
        ),
        gas_transport = transport,
    )
end

# The smoke wood on a line whose top lets the gas out to air.
function smoke_line(model)
    ρ_air=101325.0*0.029/(R_GAS*300.0)
    PyrolysisProblem(
        mesh = uniform_mesh(0.01, 6),
        material = smoke_wood(model),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(5e4)+RadiativeBC(T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,)),
                ),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z->300.0,
        ξ_initial = [z->500.0, z->0.0, z->0.0, z->ρ_air*(1-500.0/1500.0)],
        tspan = (0.0, 10.0),
        output_times = collect(range(0.0, 10.0; length = 6)),
    )
end

@testset "a line's snapshot holds its saved pore state; the pressure extrema; no orthogonality defect: $(model), $(energy) form" for model in
                                                                                                                                     (
        :lumped,
        :darcy,
        :dusty,
    ),
    energy in (:temperature, :enthalpy)

    sol=solve(smoke_line(model); energy_state = energy)
    @test completed(sol)
    gas=sol.gas
    for k in eachindex(sol.t)
        snap=snapshot(sol, k)
        @test snap.P==gas.pressure[:, k]
        @test snap.φ==gas.porosity[:, k]
        @test size(snap.p)==(4, 6)
        @test snap.p[3:4, :]==gas.partial_pressure[:, :, k]
        @test all(iszero, snap.p[1:2, :])
        @test vec(sum(snap.p; dims = 1))==snap.P
        @test gas.pressure_min[k]==minimum(gas.pressure[:, k])
        @test gas.pressure_max[k]==maximum(gas.pressure[:, k])
    end
    # The gas made under the heated top raises the pressure there.
    @test gas.pressure_max[end]>gas.pressure_min[end]
    # A line's faces are normal to the line between the centres they join.
    @test all(x->x===0.0, gas.orthogonality)
    @test length(gas.orthogonality)==length(sol.t)
    # The two-point flux along that line is a face's whole conductance.
    @test all(x->x===0.0, gas.dropped_conductance)
    @test length(gas.dropped_conductance)==length(sol.t)
end

# The smoke wood on a 4 cm × 1 cm box of 6 × 4 cells, its start graded with
# the height and reacting: heated on top, its sides convective; the top open
# to air through the analogy film, the left side to air under a hydraulic
# resistance, the right side in direct contact with a reservoir of gas and
# air; the bottom adiabatic and impermeable. `shear` [°] shears its columns,
# x ↦ x + z tan(shear): every face then lies `shear` off the line its
# two-point flux is taken along.
function smoke_box(model; shear = 0.0)
    a = tand(shear)
    air = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
    side = ConvectiveBC(h = 10.0, T_inf = 300.0)
    PyrolysisProblem(
        mesh = box_mesh(
            collect(range(0.0, 0.04; length = 7)),
            collect(range(0.0, 0.01; length = 5));
            transform = x->SVector(x[1]+a*x[2], x[2]),
        ),
        material = smoke_wood(model),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(5e4)+RadiativeBC(T_inf = 300.0)+side,
                bottom = AdiabaticBC(),
                left = side,
                right = side,
            ),
            mass = (
                top = AmbientGasBC(air),
                bottom = ImpermeableBC(),
                left = ConvectivePressureBC(air; resistance = 5e7, flow = :mass),
                right = AmbientGasBC(
                    GasReservoir(
                        P = 1.1e5,
                        T = 300.0,
                        mole_fractions = (gas = 0.3, air = 0.7),
                    );
                    film = nothing,
                ),
            ),
        ),
        T_initial = x->600.0+2e4*x[2],
        ξ_initial = [x->450.0-1e4*x[2], x->15.0+1e3*x[2], x->0.5+20x[2], x->0.4],
        tspan = (0.0, 1.0),
        output_times = collect(0.0:0.1:1.0),
    )
end

# The fields of every snapshot and the monitors at every saved time against
# the derived state the kernels read at the kept state: `derive!` in a
# workspace of the prepared problem. The inventory form inverts each cell's
# enthalpy from a warm start, and the temperature it stops at depends on that
# start at round-off: a snapshot derives its kept state in a workspace of its
# own, started at `T_REF`, the output observer in one started at the start's
# temperatures and taken through the saved times in order. Each is compared
# with the derived state in a workspace started as its own; the two differ by
# up to 7.5e-9 Pa in the pressure (a relative 7e-14). In the temperature form
# the two are one.
function box_fields(model, shear, energy)
    problem=smoke_box(model; shear)
    sol=solve(problem; energy_state = energy)
    @test completed(sol)
    cp=setup(problem; energy_state = energy)
    def=cp.def
    topo=def.setup.topology
    kernel=find_kernel(GasTransportKernel, def.kernels)
    exchanging=exchanging_faces(find_kernel(ThermalBoundaryKernel, def.kernels), topo)
    observer=ResidualWorkspace(def, cp.T0)
    @test snapshot_times(sol)==sol.t
    for k in eachindex(sol.t)
        u=sol.snapshots.states[k]
        ds, _=buffers(ResidualWorkspace(def, fill(T_REF, length(cp.T0))), def, Float64)
        derive!(ds, u, def.layout, def.setup)
        snap=snapshot(sol, k)
        @test all(snap.active)
        @test snap.P==ds.P
        @test snap.φ==ds.φ
        @test snap.p==ds.p
        @test vec(sum(snap.p; dims = 1))==snap.P
        seen, _=buffers(observer, def, Float64)
        derive!(seen, u, def.layout, def.setup)
        energy===:temperature && @test seen.P==ds.P
        @test sol.gas.pressure_min[k]==minimum(seen.P)
        @test sol.gas.pressure_max[k]==maximum(seen.P)
        @test sol.gas.orthogonality[k] ==
              gas_orthogonality(kernel, seen, topo; exchanging).largest
        @test sol.gas.dropped_conductance[k] ==
              dropped_conductance(kernel, seen, topo; exchanging).largest
    end
    # The aligned box's faces lie along its centre lines to round-off, the
    # sheared box's off them by the shear.
    @test all(o->abs(o-deg2rad(shear))<=1e-12, sol.gas.orthogonality)
    # The wood conducts gas alike in every direction, so what the two-point flux
    # leaves out of a face's conductance is the tangent of that angle.
    @test length(sol.gas.dropped_conductance)==length(sol.t)
    @test all(s->abs(s-tand(shear))<=1e-12, sol.gas.dropped_conductance)
    return nothing
end

@testset "a box's snapshots hold the derived pore state; the pressure extrema; the orthogonality defect: $(model), $(shear == 0 ? "aligned" : "sheared by $(shear)°"), $(energy) form" for model in
                                                                                                                                                                                           (
        :lumped,
        :darcy,
        :dusty,
    ),
    shear in (0.0, 0.5),
    energy in (:temperature, :enthalpy)

    box_fields(model, shear, energy)
end

@testset "a line without gas transport, and a line without gas" begin
    # A wood closed to its gas, neither transferring nor permeable: no kernel
    # moves it.
    shut=Material(
        name = :shut,
        components = (
            SolidComponent(
                :wood;
                ρ_intrinsic = 1500.0,
                ρ = 500.0,
                c = 1500.0,
                k = 0.15,
                λ = 0.0,
            ),
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
        ),
        reactions = (Reaction(:pyrolysis, 1=>2; A = 1e10, E = 1.5e5, h = -3e5),),
    )
    closed=solve(
        PyrolysisProblem(
            mesh = uniform_mesh(0.01, 4),
            material = shut,
            bc_set = BoundaryConditionSet(
                thermal = (top = HeatFluxBC(3e4), bottom = AdiabaticBC()),
            ),
            T_initial = z->600.0,
            ξ_initial = [z->500.0, z->0.5],
            tspan = (0.0, 1.0),
        ),
    )
    @test completed(closed)
    @test Pyrolysis.Kernels.find_kernel(
        Pyrolysis.Kernels.GasTransportKernel,
        closed.definition.kernels,
    )===nothing
    @test all(isnan, closed.gas.orthogonality)
    @test length(closed.gas.dropped_conductance)==length(closed.t)
    @test all(isnan, closed.gas.dropped_conductance)
    for k in eachindex(closed.t)
        @test closed.gas.pressure_min[k]==minimum(closed.gas.pressure[:, k])
        @test closed.gas.pressure_max[k]==maximum(closed.gas.pressure[:, k])
        @test snapshot(closed, k).P==closed.gas.pressure[:, k]
    end
    # An inert solid: no pore state at all.
    inert=solve(
        PyrolysisProblem(
            mesh = uniform_mesh(0.01, 4),
            material = Material(
                name = :inert,
                components = (SolidComponent(:solid; ρ = 800.0, c = 1200.0, k = 0.2),),
            ),
            bc_set = BoundaryConditionSet(
                thermal = (top = HeatFluxBC(3e4), bottom = AdiabaticBC()),
            ),
            T_initial = z->300.0,
            ξ_initial = [z->800.0],
            tspan = (0.0, 1.0),
        ),
    )
    @test completed(inert)
    for series in (
        inert.gas.pressure_min,
        inert.gas.pressure_max,
        inert.gas.orthogonality,
        inert.gas.dropped_conductance,
    )
        @test length(series)==length(inert.t) && all(isnan, series)
    end
    for k in eachindex(inert.t)
        snap=snapshot(inert, k)
        @test all(isnan, snap.P) && all(isnan, snap.φ) && all(isnan, snap.p)
        @test size(snap.p)==(1, 4)
        @test all(isfinite, snap.T)
    end
end
