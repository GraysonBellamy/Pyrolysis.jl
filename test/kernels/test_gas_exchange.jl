using Test, Pyrolysis, StaticArrays, ForwardDiff
using Pyrolysis.Materials: R_GAS, trial_temperature, positive_part
using Pyrolysis.Assembly: residual!, buffers
using Pyrolysis.States: mass_index, energy_index, derive!
using Pyrolysis.Meshes: n_faces
using Pyrolysis.Properties: transport_coefficients
using Pyrolysis.Kernels:
    find_kernel,
    ThermalBoundaryKernel,
    coupled_gas_boundary,
    _boundary_cell,
    _exchange_conduction,
    _outward
using Pyrolysis.BoundaryConditions: molar_film_flux
using Pyrolysis.Physics: TransportFailure
using Pyrolysis.ColoredJacobian:
    dense_jacobian, missing_entries, compare_entries, jac_prototype, jacobian!

function gas_problem(;
    model = LumpedTransfer(),
    mass = ImpermeableBC(),
    thermal = AdiabaticBC(),
    T = 500.0,
    P = 1e5,
    x = (0.7, 0.3),
    cells = 2,
    κ = 0.0,
    c_a = 1000.0,
    c_b = 1200.0,
)
    solid=SolidComponent(
        :matrix;
        ρ = 500.0,
        ρ_intrinsic = 1000.0,
        c = 1000.0,
        k = 0.2,
        λ = 1e-5,
        κ = κ,
    )
    a=GaseousComponent(:a; M = 0.028, c = c_a, k = 0.03)
    b=GaseousComponent(:b; M = 0.044, c = c_b, k = 0.03)
    mat=Material(name = :gas_exchange, components = (solid, a, b), gas_transport = model)
    ξ=(500.0, 0.5*P*x[1]*0.028/(R_GAS*T), 0.5*P*x[2]*0.044/(R_GAS*T))
    PyrolysisProblem(
        mesh = uniform_mesh(0.01, cells),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = thermal, bottom = AdiabaticBC()),
            mass = (top = mass, bottom = ImpermeableBC()),
        ),
        T_initial = z->T,
        ξ_initial = [z->ξ[j] for j = 1:3],
        tspan = (0.0, 0.01),
    )
end
function exchange_snapshot(problem; energy = :temperature)
    cp=setup(problem; energy_state = energy)
    du=zero(cp.u0)
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    ds, c=buffers(cp.ws, cp.def, Float64)
    return cp, ds, c, du
end

@testset "a trace reservoir retains its specified pressure" begin
    P=1e-5
    T=500.0
    x=(0.7, 0.3)
    reservoir=GasReservoir(P = P, T = T, mole_fractions = (a = x[1], b = x[2]))
    for energy in (:temperature, :enthalpy)
        cp, ds, c, du=exchange_snapshot(
            gas_problem(P = 0.0, T = T, mass = AmbientGasBC(reservoir));
            energy,
        )
        f=n_faces(cp.def.setup.topology)
        @test c.p_surface[2:3, f]≈P .* collect(x) rtol=2e-14
        # Wall-only half-cell transport to an initially empty pore. The
        # known reservoir pressure must not be smoothed with a cell tolerance.
        expected=-1e-5 .* P .* collect(x) .* [0.028, 0.044] ./ (R_GAS*T*(0.01/4))
        @test c.F_mass[2:3, f]≈expected rtol=2e-14
    end
end

@testset "trace pressure bias tracks the current pore volume and temperature" begin
    cp=setup(gas_problem(); pressure_tolerance = 1.0)
    layout=cp.def.layout
    u=copy(cp.u0)
    du=zero(u)
    tstar=(1+sqrt(33.0))/16
    for T in (250.0, 500.0, 1500.0),
        φ in (0.05, 0.5, 0.9),
        fraction in (0.0, tstar, 1.0, 2.0)

        V=cp.def.setup.reference.volume[1]
        for i = 1:2
            u[energy_index(layout, i)]=T
            u[mass_index(layout, i, 1)]=(1-φ)*1000V
            for (j, M) in ((2, 0.028), (3, 0.044))
                u[mass_index(layout, i, j)]=fraction*M*φ*V/(2R_GAS*T)
            end
        end
        residual!(du, u, cp.def, 0.0, cp.ws)
        ds, _=buffers(cp.ws, cp.def, Float64)
        @test all(p->-32eps()<=fraction-p<0.26, ds.P)
        fraction==0 && @test all(iszero, ds.P)
        fraction>=1 && @test ds.P≈fill(fraction, 2) rtol=3e-14
        @test all(isfinite, du)
    end
end

@testset "assembled reservoir equilibrium and incoming energy" begin
    for energy in (:temperature, :enthalpy)
        res=GasReservoir(P = 1e5, T = 300.0, mole_fractions = (a = 0.7, b = 0.3))
        cp, ds, c, du=exchange_snapshot(gas_problem(mass = AmbientGasBC(res)); energy)
        @test maximum(abs, c.F_mass)<1e-15
        @test ds.P≈fill(1e5, 2)
        @test maximum(abs, du)<1e-8
        cp, ds, c, du=exchange_snapshot(
            gas_problem(P = 5e4, mass = AmbientGasBC(res));
            energy,
        )
        f=n_faces(cp.def.setup.topology)
        @test all(c.F_mass[2:3, f] .< 0)
        h=Pyrolysis.States.component_enthalpies(cp.def.setup.laws, 300.0)
        @test c.F_energy[f]≈sum(c.F_mass[:, f] .* h) rtol=1e-12
        @test c.boundary_heat[f]==0
        @test c.surface_residual[f]<3e-12
    end
end

@testset "film and hydraulic surface balances" begin
    for model in (
        LumpedTransfer(),
        DustyGas(
            tortuosity = 2.0,
            D_ref = 2e-5,
            T_ref = 300.0,
            P_ref = 1e5,
            pore_diameter = 1e-6,
        ),
    )
        res=GasReservoir(P = 1e5, T = 300.0, mole_fractions = (a = 0.4, b = 0.6))
        for P in (8e4, 1e5, 1.2e5), g in (0.0, 1e-3, Inf)
            bc=AmbientGasBC(res; film = MassTransferFilm(g))
            cp, ds, c, du=exchange_snapshot(
                gas_problem(;
                    model,
                    P,
                    mass = bc,
                    thermal = ConvectiveBC(
                        h = 20.0,
                        T_inf = 300.0,
                        blowing = CouetteFilm(),
                    ),
                ),
            )
            f=n_faces(cp.def.setup.topology)
            @test c.surface_residual[f]<3e-12
            N=c.F_mass[2:3, f]
            ps=c.p_surface[2:3, f]
            Ys=ps .* [0.028, 0.044]
            Ys./=sum(Ys)
            Y∞=[0.4*0.028, 0.6*0.044]
            Y∞./=sum(Y∞)
            m=sum(N)
            if isinf(g)
                @test Ys≈Y∞ rtol=1e-10
            else
                expected=g==0 ? (m>=0 ? Ys : Y∞)*m :
                         Ys*m+(abs(m/g)<1e-8 ? g : m/expm1(m/g))*(Ys-Y∞)
                @test N≈expected rtol=1e-8 atol=1e-13
            end
            hs=Pyrolysis.States.component_enthalpies(cp.def.setup.laws, c.T_face[f])
            Hs=sum(c.F_mass[:, f] .* hs)
            qsurf=ds.k[end]*(c.T_face[f]-ds.T[end])/(0.01/4)
            @test c.F_energy[f]≈Hs-qsurf rtol=1e-10 atol=1e-9
        end
        for flow in (:darcy_velocity, :mass), P in (8e4, 1.2e5)
            R=flow===:darcy_velocity ? 1e6 : 1e4
            bc=ConvectivePressureBC(res; resistance = R, flow = flow)
            cp, ds, c, du=exchange_snapshot(gas_problem(; model, P, mass = bc, κ = 1e-12))
            f=n_faces(cp.def.setup.topology)
            rate=flow===:darcy_velocity ? c.darcy_velocity[f] : sum(c.F_mass[:, f])
            @test sum(c.p_surface[:, f])-1e5≈R*rate rtol=1e-8 atol=1e-6
        end
        # The resistance may be a law of the surface temperature, like a conductance.
        for P in (8e4, 1.2e5)
            Rlaw=T->1e4*(T/300.0)^1.7
            bc=ConvectivePressureBC(res; resistance = Rlaw, flow = :mass)
            cp, ds, c, du=exchange_snapshot(
                gas_problem(;
                    model,
                    P,
                    T = 600.0,
                    mass = bc,
                    κ = 1e-12,
                    thermal = ConvectiveBC(h = 20.0, T_inf = 300.0),
                ),
            )
            f=n_faces(cp.def.setup.topology)
            @test c.T_face[f]!=300.0
            @test sum(c.p_surface[:, f])-1e5≈Rlaw(c.T_face[f])*sum(c.F_mass[:, f]) rtol=1e-8 atol=1e-6
        end
    end
end

# The top face's reported Darcy velocity with what forms it: the outward sign,
# the half-cell length, the cell's mobility κ/μ at the half-path temperature as
# the face reads it, the cell's and the surface's partial pressures.
function boundary_darcy_terms(cp, ds, c)
    topo=cp.def.setup.topology
    kernel=find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    f=n_faces(topo)
    i, d=_boundary_cell(kernel, ds, topo, f)
    material=cp.def.setup.material
    Tpath=(ds.T_trial[i]+trial_temperature(c.T_face[f]))/2
    κ=transport_coefficients(ntuple(j->ds.ξ⁺[j, i], 3), Tpath, material, ds.φ[i]).κ
    return (;
        f,
        d,
        kernel,
        σ = _outward(topo, f, i),
        mob = κ/material.gas_viscosity(Tpath),
        pl = ds.p[2:3, i],
        ps = c.p_surface[2:3, f],
        v = c.darcy_velocity[f],
    )
end
# A sum of a few pressures, exact in 256-bit precision.
exact_sum(p) = sum(big.(p))

# The surface partial pressures `Ps x` sum to the surface pressure `Ps` only up
# to the rounding of the normalized mole fractions `x`. The Darcy velocity of
# the boundary half cell is `mob (Σpl − Ps)/d` with the drop rounded once from
# the cell's partial pressures and `Ps`, at states where `Σ(Ps x) ≠ Ps`: a
# solved mass film (`x` solved), a hydraulic resistance under either flow (`x`
# the reservoir's (0.7, 0.3) at the solved `Ps`). `v` is formed as
# `(mob ΔP)/d`, two roundings, so it lies within 2 eps of the value formed
# here; the drop from the partial pressures, `Σ(pl − ps)`, lies 1e3 times that
# far or more from ΔP. Under a prescribed gradient the velocity is
# `−mob ∂P/∂n`, three roundings, and exactly zero at a zero gradient, where the
# pore gas and the boundary's composition exchange by counter-diffusion alone.
function darcy_velocity_rounded_once()
    @testset "a gas boundary's Darcy velocity is mob (Σpl − Ps)/d, the drop rounded once: $(energy) form" for energy in
                                                                                                              (
        :temperature,
        :enthalpy,
    )
        film=GasReservoir(P = 1e5, T = 500.0, mole_fractions = (a = 0.4, b = 0.6))
        hydraulic=GasReservoir(P = 1e5, T = 500.0, mole_fractions = (a = 0.7, b = 0.3))
        for (P, κ, mass) in (
            (1e5+0.5, 1e-12, AmbientGasBC(film; film = MassTransferFilm(1e-3))),
            (
                1e5+10.0,
                1e-10,
                ConvectivePressureBC(hydraulic; resistance = 1e6, flow = :darcy_velocity),
            ),
            (
                1e5+10.0,
                1e-10,
                ConvectivePressureBC(hydraulic; resistance = 1e4, flow = :mass),
            ),
        )
            cp, ds, c, du=exchange_snapshot(gas_problem(; P, κ, mass); energy)
            b=boundary_darcy_terms(cp, ds, c)
            @test c.surface_residual[b.f]<2e-12
            Ps=mass isa ConvectivePressureBC ?
               positive_part(c.surface_pressure_raw[b.f], b.kernel.pressure_tolerance) : 1e5
            @test sum(b.ps)!=Ps
            ΔP=Float64(exact_sum(b.pl)-big(Ps))
            ΔPps=Float64(exact_sum(b.pl)-exact_sum(b.ps))
            @test abs(ΔPps-ΔP)>1e3*2eps()*abs(ΔP)
            @test b.v≈b.σ*b.mob*ΔP/b.d rtol=2eps()
        end
        for G in (0.0, 100.0, -100.0, 1e4)
            bc=NeumannPressureBC(
                gradient = G,
                T = 500.0,
                mole_fractions = (a = 0.4, b = 0.6),
            )
            cp, ds, c, du=exchange_snapshot(gas_problem(; κ = 1e-12, mass = bc); energy)
            b=boundary_darcy_terms(cp, ds, c)
            if G==0
                @test b.v==0
                @test c.F_mass[2, b.f]*c.F_mass[3, b.f]<0
            else
                @test b.v≈-b.σ*b.mob*G rtol=2eps()
            end
        end
    end
end
darcy_velocity_rounded_once()

# A drop of 0.010 to 0.022 Pa on 1e5 Pa through a permeable cell (κ = 1e-8 m²)
# whose Darcy flux carries the film's scale (g = 1e-3 kg/(m² s)), pore gas and
# reservoir of nearly opposite compositions. One ulp of the surface pressure
# (1.5e-11 Pa) is about 1e-9 of the drop: a drop formed from the surface
# partial pressures moves by that much as the composition unknowns move by ulps, and
# the composition rows sit on a floor of 3e-12 to 2e-11, above the solve's
# tolerance 2e-12. Formed from the surface pressure, it does not move with the
# composition, and the surface solve converges to its tolerance at the film's
# root.
function surface_solve_at_small_drop()
    @testset "the surface solve converges at a drop of a hundredth of a pascal: $(energy) form" for energy in
                                                                                                    (
        :temperature,
        :enthalpy,
    )
        g=1e-3
        res=GasReservoir(P = 1e5, T = 500.0, mole_fractions = (a = 0.05, b = 0.95))
        Y∞=[0.05*0.028, 0.95*0.044]
        Y∞./=sum(Y∞)
        for δ in (0.010, 0.014, 0.018, 0.022)
            cp, ds, c, du=exchange_snapshot(
                gas_problem(;
                    P = 1e5+δ,
                    κ = 1e-8,
                    x = (0.95, 0.05),
                    mass = AmbientGasBC(res; film = MassTransferFilm(g)),
                );
                energy,
            )
            f=n_faces(cp.def.setup.topology)
            @test c.surface_residual[f]<2e-12
            @test all(isfinite, du)
            @test c.darcy_velocity[f]>0
            N=c.F_mass[2:3, f]
            Ys=c.p_surface[2:3, f] .* [0.028, 0.044]
            Ys./=sum(Ys)
            m=sum(N)
            @test N≈Ys*m+m/expm1(m/g)*(Ys-Y∞) rtol=1e-8 atol=1e-13
        end
    end
end
surface_solve_at_small_drop()

@testset "assembled wall-only / Darcy-only layers transmit total flux" begin
    a=SolidComponent(:wall; ρ = 500.0, φ = 0.5, c = 1000.0, k = 0.2, λ = 1e-5, κ = 0.0)
    b=SolidComponent(
        :hydraulic;
        ρ = 500.0,
        φ = 0.5,
        c = 1000.0,
        k = 0.2,
        λ = 0.0,
        κ = 1e-12,
    )
    gas=GaseousComponent(:gas; M = 0.03, c = 1000.0, k = 0.03)
    mat=Material(name = :switch_layers, components = (a, b, gas), gas_viscosity = 1e-5)
    L=0.01
    T=500.0
    PL=2e5
    PR=1e5
    d=L/4
    p=PyrolysisProblem(
        mesh = uniform_mesh(L, 2),
        material = mat,
        T_initial = z->T,
        ξ_initial = [
            z->z<L/2 ? 500.0 : 0.0,
            z->z<L/2 ? 0.0 : 500.0,
            z->0.5*0.03*(z<L/2 ? PL : PR)/(R_GAS*T),
        ],
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
        ),
        tspan = (0.0, 0.01),
    )
    cp, ds, c, du=exchange_snapshot(p)
    # Quadratic from equality of the two half-path fluxes, the Darcy half at
    # its mean pressure, λ(PL-P)/d = κ(P²-PR²)/(2μd), solved entirely in high
    # precision from the original physical coefficients.
    reference=setprecision(256) do
        a=BigFloat(1e-12)/(2BigFloat(1e-5)*BigFloat(d))
        b=BigFloat(1e-5)/BigFloat(d)
        cc=-BigFloat(1e-5)*BigFloat(PL)/BigFloat(d)-a*BigFloat(PR)^2
        ps=(-b+sqrt(b*b-4a*cc))/(2a)
        Float64(
            BigFloat(0.03)*BigFloat(1e-5)*(BigFloat(PL)-ps)/(
                BigFloat(R_GAS)*BigFloat(T)*BigFloat(d)
            ),
        )
    end
    @test reference>0
    @test c.F_mass[3, 2]≈reference rtol=1e-13
    @test du[mass_index(cp.def.layout, 1, 3)]≈-du[mass_index(cp.def.layout, 2, 3)] rtol=1e-14
end

# The left side of a wood slab open to air through a hydraulic resistance, under
# a convective film, as the boundary kernel binds it: what the surface solve of
# its faces takes beside a face's data.
function resisted_side(model; resistance = 5e7, flow = :mass)
    λ, κ, transport=model===:lumped ? (1e-5, 0.0, LumpedTransfer()) :
                    model===:darcy ? (1e-6, 1e-13, LumpedTransfer()) :
                    (
        0.0,
        1e-13,
        DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0),
    )
    wood=SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = (0.10, 1e-4),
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
    gas=GaseousComponent(:gas; M = 0.06, c = 1800.0, k = 0.03)
    air=GaseousComponent(:air; M = 0.029, c = 1000.0, k = 0.026)
    material=Material(;
        name = :resisted_wood,
        components = (wood, char, gas, air),
        gas_transport = transport,
    )
    reservoir=GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
    cp=setup(
        PyrolysisProblem(;
            mesh = box_mesh([0.0, 0.02, 0.04], [0.0, 0.005, 0.01]),
            material,
            bc_set = BoundaryConditionSet(;
                thermal = (left = ConvectiveBC(h = 10.0, T_inf = 300.0),),
                mass = (left = ConvectivePressureBC(reservoir; resistance, flow),),
            ),
            T_initial = x->600.0,
            ξ_initial = [x->ξ for ξ in (450.0, 15.0, 0.5, 0.4)],
            tspan = (0.0, 1.0),
        );
        use_ale = false,
    )
    kernel=find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    p=findfirst(patch->patch.tag===:left, kernel.patches)
    return (;
        bound = kernel.exchange[p],
        thermal = kernel.patches[p].bc,
        material = cp.def.setup.material,
        laws = kernel.laws,
        radiation = kernel.radiation_model,
    )
end
surface_solve(side, data) = coupled_gas_boundary(
    side.bound,
    side.thermal,
    data,
    side.material,
    side.laws,
    0.0,
    side.radiation,
)

# Data of faces of such a side, of an open slab heated from above: states at
# which Newton's search over all the surface unknowns together ends without the
# root of the surface balances.
const RESISTED_RESERVOIR=(
    Pr = 101325.0,
    Tin = 300.0,
    x∞ = SVector(0.0, 1.0),
    Y∞ = SVector(0.0, 1.0),
    pbudget = 1.0,
)
const RESISTED_STATES=(;
    lumped = (;
        pl = SVector(868893.1736276845, 75948.24998241063),
        ξ = (
            343.6563287168348,
            27.335917820791323,
            5.9523727357993055,
            0.25147119886147173,
        ),
        φ = 0.7557091598438928,
        Ttrial = 796.0640615413201,
        Tcell = 796.0640615413201,
        d = 0.001,
        k = 0.1505846567481894,
        ε = 0.9104789264572223,
        a = 0.9104789264572223,
        RESISTED_RESERVOIR...,
    ),
    darcy = (;
        pl = SVector(215768.2149364586, 295.99392003889454),
        ξ = (
            35.10751890146132,
            104.47312027463438,
            1.4587484405781534,
            0.0009672137771180908,
        ),
        φ = 0.9185543650242289,
        Ttrial = 980.458,
        Tcell = 981.7960674766744,
        d = 0.0009962,
        k = 0.08779,
        ε = 0.9454209724615531,
        a = 0.9454209724615531,
        RESISTED_RESERVOIR...,
    ),
    dusty = (;
        pl = SVector(176121.55098030806, 138920.23379056464),
        ξ = (423.7728798784563, 17.80678003038586, 1.3837737747191952, 0.5275514818781178),
        φ = 0.7075920911752592,
        Ttrial = 649.9013530991159,
        Tcell = 649.9013530991159,
        d = 0.0009999999999999996,
        k = 0.15024508892925753,
        ε = 0.9061428682991998,
        a = 0.9061428682991998,
        RESISTED_RESERVOIR...,
    ),
)
const RESISTED_MODELS=(:lumped, :darcy, :dusty)

# The hydraulic balance `P_s − P_r − R flow` of a returned surface state over
# the solve's pressure scale.
function hydraulic_defect(s, data, R, flow)
    pscale=max(sum(data.pl), data.Pr, data.pbudget)
    return abs(s.rawPs-data.Pr-R*flow)/pscale
end

function resisted_root(model)
    data=RESISTED_STATES[model]
    s=surface_solve(resisted_side(model), data)
    @test s.residual<=2e-12
    @test hydraulic_defect(s, data, 5e7, sum(s.N))<=2e-12
    # The figures of these three states, not a property of the solve: a surface
    # balance can have its root outside the two pressures.
    @test data.Pr<s.rawPs<sum(data.pl)
end
@testset "the surface solve behind a hydraulic resistance keeps its root where Newton's search stalls: $(model)" for model in
                                                                                                                     RESISTED_MODELS

    resisted_root(model)
end

# The surface state of a solve, or the transport failure it ends by.
function root_or_failure(side, data)
    try
        return surface_solve(side, data)
    catch failure
        failure isa TransportFailure || rethrow()
        return failure
    end
end

# The resistance under `:darcy_velocity` is `5e7 ṁ/v` at the surface state a
# resistance of `5e7` to the mass flux gives.
function resisted_velocity(model)
    data=RESISTED_STATES[model]
    by_mass=surface_solve(resisted_side(model), data)
    resistance=5e7*sum(by_mass.N)/by_mass.v
    s=root_or_failure(resisted_side(model; resistance, flow = :darcy_velocity), data)
    @test s isa TransportFailure ||
          (s.residual<=2e-12 && hydraulic_defect(s, data, resistance, s.v)<=2e-12)
end
# The lumped wood has no permeability: its Darcy velocity is zero at every state.
@testset "the surface solve behind a hydraulic resistance returns its root or raises under `flow = :darcy_velocity`: $(model)" for model in
                                                                                                                                   (
    :darcy,
    :dusty,
)
    resisted_velocity(model)
end

function resisted_by_law(model)
    data=RESISTED_STATES[model]
    law=T->5e7*(T/300.0)^1.7
    s=root_or_failure(resisted_side(model; resistance = law), data)
    @test s isa TransportFailure || (
        s.residual<=2e-12 &&
        hydraulic_defect(s, data, law(trial_temperature(s.Ts)), sum(s.N))<=2e-12
    )
end
@testset "the surface solve behind a hydraulic resistance returns its root or raises under a resistance law of temperature: $(model)" for model in
                                                                                                                                          RESISTED_MODELS

    resisted_by_law(model)
end

# Data of such faces behind a resistance that rises with the surface temperature,
# at which Newton's search over all the surface unknowns together ends without
# the root of the surface balances.
const LAW_RESISTED_STATES=(;
    lumped = (;
        pl = SVector(1.479748689461009e6, 66467.48779392189),
        ξ = (
            324.33150737192875,
            32.167123157017855,
            10.152357489399257,
            0.22041185514646544,
        ),
        φ = 0.7659083711092598,
        Ttrial = 805.5916269140635,
        Tcell = 805.5916269140635,
        d = 0.001,
        k = 0.146581560966978,
        ε = 0.9124229450981601,
        a = 0.9124229450981601,
        RESISTED_RESERVOIR...,
    ),
    darcy = (;
        pl = SVector(213008.17146760478, 125808.34011106915),
        ξ = (
            423.7701250877639,
            17.807468728058954,
            1.6736874888930144,
            0.47778695204933314,
        ),
        φ = 0.7075935450925691,
        Ttrial = 649.864513216226,
        Tcell = 649.864513216226,
        d = 0.0009999999999999996,
        k = 0.15024166838048933,
        ε = 0.906143111719671,
        a = 0.906143111719671,
        RESISTED_RESERVOIR...,
    ),
    dusty = (;
        pl = SVector(200029.46456029353, 1592.4882697927485),
        ξ = (
            73.72954643742787,
            94.81761339064336,
            1.3932936433712515,
            0.005361319298748017,
        ),
        φ = 0.898170517158024,
        Ttrial = 930.5231390421721,
        Tcell = 930.5231390421721,
        d = 0.001,
        k = 0.0956747563810505,
        ε = 0.9405423592202348,
        a = 0.9405423592202348,
        RESISTED_RESERVOIR...,
    ),
)
function law_resisted_root(model)
    data=LAW_RESISTED_STATES[model]
    law=T->5e7*(T/300.0)^1.7
    s=@inferred surface_solve(resisted_side(model; resistance = law), data)
    @test s.residual<=2e-12
    @test hydraulic_defect(s, data, law(trial_temperature(s.Ts)), sum(s.N))<=2e-12
end
@testset "the surface solve behind a hydraulic resistance keeps its root where Newton's search stalls under a resistance law of temperature: $(model)" for model in
                                                                                                                                                           RESISTED_MODELS

    law_resisted_root(model)
end

# The solve's result is inferred through both of its starts, in plain numbers
# and with the derivatives of the cell's partial pressures and temperatures.
struct SurfaceSolveTag end
function resisted_types(model)
    data=RESISTED_STATES[model]
    side=resisted_side(model)
    call(data) = @inferred coupled_gas_boundary(
        side.bound,
        side.thermal,
        data,
        side.material,
        side.laws,
        0.0,
        side.radiation,
    )
    @testset "in plain numbers" begin
        s=call(data)
        @test s.residual<=2e-12
    end
    seeded(x, j) = ForwardDiff.Dual{SurfaceSolveTag}(x, ntuple(i->Float64(i==j), 4)...)
    dual=merge(
        data,
        (;
            pl = SVector(seeded(data.pl[1], 1), seeded(data.pl[2], 2)),
            Ttrial = seeded(data.Ttrial, 3),
            Tcell = seeded(data.Tcell, 4),
        ),
    )
    @testset "in dual numbers" begin
        s=call(dual)
        D=typeof(dual.Tcell)
        @test s.residual<=2e-12
        @test s.Ts isa D && s.rawPs isa D && s.v isa D
        @test eltype(s.ps)===D && eltype(s.N)===D
    end
end
@testset "the surface solve behind a hydraulic resistance is inferred through its second start: $(model)" for model in
                                                                                                              RESISTED_MODELS

    resisted_types(model)
end

# On a line a face's normal is ±1 and the conduction has no cross part, so a
# gas-bearing face conducts with the cell's floored conductivity and its own
# temperature, value and derivatives, wherever the floor acts or not.
struct ExchangeConductionTag end
@testset "a line's gas-bearing face conducts with the cell's floored conductivity and temperature" begin
    res=GasReservoir(P = 1e5, T = 300.0, mole_fractions = (a = 0.4, b = 0.6))
    dusty=DustyGas(
        tortuosity = 2.0,
        D_ref = 2e-5,
        T_ref = 300.0,
        P_ref = 1e5,
        pore_diameter = 1e-6,
    )
    # A value and its derivatives.
    parts(x) = (ForwardDiff.value(x), ForwardDiff.partials(x))
    for (model, κ) in ((LumpedTransfer(), 0.0), (LumpedTransfer(), 1e-12), (dusty, 1e-12)),
        energy in (:temperature, :enthalpy)

        cp=setup(
            gas_problem(;
                model,
                κ,
                P = 1.2e5,
                mass = AmbientGasBC(res),
                thermal = ConvectiveBC(h = 20.0, T_inf = 300.0),
            );
            energy_state = energy,
        )
        layout=cp.def.layout
        topo=cp.def.setup.topology
        kernel=find_kernel(ThermalBoundaryKernel, cp.def.kernels)
        patch=only(p for p in kernel.patches if p.tag===:top)
        f=only(patch.faces)
        n=length(cp.u0)
        # The exposed cell holds no mass: its conductivity is the floor's.
        emptied=copy(cp.u0)
        for j = 1:3
            emptied[mass_index(layout, 2, j)]=-1e-6*cp.u0[mass_index(layout, 2, j)]
        end
        states=(
            ("physical", copy(cp.u0)),
            ("trial", cp.u0 .* (1 .+ 0.03 .* sin.(1:n))),
            ("emptied", emptied),
        )
        for (name, u) in states,
            v in (
                u,
                [ForwardDiff.Dual{ExchangeConductionTag}(u[j], sin(j), cos(j)) for j = 1:n],
            )

            ds, c=buffers(cp.ws, cp.def, eltype(v))
            derive!(ds, v, layout, cp.def.setup)
            i, d=_boundary_cell(kernel, ds, topo, f)
            k, Tcell=_exchange_conduction(kernel, patch.bc, c, ds, topo, f, i, d)
            @test parts(k)==parts(ds.k[i])
            @test parts(Tcell)==parts(ds.T[i])
            name=="emptied"&&@test ForwardDiff.value(ds.k_physical[i])==0
        end
        # The face's record reads the same conductivity and temperature.
        for (name, u) in states[1:2]
            residual!(zero(u), u, cp.def, 0.0, cp.ws)
            ds, c=buffers(cp.ws, cp.def, Float64)
            i, d=_boundary_cell(kernel, ds, topo, f)
            st=kernel.states[f]
            @test st.k_eff==ds.k[i]
            @test st.T_cell==ds.T[i]
            @test st.q_conducted==ds.k[i]*(st.T_surface-ds.T[i])/d
        end
    end
end

@testset "the analogy film is the twin of the convective film" begin
    res=GasReservoir(P = 1e5, T = 300.0, mole_fractions = (a = 0.4, b = 0.6))
    Y∞=[0.4*0.028, 0.6*0.044]
    Y∞./=sum(Y∞)
    h=20.0
    # Constant heat capacities, so c_p,∞ does not depend on the film temperature.
    cp∞=Y∞[1]*1000.0+Y∞[2]*1200.0
    for P in (8e4, 1.2e5), Le in (1.0, 2.5), combined in (false, true)
        conv=ConvectiveBC(h = h, T_inf = 300.0, blowing = CouetteFilm())
        thermal=combined ? HeatFluxBC(1e4)+conv : conv
        g=h/(cp∞*Le^(2/3))
        cpA, _, cA, _=exchange_snapshot(
            gas_problem(;
                P,
                mass = AmbientGasBC(res; film = AnalogyFilm(Le = Le)),
                thermal,
            ),
        )
        cpE, _, cE, _=exchange_snapshot(
            gas_problem(; P, mass = AmbientGasBC(res; film = MassTransferFilm(g)), thermal),
        )
        f=n_faces(cpA.def.setup.topology)
        @test cA.F_mass[:, f]≈cE.F_mass[:, f] rtol=1e-12
        @test cA.p_surface[:, f]≈cE.p_surface[:, f] rtol=1e-12
        @test cA.F_energy[f]≈cE.F_energy[f] rtol=1e-12
        @test cA.T_face[f]≈cE.T_face[f] rtol=1e-12
        @test cA.surface_residual[f]<3e-12
    end
    # The default of AmbientGasBC is the analogy film.
    @test AmbientGasBC(res).film isa AnalogyFilm
    cpD, _, cD, _=exchange_snapshot(
        gas_problem(;
            P = 8e4,
            mass = AmbientGasBC(res),
            thermal = ConvectiveBC(h = h, T_inf = 300.0),
        ),
    )
    cpA, _, cA, _=exchange_snapshot(
        gas_problem(;
            P = 8e4,
            mass = AmbientGasBC(res; film = AnalogyFilm()),
            thermal = ConvectiveBC(h = h, T_inf = 300.0),
        ),
    )
    f=n_faces(cpD.def.setup.topology)
    @test cD.F_mass[:, f]==cA.F_mass[:, f]
    # Without a convective condition, or against a vacuum, the twin film is
    # absent and the reservoir is in direct contact, exactly as `film = nothing`.
    for (P, Pr, thermal) in (
        (8e4, 1e5, AdiabaticBC()),
        (1.2e5, 1e5, HeatFluxBC(1e4)),
        (8e4, 0.0, ConvectiveBC(h = h, T_inf = 300.0)),
    )
        r=GasReservoir(P = Pr, T = 300.0, mole_fractions = (a = 0.4, b = 0.6))
        cpA, _, cA, _=exchange_snapshot(
            gas_problem(; P, mass = AmbientGasBC(r; film = AnalogyFilm()), thermal),
        )
        cpN, _, cN, _=exchange_snapshot(
            gas_problem(; P, mass = AmbientGasBC(r; film = nothing), thermal),
        )
        f=n_faces(cpA.def.setup.topology)
        @test cA.F_mass[:, f]==cN.F_mass[:, f]
        @test cA.p_surface[:, f]==cN.p_surface[:, f]
        @test cA.F_energy[f]==cN.F_energy[f]
        @test cA.T_face[f]==cN.T_face[f]
    end
end

@testset "a NaN trial temperature is the surface solve's transport failure: $(energy) form" for energy in
                                                                                                (
    :temperature,
    :enthalpy,
)
    res=GasReservoir(P = 1e5, T = 300.0, mole_fractions = (a = 0.4, b = 0.6))
    conv=ConvectiveBC(h = 20.0, T_inf = 300.0)
    # Laws of the temperature, so the NaN reaches each of them: the analogy
    # film's heat capacity, a film conductance and a hydraulic resistance. The
    # integrator rejects a step whose residual raises a transport failure.
    for problem in (
        gas_problem(;
            mass = AmbientGasBC(res),
            thermal = conv,
            c_a = CallableProperty(T->1000.0+0.2T),
        ),
        gas_problem(;
            mass = AmbientGasBC(res; film = MassTransferFilm(T->0.01+1e-6T)),
            thermal = conv,
        ),
        gas_problem(;
            mass = ConvectivePressureBC(
                res;
                resistance = T->1e3+T,
                flow = :mass,
                film = nothing,
            ),
            thermal = conv,
            κ = 1e-12,
        ),
    )
        cp=setup(problem; energy_state = energy)
        u=copy(cp.u0)
        u[energy_index(cp.def.layout, 2)]=NaN
        @test_throws TransportFailure residual!(zero(u), u, cp.def, 0.0, cp.ws)
    end
    # A reservoir gas without a heat capacity has no analogy film at any state.
    cp=setup(
        gas_problem(; mass = AmbientGasBC(res), thermal = conv, c_a = 0.0, c_b = 0.0);
        energy_state = energy,
    )
    @test_throws ArgumentError residual!(zero(cp.u0), cp.u0, cp.def, 0.0, cp.ws)
end

# A purged face carrying the pooling model: matrix, one volatile and nitrogen,
# the volatile at a pore-transport molar mass `Mpore` the model need not share.
function pool_problem(;
    volatiles = GasSpecies(:pyrolysate; M = 0.042, c = 2000.0, k = 0.05, V_D = 65.4),
    Mpore = 0.070,
    P = 1.002e5,
    xv = 0.9,
    T = 870.0,
    κ = 2e-12,
    film = AnalogyFilm(),
    blowing = PoolingFilm(NITROGEN; volatiles),
    thermal = HeatFluxBC(5e3)+ConvectiveBC(h = 11.2, T_inf = 360.0, blowing = blowing),
    reservoir = (N2 = 1.0,),
    cells = 2,
)
    solid=SolidComponent(
        :matrix;
        ρ = 500.0,
        ρ_intrinsic = 1000.0,
        c = 1000.0,
        k = 0.2,
        λ = 1e-5,
        κ = κ,
    )
    vol=GaseousComponent(:volatiles; M = Mpore, c = 2000.0, k = 0.05)
    n2=GaseousComponent(:N2; M = 0.028014, c = 1100.0, k = 0.05)
    mat=Material(name = :pooled_face, components = (solid, vol, n2))
    ξ=(500.0, 0.5*P*xv*Mpore/(R_GAS*T), 0.5*P*(1-xv)*0.028014/(R_GAS*T))
    PyrolysisProblem(
        mesh = uniform_mesh(0.01, cells),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = thermal, bottom = AdiabaticBC()),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 1e5, T = 360.0, mole_fractions = reservoir);
                    film = film,
                ),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z->T,
        ξ_initial = [z->ξ[j] for j = 1:3],
        tspan = (0.0, 0.01),
    )
end

@testset "a pooling face exchanges gas through the model's own molar film" begin
    BC=Pyrolysis.BoundaryConditions
    surrogate=GasSpecies(:pyrolysate; M = 0.042, c = 2000.0, k = 0.05, V_D = 65.4)
    mma=GasSpecies(:MMA; M = 0.100, c = 2000.0, k = 0.03, V_D = 110.2)
    ψs=Float64[]
    ingress=false
    for (volatiles, Mpore) in ((surrogate, 0.070), (mma, 0.100)),
        P in (1.0005e5, 1.002e5, 1.005e5, 1.01e5)

        model=PoolingFilm(NITROGEN; volatiles)
        cp, ds, c, du=exchange_snapshot(
            pool_problem(; volatiles, Mpore, P, blowing = model),
        )
        f=n_faces(cp.def.setup.topology)
        mat=cp.def.setup.material
        @test c.surface_residual[f]<3e-12
        @test all(isfinite, du)
        N=c.F_mass[2:3, f]
        @test N[1]>0
        ingress|=N[2]<0                 # nitrogen diffusing in against the outflow
        # The solved surface state, in the material's basis.
        w=c.p_surface[2:3, f] .* [Mpore, 0.028014]
        Ys=w/sum(w)
        Y=(0.0, Ys[1], Ys[2])
        Ts=c.T_face[f]
        # The film the model states, with moles counted at its molar masses,
        # carries exactly the pore fluxes: mass and moles balance.
        Mf=collect(BC.film_molar_masses(model, mat)[2:3])
        @test Mf==[volatiles.molar_mass, NITROGEN.molar_mass]
        n=Ys ./ Mf
        g=BC.pooling_film_conductance(model, Y, mat, Ts, 360.0)
        F=molar_film_flux(n/sum(n), [0.0, 1.0], sum(N ./ Mf), g/NITROGEN.molar_mass, Mf)
        @test F≈N rtol=1e-9 atol=1e-15
        @test sum(F)≈sum(N) rtol=1e-9
        @test sum(F ./ Mf)≈sum(N ./ Mf) rtol=1e-9
        # Heat and gas exchange share one ψ.
        p=BC.pooling_factor(model, Y, mat, Ts, 360.0)
        st=find_kernel(Pyrolysis.Kernels.ThermalBoundaryKernel, cp.def.kernels).states[f]
        @test st.pooling_factor≈p.ψ rtol=1e-12
        @test st.face_fraction≈p.Y rtol=1e-12
        volatiles===mma && push!(ψs, p.ψ)
    end
    # The heavy gas crosses the switch over the sweep and the Newton holds,
    # with nitrogen entering against the outflow at the low end.
    @test minimum(ψs)<0.8<0.95<maximum(ψs)
    @test ingress

    # Nitrogen alone at the reservoir state: nothing crosses the face, and ψ
    # is the switch's value at Λ = 1.
    cp, ds, c, du=exchange_snapshot(pool_problem(; P = 1e5, xv = 0.0, T = 360.0))
    f=n_faces(cp.def.setup.topology)
    @test maximum(abs, c.F_mass[:, f])<1e-14
    st=find_kernel(Pyrolysis.Kernels.ThermalBoundaryKernel, cp.def.kernels).states[f]
    @test c.T_face[f]>360.0
    @test st.pooling_factor≈0.999003997 atol=1e-9

    # The face's own film is the default; everything that would leave its gas
    # exchange without the model's ψ, or ambiguous, is refused.
    conv=ConvectiveBC(
        h = 11.2,
        T_inf = 360.0,
        blowing = PoolingFilm(NITROGEN; volatiles = surrogate),
    )
    @test_throws ArgumentError exchange_snapshot(
        pool_problem(; film = MassTransferFilm(9.41e-3)),
    )
    @test_throws ArgumentError exchange_snapshot(
        pool_problem(; film = AnalogyFilm(Le = 1.3)),
    )
    @test_throws ArgumentError exchange_snapshot(
        pool_problem(; thermal = conv+ConvectiveBC(h = 2.0, T_inf = 360.0)),
    )
    @test_throws ArgumentError exchange_snapshot(
        pool_problem(; reservoir = (volatiles = 0.1, N2 = 0.9)),
    )

    # The resolved film is inferred through combined conditions.
    K=Pyrolysis.Kernels
    th=HeatFluxBC(1e4)+conv+RadiativeBC(T_inf = 360.0)
    @test @inferred(K._resolve_film(AnalogyFilm(), th)) isa K.PoolingGasFilm
    @test @inferred(
        K._resolve_film(
            AnalogyFilm(),
            HeatFluxBC(1e4)+ConvectiveBC(h = 11.2, T_inf = 360.0),
        )
    ) isa AnalogyFilm
    @test @inferred(K._resolve_film(AnalogyFilm(), HeatFluxBC(1e4))) === nothing
end

@testset "the pooling film's Jacobian" begin
    for P in (1.002e5, 1.01e5), energy in (:temperature, :enthalpy)
        mma=GasSpecies(:MMA; M = 0.100, c = 2000.0, k = 0.03, V_D = 110.2)
        cp=setup(
            pool_problem(; volatiles = mma, Mpore = 0.100, P, cells = 3);
            energy_state = energy,
        )
        def, ws, cj=cp.def, cp.ws, cp.jacobian
        u=copy(cp.u0)
        Jd=dense_jacobian(def, ws, u, 0.0)
        @test all(isfinite, Jd)
        @test isempty(missing_entries(Jd, cj.pattern))
        J=jac_prototype(cj)
        jacobian!(J, cj, u, 0.0)
        @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
        # Automatic derivatives through the implicit surface root against
        # central differences of the residual.
        du⁺=zero(u)
        du⁻=zero(u)
        Jf=similar(Jd)
        for j in eachindex(u)
            h=1e-6*max(abs(u[j]), 1e-6)
            v=copy(u)
            v[j]+=h
            residual!(du⁺, v, def, 0.0, ws)
            v[j]-=2h
            residual!(du⁻, v, def, 0.0, ws)
            Jf[:, j]=(du⁺-du⁻)/(2h)
        end
        @test compare_entries(Jf, Jd; rtol = 1e-5).passed
    end
end
