using Test, Pyrolysis, ForwardDiff
using Pyrolysis.Integration:
    PressureErrorNorm,
    pressure_error,
    kencarp4_policy,
    rodas5p_policy,
    fbdf_policy,
    PressureErrorDual,
    PressureErrorTag,
    PORE_VOLUME_ROUNDOFF,
    _pore_roundoff,
    _condensed_volume
using Pyrolysis.States: mass_index, energy_index, position_index, area_index
using Pyrolysis.States:
    dimension,
    is_moving,
    has_chi,
    holds_gas,
    energy_state,
    TemperatureState,
    invert_caloric,
    n_components
using Pyrolysis.Meshes: n_cells, n_nodes, geometry!, MeshGeometry, shell_volume, face_area
using Pyrolysis.Materials: R_GAS, DepletionLimiter

include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

function pressure_fixture(; cells = 3)
    solid=SolidComponent(
        :matrix;
        ρ = 500.0,
        ρ_intrinsic = T->1000.0 / (1+1e-4*(T-300)),
        c = 1200.0,
        k = 0.2,
        λ = 0.0,
    )
    gas=GaseousComponent(:air; M = 0.029, c = 1000.0, k = 0.03)
    mat=Material(name = :sealed_heating, components = (solid, gas))
    PyrolysisProblem(
        mesh = uniform_mesh(0.01, cells),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(1e4), bottom = AdiabaticBC()),
            mass = (top = ImpermeableBC(), bottom = ImpermeableBC()),
        ),
        T_initial = z->300.0,
        ξ_initial = [z->500.0, z->0.5*1e5*0.029/(R_GAS*300)],
        tspan = (0.0, 0.2),
    )
end
_norm_bytes(norm, u, e, abstol, reltol) =
    @allocated pressure_error(norm, u, u, e, abstol, reltol)
@testset "proposed-state pressure error" begin
    for energy in (:temperature, :enthalpy)
        cp=setup(
            pressure_fixture();
            energy_state = energy,
            pressure_tolerance = 0.01,
            reltol = 1e-10,
        )
        norm=PressureErrorNorm(cp)
        layout=cp.def.layout
        # A gas error with the same old mass scaling must be more restrictive
        # after the pore volume is reduced. The scale is recomputed at u.
        u=copy(cp.u0)
        e=zero(u)
        j=mass_index(layout, 1, 2)
        e[j]=1.0
        base=pressure_error(norm, u, u, e, cp.abstol, cp.reltol)
        u[mass_index(layout, 1, 1)]*=1.5
        if energy===:enthalpy
            # Keep T=300 by rebuilding the exact sensible inventory at T_REF.
            u[energy_index(layout, 1)]=cp.u0[energy_index(layout, 1)]*1.5
        end
        compressed=pressure_error(norm, u, u, e, cp.abstol, cp.reltol)
        @test compressed>1.9base
        # Thermal error alone changes pressure even with exact gas mass.
        e.=0
        e[energy_index(layout, 1)]=1e7
        @test pressure_error(norm, cp.u0, cp.u0, e, cp.abstol, cp.reltol)>0
        # A solve calls the norm several times a step, on components of different types.
        _norm_bytes(norm, cp.u0, e, cp.abstol, cp.reltol)
        @test _norm_bytes(norm, cp.u0, e, cp.abstol, cp.reltol)==0
    end
end
@testset "pressure control in supported steppers" begin
    for energy in (:temperature, :enthalpy),
        policy in (kencarp4_policy, rodas5p_policy, fbdf_policy)

        sol=solve(
            pressure_fixture();
            energy_state = energy,
            pressure_tolerance = 0.1,
            reltol = 1e-7,
            saveat = 0.05,
            integrator_policy = policy(),
        )
        @test completed(sol)
        @test sol.T[end, end]>300
        @test maximum(abs, (sol.m[2, :, end] ./ sol.m[2, :, 1] .- 1))*1e5 < 0.01
        @test sol.statistics.pressure_error_evaluations>0
        @test all(isfinite, sol.T)
    end
end

# A closed gas inventory compressed by a mass-conserving condensed reaction.
# m_A=m_A0 exp(-kt), V/V0=e^(-kt)+(ρ_A/ρ_B)(1-e^(-kt));
# the pore volume follows the two intrinsic densities.
function compressing_pores()
    T=600.0
    P=1e5
    ρ=500.0
    k=0.5
    mat=Material(
        name = :pore_compression,
        components = (
            SolidComponent(:A; ρ = ρ, φ = 0.3, c = 1000.0, k = 0.2, λ = 0.0),
            SolidComponent(:B; ρ = 4ρ, φ = 0.05, c = 1000.0, k = 0.2, λ = 0.0),
            GaseousComponent(:gas; M = 0.03, c = 1000.0, k = 0.03),
        ),
        reactions = (Reaction(:compact, 1=>2; A = k, E = 0.0, h = 0.0),),
        depletion_limiter = DepletionLimiter(enabled = false),
    )
    problem=PyrolysisProblem(
        mesh = uniform_mesh(0.01, 3),
        material = mat,
        bc_set = BoundaryConditionSet(),
        T_initial = z->T,
        ξ_initial = [z->ρ, z->0.0, z->0.3*P*0.03/(R_GAS*T)],
        tspan = (0.0, 8.0),
        output_times = collect(0.0:0.5:8.0),
    )
    exact=t->P*0.3/(0.3*exp(-k*t)+0.05/4*(1-exp(-k*t)))
    return problem, exact
end
@testset "pressure control through shrinking pore volume ($energy)" for energy in (
    :temperature,
    :enthalpy,
)
    problem, exact=compressing_pores()
    for policy in (kencarp4_policy, rodas5p_policy, fbdf_policy)
        # FBDF's first-order startup from an exactly absent product can need
        # a step below 1e-12 at this condensed-mass tolerance. This is its
        # ordinary state-error test, not a pressure-domain rejection.
        common=(
            energy_state = energy,
            use_ale = true,
            dtmin = 1e-16,
            integrator_policy = policy(),
        )
        tight=solve(
            problem;
            common...,
            pressure_tolerance = 0.001,
            reltol = 1e-10,
            abstol = 1e-12,
        )
        @test completed(tight)
        @test maximum(abs.(tight.gas.pressure[1, :] ./ exact.(tight.t) .- 1))<1e-7
        for ptol in (0.1, 0.01)
            sol=solve(
                problem;
                common...,
                pressure_tolerance = ptol,
                reltol = 1e-9,
                abstol = 1e-11,
            )
            @test completed(sol)
            @test sol.statistics.pressure_error_evaluations>0
            @test maximum(abs.(sol.T .- 600.0))<1e-6
            @test sol.gas.porosity[1, end]<0.1
            # Local budgets do not bound accumulated global error. This
            # explicit comparison qualifies the controller on this trajectory.
            @test maximum(abs.(sol.gas.pressure .- tight.gas.pressure))<20ptol
        end
    end
end

# The norm reads the cell volumes of the proposed state: on a fixed mesh the
# reference's, on a moving one those of the proposed node positions, with the
# share of the pore volume round-off leaves unresolved. A wood pyrolysing into
# a gas beside air, its gas moving by `model` (`:lumped`, `:darcy`, `:dusty`),
# or held in its pores (`closed`).
function norm_wood(model; closed = false)
    λ, κ, transport=if closed
        0.0, 0.0, LumpedTransfer()
    elseif model===:lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model===:darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0,
        1e-13,
        DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    virgin=SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = (0.10, 1e-4),
        ε = 0.9,
        λ = λ,
        κ = κ,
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
    rxn=Reaction(
        :pyrolysis,
        1=>(2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (virgin, char, gas, air),
        reactions = (rxn,),
        gas_transport = transport,
    )
end
const NORM_MODELS = (:lumped, :darcy, :dusty)
norm_heated() =
    RadiativeFluxBC(5e4)+RadiativeBC(T_inf = 300.0)+ConvectiveBC(h = 10.0, T_inf = 300.0)
# Temperature and concentrations graded along `s` of the position.
norm_problem(mesh, material, thermal, mass, s) = PyrolysisProblem(
    mesh = mesh,
    material = material,
    bc_set = BoundaryConditionSet(; thermal, mass),
    T_initial = x->600.0+2e4*s(x),
    ξ_initial = [x->450.0-1e4*s(x), x->15.0+1e3*s(x), x->0.5+20s(x), x->0.4],
    tspan = (0.0, 1.0),
)
# Air at the reservoir's pressure through the analogy film.
norm_film() =
    AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,)))
# A stretched line heated on top, exchanging gas with air there.
norm_line(model; kw...) = norm_problem(
    stretched_mesh(0.01, 8, 1.1; kw...),
    norm_wood(model),
    (top = norm_heated(), bottom = AdiabaticBC()),
    (top = norm_film(), bottom = ImpermeableBC()),
    z->z,
)
# A planar box, a meridian section or a column moving gas, heated on top and
# exchanging gas with air there, its other sides closed.
norm_open(mesh, model) = norm_problem(
    mesh,
    norm_wood(model),
    (top = norm_heated(), bottom = AdiabaticBC()),
    (top = norm_film(), bottom = ImpermeableBC()),
    x->x[end],
)
# A planar box and a meridian section holding a closed gas, heated on top.
norm_closed(mesh) = norm_problem(
    mesh,
    norm_wood(:lumped; closed = true),
    (top = norm_heated(), bottom = AdiabaticBC()),
    (top = ImpermeableBC(), bottom = ImpermeableBC()),
    x->x[end],
)
norm_box() =
    box_mesh(collect(range(0.0, 0.04; length = 5)), collect(range(0.0, 0.01; length = 4)))
# Graded, so that no two cells share a volume.
norm_graded_box() = box_mesh([0.0, 0.007, 0.016, 0.027, 0.04], [0.0, 0.002, 0.005, 0.01])
norm_meridian() = box_mesh(
    collect(range(0.0, 0.02; length = 5)),
    collect(range(0.0, 0.01; length = 7));
    coordinates = Cylindrical(),
)

# The pressure-error ratio of one cell: each gas against its share of the
# budget, and their sum against the whole, neither below the unresolved share.
function norm_cell(norm, m, T, W, unresolved, reltol)
    ref=norm.cp.def.setup.reference
    ng=length(norm.gas)
    worst=0.0
    sumerror=0.0
    P=0.0
    for k = 1:ng
        p=m[norm.gas[k]]*R_GAS*T/(norm.masses[k]*W)
        ep=abs(ForwardDiff.partials(p)[1])
        pj=max(ForwardDiff.value(p), 0.0)
        isfinite(ep)||return Inf
        worst=max(worst, ep/max(ref.pressure_tolerance/ng+reltol*pj, unresolved*pj))
        sumerror+=ep
        P+=pj
    end
    return max(worst, sumerror/max(ref.pressure_tolerance+reltol*P, unresolved*P))
end
# The norm with each cell's volume `volume(i, x, A)` from the proposed node
# positions `x` and cross section `A`, and its unresolved share
# `roundoff(i, x, A, W)`.
function norm_with(volume, roundoff, norm, u, uprev, scaled_error, abstol, reltol)
    def=norm.cp.def
    setup=def.setup
    layout=def.layout
    NC=n_components(setup.material)
    ud=copy(norm.state)
    for j in eachindex(u)
        e=scaled_error[j]*(abstol[j]+reltol*max(abs(u[j]), abs(uprev[j])))
        ud[j]=ForwardDiff.Dual{PressureErrorTag}(u[j], e)
    end
    D=dimension(layout)
    x=[
        is_moving(layout) ? ud[position_index(layout, nd, k)] :
        PressureErrorDual(setup.reference.positions[D*(nd-1)+k]) for nd = 1:n_nodes(layout)
        for k = 1:D
    ]
    A=has_chi(layout) ? ud[area_index(layout)] :
      PressureErrorDual(setup.reference.cross_section)
    worst=0.0
    for i = 1:n_cells(layout)
        layout.mask[energy_index(layout, i)]||continue
        holds_gas(setup.mask, i)||continue
        m=ntuple(j->ud[mass_index(layout, i, j)], Val(NC))
        T=if energy_state(layout) isa TemperatureState
            ud[energy_index(layout, i)]
        else
            first(
                invert_caloric(
                    setup.caloric,
                    setup.laws,
                    ud[energy_index(layout, i)],
                    m,
                    i,
                    norm.cp.ws.derived.T_warm[i],
                ),
            )
        end
        W=volume(i, x, A)-_condensed_volume(setup.material.components, m, T, 1, zero(T))
        ForwardDiff.value(W)>0&&ForwardDiff.value(T)>0||return Inf
        unresolved=roundoff(i, x, A, ForwardDiff.value(W))
        worst=max(worst, norm_cell(norm, m, T, W, unresolved, reltol))
    end
    return worst
end
# A fixed mesh: the volumes `geometry!` gives at the reference positions.
function norm_by_geometry(norm, args...)
    setup=norm.cp.def.setup
    g=MeshGeometry{PressureErrorDual}(setup.topology)
    geometry!(
        g,
        PressureErrorDual.(setup.reference.positions),
        PressureErrorDual(setup.reference.cross_section),
        setup.topology,
    )
    return norm_with((i, x, A)->g.cell_volume[i], (i, x, A, W)->0.0, norm, args...)
end
# A moving line: the proposed volume of each cell from its two nodes, and the
# round-off of the face at the larger one; `volume` and `roundoff` scale them.
function norm_by_nodes(norm, args...; volume = 1.0, roundoff = 1.0)
    topo=norm.cp.def.setup.topology
    V(i, x, A) = begin
        n0, n1=topo.cells[i].nodes
        shell_volume(topo.coordinates, x[n0], x[n1], A)*volume
    end
    R(i, x, A, W) = begin
        n0, n1=topo.cells[i].nodes
        r=max(abs(ForwardDiff.value(x[n0])), abs(ForwardDiff.value(x[n1])))
        roundoff*PORE_VOLUME_ROUNDOFF*eps(r)*face_area(
            topo.coordinates,
            r,
            ForwardDiff.value(A),
        )/W
    end
    return norm_with(V, R, norm, args...)
end
# A section under a lateral shrinkage law: each cell's volume from the shoelace sum over
# its proposed corners times the depth `depth(Θ₀, A)`, by default the law's, and the
# round-off of its largest face at its largest coordinate.
function norm_by_corners(norm, args...; depth = (Θ₀, A)->Θ₀*sqrt(A/Θ₀))
    topo=norm.cp.def.setup.topology
    Θ₀=topo.cross_section
    corners(i, x) = map(a->topo.cells[i].nodes[a], (1, 2, 4, 3)) .|> nd->(x[2nd-1], x[2nd])
    V(i, x, A) = begin
        p=corners(i, x)
        depth(Θ₀, A)*sum(q->p[q][1]*p[mod1(q+1, 4)][2]-p[mod1(q+1, 4)][1]*p[q][2], 1:4)/2
    end
    R(i, x, A, W) = begin
        p=map(c->ForwardDiff.value.(c), corners(i, x))
        side=maximum(q->hypot((p[mod1(q+1, 4)] .- p[q])...), 1:4)
        r=maximum(c->maximum(abs, c), p)
        PORE_VOLUME_ROUNDOFF*eps(r)*side*ForwardDiff.value(depth(Θ₀, A))/W
    end
    return norm_with(V, R, norm, args...)
end
# A state off the start: masses and energy rows moved by up to 3 %.
norm_state(cp) = cp.u0 .* (1 .+ 0.03 .* sin.(1:length(cp.u0)))
# The same state of a section under a lateral shrinkage law whose cross section has
# fallen to `ratio` of its start, its nodes drawn towards the law's plane to match.
function norm_shrunk_state(cp, ratio)
    L=cp.def.layout
    (; axis, origin)=cp.def.closure.lateral
    u=norm_state(cp)
    u[area_index(L)]=ratio*cp.def.setup.topology.cross_section
    for nd = 1:n_nodes(L)
        r=position_index(L, nd, axis)
        u[r]=origin+sqrt(ratio)*(cp.u0[r]-origin)
    end
    return u
end

@testset "the pressure-error norm on a fixed mesh reads the reference volumes" begin
    decks=(
        ("line", model->norm_line(model; coordinates = Cylindrical())),
        ("box", model->norm_closed(norm_graded_box())),
        ("meridian section", model->norm_closed(norm_meridian())),
        ("box moving gas", model->norm_open(norm_graded_box(), model)),
        ("meridian section moving gas", model->norm_open(norm_meridian(), model)),
    )
    for (name, build) in decks, model in NORM_MODELS, energy in (:temperature, :enthalpy)
        cp=setup(build(model); energy_state = energy)
        norm=PressureErrorNorm(cp)
        u=norm_state(cp)
        e=0.3 .* sin.(1:length(u))
        a=pressure_error(norm, u, cp.u0, e, cp.abstol, cp.reltol)
        @test a>0
        @test a==norm_by_geometry(norm, u, cp.u0, e, cp.abstol, cp.reltol)
    end
end

# A column one cell wide holds its line's cells, their volumes the line's to
# round-off: each row's tolerance is the line's to round-off.
function norm_column_tolerances(model, energy)
    line=setup(norm_line(model); energy_state = energy)
    z=line.def.setup.reference.positions
    column=setup(norm_open(box_mesh([0.0, 1.0], z), model); energy_state = energy)
    L1, L2=line.def.layout, column.def.layout
    @test n_cells(L2)==n_cells(L1)
    worst=0.0
    for i = 1:n_cells(L1)
        rows=((mass_index(L1, i, j), mass_index(L2, i, j)) for j = 1:n_components(L1))
        for (a, b) in (rows..., (energy_index(L1, i), energy_index(L2, i)))
            worst=max(worst, abs(column.abstol[b]-line.abstol[a])/line.abstol[a])
        end
    end
    @test worst<=1e-12
    @test column.reltol==line.reltol
end
@testset "the tolerances of a column one cell wide are its line's: $(model), $(energy) form" for model in
                                                                                                 NORM_MODELS,
    energy in (:temperature, :enthalpy)

    norm_column_tolerances(model, energy)
end

@testset "the pressure-error norm of a moving line is the line's own" begin
    n, equal, seen=0, 0, 0
    for kw in ((;), (; coordinates = Cylindrical()), (; coordinates = Spherical())),
        model in NORM_MODELS,
        energy in (:temperature, :enthalpy)

        cp=setup(norm_line(model; kw...); use_ale = true, energy_state = energy)
        norm=PressureErrorNorm(cp)
        L=cp.def.layout
        for s = 1:4
            # Nodes moved by up to 0.5 %.
            u=copy(cp.u0)
            for nd = 2:(n_cells(L)+1)
                u[position_index(L, nd, 1)]*=1-1e-3*s*(1+0.3*sin(nd))
            end
            e=0.3 .* sin.(s .* (1:length(u)))
            a=pressure_error(norm, u, cp.u0, e, cp.abstol, cp.reltol)
            b=norm_by_nodes(norm, u, cp.u0, e, cp.abstol, cp.reltol)
            n+=1
            equal+=a==b
            seen+=b!=norm_by_nodes(
                norm,
                u,
                cp.u0,
                e,
                cp.abstol,
                cp.reltol;
                volume = 1+1e-12,
            )
        end
    end
    @test equal==n==72
    # The comparison sees volumes larger by 1e-12 of themselves, which the rounding of
    # the norm cannot absorb.
    @test seen==n
end

const NORM_DEPTHS = (1.0, 0.05)
# The norm of a section under a lateral shrinkage law `Θ₀` deep at the start, against the
# norm written out with the depth of the proposed area, and what the area's error adds.
function norm_reads_the_depth(energy, Θ₀)
    mesh=box_mesh(
        collect(range(0.0, 0.03; length = 7)),
        lateral_heights(4);
        cross_section = Θ₀,
    )
    cp=setup(lateral_section(mesh); use_ale = true, energy_state = energy)
    norm=PressureErrorNorm(cp)
    u=norm_shrunk_state(cp, 0.87)
    off(a, b) = abs(a-b)/b
    e=0.3 .* sin.(1:length(u))
    a=pressure_error(norm, u, cp.u0, e, cp.abstol, cp.reltol)
    b=norm_by_corners(norm, u, cp.u0, e, cp.abstol, cp.reltol)
    @test 0<a<Inf
    @test off(a, b)<=1e-12
    # The error of the area alone moves the pore volumes through the depth, which a
    # depth held at the start's would not.
    alone=zeros(length(u))
    alone[area_index(cp.def.layout)]=0.3
    share=pressure_error(norm, u, cp.u0, alone, cp.abstol, cp.reltol)
    written=norm_by_corners(norm, u, cp.u0, alone, cp.abstol, cp.reltol)
    held(Θ₀, A) = PressureErrorDual(Θ₀)
    without=norm_by_corners(norm, u, cp.u0, alone, cp.abstol, cp.reltol; depth = held)
    @info "the pressure-error norm of a section under a lateral shrinkage law" energy Θ₀ norm =
        a off = off(a, b) area_alone = share area_alone_off = off(share, written) held_depth =
        norm_by_corners(norm, u, cp.u0, e, cp.abstol, cp.reltol; depth = held)
    @test off(share, written)<=1e-12
    @test without==0
    @test share>0
end

@testset "the pressure-error norm of a section under a lateral shrinkage law reads the proposed depth: $(Θ₀) m deep, $(energy) form" for Θ₀ in
                                                                                                                                         NORM_DEPTHS,
    energy in (:temperature, :enthalpy)

    norm_reads_the_depth(energy, Θ₀)
end

@testset "the pore round-off term of a moving mesh" begin
    # A moving line: the term at the face of the larger node, the cell's larger.
    n, equal, seen, smallest=0, 0, 0, 0
    for kw in ((;), (; coordinates = Cylindrical()), (; coordinates = Spherical()))
        cp=setup(norm_line(:darcy; kw...); use_ale = true)
        topo=cp.def.setup.topology
        ref=cp.def.setup.reference
        g=MeshGeometry{PressureErrorDual}(topo)
        A=PressureErrorDual(ref.cross_section)
        x=PressureErrorDual.(ref.positions .* (1 .+ 1e-3 .* sin.(1:length(ref.positions))))
        geometry!(g, x, A, topo)
        coords=topo.coordinates
        for i = 1:n_cells(topo)
            W=0.37*ForwardDiff.value(g.cell_volume[i])
            r0, r1=(abs(ForwardDiff.value(x[nd])) for nd in topo.cells[i].nodes)
            r=max(r0, r1)
            want=PORE_VOLUME_ROUNDOFF*eps(r)*face_area(coords, r, ForwardDiff.value(A))/W
            got=_pore_roundoff(true, g, topo, i, W)
            n+=1
            equal+=got==want
            seen+=got!=want*(1+eps())
            if coords isa Cylindrical
                low=PORE_VOLUME_ROUNDOFF*eps(r)*face_area(
                    coords,
                    min(r0, r1),
                    ForwardDiff.value(A),
                )/W
                smallest+=got!=low
            end
            @test _pore_roundoff(false, g, topo, i, W)==0
        end
    end
    @test equal==n==24
    @test seen==n
    # The term of the smaller face differs in every cell of the cylindrical line.
    @test smallest==8
    # A moving box holding a closed gas: the term is the largest face's, far
    # below the pressure's budget.
    cp=setup(
        norm_problem(
            norm_box(),
            norm_wood(:lumped; closed = true),
            (
                top = norm_heated(),
                bottom = AdiabaticBC(),
                left = ConvectiveBC(h = 10.0, T_inf = 300.0),
                right = ConvectiveBC(h = 10.0, T_inf = 300.0),
            ),
            (
                top = ImpermeableBC(),
                bottom = ImpermeableBC(),
                left = ImpermeableBC(),
                right = ImpermeableBC(),
            ),
            x->x[end],
        );
        use_ale = true,
    )
    s=cp.def.setup
    topo=s.topology
    ref=s.reference
    L=cp.def.layout
    norm=PressureErrorNorm(cp)
    g=MeshGeometry{PressureErrorDual}(topo)
    geometry!(
        g,
        PressureErrorDual.(ref.positions),
        PressureErrorDual(ref.cross_section),
        topo,
    )
    equal, smallest, ratio=0, 0, 0.0
    for i = 1:n_cells(topo)
        m=ntuple(j->cp.u0[mass_index(L, i, j)], n_components(L))
        T=cp.T0[i]
        W=ref.volume[i]-ForwardDiff.value(
            _condensed_volume(s.material.components, m, T, 1, 0.0),
        )
        got=_pore_roundoff(true, g, topo, i, W)
        r=maximum(
            abs(ForwardDiff.value(x)) for nd in topo.cells[i].nodes for
            x in g.node_position[nd]
        )
        Amax=maximum(ForwardDiff.value(g.face_area[f]) for f in topo.cells[i].faces)
        Amin=minimum(ForwardDiff.value(g.face_area[f]) for f in topo.cells[i].faces)
        equal+=got==PORE_VOLUME_ROUNDOFF*eps(r)*Amax/W
        smallest+=got!=PORE_VOLUME_ROUNDOFF*eps(r)*Amin/W
        P=sum(m[norm.gas[k]]*R_GAS*T/(norm.masses[k]*W) for k in eachindex(norm.gas))
        ratio=max(ratio, got*P/(ref.pressure_tolerance+cp.reltol*P))
    end
    @test equal==smallest==n_cells(topo)==12
    @test 0<ratio<1e-8
end
