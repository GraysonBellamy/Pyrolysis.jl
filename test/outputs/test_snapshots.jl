# The states a solve on a mesh of two dimensions keeps: in memory or in a
# file, read back with or without the solution, the file's refusals; a line
# keeps its fields at every saved time and takes no snapshot schedule.

using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Integration: setup
using Pyrolysis.Meshes: n_cells
using Pyrolysis.Materials: T_REF
using Pyrolysis.States: derive!
using Pyrolysis.Assembly: ResidualWorkspace, buffers
using Pyrolysis.Deactivation: element_death!

_solid() = Material(
    name = :solid,
    components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
    reactions = (),
)

# A 2 cm × 1 cm slab of 4 × 3 cells heated on top.
_slab(; width = 0.02, mesh_options...) = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, width; length = 5),
        range(0.0, 0.01; length = 4);
        mesh_options...,
    ),
    material = _solid(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0 + 1e3 * x[2],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 20.0),
    output_times = collect(0.0:5.0:20.0),
)

# Bits of a vector of floats, so that signed zeros and NaN payloads count.
_bits(x) = reinterpret(UInt64, collect(Float64, x))

@testset "memory and file hold the same snapshots: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    mktempdir() do dir
        path = joinpath(dir, "slab.snapshots")
        problem = _slab()
        memory = solve(problem; energy_state = energy)
        file = solve(problem; energy_state = energy, snapshot_file = path)
        @test memory.snapshots.path === nothing
        @test file.snapshots.path == path
        @test isempty(file.snapshots.states)
        @test snapshot_times(file) == snapshot_times(memory) == memory.t
        @test filesize(path) ==
              72 + length(memory.t) * 8 * (1 + length(memory.raw_solution.u[end]))
        for k in eachindex(memory.t)
            a, b = snapshot(memory, k), snapshot(file, k)
            @test a.t == b.t == memory.t[k]
            @test _bits(a.T) == _bits(b.T)
            @test _bits(a.m) == _bits(b.m)
            @test a.x == b.x && a.cell_centers == b.cell_centers && a.active == b.active
        end
        # The series do not depend on where the states are kept.
        @test file.surface_T == memory.surface_T
        @test file.extras.live_energy == memory.extras.live_energy
        # The last snapshot is the state the solve ended on.
        u_end = memory.raw_solution.u[end]
        @test Pyrolysis.Outputs._snapshot_state(file.snapshots, length(file.t)) == u_end
        @test Pyrolysis.Outputs._snapshot_state(memory.snapshots, length(memory.t)) == u_end

        # Read back without the solution: through the set-up problem.
        cp = setup(problem; energy_state = energy, time_scale = problem.dt_initial)
        store = open_snapshots(path, cp)
        @test store isa SnapshotStore
        @test snapshot_times(store) == memory.t
        for k in eachindex(memory.t)
            @test _bits(snapshot(store, cp, k).T) == _bits(snapshot(memory, k).T)
        end

        # A run that died while writing: the truncated record is dropped.
        cut = joinpath(dir, "cut.snapshots")
        bytes = read(path)
        write(cut, bytes[1:(end-13)])
        short = @test_logs (:warn, r"truncated record") open_snapshots(cut, cp)
        @test snapshot_times(short) == memory.t[1:(end-1)]
        @test _bits(snapshot(short, cp, 2).T) == _bits(snapshot(memory, 2).T)

        # Another problem's file, another format, another version: refused.
        other = setup(_slab(width = 0.03); energy_state = energy)
        @test_throws ArgumentError open_snapshots(path, other)
        # The same layout and positions at another depth.
        deeper = setup(_slab(cross_section = 2.0); energy_state = energy)
        @test_throws "fingerprint" open_snapshots(path, deeper)
        unit = setup(_slab(cross_section = 1.0); energy_state = energy)
        @test snapshot_times(open_snapshots(path, unit)) == memory.t
        twin =
            setup(problem; energy_state = energy == :temperature ? :enthalpy : :temperature)
        @test_throws ArgumentError open_snapshots(path, twin)
        junk = joinpath(dir, "junk")
        write(junk, zeros(UInt8, 200))
        @test_throws ArgumentError open_snapshots(junk, cp)
        newer = joinpath(dir, "newer.snapshots")
        b2 = copy(bytes)
        b2[9] = 0x02
        write(newer, b2)
        @test_throws ArgumentError open_snapshots(newer, cp)

        # An existing path is never overwritten.
        @test_throws ArgumentError solve(
            problem;
            energy_state = energy,
            snapshot_file = path,
        )
        @test read(path) == bytes
    end
end

@testset "a snapshot schedule of its own" begin
    problem = _slab()
    sol = solve(problem; snapshots = [7.5, 12.5])
    @test sol.t == problem.output_times
    # The listed times inside the span, and the end.
    @test snapshot_times(sol) == [7.5, 12.5, 20.0]
    every = solve(problem; snapshots = 2.5)
    @test snapshot_times(every) == collect(0.0:2.5:20.0)
    steps = solve(problem; snapshots = Float64[])
    @test first(snapshot_times(steps)) == 0.0
    @test length(snapshot_times(steps)) == steps.statistics.accepted + 1
    # The steps are those of a solve without snapshots.
    for s in (every, steps)
        @test s.statistics.accepted == sol.statistics.accepted
        @test s.statistics.rejected == sol.statistics.rejected
        @test s.raw_solution.u[end] == sol.raw_solution.u[end]
    end
end

@testset "a line keeps its fields at every saved time" begin
    line = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 6),
        material = _solid(),
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(1e4), bottom = AdiabaticBC()),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 800.0],
        tspan = (0.0, 10.0),
    )
    @test_throws ArgumentError solve(line; snapshots = 1.0)
    @test_throws ArgumentError solve(line; snapshot_file = tempname())
    cp = setup(line)
    @test_throws ArgumentError integrate(cp; snapshots = Float64[])
    sol = solve(line)
    @test sol.snapshots === nothing
    @test snapshot_times(sol) == sol.t
    s = snapshot(sol, 3)
    @test s.t == sol.t[3]
    @test s.T == sol.T[:, 3]
    @test s.m == sol.m[:, :, 3]
    @test s.cell_centers == SVector{1}.(sol.cell_centers[:, 3])
    @test s.x == line.mesh.positions
    @test all(s.active)
    @test_throws ArgumentError parameter_sweep(
        line,
        [1, 2];
        modify = (p, _) -> p,
        snapshot_file = tempname(),
    )
end

# The slab's nodes as a plane or, with `coordinates = Cylindrical()`, as a
# meridian section whose side at `x = 0` is the axis; the condition set names
# no condition there (adiabatic on the plane; the axis takes none).
_section(; mesh_options...) = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 4);
        mesh_options...,
    ),
    material = _solid(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0),
            bottom = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0 + 1e3 * x[2],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 20.0),
    output_times = collect(0.0:5.0:20.0),
)

# The files of the plane and of the meridian section on the same nodes: their
# headers and reference positions agree, and the fingerprint, which holds
# the coordinate system and the measure, refuses each under the other's
# problem, at the plane's measure too; the section's file is refused at
# another wedge angle and reads back under its own problem the snapshots it
# wrote.
function _meridian_files(energy)
    mktempdir() do dir
        planar, rz = _section(), _section(coordinates = Cylindrical())
        prepare(problem) =
            setup(problem; energy_state = energy, time_scale = problem.dt_initial)
        cp_planar, cp_rz = prepare(planar), prepare(rz)
        cp_unit = prepare(_section(coordinates = Cylindrical(), cross_section = 1.0))
        @test isempty(Pyrolysis.Meshes.axis_faces(planar.mesh.topology))
        @test length(Pyrolysis.Meshes.axis_faces(rz.mesh.topology)) == 3
        header(cp) = Pyrolysis.Outputs._snapshot_header(cp.def)
        @test header(cp_rz) == header(cp_planar) == header(cp_unit)
        @test cp_rz.def.setup.reference.positions ==
              cp_planar.def.setup.reference.positions ==
              cp_unit.def.setup.reference.positions
        fingerprint(cp) = Pyrolysis.Outputs.snapshot_fingerprint(cp.def)
        @test allunique(fingerprint.((cp_planar, cp_rz, cp_unit)))

        planar_path = joinpath(dir, "planar.snapshots")
        rz_path = joinpath(dir, "rz.snapshots")
        plane = solve(planar; energy_state = energy, snapshot_file = planar_path)
        file = solve(rz; energy_state = energy, snapshot_file = rz_path)
        memory = solve(rz; energy_state = energy)
        @test file.snapshots.path == rz_path
        @test snapshot_times(open_snapshots(planar_path, cp_planar)) == plane.t
        @test_throws "fingerprint" open_snapshots(planar_path, cp_rz)
        @test_throws "fingerprint" open_snapshots(planar_path, cp_unit)
        @test_throws "fingerprint" open_snapshots(rz_path, cp_planar)
        @test_throws "fingerprint" open_snapshots(rz_path, cp_unit)

        store = open_snapshots(rz_path, cp_rz)
        @test snapshot_times(store) == snapshot_times(memory) == memory.t
        for k in eachindex(memory.t)
            read_back, kept = snapshot(store, cp_rz, k), snapshot(memory, k)
            @test keys(read_back) == keys(kept)
            # Field by field with `isequal`: a material without gas holds
            # `NaN` in its pore state.
            for field in keys(kept)
                @test isequal(read_back[field], kept[field])
            end
        end
    end
end

@testset "a meridian section's file against the plane's on the same nodes: $(energy) form" for energy in
                                                                                               (
    :temperature,
    :enthalpy,
)
    _meridian_files(energy)
end

# A char-forming solid whose gas does not move, the path of a mesh of more
# than one dimension: the gas it makes stays in the cell that made it.
function _wood()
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
    )
    return Material(name = :wood, components = (virgin, char, gas), reactions = (rxn,))
end

# The slab of the wood, heated on top, its mesh distorted inside a fixed
# outline.
_charring() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 4);
        transform = x -> SVector(
            x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
            x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
        ),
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
    output_times = [0.0, 0.25, 0.5, 1.0],
)

# The derived state of the kept state `k`, from a workspace of its own as a
# snapshot's: what the residual's kernels read.
function _derived(sol, cp, k)
    n = n_cells(cp.def.layout)
    ds, _ = buffers(ResidualWorkspace(cp.def, fill(T_REF, n)), cp.def, Float64)
    derive!(ds, sol.snapshots.states[k], cp.def.layout, cp.def.setup)
    return ds
end

@testset "a snapshot's pore state is the derived state's at the kept state, the gas series its extrema: $(energy) form" for energy in
                                                                                                                            (
    :temperature,
    :enthalpy,
)
    problem = _charring()
    sol = solve(problem; energy_state = energy)
    @test sol.retcode === :Success
    cp = setup(problem; energy_state = energy)
    n = n_cells(cp.def.layout)
    for k in eachindex(sol.t)
        s, ds = snapshot(sol, k), _derived(sol, cp, k)
        @test s.P == ds.P
        @test s.φ == ds.φ
        @test s.p == ds.p
        @test size(s.p) == (3, n)
        # The condensed components hold no partial pressure; the one gas
        # holds the whole pressure.
        @test all(iszero, s.p[1:2, :])
        @test s.p[3, :] == s.P
        @test all(>(0), s.P) && all(x -> 0 < x < 1, s.φ)
        # The series are read at the solve's own residual evaluation, whose
        # temperatures in the enthalpy form are inverted from a start of
        # their own: equal to round-off there.
        if energy === :temperature
            @test sol.gas.pressure_min[k] == minimum(s.P)
            @test sol.gas.pressure_max[k] == maximum(s.P)
        else
            @test sol.gas.pressure_min[k] ≈ minimum(s.P) rtol = 1e-12
            @test sol.gas.pressure_max[k] ≈ maximum(s.P) rtol = 1e-12
        end
        # No gas moves on this mesh.
        @test isnan(sol.gas.orthogonality[k])
        @test isnan(sol.gas.dropped_conductance[k])
    end
    # The gas the heated top makes raises the pressure there.
    @test sol.gas.pressure_max[end] > sol.gas.pressure_max[1]
    # A dead cell's fields are NaN; the live cells' are those of the full mesh.
    dead = n
    element_death!(cp.def.layout, cp.def.setup.topology, (dead,))
    live = setdiff(1:n, dead)
    for k in eachindex(sol.t)
        s, kept = snapshot(sol.snapshots, cp, k), snapshot(sol, k)
        @test !s.active[dead]
        @test isnan(s.P[dead]) && isnan(s.φ[dead]) && all(isnan, s.p[:, dead])
        @test isnan(s.T[dead]) && all(isnan, s.ξ[:, dead])
        @test s.P[live] == kept.P[live]
        @test s.φ[live] == kept.φ[live]
        @test s.p[:, live] == kept.p[:, live]
    end
end

@testset "a material without gas: its snapshots' pore state and its gas series are NaN" begin
    sol = solve(_slab())
    @test sol.retcode === :Success
    for k in eachindex(sol.t)
        s = snapshot(sol, k)
        @test all(isnan, s.P) && all(isnan, s.φ) && all(isnan, s.p)
        @test size(s.P) == size(s.φ) == size(s.T) && size(s.p) == (1, length(s.T))
        @test all(isfinite, s.T)
    end
    @test all(isnan, sol.gas.pressure_min)
    @test all(isnan, sol.gas.pressure_max)
    @test all(isnan, sol.gas.orthogonality)
    @test all(isnan, sol.gas.dropped_conductance)
    @test length(sol.gas.pressure_min) == length(sol.t)
    @test length(sol.gas.dropped_conductance) == length(sol.t)
end
