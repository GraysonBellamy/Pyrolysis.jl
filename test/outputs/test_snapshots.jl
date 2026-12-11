# The states a solve on a mesh of two dimensions keeps: in memory or in a
# file, read back with or without the solution, the file's refusals; a line
# keeps its fields at every saved time and takes no snapshot schedule.

using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Integration: setup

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
            for field in keys(kept)
                @test read_back[field] == kept[field]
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
