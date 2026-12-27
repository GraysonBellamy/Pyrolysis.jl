"""
Shared verification-case definitions (Test-free).

Single source consumed by both harnesses: assert mode (`runcases.jl`, run by
`Pkg.test()`) and report mode (`scripts/verification/run_reports.jl`); the
Technical Reference Guide §18.1.3 describes both modes. This file deliberately depends on nothing from `Test` so the report runner can
include it from its isolated plotting environment.

Coordinate convention: z = 0 bottom/substrate, z = L top/exposed surface;
exact solutions use depth x = L − z.
"""

using Pyrolysis
using Pyrolysis.Materials: DepletionLimiter, STEFAN_BOLTZMANN
using Pyrolysis.Kernels: RadiativeTransferKernel, find_kernel, radiation_crossing
using Pyrolysis.Materials: gas_component_indices
using Pyrolysis.Meshes: boundary_faces, boundary_tags, live_face, MeshGeometry, geometry!
using Pyrolysis.States:
    derive!, energy_index, energy_state, energy_state_value, is_moving, mass_index
using Pyrolysis.Problem: step_profile, cell_centers, cell_volumes
using Pyrolysis.Assembly: residual!, NoSources, ResidualDefinition, VolumetricSources
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype
using Pyrolysis.Physics: ideal_gas_pressure, background_gas_concentration
using Pyrolysis.Properties: skeletal_volume_fraction
using Statistics: mean
using SpecialFunctions: erfc, erfcx

if !isdefined(@__MODULE__, :VerificationCase)
    include(joinpath(@__DIR__, "exact", "exact_solutions.jl"))

    """
    One quantity of interest evaluated from a solved case: `error < tol` is the
    assertion. `comment` records tolerance provenance (the observed error when
    the tolerance was pinned).
    """
    Base.@kwdef struct QoIResult
        name::String
        value::Float64
        exact::Float64 = NaN
        error::Float64
        tol::Float64
        comment::String = ""
    end

    """
    Spatial convergence spot check: solve `build(n)` for each `n ∈ n_cells`,
    each solve required to return the case's `expected_retcode`, reduce each
    solution to a scalar error norm via `error_fn`, and assert every observed
    order between consecutive resolutions in `(min_order, max_order)` and
    their mean above `min_mean_order`. Where the discretization reproduces the
    reference, `exact` replaces the order: every error is asserted at most
    `exact`, and the order fields are left unset. `build === nothing` reuses
    the case's own builder. Δz ∝ 1/n is used for the order fit, so `n_cells`
    must refine the same mesh family.
    """
    Base.@kwdef struct ConvergenceSpec
        n_cells::Vector{Int}
        error_fn::Function
        expected_order::Union{Nothing,Float64} = nothing
        min_order::Union{Nothing,Float64} = nothing
        max_order::Float64 = Inf
        min_mean_order::Union{Nothing,Float64} = nothing
        exact::Union{Nothing,Float64} = nothing
        solve_kwargs::NamedTuple = (;)
        build::Union{Nothing,Function} = nothing
        function ConvergenceSpec(
            n_cells,
            error_fn,
            expected_order,
            min_order,
            max_order,
            min_mean_order,
            exact,
            solve_kwargs,
            build,
        )
            orders = (expected_order, min_order, min_mean_order)
            stated = exact === nothing ? all(!isnothing, orders) : all(isnothing, orders)
            stated || throw(
                ArgumentError(
                    "a convergence check takes either expected_order, min_order " *
                    "and min_mean_order, or exact",
                ),
            )
            return new(
                n_cells,
                error_fn,
                expected_order,
                min_order,
                max_order,
                min_mean_order,
                exact,
                solve_kwargs,
                build,
            )
        end
    end

    Base.@kwdef struct CIConfig
        n_cells::Int
        budget_s::Float64            # warm-case target (compilation excluded); asserted at 5× for CI variance
        convergence::Union{Nothing,ConvergenceSpec} = nothing
        full_tier_only::Bool = false # left out of assert mode where PYROLYSIS_TEST_FAST=1
    end

    """
    One plottable data series for report mode: numeric samples plus an optional
    `exact(x)` callable on the same abscissa. When present, the renderer draws
    a densely-sampled reference line under the numeric markers and derives the
    pointwise-error panel `y .- exact.(x)`. Plain data — no plotting deps.

    `crosscode = true` marks a third-party solver's result (FDS, Gpyro, … from
    `reference/`): the renderer then emits each figure twice — a clean variant
    with our series only, and a `_vs_codes` variant where cross-code series
    are drawn muted (grays, per-code marker shapes) behind ours.
    """
    Base.@kwdef struct CurveSeries
        label::String
        x::Vector{Float64}
        y::Vector{Float64}
        exact::Union{Nothing,Function} = nothing
        crosscode::Bool = false
    end

    """
    One report-mode figure: a solver-vs-exact overlay built from `series`.
    `name` is the stable slug used in artifact filenames and matches the
    case's `qoi_curves` tag. Consumed only by `scripts/verification/`; inert
    in assert mode.
    """
    Base.@kwdef struct ReportCurve
        name::Symbol
        title::String
        xlabel::String
        ylabel::String
        series::Vector{CurveSeries}
        xscale::Symbol = :identity
        yscale::Symbol = :identity
    end

    """
    Single-source verification-case definition. Assert mode consumes `ci`;
    report mode consumes `report`. `build(n_cells) -> PyrolysisProblem`,
    `qois(sol) -> Vector{QoIResult}`.

    `solve_fn` overrides how a built problem is solved: `nothing` (default)
    uses `suite_solve(problem; kwargs...)`; a function
    is called as `solve_fn(problem; kwargs...)` and must return an object with
    a `retcode` field (`:Success` on success). MMS cases use this to inject
    their manufactured sources through `solve_mms` (exact/mms.jl). The
    override applies to the convergence sweep as well.

    `expected_retcode` is the return code assert mode requires: `:Success`
    by default, `:Terminated` for a case whose answer is that a callback
    stops the solve.

    `report` keys understood by the report runner (all optional; `(;)` means
    the case is skipped in report mode):

    - `n_cells_ladder::Vector{Int}` — Richardson resolution ladder
      (fallback: single run at `ci.n_cells`).
    - `resolution::String` — what the ladder's `n` counts, naming it in the
      tables, the CSVs and the convergence figure (fallback: `"n_cells"`, the
      cell count of a line); a case whose `n` is not its cell count names it,
      e.g. `"cells a side"`.
    - `cost_n_cells::Vector{Int}` — further cell counts timed only for the
      cost comparison (`scripts/timing/pyrolysis_matched.jl`), where a finer
      external run is more accurate than the ladder's finest rung; the
      figures keep the ladder's finest rung.
    - `curves::Function` — `sol -> Vector{ReportCurve}`; the case-authored
      overlay/error figure data (fallback: tables only, no figures).
    - `resolution_curves::Function` — `(ns, qois_per_n) -> Vector{ReportCurve}`;
      additional figures using the completed ladder, e.g. errors against
      physical mesh spacing with retained native-solver refinement results.
    - `error_norms::Function` — `sol -> NamedTuple` of named error norms,
      e.g. `(L2 = …, Linf = …)` (fallback: `ci.convergence.error_fn` as a
      single `(norm = …,)` entry).
    - `expected_order::Float64` — reference slope for the convergence plot
      (fallback: `ci.convergence.expected_order`).
    - `solve_kwargs::NamedTuple` — report-tightened solver settings
      (fallback: `case.solve_kwargs` merged with convergence `solve_kwargs`).
    - `temporal_sweep::NamedTuple` — `(n_cells, dts)` fixed-dt time-order
      sweep (V-MMS-01).
    - `param_sweep::NamedTuple` — `(name, values, build, measure)` with
      `build(n_cells, value) -> problem` and `measure(sol) -> NamedTuple`
      (V-CPL-02 activation-energy ladder). `measure(sol, value)` is also
      accepted, for when the reference depends on the swept value
      (V-CPL-05 heating-rate ladder).
    - informational: `profile_times`, `qoi_curves`, `heating`, `note`.
    """
    Base.@kwdef struct VerificationCase
        id::String
        title::String
        tags::Vector{Symbol}
        references::Vector{String}
        build::Function
        solve_kwargs::NamedTuple = (;)
        solve_fn::Union{Nothing,Function} = nothing
        expected_retcode::Symbol = :Success
        qois::Function
        ci::CIConfig
        report::NamedTuple = (;)
    end

    """
    The energy state every solve of the suite uses, from
    `PYROLYSIS_ENERGY_STATE`: `temperature` (the default) or `enthalpy`.
    """
    const VERIFICATION_ENERGY_STATE =
        Symbol(get(ENV, "PYROLYSIS_ENERGY_STATE", "temperature"))

    """
    Solve `problem` in the suite's energy state, `VERIFICATION_ENERGY_STATE`.
    Every solve a case makes, its sub-solves inside `qois` and report `curves`
    included, goes through this, so all of a case's quantities come from one
    energy form.
    """
    suite_solve(problem; kwargs...) =
        solve(problem; energy_state = VERIFICATION_ENERGY_STATE, kwargs...)

    @inline _case_solve(case::VerificationCase, problem; kwargs...) =
        case.solve_fn !== nothing ? case.solve_fn(problem; kwargs...) :
        suite_solve(problem; kwargs...)

    observed_orders(errors, hs) =
        [log(errors[i-1] / errors[i]) / log(hs[i-1] / hs[i]) for i = 2:length(errors)]

    # The saved time of snapshot `k` of `sol`, which must be the saved time `k`.
    function _snapshot_time(sol, k::Integer)
        t = sol.t[k]
        snapshot_times(sol)[k] == t || throw(
            ArgumentError(
                "snapshot $k is not at the saved time $k; keep the default snapshots",
            ),
        )
        return t
    end

    # The centroids and the volumes of the cells that an error norm of the
    # snapshot `snap` of `sol` is taken over: the mesh's own on a fixed mesh;
    # on a moving one the kept state's, the volumes by the package's geometry
    # from the kept node positions and cross-section measure (the volumes of
    # revolution on a meridian section).
    function _error_cells(sol, snap)
        is_moving(sol.definition.layout) ||
            return cell_centers(sol.problem.mesh), cell_volumes(sol.problem.mesh)
        topo = sol.definition.setup.topology
        g = MeshGeometry{Float64}(topo)
        geometry!(g, reduce(vcat, snap.x), snap.cross_section, topo)
        return snap.cell_centers, g.cell_volume
    end

    _error_norms(e, V) = (; L2 = sqrt(sum(e .^ 2 .* V) / sum(V)), Linf = maximum(abs, e))

    """
        field_error(sol, k, exact) -> (; L2, Linf)

    The error of the cell temperatures of snapshot `k` of `sol` against
    `exact(x, t)` at the cell centroids [K]: `L2` weighted by the cell volumes,
    `sqrt(Σ eᵢ² Vᵢ / Σ Vᵢ)`, and `Linf` the largest `|eᵢ|`. On a fixed mesh
    the centroids and volumes are the mesh's own; on a moving mesh they are
    those of the kept state, where the solid is at that time. Snapshot `k`
    must be at the saved time `k`.
    """
    function field_error(sol, k::Integer, exact)
        t = _snapshot_time(sol, k)
        snap = snapshot(sol, k)
        x, V = _error_cells(sol, snap)
        T = snap.T
        e = [T[i] - exact(x[i], t) for i in eachindex(T)]
        return _error_norms(e, V)
    end

    """
        concentration_error(sol, k, j, exact) -> (; L2, Linf)

    The relative error of the concentration of component `j` in the cells of
    snapshot `k` of `sol` against `exact(x, t)` at the cell centroids,
    `eᵢ = ξⱼᵢ / exact(xᵢ, t) − 1`, in the norms, and at the centroids and
    volumes, of [`field_error`](@ref).
    """
    function concentration_error(sol, k::Integer, j::Integer, exact)
        t = _snapshot_time(sol, k)
        snap = snapshot(sol, k)
        x, V = _error_cells(sol, snap)
        ξ = snap.ξ
        e = [ξ[j, i] / exact(x[i], t) - 1 for i in eachindex(x)]
        return _error_norms(e, V)
    end

    """
        node_error(sol, k, exact) -> Float64

    The largest distance [m] of a node of snapshot `k` of `sol` from its exact
    position at that time, `exact[n]` for node `n` in the order of the mesh's
    `positions`.
    """
    function node_error(sol, k::Integer, exact)
        _snapshot_time(sol, k)
        x = snapshot(sol, k).x
        return maximum(sqrt(sum(abs2, x[n] - exact[n])) for n in eachindex(x))
    end

    """
        discrete_steady_temperatures(cp::PreparedProblem) -> (; T, residual)

    The steady state of the set-up problem's discretization: two Newton steps
    on its energy rows from `cp.u0`, every other unknown held, at the start of
    its time span. Returns the cell temperatures `T` [K] and the largest
    energy-row residual left, relative to the largest energy-row source (the
    residual's part from `cp.def.sources`), so a state that did not converge
    shows. For a problem whose energy rows are linear in their unknowns, as
    for a conductor of constant properties.
    """
    function discrete_steady_temperatures(cp)
        def, layout = cp.def, cp.def.layout
        rows = [energy_index(layout, i) for i = 1:Pyrolysis.Meshes.n_cells(layout)]
        t = first(cp.problem.tspan)
        u = copy(cp.u0)
        du = zeros(length(u))
        J = jac_prototype(cp.jacobian)
        for _ = 1:2
            residual!(du, u, def, t, cp.ws)
            jacobian!(J, cp.jacobian, u, t)
            u[rows] .-= J[rows, rows] \ du[rows]
        end
        residual!(du, u, def, t, cp.ws)
        bare =
            ResidualDefinition(def.layout, def.setup, def.kernels, def.closure, NoSources())
        du_bare = zeros(length(u))
        residual!(du_bare, u, bare, t, cp.ws)
        source = maximum(abs, du[rows] .- du_bare[rows])
        ds = cp.ws.derived
        derive!(ds, u, layout, def.setup)
        return (; T = copy(ds.T), residual = maximum(abs, du[rows]) / source)
    end

    """
        discrete_steady_temperatures_from_start(cp::PreparedProblem) -> (; T, residual)

    The steady state of the set-up problem's discretization, as
    [`discrete_steady_temperatures`](@ref) finds it (two Newton steps on its
    energy rows from `cp.u0`, every other unknown held, at the start of its
    time span), for a problem without volumetric sources: the largest
    energy-row residual left is returned relative to the largest at `cp.u0`,
    so a state that did not converge shows. Returns the cell temperatures `T`
    [K] and that ratio. For a problem whose energy rows are linear in their
    unknowns, as for a conductor of constant properties, and whose start is
    not already its discrete steady state.
    """
    function discrete_steady_temperatures_from_start(cp)
        def, layout = cp.def, cp.def.layout
        rows = [energy_index(layout, i) for i = 1:Pyrolysis.Meshes.n_cells(layout)]
        t = first(cp.problem.tspan)
        u = copy(cp.u0)
        du = zeros(length(u))
        J = jac_prototype(cp.jacobian)
        residual!(du, u, def, t, cp.ws)
        start = maximum(abs, du[rows])
        for _ = 1:2
            jacobian!(J, cp.jacobian, u, t)
            u[rows] .-= J[rows, rows] \ du[rows]
            residual!(du, u, def, t, cp.ws)
        end
        ds = cp.ws.derived
        derive!(ds, u, layout, def.setup)
        return (; T = copy(ds.T), residual = maximum(abs, du[rows]) / start)
    end

    """
        discrete_steady_gas(cp::PreparedProblem) -> (; P, p, outflow, residual, iterations)

    The steady state of the gas on the set-up problem's discretization: a
    Newton iteration on the mass rows of its gases from `cp.u0`, with the
    solver's residual and Jacobian, at the start of its time span. The solid's
    masses and the cells' temperatures are held at the start's; in the enthalpy
    form each cell's enthalpy follows its gas at that temperature. The iteration
    ends at an update of the gas masses below 4e-16 of the largest, or where an
    update already below 1e-13 no longer falls, and throws where 25 steps reach
    neither. For a problem whose solid and temperatures are steady whatever the
    gas does, as an inert isothermal body between reservoirs at its own
    temperature.

    Returns the cell pressures `P` [Pa]; the partial pressures `p` [Pa] of the
    gases in the cells, one row per gas in the material's order of its gases
    and one column per cell; `outflow`, which holds for every
    boundary tag the outward mass flux of each gas, `fluxes` [kg/(m²·s)],
    averaged over the tag's live faces by their areas (evenly where they have
    none, as on an axis of revolution) as [`get_boundary_exchange`](@ref)
    reports it, the faces' `area` [m²], the mass rate `total` of all gases
    through them [kg/s] and the `largest` flux of a gas through a face of the
    tag [kg/(m²·s)]; the largest gas-row residual left, `residual` [kg/s]; and
    the number of steps.
    """
    function discrete_steady_gas(cp)
        def, layout, topo = cp.def, cp.def.layout, cp.def.setup.topology
        gases = gas_component_indices(def.setup.material.components)
        cells = 1:Pyrolysis.Meshes.n_cells(layout)
        rows = [mass_index(layout, i, j) for i in cells for j in gases]
        t = first(cp.problem.tspan)
        u = copy(cp.u0)
        du = zeros(length(u))
        J = jac_prototype(cp.jacobian)
        steps, update, converged = 0, Inf, false
        while !converged
            steps == 25 && error("the steady gas did not converge: last update $(update)")
            residual!(du, u, def, t, cp.ws)
            jacobian!(J, cp.jacobian, u, t)
            δ = J[rows, rows] \ du[rows]
            u[rows] .-= δ
            for i in cells
                m = ntuple(
                    j -> u[mass_index(layout, i, j)],
                    Pyrolysis.States.n_components(layout),
                )
                u[energy_index(layout, i)] =
                    energy_state_value(energy_state(layout), def.setup, cp.T0[i], m, i)
            end
            steps += 1
            last, update = update, maximum(abs, δ) / maximum(abs, view(u, rows))
            converged = update < 4e-16 || (update >= last && update < 1e-13)
        end
        residual!(du, u, def, t, cp.ws)
        ds, c = cp.ws.derived, cp.ws.contributions
        area = ds.geometry.face_area
        function through(tag)
            faces = [live_face(topo, ds.active, f) for f in boundary_faces(topo, tag)]
            filter!(!=(0), faces)
            A = sum(area[f] for f in faces; init = 0.0)
            weight(f) = A > 0 ? area[f] / A : 1 / length(faces)
            # a stored normal points out of the face's first cell
            outward(j, f) =
                (ds.active[topo.faces[f].cells[1]] ? 1.0 : -1.0) * c.F_mass[j, f]
            fluxes =
                [sum(outward(j, f) * weight(f) for f in faces; init = 0.0) for j in gases]
            largest = maximum(abs(c.F_mass[j, f]) for f in faces, j in gases; init = 0.0)
            return (; fluxes, area = A, total = sum(fluxes) * A, largest)
        end
        tags = Tuple(boundary_tags(topo))
        return (;
            P = copy(ds.P),
            p = ds.p[collect(gases), :],
            outflow = NamedTuple{tags}(map(through, tags)),
            residual = maximum(abs, view(du, rows)),
            iterations = steps,
        )
    end

    """
    Third-party solver outputs committed for report-mode overlays (FDS, Gpyro,
    MaCFP submissions — provenance in `reference/*/README.md`). Loaded only
    inside report `curves` closures; assert mode never touches these files.
    """
    const REFERENCE_DIR = joinpath(@__DIR__, "reference")

    """
        read_reference_csv(relpath; header_rows = 2) -> (names, cols)

    Parse `reference/<relpath>`: `header_rows` header lines (name row + units
    row, in either order — some MaCFP institutions swap them, so the row with
    the most letters is taken as the names), then numeric data. Returns the
    trimmed column names and one `Vector{Float64}` per column. Short rows pad
    columns they lack (files with a trailing comma drop the phantom column).
    """
    function read_reference_csv(relpath::AbstractString; header_rows::Int = 2)
        lines = readlines(joinpath(REFERENCE_DIR, relpath))
        head, body = lines[1:header_rows], lines[(header_rows+1):end]
        # The names row is the one whose first token is time-like ("Time",
        # "t_s", …) — letter counting is ambiguous (a units row like
        # "s,kg/m3,kg/m3" can tie a names row like "Time,Ya,Yb").
        is_time(tok) = (
            t = lowercase(strip(c -> isspace(c) || c == '"', tok));
            startswith(t, "time") || t in ("t", "t_s")
        )
        scores = [
            any(is_time, split(h, ',')[1:1]) ? count(isletter, h) + 1000 :
            count(isletter, h) for h in head
        ]
        name_row = head[argmax(scores)]
        names = String[
            strip(c -> isspace(c) || c == '"', s) for
            s in split(name_row, ',') if !isempty(strip(c -> isspace(c) || c == '"', s))
        ]
        cols = [Float64[] for _ in names]
        for ln in body
            isempty(strip(ln)) && continue
            vals = split(ln, ',')
            for i in eachindex(names)
                i ≤ length(vals) &&
                    !isempty(strip(vals[i])) &&
                    push!(cols[i], parse(Float64, strip(vals[i])))
            end
        end
        return names, cols
    end

    """
        reference_columns(relpath, colnames...) -> NTuple{N,Vector{Float64}}

    Fetch named columns from a reference CSV (exact match on trimmed names).
    """
    function reference_columns(
        relpath::AbstractString,
        colnames::AbstractString...;
        header_rows::Int = 2,
    )
        names, cols = read_reference_csv(relpath; header_rows)
        return map(colnames) do cn
            i = findfirst(==(cn), names)
            i === nothing && error(
                "column \"$cn\" not in reference/$relpath (has: $(join(names, ", ")))",
            )
            cols[i]
        end
    end

    """
        radiation_fields(problem; radiation_model = RADIATIVE_TRANSFER, kwargs...)

    The radiation of `problem`'s consistent start, in the suite's energy
    state: `setup` solves the radiation rows for the initial temperatures and
    compositions, and nothing is integrated in time. Returns `retcode`
    (`:Success`), the face fluxes `qm` (q⁻, toward the back) and `qp` (q⁺,
    toward the exposed face) [W/m²] and the beams `I` (faces × directions),
    every face ordered from the exposed face to the back, the cells'
    absorption coefficients `κ` [1/m] and emissivities `ε` in the same
    order, and the radiation
    crossing the faces at the start, `absorbed`, `emitted` and `back` (the
    outputs' `radiation_absorbed`, `_emitted` and `_back`). The cases whose
    answer is the consistent start take it as their `solve_fn`; `kwargs` go
    to `setup`.
    """
    function radiation_fields(problem; radiation_model = RADIATIVE_TRANSFER, kwargs...)
        prepared = setup(
            problem;
            energy_state = VERIFICATION_ENERGY_STATE,
            radiation_model,
            kwargs...,
        )
        def, ds = prepared.def, prepared.ws.derived
        derive!(ds, prepared.u0, def.layout, def.setup)
        kernel = find_kernel(RadiativeTransferKernel, def.kernels)
        faces = reverse(axes(ds.q, 2))   # on a line face 1 is the back
        cells = reverse(eachindex(ds.α))
        crossing = radiation_crossing(kernel, ds, first(problem.tspan))
        return (;
            retcode = :Success,
            qm = ds.q[1, faces],
            qp = ds.q[2, faces],
            I = permutedims(ds.q[3:end, faces]),
            κ = ds.α[cells],
            ε = ds.ε[cells],
            crossing...,
        )
    end

    const VERIFICATION_CASE_BUILDERS = Function[]

    """
    Discover and build every case in `cases/`: empties the registry, includes
    each file in sorted order (each pushes builders onto
    `VERIFICATION_CASE_BUILDERS`), and returns the built `VerificationCase`s.
    """
    function load_verification_cases()
        empty!(VERIFICATION_CASE_BUILDERS)
        for f in sort(filter(endswith(".jl"), readdir(joinpath(@__DIR__, "cases"))))
            include(joinpath(@__DIR__, "cases", f))
        end
        # invokelatest: the builders were defined by `include` DURING this
        # function call, so they are newer than the function's world age.
        return [Base.invokelatest(builder) for builder in VERIFICATION_CASE_BUILDERS]
    end
end
