"""
Grid Convergence Study for Douglas Fir Cone Calorimeter Simulation

Runs the 07_douglas_fir_cone simulation at varying spatial resolutions to
determine how coarse the mesh can be without meaningfully impacting results.

Grid sizes tested (finest = reference solution):
  480, 240, 120, 60, 30, 15 cells  →  0.025 to 0.8 mm cell size

Outputs:
  - Convergence table: scalar QoIs vs grid size (peak MLR, time to ignition, etc.)
  - MLR overlay plot: all resolutions on one figure
  - Relative error plot: % error vs cell count for each QoI
  - Surface and back temperature overlay plots
  - Solve time vs grid size (speedup chart)

Usage:
  julia convergence_douglas_fir.jl                  # sequential (1 worker)
  julia -p auto convergence_douglas_fir.jl          # parallel (auto-detect cores)
  julia -p 4 convergence_douglas_fir.jl             # parallel (4 workers)
"""

using Distributed

@everywhere const SMOKE = get(ENV, "PYROLYSIS_SMOKE", "0") == "1"   # PYROLYSIS_SMOKE=1: a short run that checks the script works

# Load packages on all workers
@everywhere begin
    using Pyrolysis
    using LinearAlgebra
end

# Main process only
using Statistics
using Printf
using Plots
using DelimitedFiles

# ============================================================================
# Grid sizes to test (finest first = reference)
# ============================================================================

# PYROLYSIS_SMOKE=1: the two coarsest grids
const GRID_SIZES = SMOKE ? [30, 15] : [480, 240, 120, 60, 30, 15]
const RESULTS_DIR = joinpath(@__DIR__, "convergence_results")

# ============================================================================
# Build and solve at a given grid resolution (available on all workers)
# ============================================================================

# The deck, the material and its problems, on every worker (it loads with
# Pyrolysis alone)
const DECK = joinpath(@__DIR__, "douglas_fir_deck.jl")
@everywhere include($DECK)

@everywhere function build_and_solve(n_cells::Int)
    t_end = SMOKE ? 10.0 : 600.0   # [s]
    problem = douglas_fir_line(
        n_cells;
        t_end,
        output_times = collect(range(0.0, t_end, length = SMOKE ? 11 : 3601)),
    )

    # --- Solve ---
    solution = solve(problem; DOUGLAS_FIR_SOLVE..., progress = false, use_ale = true)

    return solution
end

# ============================================================================
# QoI extraction
# ============================================================================

const MLR_IGNITION_THRESHOLD = 3e-3  # kg/(m²·s)

struct ConvergenceResult
    n_cells::Int
    cell_size_mm::Float64
    peak_mlr::Float64
    time_to_peak_mlr::Float64
    time_to_ignition::Float64
    total_mass_loss_pct::Float64
    peak_surface_temp::Float64
    peak_back_temp::Float64
    final_thickness_mm::Float64
    solve_time::Float64
    retcode::Symbol
    times::Vector{Float64}
    mlr_curve::Vector{Float64}
    surface_temp_curve::Vector{Float64}
    back_temp_curve::Vector{Float64}
end

function extract_result(sol, n_cells)
    t = sol.t
    mlr = sol.extras.surface_mass_flux
    T_surf = sol.surface_T
    T_back = sol.extras.back_temperature

    peak_mlr_val = maximum(mlr)
    peak_idx = argmax(mlr)
    time_to_peak = t[peak_idx]

    tig_idx = findfirst(x -> x > MLR_IGNITION_THRESHOLD, mlr)
    time_to_ignition = tig_idx !== nothing ? t[tig_idx] : Inf

    total_mass_loss = (1.0 - sol.extras.total_mass[end] / sol.extras.total_mass[1]) * 100.0

    sample_thickness = 12.0e-3
    return ConvergenceResult(
        n_cells,
        sample_thickness / n_cells * 1000,
        peak_mlr_val,
        time_to_peak,
        time_to_ignition,
        total_mass_loss,
        maximum(T_surf),
        maximum(T_back),
        sol.extras.thickness_history[end] * 1000,
        sol.solve_time,
        sol.retcode,
        t,
        mlr,
        T_surf,
        T_back,
    )
end

# ============================================================================
# Save results to CSV
# ============================================================================

"""
Write two kinds of CSV files to `dir`:
  convergence_scalars.csv        – one row per grid size, all scalar QoIs
  convergence_curves_<N>cells.csv – time-series (time, mlr, T_surf, T_back) per run
"""
function save_results(results::Vector{ConvergenceResult}, dir::String)
    # --- Scalar QoI summary ---
    scalar_path = joinpath(dir, "convergence_scalars.csv")
    open(scalar_path, "w") do io
        println(
            io,
            "n_cells,cell_size_mm,peak_mlr_g_m2s,time_to_ignition_s," *
            "time_to_peak_mlr_s,total_mass_loss_pct,peak_surface_temp_K," *
            "peak_back_temp_K,final_thickness_mm,solve_time_s,retcode",
        )
        for r in results
            tig =
                isfinite(r.time_to_ignition) ? @sprintf("%.4f", r.time_to_ignition) : "Inf"
            println(
                io,
                @sprintf(
                    "%d,%.6f,%.6f,%s,%.4f,%.6f,%.4f,%.4f,%.6f,%.4f,%s",
                    r.n_cells,
                    r.cell_size_mm,
                    r.peak_mlr * 1000,
                    tig,
                    r.time_to_peak_mlr,
                    r.total_mass_loss_pct,
                    r.peak_surface_temp,
                    r.peak_back_temp,
                    r.final_thickness_mm,
                    r.solve_time,
                    string(r.retcode)
                ),
            )
        end
    end
    println("  Saved convergence_scalars.csv")

    # --- Per-run time-series curves ---
    for r in results
        curve_path = joinpath(dir, "convergence_curves_$(r.n_cells)cells.csv")
        open(curve_path, "w") do io
            println(io, "time_s,mlr_g_m2s,surface_temp_K,back_temp_K")
            for j in eachindex(r.times)
                println(
                    io,
                    @sprintf(
                        "%.6f,%.8f,%.6f,%.6f",
                        r.times[j],
                        r.mlr_curve[j] * 1000,
                        r.surface_temp_curve[j],
                        r.back_temp_curve[j]
                    ),
                )
            end
        end
    end
    println("  Saved convergence_curves_<N>cells.csv for each grid size")
end

# ============================================================================
# Main
# ============================================================================

function main()
    n_workers = nworkers()
    println("\n" * "="^70)
    println("  Grid Convergence Study — Douglas Fir Cone Calorimeter")
    println("="^70)
    println("  Grid sizes: ", join(GRID_SIZES, ", "), " cells")
    println("  Sample thickness: 12 mm")
    println(
        "  Cell sizes: ",
        join([@sprintf("%.3f", 12.0 / n) for n in GRID_SIZES], ", "),
        " mm",
    )
    println("  Workers: $n_workers (use `julia -p N` to run in parallel)")
    println("="^70 * "\n")

    mkpath(RESULTS_DIR)

    if n_workers > 1
        # --- Parallel execution via pmap ---
        println(
            "  Running $(length(GRID_SIZES)) grid sizes in parallel on $n_workers workers...",
        )
        t_wall_start = time()

        solutions = pmap(build_and_solve, GRID_SIZES)

        t_wall = time() - t_wall_start
        println(@sprintf("  All solves completed in %.1f s wall time\n", t_wall))

        # Extract results in original order
        results = [extract_result(sol, n) for (sol, n) in zip(solutions, GRID_SIZES)]
        for r in results
            println(
                @sprintf(
                    "    n_cells = %3d  [%s]  peak MLR = %.4f g/(m²·s)  solve = %.1f s",
                    r.n_cells,
                    r.retcode,
                    r.peak_mlr * 1000,
                    r.solve_time
                ),
            )
        end
    else
        # --- Sequential execution ---
        results = ConvergenceResult[]
        for (i, n) in enumerate(GRID_SIZES)
            cell_mm = 12.0 / n
            println(
                @sprintf(
                    "  [%d/%d] Running n_cells = %d (Δx = %.3f mm)...",
                    i,
                    length(GRID_SIZES),
                    n,
                    cell_mm
                ),
            )

            t_start = time()
            sol = build_and_solve(n)
            elapsed = time() - t_start

            r = extract_result(sol, n)
            push!(results, r)

            println(
                @sprintf(
                    "         Done in %.1f s  [%s]  peak MLR = %.4f g/(m²·s)",
                    elapsed,
                    r.retcode,
                    r.peak_mlr * 1000
                ),
            )
        end
    end

    # Reference = finest grid
    ref = results[1]

    # ========================================================================
    # Save results to CSV
    # ========================================================================

    println("\nSaving results...")
    save_results(results, RESULTS_DIR)

    # ========================================================================
    # Convergence Table
    # ========================================================================

    println("\n" * "="^70)
    println("  Convergence Results (reference: $(ref.n_cells) cells)")
    println("="^70)

    # Header
    println(
        @sprintf(
            "\n  %-8s %-8s  %-12s %-12s %-12s %-12s %-12s %-10s",
            "n_cells",
            "Δx [mm]",
            "Peak MLR",
            "t_ign [s]",
            "t_peak [s]",
            "Mass Loss",
            "T_surf,max",
            "Solve [s]"
        ),
    )
    println(
        @sprintf(
            "  %-8s %-8s  %-12s %-12s %-12s %-12s %-12s %-10s",
            "",
            "",
            "[g/(m²·s)]",
            "",
            "",
            "[%]",
            "[K]",
            ""
        ),
    )
    println("  " * "-"^96)

    for r in results
        println(
            @sprintf(
                "  %-8d %-8.3f  %-12.4f %-12.2f %-12.2f %-12.2f %-12.1f %-10.1f",
                r.n_cells,
                r.cell_size_mm,
                r.peak_mlr * 1000,
                r.time_to_ignition,
                r.time_to_peak_mlr,
                r.total_mass_loss_pct,
                r.peak_surface_temp,
                r.solve_time
            ),
        )
    end

    # Relative errors
    println(
        @sprintf(
            "\n  %-8s %-8s  %-12s %-12s %-12s %-12s %-12s %-10s",
            "n_cells",
            "Δx [mm]",
            "Δ Peak MLR",
            "Δ t_ign",
            "Δ t_peak",
            "Δ Mass Loss",
            "Δ T_surf",
            "Speedup"
        ),
    )
    println("  " * "-"^96)

    for r in results
        Δ_mlr = (r.peak_mlr - ref.peak_mlr) / ref.peak_mlr * 100
        Δ_tig = if isfinite(r.time_to_ignition) && isfinite(ref.time_to_ignition)
            (r.time_to_ignition - ref.time_to_ignition) / ref.time_to_ignition * 100
        else
            NaN
        end
        Δ_tp = (r.time_to_peak_mlr - ref.time_to_peak_mlr) / ref.time_to_peak_mlr * 100
        Δ_ml =
            (r.total_mass_loss_pct - ref.total_mass_loss_pct) / ref.total_mass_loss_pct *
            100
        Δ_ts = (r.peak_surface_temp - ref.peak_surface_temp) / ref.peak_surface_temp * 100
        speedup = ref.solve_time / r.solve_time

        println(
            @sprintf(
                "  %-8d %-8.3f  %+11.2f%% %+11.2f%% %+11.2f%% %+11.2f%% %+11.2f%% %9.1fx",
                r.n_cells,
                r.cell_size_mm,
                Δ_mlr,
                Δ_tig,
                Δ_tp,
                Δ_ml,
                Δ_ts,
                speedup
            ),
        )
    end

    # ========================================================================
    # Compute curve-level L2 errors
    # ========================================================================

    println("\n  Curve-level L2 relative errors vs $(ref.n_cells)-cell reference:")
    println("  " * "-"^60)
    println(
        @sprintf(
            "  %-8s  %-15s %-15s %-15s",
            "n_cells",
            "MLR L2 [%]",
            "T_surf L2 [%]",
            "T_back L2 [%]"
        ),
    )
    println("  " * "-"^60)

    for r in results
        # L2 relative error: ||f - f_ref||₂ / ||f_ref||₂
        mlr_l2 = norm(r.mlr_curve .- ref.mlr_curve) / norm(ref.mlr_curve) * 100
        tsurf_l2 =
            norm(r.surface_temp_curve .- ref.surface_temp_curve) /
            norm(ref.surface_temp_curve) * 100
        tback_l2 =
            norm(r.back_temp_curve .- ref.back_temp_curve) / norm(ref.back_temp_curve) * 100

        println(
            @sprintf(
                "  %-8d  %-15.3f %-15.3f %-15.3f",
                r.n_cells,
                mlr_l2,
                tsurf_l2,
                tback_l2
            ),
        )
    end

    # ========================================================================
    # Plots
    # ========================================================================

    println("\nGenerating plots...")

    colors = [:black, :blue, :green, :orange, :red, :purple]

    # --- 1. MLR overlay ---
    plt_mlr = plot(
        xlabel = "Time [s]",
        ylabel = "MLR [g/(m²·s)]",
        title = "Mass Loss Rate — Grid Convergence",
        legend = :topright,
        size = (900, 500),
    )
    for (i, r) in enumerate(results)
        lw = r.n_cells == ref.n_cells ? 2.5 : 1.5
        ls = r.n_cells == ref.n_cells ? :solid : :dash
        plot!(
            r.times,
            r.mlr_curve .* 1000,
            label = "$(r.n_cells) cells ($(r.cell_size_mm) mm)",
            lw = lw,
            ls = ls,
            color = colors[i],
        )
    end
    savefig(plt_mlr, joinpath(RESULTS_DIR, "convergence_mlr.png"))
    println("  Saved convergence_mlr.png")

    # --- 2. Surface temperature overlay ---
    plt_tsurf = plot(
        xlabel = "Time [s]",
        ylabel = "Surface Temperature [K]",
        title = "Surface Temperature — Grid Convergence",
        legend = :bottomright,
        size = (900, 500),
    )
    for (i, r) in enumerate(results)
        lw = r.n_cells == ref.n_cells ? 2.5 : 1.5
        ls = r.n_cells == ref.n_cells ? :solid : :dash
        plot!(
            r.times,
            r.surface_temp_curve,
            label = "$(r.n_cells) cells",
            lw = lw,
            ls = ls,
            color = colors[i],
        )
    end
    savefig(plt_tsurf, joinpath(RESULTS_DIR, "convergence_surface_temp.png"))
    println("  Saved convergence_surface_temp.png")

    # --- 3. Back temperature overlay ---
    plt_tback = plot(
        xlabel = "Time [s]",
        ylabel = "Back Temperature [K]",
        title = "Back Temperature — Grid Convergence",
        legend = :bottomright,
        size = (900, 500),
    )
    for (i, r) in enumerate(results)
        lw = r.n_cells == ref.n_cells ? 2.5 : 1.5
        ls = r.n_cells == ref.n_cells ? :solid : :dash
        plot!(
            r.times,
            r.back_temp_curve,
            label = "$(r.n_cells) cells",
            lw = lw,
            ls = ls,
            color = colors[i],
        )
    end
    savefig(plt_tback, joinpath(RESULTS_DIR, "convergence_back_temp.png"))
    println("  Saved convergence_back_temp.png")

    # --- 4. Relative error vs grid size ---
    # Helper: replace non-positive values with NaN so log10 scale doesn't blow up
    pos_or_nan(x) = x > 0.0 ? x : NaN

    n_vec = [r.n_cells for r in results]
    Δ_peak_mlr =
        [pos_or_nan(abs(r.peak_mlr - ref.peak_mlr) / ref.peak_mlr * 100) for r in results]
    Δ_tig = [
        isfinite(r.time_to_ignition) && isfinite(ref.time_to_ignition) ?
        pos_or_nan(
            abs(r.time_to_ignition - ref.time_to_ignition) / ref.time_to_ignition * 100,
        ) : NaN for r in results
    ]
    Δ_mass = [
        pos_or_nan(
            abs(r.total_mass_loss_pct - ref.total_mass_loss_pct) / ref.total_mass_loss_pct * 100,
        ) for r in results
    ]
    Δ_tsurf = [
        pos_or_nan(
            abs(r.peak_surface_temp - ref.peak_surface_temp) / ref.peak_surface_temp * 100,
        ) for r in results
    ]

    # Compute y-axis limits from finite data so log scale always has valid ticks
    all_errors = filter(isfinite, vcat(Δ_peak_mlr, Δ_tig, Δ_mass, Δ_tsurf))
    y_min = isempty(all_errors) ? 1e-4 : max(minimum(all_errors) / 10, 1e-6)
    y_max = isempty(all_errors) ? 100.0 : maximum(all_errors) * 10

    plt_err = plot(
        xlabel = "Number of Cells",
        ylabel = "Relative Error [%]",
        title = "Scalar QoI Convergence",
        xscale = :log10,
        yscale = :log10,
        legend = :topright,
        size = (900, 500),
        xlims = (10, 600),
        ylims = (y_min, y_max),
    )
    # Skip reference (error = 0 by definition)
    idx = 2:length(results)
    plot!(n_vec[idx], Δ_peak_mlr[idx], marker = :circle, lw = 2, label = "Peak MLR")
    if any(isfinite, Δ_tig[idx])
        plot!(n_vec[idx], Δ_tig[idx], marker = :square, lw = 2, label = "Time to Ignition")
    end
    plot!(n_vec[idx], Δ_mass[idx], marker = :diamond, lw = 2, label = "Total Mass Loss")
    plot!(
        n_vec[idx],
        Δ_tsurf[idx],
        marker = :utriangle,
        lw = 2,
        label = "Peak Surface Temp",
    )
    # 1% threshold line
    hline!([1.0], color = :gray, ls = :dash, lw = 1, label = "1% error")
    savefig(plt_err, joinpath(RESULTS_DIR, "convergence_error.png"))
    println("  Saved convergence_error.png")

    # --- 5. Solve time / speedup ---
    solve_times = [r.solve_time for r in results]
    speedups = [ref.solve_time / r.solve_time for r in results]

    plt_time = plot(
        layout = (1, 2),
        size = (1000, 400),
        title = ["Solve Time vs Grid Size" "Speedup vs Reference ($(ref.n_cells) cells)"],
    )
    bar!(
        plt_time[1],
        string.(n_vec),
        solve_times,
        xlabel = "Number of Cells",
        ylabel = "Solve Time [s]",
        legend = false,
        color = :steelblue,
        alpha = 0.8,
    )
    bar!(
        plt_time[2],
        string.(n_vec),
        speedups,
        xlabel = "Number of Cells",
        ylabel = "Speedup Factor",
        legend = false,
        color = :coral,
        alpha = 0.8,
    )
    hline!(plt_time[2], [1.0], color = :black, ls = :dash, lw = 1)
    savefig(plt_time, joinpath(RESULTS_DIR, "convergence_timing.png"))
    println("  Saved convergence_timing.png")

    # ========================================================================
    # Summary
    # ========================================================================

    println("\n" * "="^70)
    println("  Grid Convergence Study Complete!")
    println("  Results in: $RESULTS_DIR")
    println("="^70)
end

# Run
main()
