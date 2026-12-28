# =============================================================================
# Guide chapter generator: one markdown chapter per verification case family.
# =============================================================================
#
# Writes `<outdir>/<base id>.md` (e.g. V-HC-02.md covering members a–d) plus
# `<outdir>/index.md` (methodology + machine-written dashboard), in the FDS
# Verification Guide shape: problem statement → figures overlaying expected vs
# computed → error/order statement. The problem statement is the case file's
# leading comment banner — single source, so the chapter can never drift from
# what the test actually runs. `docs/make.jl` copies `<outdir>` into
# `docs/src/guide/verification/` at build time.
#
# Validation (same hard-fail invariant as docs/generate_guide.jl): a stray `$`
# outside code would render as mangled prose under Documenter, so it aborts
# chapter generation.

using Printf

"Family id: member ids differ only by a trailing letter (V-HC-02a → V-HC-02)."
base_case_id(id::String) = replace(id, r"(?<=\d)[a-z]+$" => "")

_fmt(x::Float64) = isnan(x) ? "—" : @sprintf("%.4g", x)
_md_cell(s::AbstractString) = replace(s, "|" => "\\|", "\n" => " ")

function _md_table(io, header::Vector{String}, rows)
    println(io, "| ", join(_md_cell.(header), " | "), " |")
    println(io, "|", repeat(" --- |", length(header)))
    for row in rows
        println(io, "| ", join(_md_cell.(string.(collect(row))), " | "), " |")
    end
    println(io)
end

function _write_cost_comparison(io, case_id::String, figures, rows)
    println(io, "#### Cost at matched accuracy\n")
    println(
        io,
        """
        Each external code appears at its matched mesh h and time step Δt, at
        coarser steps (2Δt, 4Δt) and at refinements (Δt/2, Δt/4, h/2 at Δt/4,
        h/2 at Δt/2); this code at its report ladder, the external meshes and any
        finer cost-only meshes, each at its report tolerances and at 10, 100 and
        1000 times looser ones, the counterpart of the coarser steps. A coarse
        configuration a code cannot express or complete is left out; for the
        external codes the reason is in the matched provenance. The error is the
        largest analytical error over
        the curves and references the external run is scored on. Times are FDS's
        internal elapsed time, which excludes its MPI start-up; Gpyro's and
        ThermaKin's process time; and this code's warm problem construction and
        solve. Each is the median of repeated runs on one pinned core
        (`scripts/timing/README.md`; data and provenance in
        `test/verification/reference/matched/timing/`). On the smallest problems
        the external times are mostly input, setup and output. In the figure,
        filled markers are each external code's matched mesh and step and this
        code's report tolerances, open markers are the other runs, and this
        code's line joins its cheapest configuration at each accuracy; lower left
        is better. Errors at or below 1e-12 count as exact
        when matching accuracy, errors at or below 1e-14 are drawn at 1e-14, and
        runs every code solves exactly are not drawn.
        """,
    )
    for (kind, path) in figures
        println(io, "![$(case_id) $(kind)]($(path))\n")
    end
    println(
        io,
        "For each external mesh and step: the external code's cheapest run at least as " *
        "accurate (often itself; a coarser or finer run of the same code when that " *
        "costs less), this code's cheapest configuration at least as accurate on every " *
        "scored reference (its cells, and its tolerance multiplier when looser than the " *
        "report's), and the ratio of the two. A ratio marked ≥ uses this code's " *
        "coarsest configuration, fewest cells at the loosest tolerance, whose accuracy " *
        "already exceeds the external run's.\n",
    )
    _md_table(
        io,
        [
            "External run",
            "Mesh, step",
            "External error",
            "External time (s)",
            "Cheapest external at this accuracy (s)",
            "Our cells, tolerance",
            "Our time (s)",
            "Cheapest external/our time",
        ],
        [
            (
                r[1],
                LEVEL_LABELS[r[2]],
                _fmt(r[3]),
                _fmt(r[4]),
                _fmt(r[5]),
                r[6],
                isnan(r[7]) ? "—" : _fmt(r[7]),
                isempty(r[8]) ? "—" : r[8],
            ) for r in rows
        ],
    )
end

"""
Leading comment banner of a case file, comment markers stripped, horizontal
rules and the redundant `V-XX-NN — title` removed with the lines that continue
it down to the next rule or blank line (the chapter supplies its own heading).
"""
function case_banner(case_file::String)
    banner = String[]
    for line in readlines(case_file)
        startswith(line, "#") || break
        push!(banner, replace(line, r"^# ?" => ""))
    end
    rule_or_blank(l) = occursin(r"^=+$", l) || isempty(strip(l))
    k = findfirst(l -> !rule_or_blank(l), banner)
    if k !== nothing && occursin(r"^V-[A-Z]+-\d+", banner[k])
        stop = findnext(rule_or_blank, banner, k + 1)
        deleteat!(banner, k:(stop===nothing ? length(banner) : stop-1))
    end
    filter!(l -> !occursin(r"^=+$", l), banner)
    while !isempty(banner) && isempty(strip(banner[1]))
        popfirst!(banner)
    end
    return strip(join(banner, "\n"))
end

function validate_chapter(label::String, text::String)
    in_fence = false
    for (ln, line) in enumerate(split(text, '\n'))
        if startswith(lstrip(line), "```")
            in_fence = !in_fence
            continue
        end
        in_fence && continue
        startswith(line, "    ") && continue          # indented code block
        stripped = replace(line, r"`[^`]*`" => "")     # inline code spans
        occursin('$', stripped) && error(
            "$label:$ln: stray \$ outside code — chapters must not emit " *
            "TeX-style math (use unicode or fenced blocks in the case banner)",
        )
    end
end

function _write_member!(io, r::CaseReportResult)
    case = r.case
    n_finest = r.ladder_ns[end]
    qois = isempty(r.qois) ? QoIResult[] : r.qois[end]

    label = report_resolution(case)
    n_phrase = label == "n_cells" ? "n = $(n_finest)" : "n = $(n_finest) $(label)"
    println(io, "### Quantities of interest ($(n_phrase))\n")
    if isempty(qois)
        println(io, "_QoI evaluation unavailable at this resolution._\n")
    else
        _md_table(
            io,
            ["QoI", "value", "exact", "error", "tolerance", "within tol", "provenance"],
            [
                (
                    q.name,
                    _fmt(q.value),
                    _fmt(q.exact),
                    _fmt(q.error),
                    _fmt(q.tol),
                    q.error < q.tol ? "yes" : "**no**",
                    q.comment,
                ) for q in qois
            ],
        )
    end

    # Figures: base results inline; cross-code material gets its own narrated
    # section below rather than being dumped in sequence.
    _is_vs_err(k) = endswith(string(k), "_vs_codes_error")
    _is_vs(k) = endswith(string(k), "_vs_codes") && !_is_vs_err(k)
    _is_cc(k) = _is_vs(k) || _is_vs_err(k) || k === :cost
    for (kind, path) in r.figures
        _is_cc(kind) && continue
        println(io, "![$(case.id) $(kind)]($(path))\n")
    end

    cc_err = [(k, p) for (k, p) in r.figures if _is_vs_err(k)]
    cc_over = [(k, p) for (k, p) in r.figures if _is_vs(k)]
    cc_cost = [(k, p) for (k, p) in r.figures if k === :cost]
    if !(isempty(cc_err) && isempty(cc_over) && isempty(r.cost_rows))
        println(io, "### Comparison with other codes\n")
        println(
            io,
            "Physical-problem agreement does not establish equal discretization or cost. " *
            "See the [mesh and time comparison basis](comparison_coverage.md#comparison-basis-audit) " *
            "and [per-pair inventory](assets/comparison_basis.csv). Costs are compared " *
            "at matched accuracy only.\n",
        )
        if has_matched_comparison(case.id)
            println(
                io,
                "Matched native-input runs at seven configurations (coarser and finer " *
                "time steps at fixed mesh, and a finer mesh) are retained under " *
                "`test/verification/reference/matched/`. See the " *
                "[coverage and matching notes](comparison_coverage.md). " *
                "The plotted external series use the base resolution; " *
                "[analytical errors at every configuration](assets/$(case.id)/$(case.id)_comparison_accuracy.csv) " *
                "are retained separately, and the same runs are timed for the cost comparison.\n",
            )
        end
        if haskey(case.report, :comparison_note)
            println(io, case.report.comparison_note, "\n")
        elseif !has_matched_comparison(case.id)
            println(
                io,
                """
                Reference runs from other codes are under `test/verification/reference/`,
                with their decks, outputs and provenance; check case-specific parameters
                and transformations before comparing. Where error panels are present,
                they compare against the analytical reference.
                """,
            )
        end
        if !r.timings_recorded
            println(io, "Accuracy comparison only; timing measurements are omitted.\n")
        end
        if !isempty(cc_err)
            println(
                io,
                "Error panels show absolute error at each code's output points. " *
                "Zeros are displayed at 1e-12 on the logarithmic axis; the reference " *
                "CSV precision limits the discernible error.\n",
            )
        end
        for (kind, path) in cc_err
            println(io, "![$(case.id) $(kind)]($(path))\n")
        end
        if !isempty(r.cost_rows)
            _write_cost_comparison(io, case.id, cc_cost, r.cost_rows)
        end
        if !isempty(cc_over)
            println(
                io,
                "Solution overlays including the other codes' points: ",
                join(("[$(k)]($(p))" for (k, p) in cc_over), ", "),
                ".\n",
            )
        end
    end

    if !isempty(r.norms) && !isempty(keys(r.norms[1]))
        println(io, "### Convergence\n")
        norm_names = collect(keys(r.norms[1]))
        _md_table(
            io,
            vcat(
                [label, "h"],
                r.timings_recorded ? ["wall (s)"] : String[],
                string.(norm_names),
            ),
            [
                vcat(
                    Any[r.ladder_ns[i], _fmt(1.0 / r.ladder_ns[i])],
                    r.timings_recorded ? Any[_fmt(r.ladder_wall[i])] : Any[],
                    Any[_fmt(getproperty(r.norms[i], nm)) for nm in norm_names],
                ) for i in eachindex(r.ladder_ns)
            ],
        )
        if r.timings_recorded
            println(
                io,
                "Wall time: median of up to five warm runs of problem construction and ",
                "solve on one pinned core, after a discarded compiling run.\n",
            )
        end
        expected = report_expected_order(case)
        if r.observed_order !== nothing
            print(io, "Observed order $( _fmt(r.observed_order)) ($(norm_names[1]))")
            expected === nothing || print(io, ", expected $(expected)")
            println(io, ".\n")
        end
        exact = report_exact(case)
        exact === nothing || println(
            io,
            "No order: the discretization reproduces the reference, and every ",
            "error of the assert-mode ladder is at most $(exact).\n",
        )
    end

    println(io, "### Solver configuration\n")
    _md_table(
        io,
        ["setting", "value"],
        vcat(
            [(
                "integrator",
                haskey(r.solve_kwargs, :integrator_policy) ?
                string(r.solve_kwargs.integrator_policy) : "Rodas5P (default)",
            )],
            [(string(k), repr(v)) for (k, v) in pairs(r.solve_kwargs)],
        ),
    )
end

"""
Write one chapter per case family plus `index.md`. `results` come from
`run_case_report` (non-reported cases already filtered out); `all_cases` is
the full built list, used to note report-mode opt-outs in the index.
"""
function write_chapters(
    results::Vector{CaseReportResult},
    all_cases::Vector{VerificationCase},
    outdir::String;
    write_index::Bool = true,
)
    families = Dict{String,Vector{CaseReportResult}}()
    order = String[]
    for r in results
        b = base_case_id(r.case.id)
        haskey(families, b) || (families[b] = CaseReportResult[]; push!(order, b))
        push!(families[b], r)
    end
    sort!(order)

    for base in order
        members = families[base]
        lead = members[1].case
        io = IOBuffer()
        println(io, "# $(base) — $(lead.title)\n")
        println(io, "**Tags:** ", join(("`$(t)`" for t in lead.tags), ", "), "\n")
        println(io, "**References:**\n")
        for ref in lead.references
            println(io, "- ", ref)
        end
        println(io)
        banner_file = joinpath(ROOT, "test", "verification", "cases", "$(base).jl")
        banner = isfile(banner_file) ? case_banner(banner_file) : ""
        if !isempty(banner)
            println(io, "## Problem statement\n")
            println(io, banner, "\n")
        end
        for r in members
            if length(members) > 1 || r.case.id != base
                println(io, "## $(r.case.id) — $(r.case.title)\n")
            end
            # A member defined in a file of its own states its problem there.
            member_file = joinpath(ROOT, "test", "verification", "cases", "$(r.case.id).jl")
            if r.case.id != base && isfile(member_file)
                member_banner = case_banner(member_file)
                isempty(member_banner) || println(io, member_banner, "\n")
            end
            haskey(r.case.report, :note) && println(io, "_$(r.case.report.note)_\n")
            _write_member!(io, r)
        end
        text = rstrip(String(take!(io))) * "\n"
        validate_chapter("$(base).md", text)
        write(joinpath(outdir, "$(base).md"), text)
    end

    # A partial report refreshes its rows and preserves unselected cases.
    # Drop rows for cases that are no longer present in the suite.
    write_index || return nothing
    io = IOBuffer()
    println(
        io,
        """
        # Verification suite report

        Verification checks for Pyrolysis.jl use analytical,
        manufactured and independent conservation constraints as identified in
        each case. The report includes error norms, tolerances with provenance,
        and observed convergence orders where available. Burnout histories without
        an independent peak or timing reference are reported without asserting
        those quantities. Methodology, case selection, and the dual-mode
        (CI assert / report) architecture are described in the Technical
        Reference Guide, §18.1–§18.2; the assert-mode twin of
        this report runs in `Pkg.test()` from the same case definitions
        (`test/verification/`).

        The summary tables use each case’s finest report resolution. Coarser
        resolutions are retained to show convergence and can exceed the
        CI tolerances; their CSV rows record those failures explicitly.

        Figures follow the FDS Verification Guide convention: lines are the
        exact/reference solution, markers are the solver. Tolerances are
        pinned at ~3× the observed error at pin time (the provenance column).

        Selected cases include retained FDS 6.11.1, pinned Gpyro V2 and ThermaKin2Ds 7
        results. Their decks, transformations and available provenance are documented in
        `test/verification/reference/`. The [comparison coverage](comparison_coverage.md)
        identifies matched problems, partial coverage, and excluded physics.
        The [comparison-basis audit](comparison_coverage.md#comparison-basis-audit)
        records meshes, observations and temporal sensitivity. Costs are compared only
        at matched accuracy: each matched case plots time against analytical error for
        every external run and for this code's resolution ladder, timed under
        `scripts/timing/README.md`.

        Generated by
        `scripts/verification/run_reports.jl`. Regenerate with:
        `julia --project=scripts/verification scripts/verification/run_reports.jl`
        """,
    )
    rows = Any[]
    for base in order, r in families[base]
        qois = isempty(r.qois) ? QoIResult[] : r.qois[end]
        worst = isempty(qois) ? NaN : maximum(q.error / q.tol for q in qois)
        push!(
            rows,
            (
                "[$(r.case.id)]($(base).md)",
                r.case.title,
                join(string.(r.case.tags), ", "),
                isempty(qois) ? "—" :
                "$(count(q -> q.error < q.tol, qois))/$(length(qois))",
                _fmt(worst),
                r.observed_order === nothing ? "—" : _fmt(r.observed_order),
            ),
        )
    end
    refreshed = Set(r.case.id for r in results)
    available = Set(c.id for c in all_cases if !isempty(pairs(c.report)))
    existing_index = joinpath(outdir, "index.md")
    if isfile(existing_index)
        for line in eachline(existing_index)
            id = match(r"^\| \[(V-[A-Z]+-[0-9]+[a-z]*)\]", line)
            id === nothing && continue
            id[1] in available && !(id[1] in refreshed) || continue
            push!(rows, Tuple(strip.(split(strip(line, ['|', ' ']), r"(?<!\\)\|"))))
        end
    end
    sort!(rows; by = first)
    _md_table(
        io,
        ["case", "title", "tags", "QoIs within tol", "worst error/tol", "observed order"],
        rows,
    )
    skipped = [c.id for c in all_cases if isempty(pairs(c.report))]
    if !isempty(skipped)
        println(
            io,
            "Cases without report-mode output (no `report` metadata yet): ",
            join(skipped, ", "),
            ".",
        )
    end
    text = rstrip(String(take!(io))) * "\n"
    validate_chapter("index.md", text)
    write(joinpath(outdir, "index.md"), text)
    return nothing
end
