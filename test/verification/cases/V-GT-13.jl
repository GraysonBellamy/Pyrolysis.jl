# =============================================================================
# V-GT-13 — Boxes and meridian sections that move gas reduce to their line
# =============================================================================
#
# A wood (ρ = 500 kg/m³ of a skeleton of 1500 kg/m³, c = 1500 J/(kg·K),
# k = 0.15 W/(m·K), ε = 0.9) pyrolyses, at A = 1e10 1/s, E = 150 kJ/mol and
# h = −300 kJ/kg, into a char (ρ = 150 of 1800 kg/m³, c = 1100, k = 0.08,
# ε = 0.95) and a gas (M = 0.06 kg/mol), its yields 0.25 and 0.75. Its pores
# (two thirds of its volume) start full of air (M = 0.029 kg/mol) at 1.01
# times the pressure of the air outside, 101325 Pa, the solid at 300 K. One
# face is heated by 50 kW/m² while it reradiates and convects
# (h = 10 W/(m²·K)) to 300 K surroundings and exchanges gas with that air
# through the analogy film; every other face is adiabatic and sealed. The gas
# moves under one of three laws:
#
#     member   law                                         section
#     a        lumped transfer, λ = 1e-5 (char 3λ)         two unit columns
#     b        lumped transfer, λ = 1e-6, Darcy flow,       two unit columns
#              κ = 1e-13 m² (char 10κ), μ the gases'
#     c        dusty gas, κ = 1e-13 m² (char 10κ),          two unit columns
#              tortuosity 2, D = 2e-5 m²/s at 300 K, 1 atm
#     d        as b                                        two rows of a meridian
#                                                          section, the side heated
#     e        as b                                        two rings of a meridian
#                                                          section, the top heated
#
# The line is 10 mm long in n = 20 equal cells, planar for a, b, c and e,
# cylindrical (radius 10 mm, the outer face heated, the axis its back) for d.
# The section's nodes along the line are the line's to the last bit: in a to c
# two columns each 1 m wide, in d two rows each 1 m high, in e two rings
# about the axis of radii 0.3 and 0.5 m. No gas or heat crosses the faces
# between the copies, so each copy is the line: the reference is the line's
# solve of the same problem, made by the same code.
#
# Both solves start with a 0.1 s step and run to 30 s at a relative
# tolerance of 1e-6, the section first. Compared at every output time (every
# 3 s): the largest |T_section − T_line| over the cells; the outward mass flux
# through the heated face against the line's, relative to the line's largest;
# the largest pore pressure against the line's, relative to the line's
# largest. Under the lumped law, with or without Darcy flow (a, b, d, e), the
# two solves take the same accepted and rejected steps, and the temperatures
# agree within 1e-8 K, the flux and the pressure within 1e-8. The dusty-gas
# law's interface solve accepts a guess within 2e-10, so the net flux at a
# nearly uniform face holds some 1e-6 of itself and the two solves' steps
# may part: c is held to the tolerance, its temperatures within 1e-6 times the
# line's largest, the flux and the pressure within 1e-5, each component's mass
# per copy within 1e-4 of the line's largest of that component, and its
# accepted steps within 5 % of the line's. The pores start above the outside
# pressure because at that pressure the start is a knife-edge: the last bit
# of the cell under the heated face decides the sign of the first pressure
# difference there, and with it the first steps.

# The gas transfer coefficient λ, the permeability κ and the transport model
# of each law.
function _vgt13_law(law)
    if law === :lumped
        return 1e-5, 0.0, LumpedTransfer()
    elseif law === :darcy
        return 1e-6, 1e-13, LumpedTransfer()
    end
    return 0.0,
    1e-13,
    DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
end

function _vgt13_wood(law)
    λ, κ, transport = _vgt13_law(law)
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = λ,
        κ = κ,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 3λ,
        κ = 10κ,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    pyrolysis = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (virgin, char, gas, air),
        reactions = (pyrolysis,),
        gas_transport = transport,
    )
end

# The heated face's conditions, and those of a sealed adiabatic face.
_vgt13_exposed() = (
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0),
    AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))),
)
_vgt13_sealed() = (AdiabaticBC(), ImpermeableBC())

# The pores' air at 1.01 times the outside pressure [kg/m³ of the wood].
const _VGT13_AIR =
    1.01 * 101325.0 * 0.029 / (Pyrolysis.Materials.R_GAS * 300.0) * (1 - 500.0 / 1500.0)
const _VGT13_TIMES = collect(0.0:3.0:30.0)

function _vgt13_problem(mesh, law, cond)
    return PyrolysisProblem(
        mesh = mesh,
        material = _vgt13_wood(law),
        bc_set = BoundaryConditionSet(thermal = map(first, cond), mass = map(last, cond)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0, x -> _VGT13_AIR],
        tspan = (0.0, _VGT13_TIMES[end]),
        output_times = _VGT13_TIMES,
    )
end

function _vgt13_case(label::String)
    law, section = Dict(
        "a" => (:lumped, :columns),
        "b" => (:darcy, :columns),
        "c" => (:dusty, :columns),
        "d" => (:darcy, :rows),
        "e" => (:darcy, :rings),
    )[label]
    copies = 2
    rings = [0.0, 0.3, 0.5]
    cylindrical = section === :rows
    # The section's heated tag, its axis along the line, and its surface and
    # back series.
    exposed = cylindrical ? :right : :top
    along = cylindrical ? 1 : 2
    series = cylindrical ? (surface = :right, back = :axis) : (;)
    # Section cell of line cell `l` in copy `c`, the first axis fastest.
    cellid(l, c, n) = cylindrical ? l + (c - 1) * n : c + (l - 1) * copies

    function build(n)
        line = uniform_mesh(0.01, n; coordinates = cylindrical ? Cylindrical() : Planar())
        s = [p[1] for p in line.positions]
        heated, sealed = _vgt13_exposed(), _vgt13_sealed()
        if section === :columns
            mesh = box_mesh(collect(0.0:1.0:copies), s)
            cond = (top = heated, bottom = sealed, left = sealed, right = sealed)
        elseif section === :rings
            mesh = box_mesh(rings, s; coordinates = Cylindrical())
            cond = (top = heated, bottom = sealed, right = sealed)
        else
            mesh = box_mesh(s, collect(0.0:1.0:copies); coordinates = Cylindrical())
            cond = (right = heated, bottom = sealed, top = sealed)
        end
        return _vgt13_problem(mesh, law, cond)
    end

    # The line of the section's node coordinates along its axis, heated on
    # top, with the section's material and start; the section is solved first.
    function solve_fn(section_problem; kwargs...)
        s = sort(unique(p[along] for p in section_problem.mesh.positions))
        line = _vgt13_problem(
            line_mesh(s; coordinates = cylindrical ? Cylindrical() : Planar()),
            law,
            (top = _vgt13_exposed(), bottom = _vgt13_sealed()),
        )
        b = suite_solve(section_problem; series..., kwargs...)
        l = suite_solve(line; kwargs...)
        return (;
            retcode = l.retcode == :Success ? b.retcode : l.retcode,
            box = b,
            line = l,
        )
    end

    # The largest differences over the output times: the temperature at
    # each time over the cells; each component's mass per copy relative to
    # the line's largest of it; the heated face's outward mass flux relative
    # to the line's largest; the largest pore pressure relative to the line's
    # largest.
    function differences(r)
        b, l = r.box, r.line
        snapshot_times(b) == l.t ||
            error("the section's snapshots are not at the line's saved times")
        n, NC = size(l.T, 1), size(l.m, 1)
        V = cell_volumes(b.problem.mesh)
        V_line = cell_volumes(l.problem.mesh)
        ΔT = zeros(length(l.t))
        mass = zeros(NC)
        for k in eachindex(l.t)
            snap = snapshot(b, k)
            for j = 1:n, c = 1:copies
                i = cellid(j, c, n)
                ΔT[k] = max(ΔT[k], abs(snap.T[i] - l.T[j, k]))
                factor = V[i] / V_line[j]
                for q = 1:NC
                    mass[q] = max(mass[q], abs(snap.m[q, i] / factor - l.m[q, j, k]))
                end
            end
        end
        F_line, F_box = l.boundary_mass_flux[:top], b.boundary_mass_flux[exposed]
        P_line, P_box = l.gas.pressure_max, b.gas.pressure_max
        return (;
            ΔT,
            T_scale = maximum(l.T),
            mass = [mass[q] / maximum(abs, view(l.m, q, :, :)) for q = 1:NC],
            outflow = maximum(abs, F_box .- F_line) / maximum(abs, F_line),
            pressure = maximum(abs, P_box .- P_line) / maximum(P_line),
        )
    end

    # Observed figures: the temperature form, then the enthalpy form (n = 20).
    observed = Dict(
        "a" => (
            accepted = "151 and 154 on both",
            rejected = "24 and 22 on both",
            T = "1.0e-11 and 8.3e-11 K",
            outflow = "1.4e-13 and 2.6e-12",
            pressure = "2.2e-14 and 8.2e-13",
        ),
        "b" => (
            accepted = "205 and 249 on both",
            rejected = "21 and 27 on both",
            T = "8.5e-12 and 1.0e-11 K",
            outflow = "1.2e-13 and 1.8e-13",
            pressure = "2.4e-15 and 1.7e-15",
        ),
        "c" => (
            accepted = "0 and 0 (210 and 262 on both)",
            T = "5.1e-14 and 1.1e-12",
            outflow = "1.1e-12 and 8.3e-11",
            pressure = "2.4e-14 and 8.6e-12",
            mass = (
                "4.3e-13 and 8.1e-12",
                "4.4e-13 and 8.1e-12",
                "2.0e-12 and 6.5e-11",
                "1.4e-12 and 4.7e-11",
            ),
        ),
        "d" => (
            accepted = "237 and 278 on both",
            rejected = "26 and 32 on both",
            T = "3.4e-12 and 2.3e-10 K",
            outflow = "4.6e-14 and 6.9e-11",
            pressure = "2.5e-15 and 1.5e-12",
        ),
        "e" => (
            accepted = "205 and 249 on both",
            rejected = "21 and 27 on both",
            T = "3.5e-10 and 1.6e-11 K",
            outflow = "3.6e-11 and 3.4e-11",
            pressure = "1.1e-12 and 9.3e-13",
        ),
    )[label]
    reltol = 1e-6

    function qois(r)
        b, l = r.box, r.line
        d = differences(r)
        bounded(name, e, tol, comment) =
            QoIResult(name = name, value = e, error = e, tol = tol, comment = comment)
        flux = bounded(
            "largest |outflow_section − outflow_line| over the output times, relative to the line's largest",
            d.outflow,
            law === :dusty ? 10reltol : 1e-8,
            "the outward mass flux through the heated face; observed $(observed.outflow)",
        )
        pressure = bounded(
            "largest |peak pressure_section − peak pressure_line| over the output times, relative to the line's largest",
            d.pressure,
            law === :dusty ? 10reltol : 1e-8,
            "observed $(observed.pressure)",
        )
        if law === :dusty
            accepted = l.statistics.accepted
            Δaccepted = abs(b.statistics.accepted - accepted) / accepted
            components = (:wood, :char, :gas, :air)
            return [
                bounded(
                    "accepted steps, |section − line| relative to the line's",
                    Δaccepted,
                    0.05,
                    "observed $(observed.accepted)",
                ),
                bounded(
                    "largest |T_section − T_line| over cells and output times, relative to the line's largest T",
                    maximum(d.ΔT) / d.T_scale,
                    reltol,
                    "the relative tolerance; observed $(observed.T)",
                ),
                flux,
                pressure,
                (
                    bounded(
                        "largest |m_section − m_line| of the $(name) per copy, relative to the line's largest",
                        d.mass[q],
                        100reltol,
                        "observed $(observed.mass[q])",
                    ) for (q, name) in enumerate(components)
                )...,
            ]
        end
        step_count(name, field, seen) = (
            e = abs(getfield(b.statistics, field) - getfield(l.statistics, field));
            QoIResult(
                name = name,
                value = e,
                error = e,
                tol = 0.5,
                comment = "must be equal; observed $(seen)",
            )
        )
        return [
            step_count("accepted steps, section − line", :accepted, observed.accepted),
            step_count("rejected steps, section − line", :rejected, observed.rejected),
            bounded(
                "largest |T_section − T_line| over cells and output times",
                maximum(d.ΔT),
                1e-8,
                "K; observed $(observed.T)",
            ),
            flux,
            pressure,
        ]
    end

    title = Dict(
        "a" => "two columns exchanging gas by lumped transfer are the line",
        "b" => "two columns moving gas by Darcy flow are the line",
        "c" => "two columns moving gas under the dusty-gas law are the line, to the tolerance",
        "d" => "a meridian section moving gas by Darcy flow, uniform along z, is the cylindrical line",
        "e" => "a meridian section moving gas by Darcy flow, uniform in r, is the planar line",
    )[label]

    return VerificationCase(
        id = "V-GT-13$(label)",
        title = title,
        tags = [
            :gas_transport,
            :two_dimensional,
            :reduction,
            law === :dusty ? :dusty_gas : law === :darcy ? :darcy : :lumped,
            (section === :columns ? () : (:axisymmetric,))...,
        ],
        references = ["the line's solve of the same problem (this code)"],
        build = build,
        solve_kwargs = (dt = 0.1, reltol = reltol),
        solve_fn = solve_fn,
        qois = qois,
        # warm: both solves 0.07 to 0.36 s, with the QoIs at most 1.1 s
        ci = CIConfig(n_cells = 20, budget_s = 2.0),
        report = (
            n_cells_ladder = [20],
            qoi_curves = (:outflow_history, :difference_history),
            note = "The reference is the line's solve of the same problem; both solves " *
                   "start with a 0.1 s step from pores 1 % above the outside pressure.",
            curves = r -> begin
                d = differences(r)
                [
                    ReportCurve(
                        name = :outflow_history,
                        title = "V-GT-13$(label): mass flux out through the heated face",
                        xlabel = "t (s)",
                        ylabel = "outflow (kg/(m²·s))",
                        series = [
                            CurveSeries(
                                label = "line",
                                x = r.line.t,
                                y = r.line.boundary_mass_flux[:top],
                            ),
                            CurveSeries(
                                label = "section",
                                x = r.box.t,
                                y = r.box.boundary_mass_flux[exposed],
                            ),
                        ],
                    ),
                    ReportCurve(
                        name = :difference_history,
                        title = "V-GT-13$(label): largest |T_section − T_line| over the cells",
                        xlabel = "t (s)",
                        ylabel = "|ΔT| (K)",
                        series = [
                            CurveSeries(
                                label = "largest over the cells",
                                x = r.line.t[2:end],
                                y = d.ΔT[2:end],
                            ),
                        ],
                        yscale = :log10,
                    ),
                ]
            end,
        ),
    )
end

for label in ("a", "b", "c", "d", "e")
    push!(VERIFICATION_CASE_BUILDERS, () -> _vgt13_case(label))
end
