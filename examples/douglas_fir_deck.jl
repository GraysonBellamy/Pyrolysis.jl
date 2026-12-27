# The Douglas fir of the cone calorimeter at 50 kW/m² and the problems built
# on it: the 12 mm line of `convergence_douglas_fir.jl`, and a planar section
# of the same depth and 5 cm wide whose sides are open to the ambient air or
# sealed, the wood isotropic or with its grain along the section, its mesh fixed
# or built to move with the solid. It loads with Pyrolysis alone:
#
#     include("examples/douglas_fir_deck.jl")
#     problem = douglas_fir_section(20, 10; grain = true)
#     solution = solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = false)
#
# and on a mesh that moves with the solid, its bottom held, at the pressure
# tolerance of 10 Pa that the runs of `scripts/timing` give the section:
#
#     problem = douglas_fir_section(20, 10; grain = true, fixed = false)
#     solution = solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = true, pressure_tolerance = 10.0)

using Pyrolysis

# The sample's depth and the section's width [m]
const DOUGLAS_FIR_THICKNESS = 12.0e-3
const DOUGLAS_FIR_WIDTH = 0.05

# The solve keywords of the decks beside `use_ale`: the line moves with its
# solid, and so does a section built with `fixed = false`
const DOUGLAS_FIR_SOLVE = (
    abstol = 1e-9,
    reltol = 1e-7,
    dtmin = 1e-14,
    radiation_model = SURFACE_ABSORPTION,
    min_thickness = 0.5e-3,
)

"""
    douglas_fir_material(; grain = false)

The Douglas fir: the wood, four intermediates and the char (heat capacities
from HFM and STA/DSC, the intermediates' interpolated by cumulative mass loss),
the bound water, five pyrolysis gases, the water vapour and the air; five
pyrolysis steps; the two-way phase change of the bound water toward the CAST
spruce isotherm. With `grain = true` the six solids carry their gas transfer
coefficient `λ` and permeability `κ` per material axis: along the grain
(material axis 1) ten times the transfer coefficient and a thousand times the
permeability they carry across it; the conductivity is the same along every
axis.
"""
function douglas_fir_material(; grain::Bool = false)
    # --- Temperature-dependent heat capacities (nominal from sensitivity analysis) ---
    # Virgin DF: piecewise linear (3 segments) from HFM (low-T) + STA/DSC (high-T)
    df_cp_a1 = 4.133836600273531   # slope, T ≤ 323K (HFM)
    df_cp_b1 = -18.01630709338176  # intercept, T ≤ 323K
    df_cp_a3 = 9.136799235573225   # slope, T > 425K (STA/DSC)
    df_cp_b3 = -2139.3044552435705 # intercept, T > 425K
    T_HFM_MAX = 323.16
    T_STA_MIN = 425.02219679025956
    T_INTERP_WIDTH = T_STA_MIN - T_HFM_MAX
    df_cp = CallableProperty(
        T -> begin
            if T <= T_HFM_MAX
                df_cp_b1 + df_cp_a1 * T
            elseif T <= T_STA_MIN
                cp_low = df_cp_b1 + df_cp_a1 * T_HFM_MAX
                cp_high = df_cp_b3 + df_cp_a3 * T_STA_MIN
                cp_low + (cp_high - cp_low) * (T - T_HFM_MAX) / T_INTERP_WIDTH
            else
                df_cp_b3 + df_cp_a3 * T
            end
        end,
    )

    # Char cp (linear, from independent char STA measurement)
    char_cp_a = 1.8372509265710314
    char_cp_b = 312.4273785167445
    char_cp_func = CallableProperty(T -> char_cp_b + char_cp_a * T)

    # Intermediate cp: cumulative mass-loss interpolation between virgin and char
    # α = (1 - cumulative_solid_yield) / (1 - final_char_yield)
    # final_char_yield = 0.95 × 0.80 × 0.37 × 0.79 × 0.74
    final_char_yield = 0.95 * 0.80 * 0.37 * 0.79 * 0.74
    α_int1 = (1 - 0.95) / (1 - final_char_yield)                      # ≈ 0.060
    α_int2 = (1 - 0.95 * 0.80) / (1 - final_char_yield)              # ≈ 0.287
    α_int3 = (1 - 0.95 * 0.80 * 0.37) / (1 - final_char_yield)      # ≈ 0.860
    α_int4 = (1 - 0.95 * 0.80 * 0.37 * 0.79) / (1 - final_char_yield)  # ≈ 0.931
    df_int1_cp = CallableProperty(T -> (1 - α_int1) * df_cp(T) + α_int1 * char_cp_func(T))
    df_int2_cp = CallableProperty(T -> (1 - α_int2) * df_cp(T) + α_int2 * char_cp_func(T))
    df_int3_cp = CallableProperty(T -> (1 - α_int3) * df_cp(T) + α_int3 * char_cp_func(T))
    df_int4_cp = CallableProperty(T -> (1 - α_int4) * df_cp(T) + α_int4 * char_cp_func(T))

    # Moisture cp: Shomate equation (Chase, 1998)
    moisture_cp = CallableProperty(T -> begin
        t = T / 1000.0
        M = 0.01801528
        A = -203.6060
        B = 1523.290
        C = -3196.413
        D = 2474.455
        E = 3.855326
        (A + B * t + C * t^2 + D * t^3 + E / t^2) / M
    end)

    # Water vapor cp (NIST Shomate fit, matches sensitivity analysis)
    water_vapor_cp = CallableProperty(T -> 1716.7 + 0.4154 * T + 1.530e-4 * T^2)

    # Gas transfer and permeability (physically grounded values)
    # λ: superficial partial-pressure transfer of the condensed matrix
    # κ: intrinsic matrix permeability for Darcy flow
    λ_wood = 5.0e-7     # m²/s - virgin wood (ε~0.05, τ~5)
    λ_char = 1.0e-5     # m²/s - porous char (ε~0.7, τ~2)

    κ_virgin = 1.0e-15  # m² - tight virgin wood
    κ_char = 1.0e-12    # m² - open char pore network

    # Along the grain the transfer coefficient and permeability are `ratio`
    # times those across it
    along(v, ratio) = grain ? PerAxis(ratio * v, v, v) : v

    # --- Material definition ---
    # Thermodynamic properties (cp, h_rxn) use nominal values from sensitivity analysis
    material = Material(
        name = :DouglasFir,
        components = (
            SolidComponent(
                :DF,
                ρ = 530.0,
                c = df_cp,
                k = 0.145,
                ε = 0.81,
                α = 0.0,
                λ = along(λ_wood, 10.0),
                κ = along(κ_virgin, 1e3),
                ρ_intrinsic = 1500.0,  # kg/m³, wood cell-wall (skeletal) density
            ),
            SolidComponent(
                :DF_int1,
                ρ = 507.2,
                c = df_int1_cp,
                k = 0.292951,
                ε = 0.790965,
                α = 0.0,
                λ = along(λ_wood * 2.0, 10.0),
                κ = along(κ_virgin * 3.0, 1e3),
                ρ_intrinsic = 1578.0,  # kg/m³, toward char by progress 0.173
            ),
            SolidComponent(
                :DF_int2,
                ρ = 419.8,
                c = df_int2_cp,
                k = 0.329938,
                ε = 0.786207,
                α = 0.0,
                λ = along(λ_wood * 5.0, 10.0),
                κ = along(κ_virgin * 10.0, 1e3),
                ρ_intrinsic = 1597.0,  # kg/m³, toward char by progress 0.216
            ),
            SolidComponent(
                :DF_int3,
                ρ = 203.2,
                c = df_int3_cp,
                k = 0.644833,
                ε = 0.745694,
                α = 0.0,
                λ = along(λ_char * 0.3, 10.0),
                κ = along(κ_char * 0.01, 1e3),
                ρ_intrinsic = 1763.0,  # kg/m³, toward char by progress 0.585
            ),
            SolidComponent(
                :DF_int4,
                ρ = 176.6,
                c = df_int4_cp,
                k = 0.777700,
                ε = 0.728600,
                α = 0.0,
                λ = along(λ_char * 0.7, 10.0),
                κ = along(κ_char * 0.1, 1e3),
                ρ_intrinsic = 1833.0,  # kg/m³, toward char by progress 0.74
            ),
            SolidComponent(
                :Char,
                ρ = 150.0,
                c = char_cp_func,
                k = 1.0,
                ε = 0.70,
                α = 0.0,
                λ = along(λ_char, 10.0),
                κ = along(κ_char, 1e3),
                ρ_intrinsic = 1950.0,  # kg/m³, carbon skeletal density
            ),
            LiquidComponent(
                :MOISTURE,
                ρ = 1000.0,
                c = moisture_cp,
                k = 0.6,
                ε = 0.81,
                α = 0.0,
                κ = 0.0,
            ),
            GaseousComponent(:DF_gas1, M = 0.060, c = 1400.0, k = 0.020),
            GaseousComponent(:DF_gas2, M = 0.070, c = 1400.0, k = 0.020),
            GaseousComponent(:DF_gas3, M = 0.110, c = 1300.0, k = 0.018),
            GaseousComponent(:DF_gas4, M = 0.070, c = 1500.0, k = 0.020),
            GaseousComponent(:DF_gas5, M = 0.050, c = 1600.0, k = 0.025),
            GaseousComponent(:WATER_VAPOR, M = 0.018, c = water_vapor_cp, k = 0.025),
            GaseousComponent(:AIR; M = 0.02897, c = 1006.0, k = 0.026),
        ),
        reactions = (
            # Heats of reaction: nominal values from sensitivity analysis calibration
            Reaction(
                :pyrolysis_step1,
                1 => (2, 8),
                A = 74816.95,
                E = 71.59e3,
                h = -19200.66288032251,
                n = 1.0,
                yields = (0.95, 0.05),
            ),
            Reaction(
                :pyrolysis_step2,
                2 => (3, 9),
                A = 23550492839.0,
                E = 140.9e3,
                h = -5263.201466602739,
                n = 1.0,
                yields = (0.80, 0.20),
            ),
            Reaction(
                :pyrolysis_step3,
                3 => (4, 10),
                A = 7.744618e12,
                E = 181.0e3,
                h = 264424.79037373835,
                n = 1.0,
                yields = (0.37, 0.63),
            ),
            Reaction(
                :pyrolysis_step4,
                4 => (5, 11),
                A = 103276.14,
                E = 98.94e3,
                h = -217151.69043762444,
                n = 1.0,
                yields = (0.79, 0.21),
            ),
            Reaction(
                :pyrolysis_step5,
                5 => (6, 12),
                A = 6.397348,
                E = 56.01e3,
                h = -326.40885469229025,
                n = 1.0,
                yields = (0.74, 0.26),
            ),
        ),
        # The bound water and its vapour: a two-way phase change toward the
        # CAST spruce isotherm; the wood and its intermediates sorb, the char
        # does not
        phase_changes = (
            PhaseChange(
                :moisture,
                :MOISTURE => :WATER_VAPOR;
                activity = CAST_SPRUCE,
                sorbents = (:DF, :DF_int1, :DF_int2, :DF_int3, :DF_int4),
            ),
        ),
        mixing = MaterialMixing(
            k = MixingSpec(WEIGHTED, 0.5),
            λ = MixingSpec(WEIGHTED, 0.5),
            κ = MixingSpec(WEIGHTED, 0.5),
        ),
    )
    return material
end

"""
    douglas_fir_line(n_cells; t_end = 600.0, output_times = collect(range(0.0, t_end, length = 3601)))

The 12 mm line of `n_cells` equal cells at 50 kW/m²: the top heated, convective
and re-radiating, open to the ambient air through an explicit film; the back
adiabatic and impermeable; the wood at 6 % moisture on a dry basis, its pore
vapour in equilibrium with the bound water and the rest of 101325 Pa air.
"""
douglas_fir_line(
    n_cells::Int;
    t_end::Float64 = 600.0,
    output_times::Vector{Float64} = collect(range(0.0, t_end, length = 3601)),
) = _douglas_fir_problem(
    uniform_mesh(DOUGLAS_FIR_THICKNESS, n_cells),
    douglas_fir_material();
    sides = :none,
    t_end,
    output_times,
)

"""
    douglas_fir_section(nx, ny; sides = :open, grain = false, fixed = true, t_end = 60.0, output_times = collect(0.0:1.0:t_end))

The line's deck on a planar section 5 cm wide (the first coordinate) and
12 mm deep (the second) of `nx × ny` equal cells, its top and bottom as the
line's. The section's mesh is fixed; `fixed = false` builds it to move with the
solid (`use_ale = true`), its bottom pinned and its columns the lines of nodes
through its depth. `sides = :open`: both sides convective and re-radiating at 300 K and
open to the line's ambient air through the film the heat–mass transfer
analogy gives; `:sealed`: both adiabatic and impermeable. `grain = true`: the
wood of [`douglas_fir_material`](@ref) with its grain along the section's
width, the second material axis through its depth
(`grain_along(1; radial = 2)`).
"""
function douglas_fir_section(
    nx::Int,
    ny::Int;
    sides::Symbol = :open,
    grain::Bool = false,
    fixed::Bool = true,
    t_end::Float64 = 60.0,
    output_times::Vector{Float64} = collect(0.0:1.0:t_end),
)
    sides in (:open, :sealed) ||
        throw(ArgumentError("the section's sides are :open or :sealed, not :$sides"))
    mesh = box_mesh(
        collect(range(0.0, DOUGLAS_FIR_WIDTH; length = nx + 1)),
        collect(range(0.0, DOUGLAS_FIR_THICKNESS; length = ny + 1));
        fixed,
    )
    return _douglas_fir_problem(
        mesh,
        douglas_fir_material(; grain);
        sides,
        t_end,
        output_times,
        orientation = grain ? grain_along(1; radial = 2) : nothing,
    )
end

# The deck on `mesh`: the line's top and bottom, and on a section its sides
# (`:open` or `:sealed`; `:none` on the line)
function _douglas_fir_problem(
    mesh,
    material;
    sides,
    t_end,
    output_times,
    orientation = nothing,
)
    T_ambient = 300.0
    q_external = 50e3
    h_conv = 10.0
    moisture_content_db = 0.06
    # Bound water holds its own volume: ξ_DF/ρ_DF + ξ_w/1000 = 1 with ξ_w = MC ξ_DF
    ρ_DF_oven_dry = 530.0  # oven-dry mass over oven-dry volume
    ρ_DF_initial = ρ_DF_oven_dry / (1 + moisture_content_db * ρ_DF_oven_dry / 1000.0)
    ρ_moisture_initial = moisture_content_db * ρ_DF_initial

    # The pore gas at the start: the vapour in equilibrium with the moisture,
    # the air at the rest of 101325 Pa
    ξ_condensed_initial = (
        ρ_DF_initial,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        ρ_moisture_initial,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    p_vapour_initial = equilibrium_vapour_pressure(material, ξ_condensed_initial, T_ambient)
    ξ_vapour_initial =
        equilibrium_vapour_concentration(material, ξ_condensed_initial, T_ambient)
    ξ_air_initial = background_gas_concentration(
        material,
        :AIR,
        ξ_condensed_initial,
        T_ambient;
        P = 101325.0 - p_vapour_initial,
    )
    # The ambient humidity that leaves the conditioned sample at rest
    x_vapour_ambient = p_vapour_initial / 101325.0

    # The ambient air the top, and the open sides, exchange gas with
    reservoir = GasReservoir(
        P = 101325.0,
        T = 300.0,
        mole_fractions = (AIR = 1.0 - x_vapour_ambient, WATER_VAPOR = x_vapour_ambient),
    )
    thermal = (
        top = RadiativeFluxBC(q_external) +
              RadiativeBC(T_inf = 300) +
              ConvectiveBC(h = h_conv, T_inf = 300),
        bottom = AdiabaticBC(),
    )
    mass = (
        top = AmbientGasBC(
            reservoir;
            film = MassTransferFilm(0.05*101325.0*0.02897/(8.31446261815324*(300.0))),
        ),
        bottom = ImpermeableBC(),
    )
    if sides === :none
        bc_set = BoundaryConditionSet(; thermal, mass)
    else
        side_thermal, side_mass =
            sides === :open ?
            (
                RadiativeBC(T_inf = 300) + ConvectiveBC(h = h_conv, T_inf = 300),
                AmbientGasBC(reservoir),
            ) : (AdiabaticBC(), ImpermeableBC())
        bc_set = BoundaryConditionSet(
            thermal = merge(thermal, (left = side_thermal, right = side_thermal)),
            mass = merge(mass, (left = side_mass, right = side_mass)),
        )
    end

    T_initial_func = z -> T_ambient
    ξ_initial_funcs = [
        z -> ρ_DF_initial,
        z -> 0.0,
        z -> 0.0,
        z -> 0.0,
        z -> 0.0,
        z -> 0.0,
        z -> ρ_moisture_initial,
        z -> 0.0,
        z -> 0.0,
        z -> 0.0,
        z -> 0.0,
        z -> 0.0,
        z -> ξ_vapour_initial,
        z -> ξ_air_initial,
    ]

    return PyrolysisProblem(
        mesh = mesh,
        material = material,
        bc_set = bc_set,
        T_initial = T_initial_func,
        ξ_initial = ξ_initial_funcs,
        tspan = (0.0, t_end),
        dt_initial = 1e-3,
        output_times = output_times,
        orientation = orientation,
    )
end
