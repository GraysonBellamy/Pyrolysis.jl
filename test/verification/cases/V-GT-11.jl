# =============================================================================
# V-GT-11 — Steady Darcy flow of a uniformly produced gas through a cylinder
# =============================================================================
#
# The gas and the solid of V-GT-10 (one ideal gas of constant viscosity,
# produced uniformly at S [kg/(m³·s)] in the pores of an inert solid at 300 K,
# leaving by Darcy flow alone) in the cylinder r ≤ R, 0 ≤ z ≤ H, R = H = 0.01 m,
# its grain along the axis: the permeability is ρκ₀ along z and κ₀ = 1e-12 m²
# across it. With u = p² and K_a = κ_a M/(2 μ R T),
#
#     −K_r (u_rr + u_r/r) − K_z u_zz = S,
#
# the side at p₀ = 1e5 Pa and the bottom sealed. The open sides meet reservoirs
# at the solid's temperature in direct contact (no film).
#
#     member   ρ = κ_z/κ_r   top      exact pressure
#     a        1000          sealed   u = p₀² + S (R² − r²)/(4 K_r)
#     b        1             at p₀    the Bessel series below
#     c        10            at p₀    the same
#
#     u = p₀² + S (R² − r²)/(4 K_r) − Σ_m A_m J₀(β_m r/R) cosh(γ_m z)/cosh(γ_m H),
#
# β_m the zeros of J₀, γ_m = (β_m/R) √(K_r/K_z), A_m = 2 S R²/(K_r β_m³ J₁(β_m))
# (`DarcyCylinder`, exact/darcy_series.jl). S puts the peak, at the axis and
# the sealed bottom, at 1.001 p₀, 100 Pa above p₀. In a nothing flows along z,
# so the axial permeability, a thousand times the radial, must not enter. In c
# a layer 2H/(π √ρ) = 0.2 R thick lies along the open side.
#
# The answer is the steady state of the discretization, found by Newton's
# iteration on the gas mass rows (`discrete_steady_gas`), on n × n uniform
# rectangles of the meridian section revolved over the full turn, fixed, the
# first column on the axis. Compared: the cell pressures with p = √u at the
# centroids of the section, L² (weighted by the cells' volumes of revolution)
# and L∞ [Pa], and the gas leaving through the side and the top with the exact
# outflows over the full turn (relative errors). On every mesh the outflows sum
# to the source, S π R² H, to 1e-9, no cell lies below p₀ by more than 1e-8 of
# the rise, and the faces on the axis carry no flux at all. The expected order
# is 2 in both norms, held on 16 → 32 and 32 → 64 in a and b and on 32 → 64 in
# c, whose coarser pairs do not resolve its layer. All of a's gas leaves through
# the side, exactly to round-off; the outflows of b and c converge at a rate
# between 1.6 and 2.1 on the same pairs, held below 2 by the corner where the
# open side meets the open top, about which u has an r² log r term.
#
# On 16 cells a side, b is also integrated in time, from p₀ to 0.2 s (20 times
# the pressure's diffusion time): its final pressures are held to the Newton
# iteration's within 1e-8 of the rise, its outflows per unit area, as
# get_boundary_exchange reports them, within 1e-8, and the mass ledger of the
# gas closes to 1e-6 of the gas produced in the enthalpy form.
#
# The material, the solve and the quantities compared are those of V-GT-10.jl
# (`_vgt10_problem`, `_vgt10_case`).

# One member: the axial permeability `ratio` times the radial, the top open or
# sealed, the peak pressure a thousandth above p₀.
function _vgt11_cylinder(; ratio, open_top)
    (; p_0, κ_0) = _vgt10_medium()
    R = H = 0.01
    rise = 1e-3
    K_r, K_z = _vgt10_K(κ_0), _vgt10_K(ratio * κ_0)
    peak = ((1 + rise) * p_0)^2 - p_0^2
    if open_top
        unit = DarcyCylinder(; S = 1.0, K_r, K_z, R, H, u_0 = p_0^2)
        S = peak / (darcy_cylinder_u(unit, 0.0, 0.0) - p_0^2)
        s = DarcyCylinder(; S, K_r, K_z, R, H, u_0 = p_0^2)
        q = darcy_cylinder_outflow(s)
        u = x -> darcy_cylinder_u(s, x[1], x[2])
        outflow, total = (right = q.side, top = q.top), q.total
    else
        S = 4 * K_r * peak / R^2
        u = x -> darcy_radial_u(x[1]; S, K_r, R, u_0 = p_0^2)
        total = S * π * R^2 * H
        outflow = (right = total,)
    end
    build(n) = _vgt10_problem(
        box_mesh(
            collect(range(0.0, R; length = n + 1)),
            collect(range(0.0, H; length = n + 1));
            coordinates = Cylindrical(),
            fixed = true,
        ),
        ratio,
        grain_along(2; radial = 1);
        open = map(_ -> p_0, outflow),
        tags = (:right, :bottom, :top),
    )
    return (; build, S, u, outflow, total, rise = rise * p_0)
end

_vgt11_member(label, title; kwargs...) = _vgt10_case(;
    id = "V-GT-11$(label)",
    title,
    tags = [
        :gas_transport,
        :darcy,
        :two_dimensional,
        :axisymmetric,
        :per_axis,
        :orientation,
        :steady,
    ],
    resolution = "cells a side (the meridian section is n × n)",
    abscissa = "r",
    kwargs...,
)

const _VGT11_SERIES_REFERENCE = "separation of variables: the radial parabola less a Fourier–Bessel remainder in J₀ (exact/darcy_series.jl, self-tested)"

push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt11_member(
        "a",
        "steady Darcy flow through a cylinder with sealed ends, κ_z/κ_r = 1000";
        references = [
            "the radial parabola of p² under a uniform source (closed form, exact/darcy_series.jl, self-tested)",
        ],
        _vgt11_cylinder(ratio = 1000.0, open_top = false)...,
        outflow_tol = tag -> (
            1e-9,
            "criterion; the side carries all of the source, observed at most 5.2e-12 (n = 8 to 64)",
        ),
        observed = (L2 = 0.09766, Linf = 0.09770),
        ci_n = 16,
        # warm CI rung and QoIs 0.3 and 0.4 s (temperature, enthalpy form), the spot check
        # 0.05 s more
        budget_s = 1.0,
        convergence = [16, 32],
        ladder = [8, 16, 32, 64],
        note = "The axial permeability, a thousand times the radial, does not enter the " *
               "exact field. The outflow's error is round-off and has no order.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt11_member(
        "b",
        "steady Darcy flow through a cylinder with an open top, isotropic";
        references = [_VGT11_SERIES_REFERENCE],
        _vgt11_cylinder(ratio = 1.0, open_top = true)...,
        outflow_tol = _vgt10_observed_split(16; right = 1.739e-4, top = 3.715e-4),
        observed = (L2 = 0.1349, Linf = 0.2315),
        integrated = 16^2,
        solve_kwargs = _VGT10_TIGHT,
        ci_n = 16,
        # warm CI rung and QoIs, the solve in time among them, 1.2 and 1.5 s
        # (temperature, enthalpy form); with the spot check 1.6 and 1.8 s
        budget_s = 3.0,
        convergence = [16, 32],
        ladder = [8, 16, 32, 64],
        note = "The mesh of 16 cells a side is also integrated in time (its row of the " *
               "table times both solves): at 0.2 s its pressures lie within 7.3e-13 of " *
               "the rise of the Newton iteration's, its outflows within 1.6e-12, and " *
               "the mass ledger of the gas closes to 6.3e-10 and 1.4e-8 of the gas " *
               "produced (temperature, enthalpy form).",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt11_member(
        "c",
        "steady Darcy flow through a cylinder with an open top, κ_z/κ_r = 10";
        references = [_VGT11_SERIES_REFERENCE],
        _vgt11_cylinder(ratio = 10.0, open_top = true)...,
        outflow_tol = _vgt10_observed_split(32; right = 5.042e-3, top = 2.241e-3),
        observed = (L2 = 0.07525, Linf = 0.1923),
        ci_n = 32,
        # warm CI rung and QoIs 0.3 and 0.2 s; with the spot check 0.8 and 0.5 s
        # (temperature, enthalpy form)
        budget_s = 1.0,
        convergence = [32, 64],
        ladder = [8, 16, 32, 64],
        note = "The largest pressure error sits beside the open side, in the first cells of the layer.",
    ),
)
