# The vapour-pressure limit of a reaction: its clamp, its factor, its resolution
# against the material's components and its effect on the reaction kernel's sources.

using Test
using ForwardDiff
using Pyrolysis
using Pyrolysis.Materials: R_GAS
using Pyrolysis.Physics:
    vapour_pressure_factor,
    vapour_pressure_limit_factor,
    evaluate_reactions!,
    apply_vapour_limits!
using Pyrolysis.States: derive!
using Pyrolysis.Kernels: ReactionKernel, Contributions, contribute!, reset!, _references
using Pyrolysis.Integration: setup

# The clamp in 256-bit arithmetic, with s(x) = x + s(−x) above zero.
function _clamp_reference(u, w)
    return setprecision(BigFloat, 256) do
        U, W = BigFloat(u), BigFloat(w)
        s(x) = x > 0 ? x + W * log1p(exp(-x / W)) : W * log1p(exp(x / W))
        Float64((s(U) - s(U - 1)) / (s(one(W)) - s(zero(W))))
    end
end

@testset "vapour-pressure factor: a smooth clamp to [0, 1]" begin
    for w in (0.005, 0.02, 0.1)
        # No vapour: exactly one.
        @test vapour_pressure_factor(1.0, w) == 1.0
        # At the equilibrium pressure: w log 2/(1 - w log 2) to within exp(-1/w).
        @test vapour_pressure_factor(0.0, w) ≈ w * log(2) / (1 - w * log(2)) rtol = 1e-3
        @test vapour_pressure_factor(0.0, w) < 0.08
        # Above it, falling as exp(u/w).
        @test vapour_pressure_factor(-0.5, w) < 10 * w * exp(-0.5 / w)
        # Between the corners, u over the normalization.
        @test vapour_pressure_factor(0.5, w) ≈ 0.5 / (1 - w * log(2)) rtol = 2exp(-0.5 / w)
        # Increasing, bounded, smooth and finite for every real u.
        us = range(-2.0, 1.0; length = 301)
        fs = vapour_pressure_factor.(us, w)
        @test all(diff(fs) .>= 0)
        @test all(0 .<= fs .<= 1)
        for u in (-1e6, -50.0, -1.0, 0.0, 0.3, 1.0, 1.5, 1e6)
            @test isfinite(vapour_pressure_factor(u, w))
            @test isfinite(ForwardDiff.derivative(x -> vapour_pressure_factor(x, w), u))
        end
        # A trial state with negative vapour (u > 1) stays below 1/(1 - w log 2).
        @test vapour_pressure_factor(1e6, w) <= 1 / (1 - w * log(2)) + 1e-12
        # The clamp in 256-bit arithmetic, on both sides of u = 1 and past 2^53.
        for u in
            (-1.5, -0.2, 0.0, 0.3, 0.9, 1.0, 1 + 1e-9, 1.01, 1.5, 3.0, 1e3, 9.04e15, 1e17)
            @test vapour_pressure_factor(u, w) ≈ _clamp_reference(u, w) rtol = 1e-13
        end
        # Nondecreasing up to u = 1e17, where it holds 1/(1 - w log 2) to within exp(-1/w).
        far = sort(
            vcat(range(-50.0, 50.0; length = 20001), exp10.(range(0, 17; length = 2001))),
        )
        @test all(diff(vapour_pressure_factor.(far, w)) .>= 0)
        @test vapour_pressure_factor(1e17, w) ≈ 1 / (1 - w * log(2)) rtol =
            exp(-1 / w) + 1e-14
    end
end

# A hydrate giving off steam in a pore space of nitrogen.
function _hydrate_material(; limit = nothing)
    hydrate = SolidComponent(
        :hydrate,
        ρ = 500.0,
        ρ_intrinsic = 2300.0,
        λ = 1e-7,
        c = 1000.0,
        k = 0.3,
    )
    dry =
        SolidComponent(:dry, ρ = 425.0, ρ_intrinsic = 2600.0, λ = 1e-7, c = 800.0, k = 0.1)
    steam = GaseousComponent(:steam, M = 0.018, c = 2000.0, k = 0.025)
    n2 = GaseousComponent(:n2, M = 0.028, c = 1040.0, k = 0.026)
    rxn =
        limit === nothing ?
        Reaction(
            :dehydrate,
            :hydrate => (:dry, :steam);
            A = 6.17e9,
            E = 9.08e4,
            h = 5.7e5,
            yields = (0.85, 0.15),
        ) :
        Reaction(
            :dehydrate,
            :hydrate => (:dry, :steam);
            A = 6.17e9,
            E = 9.08e4,
            h = 5.7e5,
            yields = (0.85, 0.15),
            limit,
        )
    return Material(
        name = :hydrate,
        components = (hydrate, dry, steam, n2),
        reactions = (rxn,),
    )
end

_resolved(limit) = only(_hydrate_material(; limit).reactions).limit

const _LIMIT = VapourPressureLimit(:steam; a = 29.6212, b = 6738.4)

@testset "vapour-pressure limit: construction and resolution" begin
    lim = _resolved(_LIMIT)
    @test lim isa VapourPressureLimit{Int}
    @test lim.gas == 3
    @test lim.molar_mass == 0.018
    @test (lim.a, lim.b, lim.width) == (29.6212, 6738.4, 0.02)
    # By index, the same.
    @test _resolved(VapourPressureLimit(3; a = 29.6212, b = 6738.4)) == lim
    # No limit: nothing.
    @test only(_hydrate_material().reactions).limit === nothing
    # The pinned curve reaches 1 atm at 99.2 °C.
    @test exp(lim.a - lim.b / (99.2 + 273.15)) ≈ 101325 rtol = 2e-3
    # Refusals.
    @test_throws ArgumentError VapourPressureLimit(:steam; a = 29.6, b = -1.0)
    @test_throws ArgumentError VapourPressureLimit(:steam; a = Inf, b = 6738.4)
    @test_throws ArgumentError VapourPressureLimit(
        :steam;
        a = 29.6,
        b = 6738.4,
        width = 0.0,
    )
    @test_throws ArgumentError VapourPressureLimit(
        :steam;
        a = 29.6,
        b = 6738.4,
        width = 0.2,
    )
    @test VapourPressureLimit(:steam; a = 29.6, b = 6738.4, width = 0.1).width == 0.1
    @test_throws ArgumentError _hydrate_material(
        limit = VapourPressureLimit(:water; a = 29.6, b = 6738.4),
    )
    @test_throws ArgumentError _hydrate_material(
        limit = VapourPressureLimit(:dry; a = 29.6, b = 6738.4),
    )
    # A gas the reaction does not produce, whether absent from its products or at zero yield.
    @test_throws ArgumentError _hydrate_material(
        limit = VapourPressureLimit(:n2; a = 29.6, b = 6738.4),
    )
    m = _hydrate_material()
    zero_yield = Reaction(
        :dehydrate,
        :hydrate => (:dry, :steam, :n2);
        A = 6.17e9,
        E = 9.08e4,
        h = 5.7e5,
        yields = (0.85, 0.15, 0.0),
        limit = VapourPressureLimit(:n2; a = 29.6, b = 6738.4),
    )
    @test_throws ArgumentError Material(
        name = :x,
        components = m.components,
        reactions = (zero_yield,),
    )
    # A name must pick out one component, even where only the limit's gas is named.
    twin = (
        m.components[1],
        m.components[2],
        m.components[3],
        GaseousComponent(:steam, M = 0.028, c = 1040.0, k = 0.026),
    )
    by_index(limit) = (
        Reaction(
            :dehydrate,
            1 => (2, 3);
            A = 6.17e9,
            E = 9.08e4,
            h = 5.7e5,
            yields = (0.85, 0.15),
            limit,
        ),
    )
    @test_throws ArgumentError Material(
        name = :x,
        components = twin,
        reactions = by_index(VapourPressureLimit(:steam; a = 29.6, b = 6738.4)),
    )
    @test Material(
        name = :x,
        components = twin,
        reactions = by_index(VapourPressureLimit(3; a = 29.6, b = 6738.4)),
    ) isa Material
end

@testset "vapour-pressure limit: an unresolved limit is refused" begin
    unresolved = VapourPressureLimit(3; a = 29.6212, b = 6738.4)
    @test !(unresolved isa VapourPressureLimit{Int})
    @test isnan(unresolved.molar_mass)
    @test_throws MethodError vapour_pressure_limit_factor(
        unresolved,
        (0.0, 0.0, 0.01, 0.0),
        380.0,
        0.5,
    )
    m = _hydrate_material()
    rxn = Reaction(
        :dehydrate,
        1 => (2, 3);
        A = 6.17e9,
        E = 9.08e4,
        h = 5.7e5,
        yields = (0.85, 0.15),
        limit = unresolved,
    )
    @test_throws ArgumentError Pyrolysis.Materials._construct_material(
        m.name,
        m.components,
        (rxn,),
        m.mixing,
        m.lateral_shrinkage_law,
        m.depletion_limiter,
        m.gas_viscosity,
        m.gas_transport,
        m.phase_changes,
    )
end

# The reaction kernel's sources in a cell of steam at partial pressure p, at T.
function _kernel_sources(material, T, p)
    problem(ξ_steam) = PyrolysisProblem(
        mesh = uniform_mesh(0.002, 2),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(0.0), bottom = AdiabaticBC()),
        ),
        T_initial = z -> T,
        ξ_initial = [z -> 500.0, z -> 0.0, z -> ξ_steam, z -> 0.0],
        tspan = (0.0, 1.0),
    )
    # The pore fraction does not depend on the gas: read it, then seed the steam.
    cp = setup(problem(1e-6))
    derive!(cp.ws.derived, cp.u0, cp.def.layout, cp.def.setup)
    φ = cp.ws.derived.φ[1]
    cp = setup(problem(p * φ * 0.018 / (R_GAS * T)))
    ds = cp.ws.derived
    derive!(ds, cp.u0, cp.def.layout, cp.def.setup)
    kernel = only(k for k in cp.def.kernels if k isa ReactionKernel)
    c = Contributions{Float64}(4, 1, 2, 3, 3)
    reset!(c)
    contribute!(c, kernel, ds, cp.def.setup.topology, material, 0.0)
    ξ = ntuple(j -> ds.ξ[j, 1], 4)
    return (
        S = c.S_mass[1, 1],
        E = c.S_energy[1],
        V = ds.V_eval[1],
        ξ,
        T = ds.T_trial[1],
        φ = ds.φ[1],
        p = ds.ξ[3, 1] * R_GAS * ds.T_trial[1] / (ds.φ[1] * 0.018),
    )
end

@testset "vapour-pressure limit: the reaction kernel" begin
    limited = _hydrate_material(limit = _LIMIT)
    free = _hydrate_material()
    p_eq(T) = exp(_LIMIT.a - _LIMIT.b / T)
    for T in (360.0, 373.15, 390.0)
        # Without steam the limited rate equals the free one, bit for bit.
        a, b = _kernel_sources(limited, T, 0.0), _kernel_sources(free, T, 0.0)
        @test a.S == b.S
        @test a.E == b.E
        @test a.S < 0
        # At half the equilibrium pressure, about half the free rate.
        a, b = _kernel_sources(limited, T, 0.5p_eq(T)), _kernel_sources(free, T, 0.5p_eq(T))
        @test a.p ≈ 0.5p_eq(T) rtol = 1e-9
        @test a.S / b.S ≈ vapour_pressure_factor(0.5, 0.02) rtol = 1e-9
        @test a.S / b.S ≈ 0.5 rtol = 0.02
        # The factor the kernel applies is the limit's at the cell state.
        rates, heats = zeros(1), zeros(1)
        evaluate_reactions!(rates, heats, b.ξ, b.T, free)
        @test a.S ≈
              -rates[1] *
              a.V *
              vapour_pressure_limit_factor(only(limited.reactions).limit, a.ξ, a.T, a.φ) rtol =
            1e-12
        # At and above the equilibrium pressure the step all but stops.
        a, b = _kernel_sources(limited, T, p_eq(T)), _kernel_sources(free, T, p_eq(T))
        @test 0 <= a.S / b.S < 0.02
        a, b = _kernel_sources(limited, T, 1.2p_eq(T)), _kernel_sources(free, T, 1.2p_eq(T))
        @test 0 <= a.S / b.S < 1e-4
    end
    # This curve crosses the saturation curve of water at 97.2 °C. Below the
    # crossing, steam at the saturation pressure of free water is above p_eq, so
    # beside liquid water the limited step does not run; above it, it does.
    for T in (350.0, 360.0, 368.0)
        p_water = WATER_SATURATION(T)
        @test p_water > p_eq(T)
        a, b = _kernel_sources(limited, T, p_water), _kernel_sources(free, T, p_water)
        @test a.S / b.S < 0.02
    end
    @test WATER_SATURATION(372.0) < p_eq(372.0)
end

# The accommodation-function form: (p_ref/max(p, p_floor))^m · f(1 − (p/p_eq)^n).
@testset "vapour-pressure limit: pressure and equilibrium orders" begin
    lim0 = VapourPressureLimit(:steam; a = 29.6212, b = 6738.4)
    @test (lim0.pressure_order, lim0.equilibrium_order) == (0.0, 1.0)
    @test isnan(lim0.p_floor)
    @test_throws ArgumentError VapourPressureLimit(
        :steam;
        a = 29.6,
        b = 6738.4,
        pressure_order = -0.1,
        p_floor = 200.0,
    )
    @test_throws ArgumentError VapourPressureLimit(
        :steam;
        a = 29.6,
        b = 6738.4,
        equilibrium_order = 0.0,
        p_floor = 200.0,
    )
    @test_throws ArgumentError VapourPressureLimit(
        :steam;
        a = 29.6,
        b = 6738.4,
        p_floor = 0.0,
    )
    @test_throws ArgumentError VapourPressureLimit(
        :steam;
        a = 29.6,
        b = 6738.4,
        p_floor = Inf,
    )
    # A floor is needed with a pressure order, and only then: at m = 0 it has no effect.
    @test_throws ArgumentError VapourPressureLimit(
        :steam;
        a = 29.6,
        b = 6738.4,
        pressure_order = 0.5,
    )
    for n0 in (0.46, 1.77)
        bare = _resolved(
            VapourPressureLimit(:steam; a = 29.6212, b = 6738.4, equilibrium_order = n0),
        )
        @test isnan(bare.p_floor)
        floored = _resolved(
            VapourPressureLimit(
                :steam;
                a = 29.6212,
                b = 6738.4,
                equilibrium_order = n0,
                p_floor = 200.0,
            ),
        )
        T0, φ0 = 370.0, 0.8
        for p in (-10.0, 0.0, 1e-3, 50.0, 199.0, 1e3, exp(29.6212 - 6738.4 / T0), 2e5)
            ξ = (0.0, 0.0, p * φ0 * 0.018 / (R_GAS * T0), 0.0)
            @test vapour_pressure_limit_factor(bare, ξ, T0, φ0) ===
                  vapour_pressure_limit_factor(floored, ξ, T0, φ0)
        end
    end
    m, n, pf = 2.99, 1.77, 180.0
    lim = _resolved(
        VapourPressureLimit(
            :steam;
            a = 29.6212,
            b = 6738.4,
            pressure_order = m,
            equilibrium_order = n,
            p_floor = pf,
        ),
    )
    @test (lim.pressure_order, lim.equilibrium_order, lim.p_floor) == (m, n, pf)
    T = 380.0
    p_eq = exp(lim.a - lim.b / T)
    φ = 0.8
    ξ_of(p) = (0.0, 0.0, p * φ * 0.018 / (R_GAS * T), 0.0)
    F(p) = vapour_pressure_limit_factor(lim, ξ_of(p), T, φ)
    for p in (1e3, 1e4, 0.5p_eq, 1.5p_eq)
        @test F(p) ≈ (101325 / p)^m * vapour_pressure_factor(1 - (p / p_eq)^n, 0.02) rtol =
            1e-10
    end
    # Below the floor only the pressure factor is held, at (p_ref/p_floor)^m, its
    # value at p = 0; the bracket stays on p.
    @test F(0.0) ≈ (101325 / pf)^m rtol = 1e-14
    for p in (1e-3, 1.0, 50.0, 179.0)
        @test F(p) ≈ (101325 / pf)^m * vapour_pressure_factor(1 - (p / p_eq)^n, 0.02) rtol =
            1e-12
    end
    # Falls with p (retardation), strictly where the bracket resolves it.
    @test all(diff(F.(vcat(0.0, exp10.(range(-6, log10(1.1p_eq); length = 200))))) .<= 0)
    @test all(diff(F.(range(500.0, 1.1p_eq; length = 50))) .< 0)
    # Differentiable on both sides of the floor, where its slope jumps.
    g(x) = vapour_pressure_limit_factor(lim, (0.0, 0.0, x, 0.0), T, φ)
    for p in (0.0, 1.0, 0.999pf, 1.001pf, 1e4)
        @test isfinite(ForwardDiff.derivative(g, ξ_of(p)[3]))
    end
    # In the kernel: the limited source over the free one is the factor at the cell state.
    limited = _hydrate_material(
        limit = VapourPressureLimit(
            :steam;
            a = 29.6212,
            b = 6738.4,
            pressure_order = m,
            equilibrium_order = n,
            p_floor = pf,
        ),
    )
    free = _hydrate_material()
    a, b = _kernel_sources(limited, T, 0.3p_eq), _kernel_sources(free, T, 0.3p_eq)
    @test a.S / b.S ≈
          vapour_pressure_limit_factor(only(limited.reactions).limit, a.ξ, a.T, a.φ) rtol =
        1e-10
end

@testset "vapour-pressure limit: continuous in its orders" begin
    a, b, pf, φ, ε = 29.6212, 6738.4, 200.0, 0.7, 1e-12
    plain = _resolved(VapourPressureLimit(:steam; a, b))
    orders(m, n) = _resolved(
        VapourPressureLimit(
            :steam;
            a,
            b,
            pressure_order = m,
            equilibrium_order = n,
            p_floor = pf,
        ),
    )
    near = (orders(ε, 1.0), orders(0.0, 1 + ε), orders(0.0, 1 - ε), orders(ε, 1 - ε))
    for T in (300.0, 330.0, 360.0, 380.0)
        p_eq = exp(a - b / T)
        for p in (-1.0, 0.0, 1e-6, 1.0, 100.0, 0.5p_eq, p_eq, 2p_eq)
            ξ = (0.0, 0.0, p * φ * 0.018 / (R_GAS * T), 0.0)
            f = vapour_pressure_limit_factor(plain, ξ, T, φ)
            # The default orders, given with a floor, are the plain limit bit for bit.
            @test vapour_pressure_limit_factor(orders(0.0, 1.0), ξ, T, φ) === f
            for lim in near
                @test vapour_pressure_limit_factor(lim, ξ, T, φ) ≈ f rtol = 1e-9
            end
        end
    end
end

@testset "vapour-pressure limit: the plain limit is f(1 - p/p_eq)" begin
    lim = _resolved(
        VapourPressureLimit(
            :steam;
            a = 29.6212,
            b = 6738.4,
            pressure_order = 0,
            equilibrium_order = 1,
        ),
    )
    @test lim == _resolved(_LIMIT)
    φ, w = 0.6, 0.02
    worst = 0.0
    for T in range(300.0, 600.0; length = 31), s in range(-1.0, 3.0; length = 401)
        p_eq = exp(lim.a - lim.b / T)
        ξ = (0.0, 0.0, s * p_eq * φ * 0.018 / (R_GAS * T), 0.0)
        p = ξ[3] * R_GAS * T / (φ * 0.018)
        f = vapour_pressure_limit_factor(lim, ξ, T, φ)
        plain = vapour_pressure_factor(1 - p / p_eq, w)
        plain > 1e-300 && (worst = max(worst, abs(f - plain) / plain))
    end
    # To round-off, on both sides of p_eq and below zero.
    @test worst < 1e-12
    # Without vapour, exactly one.
    @test vapour_pressure_limit_factor(lim, (0.0, 0.0, 0.0, 0.0), 380.0, φ) === 1.0
end

@testset "vapour-pressure limit: finite values and derivatives at edge states" begin
    sets = (
        plain = (a = 29.07, b = 6539.0),
        fractional_orders = (
            a = 29.07,
            b = 6539.0,
            pressure_order = 0.49,
            equilibrium_order = 0.46,
            p_floor = 180.0,
        ),
        steep_order = (
            a = 27.78,
            b = 6940.0,
            pressure_order = 2.99,
            equilibrium_order = 1.77,
            p_floor = 3190.0,
        ),
        carbonate = (
            a = log(101325) + 20400 / 1170,
            b = 20400.0,
            pressure_order = 2.02,
            equilibrium_order = 8.69,
            p_floor = 200.0,
        ),
        steeper = (
            a = log(101325) + 30000 / 1170,
            b = 30000.0,
            pressure_order = 2.02,
            equilibrium_order = 8.69,
            p_floor = 200.0,
        ),
        unphysical_slope = (a = log(101325) + 1e5 / 1000, b = 1e5),
        unphysical_slope_orders = (
            a = log(101325) + 1e5 / 1000,
            b = 1e5,
            pressure_order = 1.0,
            equilibrium_order = 2.0,
            p_floor = 200.0,
        ),
    )
    @testset "$name" for (name, kw) in pairs(sets)
        lim = _resolved(VapourPressureLimit(:steam; kw...))
        F(x) = vapour_pressure_limit_factor(lim, (500.0, 0.0, x[1], 0.0), x[2], x[3])
        bad = 0
        for ξ_g in (-1.0, -1e-6, -1e-30, 0.0, 1e-30, 1e-6, 1.0, 1e3),
            T in (199.0, 220.0, 250.0, 300.0, 400.0, 600.0, 1000.0, 3000.0),
            φ in (1e-12, 1e-6, 0.5, 1.0)

            x = [ξ_g, T, φ]
            v = F(x)
            (isfinite(v) && v >= 0 && all(isfinite, ForwardDiff.gradient(F, x))) ||
                (bad += 1)
        end
        @test bad == 0
    end
end

# A material whose reactions mix limited and unlimited ones: an order 1.5 step
# limited with orders, a free step, and a gated step limited on the same gas.
function _mixed_material()
    h = SolidComponent(:h, ρ = 500.0, ρ_intrinsic = 2300.0, λ = 1e-7, c = 1000.0, k = 0.3)
    d = SolidComponent(:d, ρ = 425.0, ρ_intrinsic = 2600.0, λ = 1e-7, c = 800.0, k = 0.1)
    s = GaseousComponent(:steam, M = 0.018, c = 2000.0, k = 0.025)
    n2 = GaseousComponent(:n2, M = 0.028, c = 1040.0, k = 0.026)
    reactions = (
        Reaction(
            :ordered,
            :h => (:d, :steam);
            A = 6e9,
            E = 9e4,
            h = 5.7e5,
            yields = (0.85, 0.15),
            n = 1.5,
            limit = VapourPressureLimit(
                :steam;
                a = 29.07,
                b = 6539.0,
                pressure_order = 0.49,
                equilibrium_order = 0.46,
                p_floor = 180.0,
            ),
        ),
        Reaction(:free, :h => (:d, :steam); A = 2e9, E = 9e4, h = 4e5, yields = (0.9, 0.1)),
        Reaction(
            :gated,
            :d => (:steam,);
            A = 1e10,
            E = 1e5,
            h = -2e5,
            yields = (1.0,),
            T_max = 385.0,
            gate_width = 2.0,
            limit = VapourPressureLimit(:steam; a = 27.78, b = 6940.0),
        ),
    )
    return Material(name = :mixed, components = (h, d, s, n2), reactions = reactions)
end

# The reaction kernel on a two-cell column at T with steam at partial pressure p.
function _kernel_cell(material, T, p)
    problem(ξ_steam) = PyrolysisProblem(
        mesh = uniform_mesh(0.002, 2),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(0.0), bottom = AdiabaticBC()),
        ),
        T_initial = z -> T,
        ξ_initial = [z -> 400.0, z -> 60.0, z -> ξ_steam, z -> 0.3],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem(1e-6))
    derive!(cp.ws.derived, cp.u0, cp.def.layout, cp.def.setup)
    φ = cp.ws.derived.φ[1]
    cp = setup(problem(p * φ * 0.018 / (R_GAS * T)))
    ds = cp.ws.derived
    derive!(ds, cp.u0, cp.def.layout, cp.def.setup)
    kernel = only(k for k in cp.def.kernels if k isa ReactionKernel)
    c = Contributions{Float64}(4, 3, 2, 3, 3)
    reset!(c)
    contribute!(c, kernel, ds, cp.def.setup.topology, material, 0.0)
    return (; c, ds, kernel, topology = cp.def.setup.topology)
end

@testset "vapour-pressure limit: each reaction's sources carry its own factor" begin
    material = _mixed_material()
    for T in (370.0, 384.0, 390.0), p in (0.0, 150.0, 2e3, 2e4)
        (; c, ds, kernel) = _kernel_cell(material, T, p)
        ξ = ntuple(j -> ds.ξ[j, 1], 4)
        T1, V, φ = ds.T_trial[1], ds.V_eval[1], ds.φ[1]
        rates, heats = zeros(3), zeros(3)
        evaluate_reactions!(
            rates,
            heats,
            ξ,
            T1,
            material,
            kernel.limiter,
            _references(kernel, 1, V, Val(3)),
        )
        f = [
            Float64(vapour_pressure_limit_factor(r.limit, ξ, T1, φ)) for
            r in material.reactions
        ]
        @test f[2] == 1
        p > 0 && @test f[1] != 1 && f[3] < 1
        r = rates .* f
        S = zeros(4)
        for (k, rxn) in enumerate(material.reactions)
            S[rxn.reactant] -= r[k]
            for (j, y) in rxn.products
                S[j] += y * r[k]
            end
        end
        @test c.S_mass[:, 1] ≈ S .* V rtol = 1e-13
        @test c.S_energy[1] ≈ -sum(r .* heats) * V rtol = 1e-13
    end
end

_allocated_contribution(c, kernel, ds, topology, material) =
    @allocated contribute!(c, kernel, ds, topology, material, 0.0)
_allocated_limits(rates, reactions, ξ, T, φ) =
    @allocated apply_vapour_limits!(rates, reactions, ξ, T, φ)

@testset "vapour-pressure limit: allocation-free" begin
    material = _mixed_material()
    (; c, ds, kernel, topology) = _kernel_cell(material, 384.0, 2e3)
    _allocated_contribution(c, kernel, ds, topology, material)
    @test _allocated_contribution(c, kernel, ds, topology, material) == 0
    D(v, a, b) = ForwardDiff.Dual{Nothing}(v, a, b)
    rates = ones(ForwardDiff.Dual{Nothing,Float64,2}, 3)
    ξ = (D(400.0, 0.0, 0.0), D(60.0, 0.0, 0.0), D(0.01, 1.0, 0.0), D(0.3, 0.0, 0.0))
    T, φ = D(384.0, 0.0, 1.0), D(0.7, 0.0, 0.0)
    _allocated_limits(rates, material.reactions, ξ, T, φ)
    @test _allocated_limits(rates, material.reactions, ξ, T, φ) == 0
end
