# =============================================================================
# Self-tests of the exact-solution library
# =============================================================================
#
# Each exact solution is verified against an independent check before any
# solver output is compared to it (formula-provenance rule). These run as
# part of the verification suite.

@testset "Exact-solution library self-tests" begin
    @testset "Gpyro-inspired independent references" begin
        # Robin uptake must equal the spatial integral of the concentration
        # and its time derivative must equal the imposed surface exchange.
        D, t = 2e-5, 150.0
        for b in (5.0, 500.0)
            response(x, time) = semiinf_convective_theta(x, time; h = b, k = 1.0, α = D)
            xmax, n = 16sqrt(D*t), 4000
            dx = xmax/n
            integral =
                dx/3*(
                    response(0.0, t) +
                    response(xmax, t) +
                    4sum(response(i*dx, t) for i = 1:2:(n-1)) +
                    2sum(response(i*dx, t) for i = 2:2:(n-2))
                )
            @test robin_diffusion_uptake(t; D, b) ≈ integral rtol = 1e-9
            δ = 1e-3
            derivative =
                (robin_diffusion_uptake(t+δ; D, b)-robin_diffusion_uptake(t-δ; D, b))/(2δ)
            @test derivative ≈ D*b*(1-response(0.0, t)) rtol = 1e-8
            # Independent one-sided derivative of the continuum surface BC.
            δx = 1e-7
            gradient = (-3response(0.0, t)+4response(δx, t)-response(2δx, t))/(2δx)
            @test -gradient ≈ b*(1-response(0.0, t)) rtol = 1e-7
        end
        @test robin_diffusion_uptake(0.0; D, b = 5.0) == 0.0

        # Average references are checked by quadrature of the point solution,
        # independently of the primitive used by the new error metric.
        for b in (6.5, 650.0),
            t in (50.0, 150.0, 400.0),
            width in (1/40, 1/160, 1/320),
            xlo in (0.0, 0.03, 0.3, 0.8)

            response(x) = semiinf_convective_theta(x, t; h = b, k = 1.0, α = D)
            n = 128
            dx = width/n
            quadrature =
                (
                    response(xlo) +
                    response(xlo+width) +
                    4sum(response(xlo+i*dx) for i = 1:2:(n-1)) +
                    2sum(response(xlo+i*dx) for i = 2:2:(n-2))
                )/(3n)
            average = robin_diffusion_cell_average(xlo, xlo+width, t; D, b)
            @test average ≈ quadrature rtol = 1e-9 atol = 2e-12
        end
        for b in (6.5, 650.0)
            width = 1/160
            integral = sum(
                robin_diffusion_cell_average(i*width, (i+1)*width, 400.0; D, b)*width
                for i = 0:159
            )
            @test integral ≈ robin_diffusion_uptake(400.0; D, b) rtol = 1e-11
        end
        @test robin_diffusion_cell_average(0.0, 0.01, 0.0; D, b = 5.0) == 0.0
        @test robin_diffusion_cell_average(0.0, 0.01, 50.0; D, b = 0.0) == 0.0

        # Darcy reference satisfies the constitutive law, with pressure and
        # gradient independently evaluated from the exact profile.
        Pout, flux, μ, T, κ, M = 1e5, 10.0, 2e-5, 300.0, 5e-10, 0.029
        p(x) = darcy_imposed_flux_pressure(x; Pout, flux, μ, T, κ, M)
        @test p(0.0) == Pout
        for x in (0.01, 0.05, 0.09)
            δ = 1e-6
            dpdx = (p(x+δ)-p(x-δ))/(2δ)
            @test κ*M/(μ*Pyrolysis.Materials.R_GAS*T)*p(x)*dpdx ≈ flux rtol = 1e-8
        end

        # Differentiate the temperature reference and check the independent
        # adiabatic energy equation, including the equal-capacity limit.
        T0, rate, ca = 1000.0, 0.2, 1200.0
        for cb in (ca, 1900.0, 1360.0), heat in (1e6, -1e5, 0.0)
            temp(t) = adiabatic_reaction_temperature(t; T0, rate, heat, ca, cb)
            @test temp(0.0) == T0
            for t in (0.5, 5.0, 20.0)
                δ = 1e-4
                derivative = (temp(t+δ)-temp(t-δ))/(2δ)
                a = exp(-rate*t)
                @test (ca*a+cb*(1-a))*derivative ≈ -heat*rate*a rtol = 1e-7 atol = 1e-6
                heat == 0 && @test temp(t) == T0
            end
        end
        for heat in (1e6, -1e5)
            equal = adiabatic_reaction_temperature(5.0; T0, rate, heat, ca, cb = ca)
            nearly = adiabatic_reaction_temperature(5.0; T0, rate, heat, ca, cb = ca+1e-8)
            @test nearly ≈ equal rtol = 1e-10
        end
    end

    @testset "semi-infinite convective erfc (C&J §2.7)" begin
        # Gpyro §3.4.1 parameters
        h, k = 20.0, 0.2
        α = 0.2 / (1000.0 * 1400.0)

        # 1. Stable erfcx form ≡ naive textbook form where the latter is
        #    representable (exponent small).
        for (x, t) in ((0.0, 1.0), (0.001, 10.0), (0.005, 100.0), (0.02, 180.0))
            η = x / (2 * sqrt(α * t))
            B = η + h * sqrt(α * t) / k
            naive = erfc(η) - exp(h * x / k + h^2 * α * t / k^2) * erfc(B)
            @test semiinf_convective_theta(x, t; h = h, k = k, α = α) ≈ naive rtol = 1e-12
        end

        # 2. h → ∞ recovers the Dirichlet solution θ = erfc(η).
        θ_dirichlet = semiinf_convective_theta(0.003, 60.0; h = 1e12, k = k, α = α)
        @test θ_dirichlet ≈ erfc(0.003 / (2 * sqrt(α * 60.0))) rtol = 1e-6

        # 3. Small-time surface expansion: θ_s = 1 − erfcx(a) ≈ 2a/√π,
        #    a = h√(αt)/k (relative error O(a·√π/2)).
        t_small = 1e-6
        a = h * sqrt(α * t_small) / k
        θ_s = semiinf_convective_theta(0.0, t_small; h = h, k = k, α = α)
        @test θ_s ≈ 2 * a / sqrt(π) rtol = 1e-3

        # 4. No overflow in the regime that kills the naive form
        #    (exponent h²αt/k² ~ 1e5): finite and bounded in [0, 1].
        θ_extreme = semiinf_convective_theta(1e-4, 100.0; h = 2e4, k = k, α = α)
        @test isfinite(θ_extreme) && 0.0 <= θ_extreme <= 1.0

        # 5. Monotonicity: θ decreases with depth, increases with time.
        θs = [semiinf_convective_theta(x, 60.0; h = h, k = k, α = α) for x = 0.0:0.002:0.02]
        @test issorted(θs, rev = true)
        θt = [
            semiinf_convective_theta(0.005, t; h = h, k = k, α = α) for t = 10.0:10.0:180.0
        ]
        @test issorted(θt)
    end

    @testset "slab convective eigenseries (C&J §3.11)" begin
        # 1. Eigencondition satisfied to bisection precision, roots in-branch.
        for Bi in (0.1, 1.0, 10.0, 100.0)
            λs = biot_eigenvalues(Bi, 60)
            @test all(abs(λ * sin(λ) - Bi * cos(λ)) < 1e-10 * max(1.0, λ * Bi) for λ in λs)
            @test all((n - 1) * π < λs[n] < (n - 1) * π + π / 2 for n in eachindex(λs))
        end

        # 2. Limits of λ₁: Bi → ∞ gives π/2 (Dirichlet); Bi → 0 gives √Bi (lumped).
        @test biot_eigenvalues(1e8, 1)[1] ≈ π / 2 rtol = 1e-6
        @test biot_eigenvalues(1e-4, 1)[1] ≈ sqrt(1e-4) rtol = 1e-3

        # 3. Initial condition recovered: θ/θᵢ → 1 as Fo → 0 (interior point).
        λs1 = biot_eigenvalues(1.0, 60)
        @test slab_convective_theta(0.5, 0.002, λs1) ≈ 1.0 atol = 1e-2

        # 4. Lumped limit: for Bi ≪ 1, θ ≈ exp(−Bi·Fo).
        λs_small = biot_eigenvalues(0.01, 60)
        @test slab_convective_theta(0.5, 10.0, λs_small) ≈ exp(-0.01 * 10.0) rtol = 1e-2

        # 5. Dirichlet limit: for Bi ≫ 1 matches the λₙ = (n−1/2)π series.
        λs_big = biot_eigenvalues(1e10, 60)
        θ_ref = sum(
            4 * sin(λ) / (2λ + sin(2λ)) * exp(-λ^2 * 0.1) * cos(λ * 0.3) for
            λ in [(n - 0.5) * π for n = 1:60]
        )
        @test slab_convective_theta(0.3, 0.1, λs_big) ≈ θ_ref rtol = 1e-6
    end

    @testset "slab convective eigenseries: mean and products" begin
        x, w = _gauss_legendre(64)
        for Bi in (1.0, 2.0, 4.0)
            λs = biot_eigenvalues(Bi, 80)
            # 1. The mean against Gauss–Legendre quadrature of the profile.
            for Fo in (7.5e-3, 0.03, 0.3)
                quadrature =
                    sum(
                        w[i] * slab_convective_theta((x[i] + 1) / 2, Fo, λs) for
                        i in eachindex(x)
                    ) / 2
                @test slab_convective_theta_mean(Fo, λs) ≈ quadrature atol = 1e-12
            end
            # 2. The slab's energy balance: d⟨θ⟩/dFo = −Bi θ(1, Fo).
            for Fo in (0.01, 0.1, 0.5)
                δ = 1e-5
                rate =
                    (
                        slab_convective_theta_mean(Fo + δ, λs) -
                        slab_convective_theta_mean(Fo - δ, λs)
                    ) / (2δ)
                @test rate ≈ -Bi * slab_convective_theta(1.0, Fo, λs) rtol = 1e-6
            end
        end
        # 3. The product of two slab series solves the rectangle's conduction,
        #    ∂T/∂t = α_x ∂²T/∂x² + α_z ∂²T/∂z², with each direction's Biot and
        #    Fourier number (the rectangle of V-HC-06, both tensors).
        α, h, k, L_x, L_z = 2e-7, 20.0, 0.2, 0.04, 0.02
        for (a_x, a_z) in ((1.0, 1.0), (4.0, 1.0))
            λx = biot_eigenvalues(h * L_x / (k * a_x), 80)
            λz = biot_eigenvalues(h * L_z / (k * a_z), 80)
            T(x, z, t) =
                293.15 +
                180.0 *
                slab_convective_theta(x / L_x, α * a_x * t / L_x^2, λx) *
                slab_convective_theta(z / L_z, α * a_z * t / L_z^2, λz)
            δx, δt = 2e-5, 0.05
            for (x, z, t) in
                ((0.01, 0.005, 150.0), (0.025, 0.012, 150.0), (0.035, 0.017, 300.0))
                ∂t = (T(x, z, t + δt) - T(x, z, t - δt)) / (2δt)
                ∂xx = (T(x + δx, z, t) - 2T(x, z, t) + T(x - δx, z, t)) / δx^2
                ∂zz = (T(x, z + δx, t) - 2T(x, z, t) + T(x, z - δx, t)) / δx^2
                @test ∂t ≈ α * (a_x * ∂xx + a_z * ∂zz) rtol = 1e-5
            end
        end
    end

    @testset "manufactured steady conduction on the unit square (planar_mms.jl)" begin
        K = PLANAR_MMS_K
        # 1. The source against a central difference of ∇·(K∇T).
        δ = 1e-4
        for (x1, x2) in ((0.5, 0.5), (0.2, 0.3), (0.7, 0.4), (0.35, 0.85), (0.9, 0.6))
            T(a, b) = planar_mms_T(SVector(a, b))
            Txx = (T(x1 + δ, x2) - 2T(x1, x2) + T(x1 - δ, x2)) / δ^2
            Tyy = (T(x1, x2 + δ) - 2T(x1, x2) + T(x1, x2 - δ)) / δ^2
            Txy =
                (
                    T(x1 + δ, x2 + δ) - T(x1 + δ, x2 - δ) - T(x1 - δ, x2 + δ) +
                    T(x1 - δ, x2 - δ)
                ) / (4δ^2)
            div = K[1, 1] * Txx + 2 * K[1, 2] * Txy + K[2, 2] * Tyy
            @test planar_mms_source(SVector(x1, x2), 0.0) ≈
                  -PLANAR_MMS_k * div / (PLANAR_MMS_ρ * PLANAR_MMS_c) rtol = 1e-6
        end
        # 2. The tensor: symmetric, eigenvalues 4 and 1, the first along 30°.
        @test K ≈ K' atol = 1e-15
        @test K * SVector(cos(π / 6), sin(π / 6)) ≈ 4 * SVector(cos(π / 6), sin(π / 6))
        @test K * SVector(-sin(π / 6), cos(π / 6)) ≈ SVector(-sin(π / 6), cos(π / 6))
        # 3. T = 300 K on the outline, and the distortion keeps every side.
        for s in range(0.0, 1.0; length = 11)
            for p in (SVector(0.0, s), SVector(1.0, s), SVector(s, 0.0), SVector(s, 1.0))
                @test planar_mms_T(p) ≈ 300.0 atol = 1e-12
                @test planar_mms_square(p) ≈ p atol = 1e-15
            end
        end
    end

    @testset "isothermal kinetics closed forms" begin
        # 1. nth-order: dξ/dt = −k ξ₀ (ξ/ξ₀)ⁿ verified by central finite
        #    difference, before the burnout of the orders below one.
        for n in (0.0, 2.0, 2 / 3)
            ξ0, k, t = 100.0, 0.5, 1.0
            δ = 1e-6
            dξdt =
                (
                    nth_order_xi(t + δ; ξ0 = ξ0, k = k, n = n) -
                    nth_order_xi(t - δ; ξ0 = ξ0, k = k, n = n)
                ) / (2δ)
            ξt = nth_order_xi(t; ξ0 = ξ0, k = k, n = n)
            @test dξdt ≈ -k * ξ0 * (ξt / ξ0)^n rtol = 1e-6
        end

        # 2. Burnout: exact zero at t_b for n < 1, and m^(1/3) linear in t for
        #    the contracting-sphere order n = 2/3 (FDS NaHCO₃ marker).
        tb = nth_order_burnout_time(k = 0.05, n = 0.0)
        @test tb == 20.0
        @test nth_order_xi(tb; ξ0 = 100.0, k = 0.05, n = 0.0) == 0.0
        tb3 = nth_order_burnout_time(k = 0.3, n = 2 / 3)
        m13(t) = nth_order_xi(t; ξ0 = 1.0, k = 0.3, n = 2 / 3)^(1 / 3)
        @test m13(0.3 * tb3) ≈ 1 - 0.3 rtol = 1e-12
        @test m13(0.7 * tb3) ≈ 1 - 0.7 rtol = 1e-12

        # 3. Series chain: ODE residual by finite difference + conservation +
        #    B peaks at t* = ln(k₁/k₂)/(k₁ − k₂).
        ξ0, k1, k2 = 1000.0, 0.389, 0.262
        δ = 1e-6
        for t in (0.5, 2.0, 8.0)
            ξA, ξB, _ = series_chain_xi(t; ξ0 = ξ0, k1 = k1, k2 = k2)
            ξBp = series_chain_xi(t + δ; ξ0 = ξ0, k1 = k1, k2 = k2)[2]
            ξBm = series_chain_xi(t - δ; ξ0 = ξ0, k1 = k1, k2 = k2)[2]
            @test (ξBp - ξBm) / (2δ) ≈ k1 * ξA - k2 * ξB rtol = 1e-6
            @test sum(series_chain_xi(t; ξ0 = ξ0, k1 = k1, k2 = k2)) ≈ ξ0 rtol = 1e-14
        end
        tpeak = log(k1 / k2) / (k1 - k2)
        ξB_at(t) = series_chain_xi(t; ξ0 = ξ0, k1 = k1, k2 = k2)[2]
        @test ξB_at(tpeak) > ξB_at(tpeak - 0.01)
        @test ξB_at(tpeak) > ξB_at(tpeak + 0.01)

        # 4. Series scheme on conversions: the Bateman form at second-step order
        #    one, and the balance at another order by central finite difference.
        k1, k2 = 0.05, 0.1
        for t in (5.0, 20.0, 80.0)
            ξA, ξB, _ = series_chain_xi(t; ξ0 = 1.0, k1 = k1, k2 = k2)
            eA, eB = series_chain_conversion(t; k1 = k1, k2 = k2, n2 = 1.0)
            @test eA ≈ ξA rtol = 1e-13
            @test eB ≈ ξB rtol = 1e-13
            δ = 1e-3
            b₊ = series_chain_conversion(t + δ; k1 = k1, k2 = k2, n2 = 1.8)[2]
            b₋ = series_chain_conversion(t - δ; k1 = k1, k2 = k2, n2 = 1.8)[2]
            a, b = series_chain_conversion(t; k1 = k1, k2 = k2, n2 = 1.8)
            @test (b₊ - b₋) / 2δ ≈ k1 * a - k2 * b^1.8 rtol = 1e-6
        end
    end

    @testset "radiative cooling implicit solution" begin
        T∞, Ti = 300.0, 900.0

        # 1. G against composite-Simpson quadrature of ∫dT/(T⁴−T∞⁴) — the
        #    plan flags this antiderivative as sign-error-prone; this is the
        #    mandated independent check.
        for T_hi in (500.0, 700.0, 900.0)
            T_lo = 400.0
            n = 4000
            hstep = (T_hi - T_lo) / n
            f(T) = 1 / (T^4 - T∞^4)
            simpson =
                hstep / 3 * (
                    f(T_lo) +
                    f(T_hi) +
                    4 * sum(f(T_lo + hstep * i) for i = 1:2:(n-1)) +
                    2 * sum(f(T_lo + hstep * i) for i = 2:2:(n-2))
                )
            @test radiative_cooling_G(T_hi, T∞) - radiative_cooling_G(T_lo, T∞) ≈ simpson rtol =
                1e-10
        end

        # 2. Round trip: T(t(T)) = T through the bisection inverse.
        K = 5e-10
        for T in (850.0, 600.0, 400.0)
            t = (radiative_cooling_G(Ti, T∞) - radiative_cooling_G(T, T∞)) / K
            @test radiative_cooling_T(t; Ti = Ti, T∞ = T∞, K = K) ≈ T rtol = 1e-10
        end

        # 3. Early-time linearization: T ≈ Tᵢ − K(Tᵢ⁴−T∞⁴)t.
        t_small = 1e-4 / (K * Ti^3)
        T_lin = Ti - K * (Ti^4 - T∞^4) * t_small
        @test radiative_cooling_T(t_small; Ti = Ti, T∞ = T∞, K = K) ≈ T_lin rtol = 1e-3

        # 4. Steady balance root: residual is zero and root is bracketed
        #    sensibly (~732 K for these cone-like parameters).
        σ = 5.670374419e-8
        Ts = radiative_convective_equilibrium_Ts(
            q_abs = 20e3,
            ε = 0.85,
            h = 15.0,
            T∞ = 300.0,
            σ = σ,
        )
        @test abs(20e3 - 0.85 * σ * (Ts^4 - 300.0^4) - 15.0 * (Ts - 300.0)) < 1e-6
        @test 700.0 < Ts < 760.0
    end

    @testset "Landau ablation traveling wave (QAM 8:81)" begin
        q, ρ, c, k = 2.8e6, 1000.0, 1000.0, 1.0
        α = k / (ρ * c)
        T0, Tp, ΔH = 300.0, 700.0, 1.0e6
        v = landau_vss(q = q, ρ = ρ, c = c, ΔH = ΔH, T0 = T0, Tp = Tp)

        # 1. Wave-frame ODE residual α T″ + v T′ = 0 by central differences.
        for ζ in (1e-4, 5e-4, 2e-3)
            dζ = 1e-7
            Tf(z) = landau_T(z; T0 = T0, Tp = Tp, v = v, α = α)
            T2 = (Tf(ζ + dζ) - 2 * Tf(ζ) + Tf(ζ - dζ)) / dζ^2
            T1 = (Tf(ζ + dζ) - Tf(ζ - dζ)) / (2 * dζ)
            scale = v^2 / α^2 * (Tp - T0) # |T″| scale at ζ = 0
            @test abs(α * T2 + v * T1) < 1e-5 * α * scale
        end

        # 2. Surface energy balance: q = k|dT/dζ|₀ + ρ v ΔH, with the gradient
        #    from a second-order one-sided difference (independent of the v_ss
        #    algebra; a first-order stencil has a (v/2α)·dζ ≈ 1e-5 rel. bias).
        dζ = 1e-8
        Tl(z) = landau_T(z; T0 = T0, Tp = Tp, v = v, α = α)
        grad0 = (-3 * Tl(0.0) + 4 * Tl(dζ) - Tl(2 * dζ)) / (2 * dζ)
        @test k * abs(grad0) + ρ * v * ΔH ≈ q rtol = 1e-6

        # 3. Boundary values and monotone decay to T₀.
        @test landau_T(0.0; T0 = T0, Tp = Tp, v = v, α = α) == Tp
        @test landau_T(20 * α / v; T0 = T0, Tp = Tp, v = v, α = α) ≈ T0 atol =
            1e-5 * (Tp - T0)
    end

    @testset "Neumann two-phase Stefan (C&J §11.2 / Gpyro §3.4.3)" begin
        p = stefan_gpyro_problem()
        λ = stefan_lambda(p)
        αs, αl = α_solid(p), α_liquid(p)

        # 1. Published eigenvalue: dissertation reports λ = 0.2317 (4 digits).
        @test abs(λ - 0.2317) < 5e-5
        # 2. Root satisfies the eigencondition to bisection precision.
        @test abs(stefan_eigencondition(λ, p)) < 1e-10

        # 3. Interface: both branches equal T_m at x = s(t).
        t = 150.0
        s = stefan_front(t; λ = λ, αs = αs)
        @test stefan_T(s - 1e-12, t, p, λ) ≈ p.T_m rtol = 1e-10
        @test stefan_T(s + 1e-12, t, p, λ) ≈ p.T_m rtol = 1e-10

        # 4. Stefan flux-jump condition k_s∂T_s/∂x − k_l∂T_l/∂x = ρΔH_m ds/dt
        #    via one-sided finite differences on each branch.
        dx = 1e-7
        g_s = (stefan_T(s, t, p, λ) - stefan_T(s - dx, t, p, λ)) / dx
        g_l = (stefan_T(s + dx, t, p, λ) - stefan_T(s, t, p, λ)) / dx
        dsdt = λ * sqrt(αs / t)
        @test p.k_s * g_s - p.k_l * g_l ≈ p.ρ * p.ΔH_m * dsdt rtol = 1e-5

        # 5. Both PDEs by finite differences (solid and liquid interior points).
        for (x0, αx) in ((0.4 * s, αs), (2.5 * s, αl))
            dxf, dtf = 1e-5, 1e-3
            Tt = (stefan_T(x0, t + dtf, p, λ) - stefan_T(x0, t - dtf, p, λ)) / (2 * dtf)
            Txx =
                (
                    stefan_T(x0 + dxf, t, p, λ) - 2 * stefan_T(x0, t, p, λ) +
                    stefan_T(x0 - dxf, t, p, λ)
                ) / dxf^2
            @test Tt ≈ αx * Txx rtol = 1e-4
        end

        # 6. Global energy balance by quadrature (independent check of the
        #    whole family, λ included): heat extracted at the wall
        #    Q_w(t) = 2 k_s (T_m − T∞) √t / (erf λ √(π αs))
        #    must equal latent release ρΔH_m·s(t) plus the sensible change
        #    ∫ ρ ĉ(x)(T₀ − T(x,t)) dx, where solidified material contributes
        #    c_l (T₀ → T_m) then c_s (T_m → T). Run on an asymmetric parameter
        #    set too, which exercises every term of the eigencondition.
        for p2 in (
            p,
            StefanProblem(
                k_s = 0.45,
                k_l = 0.20,
                ρ = 900.0,
                c_s = 2000.0,
                c_l = 1500.0,
                T_m = 433.0,
                ΔH_m = 80.0e3,
                T0 = 445.0,
                T∞ = 415.0,
            ),
        )
            λ2 = stefan_lambda(p2)
            αs2, αl2 = α_solid(p2), α_liquid(p2)
            t2 = 200.0
            s2 = stefan_front(t2; λ = λ2, αs = αs2)
            Q_wall = 2 * p2.k_s * (p2.T_m - p2.T∞) * sqrt(t2) / (erf(λ2) * sqrt(π * αs2))
            # sensible deficit by composite trapezoid, split at the front
            function sens_deficit(a, b, n, phase)
                xs = range(a, b, length = n + 1)
                function f(x)
                    T = stefan_T(x, t2, p2, λ2)
                    if phase === :solid
                        return p2.c_l * (p2.T0 - p2.T_m) + p2.c_s * (p2.T_m - T)
                    else
                        return p2.c_l * (p2.T0 - T)
                    end
                end
                vals = [f(x) for x in xs]
                return p2.ρ * (sum(vals) - 0.5 * (vals[1] + vals[end])) * (b - a) / n
            end
            x_far = s2 + 14 * sqrt(αl2 * t2)  # erfc tail < 1e-20 beyond
            E_sens =
                sens_deficit(0.0, s2, 40_000, :solid) +
                sens_deficit(s2, x_far, 200_000, :liquid)
            E_latent = p2.ρ * p2.ΔH_m * s2
            @test Q_wall ≈ E_latent + E_sens rtol = 1e-8
        end
    end

    @testset "slab constant-flux series (C&J §3.8)" begin
        # 1. Fourier identity: φ(x̃, 0) = 0 for all x̃ (the series is exactly
        #    the cosine expansion of −(3x̃²−1)/6). Must be evaluated AT Fo = 0:
        #    for any Fo > 0 the face value physically rises like 2√(Fo/π).
        #    Residual is the 5000-term truncation tail, ~4e-5 at the face.
        for x̃ in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test abs(slab_constflux_phi(x̃, 0.0)) < 1e-3
        end

        # 2. Front–back plateau: φ(1) − φ(0) → 1/2 for Fo ≫ 1.
        @test slab_constflux_phi(1.0, 2.0) - slab_constflux_phi(0.0, 2.0) ≈ 0.5 rtol = 1e-8

        # 3. Global energy: spatial mean ⟨φ⟩ = Fo exactly (trapezoid on a fine
        #    grid; the parabola and every cosine integrate to zero).
        for Fo in (0.05, 0.3, 1.0)
            xs = range(0.0, 1.0, length = 2001)
            φs = [slab_constflux_phi(x, Fo) for x in xs]
            mean_φ = (sum(φs) - 0.5 * (φs[1] + φs[end])) / (length(xs) - 1)
            @test mean_φ ≈ Fo atol = 1e-6
        end
    end
end

# MMS driver self-tests (formula-provenance rule applied to the source
# generator itself): every ForwardDiff-assembled continuous-operator term is
# checked against an independently hand-derived closed form, then the driver
# is exercised end-to-end on a heat-only manufactured solution (spatial and
# temporal order).
@testset "MMS driver (exact/mms.jl)" begin
    @testset "conduction + storage source vs hand derivation" begin
        ρs, cs, ks = 1000.0, 1200.0, 0.4
        L, τ = 0.02, 5.0
        solid = SolidComponent(:s, ρ = ρs, c = cs, k = ks)
        mat = Material(name = :MMSSelfHC, components = (solid,), reactions = ())
        fields = MMSFields(
            (z, t) -> 300.0 + 50.0 * sin(π * z / L) * exp(-t / τ) + 20.0 * z / L,
            ((z, t) -> ρs,),
        )
        for z in (0.0, 0.004, 0.013, L), t in (0.0, 1.0, 4.0)
            dTdt = -(50.0 / τ) * sin(π * z / L) * exp(-t / τ)
            dTdz = 50.0 * (π / L) * cos(π * z / L) * exp(-t / τ) + 20.0 / L
            d2Tdz2 = -50.0 * (π / L)^2 * sin(π * z / L) * exp(-t / τ)
            @test mms_heat_flux(mat, fields, z, t) ≈ -ks * dTdz rtol = 1e-12
            S_hand = dTdt - ks * d2Tdz2 / (ρs * cs)
            @test mms_energy_source(mat, fields, z, t) ≈ S_hand rtol = 1e-12
        end
    end

    @testset "kinetics sources vs hand derivation (A→B, E = 0)" begin
        L = 0.02
        kA = 0.5          # rate constant [1/s]: A = kA, E = 0
        h_r = 1.0e5       # endothermic
        compA = SolidComponent(:A, ρ = 800.0, c = 1000.0, k = 0.3)
        compB = SolidComponent(:B, ρ = 600.0, c = 900.0, k = 0.2)
        rxn = Reaction(:r, 1 => 2; A = kA, E = 0.0, h = h_r)
        mat = Material(
            name = :MMSSelfRX,
            components = (compA, compB),
            reactions = (rxn,),
            depletion_limiter = DepletionLimiter(enabled = false),
        )
        τ = 3.0
        fields = MMSFields(
            (z, t) -> 500.0,
            ((z, t) -> 400.0 + 100.0 * (z / L) * exp(-t / τ), (z, t) -> 150.0),
        )
        for z in (0.0, 0.007, L), t in (0.0, 2.0)
            ξA = 400.0 + 100.0 * (z / L) * exp(-t / τ)
            dξA_dt = -(100.0 / τ) * (z / L) * exp(-t / τ)
            rate = kA * ξA
            @test mms_species_source(mat, fields, 1, z, t) ≈ dξA_dt + rate rtol = 1e-12
            @test mms_species_source(mat, fields, 2, z, t) ≈ -rate rtol = 1e-12
            # T* constant ⇒ q* ≡ 0; S_T = −Q_rxn/ρcp = +h·r/ρcp (h > 0 endo).
            ρcp = ξA * 1000.0 + 150.0 * 900.0
            @test mms_energy_source(mat, fields, z, t) ≈ h_r * rate / ρcp rtol = 1e-12
        end
    end

    @testset "gas flux, S_adv and species source (single gas)" begin
        L = 0.02
        λ = 2.0e-5
        cp_g = 1100.0
        solid = SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3, λ = λ)
        gas = GaseousComponent(:g, M = 0.028, c = cp_g, k = 0.03)
        mat = Material(name = :MMSSelfGT, components = (solid, gas), reactions = ())
        # One condensed matrix gives Λ=λ; φ=1−700/800=1/8.
        τ = 4.0
        T_f(z, t) = 400.0 + 50.0 * z / L
        ξg_f(z, t) = 2.0 + sin(π * z / L) * exp(-t / τ)
        fields = MMSFields(T_f, ((z, t) -> 700.0, ξg_f))
        J_hand(z, t) = begin
            T = T_f(z, t)
            dTdz = 50.0 / L
            dξdz = (π / L) * cos(π * z / L) * exp(-t / τ)
            -(λ / (T*(1-700/800))) * (dξdz * T + ξg_f(z, t) * dTdz)
        end
        for z in (0.0, 0.006, 0.015, L), t in (0.0, 1.5)
            @test mms_gas_flux(mat, fields, 2, z, t) ≈ J_hand(z, t) rtol = 1e-12
            @test mms_S_adv(mat, fields, z, t) ≈ -cp_g * J_hand(z, t) * (50.0 / L) rtol =
                1e-12
            # Species source: ∂tξ + ∂zJ, with ∂zJ from a central difference of
            # the hand flux (independent of the ForwardDiff evaluation).
            δ = 1e-7 * L
            dJdz = (J_hand(z + δ, t) - J_hand(z - δ, t)) / (2δ)
            dξdt = -sin(π * z / L) * exp(-t / τ) / τ
            @test mms_species_source(mat, fields, 2, z, t) ≈ dξdt + dJdz rtol = 1e-6
        end
    end

    @testset "end-to-end heat-only MMS (spatial and temporal order)" begin
        ρs, cs, ks = 1000.0, 1200.0, 0.4
        L, τ = 0.02, 5.0
        fields = MMSFields(
            (z, t) -> 300.0 + 50.0 * sin(π * z / L) * exp(-t / τ) + 20.0 * z / L,
            ((z, t) -> ρs,),
        )
        function build(n)
            solid = SolidComponent(:s, ρ = ρs, c = cs, k = ks)
            mat = Material(name = :MMSSelfE2E, components = (solid,), reactions = ())
            mesh = uniform_mesh(L, n)
            bcs = mms_thermal_bcs(mat, fields, L)
            bc_set = BoundaryConditionSet(thermal = (top = bcs.top, bottom = bcs.bottom))
            return PyrolysisProblem(
                mesh = mesh,
                material = mat,
                bc_set = bc_set,
                T_initial = z -> fields.T(z, 0.0),
                ξ_initial = [z -> ρs],
                tspan = (0.0, 2.0),
                output_times = [0.0, 2.0],
            )
        end

        # Spatial order ≈ 2 (L2 of T at t_end; tight tolerances keep temporal
        # error subdominant).
        errs = [
            mms_L2_T(solve_mms(build(n), fields; abstol = 1e-11, reltol = 1e-9), fields) for n in (16, 32)
        ]
        order = log(errs[1] / errs[2]) / log(2.0)
        @test errs[2] < errs[1]
        @test order > 1.7

        # Temporal order of the default integrator (Rodas5P, observed 4.6;
        # finer steps reach roundoff): fixed mesh, fixed-dt sweep against a
        # small-dt reference on the SAME mesh so the spatial error cancels.
        ref = solve_mms(build(16), fields; dt = 0.0125)
        e_dt = [
            maximum(abs.(solve_mms(build(16), fields; dt = dt).T[:, end] - ref.T[:, end])) for dt in (0.2, 0.1)
        ]
        p_t = log(e_dt[1] / e_dt[2]) / log(2.0)
        @test p_t > 3.0
    end

    @testset "induced-motion machinery (θ*, w*, material-frame source)" begin
        # V-MMS-04 companion checks (formula-provenance rule): the package-
        # kinetics θ*, the Gauss–Legendre w* = ∫θ*, and the material-frame
        # condensed source are each verified against an independently
        # hand-derived closed form. Design mirrors the case: constant ρ_s,
        # the gas outside the strain, single first-order s → g, depletion limiter
        # numerically inactive (tanh(ξ_s/1.0) ≡ 1.0 in Float64 for
        # ξ_s ≳ 20 kg/m³ — here ξ_s ≥ 500).
        L = 0.01
        ρs = 800.0
        A_r, E_r = 5.0e4, 80.0e3
        solid = SolidComponent(:s, ρ = ρs, c = 1200.0, k = 0.2, λ = 2.0e-5)
        gas = GaseousComponent(:g, M = 0.028, c = 1000.0, k = 0.03)
        rxn = Reaction(:r, 1 => 2; A = A_r, E = E_r, h = 5.0e4)
        mat = Material(name = :MMSSelfIM, components = (solid, gas), reactions = (rxn,))

        τa, τb = 25.0, 30.0
        T_f(z, t) = 600.0 + 15.0 * sin(2π * t / 40.0)
        a_f(t) = 600.0 + 20.0 * cos(2π * t / τa)
        b_f(t) = 60.0 * exp(-t / τb)
        ξs_f(z, t) = a_f(t) + b_f(t) * sin(π * z / L)
        ξg_f(z, t) = 2.0 + 0.8 * sin(π * z / L) * exp(-t / 15.0)
        fields = MMSFields(T_f, (ξs_f, ξg_f))

        R = Pyrolysis.Materials.R_GAS
        k_hand(t) = A_r * exp(-E_r / (R * T_f(0.0, t)))
        rate_hand(z, t) = k_hand(t) * ξs_f(z, t)          # limiter ≡ 1 here
        θ_hand(z, t) = -rate_hand(z, t) / ρs               # the gas never enters θ
        # w* = ∫₀ᶻ θ* dζ, closed form for the sin profile:
        w_hand(z, t) =
            -(k_hand(t) / ρs) * (a_f(t) * z + b_f(t) * (L / π) * (1.0 - cos(π * z / L)))

        motion = MMSMotion((z, t) -> mms_mesh_velocity(mat, fields, z, t))
        for z in (0.0, 0.003, 0.007, L), t in (0.0, 6.0, 17.0)
            @test mms_theta(mat, fields, z, t) ≈ θ_hand(z, t) rtol = 1e-12
            # 32-node Gauss–Legendre vs the closed-form integral: machine
            # precision for this smooth integrand (requirement 4).
            if z > 0.0
                @test mms_mesh_velocity(mat, fields, z, t) ≈ w_hand(z, t) rtol = 1e-12
            else
                @test mms_mesh_velocity(mat, fields, z, t) == 0.0
            end

            # Material-frame solid source: S_s = ∂tξ* + w*·∂zξ* − ω̇* + ξ*·θ*
            # with ω̇_s = −rate.
            dξs_dt =
                -20.0 * (2π / τa) * sin(2π * t / τa) -
                (60.0 / τb) * exp(-t / τb) * sin(π * z / L)
            dξs_dz = b_f(t) * (π / L) * cos(π * z / L)
            S_hand =
                dξs_dt + w_hand(z, t) * dξs_dz + rate_hand(z, t) + ξs_f(z, t) * θ_hand(z, t)
            @test mms_species_source(mat, fields, 1, z, t; w = motion.w) ≈ S_hand rtol =
                1e-12
        end
    end

    @testset "Frank-Kamenetskii slab (FK limit + full-Arrhenius shooting)" begin
        # 1. Published criticality constants: δ_c = 0.878, θ_m,c ≈ 1.19.
        @test abs(fk_delta_crit() - 0.878) < 1e-3
        @test abs(fk_theta_max_crit() - 1.19) < 5e-3

        # 2. The FK profile satisfies θ″ + δe^θ = 0 (finite differences) and
        #    its wall BC θ(±1) = 0 to root precision.
        δ = 0.44
        θm = fk_theta_max(δ)
        prof(x̃) = fk_theta_profile(x̃; θm = θm, δ = δ)
        for x̃ in (0.0, 0.35, 0.8)
            dx = 1e-5
            θxx = (prof(x̃ + dx) - 2 * prof(x̃) + prof(x̃ - dx)) / dx^2
            @test θxx ≈ -δ * exp(prof(x̃)) rtol = 1e-5
        end
        @test abs(prof(1.0)) < 1e-12
        @test abs(prof(-1.0)) < 1e-12

        # 3. Small-δ limit: θ_m → δ/2 (source ≈ constant, parabolic profile).
        @test fk_theta_max(1e-4) ≈ 5e-5 rtol = 1e-3

        # 4. Supercritical δ must throw (no steady root).
        @test_throws ArgumentError fk_theta_max(0.9)

        # 5. Full-Arrhenius shooting: wall BC hit to bisection precision, and
        #    in the deep FK limit (E/RT₀ = 400) the center rise matches the
        #    FK closed form to O(RT₀/E).
        R = 8.314462618
        T0, k, L = 500.0, 0.2, 0.01
        for (E_over_RT0, rtol_fk) in ((400.0, 3e-3), (40.0, 5e-2))
            E = E_over_RT0 * R * T0
            εT = R * T0^2 / E
            S0 = δ * k * εT / L^2
            sh = fk_steady_shoot(S0 = S0, E = E, T0 = T0, k = k, L = L)
            @test abs(sh.T_at(L) - T0) < 1e-8 * T0
            θ_center = (sh.T_center - T0) / εT
            @test θ_center ≈ θm rtol = rtol_fk
            # symmetric interior point against the FK profile shape
            θ_half = (sh.T_at(0.5 * L) - T0) / εT
            @test θ_half ≈ prof(0.5) rtol = 2 * rtol_fk
        end
    end

    @testset "constant-heating-rate TGA reference" begin
        ξ0, A, E, β, T0 = 1000.0, 1.0e10, 130.0e3, 0.5, 300.0
        R = 8.314462618

        # 1. ODE residual by central finite difference: dξ/dt = −A e^(−E/RT) ξ.
        for t in (500.0, 600.0, 700.0)
            δt = 1e-3
            ξp = tga_xi(t + δt; ξ0 = ξ0, A = A, E = E, β = β, T0 = T0)
            ξm = tga_xi(t - δt; ξ0 = ξ0, A = A, E = E, β = β, T0 = T0)
            ξt = tga_xi(t; ξ0 = ξ0, A = A, E = E, β = β, T0 = T0)
            T = T0 + β * t
            @test (ξp - ξm) / (2 * δt) ≈ -A * exp(-E / (R * T)) * ξt rtol = 1e-6
        end

        # 2. Temperature integral vs the standard asymptotic expansion
        #    I ≈ (RT²/E)e^(−E/RT)(1 − 2u + 6u²), u = RT/E; next term is
        #    24u³ ≈ 4e-4 at u = 0.037 (T = 580 K).
        for T in (500.0, 580.0, 650.0)
            u = R * T / E
            asym = (R * T^2 / E) * exp(-E / (R * T)) * (1 - 2u + 6u^2)
            @test tga_temperature_integral(T; T0 = T0, E = E) ≈ asym rtol = 30 * u^3
        end

        # 3. Richardson: doubling the Simpson resolution changes nothing at
        #    the tolerance the cases rely on.
        I1 = tga_temperature_integral(650.0; T0 = T0, E = E, n = 20_000)
        I2 = tga_temperature_integral(650.0; T0 = T0, E = E, n = 40_000)
        @test I1 ≈ I2 rtol = 1e-10

        # 4. Monotone decay from ξ0 to burnout.
        @test tga_xi(0.0; ξ0 = ξ0, A = A, E = E, β = β, T0 = T0) == ξ0
        ξs = [tga_xi(t; ξ0 = ξ0, A = A, E = E, β = β, T0 = T0) for t = 0.0:50.0:800.0]
        @test issorted(ξs, rev = true)
        @test ξs[end] / ξ0 < 1e-40
    end
end

@testset "Gray-slab and two-stream radiation references" begin
    # A column of uneven cells: optical thicknesses around τ0, emissive powers
    # around 10 kW/m² (σT⁴ at about 650 K).
    column(N; τ0 = 0.3) = (
        [τ0 * (1 + 0.5 * sin(1.3i)) for i = 1:N],
        [1e4 * (1 + 0.3 * cos(0.7i)) for i = 1:N],
    )
    θ1, θ2 = deg2rad(20.0), deg2rad(73.0)

    @testset "gray slab: black faces against the jump sum" begin
        # The quadrature solution against the E₃ sum, which needs no angular
        # quadrature; τ0 = 3 and 60 cells reach the Rosseland regime.
        for (N, τ0) in ((1, 1e-3), (7, 0.05), (30, 0.4), (60, 3.0))
            τ, B = column(N; τ0)
            r = gray_slab_exact(τ, B; q = 2.5e4, B_amb = 450.0, B_b = 9e3)
            exact = gray_slab_black_faces(τ, B; q = 2.5e4, B_amb = 450.0, B_b = 9e3)
            @test maximum(abs, r.q .- exact) < 1e-12 * 2.5e4
        end
        # Limits of the closed form: a cold slab transmits 2qE₃(τ_L), an
        # isothermal one emits B(1 − 2E₃(τ_L)), with E₃(0) = 1/2.
        @test expint(3, 0.0) == 0.5
        for τL in (1e-4, 0.3, 10.0)
            τ = fill(τL / 5, 5)
            @test gray_slab_black_faces(τ, zeros(5); q = 1.0)[end] ≈ 2expint(3, τL) rtol =
                1e-14
            @test -gray_slab_black_faces(τ, fill(1e4, 5))[1] ≈ 1e4 * (1 - 2expint(3, τL)) rtol =
                1e-12
        end
    end

    @testset "gray slab: isothermal enclosures have zero source" begin
        faces = (
            (0.9, :specular, 1.0, :specular),
            (0.7, :diffuse, 0.4, :diffuse),
            (0.6, :specular, 0.0, :specular),
            (0.8, :diffuse, 0.0, :diffuse),
            (0.5, :specular, 0.3, :diffuse),
        )
        for τ0 in (1e-3, 0.3, 3.0), (ε, top, ε_b, back) in faces
            τ, _ = column(20; τ0)
            Bc = 1e4
            r = gray_slab_exact(
                τ,
                fill(Bc, 20);
                ε,
                top_reflection = top,
                B_amb = Bc,
                ε_b,
                B_b = Bc,
                back_reflection = back,
            )
            @test maximum(abs, r.S) < 1e-12 * Bc
            @test abs(r.q_out - r.q_enter) < 1e-12 * Bc
        end
    end

    @testset "gray slab: beams" begin
        τ, B = column(25; τ0 = 0.1)
        Z = zeros(25)
        depth = [0.0; cumsum(τ)]
        # Collimated and cone transmission through a cold, black-faced slab.
        r = gray_slab_exact(τ, Z; q = 1.0, heater = :collimated)
        @test maximum(abs, r.q .- exp.(-depth)) < 1e-15
        r = gray_slab_exact(τ, Z; q = 1.0, heater = (θ1, θ2))
        @test maximum(abs, r.q .- gray_slab_cone_transmission.(1.0, depth, θ1, θ2)) < 1e-12
        @test gray_slab_cone_transmission(1.0, 0.3, 0.0, π / 2) ≈ 2expint(3, 0.3) rtol =
            1e-14
        # A collimated beam meeting reflecting faces against a cone narrowed
        # to 0.1° about the normal, which reaches the radiosities through
        # the angular quadrature instead (4.4e-7 apart when pinned).
        for (ε, top, ε_b, back) in (
            (0.8, :specular, 0.0, :diffuse),
            (0.7, :diffuse, 0.5, :diffuse),
            (0.9, :diffuse, 0.0, :specular),
            (0.6, :specular, 0.0, :specular),
        )
            kw = (; ε, top_reflection = top, ε_b, back_reflection = back, q = 1.0)
            a = gray_slab_exact(τ, Z; kw..., heater = :collimated)
            b = gray_slab_exact(τ, Z; kw..., heater = (0.0, deg2rad(0.1)))
            @test sum(abs, a.S .- b.S) < 2e-6
        end
        # Conservation with every input at once.
        r = gray_slab_exact(
            τ,
            B;
            ε = 0.7,
            top_reflection = :diffuse,
            q = 2e4,
            heater = (θ1, θ2),
            B_amb = 500.0,
            ε_b = 0.5,
            B_b = 3e3,
        )
        @test abs(sum(r.S) - (r.q_enter - r.q_out - r.q_back)) < 1e-11 * 2e4
    end

    # Two-stream configurations: thick, thin and mixed cells; every back;
    # diffuse input on both faces; collimated and cone beams, reflected at the
    # back into q⁺ or specularly; the medium starting at the first cell or
    # deeper.
    τ_mixed = [1e-6, 0.01, 0.5, 5.0, 0.2, 50.0, 1e-3, 0.8, 2.0, 0.05, 0.3, 1.0]
    B_mixed = [1e4 * (1 + 0.3 * cos(0.7i)) for i = 1:12]
    cone = two_stream_cone_beams(3e4, θ1, θ2; a = 0.9)
    configurations = (
        (; ε = 1.0, ε_b = 1.0, Q_b = 2e3, beams = ()),
        (; ε = 0.9, ε_b = 0.0, beams = [TwoStreamBeam(1.0, 2e4)]),
        (;
            ε = 0.9,
            ε_b = 0.6,
            Q_b = 2e3,
            beams = [TwoStreamBeam(1.0, 2e4), TwoStreamBeam(0.6, 9e3)],
        ),
        (; ε = 0.3, ε_b = 0.6, Q_b = 2e3, beams = cone),
        (; ε = 0.96, ε_b = 0.0, beams = cone, beam_back = :specular),
        (; ε = 0.5, ε_b = 0.0, beams = [TwoStreamBeam(0.8, 1e4)], beam_back = :specular),
    )
    scale = 3e4

    @testset "two-stream: the rows hold, against a dense solve" begin
        for c in configurations, first in (1, 4)
            kw = (; c..., Q = 1.5e4, first)
            r = two_stream_solve(τ_mixed, B_mixed; kw...)
            res = two_stream_residual(r.qm, r.qp, r.Id, r.Iu, τ_mixed, B_mixed; kw...)
            @test maximum(abs, res.thermal) < 1e-12 * scale
            @test maximum(abs, res.down; init = 0.0) < 1e-12 * scale
            @test maximum(abs, res.up; init = 0.0) < 1e-12 * scale
            # The rows are affine in every flux: assembled as a matrix
            # column by column and solved by LU, independently of the sweep.
            N1, nb = length(τ_mixed) + 1, length(c.beams)
            n = 2N1 + 2N1 * nb
            unpack(u) = (
                u[1:N1],
                u[(N1+1):(2N1)],
                reshape(u[(2N1+1):(2N1+N1*nb)], N1, nb),
                reshape(u[(2N1+N1*nb+1):end], N1, nb),
            )
            rows(u) =
                let x = two_stream_residual(unpack(u)..., τ_mixed, B_mixed; kw...)
                    [vec(x.thermal); vec(x.down); vec(x.up)]
                end
            r0 = rows(zeros(n))
            M = reduce(hcat, (rows([k == j ? 1.0 : 0.0 for k = 1:n]) .- r0 for j = 1:n))
            dense = M \ (-r0)
            @test maximum(abs, dense .- [r.qm; r.qp; vec(r.Id); vec(r.Iu)]) < 1e-11 * scale
            # Energy: the sources add to what enters less what leaves.
            @test abs(sum(r.S) - (r.q_enter - r.q_out - r.q_back)) < 1e-11 * scale
            # Faces before the first cell of the medium hold nothing, and the
            # medium solves as if it began there.
            if first > 1
                @test all(iszero, r.qm[1:(first-1)]) && all(iszero, r.qp[1:(first-1)])
                t = two_stream_solve(
                    τ_mixed[first:end],
                    B_mixed[first:end];
                    kw...,
                    first = 1,
                )
                @test maximum(abs, r.qm[first:end] .- t.qm) < 1e-12 * scale
                @test maximum(abs, r.qp[first:end] .- t.qp) < 1e-12 * scale
            end
        end
    end

    @testset "two-stream: an open back reflects 1 − ε_b of each beam into q⁺" begin
        # Cells thin enough that the beams reach the back.
        c = configurations[3]
        cells = [1, 2, 3, 5, 7, 10]
        r = two_stream_solve(τ_mixed[cells], B_mixed[cells]; c..., Q = 1.5e4)
        arriving = sum(r.Id[end, :])
        @test arriving > 1e4
        @test r.qp[end] ≈ c.ε_b * c.Q_b + (1 - c.ε_b) * (r.qm[end] + arriving) rtol = 1e-14
        @test r.q_back ≈ c.ε_b * (r.qm[end] + arriving - c.Q_b) rtol = 1e-12
    end

    @testset "two-stream: isothermal equilibrium" begin
        Bc = 5.670374419e-8 * 650.0^4
        worst = 0.0
        for N in (1, 5, 40),
            τ0 in (1e-6, 1e-2, 1.0, 50.0),
            ε in (0.3, 0.96, 1.0),
            ε_b in (0.0, 0.6, 1.0)

            τ, _ = column(N; τ0)
            r = two_stream_solve(τ, fill(Bc, N); ε, Q = Bc, ε_b, Q_b = Bc)
            worst = max(worst, maximum(abs, r.S), abs(r.qm[1] - Bc), abs(r.qp[end] - Bc))
        end
        @test worst < 1e-14 * Bc
    end

    @testset "two-stream: closed forms" begin
        D = 1.5
        # An isothermal slab with diffuse inputs on both faces: the closed form
        # against the sweep, over uneven cells of the same total.
        for (ε, ε_b, Q, Q_b) in
            ((0.8, 0.0, 2e4, 0.0), (0.4, 0.6, 5e3, 2e4), (1.0, 1.0, 0.0, 0.0)),
            τL in (1e-3, 0.4, 6.0)

            τ = column(9; τ0 = 1.0)[1]
            τ .*= τL / sum(τ)
            Bc = 1e4
            r = two_stream_solve(τ, fill(Bc, 9); D, ε, Q, ε_b, Q_b)
            c = two_stream_isothermal_slab(; B = Bc, x = D * τL, ε, Q, ε_b, Q_b)
            @test maximum(
                abs,
                (
                    r.qm[1] - c.qm_e,
                    r.qp[1] - c.qp_e,
                    r.qm[end] - c.qm_b,
                    r.qp[end] - c.qp_b,
                ),
            ) < 1e-12 * 2e4
            @test abs(sum(r.S) - (c.intake - c.q_back)) < 1e-11 * 2e4
        end
        # The net intake of an isothermal slab before a mirror, facing Q:
        # ε(Q − B)(1 − t²)/(1 − (1 − ε)t²), t = e^{−Dτ_L}; zero at Q = B.
        c = two_stream_isothermal_slab(; B = 1e4, x = D * 0.1, ε = 0.8, Q = 2e4, ε_b = 0.0)
        t = exp(-D * 0.1)
        @test c.intake ≈ 0.8 * 1e4 * (1 - t^2) / (1 - 0.2t^2) rtol = 1e-14
        @test c.intake ≈ 2434.1 atol = 0.05
        c = two_stream_isothermal_slab(; B = 1e4, x = 0.7, ε = 0.8, Q = 1e4, ε_b = 0.0)
        @test c.intake == 0 && c.qm_e == 1e4 && c.qp_e == 1e4
        # Emission into 0 K: an open black back, a mirror, one material on
        # both faces; thin slabs keep their digits through expm1.
        for x in (1e-9, 1e-6, 1e-3, 0.3, 5.0), ε in (0.3, 0.9, 1.0)
            h, h2 = -expm1(-x), -expm1(-2x)
            t = exp(-x)
            B = 1e4
            @test two_stream_slab_emission(B, x, ε, 1.0) ≈ ε * B * h rtol = 1e-14
            @test two_stream_slab_emission(B, x, ε, 0.0) ≈ ε * B * h2 / (1 - (1 - ε) * t^2) rtol =
                1e-14
            @test two_stream_slab_emission(B, x, ε, ε) ≈ ε * B * h / (1 - (1 - ε) * t) rtol =
                1e-14
            for ε_b in (0.0, 0.5, 1.0)
                τ = fill(x / D / 4, 4)
                r = two_stream_solve(τ, fill(B, 4); D, ε, ε_b)
                @test abs(r.q_out - two_stream_slab_emission(B, x, ε, ε_b)) < 1e-12 * B
            end
        end
        # A linear emissive power, the boundary inputs set to the rows'
        # particular solution: every face carries g·coth(Dτ/2).
        for τc in (1e-3, 0.1, 1.0, 5.0)
            N, g, x = 40, 50.0, D * τc
            B = [2e4 - g * i for i = 1:N]
            Q = B[1] + g / (-expm1(-x))
            Q_b = B[N] - g / (-expm1(-x))
            r = two_stream_solve(fill(τc, N), B; D, ε = 1.0, Q, ε_b = 1.0, Q_b)
            @test maximum(abs, (r.qm .- r.qp) .- two_stream_linear_flux(g, x)) < 1e-12 * 2e4
        end
        @test two_stream_linear_flux(1.0, 0.7) ≈ coth(0.35) rtol = 1e-15
        # A beam through a slab with no emission, reflected at the back into
        # q⁺; with a mirror the absorbed flux is
        # q0[1 − εtT_c/(1 − (1 − ε)t²)], T_c = e^{−τ_L/μ}.
        for μ in (1.0, 0.6), ε in (0.3, 0.9), ε_b in (0.0, 0.6, 1.0), τL in (0.05, 1.0, 4.0)
            q0 = 2e4
            τ = column(10; τ0 = 1.0)[1]
            τ .*= τL / sum(τ)
            r = two_stream_solve(τ, zeros(10); D, ε, ε_b, beams = [TwoStreamBeam(μ, q0)])
            c = two_stream_beam_slab(q0, τL, ε, ε_b; D, μ)
            @test abs(r.q_out - c.q_out) < 1e-12 * q0
            @test abs(r.q_back - c.q_back) < 1e-12 * q0
            @test abs(sum(r.S) - c.absorbed) < 1e-12 * q0
            if ε_b == 0
                t, T_c = exp(-D * τL), exp(-τL / μ)
                @test c.absorbed ≈ q0 * (1 - ε * t * T_c / (1 - (1 - ε) * t^2)) rtol = 1e-14
            end
        end
    end

    @testset "two-stream: the sweep allocates nothing" begin
        w = TwoStreamWork(length(τ_mixed), length(cone))
        sweep(w) = @allocated two_stream_sweep!(
            w,
            τ_mixed,
            B_mixed;
            ε = 0.9,
            Q = 1.5e4,
            ε_b = 0.6,
            Q_b = 2e3,
            beams = cone,
            first = 3,
        )
        sweep(w)
        @test sweep(w) == 0
    end

    @testset "beams of both references agree" begin
        τ = column(120; τ0 = 0.15)[1]
        Z = zeros(120)
        # A collimated beam through black faces, and one reflected
        # specularly by a mirror and by the exposed face: identical.
        for (ε, ε_b, beam_back) in ((1.0, 1.0, :diffuse), (0.7, 0.0, :specular))
            a = two_stream_solve(
                τ,
                Z;
                ε,
                ε_b,
                beams = [TwoStreamBeam(1.0, ε * 1e4)],
                beam_back,
            )
            b = gray_slab_exact(τ, Z; ε, ε_b, q = 1e4, heater = :collimated)
            @test maximum(abs, a.S .- b.S) < 1e-12 * 1e4
        end
        # A cone carried by three directions against the exact cone: the
        # shares add up, and the source misplaced is a small fraction of the
        # flux (1.16e-4 of it when this tolerance was pinned; 2.1e-3 with two
        # directions, 7.3e-6 with four).
        @test sum(b.q0 for b in two_stream_cone_beams(1.0, θ1, θ2)) ≈ 1 rtol = 1e-15
        a = two_stream_solve(
            τ,
            Z;
            ε = 1.0,
            ε_b = 1.0,
            beams = two_stream_cone_beams(1e4, θ1, θ2),
        )
        b = gray_slab_exact(τ, Z; q = 1e4, heater = (θ1, θ2))
        @test sum(abs, a.S .- b.S) / 1e4 < 2e-4
    end

    # The continuous two-stream of the manufactured solutions (exact/mms.jl),
    # checked against its limits and against the discrete rows, an independent
    # code: the staircase of a smooth emissive power converges to it at second
    # order.
    @testset "continuous two-stream of the manufactured solutions" begin
        σ = Pyrolysis.Materials.STEFAN_BOLTZMANN
        D, L, κ, ε = 1.5, 0.01, 200.0, 0.8
        β = D * κ
        xs = range(0.0, L, length = 11)
        backs = ((0.0, 0.0), (0.6, 1.0))   # (ε_b, Q_b / B): a mirror, an open back

        # A medium facing its own temperature on both sides: q± = B, no source.
        B0 = σ * 700.0^4
        for (ε_b, r_b) in backs, x in xs
            qm, qp = mms_two_stream(_ -> B0, x, L, κ; ε, Q = B0, ε_b, Q_b = r_b * B0)
            @test abs(qm - B0) < 1e-12 * B0
            @test abs(qp - B0) < 1e-12 * B0
            @test abs(
                mms_radiative_source(_ -> B0, x, L, κ; ε, Q = B0, ε_b, Q_b = r_b * B0),
            ) < 1e-12 * β * B0
        end

        # B linear in depth with the face inputs of the particular solution
        # q∓ = B ∓ g/β: no source, and the net flux −2g/β, Rosseland's at D = 3/2.
        g, ε_b = 5e5, 0.6
        B(x) = 1e4 + g * x
        Q = (ε * B(0.0) - (2 - ε) * g / β) / ε
        Q_b = (B(L) + g / β - (1 - ε_b) * (B(L) - g / β)) / ε_b
        for x in xs
            qm, qp = mms_two_stream(B, x, L, κ; ε, Q, ε_b, Q_b)
            @test abs(qm - (B(x) - g / β)) < 1e-12 * B(L)
            @test abs(qp - (B(x) + g / β)) < 1e-12 * B(L)
            @test abs(mms_radiative_source(B, x, L, κ; ε, Q, ε_b, Q_b)) < 1e-12 * β * B(L)
        end
        @test -2g / β ≈ -(4 / (3κ)) * g rtol = 1e-15

        # A smooth emissive power: the discrete rows on staircases of N cells
        # (cell sources per unit volume at the cell centres) converge to the
        # continuous source at second order, for either back.
        Bs(x) = σ * (600.0 + 150.0 * sin(π * x / L) + 40.0 * x / L)^4
        Q = σ * 800.0^4
        for (ε_b, r_b) in backs
            errors = map((500, 1000, 2000)) do N
                Δ = L / N
                xc = [(i - 0.5) * Δ for i = 1:N]
                discrete = two_stream_solve(
                    fill(κ * Δ, N),
                    Bs.(xc);
                    D,
                    ε,
                    Q,
                    ε_b,
                    Q_b = r_b * Q,
                )
                exact = [
                    mms_radiative_source(Bs, x, L, κ; ε, Q, ε_b, Q_b = r_b * Q) for x in xc
                ]
                sqrt(sum(abs2, discrete.S ./ Δ .- exact) / N)
            end
            rates = log2.(errors[1:2] ./ errors[2:3])
            @test all(r -> abs(r - 2) < 0.01, rates)
            @test errors[3] < 1e-6 * β * Bs(L / 2)
        end

        # Positions are states on a moving mesh: dual numbers pass through,
        # and the derivative is the source's.
        S(x) = mms_radiative_source(Bs, x, L, κ; ε, Q, ε_b = 0.0)
        for x in (0.001, 0.005, 0.009)
            h = 1e-7
            @test ForwardDiff.derivative(S, x) ≈ (S(x + h) - S(x - h)) / 2h rtol = 1e-6
        end
    end
end

@testset "Phase change: the closures and the sealed cell (exact/phase_change.jl)" begin
    @testset "saturation pressure of water (Wagner and Pruß 2002)" begin
        # the triple point and the normal boiling point
        @test pc_saturation(273.16) ≈ 611.657 rtol = 2e-6
        @test pc_saturation(373.15) ≈ 101418.0 rtol = 1e-6
        # IAPWS-95 at 25 °C (NIST fluid tables), within the auxiliary equation's accuracy
        @test pc_saturation(298.15) ≈ 3169.929 rtol = 4e-5
        # the package's curve, which clamps outside 255–640 K only
        for T in (280.0, 300.0, 350.0, 400.0, 450.0, 600.0)
            @test pc_saturation(T) ≈ WATER_SATURATION(T) rtol = 1e-14
        end
    end

    @testset "CAST isotherm (Dietenberger, Glass and Boardman 2024)" begin
        # Table 3 as typed here and in the package
        @test CAST_TABLE3.spruce == CAST_SPRUCE.β
        @test CAST_TABLE3.beech == CAST_BEECH.β
        # beech holds X = 0.0795 at a = 0.5 and 25 °C under the model's law
        # (eq. 18 alone gives 0.0794: the vanishing factor adds X0/X of a)
        a(X) = pc_activity((:cast, CAST_TABLE3.beech), X, 298.15)
        @test bisect_root(X -> a(X) - 0.5, 0.01, 0.2) ≈ 0.0795 atol = 5e-5
        bare(X) = exp(-cast_gibbs(CAST_TABLE3.beech, X, 298.15) / (PC_R * 298.15))
        @test bisect_root(X -> bare(X) - 0.5, 0.01, 0.2) ≈ 0.0794 atol = 5e-5
        # eq. 25: spruce's Δg vanishes at 29 % at 25 °C
        @test bisect_root(X -> cast_gibbs(CAST_TABLE3.spruce, X, 298.15), 0.1, 0.5) ≈ 0.2897 atol =
            5e-4
        # eq. 19 is (R T²/M) ∂ln a/∂T of eq. 18, by central differences
        for β in CAST_TABLE3, X in (0.02, 0.1, 0.2), T in (300.0, 373.15, 450.0)
            lna(t) = -cast_gibbs(β, X, t) / (PC_R * t)
            h = 1e-3
            fd = PC_R * T^2 / 0.018015 * (lna(T + h) - lna(T - h)) / 2h
            @test cast_sorption_heat(β, X, T, 0.018015) ≈ fd rtol = 1e-7
        end
    end

    @testset "the model's laws against the package's" begin
        laws = (
            ((:cast, CAST_TABLE3.spruce), CAST_SPRUCE),
            ((:cast, CAST_TABLE3.beech), CAST_BEECH),
            ((:free,), FreeLiquid()),
        )
        for (law, package) in laws,
            X in (-0.01, 0.0, 1e-5, 0.03, 0.1, 0.25, 0.6),
            T in (280.0, 350.0, 420.0)

            @test pc_activity(law, X, T) ≈ Pyrolysis.Materials.activity(package, X, T) rtol =
                1e-13 atol = 1e-16
            @test pc_sorption_heat(law, X, T, 0.018015) ≈
                  Pyrolysis.Materials.sorption_heat(package, X, T, 0.018015) rtol = 1e-9 atol =
                1e-6
        end
        # the cap at one and its slope
        @test pc_cap(0.5) == 0.5 && pc_cap(2.0) == 1.0
        @test 1 - pc_cap(1.05) < 1e-4
        @test pc_cap_slope(0.5) == 1.0 && pc_cap_slope(2.0) == 0.0
        x = 0.99
        @test pc_cap_slope(x) ≈ x * (pc_cap(x + 1e-7) - pc_cap(x - 1e-7)) / 2e-7 / pc_cap(x) rtol =
            1e-6
    end

    cell(law; K = 1e2, L_ref = 2.4417e6, c_water = 4180.0) = SealedCell(
        ξ_s = 400.0,
        ρ_s = 1500.0,
        ξ_w0 = 40.0,
        ξ_a = 0.9,
        T0 = 350.0,
        law = law,
        K = K,
        L_ref = L_ref,
        c = (1500.0, c_water, 1900.0, 1006.0),
    )

    @testset "the athermal cell: end state and quadrature" begin
        c = cell((:frozen, CAST_TABLE3.spruce, 298.15); L_ref = 0.0, c_water = 1900.0)
        x∞ = pc_athermal_end(c)
        @test abs(pc_equilibrium_vapour(c, 40.0 - x∞, 350.0) - x∞) <= 1e-15 * x∞
        # an independent Runge–Kutta integration of the one equation
        f(x) = c.K * (pc_equilibrium_vapour(c, 40.0 - x, 350.0) - x)
        x, dt, t = 0.0, 1e-5 / c.K, 0.0
        for target in (0.5, 2.0, 8.0) ./ c.K
            n = round(Int, (target - t) / dt)
            for _ = 1:n
                k1 = f(x)
                k2 = f(x + dt / 2 * k1)
                k3 = f(x + dt / 2 * k2)
                k4 = f(x + dt * k3)
                x += dt / 6 * (k1 + 2k2 + 2k3 + k4)
            end
            t = target
            @test pc_athermal_vapour(c, target) ≈ x rtol = 1e-12
        end
        # the linear tail joins the quadrature
        t_tail = _pc_athermal_time(c, x∞, PC_LINEAR_TAIL)
        below, above = pc_athermal_vapour(c, t_tail * (1 - 1e-9)),
        pc_athermal_vapour(c, t_tail * (1 + 1e-9))
        @test abs(above - below) <= 1e-13 * x∞
        @test pc_athermal_vapour(c, 100 / c.K) ≈ x∞ rtol = 1e-14
        # the vapour pressure at equilibrium is the equilibrium pressure
        @test pc_vapour_pressure(c, 40.0 - x∞, x∞, 350.0) ≈
              pc_equilibrium_pressure(c, 40.0 - x∞, 350.0) rtol = 1e-13
    end

    @testset "the thermal cell: Runge–Kutta and the free-water end state" begin
        for law in ((:cast, CAST_TABLE3.spruce), (:free,))
            c = cell(law)
            times = (0.5, 2.0, 8.0) ./ c.K
            x1, T1 = pc_thermal_history(c, times)
            x2, T2 = pc_thermal_history(c, times; steps_per = 2000)
            @test maximum(abs.(x1 ./ x2 .- 1)) <= 1e-12
            @test maximum(abs.(T1 .- T2)) <= 1e-10
            @test all(<(350.0), T1)
        end
        # at any time: equal steps no longer than the reference's, the same
        # values at its whole steps and continuous between them
        c = cell((:cast, CAST_TABLE3.spruce))
        xs, Ts = pc_thermal_history(c, (0.5, 2.0) ./ c.K)
        for (t, x, T) in zip((0.5, 2.0) ./ c.K, xs, Ts)
            @test pc_thermal_state(c, t)[1] ≈ x rtol = 1e-12
            @test pc_thermal_state(c, t)[2] ≈ T rtol = 1e-14
        end
        @test pc_thermal_state(c, 0.0) == (c.ξ_v0, c.T0)
        t = 0.7031 / c.K
        a, b = pc_thermal_state(c, t), pc_thermal_state(c, t * (1 + 1e-9))
        @test abs(a[1] - b[1]) <= 1e-9 * a[1] && abs(a[2] - b[2]) <= 1e-9
        c = cell((:free,))
        x, T = pc_thermal_history(c, (40.0 / c.K,))
        x∞, T∞ = pc_free_water_end(c)
        @test only(x) ≈ x∞ rtol = 1e-12
        @test only(T) ≈ T∞ atol = 1e-9
        # the total enthalpy is conserved along the path of free water
        @test pc_total_enthalpy(c, x∞, T∞) ≈ pc_total_enthalpy(c, 0.0, 350.0) rtol = 1e-14
        @test pc_total_enthalpy(c, only(x), only(T)) ≈ pc_total_enthalpy(c, 0.0, 350.0) rtol =
            1e-12
    end
end

@testset "Phase change: the drying front and sorption into a slab (exact/phase_change.jl)" begin
    @testset "boiling temperature and Kirchhoff's latent heat" begin
        P = 101325.0
        T_b = pc_boiling_temperature((:free,), 0.25, P)
        @test abs(pc_activity((:free,), 0.25, T_b) * pc_saturation(T_b) / P - 1) <= 1e-12
        @test T_b ≈ 373.1355 atol = 1e-4
        # water alone boils at 373.124 K under 1 atm (Wagner and Pruß 2002)
        @test pc_boiling_temperature((:free,), 1e8, P) ≈ 373.124 atol = 1e-3
        @test pc_latent_heat(2.4417e6, 4180.0, 1.0, PC_T_REF) == 2.4417e6
        @test pc_latent_heat(2.4417e6, 4180.0, 1.0, T_b) ≈
              2.4417e6 - 4179.0 * (T_b - PC_T_REF)
    end

    @testset "the drying front as a Neumann problem" begin
        T_s, T_i, ξ_w = 473.15, 323.15, 100.0
        T_b = pc_boiling_temperature((:free,), 0.25, 101325.0)
        L = pc_latent_heat(2.4417e6, 4180.0, 1.0, T_b)
        k_d, k_w, C_d, C_w = 0.15, 0.19, 6.0e5, 6.0e5 + ξ_w * 4180.0
        front(T_i) = pc_drying_front(
            k_dry = k_d,
            k_wet = k_w,
            C_dry = C_d,
            C_wet = C_w,
            ξ_w = ξ_w,
            L = L,
            T_s = T_s,
            T_b = T_b,
            T_i = T_i,
        )
        p = front(T_i)
        λ = stefan_lambda(p)
        # the eigencondition of the drying front, written out
        α_d, α_w = k_d / C_d, k_w / C_w
        ν = sqrt(α_d / α_w)
        drying(λ) =
            exp(-λ^2) / erf(λ) -
            (k_w / k_d) * ν * (T_b - T_i) / (T_s - T_b) * exp(-λ^2 * ν^2) / erfc(λ * ν) -
            sqrt(π) * λ * ξ_w * L / (C_d * (T_s - T_b))
        @test abs(drying(λ)) <= 1e-12
        @test α_solid(p) == α_d && α_liquid(p) == α_w
        # the face, the front and the far field
        t = 600.0
        s = stefan_front(t; λ, αs = α_d)
        @test stefan_T(0.0, t, p, λ) ≈ T_s rtol = 1e-14
        @test stefan_T(s, t, p, λ) ≈ T_b rtol = 1e-12
        @test stefan_T(1.0, t, p, λ) ≈ T_i rtol = 1e-12
        # the front takes the latent heat of the water it passes:
        # −k_d ∂T/∂x below it, less −k_w ∂T/∂x above it, is ξ_w L ds/dt
        h = 1e-7
        q_d = -k_d * (stefan_T(s, t, p, λ) - stefan_T(s - h, t, p, λ)) / h
        q_w = -k_w * (stefan_T(s + h, t, p, λ) - stefan_T(s, t, p, λ)) / h
        @test q_d - q_w ≈ ξ_w * L * λ * sqrt(α_d / t) rtol = 1e-5
        # from the boiling temperature the wet zone stays there: the one-phase
        # problem, √π λ e^(λ²) erf λ = C_d (T_s − T_b)/(ξ_w L)
        q = front(T_b)
        λ1 = stefan_lambda(q)
        @test sqrt(π) * λ1 * exp(λ1^2) * erf(λ1) ≈ C_d * (T_s - T_b) / (ξ_w * L) rtol =
            1e-12
        @test stefan_T(0.01, t, q, λ1) == T_b
    end

    @testset "the linear law and its inverse" begin
        law = (:linear, 0.2, 1e-7)
        package = ActivityFunction((X, T) -> X / 0.2; X0 = 1e-7)
        for X in (-0.01, 0.0, 1e-8, 0.05, 0.1, 0.11, 0.15)
            @test pc_activity(law, X, 298.15) ≈
                  Pyrolysis.Materials.activity(package, X, 298.15) rtol = 1e-14 atol = 1e-18
        end
        for a in (0.1, 0.5, 0.55)
            X = pc_linear_moisture(a, 0.2, 1e-7)
            @test pc_activity(law, X, 298.15) ≈ a rtol = 1e-14
        end
        # with X₀ = 1e-7 the law is linear in its slope to 1e-12
        a1, a2 = 0.5, 0.55
        slope =
            (pc_linear_moisture(a2, 0.2, 1e-7) - pc_linear_moisture(a1, 0.2, 1e-7)) /
            (a2 - a1)
        @test slope ≈ 0.2 rtol = 1e-11
    end

    @testset "uptake through a face held at a fixed value" begin
        @test pc_slab_uptake(0.0) == 0
        @test pc_slab_uptake(10.0) ≈ 1 - 8 / π^2 * exp(-π^2 * 10 / 4) rtol = 1e-15
        # short times: the semi-infinite uptake 2 √(Fo/π)
        for Fo in (1e-4, 1e-3)
            @test pc_slab_uptake(Fo) ≈ 2 * sqrt(Fo / π) rtol = 1e-10
        end
        # the convective slab of exact/slab_series.jl in the limit Bi → ∞,
        # its mean temperature by Gauss–Legendre quadrature
        λs = biot_eigenvalues(1e10, 400)
        nodes, weights = _gauss_legendre(10)
        panels = 200
        mean_theta(Fo) = sum(
            1 / (2panels) * sum(
                w * slab_convective_theta((p - 0.5 + ξ / 2) / panels, Fo, λs) for
                (ξ, w) in zip(nodes, weights)
            ) for p = 1:panels
        )
        for Fo in (0.02, 0.1, 0.5)
            @test pc_slab_uptake(Fo) ≈ 1 - mean_theta(Fo) rtol = 1e-8
        end
    end

    @testset "dusty-gas transfer of a vapour through stagnant air" begin
        args = (
            φ = 0.69,
            τ = 4.0,
            d = 1e-5,
            D_ref = 2.6e-5,
            T_ref = 298.15,
            P_ref = 101325.0,
            T = 298.15,
            P = 101325.0,
            M = 0.018015,
        )
        x_a = 0.984
        Λ = pc_dusty_gas_transfer(; args..., x_a)
        # the dusty-gas equations of the two species, N/D_K + Σ (x_j N − x N_j)/D_m
        # = −∇p/(R T), solved for the vapour's flux with the air's gradient
        # that leaves the air at rest
        D_K(M) = args.φ * args.d / (3args.τ) * sqrt(8 * PC_R * args.T / (π * M))
        D_m = args.φ / args.τ * args.D_ref
        x_v = 1 - x_a
        a11, a12 = 1 / D_K(args.M) + x_a / D_m, -x_v / D_m
        a21, a22 = -x_a / D_m, 1 / D_K(0.02897) + x_v / D_m
        g_v = -1.0
        flux(g_a) = begin
            b1, b2 = -g_v / (PC_R * args.T), -g_a / (PC_R * args.T)
            det = a11 * a22 - a12 * a21
            ((b1 * a22 - a12 * b2) / det, (a11 * b2 - a21 * b1) / det)
        end
        g_a = bisect_root(g -> flux(g)[2], -10.0, 10.0)
        N = flux(g_a)
        @test abs(N[2]) <= 1e-12 * abs(N[1])
        # J = M N against −Λ ∂ρ_v/∂z, ∂ρ_v/∂z = M ∂p_v/∂z/(R T)
        @test N[1] * PC_R * args.T / (-g_v) ≈ Λ rtol = 1e-10
        # the limits: Knudsen alone without a background gas, molecular alone
        # in wide pores
        @test pc_dusty_gas_transfer(; args..., x_a = 0.0) ≈ D_K(args.M) rtol = 1e-14
        @test pc_dusty_gas_transfer(; args..., d = 1e3, x_a) ≈ D_m / x_a rtol = 1e-6
        # the package's coefficients of the same closure
        wood = SolidComponent(
            :wood;
            ρ = 400.0,
            ρ_intrinsic = 1500.0,
            c = 1500.0,
            k = 0.12,
            κ = 0.0,
        )
        material = Material(
            name = :dusty,
            components = (
                wood,
                GaseousComponent(:vapour; M = args.M, c = 1900.0, k = 0.025),
                GaseousComponent(:air; M = 0.02897, c = 1006.0, k = 0.026),
            ),
            gas_transport = DustyGas(
                tortuosity = args.τ,
                D_ref = args.D_ref,
                T_ref = args.T_ref,
                P_ref = args.P_ref,
                pore_diameter = args.d,
            ),
        )
        c = Pyrolysis.Properties.transport_coefficients(
            (400.0, 0.01, 1.0),
            args.T,
            material,
            args.φ,
        )
        @test c.K[2] ≈ D_K(args.M) rtol = 1e-14
        @test 1 / (c.t * args.P) ≈ D_m rtol = 1e-14
    end
end

# The package's cylindrical line of `n` cells against the cylinder series:
# the error of the cell centred at r = 0.49 R, at 40, 80 and 160 s.
function _cylinder_series_line_errors(n::Int, λs::Vector{Float64})
    R, k, ρ, c, h = 0.02, 0.5, 1000.0, 1000.0, 50.0
    α = k / (ρ * c)
    problem = PyrolysisProblem(
        mesh = line_mesh(
            collect(range(0.0, R; length = n + 1));
            coordinates = Cylindrical(),
        ),
        material = Material(
            name = :cylinder_series,
            components = (SolidComponent(:solid, ρ = ρ, c = c, k = k),),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (top = ConvectiveBC(h = h, T_inf = 300.0),),
        ),
        T_initial = r -> 400.0,
        ξ_initial = [r -> ρ],
        tspan = (0.0, 160.0),
        output_times = [0.0, 40.0, 80.0, 160.0],
    )
    sol = solve(problem; reltol = 1e-10, abstol = 1e-10)
    i = round(Int, 0.49n + 0.5)
    r = (i - 0.5) * R / n
    return [
        sol.T[i, j] -
        (300.0 + 100.0 * cylinder_convective_theta(r / R, α * sol.t[j] / R^2, λs)) for
        j = 2:4
    ]
end

# The series is the limit of the package's cylindrical line: refined by three,
# the cell centred at 0.49 R keeps its centre and its error falls by nine.
function _cylinder_series_against_line()
    @testset "cylinder series against the package's cylindrical line" begin
        λs = cylinder_biot_eigenvalues(2.0, 80)
        coarse = _cylinder_series_line_errors(50, λs)
        fine = _cylinder_series_line_errors(150, λs)
        orders = log.(abs.(coarse ./ fine)) ./ log(3)
        @test all(1.9 .< orders .< 2.1)
        @test maximum(abs, fine) < 1e-3
    end
end

@testset "Cylinder convective eigenseries (C&J ch. VII)" begin
    @testset "zeros of J₀ and J₁, and the eigenvalues" begin
        # 1. The zeros of J₀ and J₁: the first against their values (DLMF
        #    10.21), from the tenth on against McMahon's expansion to its
        #    (8a)⁻⁷ term (DLMF 10.21.19), whose remainder is 1e-12 at the tenth
        #    zero and falls as a⁻⁹.
        mcmahon(ν, m) = begin
            μ, a = 4ν^2, (m + ν / 2 - 1 / 4) * π
            a - (μ - 1) / (8a) - 4(μ - 1) * (7μ - 31) / (3 * (8a)^3) -
            32(μ - 1) * (83μ^2 - 982μ + 3779) / (15 * (8a)^5) -
            64(μ - 1) * (6949μ^3 - 153855μ^2 + 1585743μ - 6277237) / (105 * (8a)^7)
        end
        j0 = bessel_j0_zeros(80)
        j1 = bessel_j1_zeros(80)
        @test j0[1] ≈ 2.404825557695773 atol = 1e-14
        @test j1[1] ≈ 3.831705970207512 atol = 1e-14
        @test all(abs(j0[m] - mcmahon(0, m)) < 1e-11 for m = 10:80)
        @test all(abs(j1[m] - mcmahon(1, m)) < 1e-11 for m = 10:80)

        # 2. The eigencondition λ J₁(λ) = Bi J₀(λ) at every root, each root
        #    between the zeros of J₁ and J₀ that bracket it.
        below = vcat(0.0, j1)
        for Bi in (0.1, 2.0, 4.0, 100.0)
            λs = cylinder_biot_eigenvalues(Bi, 80)
            @test all(
                abs(λ * besselj1(λ) - Bi * besselj0(λ)) < 1e-13 * max(λ, Bi) for λ in λs
            )
            @test all(below[m] < λs[m] < j0[m] for m in eachindex(λs))
        end

        # 3. Bi → ∞: the roots tend to the zeros of J₀, as j₀,ₘ (1 − 1/Bi).
        Bi = 1e9
        λs = cylinder_biot_eigenvalues(Bi, 20)
        @test all(abs(λs[m] - j0[m] * (1 - 1 / Bi)) < 1e-12 * j0[m] for m in eachindex(λs))

        # 4. Bi → 0: λ₁ → √(2 Bi), the lumped cylinder's decay rate 2 Bi.
        @test cylinder_biot_eigenvalues(1e-4, 1)[1] ≈ sqrt(2e-4) rtol = 1e-4
    end

    @testset "start, heat balance and conduction equation" begin
        # 5. The start: at Fo = 1e-4 the cooling has reached about 0.01 R into
        #    the cylinder, so up to r̃ = 0.75 the exact Θ is 1 to far below
        #    round-off, and the series, summed to its truncation, gives 1.
        λs = cylinder_biot_eigenvalues(2.0, 240)
        for r̃ in (0.0, 0.25, 0.5, 0.75)
            @test cylinder_convective_theta(r̃, 1e-4, λs) ≈ 1.0 atol = 1e-13
        end

        # 6. The disc's heat balance, d⟨Θ⟩/dFo = 2 ∂Θ/∂r̃(1) = −2 Bi Θ(1): the
        #    mean 2∫₀¹ Θ r̃ dr̃ by Gauss–Legendre quadrature of the profile,
        #    against the closed-form mean, and its rate against the surface
        #    condition; the surface gradient against the same condition.
        x, w = _gauss_legendre(64)
        for Bi in (0.5, 2.0, 10.0)
            λs = cylinder_biot_eigenvalues(Bi, 80)
            quadrature(Fo) = sum(
                w[i] * (x[i] + 1) / 2 * cylinder_convective_theta((x[i] + 1) / 2, Fo, λs) for i in eachindex(x)
            )
            for Fo in (0.02, 0.1, 0.5)
                Θ_s = cylinder_convective_theta(1.0, Fo, λs)
                @test cylinder_convective_theta_mean(Fo, λs) ≈ quadrature(Fo) atol = 1e-14
                δ = 1e-4 * Fo
                rate = (quadrature(Fo + δ) - quadrature(Fo - δ)) / (2δ)
                @test rate ≈ -2 * Bi * Θ_s rtol = 1e-7
                @test cylinder_convective_dtheta(1.0, Fo, λs) ≈ -Bi * Θ_s rtol = 1e-14
            end
        end

        # 7. The series solves ∂Θ/∂Fo = ∂²Θ/∂r̃² + (1/r̃) ∂Θ/∂r̃, and its
        #    radial derivative is the difference quotient's limit (central
        #    differences).
        λs = cylinder_biot_eigenvalues(2.0, 80)
        Θ(r̃, Fo) = cylinder_convective_theta(r̃, Fo, λs)
        δr, δF = 1e-4, 1e-6
        for (r̃, Fo) in ((0.2, 0.05), (0.5, 0.1), (0.9, 0.2))
            ∂F = (Θ(r̃, Fo + δF) - Θ(r̃, Fo - δF)) / (2δF)
            ∂r = (Θ(r̃ + δr, Fo) - Θ(r̃ - δr, Fo)) / (2δr)
            ∂rr = (Θ(r̃ + δr, Fo) - 2 * Θ(r̃, Fo) + Θ(r̃ - δr, Fo)) / δr^2
            @test ∂F ≈ ∂rr + ∂r / r̃ rtol = 1e-6
            @test cylinder_convective_dtheta(r̃, Fo, λs) ≈ ∂r rtol = 1e-6
        end

        # 8. The product of the slab series in z and the cylinder series in r
        #    solves the finite cylinder's conduction,
        #    ∂T/∂t = α (∂²T/∂r² + (1/r) ∂T/∂r + ∂²T/∂z²), with its end convective
        #    (Bi_z = 4) or held (the eigenvalues (2n − 1)π/2): V-HC-08's field.
        α, R, H = 5e-7, 0.02, 0.02
        for ζs in (biot_eigenvalues(4.0, 80), [(2n - 1) * π / 2 for n = 1:80])
            T(r, z, t) =
                slab_convective_theta(z / H, α * t / H^2, ζs) *
                cylinder_convective_theta(r / R, α * t / R^2, λs)
            δ, δt = 1e-5, 0.05
            for (r, z, t) in
                ((0.004, 0.006, 40.0), (0.01, 0.01, 80.0), (0.017, 0.015, 160.0))
                ∂t = (T(r, z, t + δt) - T(r, z, t - δt)) / (2δt)
                ∂r = (T(r + δ, z, t) - T(r - δ, z, t)) / (2δ)
                ∂rr = (T(r + δ, z, t) - 2 * T(r, z, t) + T(r - δ, z, t)) / δ^2
                ∂zz = (T(r, z + δ, t) - 2 * T(r, z, t) + T(r, z - δ, t)) / δ^2
                @test ∂t ≈ α * (∂rr + ∂r / r + ∂zz) rtol = 1e-5
            end
        end
    end

    _cylinder_series_against_line()
end

# ∫ f over [lo, hi] by n-point Gauss–Legendre.
function _hollow_cylinder_quadrature(f, lo, hi; n = 40)
    x, w = _gauss_legendre(n)
    return (hi - lo) / 2 * sum(w[k] * f((hi - lo) / 2 * x[k] + (lo + hi) / 2) for k = 1:n)
end

@testset "Steady hollow cylinder of different radial and axial conductivities" begin
    # V-HC-12's body and conditions, k_z/k_r = 4, Bi_z = h_z H/k_z = 1.5 and
    # Bi_r = h_r (b − a)/k_r = 4, with both terms weighted so that each is
    # checked.
    p = hollow_cylinder_series(
        a = 0.01,
        b = 0.03,
        H = 0.02,
        k_r = 0.2,
        k_z = 0.8,
        h_r = 40.0,
        h_z = 60.0,
        T_inf = 300.0,
        ΔT = 200.0,
        c = (1.0, 0.5),
    )
    Θ = 2π
    gl = _hollow_cylinder_quadrature
    @testset "modified Bessel functions" begin
        # the Wronskian I₀K₁ + I₁K₀ = 1/x (DLMF 10.28.2)
        for x in (0.1, 0.5, 1.0, 2.96, 3.5, 10.6, 25.0)
            w = besseli(0, x) * besselk(1, x) + besseli(1, x) * besselk(0, x)
            @test w ≈ 1 / x rtol = 1e-13
        end
        # Abramowitz and Stegun, Table 9.8 at x = 1 (ten digits)
        @test besseli(0, 1.0) ≈ 1.2660658778 rtol = 1e-9
        @test besseli(1, 1.0) ≈ 0.5651591040 rtol = 1e-9
        @test besselk(0, 1.0) ≈ 0.4210244382 rtol = 1e-9
        @test besselk(1, 1.0) ≈ 0.6019072302 rtol = 1e-9
    end
    @testset "eigenvalues" begin
        # each root of ζ tan ζ = Bi_z on its branch, and μ_j = λ_j √(k_z/k_r)
        Bi = p.h_z * p.H / p.k_z
        for j = 1:2
            ζ = p.λ[j] * p.H
            @test ζ * tan(ζ) ≈ Bi rtol = 1e-12
            @test (j - 1) * π < ζ < (j - 1) * π + π / 2
            @test p.μ[j] ≈ p.λ[j] * sqrt(p.k_z / p.k_r) rtol = 1e-15
        end
    end
    @testset "radial conditions" begin
        # R_j(a) = 1 and the film at r = b, term by term and for the sum
        for j = 1:2
            @test _hc_R(p, j, p.a) ≈ 1 rtol = 1e-13
            @test -p.k_r * _hc_dR(p, j, p.b) ≈ p.h_r * _hc_R(p, j, p.b) rtol = 1e-12
        end
        for z in range(0.0, p.H; length = 7)
            @test hollow_cylinder_T(p, p.a, z) ≈ hollow_cylinder_inner_T(p, z) rtol = 1e-14
            @test -p.k_r * hollow_cylinder_dTdr(p, p.b, z) ≈
                  p.h_r * hollow_cylinder_theta(p, p.b, z) rtol = 1e-11
        end
    end
    @testset "axial conditions" begin
        # the symmetry at z = 0 and the film at z = H, where the two terms
        # partly cancel (cos ζ₁ > 0 > cos ζ₂)
        for r in range(p.a, p.b; length = 7)
            @test hollow_cylinder_dTdz(p, r, 0.0) == 0
            @test -p.k_z * hollow_cylinder_dTdz(p, r, p.H) ≈
                  p.h_z * hollow_cylinder_theta(p, r, p.H) rtol = 1e-11
        end
    end
    @testset "the equation by central differences" begin
        # k_r (T_rr + T_r/r) + k_z T_zz = 0 against the size of its terms, and
        # the analytic derivatives against differences
        δ = 2e-6
        θ(r, z) = hollow_cylinder_theta(p, r, z)
        for r in (0.012, 0.017, 0.022, 0.028), z in (0.002, 0.009, 0.0185)
            T_rr = (θ(r + δ, z) - 2θ(r, z) + θ(r - δ, z)) / δ^2
            T_zz = (θ(r, z + δ) - 2θ(r, z) + θ(r, z - δ)) / δ^2
            T_r = hollow_cylinder_dTdr(p, r, z)
            terms = (p.k_r * T_rr, p.k_r * T_r / r, p.k_z * T_zz)
            @test abs(sum(terms)) <= 1e-6 * sum(abs, terms)
            ∂r = (θ(r + δ, z) - θ(r - δ, z)) / 2δ
            ∂z = (θ(r, z + δ) - θ(r, z - δ)) / 2δ
            @test T_r ≈ ∂r rtol = 1e-6
            @test hollow_cylinder_dTdz(p, r, z) ≈ ∂z rtol = 1e-6
        end
    end
    @testset "heat balance" begin
        Q_in = hollow_cylinder_inner_flow(p, Θ)
        Q_out = hollow_cylinder_outer_flow(p, Θ)
        Q_end = hollow_cylinder_end_flow(p, Θ)
        @test Q_in > 0 && Q_out > 0 && Q_end > 0
        @test Q_in ≈ Q_out + Q_end rtol = 1e-12
        # the flows by quadrature of the conducted fluxes over each surface
        q_in = gl(z -> -p.k_r * hollow_cylinder_dTdr(p, p.a, z) * Θ * p.a, 0.0, p.H)
        q_out = gl(z -> -p.k_r * hollow_cylinder_dTdr(p, p.b, z) * Θ * p.b, 0.0, p.H)
        q_end = gl(r -> -p.k_z * hollow_cylinder_dTdz(p, r, p.H) * Θ * r, p.a, p.b)
        @test q_in ≈ Q_in rtol = 1e-12
        @test q_out ≈ Q_out rtol = 1e-11
        @test q_end ≈ Q_end rtol = 1e-11
        # the outer and end flows as the films' integrals of h (T − T∞)
        film_out = gl(z -> p.h_r * hollow_cylinder_theta(p, p.b, z) * Θ * p.b, 0.0, p.H)
        film_end = gl(r -> p.h_z * hollow_cylinder_theta(p, r, p.H) * Θ * r, p.a, p.b)
        @test film_out ≈ Q_out rtol = 1e-12
        @test film_end ≈ Q_end rtol = 1e-12
        # the radial integral against its primitive, term by term
        for j = 1:2
            @test gl(r -> r * _hc_R(p, j, r), p.a, p.b) ≈
                  _hc_rR_primitive(p, j, p.b) - _hc_rR_primitive(p, j, p.a) rtol = 1e-12
        end
    end
end

# −K_1 (∂²u/∂x² [+ (1/x) ∂u/∂x]) − K_2 ∂²u/∂z² by central differences of steps
# δ and 2δ extrapolated to zero: the left side of the steady Darcy balance.
function _darcy_balance(u, x, z, K_1, K_2, hx, hz; radial = false)
    balance(δ) = begin
        dx, dz = δ * hx, δ * hz
        u_xx = (u(x + dx, z) - 2 * u(x, z) + u(x - dx, z)) / dx^2
        u_x = radial ? (u(x + dx, z) - u(x - dx, z)) / (2dx) / x : 0.0
        u_zz = (u(x, z + dz) - 2 * u(x, z) + u(x, z - dz)) / dz^2
        -K_1 * (u_xx + u_x) - K_2 * u_zz
    end
    return (4 * balance(5e-4) - balance(1e-3)) / 3
end

function _darcy_rectangle_selftests(K_x, K_z, W, H)
    s = DarcyRectangle(; S = 3.0, K_x, K_z, W, H, u_0 = 0.0)
    u(x, z) = darcy_rectangle_u(s, x, z)
    peak = u(W / 2, 0.0)
    points =
        [(a * W, b * H) for a in (0.03, 0.2, 0.5, 0.81), b in (0.0, 0.5, 0.95, 1 - 1 / 256)]
    # 1. the number of terms against twice it
    @test all(points) do (x, z)
        terms = darcy_rectangle_terms(s, z)
        abs(darcy_rectangle_u(s, x, z; terms = 2terms) - u(x, z)) <= 1e-12 * peak
    end
    # 2. u₀ on both sides and on the top, where the remainder is the sine
    #    series of the line's parabola; no flux through the bottom
    @test all(z -> abs(u(0.0, z)) + abs(u(W, z)) <= 1e-12 * peak, (0.0, 0.3H, 0.9H))
    @test all(x -> abs(u(x, H)) <= 1e-13 * peak, (0.1W, 0.37W, 0.5W))
    @test abs(u(0.31W, 1e-6H) - u(0.31W, 0.0)) <= 1e-11 * peak
    # 3. the equation
    for (a, b) in ((0.5, 0.1), (0.2, 0.5), (0.8, 0.9), (0.05, 0.95))
        @test _darcy_balance(u, a * W, b * H, K_x, K_z, W, H) ≈ s.S rtol = 1e-7
    end
    # 4. the outflows: their sum, summed from two series, against the source
    q = darcy_rectangle_outflow(s)
    @test q.top > 0 && q.left > 0
    @test q.top + q.left + q.right ≈ q.total rtol = 1e-13
    @test q.total ≈ s.S * W * H
    return nothing
end

using SpecialFunctions: besselix

# The cylinder's solution expanded along the axis, u = u₀ + S (H² − z²)/(2 K_z)
# − Σ_k c_k cos(μ_k z) I₀(ν_k r)/I₀(ν_k R), μ_k = (k − ½)π/H,
# ν_k = μ_k √(K_z/K_r), c_k = 2 S (−1)^{k+1}/(K_z H μ_k³), with u₀ = 0: the
# axial modes meet the sealed bottom and the open top term by term.
function _darcy_cylinder_axial(s, r, z)
    acc = s.S * (s.H^2 - z^2) / (2 * s.K_z)
    for k = 1:100_000
        μ = (k - 0.5) * π / s.H
        ν = μ * sqrt(s.K_z / s.K_r)
        c = 2 * s.S * (isodd(k) ? 1 : -1) / (s.K_z * s.H * μ^3)
        decay = exp(ν * (r - s.R))
        acc -= c * cos(μ * z) * besselix(0, ν * r) / besselix(0, ν * s.R) * decay
        abs(c) * decay < 1e-17 * s.S * s.H^2 / s.K_z && return acc
    end
    error("the axial expansion did not converge at r = $r")
end

# The side's outflow from the axial expansion,
# 4π R S √(K_r/K_z)/H Σ_k (I₁/I₀)(ν_k R)/μ_k³, with Σ_k μ_k⁻³ = 7ζ(3) H³/π³.
function _darcy_cylinder_axial_side(s)
    acc = 7 * zeta(3) * s.H^3 / π^3
    for k = 1:200_000
        μ = (k - 0.5) * π / s.H
        x = μ * sqrt(s.K_z / s.K_r) * s.R
        acc += (besselix(1, x) / besselix(0, x) - 1) / μ^3
    end
    return 4π * s.R * s.S * sqrt(s.K_r / s.K_z) / s.H * acc
end

function _darcy_cylinder_selftests(K_r, K_z, R, H)
    s = DarcyCylinder(; S = 3.0, K_r, K_z, R, H, u_0 = 0.0)
    u(r, z) = darcy_cylinder_u(s, r, z)
    peak = u(0.0, 0.0)
    points =
        [(a * R, b * H) for a in (0.0, 0.3, 0.6, 0.95), b in (0.0, 0.5, 0.95, 1 - 1 / 64)]
    # 1. the number of terms against twice it
    @test all(points) do (r, z)
        terms = darcy_cylinder_terms(s, z)
        abs(darcy_cylinder_u(s, r, z; terms = 2terms) - u(r, z)) <= 1e-12 * peak
    end
    # 2. u₀ on the side and, with every zero held, on the top; no flux through
    #    the bottom or across the axis
    @test all(z -> abs(u(R, z)) <= 1e-12 * peak, (0.0, 0.3H, 0.9H))
    terms = length(s.β)
    @test all(r -> abs(darcy_cylinder_u(s, r, H; terms)) <= 1e-9 * peak, (0.2R, 0.4R, 0.9R))
    @test abs(u(0.4R, 1e-6H) - u(0.4R, 0.0)) <= 1e-11 * peak
    @test abs(u(1e-6R, 0.5H) - u(0.0, 0.5H)) <= 1e-11 * peak
    # 3. the equation
    for (a, b) in ((0.3, 0.2), (0.6, 0.6), (0.9, 0.95), (0.1, 0.9))
        balance = _darcy_balance(u, a * R, b * H, K_r, K_z, R, H; radial = true)
        @test balance ≈ s.S rtol = 1e-7
    end
    # 4. the expansion along the axis gives the same field
    for (r, z) in ((0.0, 0.0), (0.3R, 0.4H), (0.8R, 0.9H))
        @test u(r, z) ≈ _darcy_cylinder_axial(s, r, z) atol = 1e-12 * peak
    end
    # 5. the outflows: their sum, summed from two series, against the source,
    #    and the side's against the axial expansion's
    q = darcy_cylinder_outflow(s)
    @test q.top > 0 && q.side > 0
    @test q.top + q.side ≈ q.total rtol = 1e-12
    @test q.total ≈ s.S * π * R^2 * H
    @test q.side ≈ _darcy_cylinder_axial_side(s) rtol = 1e-12
    return nothing
end

function _darcy_quadratic_selftests()
    q = DarcyQuadratic(;
        c_0 = 20.0,
        a = 1.5,
        b = 4.0,
        c = 2.2,
        K_xx = 3.0,
        K_zz = 0.7,
        K_xz = 0.4,
        W = 1.6,
        H = 0.5,
    )
    u(x, z) = darcy_quadratic_u(q, x, z)
    S = darcy_quadratic_source(q)
    # The derivatives of a quadratic by central differences, exact to round-off.
    δ = 1e-3
    u_x(x, z) = (u(x + δ, z) - u(x - δ, z)) / 2δ
    u_z(x, z) = (u(x, z + δ) - u(x, z - δ)) / 2δ
    flux_x(x, z) = -(q.K_xx * u_x(x, z) + q.K_xz * u_z(x, z))
    flux_z(x, z) = -(q.K_xz * u_x(x, z) + q.K_zz * u_z(x, z))
    for (x, z) in ((0.2, 0.1), (1.1, 0.4))
        divergence =
            (flux_x(x + δ, z) - flux_x(x - δ, z)) / 2δ +
            (flux_z(x, z + δ) - flux_z(x, z - δ)) / 2δ
        @test divergence ≈ S rtol = 1e-8
    end
    # The flux integrated along each side, and the sum of the four.
    nodes, weights = _gauss_legendre(4)
    along(f, L) = L / 2 * sum(w * f(L / 2 * (x + 1)) for (x, w) in zip(nodes, weights))
    out = darcy_quadratic_outflow(q)
    @test out.left ≈ along(z -> -flux_x(0.0, z), q.H) rtol = 1e-10
    @test out.right ≈ along(z -> flux_x(q.W, z), q.H) rtol = 1e-10
    @test out.bottom ≈ along(x -> -flux_z(x, 0.0), q.W) rtol = 1e-10
    @test out.top ≈ along(x -> flux_z(x, q.H), q.W) rtol = 1e-10
    @test out.left + out.right + out.bottom + out.top ≈ out.total rtol = 1e-14
    return nothing
end

@testset "Steady Darcy flow under a uniform source (exact/darcy_series.jl)" begin
    # Coefficients, width and height of order one, in the ratios of V-GT-10:
    # isotropic; 10³ with the width stretched by its root; 10 unstretched.
    @testset "rectangle, K_x/K_z = $(K_x / 0.5), W/H = $(W / 0.8)" for (K_x, W) in (
        (0.5, 1.6),
        (500.0, 1.6 * sqrt(1000.0)),
        (5.0, 1.6),
    )
        _darcy_rectangle_selftests(K_x, 0.5, W, 0.8)
    end
    @testset "rectangle: each side of a wide one" begin
        # Far from the other side the flow near x = 0 is a strip's, expanded
        # along z: its side carries 14 ζ(3) S H² √(K_x/K_z)/π³.
        s = DarcyRectangle(; S = 3.0, K_x = 2.0, K_z = 0.5, W = 64.0, H = 0.8, u_0 = 0.0)
        strip = 14 * zeta(3) * s.S * s.H^2 * sqrt(s.K_x / s.K_z) / π^3
        @test darcy_rectangle_outflow(s).left ≈ strip rtol = 1e-12
    end
    @testset "cylinder, sealed ends" begin
        S, K_r, R, u_0 = 3.0, 0.5, 0.8, 7.0
        u(r, z) = darcy_radial_u(r; S, K_r, R, u_0)
        @test u(R, 0.0) == u_0
        @test _darcy_balance(u, 0.4R, 0.0, K_r, 100.0, R, R; radial = true) ≈ S rtol = 1e-8
    end
    # The ratios of V-GT-11 with an open top: isotropic and 10 along the axis,
    # the height equal to the radius.
    @testset "cylinder, K_z/K_r = $(ratio), open top" for ratio in (1.0, 10.0)
        _darcy_cylinder_selftests(0.5, 0.5 * ratio, 0.8, 0.8)
    end
    @testset "quadratic field under a full tensor" begin
        _darcy_quadratic_selftests()
    end
end

# ----------------------------------------------------------------------------
# Manufactured solutions on a moving meridian section (exact/meridian_mms.jl)
# ----------------------------------------------------------------------------

# d/dy of a function of one number, and the divergence (1/r) ∂(r v_r)/∂r +
# ∂v_z/∂z of a field v(r, z), each component differentiated on its own.
_ddy(f, y) = ForwardDiff.derivative(f, y)
_section_divergence(v, r, z) = _ddy(ρ -> ρ * v(ρ, z)[1], r) / r + _ddy(ζ -> v(r, ζ)[2], z)

# −k ∇T at (r, z), the conductivity written out: half the parallel and half
# the series mean of the solids' by their volumes; the solid's own where the
# other component is a gas.
function _section_heat_flux(s, r, z, t)
    ξ = meridian_mms_ξ(s, SVector(r, z), t)
    k = one(ξ[1])
    if s isa InertMeridian
        v = ξ[1] / 800.0 / (ξ[1] / 800.0 + ξ[2] / 1200.0)
        k = (v * 1.0 + (1 - v) * 0.5) / 2 + 1 / (v / 1.0 + (1 - v) / 0.5) / 2
    end
    T(ρ, ζ) = meridian_mms_T(s, SVector(ρ, ζ), t)
    return -k * _ddy(ρ -> T(ρ, z), r), -k * _ddy(ζ -> T(r, ζ), z)
end

function _inert_meridian_selftests(s, r, z, t)
    x = SVector(r, z)
    ξ = meridian_mms_ξ(s, x, t)
    mass = meridian_mms_mass_source(s, x, t)
    for j = 1:2
        @test mass[j] ≈ _ddy(τ -> meridian_mms_ξ(s, x, τ)[j], t) rtol = 1e-12
    end
    ρc = 1000.0 * ξ[1] + 1400.0 * ξ[2]
    conduction = _section_divergence((ρ, ζ) -> _section_heat_flux(s, ρ, ζ, t), r, z)
    @test meridian_mms_energy_source(s, x, t) ≈
          _ddy(τ -> meridian_mms_T(s, x, τ), t) + conduction / ρc rtol = 1e-11
    return nothing
end

function _reacting_meridian_selftests(s, r, z, t)
    x = SVector(r, z)
    ξ, T = meridian_mms_ξ(s, x, t), meridian_mms_T(s, x, t)
    w = meridian_mms_velocity(s, x, t)
    θ = meridian_mms_strain_rate(s, x, t)
    # The posed strain rate is the divergence of the posed velocity, and what
    # the kinetics give for the manufactured concentration of the solid.
    @test _section_divergence((ρ, ζ) -> meridian_mms_velocity(s, SVector(ρ, ζ), t), r, z) ≈
          θ rtol = 1e-12
    A, E = 0.08 * exp(5e4 / (8.31446261815324 * 600.0)), 5e4
    ω = A * exp(-E / (8.31446261815324 * T)) * ξ[1]
    @test -ω / 800.0 ≈ θ rtol = 1e-12
    @test Physics.volume_change_rate((-ω, ω), s.material) ≈ θ rtol = 1e-12
    # The species sources from the balances at rest, ∂tξ + ∇·(ξ w) − ω̇.
    mass = meridian_mms_mass_source(s, x, t)
    for (j, sign) in ((1, 1), (2, -1))
        carried(ρ, ζ) =
            meridian_mms_ξ(s, SVector(ρ, ζ), t)[j] *
            meridian_mms_velocity(s, SVector(ρ, ζ), t)
        balance =
            _ddy(τ -> meridian_mms_ξ(s, x, τ)[j], t) +
            _section_divergence(carried, r, z) +
            sign * ω
        @test mass[j] ≈ balance rtol = 1e-10
    end
    ρc = 1000.0 * (ξ[1] + ξ[2])
    conduction = _section_divergence((ρ, ζ) -> _section_heat_flux(s, ρ, ζ, t), r, z)
    moving =
        _ddy(τ -> meridian_mms_T(s, x, τ), t) +
        w[1] * _ddy(ρ -> meridian_mms_T(s, SVector(ρ, z), t), r) +
        w[2] * _ddy(ζ -> meridian_mms_T(s, SVector(r, ζ), t), z)
    @test meridian_mms_energy_source(s, x, t) ≈ moving + (conduction + 1e5 * ω) / ρc rtol =
        1e-11
    return nothing
end

# The outline: the distortion keeps every side, and after 5 s the nodes'
# trajectories have it at the closed form's radius and height, the axis's
# nodes on the axis and the side the columns start from at rest.
function _meridian_outline_selftests(s)
    R, H = MERIDIAN_MMS_R, MERIDIAN_MMS_H
    R_t, H_t = meridian_mms_outline(s, 5.0)
    shares = range(0.0, 1.0; length = 5)
    corner(a, b) = SVector(a * R, b * H)
    outline = vcat(
        [corner(a, b) for a in shares, b in (0.0, 1.0)][:],
        [corner(a, b) for a in (0.0, 1.0), b in shares][:],
    )
    moved = meridian_mms_nodes(s, map(x -> meridian_mms_distortion(s, x), outline), 5.0)
    @test all(zip(outline, moved)) do (x, y)
        (x[1] == 0 ? y[1] == 0 : x[1] < R || abs(y[1] - R_t) <= 1e-13) &&
            (x[2] == 0 ? abs(y[2]) <= 1e-13 : x[2] < H || abs(y[2] - H_t) <= 1e-13)
    end
    return nothing
end

@testset "Manufactured solutions on a moving meridian section (exact/meridian_mms.jl)" begin
    points = ((0.0037, 0.0061, 1.3), (0.0008, 0.0022, 4.1), (0.0071, 0.0079, 2.7))
    @testset "inert solids, $(name)" for name in (:axial, :radial, :general, :stretch)
        s = meridian_mms(name)
        for (r, z, t) in points
            _inert_meridian_selftests(s, r, z, t)
        end
        _meridian_outline_selftests(s)
    end
    @testset "uniform fields have no source" begin
        s = meridian_mms(:uniform)
        for (r, z, t) in points
            x = SVector(r, z)
            @test iszero(meridian_mms_mass_source(s, x, t))
            @test iszero(meridian_mms_energy_source(s, x, t))
            @test iszero(meridian_mms_heat_flux(s, x, t))
        end
        _meridian_outline_selftests(s)
    end
    @testset "a reacting solid, $(name)" for name in (:axial_columns, :radial_columns)
        s = meridian_mms(name)
        for (r, z, t) in points
            _reacting_meridian_selftests(s, r, z, t)
        end
        _meridian_outline_selftests(s)
    end
end

# The slab of V-GT-14, 5 to 1, and its shape before it shrinks.
const _FE_SLAB = (W = 0.10, H = 0.02)
_flat_slab() = ShrunkSlab(; _FE_SLAB..., height = X -> 1.0, slope = X -> 0.0)

# The elements on the rectangle with open ends and an open top against the
# series: the largest error of u over the nodes below the top, the peak's and
# the largest of the shares' through the ends and the top, all relative.
function _darcy_fe_rectangle_errors(ratio, n)
    (; W, H) = _FE_SLAB
    s = DarcyRectangle(; S = 1.0, K_x = ratio, K_z = 1.0, W, H, u_0 = 0.0)
    q = darcy_rectangle_outflow(s)
    r = darcy_fe(
        _flat_slab(),
        5n,
        n;
        ratio,
        source = (X, Z) -> 1.0,
        open_ends = true,
        open_top = true,
    )
    peak = darcy_rectangle_u(s, W / 2, 0.0)
    u = [darcy_rectangle_u(s, (i - 1) * W / 5n, (j - 1) * H / n) for i = 1:(5n+1), j = 1:n]
    return (;
        nodes = maximum(abs, r.u[:, 1:n] .- u) / peak,
        peak = abs(r.peak / peak - 1),
        shares = max(
            abs(r.left - q.left / q.total),
            abs(r.right - q.right / q.total),
            abs(sum(r.quarters) - q.top / q.total),
        ),
        total = abs(r.total / q.total - 1),
    )
end

# On the rectangle with sealed ends the source 1 + cos(kx), k = π/W, adds to
# (H² − z²)/2 the mode cos(kx) (1 − cosh(γz)/cosh(γH))/(ρk²), γ = k√ρ: the flux
# through the top is H + cos(kx) tanh(γH)/γ.
function _darcy_fe_graded_quarters(ratio)
    (; W, H) = _FE_SLAB
    k = π / W
    γ = k * sqrt(ratio)
    return ntuple(4) do q
        1 / 4 +
        (sin(k * q * W / 4) - sin(k * (q - 1) * W / 4)) * tanh(γ * H) / (k * γ * W * H)
    end
end

# The peak in the shrunk slab with sealed ends and a uniform source where the
# grain conducts without limit: u is then a function U(Z) of the row alone, and
# the balance of the gas below a row is −(A + B Z²) U′ = h̄ Z with A, B and h̄ the
# means over X of 1/h, h′²/h and h, so U(0) = h̄ ln(1 + B H²/A)/(2B).
function _darcy_fe_row_limit(slab; n = 20_000)
    X = [(k - 0.5) * slab.W / n for k = 1:n]
    A = mean(1 / slab.height(x) for x in X)
    B = mean(slab.slope(x)^2 / slab.height(x) for x in X)
    return mean(slab.height, X) * log(1 + B * slab.H^2 / A) / (2B)
end

@testset "Steady Darcy flow through a shrunk slab (exact/darcy_fe.jl)" begin
    # The slab before it shrinks, the ends and the top open, on 100 × 20 and
    # 200 × 40 elements: second order at the nodes.
    @testset "the rectangle, K_x/K_z = $(ratio)" for ratio in (0.1, 10.0, 100.0)
        coarse, fine =
            _darcy_fe_rectangle_errors(ratio, 20), _darcy_fe_rectangle_errors(ratio, 40)
        @test 1.9 < log2(coarse.nodes / fine.nodes) < 2.1
        @test fine.nodes < 1e-3     # observed 2.4e-4, 8.2e-5 and 3.6e-4
        @test fine.peak < 2.5e-4    # observed 7.3e-8, 8.2e-5 and 2.5e-5
        @test fine.shares < 2e-3    # observed 2.4e-4, 2.9e-4 and 8.3e-4
        @test fine.total < 1e-11
    end
    # A ratio of 10⁴ leaves under the top a layer 1/γ₁ = 0.016 H thick, held by
    # the 400 × 80 elements of V-GT-14's reference.
    @testset "the rectangle, K_x/K_z = 10⁴, on the reference's elements" begin
        r = _darcy_fe_rectangle_errors(1e4, 80)
        @test r.nodes < 2.5e-2      # observed 8.7e-3, in the layer
        @test r.peak < 1e-9         # observed 3.8e-12
        @test r.shares < 4e-3       # observed 1.3e-3, the top's
    end
    @testset "the shares of a graded source, sealed ends" begin
        r = darcy_fe(
            _flat_slab(),
            200,
            40;
            ratio = 100.0,
            source = (X, Z) -> 1 + cospi(X / _FE_SLAB.W),
            open_ends = false,
            open_top = true,
        )
        @test r.left == r.right == 0
        # observed at most 3.5e-5
        @test all(isapprox.(r.quarters, _darcy_fe_graded_quarters(100.0); atol = 1e-4))
    end
    # The convected tensor: at a ratio of 10³ the pressure along each row of the
    # shrunk slab is nearly one, however the row is tilted.
    @testset "a grain that conducts without limit, tilted rows" for a in (0.3, 0.5)
        (; W, H) = _FE_SLAB
        slab = ShrunkSlab(;
            W,
            H,
            height = X -> 1 - a * sinpi(X / W),
            slope = X -> -a * π / W * cospi(X / W),
        )
        r = darcy_fe(
            slab,
            200,
            40;
            ratio = 1000.0,
            source = (X, Z) -> 1.0,
            open_ends = false,
            open_top = true,
        )
        @test r.peak ≈ _darcy_fe_row_limit(slab) rtol = 5e-3   # observed 4.8e-4 and 1.4e-3
    end
end
