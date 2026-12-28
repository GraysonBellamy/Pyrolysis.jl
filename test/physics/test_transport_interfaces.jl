using Test, StaticArrays, LinearAlgebra, Random, ForwardDiff
using Pyrolysis.Physics: interface_flux, pore_half_flux
using Pyrolysis.Materials: R_GAS

@testset "total-flux interface and mechanism switches" begin
    rng=MersenneTwister(932)
    for trial = 1:500
        pl=SVector{3}(1 .+ 10rand(rng, 3))
        pr=SVector{3}(1 .+ 10rand(rng, 3))
        Tl, Tr=300+600rand(rng), 300+600rand(rng)
        dl, dr=0.01+rand(rng), 0.01+rand(rng)
        λl, λr=rand(rng), rand(rng)
        ml, mr=rand(rng), rand(rng)
        trial%3==0 && (λl = 0.0; mr = 0.0)
        trial%3==1 && (λr = 0.0; ml = 0.0)
        cl=(K = SVector(λl, λl, λl), t = 0.0, mob = ml)
        cr=(K = SVector(λr, λr, λr), t = 0.0, mob = mr)
        f=interface_flux(pl, pr, Tl, Tr, dl, dr, cl, cr)
        Ts=(dr*Tl+dl*Tr)/(dl+dr)
        nl=pore_half_flux(pl, f.p, Tl, Ts, Tl, dl, cl.K, 0.0, ml).n
        nr=pore_half_flux(f.p, pr, Ts, Tr, Tr, dr, cr.K, 0.0, mr).n
        @test f.n ≈ nl rtol=2e-12 atol=2e-15
        @test f.n ≈ nr rtol=2e-12 atol=2e-15
        @test minimum(f.p)>=0
    end
    # Piecewise-constant nonisothermal wall resistance, independent quadrature.
    l, r=SVector(2.0, 3.0), SVector(1.0, 5.0)
    cl=(K = SVector(2.0, 2.0), t = 0.0, mob = 0.0)
    cr=(K = SVector(7.0, 7.0), t = 0.0, mob = 0.0)
    @test interface_flux(l, r, 300.0, 900.0, 0.3, 0.7, cl, cr).n ≈
          (l-r)/(R_GAS*(0.3*300/2+0.7*900/7)) rtol=2e-15
    # Exact mechanism switch is conducting. Pure gas, each half at its mean
    # pressure: 2(2-P*) = P*²-1, P*=sqrt(6)-1; continuum root differs and is
    # tested on refinement.
    cl=(K = SVector(1.0), t = 0.0, mob = 0.0)
    cr=(K = SVector(0.0), t = 0.0, mob = 1.0)
    f=interface_flux(SVector(2.0), SVector(1.0), 1/R_GAS, 1/R_GAS, 0.5, 0.5, cl, cr)
    @test f.p[1]≈sqrt(6.0)-1
    @test f.n[1]≈2*(2-(sqrt(6.0)-1))
    @test f.n[1]>0
end

@testset "dusty interface root and implicit derivative" begin
    rng=MersenneTwister(933)
    for trial = 1:200
        pl=SVector{3}(1 .+ 10rand(rng, 3))
        pr=SVector{3}(1 .+ 10rand(rng, 3))
        cl=(K = SVector{3}(0.1 .+ rand(rng, 3)), t = 10rand(rng), mob = 0.1rand(rng))
        cr=(K = SVector{3}(0.1 .+ rand(rng, 3)), t = 10rand(rng), mob = 0.1rand(rng))
        f=interface_flux(pl, pr, 500.0, 500.0, 0.3, 0.7, cl, cr)
        nl=pore_half_flux(pl, f.p, 500.0, 500.0, 500.0, 0.3, cl.K, cl.t, cl.mob).n
        nr=pore_half_flux(f.p, pr, 500.0, 500.0, 500.0, 0.7, cr.K, cr.t, cr.mob).n
        @test nl≈nr rtol=2e-9 atol=2e-13
        @test sum(f.n .* log.(pr ./ pl))≤1e-13*sum(abs, f.n .* log.(pr ./ pl))
        @test minimum(f.p)>=0
        @test f.residual≤2e-10
        if trial≤10
            fun=z->interface_flux(z, pr, 500.0, 500.0, 0.3, 0.7, cl, cr).n
            J=ForwardDiff.jacobian(fun, pl)
            ε=1e-4
            fd=hcat(
                [
                    (fun(setindex(pl, pl[j]+ε, j))-fun(setindex(pl, pl[j]-ε, j)))/(2ε) for
                    j = 1:3
                ]...,
            )
            @test J≈fd rtol=2e-6 atol=1e-10
        end
    end
end

# A face of the dusty-gas law beside a cell that holds no condensed matter: one
# half has every wall coefficient and its mobility zero, the other conducts.
const _OPEN_P = SVector(66197.0, 97313.0)
const _OPEN_C = (K = SVector(3.10e-4, 4.46e-4), t = 0.307, mob = 8.99e-9)
const _DL, _DR = 4.8094209666147379e-4, 4.3722008787406771e-4

@testset "a closed half beside an open one passes no gas" begin
    # Whatever the last bits of the two distances, in either cell order, the
    # flux is an exact zero and the interface stands at the open cell's state.
    vacant=SVector(0.0, 0.0)
    exact=0
    evaluated=0
    for (Tr, tr) in ((750.0, 0.199), (3000.0, 0.0176)),
        a = -6:6,
        b = -6:6,
        swap in (false, true)

        dl, dr=_DL+a*eps(_DL), _DR+b*eps(_DR)
        closed=(K = SVector(0.0, 0.0), t = tr, mob = 0.0)
        f =
            swap ? interface_flux(vacant, _OPEN_P, Tr, 712.5, dr, dl, closed, _OPEN_C) :
            interface_flux(_OPEN_P, vacant, 712.5, Tr, dl, dr, _OPEN_C, closed)
        evaluated+=1
        exact+=all(==(0.0), f.n)&&f.p==_OPEN_P
    end
    @test evaluated==676
    @test exact==676
    # The closed cell holds gas of its own.
    closed=(K = SVector(0.0, 0.0), t = 0.199, mob = 0.0)
    f=interface_flux(
        _OPEN_P,
        SVector(2.0e4, 5.0e4),
        712.5,
        750.0,
        _DL,
        _DR,
        _OPEN_C,
        closed,
    )
    @test all(==(0.0), f.n)
    @test f.p==_OPEN_P
end

@testset "a closed half's flux derivative is the local solve's limit" begin
    # The flux through a half whose coefficients are s times (3e-4, 4e-4, 9e-9):
    # its derivative in s at the closed half against the local solve's flux
    # over s as s falls, which approaches it in proportion to s.
    # The closed cell empty, holding gas below the open cell's pressure, and
    # above it, so that the closed half is the donor.
    for (pr, slope, steps) in (
        (SVector(0.0, 0.0), 5.0, (1e-4, 1e-5, 1e-6)),
        (SVector(2.0e4, 5.0e4), 2.0, (1e-4, 1e-5, 1e-6)),
        (SVector(1.2e5, 1.5e5), 2.5, (1e-4, 1e-5, 1e-6)),
    )
        flux(s) = interface_flux(
            _OPEN_P,
            pr,
            712.5,
            750.0,
            _DL,
            _DR,
            _OPEN_C,
            (K = s*SVector(3e-4, 4e-4), t = 0.199, mob = s*9e-9),
        ).n
        d=ForwardDiff.derivative(flux, 0.0)
        @test all(>(0), sign(sum(_OPEN_P)-sum(pr)) .* d)
        for s in steps
            @test maximum(abs, flux(s) ./ s .- d)/maximum(abs, d)≤slope*s
        end
    end
end

# The lumped law of one gas: each half carries its gas at its mean pressure, a
# downstream end below vacuum taken at zero. The upstream half's viscous flux
# is m(Pu²-P²)/(2 Tu du), the downstream half's m(P+max(Pd,0))(P-Pd)/(2 Ts dd),
# the wall terms λΔP/(T d) at each cell's temperature, Ts the interface's.
_lumped(Pl, Pr, Tl, Tr, dl, dr, λl, λr, ml, mr) = interface_flux(
    SVector(Pl),
    SVector(Pr),
    Tl,
    Tr,
    dl,
    dr,
    (K = SVector(λl), t = 0.0, mob = ml),
    (K = SVector(λr), t = 0.0, mob = mr),
).n[1]

# The flux of that balance from left to right, its interface pressure the
# positive root of the quadratic in 512-bit arithmetic (the downstream end at
# or above vacuum).
function _lumped_reference(Pl, Pr, Tl, Tr, dl, dr, λl, λr, ml, mr)
    setprecision(BigFloat, 512) do
        Pl, Pr, Tl, Tr, dl, dr, λl, λr, ml, mr =
            BigFloat.((Pl, Pr, Tl, Tr, dl, dr, λl, λr, ml, mr))
        Ts=(dr*Tl+dl*Tr)/(dl+dr)
        forward=Pl>=Pr
        Pu, Pd, Tu, Td, du, dd, λu, λd, mu, md =
            forward ? (Pl, Pr, Tl, Tr, dl, dr, λl, λr, ml, mr) :
            (Pr, Pl, Tr, Tl, dr, dl, λr, λl, mr, ml)
        a=mu/(2Tu*du)+md/(2Ts*dd)
        b=λu/(Tu*du)+λd/(Td*dd)
        c=λu*Pu/(Tu*du)+mu*Pu^2/(2Tu*du)+λd*Pd/(Td*dd)+md*Pd^2/(2Ts*dd)
        P=2c/(b+sqrt(b^2+4a*c))
        n=(λu*(Pu-P)/(Tu*du)+mu*(Pu^2-P^2)/(2Tu*du))/BigFloat(R_GAS)
        Float64(forward ? n : -n)
    end
end

@testset "the lumped law against its balance at each half's mean pressure" begin
    P0=1e5
    worst=0.0
    evaluated=0
    for (λl, λr) in ((0.0, 0.0), (1e-6, 0.0), (0.0, 1e-6), (1e-6, 3e-6)),
        (ml, mr) in ((1e-9, 1e-9), (1e-9, 0.0), (0.0, 1e-9), (1e-7, 1e-10), (1e-11, 1e-8)),
        rise in (1e-6, 1e-3, 0.1, 1.0, 10.0),
        Pdown in (P0, 0.0),
        (Tl, Tr) in ((300.0, 300.0), (300.0, 600.0)),
        (dl, dr) in ((1e-3, 1e-3), (1e-3, 4e-4)),
        reverse in (false, true)

        # A half that conducts nothing passes nothing (tested below).
        (λl==0 && ml==0 || λr==0 && mr==0) && continue
        Pl, Pr=Pdown+rise*P0, Pdown
        reverse && ((Pl, Pr) = (Pr, Pl))
        ref=_lumped_reference(Pl, Pr, Tl, Tr, dl, dr, λl, λr, ml, mr)
        worst=max(worst, abs(_lumped(Pl, Pr, Tl, Tr, dl, dr, λl, λr, ml, mr)-ref)/abs(ref))
        evaluated+=1
    end
    # The mobility of one half up to 1e8 times the other's, either upstream.
    for λ in (0.0, 1e-6), ratio in (1.0, 1e2, 1e4, 1e6, 1e8), rise in (1e-3, 0.1, 1.0)
        for (ml, mr) in ((1e-9, 1e-9/ratio), (1e-9/ratio, 1e-9))
            Pl, Pr=P0*(1+rise), P0
            ref=_lumped_reference(Pl, Pr, 300.0, 300.0, 1e-3, 1e-3, λ, λ, ml, mr)
            n=_lumped(Pl, Pr, 300.0, 300.0, 1e-3, 1e-3, λ, λ, ml, mr)
            worst=max(worst, abs(n-ref)/abs(ref))
            evaluated+=1
        end
    end
    @test evaluated==1340
    @test worst≤1e-14
    # Two gases: each species' flux through each half at the returned interface
    # state, the viscous term carrying its donor's composition at the half's
    # mean pressure, and the total that of one gas at the same totals. A half's
    # flux at the rounded interface state carries that rounding times the ratio
    # of the halves' conductances, as in the first testset.
    pl, pr=SVector(0.7e5, 0.5e5), SVector(0.2e5, 0.8e5)
    T, dl, dr=500.0, 1e-3, 2e-3
    for (λl, λr, ml, mr) in (
        (1e-6, 2e-6, 1e-9, 3e-9),
        (1e-5, 1e-7, 1e-10, 1e-8),
        (1e-7, 1e-5, 1e-8, 0.0),
        (1e-6, 1e-6, 0.0, 1e-9),
    )
        cl=(K = SVector(λl, λl), t = 0.0, mob = ml)
        cr=(K = SVector(λr, λr), t = 0.0, mob = mr)
        f=interface_flux(pl, pr, T, T, dl, dr, cl, cr)
        Pl, Pr, Ps=sum(pl), sum(pr), sum(f.p)
        left=(λl/(T*dl)) .* (pl-f.p)+(ml*(Pl-Ps)*(Pl+Ps)/(2T*dl*Pl)) .* pl
        right=(λr/(T*dr)) .* (f.p-pr)+(mr*(Ps-Pr)*(Ps+Pr)/(2T*dr*Ps)) .* f.p
        @test f.n≈left/R_GAS rtol=2e-12
        @test f.n≈right/R_GAS rtol=2e-12
        @test sum(f.n)≈_lumped_reference(Pl, Pr, T, T, dl, dr, λl, λr, ml, mr) rtol=1e-14
    end
end

@testset "the lumped law is continuous across vacuum and keeps the sign of ΔP" begin
    # The downstream total at and just across zero, forward (Pr) and reversed
    # (Pl): a negative total moves no gas viscously, a zero one is taken as the
    # mean pressure's end, and the flux passes through both continuously.
    for λ in (0.0, 1e-6, 1e-4)
        flux(Pl, Pr) = _lumped(Pl, Pr, 300.0, 300.0, 1e-3, 1e-3, λ, λ, 1e-9, 1e-9)
        at0=flux(1e5, 0.0)
        @test at0>0
        for Pr in (1e-12, -1e-12)
            @test flux(1e5, Pr)≈at0 rtol=1e-12
        end
        for Pr in (1e-6, -1e-6)
            @test flux(1e5, Pr)>0
            @test flux(1e5, Pr)≈at0 rtol=1e-9
        end
        rev0=flux(0.0, 1e5)
        @test rev0<0
        for Pl in (1e-12, -1e-12)
            @test flux(Pl, 1e5)≈rev0 rtol=1e-12
        end
    end
    # The half-cell flux the boundary and the dusty-gas law use, one gas.
    half(Pd) = pore_half_flux(
        SVector(1e5),
        SVector(Pd),
        300.0,
        300.0,
        300.0,
        1e-3,
        SVector(0.0),
        0.0,
        1e-9,
    ).n[1]
    exact(Pd) = 1e-9*(1e5+max(Pd, 0.0))*(1e5-Pd)/(2R_GAS*300.0*1e-3)
    for Pd in (1e-6, 0.0, -1e-12, -1e-6)
        @test half(Pd)>0
        @test half(Pd)≈exact(Pd) rtol=1e-14
    end
    @test half(-1e-12)≈half(0.0) rtol=1e-12
end

@testset "a downstream cell that holds no gas takes the flux's derivative from below" begin
    # A downstream end enters the mean pressure of its half at max(P,0), so the
    # flux has a kink where the cell is empty: its derivative there is the one
    # from below, whatever the partials the pressure carries, in either cell
    # order.
    for λ in (0.0, 1e-6, 1e-4), reverse in (false, true)
        flux(P) =
            reverse ? _lumped(P, 1e5, 300.0, 600.0, 1e-3, 4e-4, λ, λ, 1e-9, 1e-9) :
            _lumped(1e5, P, 300.0, 600.0, 1e-3, 4e-4, λ, λ, 1e-9, 1e-9)
        below=ForwardDiff.derivative(flux, -1e-6)
        above=ForwardDiff.derivative(flux, 1e-6)
        @test !isapprox(below, above; rtol = 1e-2)
        for seed in ((1.0, 0.0), (-1.0, 0.0), (-1.0, 2.0), (1.0, -2.0))
            n=flux(ForwardDiff.Dual(0.0, seed...))
            @test ForwardDiff.value(n)==flux(0.0)
            @test collect(ForwardDiff.partials(n))≈below .* collect(seed) rtol=1e-9
        end
    end
end

@testset "a half that conducts nothing beside a viscous half passes nothing" begin
    exact=0
    evaluated=0
    for λ in (0.0, 1e-6),
        m in (1e-9, 1e-7),
        Pdown in (1e5, 0.0),
        (Tl, Tr) in ((300.0, 300.0), (300.0, 600.0)),
        closed_left in (false, true),
        reverse in (false, true)

        Pl, Pr=Pdown+1.3e5, Pdown
        reverse && ((Pl, Pr) = (Pr, Pl))
        n =
            closed_left ? _lumped(Pl, Pr, Tl, Tr, 1e-3, 4e-4, 0.0, λ, 0.0, m) :
            _lumped(Pl, Pr, Tl, Tr, 1e-3, 4e-4, λ, 0.0, m, 0.0)
        evaluated+=1
        exact+=n==0
    end
    @test evaluated==64
    @test exact==64
end

@testset "the lumped law's derivative in a coefficient at zero is the flux's limit" begin
    # A mobility at zero beside fixed transfer coefficients, and a closing half
    # whose transfer coefficient and mobility fall together, against
    # (n(s)-n(0))/s, which approaches the derivative in proportion to s.
    λ0, m0, m1=1e-6, 1e-10, 3e-11
    regimes = (
        s->(λ0, λ0, s*m0, 0.0),
        s->(λ0, λ0, 0.0, s*m1),
        s->(λ0, λ0, s*m0, s*m1),
        s->(λ0, λ0, s*m0, m1),
        s->(λ0, λ0, m0, s*m1),
        s->(0.0, λ0, s*m0, 0.0),
        s->(0.0, λ0, s*m0, m1),
        s->(0.0, λ0, m0, s*m1),
        s->(λ0, 0.0, 0.0, s*m1),
        s->(λ0, 0.0, m0, s*m1),
        s->(λ0, 0.0, s*m0, m1),
        s->(0.0, 0.0, s*m0, m1),
        s->(0.0, 0.0, m0, s*m1),
        s->(s*λ0, λ0, s*m0, m1),
        s->(s*λ0, 0.0, s*m0, m1),
        s->(s*λ0, λ0, s*m0, 0.0),
        s->(λ0, s*λ0, m0, s*m1),
        s->(0.0, s*λ0, m0, s*m1),
        s->(λ0, s*λ0, 0.0, s*m1),
    )
    evaluated=0
    for co in regimes,
        (Pl, Pr) in ((1.2e5, 1.0e5), (1.0e5, 1.2e5), (1.2e5, 0.0), (0.0, 1.2e5))

        flux(s) = _lumped(Pl, Pr, 600.0, 500.0, 1e-3, 2e-3, co(s)...)
        # Where the upstream half carries nothing at s=0 and the downstream half
        # moves gas by Darcy flow alone from an end at vacuum, the interface
        # pressure rises from vacuum as √s: the root has no derivative there.
        λl, λr, ml, mr=co(0.0)
        λu, λd, md=Pl>=Pr ? (λl, λr, mr) : (λr, λl, ml)
        up0=Pl>=Pr ? λl+ml : λr+mr
        min(Pl, Pr)==0 && up0==0 && λd==0 && md>0 && continue
        d=ForwardDiff.derivative(flux, 0.0)
        evaluated+=1
        for s in (1e-4, 1e-5, 1e-6)
            @test abs((flux(s)-flux(0.0))/s-d)≤30s*abs(d)
        end
    end
    @test evaluated==72
end
