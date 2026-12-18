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
    # Exact mechanism switch is conducting. Pure gas donor-half discretization:
    # 2(2-P*) = 2P*(P*-1), P*=sqrt(2); continuum root differs and is tested on refinement.
    cl=(K = SVector(1.0), t = 0.0, mob = 0.0)
    cr=(K = SVector(0.0), t = 0.0, mob = 1.0)
    f=interface_flux(SVector(2.0), SVector(1.0), 1/R_GAS, 1/R_GAS, 0.5, 0.5, cl, cr)
    @test f.p[1]≈sqrt(2.0)
    @test f.n[1]≈2*(2-sqrt(2.0))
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
    for (pr, slope, steps) in (
        (SVector(0.0, 0.0), 5.0, (1e-4, 1e-5, 1e-6, 1e-7)),
        (SVector(2.0e4, 5.0e4), 2.0, (1e-4, 1e-5, 1e-6)),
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
        @test all(>(0), d)
        for s in steps
            @test maximum(abs, flux(s) ./ s .- d)/maximum(abs, d)≤slope*s
        end
    end
end
