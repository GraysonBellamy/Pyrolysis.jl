# Local systems use only gas species, with statically sized vectors/matrices.
# The returned flux is shared by both cells. No mechanism is averaged separately.

@inline function _lumped_interface(pl, pr, Tl, Tr, Ts, dl, dr, λl, λr, ml, mr)
    if primal(_pressure_difference(pl, pr))>=0
        return _lumped_forward(pl, pr, Tl, Tr, Ts, dl, dr, λl, λr, ml, mr)
    end
    reverse=_lumped_forward(pr, pl, Tr, Tl, Ts, dr, dl, λr, λl, mr, ml)
    return (n = -reverse.n, p = reverse.p, iterations = 0, residual = reverse.residual)
end

@inline function _lumped_forward(pl, pr, Tl, Tr, Ts, dl, dr, λl, λr, ml, mr)
    Pl, Pr=sum(pl), sum(pr)
    Δ=_pressure_difference(pl, pr)
    # Below vacuum (a trial state, or a signed inventory below zero) the wall
    # term stays linear and a negative pressure moves no gas viscously: the
    # upstream half when its own total is negative, the downstream half when the
    # left flux at P*=0 cannot fill the interface against the right wall flux,
    # so that P*<0.
    if primal(Pl)<0
        ml=zero(ml)
    end
    A=(λl/Tl+ml*Pl/Tl)/dl
    # Each half carries its gas at its mean pressure, a downstream end below
    # vacuum taken at zero: the left half's viscous flux is k(Pl+P*)(Pl-P*),
    # k=ml/(2Tl dl), and the left flux at P*=0 is A0*Pl.
    k=ml/(2Tl*dl)
    A0=A-k*Pl
    below=primal(Pr)<0 && primal(A0*Pl+λr/(Tr*dr)*Pr)<0
    if below
        mr=zero(mr)
    end
    B=(λr/Tr+mr*Pr/Ts)/dr
    C=mr/(Ts*dr)
    # A mobility zero in its value alone still carries the flux's derivative in
    # it, so a face is without a viscous coefficient only where both are zero
    # with every derivative.
    viscous=!(iszero(ml) && iszero(mr))
    Pd=primal(Pr)<=0 ? zero(Pr) : Pr
    # δ=P*-Pr is the root in [0,Δ] of Cv δ²+(Av+Bv)δ-Av Δ=0, the balance of the
    # two halves' fluxes: without a viscous coefficient each half's wall term
    # alone, with one the left half's k(Pl+P*)(Pl-P*) and the right half's
    # mr(P*+Pd)(P*-Pr)/(2Ts dr), the left linear where P*<0.
    if !viscous
        Av, Bv, Cv=A, B, C
    elseif below
        Av, Bv, Cv=A0, B, zero(C)
    else
        Av=A-k*Δ
        Bv=B+mr*(Pd-Pr)/(2Ts*dr)-k*Δ
        Cv=C/2+k
    end
    # Scaling and the conjugate root avoid overflow and cancellation. A left
    # half that carries nothing at its upstream end (A=0) passes nothing; above
    # vacuum A carries nothing only where it is zero with every derivative.
    scale=max(primal(Av), primal(Bv), primal(Cv*Δ))
    if primal(Av)==0 && primal(Bv)<=0 ||
       viscous && (primal(Pl)>0 ? iszero(A) : primal(A)==0)
        return (
            n = zero(pl+pr),
            p = pl+(dl/(dl+dr))*(pr-pl),
            iterations = 0,
            residual = 0.0,
        )
    end
    a, b, c=Av/scale, Bv/scale, Cv/scale
    D=(a+b)^2+4c*a*Δ
    if viscous
        D=max(D, zero(D))
    end
    denom=a+b+sqrt(D)
    δ=primal(denom)==0 ? zero(Δ) : 2a*Δ/denom
    if viscous && !below
        if 2primal(δ)<=primal(Δ) || primal(A)<=0
            drop=Δ-δ
        else
            # Most of the drop lies across the right half: the left half's drop
            # d from its flux, k d²-A d+F=0, F the right half's flux at δ. It
            # avoids the cancellation of b+cδ where Bv<0, and a right half that
            # conducts nothing passes an exact zero.
            F=δ*(λr/(Tr*dr)+mr*(Pr+δ+Pd)/(2Ts*dr))
            drop=2F/(A+sqrt(max(A^2-4k*F, zero(F))))
        end
    else
        drop=Δ*(b+c*δ)/(a+b+c*δ)
    end
    vl=ml*drop/dl
    vr=mr*δ/dr
    al=λl/(Tl*dl)
    ar=λr/(Tr*dr)
    ul=vl/Tl
    ur=vr/Ts
    if viscous
        # The advected density at each half's mean pressure, with its donor's
        # composition: (Pl+max(P*,0))/2 on the left, (P*+Pd)/2 on the right.
        Ps=Pr+δ
        primal(Pl)>0 && (ul*=(Pl+max(Ps, zero(Ps)))/(2Pl))
        primal(Ps)>0 && (ur*=(Ps+Pd)/(2Ps))
    end
    if primal(λl)==0 && primal(λr)==0
        # The left half's flux; its wall term is zero but for its derivative.
        q=viscous ? (al*drop+ul*Pl)/R_GAS : A*drop/R_GAS
        return (n = q .* (pl/Pl), p = (Pr+δ) .* (pl/Pl), iterations = 0, residual = 0.0)
    end
    den=al+ar+ur
    if primal(den)==0
        # A closed downstream channel fixes P*=Pl; its undetermined
        # composition is selected by the upstream state. State flux is zero.
        # The pressures take the flux's type, as on every other branch.
        closed=zero(pl+pr)
        return (n = closed, p = convert(typeof(closed), pl), iterations = 0, residual = 0.0)
    end
    ps=((al+ul) .* pl+ar .* pr)/den
    # Elimination evaluates transmitted species flux without subtracting two
    # nearly equal interface pressures across a highly conducting half.
    n=(al*ar .* (pl-pr)+(al*ur+ul*ar+ul*ur) .* pl)/(R_GAS*den)
    return (n = n, p = ps, iterations = 0, residual = 0.0)
end

# Fixed local seed type avoids inference through ForwardDiff's run-time tag
# construction in these nested face solves. Inputs here are primal; outer state
# derivatives are restored separately by implicit_transport_root.
struct LocalTransportTag end
@inline @generated function _local_jacobian(f::F, x::SVector{N,T}) where {F,N,T}
    seeds=Expr[]
    for j = 1:N
        parts=Expr(:tuple, (j==k ? :(one(T)) : :(zero(T)) for k = 1:N)...)
        push!(seeds, :(D(x[$j], ForwardDiff.Partials($parts))))
    end
    entries=[:(ForwardDiff.partials(y[$i])[$j]) for j = 1:N for i = 1:N]
    return quote
        D=ForwardDiff.Dual{LocalTransportTag,T,N}
        z=SVector{N,D}(($(seeds...),))
        y=SVector{N,D}(@inline f(z))
        SMatrix{N,N,T,$(N*N)}(($(entries...),))
    end
end

# Equilibrate equations and unknowns before solving or estimating condition.
# J δ = r becomes A y = r/rows, with δ = y/columns. No state or composition
# is changed, and the same transformation is used for implicit derivatives.
@inline function _equilibrated_jacobian(J::StaticMatrix{N,N}) where {N}
    rows=SVector{N}(ntuple(i->maximum(abs, J[i, :]), Val(N)))
    all(x->isfinite(x) && x>0, rows) || throw(
        TransportFailure(
            :singular_interface,
            "local Jacobian has a zero or nonfinite equation row",
        ),
    )
    row_scaled=J ./ rows
    columns=SVector{N}(ntuple(j->maximum(abs, row_scaled[:, j]), Val(N)))
    all(x->isfinite(x) && x>0, columns) || throw(
        TransportFailure(
            :singular_interface,
            "local Jacobian has a zero or nonfinite variable column",
        ),
    )
    return (matrix = row_scaled ./ transpose(columns), rows = rows, columns = columns)
end

# The stopping and merit norm. Row equilibration divides any equation scale
# out of the Newton step, so a scale only says how closely each equation must
# hold; inside the residual it would multiply its Jacobian row as well.
@inline _residual_norm(r, ::Nothing) = maximum(abs, r)
@inline _residual_norm(r, scale) = maximum(abs, r ./ scale)

"""
    bounded_transport_root(f, x0; tolerance=5e-13, maxiters=60, lower=zero(x0),
                           admissible=x->true, scale=nothing)

Newton solve of a local residual at or above `lower` (by default on the
nonnegative orthant), at the trials `admissible` accepts. The residual,
divided by `scale` when one is given, is dimensionless.
A merit-function line search and a relative trust bound keep trials in the
physical root domain. A converged residual and nonsingular local Jacobian
are required; exhaustion raises `TransportFailure`. This is a local root
qualification, not a theorem of global uniqueness for arbitrary material data.
"""
function bounded_transport_root(
    f::F,
    x0::S;
    tolerance = 5e-13,
    maxiters = 60,
    lower = zero(x0),
    admissible::A = x->true,
    scale = nothing,
) where {F,S<:StaticVector,A}
    x::S=x0
    for iter = 0:maxiters
        r=f(x)
        e=_residual_norm(r, scale)
        isfinite(e) || throw(
            TransportFailure(:nonfinite_local_residual, "local residual is not finite"),
        )
        linear=_equilibrated_jacobian(_local_jacobian(f, x))
        step=try
            (linear.matrix\(r ./ linear.rows)) ./ linear.columns
        catch
            throw(
                TransportFailure(
                    :singular_interface,
                    "local physical root has a singular Jacobian",
                ),
            )
        end
        all(isfinite, step) ||
            throw(TransportFailure(:singular_interface, "local correction is not finite"))
        if e<=tolerance
            inverse=try
                inv(linear.matrix)
            catch
                throw(
                    TransportFailure(
                        :singular_interface,
                        "local physical root has no finite inverse",
                    ),
                )
            end
            condition=opnorm(linear.matrix, Inf)*opnorm(inverse, Inf)
            isfinite(condition) && condition*eps(Float64)<=1/64 || throw(
                TransportFailure(
                    :ill_conditioned_local_root,
                    "equilibrated local Jacobian cannot resolve its implicit derivative in Float64",
                ),
            )
            maximum(abs, step)<=sqrt(tolerance)*max(1.0, maximum(abs, x)) || throw(
                TransportFailure(
                    :unresolved_local_root,
                    "small residual does not resolve the interface state",
                ),
            )
            return (x = x, linear = linear, iterations = iter, residual = e)
        end
        α=one(eltype(x))
        for j in eachindex(x)
            step[j]>0 && (α=min(α, (x[j]-lower[j])/step[j]))
        end
        α=min(α, 2max(maximum(abs, x), 1.0)/max(maximum(abs, step), eps(Float64)))
        accepted=false
        for backtrack = 1:40
            candidate=x-α*step
            if all(candidate .>= lower) && admissible(candidate)
                er=_residual_norm(f(candidate), scale)
                if er<=tolerance || er<(1-1e-4α)*e
                    x=candidate
                    accepted=true
                    break
                end
            end
            α/=2
        end
        accepted || throw(
            TransportFailure(
                :interface_line_search,
                "no decreasing nonnegative Newton step; residual=$e",
            ),
        )
    end
    throw(
        TransportFailure(
            :interface_iterations,
            "local solve exceeded $maxiters iterations",
        ),
    )
end

"""
    bracketed_transport_start(f, x0, k, ends; lower, admissible, tolerance)

A start for [`bounded_transport_root`](@ref) where equation `k` of `f` rises
through its root in unknown `k`: that unknown is held, the others are solved
at it from `x0`, and equation `k` alone is bracketed and reduced to
`tolerance` by a regula falsi whose bracket halves at least every third
iteration. The bracket is `ends`, in either order; where the root lies below
them its lower end is `lower[k]`, and where it lies above them the upper end
is doubled until it holds the root. The start carries no qualification of its
own. A solve of the other unknowns that fails raises its `TransportFailure`,
and so does a function whose equation `k` changes sign nowhere on the
extended bracket (`:unbracketed_interface`).
"""
function bracketed_transport_start(
    f::F,
    x0::S,
    k::Int,
    ends;
    lower,
    admissible::A,
    tolerance,
) where {F,S<:StaticVector,A}
    rest=deleteat(lower, k)
    # The other unknowns at the held one `p`, from the start `w`, and equation
    # `k` there. It assigns no variable of the body below: a name assigned in
    # both would be one boxed variable, and the start would lose its type.
    function held(p, w)
        root=bounded_transport_root(
            y->deleteat(f(insert(y, k, p)), k),
            w;
            lower = rest,
            admissible = y->admissible(insert(y, k, p)),
            tolerance,
        )
        z=insert(root.x, k, p)
        return z, f(z)[k]
    end
    a, b=minmax(ends...)
    xa, ra=held(a, deleteat(x0, k))
    if ra>0
        b, xb, rb=a, xa, ra
        a=lower[k]
        xa, ra=held(a, deleteat(xb, k))
    else
        xb, rb=held(b, deleteat(xa, k))
        for _ = 1:60
            rb<0 || break
            a, xa, ra=b, xb, rb
            b*=2
            xb, rb=held(b, deleteat(xb, k))
        end
    end
    ra<=0<=rb || throw(
        TransportFailure(:unbracketed_interface, "no bracket of the held unknown's root"),
    )
    abs(ra)<=tolerance && return xa
    abs(rb)<=tolerance && return xb
    x=xb
    side=0
    for iter = 1:200
        c=iter%3==0 ? (a+b)/2 : (a*rb-b*ra)/(rb-ra)
        a<c<b || (c=(a+b)/2)
        a<c<b || break
        x, r=held(c, deleteat(x, k))
        abs(r)<=tolerance && break
        if r>0
            b, rb=c, r
            side==1 && (ra/=2)
            side=1
        else
            a, ra=c, r
            side==-1 && (rb/=2)
            side=-1
        end
    end
    return x
end

# Differentiate the converged equations, never the stopping criterion or the
# sequence of damped iterates. This also handles an exact initial root.
@inline function implicit_transport_root(f::F, root::Q) where {F,Q}
    residual=f(root.x)
    linear=root.linear
    correction=-(linear.matrix\(residual ./ linear.rows)) ./ linear.columns
    return root.x+map(z->z-primal(z), correction)
end

@inline _primal_coefficients(c) = map(x->x isa StaticVector ? map(primal, x) : primal(x), c)

@inline function _interface_halves(offset, base, pl, pr, Tl, Tr, Ts, dl, dr, cl, cr)
    ps=base+offset
    left=_pore_half_flux(
        pl,
        ps,
        Tl,
        Ts,
        Tl,
        dl,
        cl.K,
        cl.t,
        cl.mob,
        (pl-base)-offset,
        _pressure_difference(pl, base, -offset),
    )
    right=_pore_half_flux(
        ps,
        pr,
        Ts,
        Tr,
        Tr,
        dr,
        cr.K,
        cr.t,
        cr.mob,
        (base-pr)+offset,
        _pressure_difference(base, pr, offset),
    )
    return left, right
end

# Whether a half cell with coefficients `c` passes no species at all.
@inline _conducts_no_gas(c) = primal(c.mob)==0 && all(K->primal(K)==0, c.K)

@inline _blocked_species(cl, cr, j) =
    primal(cl.K[j])==0 && primal(cr.K[j])==0 && primal(cl.mob)==0 && primal(cr.mob)==0

function _interface_residual(
    offset::StaticVector{N},
    base,
    pl,
    pr,
    Tl,
    Tr,
    Ts,
    dl,
    dr,
    cl,
    cr,
    pressure_scale,
) where {N}
    left, right=_interface_halves(offset, base, pl, pr, Tl, Tr, Ts, dl, dr, cl, cr)
    # A blocked species has no continuity equation. The base pressure is the
    # distance-weighted state; zero offset pins its unobservable value. Both
    # rows take the mismatch's type, which carries any state derivative.
    return SVector{N}(
        ntuple(Val(N)) do j
            mismatch=left.n[j]-right.n[j]
            _blocked_species(cl, cr, j) ? offset[j]/pressure_scale+zero(mismatch) :
            mismatch
        end,
    )
end

"""
    lumped_interface_flux(pl,pr,Tl,Tr,dl,dr,cl,cr)

The analytic flux through two half cells whose gas species share one wall
coefficient and no molecular resistance; see [`interface_flux`](@ref).
"""
@inline function lumped_interface_flux(pl, pr, Tl, Tr, dl, dr, cl, cr)
    Ts=(dr*Tl+dl*Tr)/(dl+dr)
    return _lumped_interface(pl, pr, Tl, Tr, Ts, dl, dr, cl.K[1], cr.K[1], cl.mob, cr.mob)
end

"""
    interface_flux(pl,pr,Tl,Tr,dl,dr,cl,cr)

Match total molar species flux through two half cells. Coefficients contain
`K` (gas species only), `t` and Darcy `mob`. The common interface temperature
is `(dr*Tl+dl*Tr)/(dl+dr)`. Each half's Darcy flux carries its donor's
composition at the half's mean pressure, a downstream end below vacuum taken
at zero: the isothermal viscous flux of an ideal gas through the half,
`mob (P_up² − P_down²)/(2 R T d)`. The lumped and pure-gas cases have an
analytic positive quadratic root. Where exactly one half conducts no gas (every wall
coefficient and the mobility zero), the face passes none: the flux is the
closed half's from the open cell's state, zero with the derivatives of its
coefficients, and the interface pressure is the open cell's. Other cases use
a scaled, nonnegative local solve and the implicit-function derivative;
failures are explicit.
"""
function interface_flux(
    pl::StaticVector{N},
    pr::StaticVector{N},
    Tl,
    Tr,
    dl,
    dr,
    cl,
    cr,
) where {N}
    if N==1 || (
        primal(cl.t)==0 &&
        primal(cr.t)==0 &&
        all(==(cl.K[1]), cl.K) &&
        all(==(cr.K[1]), cr.K)
    )
        return lumped_interface_flux(pl, pr, Tl, Tr, dl, dr, cl, cr)
    end
    Ts=(dr*Tl+dl*Tr)/(dl+dr)
    # At complete vacuum the collective and viscous terms are second order.
    # The linear wall continuation carries the exact finite state Jacobian.
    if primal(sum(pl)+sum(pr))==0
        linearL=cl.K/(R_GAS*Tl*dl)
        linearR=cr.K/(R_GAS*Tr*dr)
        n=map(
            (a, b, l, r)->primal(a+b)==0 ? zero(l+r) : a*b/(a+b)*(l-r),
            linearL,
            linearR,
            pl,
            pr,
        )
        p=map(
            (a, b, l, r)->primal(a+b)==0 ? (dr*l+dl*r)/(dl+dr) : (a*l+b*r)/(a+b),
            linearL,
            linearR,
            pl,
            pr,
        )
        return (n = n, p = p, iterations = 0, residual = 0.0)
    end
    # A closed half beside an open one: the open half carries no flux, so the
    # interface stands at the open cell's state, and the closed half's flux
    # from there is zero with the derivatives of its coefficients.
    closedl, closedr=_conducts_no_gas(cl), _conducts_no_gas(cr)
    if closedl!=closedr
        half =
            closedr ? pore_half_flux(pl, pr, Ts, Tr, Tr, dr, cr.K, cr.t, cr.mob) :
            pore_half_flux(pl, pr, Tl, Ts, Tl, dl, cl.K, cl.t, cl.mob)
        p=convert(typeof(half.n), closedr ? pl : pr)
        return (n = half.n, p = p, iterations = 0, residual = 0.0)
    end
    l, r=map(primal, pl), map(primal, pr)
    tl, tr, dL, dR=primal(Tl), primal(Tr), primal(dl), primal(dr)
    ts=(dR*tl+dL*tr)/(dL+dR)
    cL, cR=_primal_coefficients(cl), _primal_coefficients(cr)
    pscale=max(sum(l), sum(r))
    # This interpolation preserves an identical state exactly; multiplying
    # both absolute pressures by distances can manufacture an ulp-sized jump.
    base=l+(dL/(dL+dR))*(r-l)
    guess=zero(base)
    initialL, initialR=_interface_halves(guess, base, l, r, tl, tr, ts, dL, dR, cL, cR)
    # Scaling tracks transmitted flux, rather than K*P, at strong isobaric
    # coupling. Offsets retain small pressure jumps without adding them to P.
    initialscales=_interface_flux_scales(initialL.gross, initialR.gross, cL, cR)
    firstroot=_solve_interface_at_scale(
        base,
        l,
        r,
        tl,
        tr,
        ts,
        dL,
        dR,
        cL,
        cR,
        initialscales,
        pscale,
        guess,
    )
    matchedL, matchedR=_interface_halves(
        firstroot.x*pscale,
        base,
        l,
        r,
        tl,
        tr,
        ts,
        dL,
        dR,
        cL,
        cR,
    )
    scales=_interface_flux_scales(matchedL.gross, matchedR.gross, cL, cR)
    root=_solve_interface_at_scale(
        base,
        l,
        r,
        tl,
        tr,
        ts,
        dL,
        dR,
        cL,
        cR,
        scales,
        pscale,
        firstroot.x,
    )
    f=z->_interface_residual(z*pscale, base, pl, pr, Tl, Tr, Ts, dl, dr, cl, cr, pscale)
    offset=implicit_transport_root(f, root)*pscale
    ps=base+offset
    left, right=_interface_halves(offset, base, pl, pr, Tl, Tr, Ts, dl, dr, cl, cr)
    nl, nr=left.n, right.n
    mismatch=maximum(abs, map(primal, nl-nr))
    fluxscale=max(maximum(abs, map(primal, nl)), maximum(abs, map(primal, nr)))
    mismatch<=1e-8*fluxscale || throw(
        TransportFailure(
            :unresolved_flux_continuity,
            "the two half paths do not match within 1e-8 of the transmitted flux; the interface is unresolved in Float64",
        ),
    )
    return (n = (nl+nr)/2, p = ps, iterations = root.iterations, residual = root.residual)
end

# How closely each continuity equation must hold: to the solve's tolerance
# times the gross size of its species flux, the sum of the magnitudes of its
# wall, collective and advective terms. The matched fluxes are then exact for
# terms perturbed by that fraction. For most species the gross size is the
# transmitted flux. Where the terms nearly cancel, as for a uniform trace
# carried one way by the diffusive total flux and the other by Darcy flow,
# Float64 cannot resolve the net flux relative to itself, and it holds only to
# that absolute level. No closer than floatmin: a subnormal flux has lost its
# relative precision, so its continuity is resolved absolutely at that level.
# A blocked species' equation is already dimensionless.
@inline function _interface_flux_scales(left::StaticVector{N}, right, cl, cr) where {N}
    raw=max.(left, right)
    common=maximum(raw)
    return SVector{N}(
        ntuple(Val(N)) do j
            _blocked_species(cl, cr, j) ? 1.0 :
            raw[j]==0 ? (common==0 ? 1.0 : common) : max(raw[j], floatmin(Float64))
        end,
    )
end
@inline function _solve_interface_at_scale(
    base,
    l,
    r,
    tl,
    tr,
    ts,
    dl,
    dr,
    cl,
    cr,
    scales,
    pscale,
    guess,
)
    f=z->_interface_residual(z*pscale, base, l, r, tl, tr, ts, dl, dr, cl, cr, pscale)
    # Division in the normalized lower bound and reconstruction can round in
    # opposite directions. Qualify the physical pressures themselves as well.
    admissible=z->all(base+z*pscale .>= 0)
    return bounded_transport_root(
        f,
        guess;
        lower = -base/pscale,
        admissible,
        tolerance = 2e-10,
        scale = scales,
    )
end
