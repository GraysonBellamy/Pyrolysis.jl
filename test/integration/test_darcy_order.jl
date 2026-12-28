"""
Darcy flow on a line converges at second order whatever the pressure rise. A
slab of height H, sealed below and open above to a reservoir at P0, holds one
gas under a uniform mass source S; its steady state, by Newton on the gas rows
with the package's residual and coloured Jacobian (every other unknown held),
is compared with the exact solution p² = P0² + S (H² − z²)/(2K′),
K′ = κ M/(2 μ R T). Each half cell carries its gas at its mean pressure, so
the order holds at rises of the ambient pressure from 1e-4 to 1e-1, in both
energy forms.
"""

using Test
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly: residual!, VolumetricSources
using Pyrolysis.ColoredJacobian: jac_prototype, jacobian!
using Pyrolysis.Integration: setup

const _R = Pyrolysis.Materials.R_GAS
const _T0, _P0, _M, _MU, _PHI, _KAPPA, _H = 300.0, 1e5, 0.029, 2e-5, 0.5, 1e-12, 0.01
const _KP = _KAPPA*_M/(2*_MU*_R*_T0)
_ξgas(P) = _PHI*P*_M/(_R*_T0)

function _darcy_line(n)
    material = Material(
        name = :darcy_line,
        gas_viscosity = _MU,
        components = (
            SolidComponent(
                :matrix;
                ρ = 400.0,
                φ = _PHI,
                c = 1200.0,
                k = 0.2,
                κ = _KAPPA,
                λ = 0.0,
            ),
            GaseousComponent(:gas; M = _M, c = 1000.0, k = 0.03),
        ),
    )
    reservoir = AmbientGasBC(
        GasReservoir(P = _P0, T = _T0, mole_fractions = (gas = 1.0,));
        film = nothing,
    )
    return PyrolysisProblem(
        mesh = uniform_mesh(_H, n),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
            mass = (top = reservoir, bottom = ImpermeableBC()),
        ),
        T_initial = z->_T0,
        ξ_initial = [z->400.0, z->_ξgas(_P0)],
        tspan = (0.0, 1.0),
    )
end

# The steady state from the pores at P0: Newton on the gas rows until its
# update reaches round-off. Returns the cell pressures and the last update.
function _steady_pressures(cp)
    layout, s = cp.def.layout, cp.def.setup
    rows = [mass_index(layout, i, 2) for i = 1:n_cells(layout)]
    u = copy(cp.u0)
    for i = 1:n_cells(layout)
        u[rows[i]] = _ξgas(_P0)*s.reference.volume[i]
        m = ntuple(j->u[mass_index(layout, i, j)], n_components(layout))
        u[energy_index(layout, i)] = energy_state_value(energy_state(layout), s, _T0, m, i)
    end
    du = zeros(length(u))
    J = jac_prototype(cp.jacobian)
    last = Inf
    for _ = 1:25
        residual!(du, u, cp.def, 0.0, cp.ws)
        jacobian!(J, cp.jacobian, u, 0.0)
        δ = J[rows, rows]\du[rows]
        u[rows] .-= δ
        update = maximum(abs, δ)/maximum(abs, view(u, rows))
        update>=last && update<1e-13 && break
        last = update
        last<4e-16 && break
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    return (
        P = copy(cp.ws.derived.P),
        z = [c[1] for c in cp.ws.derived.geometry.cell_center],
        V = s.reference.volume,
        update = last,
    )
end

_orders(e) = [log2(e[k-1]/e[k]) for k = 2:length(e)]

@testset "Darcy flow on a line is second order at every pressure rise" begin
    cells = (8, 16, 32, 64)
    for energy in (:temperature, :enthalpy), rise in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1)
        S = (((1+rise)*_P0)^2-_P0^2)*2_KP/_H^2
        exact(z) = sqrt(_P0^2+S*(_H^2-z^2)/(2_KP))
        L2, Linf = Float64[], Float64[]
        for n in cells
            cp = setup(
                _darcy_line(n);
                use_ale = false,
                energy_state = energy,
                sources = VolumetricSources((x, t)->(0.0, S), nothing),
            )
            st = _steady_pressures(cp)
            @test st.update<1e-13
            e = st.P .- exact.(st.z)
            push!(L2, sqrt(sum(e .^ 2 .* st.V)/sum(st.V))/(rise*_P0))
            push!(Linf, maximum(abs, e)/(rise*_P0))
        end
        for o in (_orders(L2)[(end-1):end]..., _orders(Linf)[(end-1):end]...)
            @test 1.9<o<2.1
        end
    end
end
