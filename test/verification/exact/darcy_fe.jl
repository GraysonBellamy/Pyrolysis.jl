# =============================================================================
# Reference solution: steady Darcy flow through a slab shrunk along its depth
# =============================================================================
#
# A slab that fills [0, W] × [0, H] shrinks along z alone, each column of it in
# proportion to its height: the point (X, Z) moves to (X, Z h(X)). Its
# permeability is ρ times as large along the grain as across it, and the grain,
# along x before the slab shrinks, is carried by it: at the point that came from
# (X, Z) it lies along
#
#     e ∝ (1, Z h′(X)),
#
# the map's gradient applied to (1, 0), so it runs along the rows of the shrunk
# slab. The steady flow of one ideal gas at a uniform temperature through it
# obeys an equation linear in p² (exact/darcy_series.jl), which in units of the
# source and of the permeability across the grain is
#
#     −∇·(K̂ ∇u) = g,   K̂ = ρ e eᵀ + e⊥ e⊥ᵀ,
#
# u [m²] zero on the open sides and its flux zero through the sealed ones: with
# the source S g [kg/(m³·s)] and K⊥ = κ⊥ M/(2 μ R T), p² = p₀² + u S/K⊥.
#
# No closed form is known where h varies. `darcy_fe` solves it by bilinear
# finite elements on the shrunk image of a uniform mesh, with 2 × 2 Gauss points
# per element and the tensor K̂ formed at each of them from the exact h and h′.
# Its elements share neither the fluxes nor the frames of a finite-volume scheme.

using LinearAlgebra: Symmetric, cholesky
using SparseArrays: sparse

"""
    ShrunkSlab(; W, H, height, slope)

The slab `[0, W] × [0, H]` [m] shrunk by the map `(X, Z) ↦ (X, Z height(X))`,
with `slope` the derivative of `height` [1/m].
"""
Base.@kwdef struct ShrunkSlab{F,G}
    W::Float64
    H::Float64
    height::F
    slope::G
end

"""
    darcy_fe(slab::ShrunkSlab, nx, nz; ratio, source, open_ends, open_top)
        -> (; u, peak, left, right, quarters, total)

The bilinear finite-element solution of `−∇·(K̂ ∇u) = g` on `nx × nz` elements
of the shrunk slab, the permeability along the grain `ratio` times the one across
it and the grain convected by the slab's map from the x axis. `source(X, Z)` is
`g` at the point that came from `(X, Z)`; `open_ends` opens both ends and
`open_top` the top (`u = 0`), and every other side is sealed.

`u[i, j]` [m²] is the value at the node of the reference position
`((i − 1) W/nx, (j − 1) H/nz)` and `peak` the largest. `total` [m²] is the
outflow over the open sides, which the elements make equal to the integral of
the source; `left`, `right` and `quarters` are the shares of it that leave
through each end and through each quarter of the top from the left, from the
reactions at the held nodes: that of a corner between an open end and an open
top is halved between them, that of a node between two quarters between the two.
"""
function darcy_fe(slab::ShrunkSlab, nx, nz; ratio, source, open_ends, open_top)
    (; W, H, height, slope) = slab
    node(i, j) = i + (j - 1) * (nx + 1)
    n_nodes = (nx + 1) * (nz + 1)
    dX, dZ = W / nx, H / nz
    z = [(j - 1) * dZ * height((i - 1) * dX) for i = 1:(nx+1), j = 1:(nz+1)]
    gauss = (0.5 - 1 / (2 * sqrt(3)), 0.5 + 1 / (2 * sqrt(3)))
    rows, cols, vals = Int[], Int[], Float64[]
    foreach(v -> sizehint!(v, 16 * nx * nz), (rows, cols, vals))
    load = zeros(n_nodes)
    A_e = zeros(4, 4)
    for j = 1:nz, i = 1:nx
        corners = (node(i, j), node(i + 1, j), node(i, j + 1), node(i + 1, j + 1))
        z_e = (z[i, j], z[i+1, j], z[i, j+1], z[i+1, j+1])
        fill!(A_e, 0.0)
        for s in gauss, t in gauss
            # The shape functions on the unit square and their derivatives. An
            # element's sides are vertical, so x depends on s alone.
            N = ((1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t)
            N_s = (t - 1, 1 - t, -t, t)
            N_t = (s - 1, -s, 1 - s, s)
            z_s, z_t = sum(N_s .* z_e), sum(N_t .* z_e)
            N_x = (N_s .- N_t .* (z_s / z_t)) ./ dX
            N_z = N_t ./ z_t
            weight = dX * z_t / 4
            X, Z = (i - 1 + s) * dX, (j - 1 + t) * dZ
            tilt = Z * slope(X)
            K_xx = (ratio + tilt^2) / (1 + tilt^2)
            K_zz = (ratio * tilt^2 + 1) / (1 + tilt^2)
            K_xz = (ratio - 1) * tilt / (1 + tilt^2)
            for b = 1:4
                flux_x = K_xx * N_x[b] + K_xz * N_z[b]
                flux_z = K_xz * N_x[b] + K_zz * N_z[b]
                for a = 1:4
                    A_e[a, b] += weight * (N_x[a] * flux_x + N_z[a] * flux_z)
                end
            end
            g = source(X, Z)
            for a = 1:4
                load[corners[a]] += weight * g * N[a]
            end
        end
        for b = 1:4, a = 1:4
            push!(rows, corners[a])
            push!(cols, corners[b])
            push!(vals, A_e[a, b])
        end
    end
    A = sparse(rows, cols, vals, n_nodes, n_nodes)

    on_end(i) = open_ends && (i == 1 || i == nx + 1)
    on_top(j) = open_top && j == nz + 1
    held = vec([on_end(i) || on_top(j) for i = 1:(nx+1), j = 1:(nz+1)])
    free = findall(!, held)
    u = zeros(n_nodes)
    u[free] = cholesky(Symmetric(A[free, free])) \ load[free]

    outflow = load - A * u
    total = sum(outflow[held])
    left = right = 0.0
    quarters = zeros(4)
    for j = 1:(nz+1), i = 1:(nx+1)
        share = outflow[node(i, j)] / total
        to_end = on_end(i) ? (on_top(j) ? 0.5 : 1.0) : 0.0
        i == 1 && (left += to_end * share)
        i == nx + 1 && (right += to_end * share)
        on_top(j) || continue
        place = 4 * (i - 1) / nx
        for quarter in (ceil(Int, place), floor(Int, place) + 1)
            quarters[clamp(quarter, 1, 4)] += (1 - to_end) * share / 2
        end
    end
    return (;
        u = reshape(u, nx + 1, nz + 1),
        peak = maximum(u),
        left,
        right,
        quarters = Tuple(quarters),
        total,
    )
end
