# ============================================================================
# Kernel contributions
# ============================================================================

"""
	Kernel

A physics kernel. [`contribute!`](@ref) adds its face fluxes and cell sources
to a [`Contributions`](@ref) buffer, reading only the derived state, the mesh
topology and metrics, the material and the boundary conditions it holds; it
never reads the state vector, the row derivatives or another kernel's output
except through the buffer, in the order the assembler fixes.
"""
abstract type Kernel end

"""
	Contributions{NC,T}

What the kernels return, with the derived state's element type `T`:

- `F_mass`: mass flux of every component per unit face area along the face
  normal (`NC × n_faces`) [kg/(m²·s)]
- `F_energy`: energy flux per unit face area along the face normal — conduction
  and the enthalpy carried by the mass fluxes (`n_faces`) [W/m²]
- `S_mass`: cell mass source of every component from the reactions and the
  phase changes, `ωᵢⱼ Vᵢ` (`NC × n_cells`) [kg/s]
- `S_energy`: cell energy source — the heat of the reactions and the phase
  changes and absorbed radiation, without the formation term (`n_cells`) [W]
- `θ`: cell strain rate (`n_cells`) [1/s]
- `M_flux`: the face-flux part of every mass rate, `−Σ_f σ_if F_f A_f`
  (`NC × n_cells`) [kg/s], filled by the assembler
- `T_face`: face temperatures (`n_faces`) [K]: on a boundary face the surface
  temperature of its energy balance
- `r_radiation`: the residual of every radiation row, row `k` of face `f` at
  `r_radiation[k, f]` (`R × n_faces`) [W/m²]
- `r_velocity`: the residual of the algebraic row of every node velocity
  component (`D · n_nodes`, the components of every node in turn), written
  by the mesh closure
- `r_multiplier`: the residual of the algebraic row of every cell's closure
  multiplier (`n_cells`), written by the mesh closure
- `F_carried`: flux of the conversion-history pair `G`, `M` per unit face area
  along the face normal (`2 × n_faces`) [kg/(m²·s)]
- `S_carried`: cell source of the history pair (`2 × n_cells`) [kg/s]
- `gradient`: the cell temperature gradients of the conduction kernel
  (`D × n_cells`) [K/m], which the thermal boundary kernel reads (`D ≥ 2`;
  unwritten and unread in the two-point form, [`TwoPoint`](@ref))
- `axis_conductivity`: the unfloored conductivity of every cell along each of
  the three material axes (`3 × n_cells`) [W/(m·K)], which the conduction
  kernel writes and the thermal boundary kernel reads where they hold the
  material's frames ([`FaceFrames`](@ref), in either form, or
  [`ConvectedFrames`](@ref)); no rows otherwise
- `axis_transport`: the gas transport coefficients of every cell along each of
  the three material axes (per axis the wall coefficient of every gas, the
  molecular resistance, the Darcy mobility and the unfloored conductivity:
  `3 (NG + 3) × n_cells`), which the gas transport kernel writes where it
  holds the material's frames ([`transport_rows`](@ref)); no rows otherwise
- `p_surface`: the surface partial pressure of every gas component at a boundary
  face that exchanges gas (`NC × n_faces`) [Pa]; `surface_pressure_raw` their
  total before the trial-state guard, which the domain test reads
- `darcy_velocity`: the Darcy velocity along the face normal there [m/s]
- `boundary_enthalpy`, `boundary_heat`: per unit boundary face area the outward
  enthalpy of the gas and the heat into the material [W/m²]
- `surface_residual`, `surface_iterations`: the residual and the iterations of
  the face's coupled surface solve

`rates`, `heats` and `species` are per-cell scratch of the reaction kernel.
"""
struct Contributions{NC,T}
    F_mass::Matrix{T}
    F_energy::Vector{T}
    S_mass::Matrix{T}
    S_energy::Vector{T}
    θ::Vector{T}
    M_flux::Matrix{T}
    T_face::Vector{T}
    r_radiation::Matrix{T}
    r_velocity::Vector{T}
    r_multiplier::Vector{T}
    F_carried::Matrix{T}
    S_carried::Matrix{T}
    gradient::Matrix{T}
    rates::Vector{T}
    heats::Vector{T}
    species::Vector{T}
    p_surface::Matrix{T}
    darcy_velocity::Vector{T}
    surface_residual::Vector{Float64}
    surface_iterations::Vector{Int}
    boundary_enthalpy::Vector{T}
    boundary_heat::Vector{T}
    surface_pressure_raw::Vector{T}
    axis_conductivity::Matrix{T}
    axis_transport::Matrix{T}
end

"""
	Contributions{T}(NC, NR, n_cells, n_faces, n_nodes, D = 1; radiation_rows = 0,
	                 axis_rows = 0, transport_rows = 0)

Zero-filled contribution buffers for a `D`-dimensional mesh with
`radiation_rows` radiation rows per face, `axis_rows` rows per cell of
conductivities along the material axes ([`axis_rows`](@ref)) and
`transport_rows` rows per cell of gas transport coefficients along them
([`transport_rows`](@ref)).
"""
function Contributions{T}(
    NC::Int,
    NR::Int,
    n_cells::Int,
    n_faces::Int,
    n_nodes::Int,
    D::Int = 1;
    radiation_rows::Int = 0,
    axis_rows::Int = 0,
    transport_rows::Int = 0,
) where {T}
    return Contributions{NC,T}(
        zeros(T, NC, n_faces),
        zeros(T, n_faces),
        zeros(T, NC, n_cells),
        zeros(T, n_cells),
        zeros(T, n_cells),
        zeros(T, NC, n_cells),
        zeros(T, n_faces),
        zeros(T, radiation_rows, n_faces),
        zeros(T, D * n_nodes),
        zeros(T, n_cells),
        zeros(T, 2, n_faces),
        zeros(T, 2, n_cells),
        zeros(T, D, n_cells),
        zeros(T, NR),
        zeros(T, NR),
        zeros(T, NC),
        zeros(T, NC, n_faces),
        zeros(T, n_faces),
        zeros(n_faces),
        zeros(Int, n_faces),
        zeros(T, n_faces),
        zeros(T, n_faces),
        zeros(T, n_faces),
        zeros(T, axis_rows, n_cells),
        zeros(T, transport_rows, n_cells),
    )
end

"""
	reset!(c::Contributions) -> c

Zero every flux and source before the kernels run.
"""
function reset!(c::Contributions)
    fill!(c.p_surface, zero(eltype(c.p_surface)))
    fill!(c.darcy_velocity, zero(eltype(c.darcy_velocity)))
    fill!(c.surface_residual, 0.0)
    fill!(c.surface_iterations, 0)
    fill!(c.boundary_enthalpy, zero(eltype(c.boundary_enthalpy)))
    fill!(c.boundary_heat, zero(eltype(c.boundary_heat)))
    fill!(c.surface_pressure_raw, zero(eltype(c.surface_pressure_raw)))
    fill!(c.F_mass, zero(eltype(c.F_mass)))
    fill!(c.F_energy, zero(eltype(c.F_energy)))
    fill!(c.S_mass, zero(eltype(c.S_mass)))
    fill!(c.S_energy, zero(eltype(c.S_energy)))
    fill!(c.θ, zero(eltype(c.θ)))
    fill!(c.r_radiation, zero(eltype(c.r_radiation)))
    fill!(c.r_velocity, zero(eltype(c.r_velocity)))
    fill!(c.r_multiplier, zero(eltype(c.r_multiplier)))
    fill!(c.F_carried, zero(eltype(c.F_carried)))
    fill!(c.S_carried, zero(eltype(c.S_carried)))
    return c
end

"""
	contribute!(c, kernel, ds, topology, material, t)

Add `kernel`'s fluxes and sources at the derived state `ds` and time `t` to `c`.
"""
function contribute! end

"""
	find_kernel(K, kernels::Tuple) -> Union{K,Nothing}

The first kernel of type `K` in `kernels`, or `nothing`; resolved at compile
time from the tuple's type.
"""
@inline find_kernel(::Type{K}, ::Tuple{}) where {K} = nothing
@inline find_kernel(::Type{K}, kernels::Tuple) where {K} =
    first(kernels) isa K ? first(kernels) : find_kernel(K, Base.tail(kernels))
