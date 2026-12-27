"""
    GasDiagnostics

Saved pore states and exact assembled boundary exchange. Gas arrays follow
`species`, in material order. Cell arrays have dimensions species × cells ×
times (porosity and total pressure: cells × times). Dead cells and absent live
boundaries report NaN. Vacuum fractions are zero. Boundary fluxes are outward,
area-weighted over the current live faces of each tag; Darcy velocity is [m/s],
the boundary half cell's `mob ΔP/d`, the velocity at the half's mean pressure;
species mass flux [kg/(m² s)], partial pressure [Pa], and energy flux [W/m²].
`heat` is positive inward at the reservoir control surface; `enthalpy` and
`energy` are positive outward, with energy = enthalpy − heat. `peclet` and
`numerical_diffusion` (faces × times) are the cell Péclet number of every
interior face and the conductivity the face adds to its gas enthalpy flux over
the face conductivity, from [`Kernels.face_peclet`](@ref): zero where the face
is resolved, positive where it is upwind; NaN on boundary faces, beside dead
cells and without gas transport. On a mesh of more than one dimension the
cell and face arrays are empty; the per-tag exchange series and the species'
totals remain. Those are, species × times, the live cells' `inventories` [kg],
their `production` by the reactions and phase changes [kg/s], and the mass the
live boundary faces let out (`escape`) and in (`ingress`) [kg/s].
`pressure_min` and `pressure_max` are the smallest and the largest pore
pressure of the derived state over the live cells at each saved time [Pa], on
every mesh, NaN where the material holds no gas. `orthogonality` is the
K-orthogonality defect of the gas transport at each saved time [rad], the
largest over the faces that carry gas of the angle between the direction the
transport coefficients carry gas along a face's normal and the line its
two-point flux is taken along ([`Kernels.gas_orthogonality`](@ref), over the
interior faces and [`Kernels.exchanging_faces`](@ref)): zero on a line with
gas transport, where both are the line itself, and NaN without gas transport.
`dropped_conductance` is, over the same faces, the largest share of a face's
gas conductance along the grain that its two-point flux leaves out at each
saved time ([`Kernels.dropped_conductance`](@ref)): zero on a line with gas
transport, NaN without it.
"""
struct GasDiagnostics
    species::Vector{Symbol}
    porosity::Matrix{Float64}
    pressure::Matrix{Float64}
    partial_pressure::Array{Float64,3}
    intrinsic_density::Array{Float64,3}
    mole_fraction::Array{Float64,3}
    mass_fraction::Array{Float64,3}
    boundary::Dict{Symbol,NamedTuple}
    inventories::Matrix{Float64}
    production::Matrix{Float64}
    escape::Matrix{Float64}
    ingress::Matrix{Float64}
    peclet::Matrix{Float64}
    numerical_diffusion::Matrix{Float64}
    pressure_min::Vector{Float64}
    pressure_max::Vector{Float64}
    orthogonality::Vector{Float64}
    dropped_conductance::Vector{Float64}
end
function GasDiagnostics(material, n, nf, nt, tags)
    species=[c.name for c in material.components if is_gas(c)]
    ng=length(species)
    boundary=Dict{Symbol,NamedTuple}(
        tag=>(;
            fluxes = fill(NaN, ng, nt),
            partial_pressure = fill(NaN, ng, nt),
            darcy_velocity = fill(NaN, nt),
            enthalpy = fill(NaN, nt),
            heat = fill(NaN, nt),
            energy = fill(NaN, nt),
            residual = fill(NaN, nt),
            iterations = zeros(Int, nt),
        ) for tag in tags
    )
    GasDiagnostics(
        species,
        fill(NaN, n, nt),
        fill(NaN, n, nt),
        (fill(NaN, ng, n, nt) for _ = 1:4)...,
        boundary,
        (zeros(ng, nt) for _ = 1:4)...,
        fill(NaN, nf, nt),
        fill(NaN, nf, nt),
        fill(NaN, nt),
        fill(NaN, nt),
        fill(NaN, nt),
        fill(NaN, nt),
    )
end
function _gas_diagnostics!(out::GasDiagnostics, k, def, ds::DerivedState{NC}, c) where {NC}
    mat=def.setup.material
    topo=def.setup.topology
    indices=gas_component_indices(mat.components)
    # Cell arrays only where the diagnostics hold them (a line).
    cells=size(out.porosity, 1)>0
    gas=!isempty(indices)
    for i = 1:n_cells(topo)
        ds.active[i] || continue
        if gas
            P=ds.P[i]
            out.pressure_min[k]=isnan(out.pressure_min[k]) ? P : min(out.pressure_min[k], P)
            out.pressure_max[k]=isnan(out.pressure_max[k]) ? P : max(out.pressure_max[k], P)
        end
        if cells
            p=pore_state(ntuple(j->ds.ξ⁺[j, i], Val(NC)), ds.T_trial[i], mat)
            out.porosity[i, k]=p.φ
            out.pressure[i, k]=p.P
            for (g, j) in enumerate(indices)
                out.partial_pressure[g, i, k]=p.p[j]
                out.intrinsic_density[g, i, k]=p.ρ[j]
                out.mole_fraction[g, i, k]=p.x[j]
                out.mass_fraction[g, i, k]=p.Y[j]
            end
        end
        for (g, j) in enumerate(indices)
            out.inventories[g, k]+=ds.m[j, i]
            out.production[g, k]+=c.S_mass[j, i]
        end
    end
    for (tag, b) in out.boundary
        faces=_live_faces(topo, ds.active, tag)
        isempty(faces) && continue
        A=sum(ds.geometry.face_area[f] for f in faces)
        wt(f) = A>0 ? ds.geometry.face_area[f]/A : 1/length(faces)
        for (g, j) in enumerate(indices)
            b.fluxes[g, k]=sum(
                _outward_sign(topo, ds.active, f)*c.F_mass[j, f]*wt(f) for f in faces
            )
            b.partial_pressure[g, k]=sum(c.p_surface[j, f]*wt(f) for f in faces)
            for f in faces
                N=_outward_sign(topo, ds.active, f)*c.F_mass[j, f]*ds.geometry.face_area[f]
                out.escape[g, k]+=max(N, 0.0)
                out.ingress[g, k]+=max(-N, 0.0)
            end
        end
        b.darcy_velocity[k]=sum(c.darcy_velocity[f]*wt(f) for f in faces)
        b.enthalpy[k]=sum(c.boundary_enthalpy[f]*wt(f) for f in faces)
        b.heat[k]=sum(c.boundary_heat[f]*wt(f) for f in faces)
        b.energy[k]=sum(
            _outward_sign(topo, ds.active, f)*c.F_energy[f]*wt(f) for f in faces
        )
        b.residual[k]=maximum(c.surface_residual[f] for f in faces)
        b.iterations[k]=maximum(c.surface_iterations[f] for f in faces)
    end
    kernel=find_kernel(GasTransportKernel, def.kernels)
    kernel===nothing && return out
    out.orthogonality[k] =
        topo isa MeshTopology{1} ? 0.0 :
        gas_orthogonality(
            kernel,
            ds,
            topo;
            exchanging = exchanging_faces(
                find_kernel(ThermalBoundaryKernel, def.kernels),
                topo,
            ),
        ).largest
    _dropped_conductance!(out, k, kernel, def, ds, topo)
    size(out.peclet, 1)==0 && return out
    for f = 1:n_faces(topo)
        r=face_peclet(kernel, ds, topo, f)
        out.peclet[f, k]=r.peclet
        out.numerical_diffusion[f, k]=r.diffusion
    end
    return out
end

# Entry `k` of the dropped conductance: zero on a line, where every face's
# normal is the line of its flux.
_dropped_conductance!(out, k, kernel, def, ds, ::MeshTopology{1}) =
    (out.dropped_conductance[k] = 0.0; nothing)
function _dropped_conductance!(out, k, kernel, def, ds, topo::MeshTopology)
    exchanging = exchanging_faces(find_kernel(ThermalBoundaryKernel, def.kernels), topo)
    out.dropped_conductance[k] = dropped_conductance(kernel, ds, topo; exchanging).largest
    return nothing
end
