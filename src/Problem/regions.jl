# ============================================================================
# Regions and the interfaces between them
# ============================================================================

"""
	Region(; cells, ξ_initial = (;))

A region of a problem's mesh: the cells whose centre at the reference
positions `x` satisfies `cells(x)` (a number on a line, an `SVector` on a mesh
of more dimensions), and their initial concentrations [kg/m³] by component
name, each a number or a function of the position; a component the region
does not name starts at zero there. Every cell of the mesh lies in exactly
one region.

```julia
regions = (
    sample = Region(cells = z -> z > 0.012, ξ_initial = (virgin = 1190.0,)),
    board = Region(cells = z -> z <= 0.012, ξ_initial = (insulation = 260.0,)),
)
```
"""
struct Region{C,X<:NamedTuple}
    cells::C
    ξ_initial::X
end
Region(; cells, ξ_initial::NamedTuple = (;)) = Region(cells, ξ_initial)

"""
	Contact(a, b; conductance = Inf, gas = :open)

The interface between the regions named `a` and `b`: the interior faces
between a cell of one and a cell of the other, tagged with the interface's
name. Heat crosses it through the contact conductance `conductance`
[W/(m²·K)] in series with the two half cells (`Inf`, perfect contact, by
default); gas crosses it when `gas` is `:open` and not when `:sealed`. Faces
between two regions that no interface names are in perfect contact and open.
"""
struct Contact
    a::Symbol
    b::Symbol
    conductance::Float64
    gas::Symbol
end
function Contact(a::Symbol, b::Symbol; conductance::Real = Inf, gas::Symbol = :open)
    a === b &&
        throw(ArgumentError("a contact lies between two regions, not :$a and itself"))
    !isnan(conductance) && conductance > 0 || throw(
        ArgumentError("the contact conductance must be positive (Inf for perfect contact)"),
    )
    gas in (:open, :sealed) || throw(
        ArgumentError("the gas condition of a contact is :open or :sealed, not :$gas"),
    )
    return Contact(a, b, Float64(conductance), gas)
end

"""
	trivial_contact(contact) -> Bool

Whether the interface is in perfect contact and open, as faces between regions
without an interface are.
"""
trivial_contact(c::Contact) = isinf(c.conductance) && c.gas === :open

# The initial concentration of the component `name` at the position `x`: the
# region holding `x` gives it, zero where that region names none.
struct RegionComposition{R<:NamedTuple}
    regions::R
    name::Symbol
end
function (f::RegionComposition)(x)
    for r in values(f.regions)
        r.cells(x) || continue
        return _region_value(get(r.ξ_initial, f.name, 0.0), x)
    end
    throw(ArgumentError("the position $x lies in no region"))
end
_region_value(v::Real, x) = v
_region_value(v, x) = v(x)

# The region of every cell, from the cells' reference centres; every cell in
# exactly one region.
function _cell_regions(mesh, regions::NamedTuple)
    names = keys(regions)
    owner = zeros(Int, Meshes.n_cells(mesh.topology))
    for (i, x) in enumerate(cell_centers(mesh))
        for (k, r) in enumerate(values(regions))
            r.cells(x) || continue
            owner[i] == 0 || throw(
                ArgumentError(
                    "cell $i (centre $x) lies in the regions :$(names[owner[i]]) and :$(names[k])",
                ),
            )
            owner[i] = k
        end
        owner[i] == 0 && throw(ArgumentError("cell $i (centre $x) lies in no region"))
    end
    return owner
end

# The regions validated against the material, and one initial-concentration
# function per component composed from them.
function _region_compositions(material, regions::NamedTuple)
    isempty(regions) && throw(ArgumentError("regions names no region"))
    names = map(c -> c.name, material.components)
    for (rn, r) in pairs(regions)
        r isa Region ||
            throw(ArgumentError("region :$rn must be a Region, got $(typeof(r))"))
        for name in keys(r.ξ_initial)
            name in names || throw(
                ArgumentError(
                    "region :$rn gives an initial concentration of :$name, which is not " *
                    "a component of material $(material.name)",
                ),
            )
        end
    end
    return [RegionComposition(regions, name) for name in names]
end

# The mesh with the interior faces of each interface tagged with its name;
# `mesh` itself without interfaces.
function _interface_mesh(mesh, regions::NamedTuple, interfaces::NamedTuple)
    isempty(interfaces) && return mesh
    topo = mesh.topology
    rnames = keys(regions)
    reserved = Meshes.boundary_tags(topo)
    pairs_seen = Set{Tuple{Symbol,Symbol}}()
    for (name, c) in pairs(interfaces)
        c isa Contact ||
            throw(ArgumentError("interface :$name must be a Contact, got $(typeof(c))"))
        (name === :interior || name in reserved) && throw(
            ArgumentError(
                "interface :$name takes the name of a boundary tag or :interior; name it otherwise",
            ),
        )
        for r in (c.a, c.b)
            r in rnames ||
                throw(ArgumentError("interface :$name names :$r, which is no region"))
        end
        key = c.a < c.b ? (c.a, c.b) : (c.b, c.a)
        key in pairs_seen && throw(
            ArgumentError(
                "two interfaces lie between the regions :$(key[1]) and :$(key[2])",
            ),
        )
        push!(pairs_seen, key)
    end
    owner = _cell_regions(mesh, regions)
    tags = Vector{Union{Nothing,Symbol}}(nothing, Meshes.n_faces(topo))
    for f in eachindex(topo.faces)
        o, nb = topo.faces[f].cells
        (nb == 0 || owner[o] == owner[nb]) && continue
        ro, rn = rnames[owner[o]], rnames[owner[nb]]
        for (name, c) in pairs(interfaces)
            ((c.a, c.b) == (ro, rn) || (c.a, c.b) == (rn, ro)) && (tags[f] = name)
        end
    end
    for (name, c) in pairs(interfaces)
        any(==(name), tags) || throw(
            ArgumentError(
                "interface :$name: the regions :$(c.a) and :$(c.b) share no face",
            ),
        )
    end
    return Meshes.retag_interior(mesh, tags)
end
