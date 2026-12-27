# 6. Meshes and Geometry

The mesh is the spatial backbone of every Pyrolysis.jl simulation: it discretizes the
through-thickness coordinate `z` into the finite-volume cells whose component masses and
energy the solver integrates. A full solve runs on a **line**: a one-dimensional mesh of
cells stacked along `z`, together with a coordinate system and a cross-section measure
that turn node positions into face areas and cell volumes; a mesh of two
dimensions (a planar section, the meridian section of an axisymmetric body or a polar
cross-section) or of hexahedra runs conduction, reactions and gas transport, fixed or
moving with the solid (gas transport on a moving mesh of two dimensions whose nodes keep
to its columns; §6.8). The mesh holds geometry and
nothing else. It carries no component count and no initial state: the problem's
`T_initial` and `ξ_initial` are evaluated at the cell centres when `setup` builds the
problem the integrator runs (Chapter 7). For the
finite-volume discretization see Technical Reference §13; for the moving-mesh (ALE)
formulation, Technical Reference §11.

> **Coordinate convention (read this first).** Throughout Pyrolysis.jl, `z = 0` is the
> **back** face (boundary tag `:bottom` by default, the substrate side) and `z = L` is the
> **exposed surface** (tag `:top` by default). Heat enters from the top; a receding material recedes toward the
> back, whose node is pinned. Cell indices increase from the back (cell 1, next to `z = 0`)
> to the surface (cell `n`, next to `z = L`). The normal of an interior face points toward
> increasing `z`, and the normal of a boundary face points out of the domain.

---

## 6.1 The mesh in one dimension

![Nonuniform column with cell centres, node faces, outward boundary normals and equal-and-opposite owner/neighbour flux contributions.](../../assets/figures/01_mesh_anatomy.svg)

**Figure 1. Finite-volume mesh anatomy (schematic).** The pinned back is at `z = 0`; heat enters at the exposed face `z = L(t)`. In one dimension each node is a face. An interior flux is oriented from owner to neighbour and contributes equal and opposite extensive rates, so it cancels from the global balance. Widths are deliberately nonuniform. See Technical Reference §13.1 for the face convention and Figure 2 in §13.4 for the framework.

A line mesh consists of:

- **Nodes**, the points that bound the cells. A mesh of `n` cells has `n + 1` nodes at
  strictly increasing positions; node 1 sits at the back, node `n + 1` at the exposed
  surface.
- **Cells**, the finite-volume control volumes. Cell `i` lies between nodes `i` and `i + 1`,
  and its centre is the midpoint of the two. The solver carries, per cell, the mass of every
  component and an energy state (the temperature by default); the concentrations
  `ξ_{j,i} = m_{j,i}/V_i` and the temperature are derived from them in each evaluation.
- **Faces**, the points through which fluxes pass. In one dimension a face sits at a node,
  so there are also `n + 1` faces, face `f` at node `f`. Each face records its two cells,
  `(owner, neighbour)`: interior face `f` has owner `f − 1` and neighbour `f`; boundary
  face 1 is owned by cell 1 and tagged `:bottom` by default; boundary face `n + 1` is owned
  by cell `n` and tagged `:top` by default. Conduction and gas fluxes are evaluated at the
  faces, the boundary conditions on the tagged faces. An interior face carries the tag
  `:interior`, or the name of the interface between two regions it lies on (§7.1.4).

The mesh type is `Mesh{1}`. It holds two things:

- `mesh.topology`, a `MeshTopology`: the faces and cells above, the node count, the
  boundary tags (tag → face ids), the coordinate system, the cross-section measure `A₀`,
  the **pinned** nodes (whose velocity is zero; node 1 on every mesh the constructors build)
  and the **Lagrangian** nodes (which always move with the solid; none by default);
- `mesh.positions`, the reference node positions (one `SVector{1}` per node): the positions
  at which the initial conditions are evaluated and from which a moving mesh starts.

Every metric (face areas, face normals, cell volumes, cell centres) is computed from the
node positions by `Pyrolysis.Meshes.geometry!`, according to the coordinate system (§6.4).
For the default planar coordinates the volume of cell `i` is

```
V_i = A · (z_{i+1} − z_i)
```

with `A` the cross section. You never construct `Mesh` directly; you call one of the three
constructors of §6.2. `solve` and `setup` never modify the mesh you pass: they build their
own topology with the nodes the solve moves (§6.7) and carry the positions in the state.
See Technical Reference §13 for the cell, face and node layout and the operators built on it.

---

## 6.2 Creating a mesh

![Actual constructor coordinates for uniform, surface-refined, back-refined and layered meshes on one 7 mm scale, with a layer-interface node at 6 mm.](../../assets/figures/09_mesh_constructors.svg)

**Figure 9. Constructor comparison (actual coordinates).** Each mesh spans 7 mm with twelve cells. The stretched meshes use `stretch = 1.2` with opposite refined ends. The layered node list gives eight substrate cells over 6 mm and four coating cells over 1 mm, with a node exactly on the material interface. These modest cell counts make the geometry readable; they are not a resolution recommendation. The Julia generator saves the constructor coordinates as CSV.

Three mesh constructors build a line (`using Pyrolysis` makes them available):

| Function | Purpose |
|---|---|
| `uniform_mesh(L, n_cells; options...)` | Equal cell sizes `Δz = L / n_cells`. |
| `stretched_mesh(L, n_cells, stretch; stretch_from = :top, options...)` | Geometrically graded cells, finest at one end. |
| `line_mesh(x; ...)` | Nodes at any strictly increasing positions you give. |

All three return a `Mesh{1}` with the tags `:bottom` (at the first node) and `:top` (at the
last node) unless the `bottom` and `top` keywords name others, and node 1 pinned. The `options` of the first two are `line_mesh`'s keywords:

| Keyword | Default | Meaning |
|---|---|---|
| `coordinates` | `Planar()` | The coordinate system: `Planar()`, `Cylindrical()` or `Spherical()` (§6.4.1). |
| `cross_section` | `1.0`, `1.0`, `4π` | The cross-section measure `A₀`: the face area of a planar column [m²], the axial length of a cylinder [m], the solid angle of a sphere [sr] (§6.4.2). Must be finite and positive. |
| `bottom`, `top` | `:bottom`, `:top` | The tags of the first and last faces, any two different symbols other than `:interior`. No tag is required: the conditions are keyed by whatever tags the mesh has (§5.1), and the solution's surface and back series read `:top` and `:bottom` unless `solve` names other tags (§9.2). |
| `fixed` | `false` | Pin every node, so that the geometry never changes. |
| `lagrangian` | `Int[]` | The nodes that always move with the solid. |
| `material_axis` | `nothing` | The material axis the line runs along, `1`, `2` or `3`: a property given per axis (`PerAxis`, §3.3.4) takes its entry along it. A line that declares none takes no per-axis property. |

### 6.2.1 Uniform meshes

```julia
uniform_mesh(L::Real, n_cells::Integer; options...) -> Mesh{1}
```

Positional arguments:

- `L`, the thickness of the domain [m]: the nodes run from `z = 0` to `z = L`.
- `n_cells`, the number of cells, at least one.

A 1 cm slab with 100 cells:

```julia
using Pyrolysis

mesh = uniform_mesh(0.01, 100)    # L = 1 cm, 100 cells
```

A typical cone-calorimeter sample, 5.8 mm with 72 cells (0.08 mm per cell):

```julia
sample_thickness = 5.8e-3      # [m]
n_cells          = 72

mesh = uniform_mesh(sample_thickness, n_cells)
```

The node positions are `z_i = (i − 1)·Δz` with `Δz = L / n_cells`, so cell `i` occupies
`[(i − 1)Δz, iΔz]` and, in planar coordinates, every cell has the volume `V_i = A·Δz`. The
composition and temperature of the sample are not part of the mesh: they are the problem's
`ξ_initial` and `T_initial` (Chapter 7; Chapter 5, §5.10).

### 6.2.2 Stretched (graded) meshes

In a cone-calorimeter or fire-exposure problem the steepest temperature and reaction-rate
gradients are at the exposed surface, where the pyrolysis front lives. A graded mesh puts
small cells there and large cells deep in the cold substrate, giving the same accuracy for
fewer cells.

```julia
stretched_mesh(L::Real, n_cells::Integer, stretch::Real;
               stretch_from::Symbol = :top, options...) -> Mesh{1}
```

The arguments beyond the uniform case:

| Argument | Default | Meaning |
|---|---|---|
| `stretch` (positional) | — | The ratio of successive cell sizes away from the refined end. `stretch = 1` is uniform (any value within `1e-10` of one is treated as exactly uniform); `stretch > 1` makes each cell that factor larger than its neighbour on the refined side. A value below one throws an `ArgumentError`: choose the refined end with `stretch_from`, never with `stretch < 1`. |
| `stretch_from` (keyword) | `:top` | The end that gets the finest cell: `:top`, the end at `z = L` (the exposed surface), or `:bottom`, the end at `z = 0` (the back), whatever the `top` and `bottom` keywords tag them. Any other value throws an `ArgumentError`. |

The cell sizes follow a geometric series from the refined end, the finest cell's size
chosen so that the cells sum exactly to `L`:

```
Δz_0 = L · (stretch − 1) / (stretch^n − 1),     Δz_k = Δz_0 · stretch^k
```

The end nodes are placed at exactly `0` and `L`. Fine cells at the exposed surface,
coarser toward the back:

```julia
# 50 cells over 1 cm, the finest (about 8.6 µm) at the exposed surface
mesh = stretched_mesh(0.01, 50, 1.1)

# the same grading with the finest cell at the back face
mesh_back = stretched_mesh(0.01, 50, 1.1; stretch_from = :bottom)
```

A modest ratio (`1.05` to `1.15`) is usually enough. Strong grading produces large
cell-to-cell size jumps, which degrade the accuracy of the face gradients; the conduction
and gas-transport face coefficients are distance-weighted harmonic means, which keeps graded
meshes consistent (Technical Reference §7 and §13), but they do not remove the truncation
error of a large jump. Note how small the surface cell becomes: at `stretch = 1.1` and 50
cells it is about a hundredth of the uniform cell.

> **Tip.** When in doubt, start uniform, run a convergence study (§6.3), and switch to a
> stretched mesh only if a uniform mesh with the same near-surface resolution is too
> expensive.

### 6.2.3 Meshes from a list of nodes

```julia
line_mesh(x::AbstractVector{<:Real};
          coordinates = Planar(),
          cross_section = <default for the coordinates>,
          bottom = :bottom, top = :top, fixed = false, lagrangian = Int[],
          material_axis = nothing) -> Mesh{1}
```

builds a line with nodes at the positions `x` [m], which must be finite and increase
strictly (at least two nodes; non-negative radii in cylindrical and spherical coordinates);
the cells lie between consecutive nodes and are sized independently. Use it to put a node
on every interface of a layered sample, to refine one region by hand, or to start from an
inner radius (a hollow cylinder, for instance). A 6 mm substrate under a 1 mm coating, with
a node on the interface at 6 mm:

```julia
z = [range(0.0, 6e-3; length = 25); range(6e-3, 7e-3; length = 11)[2:end]]
mesh = line_mesh(z)        # 24 substrate cells, 10 coating cells
```

The initial conditions then give each layer its composition; for a material whose first
component is the substrate and whose second is the coating,
`ξ_initial = [z -> z < 6e-3 ? 2000.0 : 0.0, z -> z < 6e-3 ? 0.0 : 900.0]`. Since they are
evaluated at the cell centres, a node on the interface keeps every cell within one layer. When the burnout correction moves a layered mesh, the interface nodes are held to the
solid (§6.7.2).

---

## 6.3 Choosing `n_cells`: resolution versus cost

The number of cells controls both accuracy and run time. There is no universal correct
`n_cells`; it depends on how thin the reacting and thermal layers are relative to the
sample.

- **Resolve the thermal and reaction front.** Under a high cone flux the front can be a
  fraction of a millimetre thick, and you want several cells across it. The cone example
  above uses 72 cells over 5.8 mm. The Douglas-fir convergence example
  (`examples/convergence_douglas_fir.jl`) solves its deck at 15 to 480 cells and tabulates
  the peak mass-loss rate, the ignition time and the solve time against the cell size, so
  you can see where the answer stops moving.
- **Cost grows with the state.** Each cell carries `NC + 1` unknowns (its `NC` component
  masses and its energy state); a moving line adds two per node (position and velocity), a
  mesh of two or three dimensions that moves with the solid the coordinates of each node and
  one multiplier per cell, radiative transfer two per face plus one per beam of a collimated
  or cone heater, a variable cross section two per cell and two for the whole mesh (§6.6,
  §7.8). On a line the state is ordered so that the Jacobian is banded, its bandwidth
  set by the component count rather than the cell count (a variable cross section adds two
  dense rows), so the work of each step grows roughly in proportion to the cells. Time a
  short run at two resolutions rather than guessing.
- **Radiative transfer needs the emission resolved.** Under `RADIATIVE_TRANSFER` each cell
  emits at its own temperature, so keep the optical thickness of a cell, `α_eff·Δz`, at or
  below 0.5 where the solid's own radiation matters: there the discrete radiative
  conductivity is within 5 % of the continuum's, at 1 it is 18 % high, and in an optically
  thick cell it tends to `4σT³Δz` instead of vanishing. An optically thick exposed cell
  emits at its centre temperature, so grade the mesh toward the surface
  (`stretched_mesh`) when the surface is much hotter than the cell beneath it (Technical
  Reference §8.6).
- **Burnout needs its own resolution.** A solve that deactivates cells through a burnout is
  verified at stated cell counts across the vanishing layer; Chapter 10 gives them.
- **Run a convergence study.** Solve the same problem at increasing `n_cells` and watch a
  scalar output of interest (peak mass-loss rate, ignition time, back-face temperature)
  converge. Stop refining when successive results agree to your tolerance. This is the
  recommended way to pick a production resolution; Technical Reference §18 describes the
  verification and convergence methodology.

A complete convergence loop: the same problem at each resolution, two scalars per solve.

```julia
using Pyrolysis

virgin = SolidComponent(:virgin; ρ = 1190.0, φ=.3, c = 1500.0, k = 0.20, λ = 1e-6)
gas    = GaseousComponent(:MMA; M = 0.100, c = 1500.0, k = 0.02,)
pmma   = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),
    name = :PMMA, components = (virgin, gas),
                  reactions = (Reaction(:pyrolysis, :virgin => :MMA;
                                        A = 8.5e12, E = 188e3, h = 870e3),))
bcs = BoundaryConditionSet(
    thermal = (top = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),
               bottom = AdiabaticBC()),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)

for n in (25, 50, 100, 200)
    problem = PyrolysisProblem(
        mesh      = uniform_mesh(0.01, n),
        material  = pmma,
        bc_set    = bcs,
        tspan     = (0.0, 200.0),
    )
    sol = solve(problem; use_ale = true)
    lost = 1 - sol.extras.total_mass[end] / sol.extras.total_mass[1]
    println("n = $n: peak MLR = $(maximum(sol.mass_loss_rate)) kg/(m²·s), ",
            "mass lost = $(round(100lost, digits = 3)) %, T_s = $(sol.surface_T[end]) K")
end
```

When successive lines agree to your target tolerance, you have enough cells.

---

## 6.4 Coordinate systems and the cross section

![Planar slice, cylindrical shell and spherical shell with face-area formulas and the units of the cross-section measure.](../../assets/figures/10_coordinate_geometry.svg)

**Figure 10. Coordinate-system geometry of a line (schematic).** The three drawn are one-dimensional models: only the through-thickness coordinate or radius is resolved. The drawings illustrate the symmetry used to integrate face area and cell volume; they do not show a mesh of two dimensions, whose measure is in the table of §6.4.1. `cross_section` means area in a slab, axial length in a cylinder, and solid angle in a sphere. The inner and outer shell faces use their own radii; radial meshes starting at the centre have zero inner-face area.

### 6.4.1 Coordinate systems

The coordinate system is a property of the mesh, chosen with the `coordinates` keyword of
the constructor, and the cross-section measure `A` with its `cross_section` keyword. The
two decide how face areas and cell volumes follow from the node positions, and the
measure's meaning depends on the mesh's dimension:

| `coordinates` | Mesh | Position | Face area | Cell volume | `cross_section` | Default |
|---|---|---|---|---|---|---|
| `Planar()` | line | depth `z` | `A` | `A (r₊ − r₋)` | face area [m²] | `1.0` |
| `Cylindrical()` | line | radius `r` | `2π r A` | `π (r₊² − r₋²) A` | axial length [m] | `1.0` |
| `Spherical()` | line | radius `r` | `A r²` | `A (r₊³ − r₋³)/3` | solid angle [sr] | `4π` |
| `Planar()` | quadrilaterals | `(x, y)` | `A L`, `L` the edge's length | `A` times the cell's area | depth [m] | `1.0` |
| `Cylindrical()` | quadrilaterals: a meridian section | `(r, z)`, `r ≥ 0` | `A L (r₁ + r₂)/2`, the surface the edge sweeps | `A ∫ r dA` over the cell's section | wedge angle [rad], in `(0, 2π]` | `2π` |
| `Planar()` | hexahedra | `(x, y, z)` | the face's area | the cell's volume | `1` only | `1.0` |

In cylindrical and spherical coordinates the positions of a line are radii: a mesh from
`uniform_mesh(L, n; coordinates = Cylindrical())` runs from the axis (the `:bottom`
tag, a face of zero area) to the exposed surface at radius `L` (`:top`), so the cylinder or
sphere is heated from outside and recedes toward its axis or centre. On a mesh of
quadrilaterals `Cylindrical()` makes the mesh the meridian section of a body of revolution
about the axis `r = 0`, revolved over the wedge angle `A`; its faces on the axis have zero
area (§6.8). Spherical coordinates are a line's, and a mesh of hexahedra is planar with the
measure 1: the constructors refuse the other combinations, and a wedge angle outside
`(0, 2π]`.

```julia
rod  = uniform_mesh(0.01, 40; coordinates = Cylindrical(), cross_section = 0.1)
ball = uniform_mesh(0.01, 40; coordinates = Spherical())   # the whole sphere, 4π
```

Conduction, reactions, gas transport, surface absorption and the moving mesh are
implemented in every coordinate system of a line, and in either coordinate system of a
mesh of two dimensions, where gas moves on a fixed mesh or on one that moves under the
column closure (§6.8.4). Deactivation is not refused on a radial line, but
the burnout path of Chapter 10 is verified on planar decks only. Two models of a line need
planar coordinates and are refused with an `ArgumentError` otherwise: radiative transfer
(`radiation_model = RADIATIVE_TRANSFER`) and the variable cross section (§6.4.3). On a mesh
of two dimensions a lateral shrinkage law runs in either coordinate system, on a meridian
section with the columns along the axis of revolution (§7.6.2).

### 6.4.2 The cross-section measure `A₀`

A planar one-dimensional model has no real lateral extent, so its cross-sectional area is a
**gauge constant** rather than a physical width. It enters only through the face areas and
cell volumes:

```
V_i = A (z_{i+1} − z_i)          A_face = A   (the same on every face)
```

Because the balances are written per unit volume and the fluxes per unit area, `A` cancels
from the intensive results (temperature profiles, mass-loss rate per unit area, surface
temperature, the per-area surface fluxes). The default `cross_section = 1.0` m² is the
natural choice for almost every planar simulation. The extensive outputs scale with it: the
cell masses `sol.m` [kg], the live inventories `sol.extras.live_mass` [kg] and
`sol.extras.live_energy` [J], and the conservation audit's terms. Set a different area only
when you want those in the units of a physical sample:

```julia
# A 100 cm² sample face; the per-area results are unchanged
mesh = uniform_mesh(0.01, 100; cross_section = 1e-2)
```

In cylindrical and spherical coordinates the measure is not a gauge in the same sense: the
face area varies with the radius, and `A` is the axial length or the solid angle that scales
it. The per-area outputs divide by the current area of the surface faces (`:top` by
default, §9.2).

On a mesh of two dimensions the measure is a constant of the mesh, but for the depth of a
planar section under a lateral shrinkage law (§6.4.3). A planar mesh's depth
is a gauge as a planar line's area is: the extensive outputs (the masses of a snapshot,
`boundary_area`, `boundary_outflow`, `live_mass`, `live_energy`, the audit's terms) are
those of the depth, 1 m by default, and the intensive ones (temperatures, concentrations,
the per-area fluxes and the mass-loss rate) do not depend on it. A meridian section's wedge
angle scales the extensive outputs the same way, the full turn by default, so they are the
totals of the whole body of revolution, and it cancels from the per-area outputs; a wedge
of 1 rad gives the totals per radian. Where Chapter 9 gives an output's unit "for the
mesh's cross-section measure", it is in this sense.

### 6.4.3 The variable cross section (lateral shrinkage)

A charring sample in a cone calorimeter shrinks (or, if intumescent, swells) laterally as well
as through its thickness. The **variable cross section** represents this by one law for the
whole body: the area follows the body's pyrolysis progress,

```
A(t) = A₀ · law(χ̄),          χ̄ = Σ_i G_i / Σ_i M_i
```

with `A₀` the mesh's `cross_section`, `G_i` the cumulative dry pyrolysis gas cell `i` has
produced (the gases the solids give off through the reactions, §7.6.1) and `M_i` the cell's
initial dry solid mass. The law is not a mesh setting: it is the material's `lateral_shrinkage_law`
(Chapter 7, §7.6), and `setup` adds the cross-section rows whenever the material carries one.
The law must be a smooth function (its derivative is taken by automatic differentiation),
positive and finite on `[−0.001, 1.001]`, and equal to one at zero conversion. A variable
cross section needs a moving mesh (`use_ale = true`): a planar line, or a mesh of
quadrilaterals under the column closure whose columns run along a coordinate axis (§7.6.2).

On a planar line `A` is the area of every face. On a mesh of two dimensions the ratio
`A/A₀ = λ²` is that of the area across the columns, and `λ` the stretch of each of its two
directions: a planar section's width follows `λ` and its depth is `A₀ λ`, while a meridian
section's radii follow `λ` and its wedge angle stays.
`sol.extras.cross_section_area_history` reports the measure in force: the area [m²] on a
planar line, the depth [m] on a planar section, the constant wedge angle [rad] on a
meridian one.

With a variable area, `sol.mass_loss_rate` is per unit **current** area of the surface faces and
`sol.extras.MLR_gauge` per unit **initial** area, which keeps the latter comparable with a
fixed-area run and with a load-cell measurement on the original sample face. See Technical
Reference §10 for the model.

---

## 6.5 Inspecting a mesh

The mesh constructors are exported at the top level; the mesh's own functions live in the
`Pyrolysis.Meshes` submodule and are not part of the curated top-level surface. Import
them by name from `Pyrolysis.Meshes`, or bring in every submodule's exports with
`using Pyrolysis.Internal` (Chapter 1, §1.9). They take the topology, `mesh.topology`.

### 6.5.1 Size and tags

| Call | Returns |
|---|---|
| `n_cells(topo)` | Number of cells `n`. |
| `n_nodes(topo)` | Number of nodes (`n + 1`). |
| `n_faces(topo)` | Number of faces (`n + 1`). |
| `boundary_tags(topo)` | The boundary tags, sorted: `[:bottom, :top]`. |
| `boundary_faces(topo, tag)` | The face ids carrying `tag` (an `ArgumentError` for an unknown tag). |
| `interior_tags(topo)` | The tags of interior faces other than `:interior`, sorted: the interfaces of a problem's mesh (§7.1.4). |
| `interior_faces(topo, tag)` | The interior faces carrying `tag`, in order. |
| `is_fixed(topo)` | Whether every node is pinned. |

```julia
using Pyrolysis
using Pyrolysis.Meshes: n_cells, n_nodes, n_faces, boundary_tags, boundary_faces

mesh = uniform_mesh(0.01, 100)
topo = mesh.topology
n_cells(topo), n_nodes(topo), n_faces(topo)    # (100, 101, 101)
boundary_tags(topo)                            # [:bottom, :top]
boundary_faces(topo, :top)                     # [101], the face at z = L
boundary_faces(topo, :bottom)                  # [1], the face at z = 0
topo.coordinates, topo.cross_section           # (Planar(), 1.0)
topo.pinned                                    # [1], the back node
```

The boundary conditions are keyed by these tags (Chapter 5): the `top` entries of a
`BoundaryConditionSet` apply on the faces tagged `:top`, the `bottom` entries on `:bottom`,
and a tag the set does not name is adiabatic and impermeable. A line built with
`line_mesh(x; bottom = :rear, top = :front)` has the tags `[:front, :rear]`, and its
conditions are keyed `front` and `rear`.

The interior faces carry the tag `:interior`, except those on an interface between two
regions of a problem, which carry the interface's name (§7.1.4). `interior_tags(topo)`
lists the interface names a mesh carries (sorted, `:interior` left out) and
`interior_faces(topo, tag)` the interior faces of one of them, in order.

### 6.5.2 Node positions, cell centres and volumes

```julia
using Pyrolysis.Problem: cell_centers, cell_volumes

z  = first.(mesh.positions)      # node positions [m]: z[1] = 0.0, z[end] = 0.01
xc = cell_centers(mesh)          # cell centres [m]: 5.0e-5 … 0.00995
V  = cell_volumes(mesh)          # cell volumes [m³]; sum(V) == 0.01 × 1.0
```

`cell_centers` returns the points at which the problem's initial conditions are evaluated:
the midpoints of the cells at the reference positions, on a line. On a mesh of two or
three dimensions it returns the cells' centroids as `SVector`s; on a meridian section the
centroid of the cell's quadrilateral in the `(r, z)` plane, not weighted by the radius,
and `cell_volumes` the volumes the sections sweep within the wedge.

### 6.5.3 Every metric: `MeshGeometry`

The full set of metrics at one set of node positions is a `MeshGeometry`, filled by
`geometry!` (the only function that writes one):

```julia
using Pyrolysis.Meshes: MeshGeometry, geometry!

g = MeshGeometry{Float64}(topo)
geometry!(g, first.(mesh.positions), topo.cross_section, topo)

g.cell_volume       # V_i [m³]
g.cell_center       # cell centres, one SVector{1} per cell [m]
g.face_area         # face areas [m²]
g.face_normal       # unit normals: −1 on the bottom face, +1 elsewhere
g.face_center       # face positions [m]
```

The element type follows the positions, so the same function evaluates the geometry of a
dual-number state; this is how the Jacobian differentiates through a moving mesh. To get
depth profiles from a solution, use the solution's own positions instead (§6.7.3), which
are those of the solve at each saved time.

---

## 6.6 Where the mesh lives in the state

Most users never touch the raw state vector: `solve` returns a `PyrolysisSolution` with
named fields (Chapter 9). For a custom loop over `setup` and `integrate`, or a callback that
reads the integrator's state, it helps to know how the mesh enters the state. The state is a
sequence of node blocks and cell blocks: on a line, node 1, cell 1, node 2, cell 2, …,
cell `n`, node `n + 1`, so every row couples only to its neighbours and the Jacobian is
banded.

| Block | Holds | Present when |
|---|---|---|
| node `k` | position `x_k` [m], its `D` coordinates on a mesh of `D` dimensions | moving mesh (`use_ale = true`) |
| node `k` | velocity `w_k` [m/s], `D` components | moving line, or a prescribed mesh velocity (§8.7) |
| node `k` | the radiative fluxes of the face at that node: `I⁻_k` toward the back, `I⁺_k` toward the exposed face, then one beam per heater direction [W/m²] | `radiation_model = RADIATIVE_TRANSFER` |
| cell `i` | masses `m_{i,1} … m_{i,NC}` [kg], energy state (`T_i` [K] or `H_i` [J]) | always |
| cell `i` | conversion history `G_i`, `M_i` [kg] | variable cross section, or `setup`'s `history = true` on a mesh of two or three dimensions |
| cell `i` | the `D × D` deformation gradient `F_i`, column by column | `setup`'s `deformation = true` on a moving mesh of two or three dimensions |
| cell `i` | multiplier `φ_i` [m²/s] of the mesh closure | mesh of two or three dimensions that moves with the solid, under either closure (§8.7) |
| global | cross section `A` (a line's area [m²]; on a mesh of two dimensions its measure at the start, the depth [m] of a planar section or the wedge angle [rad] of a meridian one, times the lateral law's ratio), lateral strain rate `θ_A` [1/s] | variable cross section |

The node velocities, the multipliers, the radiative face fluxes, `A` and `θ_A` are algebraic
unknowns (rows of the system without a time derivative); the others are differential. A fixed
mesh carries no node unknowns at all: its geometry is constant. Never compute an index by
hand; the layout of a set-up problem gives every index through functions of
`Pyrolysis.States` (reachable through `Pyrolysis.Internal`):

```julia
using Pyrolysis.Internal: mass_index, energy_index, position_index, velocity_index,
                          state_length

cp = setup(problem; use_ale = true)          # `problem` as in §6.3, 50 cells
layout = cp.def.layout
state_length(layout)                         # 252 = 50 × (2 + 1) + 51 × 2
cp.u0[energy_index(layout, 50)]              # temperature of the surface cell [K]
cp.u0[mass_index(layout, 50, 1)]             # its mass of component 1 [kg]
cp.u0[position_index(layout, 51)]            # the surface node's position [m]
cp.u0[velocity_index(layout, 51)]            # and its velocity [m/s]
```

On a mesh of two or three dimensions the block of a cell follows those of its nodes that no
earlier cell has placed; `position_index(layout, k, a)` gives the row of coordinate `a` of
node `k`, and `multiplier_index(layout, i)` that of the multiplier of cell `i`.

Chapter 11 describes the layout, the residual and the other building blocks `Internal`
exposes; Technical Reference §13 the state mapping from these unknowns to concentrations,
temperatures and volumes.

---

## 6.7 Fixed and moving meshes

![Aligned before and after strips for fixed, Lagrangian and corrected ALE meshes, with distinct mesh nodes and material markers.](../../assets/figures/03_mesh_motion.svg)

**Figure 3. Three mesh descriptions (schematic).** All panels share the same initial length and pinned back. A fixed mesh represents conversion as condensed-density loss in unchanged volumes, shown by lighter shading. With `c = 0`, nodes follow the solid. Corrected ALE lets interior nodes move relative to the same material motion: $w=v_s+c$ and the inventory transport velocity relative to the mesh is $v_s-w=-c$. The hollow material markers are separate from the filled mesh nodes; their redistribution is illustrative, not a computed trajectory.

The `use_ale` keyword of `solve` (default `false`) decides whether the nodes move.

### 6.7.1 Fixed mesh: the default

With `use_ale = false`, every node is pinned for the whole solve. The geometry (cell
centres, volumes, face positions) is constant, and the state holds only the cell blocks (and
the radiative face fluxes under `RADIATIVE_TRANSFER`). This is the right choice for problems whose
thickness does not change appreciably: TGA-like idealizations, inert or weakly reacting
slabs, and conduction studies. On a fixed mesh a reacting material that loses mass becomes
less dense in place; its surface does not recede.

```julia
sol = solve(problem)                         # fixed mesh (use_ale = false)
```

A fixed mesh can deactivate burned-out cells (`deactivation = true`, Chapter 10): from the
exposed side, each cell whose reactive inventory falls below the threshold goes, with the
spent cells above it when they reach the exposed face; its condensed inventories pass to
the live cell beneath it, and the gas it held is vented and recorded in the deactivation
event, since the receiver's pores could hold it only at a higher pressure. A cell below
the threshold beneath a cell that still holds its material is a cavity and ends the solve
with outcome `:interior`. A material that regresses belongs on the moving mesh.

### 6.7.2 Moving mesh: `use_ale = true`

With `use_ale = true`, the node positions become part of the solved state, and with them the
unknowns that move the nodes: on a line the node velocities, on a mesh of two or three
dimensions that moves with the solid one multiplier per cell (§6.6, §8.7). On a line the
back node stays pinned at rest, and every other node moves with the velocity

```
w = v_s + c
```

the solid velocity `v_s` plus a correction `c`. The solid velocity comes from the cells'
volume balances: one algebraic row per cell, on the velocity of its node farther from the
pinned node, states that the solid velocity across the cell's faces accounts for the volume
change of its reactions (the strain rate `θ`, Technical Reference §10), so the rows are
swept from the back node outward. The positions follow `dx_k/dt = w_k`, and the cell volumes
are always computed from the positions, so the discrete geometric conservation law holds by
construction (Technical Reference §11). The velocities are consistent with the rows at the
start of the solve and after every deactivation event.

Without a correction (`c = 0`) the mesh moves with the solid: every component, pore gas
included, rides the mesh, and the gas moves relative to it only through its transport flux.
The mesh contracts as a pyrolyzing solid shrinks and expands for a swelling or intumescent
one. A correction moves the mesh relative to the solid, and the inventories then cross the
faces at the relative velocity `−c`. The correction a solve uses is decided by `setup`: on a
moving mesh with `deactivation = true` and a layer that can burn out, the equidistribution
correction, which thins a vanishing layer's cells together so that the layer leaves in one
deactivation event; otherwise none (§7.3.3, Chapter 10). Under the equidistribution
correction the interior nodes between cells that start with different condensed components,
the layer interfaces, are Lagrangian nodes that always move with the solid, and so are, under
any correction, the nodes of an interface with a finite contact conductance or a seal and the
nodes between regions that hold different components (§7.1.4); the `lagrangian` keyword of
`solve` names them explicitly.

```julia
sol = solve(problem; use_ale = true)         # the mesh follows the solid
```

The solve ends with return code `:Terminated` and outcome `:min_thickness` when the
thickness, from the back node to the outermost live node, falls below `min_thickness`
(default `1e-6` m); on a mesh of two or three dimensions the stop reads the shortest line
of nodes along the columns the mesh declares (§6.8.1), or the smallest extent of a live
cell where it declares none (§8.7). Use a moving mesh when surface regression or volume change is an output
you want resolved geometrically, and whenever a material recedes; a variable cross section
requires it (§6.4.3).

### 6.7.3 Node positions in the solution

A moving-mesh solution on a line records the geometry at every saved time:

| Field or accessor | Contents |
|---|---|
| `sol.z` | Node positions, `n_nodes × n_times` [m]; `NaN` beyond the outermost live node. `0 × 0` on a fixed mesh. |
| `get_profile(sol, :z, k)` | The node positions at saved time `k`; on a fixed mesh the mesh's positions. |
| `sol.cell_centers` | Cell centres, `n_cells × n_times` [m]; `NaN` in a deactivated cell. |
| `sol.cell_centers[:, k]` | The cell centres at saved time `k`. |
| `sol.correction_velocity` | The node corrections `c = w − v_s`, `n_nodes × n_times` [m/s]; zero without a correction, `0 × 0` on a fixed mesh. |
| `sol.extras.thickness_history` | The distance from the first node to the outermost live one [m]. |
| `sol.extras.min_cell_thickness` | The smallest extent of a live cell, on a line the thickness of the thinnest live cell [m]. |

On a mesh of two or three dimensions the arrays of positions and corrections are empty:
the node positions and cell centres of snapshot `k` are `snapshot(sol, k).x` and
`snapshot(sol, k).cell_centers`, and `sol.boundary_position[tag]` follows each boundary
tag (§9.2, §9.4). A moving mesh that declares its columns (§6.8.1) reports the thickness of
each of them in `sol.columns` and their mean in `thickness_history`, which is `NaN` on every
other mesh of two or three dimensions (§9.7).

```julia
sol = solve(problem; use_ale = true)
z_end  = sol.z[:, end]                    # node positions at the last saved time [m]
x_end  = sol.cell_centers[:, end]          # cell centres there, for a T(z) profile
x_0    = sol.cell_centers[:, 1]  # the initial centres
L_t    = sol.extras.thickness_history     # the sample thickness over time [m]
fields = sol(50.0)                        # the fields at t = 50 s, positions included
fields.z[end]                             # the surface position at 50 s [m]
```

Plot a temperature profile against `sol.cell_centers[:, k]` with `sol.T[:, k]`, so
the depth axis spans the thickness the sample had at that time. Chapter 9 describes the
solution object and its interpolation.

---

## 6.8 Meshes of more than one dimension

### 6.8.1 Constructors

Four constructors build meshes of quadrilaterals, and the first two meshes of hexahedra:

- `box_mesh(xs, ys[, zs]; transform = identity, coordinates = Planar(), cross_section,
  pinned = nothing, fixed = false, lagrangian = Int[], columns = nothing)` on the tensor
  product of strictly increasing node coordinates, each node optionally moved by
  `transform(x::SVector) -> SVector`, with the sides tagged `:left`/`:right` along x,
  `:bottom`/`:top` along the last axis and, in 3D, `:front`/`:back` along y;
- `cell_mesh(positions, cells; tag, coordinates = Planar(), cross_section,
  pinned = nothing, fixed = false, lagrangian = Int[], columns = nothing)` from node
  positions and each cell's corner nodes, the faces found by matching node sets, each
  boundary face tagged by `tag(i, k, s)` (cell `i`, axis `k`, side `s`);
- `annulus_mesh(r, n_θ; cross_section, pinned = nothing, fixed = false, lagrangian = Int[])`,
  a full annulus of `n_θ ≥ 3` cells around on the strictly increasing radii `r` [m]
  (§6.8.3);
- `sector_mesh(r, θ; cross_section, pinned = nothing, fixed = false, lagrangian = Int[])`,
  a sector of an annulus on the radii `r` and the strictly increasing node angles `θ`
  [rad] (§6.8.3).

They return a `Mesh{2}` or `Mesh{3}` whose metrics `geometry!` computes exactly for the
multilinear cells. `cross_section` is the measure of §6.4.1: by default the depth 1 m of a
planar mesh of quadrilaterals and the full turn `2π` of a meridian section (§6.8.2).
`pinned` lists the tags whose faces' nodes are pinned. The default, `nothing`, pins in
`box_mesh` the side the box's columns start from: `:bottom` for columns along the last axis
and for a box without columns, `:left` for columns along the first, and no node where that
side is the axis of revolution (§6.8.2). In `cell_mesh` it pins the faces tagged `:bottom`
where the mesh has that tag and no node otherwise, whatever `columns` says, and a polar
mesh, which has no `:bottom`, pins none. `fixed = true` pins every node.

`columns` declares the lines of nodes the solid moves along on a moving mesh. The column
closure, which a mesh of quadrilaterals that declares its columns takes by default, keeps
every node to its line (§8.7), and the thickness stop reads the lines' lengths. A box
declares its lines of nodes along its last axis by default, and those along its axis `k`
with `columns = k`. Under a `transform` a node's direction is that of the chord between its
neighbours on its line; a `transform` that bends the lines leaves the box without columns,
and a `columns = k` that asks for them is then refused. `cell_mesh` declares none unless
`columns` gives them, as the coordinate axis `k` they all run along or as one direction per
node (a nonzero vector, normalized by the constructor). They must be straight columns: in
every cell the sides that lie between two columns run along them, and only the two sides
the columns cross do not. A mesh that declares anything else is refused, naming the first
such cell (`the mesh's lines of nodes are not straight columns: at cell 1 a motion along the
columns declared would sweep a side that lies between two of them`; §15.2.4).
`node_lines(topology, positions)` of `Pyrolysis.Meshes` returns the lines of nodes as
`lines`, the boundary tags at the two ends of each as `tags`, and the columns of cells
between them as `cells`.

```julia
using Pyrolysis
using Pyrolysis.Meshes: boundary_tags, node_lines

slab = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4))
boundary_tags(slab.topology)        # [:bottom, :left, :right, :top]
slab.topology.columns               # 2: the columns run along the last axis
node_lines(slab.topology, slab.positions).lines[1]   # [1, 6, 11, 16], from :bottom to :top
```

### 6.8.2 Axisymmetric meshes

With `coordinates = Cylindrical()` a mesh of quadrilaterals is the meridian section of a
body of revolution: the node positions are `(r, z)` with `r ≥ 0`, and the section is
revolved about the axis `r = 0` over the wedge angle `cross_section`, in `(0, 2π]`, the
full turn by default. A face's area is the surface its edge sweeps, `A L (r₁ + r₂)/2`, a
cell's volume the ring its section sweeps, and a cell's centre the centroid of its section
in the `(r, z)` plane, not weighted by the radius. A cell's value is the field at that
centre: an initial condition that varies with `r` gives the cell its value there, which
differs from the field's mean over the ring at second order in the cell size. A boundary
face whose nodes all lie on `r = 0` is tagged `:axis` without calling `tag`, and `tag` may
not return `:axis` for another face of such a mesh; on every other mesh `:axis` is an
ordinary tag name. The axis faces have zero area: the axis carries no flux and takes no
condition (§5.1.1). `box_mesh(r, z; coordinates = Cylindrical())` is a solid cylinder
where `r[1] = 0`, its faces on the axis tagged `:axis` in place of `:left`, and a hollow
one where `r[1] > 0`. Its columns (§6.8.1) run along `z` by default, for a body that shrinks
along its axis, its `:bottom` pinned; `columns = 1` declares them along `r`, for one that
shrinks along its radius. Radial columns start from `:left`, which a hollow cylinder pins,
or from the axis of a solid one, where the constructor pins no node: the closure holds
the nodes on the axis at `r = 0` (§5.1.1).
A node at negative radius is refused by name (`node 3 lies at the
negative radius -0.001: a meridian section lies in r ≥ 0`). The meridian section holds
what is symmetric about the axis: a material, a load or a motion that varies around the
axis has no representation on it, and a material that conducts along its axes keeps the
azimuth a principal direction of its frame (§6.8.5).

A solid cylinder of radius 2 cm and height 8 cm, heated by convection through its side and
its ends, solved on the upper half of its meridian section with the mid-plane declared a
symmetry plane:

```julia
using Pyrolysis
using Pyrolysis.Meshes: boundary_tags

rod = box_mesh(range(0.0, 0.02; length = 11), range(0.0, 0.04; length = 21);
               coordinates = Cylindrical())
boundary_tags(rod.topology)         # [:axis, :bottom, :right, :top]
rod.topology.cross_section          # 2π, the full turn

solid = Material(
    name = :inert,
    components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
)
problem = PyrolysisProblem(
    mesh = rod,
    material = solid,
    bc_set = BoundaryConditionSet(
        thermal = (right = ConvectiveBC(h = 20.0, T_inf = 600.0),
                   top = ConvectiveBC(h = 20.0, T_inf = 600.0)),
        symmetry = (:bottom,),      # the mid-plane z = 0
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 600.0),
)
sol = solve(problem)

sol.boundary_T[:right]              # the side's area-weighted temperature [K]
sol.boundary_T[:axis]               # the mean temperature of the cells on the axis [K]
sol.boundary_area[:right]           # the side's area, 2π × 0.02 m × 0.04 m [m²]
k = length(snapshot_times(sol))
probe(sol, :T, (0.001, 0.001); snapshot = k)   # the cell at the cylinder's centre [K]
```

### 6.8.3 Polar cross-sections

`annulus_mesh` and `sector_mesh` build polar meshes in planar coordinates, their measure the
depth: the nodes lie at `(r_i cos θ_j, r_i sin θ_j)`, joined by straight chords, the radial
index fastest, so every cell's reference axes are radial and counter-clockwise.
`annulus_mesh(r, n_θ)` spaces `n_θ` angles evenly and closes the last ring of cells on the
first, so it has no boundary along `θ`: its tags are `:inner` and `:outer`.
`sector_mesh(r, θ)` spans less than a full turn and adds `:start` on the ray at `θ[1]` and
`:stop` on the ray at `θ[end]`; a cell spanning more than π is refused as not valid. The
chords make the mesh's area `(n_θ/2) sin(2π/n_θ) (r_o² − r_i²)`, short of the annulus's
by a relative `O(n_θ⁻²)`; a cell's centre is the planar centroid of its trapezoid, and a
face's centre, where an `AtFace` parameter is evaluated, the midpoint of its chord, inside
the circle.

`sector_mesh` declares its rays as its columns (§6.8.1), unless a cell of it spans a half
turn, and pins no node unless `pinned` names a tag. A sector that moves under the column
closure therefore names the circle that stays at rest,
`sector_mesh(r, θ; pinned = (:inner,))`; without it `setup` refuses the problem (`the line
of nodes from node 1 (:inner) to node 5 (:outer) has no node at rest: under the column
closure one end of every line is held, by a pinned tag, a symmetry plane or the axis`).
`annulus_mesh` declares no columns: a closed ring has as many rays as cells around it, and
where that number is even the cells' volume balances do not determine a motion along the
rays. A full ring that moves takes the potential closure, under which gas transport and an
orientation are refused on a moving mesh (§6.8.4). To move a ring under the column
closure, model a sector of it between two symmetry planes: half of a ring that is
symmetric about a diameter is
`sector_mesh(r, range(0.0, π; length = 25); pinned = (:inner,))`, with
`symmetry = (:start, :stop)` in the problem's `BoundaryConditionSet` (§5.1.1).

Both polar meshes refuse an inner radius that is not positive (`a polar mesh needs a positive inner
radius: a solid disc is not a mesh of quadrilaterals about its centre`): a solid disc is
run as an annulus with a small insulated hole, its pith, which takes no condition. The hole
changes the field by a closed form that V-HC-09b to e verify: for a mode `cos pθ` the
change is largest on the hole's circle, about `(r_i/r_o)^p` of the mode's amplitude, and
falls away from it, so a hole of 5 % of the outer radius leaves 5 % of a uniform
gradient's amplitude (`p = 1`, the mode it represents worst) at its edge and 0.4 % at half
the outer radius.

```julia
ring = annulus_mesh(range(0.005, 0.05; length = 9), 48)   # 8 rings of 48 cells, 1 m deep
boundary_tags(ring.topology)        # [:inner, :outer]
problem = PyrolysisProblem(
    mesh = ring,
    material = solid,
    bc_set = BoundaryConditionSet(
        thermal = (outer = HeatFluxBC(AtFace((x, t) -> x[1] > 0 ? 2e4 : 0.0)),),
    ),                              # half the outer circle heated, the pith insulated
    T_initial = x -> 300.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 60.0),
)
sol = solve(problem; surface = :outer)
sol.surface_T                       # the outer circle's area-weighted temperature [K]
sol.boundary_area[:outer]           # the chords' length times the depth [m²]
sol.boundary_position[:outer].mean  # NaN: the circle closes on itself
```

### 6.8.4 What runs on these meshes

`solve` runs on a mesh of quadrilaterals, planar or a meridian section, and on a mesh of
hexahedra: conduction, isotropic or along the axes of a material whose conductivity is
given per axis under the problem's orientation (§6.8.5), the material's reactions, per-tag
thermal conditions (a tag the `BoundaryConditionSet` does not name is adiabatic), symmetry
tags (§5.1.1), and gas transport, with a mass condition on any tag (§5.3). The mesh is
fixed, or it moves with `use_ale = true` in one of three ways:

- **along its columns**, under the column closure (`closure = :column`, the default on a
  mesh of quadrilaterals that declares its columns, as `box_mesh` and `sector_mesh` do;
  §6.8.1): every node keeps to the direction of its column, so all of a cell's volume
  change goes along the columns, and every line of nodes along them is held at one end;
- **in every direction no wall holds**, under the potential closure
  (`closure = :potential`, the default on every other mesh of two or three dimensions,
  hexahedra included), which is meant for a slab between slip walls with one free surface;
- **by a prescribed mesh velocity**, `correction = PrescribedCorrection(w)` with `w(x, t)`
  returning each node's velocity vector, for verification (the material must neither react
  nor change phase).

Under either closure each cell has one multiplier, and the node velocities are those of
least lumped-volume norm that satisfy every cell's volume balance (§8.7). On a meridian
section the radial velocity component of every node on the axis is held at zero in each of
the three, a prescribed velocity included, whatever `w` returns there; a symmetry tag holds
its nodes' component along its normal likewise (§5.1.1).

```julia
sol = solve(problem; use_ale = true)                      # along the columns the mesh declares
sol = solve(problem; use_ale = true, closure = :potential,
            slip = (:left => 1, :right => 1))             # a slab between slip walls
```

While such a mesh moves, gas transport (Technical Reference §13.6.1), an orientation
(§6.8.5) and a lateral shrinkage law (§7.6.2) run on quadrilaterals under the column closure
alone: under the potential closure, under a prescribed mesh velocity and on hexahedra
`setup` refuses each of the three by name (§15.2.3).

The potential closure without slip walls runs as well, but it is not a model of a body
shrinking freely on several sides: it moves the free nodes by the velocity of least norm,
which no mechanics of the body decides. The column closure is the model of a body whose
nodes move along its columns; a body with no wall and no held end on several sides has no
model under either closure.

Where neighbouring columns shrink by different amounts, the least norm gives the rows of
the mesh a part that alternates from one column to the next. Its height falls as the mesh
is refined; its slope from one column to the next, which ends a solve that carries gas
(below), need not (§8.7, §15.1.1, Technical Reference §11.3.5). On a meridian section whose columns run along
the axis of revolution the cells count in the norm by the inverse square of their mean
radius at the start, so that the motion near the axis does not grow with the mesh; where
the columns are given node by node every cell counts alike.

**Gas transport.** On a fixed mesh (`use_ale = false`, the default) and on a mesh of two
dimensions that the column closure moves, a gas-bearing
material moves its gas as on a line, under its `LumpedTransfer` or `DustyGas` law (§7.5):
one conservative flux of each gas through each interior face between live cells, from the
line's interface law with each cell's coefficients along the face's normal and its
distance to the face along it, the gas carrying its enthalpy across the face; and through
each face of a tag under an open mass condition, by the surface solve of §5.4 (§5.11.6 opens
a section on three sides). The flux of an interior face is taken along the line between
its two cell centres, and that of a boundary face along the line from its cell's centre to
the face's centre. It is the flux along the face's normal where the coefficients carry the
gas along that line: the face is then K-orthogonal for the gas, as Technical Reference
§13.9.7 says of conduction. `setup` measures at the start, at every interior face between
live cells that carries gas and every boundary face under a reservoir, a hydraulic
resistance or a pressure gradient, the angle between the direction `K n` in which the
tensors of the Darcy mobility and of the wall transfer coefficient carry gas through the
face and that line, the largest over the face's two sides (a side whose tensor carries
nothing along the normal adds none). It refuses the problem where the largest angle
exceeds 1° (`the mesh is not aligned with the gas transport: at the face … of :… the flux
direction K n lies …° off the line the two-point flux is taken along (at most 1° is
accepted; mean …° over … faces)`), and logs one above `1e-8` rad (`setup(): the gas
transport is K-orthogonal to within …° (face …; mean …° over … faces)`). An isotropic
material on a mesh of rectangles, boxes, a meridian section of rectangles or an annulus,
and a material whose axes follow the mesh's directions there (`grain_along` along them,
rings about the centre of an annulus), have no angle beyond round-off; skewed or distorted
cells, or a per-axis material's frame turned against the mesh, have one. The part of the
flux the two-point form leaves out does not vanish as the mesh is refined: at 1° it is at
most `tan 1° = 1.7 %` of the flux a pressure gradient of the same size would drive along
the normal, and V-GT-10d, whose faces lie up to 0.75° off, holds each side's outflow
within 2 % of the exact one at every resolution, without an order.

On a fixed mesh, where the direction of `K n` changes with the state, under a frame that puts
axes of different transport laws at an angle to a face, `solve` reads the angle at every accepted
step: the first accepted state where it exceeds 1° ends the solve with return code
`:Terminated`, outcome `:misaligned` and a warning naming the time, the face and the angle
(§8.14). `sol.gas.orthogonality` holds the largest angle at each saved time [rad], and
`sol.gas.pressure_min` and `sol.gas.pressure_max` the extremes of the pore pressure (§9).

**Gas on a moving mesh.** Under the column closure, the default on a mesh of quadrilaterals
that declares its columns, the same flux moves the gas over the faces where they stand at
each state, under an orientation with the material's frame convected with the solid
(§6.8.5). The cells are the solid's, so only gas crosses a face: it leaves through the tags
whose mass condition passes it, as on a fixed mesh, and no solid crosses a boundary. `setup`
refuses gas transport on every other moving mesh of more than one dimension:

- under the potential closure, named or the default of a mesh that declares no columns, a
  full ring from `annulus_mesh` among them (`gas transport on a moving mesh is supported
  under the column closure alone (closure = :column, on a mesh that declares its columns)`);
- under a prescribed mesh velocity (`gas transport under a prescribed mesh velocity is a
  line's: the mesh has 2 dimensions`);
- on hexahedra that move (`gas transport on a moving mesh needs a line or a mesh of two
  dimensions: the mesh has 3 dimensions`).

On those meshes a gas-bearing material runs only where its gas cannot move (every mass condition
impermeable or a prescribed flux of zero, no transfer coefficient or permeability), and the
gas a reaction produces stays in its cell, at the cell's temperature. On a mesh that moves
with the solid no mass then crosses a boundary: `sol.boundary_outflow` is zero on every tag,
and `sol.mass_loss_rate` is zero where the mesh has a surface tag and `NaN` where it has none.
Under a prescribed mesh velocity the mesh moves over the solid, every component crosses a
moving boundary face with it, and the outflow is not zero.

A mesh that carries gas starts from level rows: its rows, the faces across its columns,
normal to its columns, and the grain along either. `setup` makes the test of 1° once, on the
mesh as built, and on a moving mesh its refusal ends `; a moving mesh carries gas from a start
that meets this, its rows normal to its columns and the grain along either`. A mesh whose rows
start tilted by more than 1° is refused even with the grain exactly along them, a tapered
sample or a mesh built from the end of an earlier run among them, though a solve may tilt its
rows further.

The two-point flux leaves out the part of the gas flux that runs along a tilted face, and the
error grows with the tilt. Two stops end the solve, each at the first accepted state past its
limit, with return code `:Terminated`, outcome `:misaligned` and a warning of its own that
names the time, the face and what the stop read (§15.1.1):

- **the dropped conductance**, the share of a face's gas conductance along the grain that the
  two-point flux leaves out, above 0.3. On rows tilted by `θ` with the grain along the rows or
  the columns it is `c₂ tan θ/c₁`, `c₁` and `c₂` the conductances along and across the grain:
  0.3 is a tilt of 17° for a material that passes gas alike in every direction, of 72° at a
  ratio `c₁/c₂` of 10 and of 1.7° at a ratio of 0.1;
- **the alternation of the rows**, the slope by which they zigzag from one column to the next,
  above 0.2. There the error follows the slope of the zigzag, which the dropped conductance
  does not show. A single bend and a smooth hump do not count as alternation.

The two stops end a solve whose flux may be far off; they do not bound the error of one that
runs on. On steady flows on 200 × 40 cells, against finite elements on two to four times the
mesh, the errors were these, the peak pressure read as the peak of `P² − P₀²` with `P₀` the
ambient pressure (Technical Reference §13.6.1):

- On rows that tilt smoothly, at a ratio of 10 between the conductances along and across the
  grain, the peak pressure was off by 2.5 % at a tilt of 24°, 5 % at 41°, 8 % at 53° and 10 %
  at 60°, tilts the limit of 0.3 admits, and by less at ratios of 30 and 100; on 100 × 20
  cells it was off by 5.2 % at 32° already. At ratios from
  100 to 10⁴ and tilts of up to 17° it was off by at most 0.22 %, and with sealed ends the
  share of the outflow through a quarter of the top by at most 0.35 percentage points
  (V-GT-14). With open ends the split of the outflow errs by more: at a ratio of 10⁴ the share
  through one half of the top was off by up to 0.38 points, against 0.11 with sealed ends.
- On rows that zigzag from one column to the next, at ratios of 10, 100 and 10⁴, the peak
  pressure was off by 1.6, 2.7 and 3.7 % at a slope of 0.2. A strongly or unevenly shrinking
  slab can reach that slope, and its run then ends early, where its flux may be off by a few
  percent only: a slab of wood 2 cm wide and 1 cm
  thick on 40 × 20 cells, its grain along its rows at a ratio of 100, heated from 450 K by
  80 kW/m² over half of its top, ends at 9.7 s of 60.
- Rows that rise over two columns and fall over the next two do not count as alternation, and
  the flux errs on them too: at a ratio of 100 the peak pressure was off by 9 % at a slope of
  0.6 and by 17 % at a slope of 1. Read the largest tilt beside the alternation.

Neither stop says anything of what a coarse mesh gets wrong with its rows level, nor of the
error of the frame, which is convected along the mesh's own edge (§6.8.5).

A solution reports the three measures, `extras.row_tilt` [rad], `gas.dropped_conductance` and
`extras.row_alternation` (§9.3): read them before a gas flux on tilted rows is relied on. The
stops read every accepted step and the series the output times, which can miss a transient.

Its grain keeps the Douglas fir section of §5.11.6 from the first stop. Moving with its solid
on 20 × 10 cells, over 600 s,

```julia
section = douglas_fir_section(20, 10; grain = true, fixed = false, t_end = 600.0)
sol = solve(section; DOUGLAS_FIR_SOLVE..., use_ale = true, pressure_tolerance = 10.0)
```

runs to the end: its rows tilt by up to 20.3°, the flux leaves out at most 0.037 of the
conductance along the grain, and the rows alternate by at most 0.040. On 40 × 20 cells the
three are 31.2°, 0.060 and 0.040, on 100 × 50 cells 30.6°, 0.059 and 0.030, and on 200 × 100
cells 30.8°, 0.060 and 0.014. With `grain = false`, the isotropic wood, the solve on
20 × 10 cells ends `:misaligned` at 446.8 s, at a face tilted by 16.8°, where the flux leaves
out 0.30 of the conductance.

**Faces aligned with the transport.** On a fixed mesh whose every face that carries heat
or gas is K-orthogonal whatever the state, the conduction takes its two-point form. The
test is made once, at `setup`, on the frames: at every face, for each group of material
axes that share their conductivity law or, where gas moves, their transport laws
(§6.8.5), the face's normal projected on the group's axes (their parts in the mesh's
directions) is zero or lies along the line of the face's two-point flux, to `1e-10`;
adiabatic impermeable boundary faces and the axis's faces, which carry nothing, are not
read. On such a mesh no cell fits a temperature gradient, a face conducts with its two
cells' conductivities along its normal alone, a boundary face with its cell's `n·K·n`,
and the Jacobian's cell rows reach their face neighbours alone (§8.5). Every fixed problem
whose faces are aligned takes this form, whether gas moves or not; elsewhere, and on any
moving mesh, the conduction fits each cell a least-squares gradient and adds the cross
part it reads (§5.1.1, Technical Reference §13.6.4).

`setup` refuses on these meshes what is a line's alone: in-depth radiation, the
equidistribution correction and threshold deactivation (`… is a line's: the mesh has 2
dimensions`), the line's balance rows (`closure = :balance`), and an interface with a
finite contact conductance or a seal (`an interface with a finite contact conductance or a
seal is supported on a line only`; §15.2.3). It refuses `closure` and `slip` where no
closure moves the nodes, on a fixed mesh and under a prescribed mesh velocity, and a
`lateral_shrinkage_law` and `deformation = true` on a fixed mesh.

On a mesh that moves it refuses gas transport and an orientation under the potential
closure, under a prescribed mesh velocity and on hexahedra; a lateral shrinkage law in the
same three cases, and under the column closure where the columns do not run along a
coordinate axis, on a meridian section the axis of revolution, or where a slip wall or a
symmetry plane holds the section against the law's stretch (§7.6.2); a `PoolingFilm`
(§5.3.3); under a prescribed mesh velocity a material that reacts or changes phase, and a
symmetry tag that is not normal to a coordinate axis; under either closure a symmetry tag
or a slip wall `tag => :normal` whose faces share no normal (§5.1.1); and under the column
closure a mesh that declares no columns, a wall that a column crosses obliquely, and a line
of nodes along the columns that is not held at exactly one of its ends (§8.7).

Where gas moves it refuses a face more than 1° off the line of its two-point flux at the
start, on a moving mesh as on a fixed one, an orientation that turns by
more than 50° between the two cells of an interior face (`the orientation turns by more
than 50° between the two cells of the face …: a frame is shared by the two cells of a
face, so two layers whose axes differ cannot meet at one`; §6.8.5), and, whatever the
gas, a `PoolingFilm` on a tag whose faces do not all look along the mesh's last
coordinate direction (§5.3.3). It refuses a property per material axis (`PerAxis`) where
the problem gives no orientation, and a frame that is not a 3 × 3 matrix of finite real
numbers with orthonormal columns at some face, or is undefined there (a ring orientation on
its pith's line; §6.8.5); under an orientation it refuses, whichever form the conduction
takes, a face of a symmetry tag or of the axis whose normal is not a principal direction
of the material's frame there (of the conductivity laws and, where gas moves, of the
transport laws) or across which the conductivities at the start turn the flux off the
normal (§5.1.1). On a meridian section it refuses as well a material whose frame does not
keep the azimuth a principal direction of the axes that share a conductivity law or, where
gas moves, a transport law (§6.8.5), and a condition or a symmetry declaration on the axis.
The areas, volumes, masses, energies and flows of a mesh of two dimensions are those of
its cross-section measure (§6.4.2): per metre of depth on a planar mesh of the default
depth (under a lateral shrinkage law, of the depth in force, §6.4.3), of the whole body of
revolution on a meridian section of the full turn.

A moving mesh is checked cell by cell. A proposed state with a live cell whose map has a
non-positive Jacobian determinant at one of its corners is rejected, and a solve that fails
on such rejections ends with outcome `:invalid_cell`, the cell and corner named (§8.3); on a
quadrilateral the four corners decide the sign over the whole cell, so the test is exact.
On a moving meridian section a proposal with a node whose radius lies below minus its
position tolerance is rejected as well, and the outcome `:invalid_cell` then names the node
and its radius. `box_mesh` and `cell_mesh` refuse a cell that fails the corner test.

A solve also ends before a cell folds. The corner fraction of a cell, the smallest of the
Jacobian determinants at its corners over their mean, is one on a parallelogram and zero
where the map is singular at a corner; where that of a live cell falls to 0.05
(`Pyrolysis.Integration.CORNER_FRACTION_LIMIT`) the solve ends there, at a time located
inside the step, with return code `:Terminated`, outcome `:invalid_cell` and a warning
naming the cell (`solve(): the solve ends at t = …, where cell … is about to fold: the
Jacobian of its map at a corner is … of its mean over the corners (:invalid_cell)`). A
start with a live cell at or below that limit is refused, whichever moves the mesh, either
closure or a prescribed mesh velocity (`cell … starts about to fold: the Jacobian of its map
at a corner is … of its mean over the corners, not more than 0.05`). The stop is no early
warning: in three solves of shrinking wood that fold, on 20 × 10 cells, the fraction fell
from 0.5 to 0.05 within 7 to 34 accepted steps, 0.13 to 1.8 s (Technical Reference §11.8).
Nor does it see a tilt: a sheared parallelogram has a corner fraction of one, so rows that
tilt steeply pass it, and `extras.row_tilt` reports them (§9.3). The thickness stop reads
the shortest line of nodes along the columns the mesh declares, or the smallest extent of
a live cell where it declares none (§8.7), a length of the section on a meridian section.

Meshes of hexahedra run on the same code, gas transport on a fixed
one included, one verification case covering them, the steady conduction of a per-axis
material under a turned frame on distorted hexahedra (V-HC-13), and the test suite their
gas transport's Jacobian; their corner test is necessary but not sufficient, since a
trilinear cell can fold inside with every corner positive. A material's phase changes
(§4.14) run on these meshes as on a line, the Douglas fir section of §5.11.6, whose
moisture dries under the heater while its gas moves, being a test of the suite's full
tier. Regions that hold different components (§7.1.4) are not refused on a mesh of two
dimensions, planar, meridian or polar, either: they run on the same code, without a test
or a verification case on such a mesh.

The verification suite checks these meshes (Technical Reference §18): on planar meshes a
rectangle cooled on two sides, isotropic and with four times the conductivity along `x`
as along `z` under `grain_along(1; radial = 2)` (V-HC-06a/b), a box of columns against
its line (V-HC-07) and a per-axis conductivity under a frame turned by 30° on a distorted
mesh at its steady state (V-MMS-06); on meridian sections a finite cylinder cooled
through its side and its ends, against the product of the slab and cylinder series
(V-HC-08a/b), meridian sections uniform along one axis against the cylindrical and the
planar line after integration (V-HC-10a/b), and a hollow cylinder whose axial
conductivity is four times its radial one, the grain along its axis, at its steady state
(V-HC-12); on polar meshes an annulus at steady harmonic fields, the insulated pith hole
at two radii and two modes, and the annulus against the cylindrical line under joint
refinement (V-HC-09a to f), and growth rings about a pith at their steady states, on an
annulus about its centre at radial-to-tangential conductivity ratios of 4 and 1/4, on a
quarter sector whose pith lies outside it and on an annulus whose pith lies off its
centre (V-HC-11a to e), with a reacting per-axis material on the ring-oriented annulus
against the cylindrical line (V-HC-11f); on hexahedra a per-axis conductivity under a
turned frame on distorted cells at its steady state (V-HC-13). Its gas cases: the steady
Darcy flow of a gas produced uniformly in a rectangle, isotropic and with the permeability
along `x` ten and a thousand times that along `z`, against its series, and with the grain
tilted to put the faces up to 0.75° off their flux line (V-GT-10a to d); the steady Darcy
flow through a cylinder on its meridian section, isotropic and with the axial permeability
ten and a thousand times the radial one, against its Bessel series (V-GT-11a to c); a
species front carried obliquely across a square by a uniform Darcy flow, the mixing the
upwind composition adds converging at order one half (V-GT-12); and boxes and meridian
sections that pyrolyse and move gas under each transport law against their line
(V-GT-13a to e). On meshes that move: manufactured fields on a distorted meridian section,
under a prescribed motion and under the column closure with the columns along `z` and along
`r`, the order in time, and a reacting state that stays uniform (V-MMS-07a to h); a charring
planar box and meridian sections against their moving line, without and under a lateral
shrinkage law (V-CPL-07a to e); the Douglas fir of §5.11.6 as a slab of four columns that
dries, chars, moves gas and shrinks by 40 %, against its line, the wood passing gas alike in
every direction and with its grain along the slab (V-CPL-08, a case of the full tier alone);
and the steady Darcy flow through a slab shrunk with its grain along the rows of its mesh,
against finite elements at twice the mesh, for what the two-point flux leaves out on rows
that tilt and on rows that zigzag (V-GT-14a to f).

The solution of such a solve keeps its fields as snapshots and its series per boundary tag
(§8.12, §9.2), the pore pressure, the porosity and the partial pressures among the fields
of a gas-bearing material (`:P`, `:φ`, `:p`, `:pj`) and each tag's gas exchange in
`sol.gas.boundary`; `probe`, `line_profile`, `boundary_distribution` and `contour` read the
fields at points, along segments, on boundary faces and at level sets (§9.4), on a meridian
section in its `(r, z)` plane, and `write_vtk` writes the snapshots for ParaView, a
meridian section as a flat mesh to revolve there (§11.6). Of a moving mesh it reports the
smallest corner fraction of its cells (`extras.corner_fraction`) and, where the mesh
declares its columns, the thickness of each (`sol.columns`), the tilt of the rows
(`extras.row_tilt`) and how far they alternate from one column to the next
(`extras.row_alternation`); of a gas transport, on a fixed mesh too, the dropped conductance
(`gas.dropped_conductance`). These are read at the output times alone, and the largest
value of a run can lie between two of them (§9.7). Technical Reference §1.2.2, §11.3.5 and
§13 give the model.

### 6.8.5 The orientation of a material

A material whose conductivity, permeability or gas transfer coefficient is given per
material axis (`PerAxis`, §3.3.4) conducts and passes gas on a mesh of two or three
dimensions along its axes, in a frame the problem carries,
`PyrolysisProblem(...; orientation)`. At every position the frame is a 3 × 3 matrix whose
columns are the three material axes in the order of `PerAxis`'s entries (for wood the
grain, the radial and the tangential axis), each written in the mesh's directions
followed by the one the mesh does not resolve:

| Mesh | Its directions | Direction 3 |
|---|---|---|
| planar section (`box_mesh`, `cell_mesh`) | 1 and 2, its two coordinates | the depth |
| meridian section (`coordinates = Cylindrical()`) | 1 = `r`, 2 = `z` | the azimuth about the axis |
| polar cross-section (`annulus_mesh`, `sector_mesh`) | 1 and 2, `x` and `y` of the section | the depth, along the log for a log's cross-section |
| hexahedra | 1, 2 and 3, its three coordinates | its own third coordinate |

The orientation is a 3 × 3 matrix, the same frame everywhere; a function of the reference
position (the `SVector` of the mesh's coordinates) returning one; or one of two
constructors:

- `grain_along(d; radial)`, a uniform frame: the grain along direction `d`, the radial
  axis along direction `radial` and the tangential axis along the remaining one, `d` and
  `radial` two different directions among 1, 2 and 3 (`grain_along(1; radial = 2)` is
  the identity);
- `rings_about(pith; grain = 3)`, growth rings about a pith: the grain along direction
  `grain`, the radial axis pointing away from the line through `pith` along the grain,
  and the tangential axis along the rings. `pith` is a point of that line in the mesh's
  coordinates, two or three of them (on a mesh of two dimensions a third is the
  coordinate along the direction the mesh does not resolve). It is the centre of the
  growth rings, a point of its own: on an annulus it may lie in the hole (§6.8.3), off
  the annulus's centre, or outside the mesh, anywhere but at a face's centre.

On the pith's line itself the ring frame is defined only where the grain lies in the
plane of a mesh of two dimensions, its radial axis being the section's other direction
there: `rings_about((0.0, 0.0); grain = 2)` serves a meridian section from its axis.
Where the pith's line meets the section in a point, as it does under the default
`grain = 3`, or runs through a mesh of hexahedra, a face centred on it is refused
(`face …, tagged :…: the ring orientation is undefined on the pith's line, at …: no
direction points away from it`). `PyrolysisProblem` refuses an orientation on a line,
whose material runs along the axis its mesh declares (`a line takes no orientation: its
material runs along the axis its mesh declares, line_mesh(x; material_axis)`; §3.3.4).

`setup` evaluates the orientation once at every face, at the face's centre on the mesh
you built, and checks the frame there, for every material, a scalar one included: a 3 × 3
matrix of finite real numbers whose columns are orthonormal to `1e-8` in every entry of
`QᵀQ − I` (`Pyrolysis.Problem.FRAME_TOLERANCE`). It uses the frame as given, without
orthonormalising it, and a refusal names the face, its tag and the position (§15.2.3).

Each cell then has a conductivity along each axis, mixed from its components' by the
material's mixing rule (§3.5) axis by axis, and the flux through a face uses the cell's
conductivity tensor there, `K = Σₐ kₐ eₐ eₐᵀ` with `kₐ` the cell's conductivity along
axis `a` and `eₐ` the part of axis `a` in the mesh's directions at that face; the two
cells of a face form their tensors with the frame of that face (Technical Reference
§7.1.3). An axis along the direction the mesh does not resolve conducts nothing across
the section: the grain of a log's cross-section enters none of its fluxes. A boundary
face conducts with its cell's tensor in the frame of the face, `n·K·n` normal to it (the
`surface_conductivity` series, §9.2) and, where the cells fit gradients (§6.8.4), a part
along the face read with the cell's gradient. There, at a face held at a prescribed
temperature (`DirichletThermalBC`) the cells beside it fit their gradients to a
quadratic field, the prescribed temperature at the face's centre and at its nodes among
the data, where those data determine one (a column one cell wide or a box two cells wide
does not, and the fit passes smoothly to the linear one there); the face's flux reads the
derivative of the prescribed temperature along the face in place of the cell's gradient,
so a prescribed temperature given as `AtFace` must accept dual numbers (§5.9).

Where gas moves, each cell's permeability and gas transfer coefficient are mixed along
each axis in the same way, and each of a face's two cells enters the interface law of the
gas transport (§7.5) with each of its coefficients `c` along the face's normal,
`n·C n = Σₐ cₐ (eₐ·n)²` in the frame of that face: its wall transfer coefficients, the
molecular resistance of the dusty-gas law, its Darcy mobility `κₐ/μ` and the conductivity
the gas transport's upwinding reads (§7.7), floored after the sum. A boundary face that
exchanges gas reads its cell's coefficients along its normal in the same frame. The
direction in which such a tensor carries gas, `C n`, is the one `setup` measures against
the line of the face's two-point flux (§6.8.4).

**Which laws are one.** The axes are grouped by conductivity law, the laws compared as
objects: two axes share a law where every component has the same law along both. Equal
numbers are one law (each becomes a `Float64` constant), as are two `(a, b)` linear laws
or two tables with equal entries; a function is one law on two axes only where it is the
same function, and `ConstantProperty(1)` and `ConstantProperty(1.0)`, built by hand, are
two. A material with one law along every axis in every component, a scalar material
included, takes the conduction kernels of an isotropic material, orientation or not, with
one conductivity per cell (a `PerAxis` property still needs an orientation on these
meshes). Any other takes the oriented kernels, so a per-axis material
whose axes compute equal values under distinct function objects, three anonymous
functions of one formula say, takes them too: it conducts as the isotropic kernels do,
to round-off, except that where the cells fit gradients those beside a held face fit
theirs to second order. Where gas moves the axes are grouped by gas transport law in the
same way (`transport_groups`): two axes share one where every condensed component has
the same permeability law and the same transfer coefficient law along both, compared
with `===`, whatever the transport model reads of them; a material with one such law
along every axis gives each cell one set of gas transport coefficients, as an isotropic
one does. To state one law on two axes, pass the same object twice:

```julia
using Pyrolysis
using Pyrolysis.Materials: conductivity_groups

k_across(T) = 0.12 + 1e-4 * (T - 300.0)          # W/(m·K), one law across the grain
wood = SolidComponent(:wood; ρ = 450.0, c = 1500.0,
                      k = PerAxis(T -> 0.30 + 2e-4 * (T - 300.0), k_across, k_across))
material = Material(name = :wood, components = (wood,))
conductivity_groups(ntuple(a -> along_axis(material, a), 3))   # [[1], [2, 3]]
```

The conductivity's groups and, where gas moves, the transport's decide what a face that
takes the mirror datum requires of the frame (§5.1.1), what a meridian section requires,
whether the faces are aligned with the transport (§6.8.4) and, where gas moves, how far
the frame may turn across a face.

**A meridian section** holds a material symmetric about its axis: the azimuth must be a
principal direction of each group of axes that share a conductivity law or, where gas
moves, a transport law, to an absolute `1e-8` at every face. The grain may run along `z`
(`grain_along(2; radial = 1)`, or `rings_about((0.0, 0.0); grain = 2)`, the same axes up
to the sign of the tangential one)
or along `r` (`grain_along(1; radial = 2)`); a frame that turns axes of different laws
between the section and the azimuth is refused (`the material is not symmetric about the
axis at the face … of :…: a meridian section holds a material whose frame has the
azimuth as a principal direction (a body with the grain across its axis is a planar
section)`). The axis faces take the mirror datum, so the radial direction must be
principal there as well (§5.1.1), which the frames above keep.

**A continuous frame.** The frame is read at the faces, one per face for both of its
cells, so the orientation must be continuous across the material: where it jumps, two
layers whose axes differ say, a face on the jump gives both of its cells the frame the
orientation returns at its centre. A layered material whose axes change from one layer
to the next is not supported on meshes of two or three dimensions. Where gas moves,
`setup` compares the frames at the two cell centres of every interior face, group by
group of the axes that share a law, and refuses an orientation that turns by more than
50° between them (`the orientation turns by more than 50° between the two cells of the
face …: a frame is shared by the two cells of a face, so two layers whose axes differ
cannot meet at one`): rings about a pith turn 45° between neighbours on a ring of eight
cells around it, and two layers whose axes differ turn 90°.

**A moving mesh.** An orientation runs on a mesh of two dimensions that the column
closure moves (`use_ale = true`, `closure = :column`, the default of a mesh of
quadrilaterals that declares its columns; §6.8.4), and the material's axes then turn with
the solid. `setup` evaluates and checks the frames on the mesh you built, as for a fixed
mesh, and every evaluation of the residual convects the frame of each face with the mesh:
by the gradient of the mesh map at the face, formed from the face's edge and the line
between its two cells' centres, with the stretch of the direction the section does not
resolve beside it (the radius on a meridian section, the depth under a lateral shrinkage
law). The first axis follows the material line it starts on, so a grain along the rows
keeps to the edges of the rows' faces however they tilt; the second is kept normal to it,
and the third completes the frame. The conduction and the gas transport read the same
frames (Technical Reference §7.1.3).

The edge of a face is the chord of a material line that has curved, so on a face along a
curved grain the first axis is off by an angle that falls with the square of the cells'
width, and the flux through the face by that angle times the ratio of the conductivities
along and across the grain: under a linear temperature field on a square of 64 × 64 cells,
the grain along rows shrunk by up to 0.3 of their height, by at most 0.87 %, 8.9 % and
95 % of the largest flux through such faces at ratios of 10², 10³ and 10⁴.

`setup` refuses an orientation on any other moving mesh, whatever the material: under the
potential closure, named or the default of a mesh that declares no columns (`an orientation
on a moving mesh is supported under the column closure alone (closure = :column, on a mesh
that declares its columns)`), under a prescribed mesh velocity (`an orientation needs a
mesh that moves with the solid: a prescribed mesh velocity moves the mesh through a solid
at rest, whose frame the mesh's motion does not turn`) and on hexahedra (`an orientation on
a moving mesh needs two dimensions: the frame at a face is convected along the face's
edge`). A `PerAxis` property, which needs an orientation on these meshes, therefore runs on
a fixed mesh or under the column closure.

A cross-section of a log, its growth rings centred on its pith at the origin, heated
over half of its outer circle: the annulus of §6.8.3, its insulated hole standing for the
pith. The default `grain = 3` runs the grain along the log, normal to the section, which
then conducts with the radial conductivity across the rings and the tangential one along
them; the rings being centred on the annulus's centre, every face's normal is one of the
material's axes.

```julia
using Pyrolysis

wood = Material(
    name = :wood,
    components = (SolidComponent(:wood; ρ = 450.0, c = 1500.0, ε = 0.9,
                                 k = PerAxis(0.30, 0.15, 0.10)),),  # grain, radial, tangential
)
problem = PyrolysisProblem(
    mesh = annulus_mesh(range(0.005, 0.05; length = 9), 48),  # 8 rings of 48 cells, 1 m deep
    material = wood,
    bc_set = BoundaryConditionSet(
        thermal = (outer = HeatFluxBC(AtFace((x, t) -> x[1] > 0 ? 1e4 : 0.0)),),
    ),                              # half the outer circle heated, the hole insulated
    T_initial = x -> 300.0,
    ξ_initial = [x -> 450.0],
    tspan = (0.0, 120.0),
    orientation = rings_about((0.0, 0.0)),   # the rings about the pith at the origin
)
sol = solve(problem; surface = :outer)
k = length(snapshot_times(sol))
probe(sol, :T, (0.047, 0.002); snapshot = k)    # in the outer ring, under the heated half [K]
probe(sol, :T, (-0.047, 0.002); snapshot = k)   # the same place under the unheated half [K]
```

A solid wooden cylinder of radius 2 cm and height 8 cm, its grain along its axis, heated
by convection through its side and its ends, on the upper half of its meridian section
(the deck of §6.8.2). Direction 1 of a meridian section is `r`, direction 2 is `z` and
direction 3 the azimuth, so `grain_along(2; radial = 1)` puts the grain along the
cylinder's axis, the radial axis along `r` and the tangential axis around the axis. The
axis faces and the mid-plane take the mirror datum, and both pass `setup`'s check of it
(§5.1.1): the normal of the axis faces is the radial axis, that of the mid-plane the
grain. A grain across the cylinder's axis makes no body of revolution; its section runs
as a planar one.

```julia
using Pyrolysis

rod = box_mesh(range(0.0, 0.02; length = 11), range(0.0, 0.04; length = 21);
               coordinates = Cylindrical())      # 10 × 20 cells, the axis at r = 0
wood = Material(
    name = :wood,
    components = (SolidComponent(:wood; ρ = 450.0, c = 1500.0, ε = 0.9,
                                 k = PerAxis(0.30, 0.15, 0.10)),),  # grain, radial, tangential
)
problem = PyrolysisProblem(
    mesh = rod,
    material = wood,
    bc_set = BoundaryConditionSet(
        thermal = (right = ConvectiveBC(h = 20.0, T_inf = 600.0),
                   top = ConvectiveBC(h = 20.0, T_inf = 600.0)),
        symmetry = (:bottom,),      # the mid-plane z = 0
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 450.0],
    tspan = (0.0, 600.0),
    orientation = grain_along(2; radial = 1),  # the grain along z, the cylinder's axis
)
sol = solve(problem)
k = length(snapshot_times(sol))
probe(sol, :T, (0.001, 0.039); snapshot = k)   # on the axis, beside the end [K]
probe(sol, :T, (0.019, 0.001); snapshot = k)   # beside the side, at the mid-plane [K]
```

---

## 6.9 Summary and cross-references

- Build meshes with `uniform_mesh(L, n_cells; ...)`,
  `stretched_mesh(L, n_cells, stretch; stretch_from = :top, ...)` or
  `line_mesh(x; ...)`. Each returns a `Mesh{1}`: a topology and the reference
  node positions, with no component count and no initial state.
- `z = 0` is the back face (node 1, pinned, tagged `:bottom` by default), `z = L` the
  exposed surface (`:top` by default); cells number from the back to the surface. The
  `bottom` and `top` keywords tag the two ends otherwise, and no tag is required.
- Choose `n_cells` by resolving the near-surface front and confirm with a convergence study
  (§6.3; `examples/convergence_douglas_fir.jl`; Technical Reference §18). Stretch toward
  `:top` to concentrate cells at the exposed surface.
- `coordinates` (`Planar()`, `Cylindrical()`, `Spherical()`) and `cross_section` (`A₀`)
  are mesh properties. On a line `A₀` is the face area, the axial length or the solid
  angle (default `1.0`, `1.0`, `4π`); on a mesh of quadrilaterals it is the depth of a
  planar mesh (default `1.0` m) or the wedge angle of a meridian section (default `2π`).
  In planar geometry `A₀` is a gauge that cancels from intensive results; on a moving mesh
  a material's lateral shrinkage law makes the area of a planar line vary as `A₀·law(χ̄)`
  and the depth of a planar mesh of quadrilaterals as `A₀·√law(χ̄)`, while a meridian
  section keeps its wedge angle and its radii follow the law (§7.6.2).
- Inspect a mesh through `mesh.topology` with the functions of `Pyrolysis.Meshes`
  (`n_cells`, `n_nodes`, `n_faces`, `boundary_tags`, `boundary_faces`), its positions through
  `mesh.positions`, and its metrics with `MeshGeometry` and `geometry!`.
- The state interleaves node and cell blocks. A moving line, and a mesh of two or three
  dimensions under a prescribed velocity, add each node's position and velocity; a mesh of
  two or three dimensions that a closure moves adds each node's position and one multiplier
  per cell. Read it through the layout's index functions (Chapter 11).
- `use_ale = false` (default) keeps every node pinned; `use_ale = true` moves the nodes with
  `w = v_s + c`, the correction installed by `setup` for burnout (§7.3.3, Chapter 10).
- Meshes of quadrilaterals and hexahedra (`box_mesh`, `cell_mesh`), the meridian sections
  of axisymmetric bodies (`coordinates = Cylindrical()`, the faces on `r = 0` tagged
  `:axis`) and polar cross-sections (`annulus_mesh`, `sector_mesh`) run through `solve`:
  conduction and reactions, and gas transport, with a mass condition on any tag, where the
  faces at the start carry the gas within 1° of the line between the cell centres. Their
  extensive outputs are for the mesh's cross-section measure (§6.8, §6.8.4).
- With `use_ale = true` such a mesh moves in one of three ways: under the column closure
  (`closure = :column`, the default on a mesh of quadrilaterals that declares its columns),
  every node keeping to the direction of its column; under the potential closure
  (`closure = :potential`, the default on every other), meant for a slab between slip walls
  with one free surface; or with a prescribed velocity, for verification. Gas transport, an
  orientation and a lateral shrinkage law run on a moving mesh of two dimensions under the
  column closure alone (§6.8.4).
- On a moving mesh with gas transport read the rows' tilt, the dropped conductance and the
  rows' alternation beside a pressure or a gas flux: a solve ends where either of the last
  two passes its limit, and neither limit bounds the flux's error (§6.8.4).
- On a fixed mesh whose faces are aligned with the transport the conduction takes its
  two-point form, no cell fitting a gradient (§6.8.4).
- On a fixed mesh of two or three dimensions, and on one of two dimensions that moves under
  the column closure, a material whose conductivity, permeability
  or transfer coefficient is given per axis conducts and passes gas along its axes in the
  frame of the problem's `orientation`, a 3 × 3 matrix, a function of the position,
  `grain_along(d; radial)` or `rings_about(pith; grain)`, evaluated at every face at the
  start and turning with the solid (§6.8.5).

For the finite-volume discretization built on the mesh, see Technical Reference §13; for the
moving mesh and the geometric conservation law, Technical Reference §11; for how the mesh
enters a problem and what `setup` decides, Chapter 7; for the boundary conditions on the
tagged faces, Chapter 5; for deactivation and the correction, Chapter 10.
