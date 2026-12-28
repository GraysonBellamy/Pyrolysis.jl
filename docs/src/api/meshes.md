```@meta
CurrentModule = Pyrolysis
```

# Meshes

A mesh is face-based: faces carry their nodes, their two cells and a
boundary tag, cells their faces and nodes, and the node positions are the
geometric state. A line's back face is tagged `:bottom` (z = 0) and its
exposed face `:top`. The coordinate system and the cross section are
properties of the mesh: on a mesh of quadrilaterals in `Cylindrical`
coordinates, the meridian section of a body of revolution, the faces on the
axis `r = 0` are tagged `:axis` and the cross section is the wedge angle.
A mesh of quadrilaterals may declare its columns, the lines of nodes the
solid moves along under the column closure: `box_mesh` declares its last
axis by default, `sector_mesh` its rays, and `cell_mesh` takes them as an
axis or as one direction per node.
See the User Guide's
[meshes chapter](../guide/user_guide/06_meshes-geometry.md).

## Constructors

```@docs
uniform_mesh
stretched_mesh
line_mesh
box_mesh
cell_mesh
annulus_mesh
sector_mesh
```

## Coordinate systems

```@docs
Planar
Cylindrical
Spherical
```

## Topology and geometry

```@docs
MeshTopology
Meshes.MeridianTopology
MeshGeometry
Meshes.Mesh
Meshes.geometry!
Meshes.LateralMeasure
Meshes.lateral_measure
Meshes.measure_value
```

## Columns, rows and the shape of a cell

```@docs
Meshes.node_lines
Meshes.RowFaces
Meshes.row_faces
Meshes.row_alternation
Meshes.corner_fraction
Meshes.cell_velocity_gradient
Meshes.hoop_stretch
```
