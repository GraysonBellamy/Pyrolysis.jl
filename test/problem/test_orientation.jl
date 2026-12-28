"""
The orientation of a problem: the two constructors of a frame field and the
frames they give, the evaluation of an orientation at a position with the
check of its form, the problem's field, its refusal on a line and its display.
What `setup` makes of an orientation is in `test/multid/test_solve.jl`.
"""

using Test
using StaticArrays
using LinearAlgebra: I
using Pyrolysis
using Pyrolysis.Problem: material_frame, FRAME_TOLERANCE, GrainAlong, RingsAbout

_inert() = Material(
    name = :inert,
    components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 0.2),),
    reactions = (),
)
_rectangle() = box_mesh([0.0, 0.01, 0.02], [0.0, 0.005, 0.01])
_problem(mesh; kw...) = PyrolysisProblem(;
    mesh,
    material = _inert(),
    bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
    tspan = (0.0, 1.0),
    kw...,
)
_message(caught) = sprint(showerror, caught.value)

const _E = (SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0), SVector(0.0, 0.0, 1.0))

@testset "grain_along: the coordinate directions in the order given" begin
    @test grain_along(1; radial = 2)(SVector(0.3, 0.7)) == I(3)
    @test grain_along(3; radial = 1)(SVector(0.3, 0.7)) == hcat(_E[3], _E[1], _E[2])
    @test grain_along(2; radial = 3)(SVector(0.3, 0.7, 0.1)) == hcat(_E[2], _E[3], _E[1])
    @test grain_along(2; radial = 1) isa GrainAlong
    @test sprint(show, grain_along(2; radial = 1)) == "grain_along(2; radial = 1)"
    for (d, radial) in ((1, 1), (0, 2), (1, 4))
        caught = @test_throws ArgumentError grain_along(d; radial)
        @test occursin("grain_along($d; radial = $radial)", _message(caught))
        @test occursin("two different directions among 1, 2 and 3", _message(caught))
    end
end

@testset "rings_about: the grain, away from the pith's line, along the rings" begin
    # About the log's axis, the direction a cross-section does not resolve.
    o = rings_about((0.0, 0.0))
    @test o isa RingsAbout
    @test o(SVector(3.0, 4.0)) ≈
          hcat(_E[3], SVector(0.6, 0.8, 0.0), SVector(-0.8, 0.6, 0.0))
    # A pith off the origin.
    @test rings_about((1.0, 2.0))(SVector(4.0, 6.0)) ≈
          hcat(_E[3], SVector(0.6, 0.8, 0.0), SVector(-0.8, 0.6, 0.0))
    # Along a direction of the section: the coordinate along the grain does not
    # count, and the third axis is the unresolved direction.
    @test rings_about((0.0, 0.0); grain = 2)(SVector(0.5, 0.3)) ==
          hcat(_E[2], _E[1], -_E[3])
    @test rings_about((0.0, 0.0, 1.0); grain = 2)(SVector(0.0, 0.3)) ==
          hcat(_E[2], -_E[3], -_E[1])
    # Hexahedra.
    @test rings_about((1.0, 1.0, 0.0))(SVector(1.0, 3.0, 7.0)) == hcat(_E[3], _E[2], -_E[1])
    # Each frame is orthonormal to round-off.
    Q = rings_about((0.1, -0.2))(SVector(0.37, 0.11))
    @test maximum(abs, Q' * Q - I) <= 4eps()
    @test sprint(show, rings_about((0, 1); grain = 2)) ==
          "rings_about((0.0, 1.0); grain = 2)"
end

@testset "rings_about on the pith's line: defined where the section holds the grain" begin
    # A meridian section from its axis: the radial axis is the section's other
    # direction on the axis as beside it.
    meridian = rings_about((0.0, 0.0); grain = 2)
    @test meridian(SVector(0.0, 0.7)) == hcat(_E[2], _E[1], -_E[3])
    @test meridian(SVector(0.0, 0.7)) == meridian(SVector(1e-300, 0.7))
    @test rings_about((0.0, 0.5); grain = 1)(SVector(3.0, 0.5)) == hcat(_E[1], _E[2], _E[3])
    # A point pith of the section's plane, and a pith's line through
    # hexahedra: no direction points away from it.
    for (o, x) in (
        (rings_about((0.25, 0.5)), SVector(0.25, 0.5)),
        (rings_about((0.0, 0.0, 0.0)), SVector(0.0, 0.0, 0.3)),
        (rings_about((0.0, 0.0, 0.0); grain = 1), SVector(0.4, 0.0, 0.0)),
    )
        caught = @test_throws ArgumentError o(x)
        @test occursin("undefined on the pith's line, at $x", _message(caught))
    end
end

@testset "rings_about refuses a pith that is not a finite point, and positions it cannot take" begin
    for pith in ((NaN, 0.0), (0.0, Inf), (0.0, 0.0, -Inf))
        caught = @test_throws ArgumentError rings_about(pith; grain = 2)
        @test occursin("the pith $pith is not a finite point", _message(caught))
    end
    caught = @test_throws ArgumentError rings_about((0.0,))
    @test occursin("has 1 coordinates", _message(caught))
    caught = @test_throws ArgumentError rings_about((0.0, 0.0); grain = 4)
    @test occursin("direction 1, 2 or 3, not 4", _message(caught))
    o = rings_about((0.0, 0.0))
    caught = @test_throws ArgumentError o(SVector(NaN, 1.0))
    @test occursin(
        "evaluated at [NaN, 1.0], which is not a finite position",
        _message(caught),
    )
    caught = @test_throws ArgumentError o(SVector(1.0, 1.0, 1.0))
    @test occursin("the pith (0.0, 0.0) has 2 coordinates", _message(caught))
    # A distance from the pith's line that overflows.
    caught = @test_throws ArgumentError rings_about((-1e308, 0.0))(SVector(1e308, 0.0))
    @test occursin("the distance from the pith's line at", _message(caught))
    @test occursin("is not a finite number", _message(caught))
end

@testset "the frame at a position: a 3 × 3 matrix of finite numbers, orthonormal within the tolerance" begin
    x = SVector(0.25, 0.5)
    @test FRAME_TOLERANCE == 1e-8
    @test material_frame(I(3), x) == I(3)
    @test material_frame(grain_along(3; radial = 1), x) == hcat(_E[3], _E[1], _E[2])
    @test material_frame(y -> rings_about((0.0, 0.0))(y), x) == rings_about((0.0, 0.0))(x)
    @test material_frame(I(3), x) isa SMatrix{3,3,Float64}
    # Off orthogonal by 1e-12: used as given, not orthonormalised.
    Q = [1.0 1e-12 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    @test material_frame(Q, x) == Q
    @test material_frame(y -> Q, x) == Q
    nan = [1.0 0.0 0.0; 0.0 NaN 0.0; 0.0 0.0 1.0]
    off = [1.0 1e-6 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    for (given, why) in (
        ([1.0 0.0; 0.0 1.0], "is not a 3 × 3 matrix of material axes"),
        (y -> [1.0, 0.0, 0.0], "is not a 3 × 3 matrix of material axes"),
        (nan, "holds a value that is not a finite real number"),
        (off, "are not orthonormal"),
        (2.0 * I(3), "are not orthonormal"),
    )
        caught = @test_throws ArgumentError material_frame(given, x)
        @test occursin("at [0.25, 0.5]", _message(caught))
        @test occursin(why, _message(caught))
    end
    caught = @test_throws ArgumentError material_frame(I(3), SVector(0.25, Inf))
    @test occursin("[0.25, Inf], which is not a finite position", _message(caught))
end

@testset "the problem's orientation: kept as given, refused on a line, displayed" begin
    plain = _problem(_rectangle())
    @test plain.orientation === nothing
    @test typeof(plain).parameters[end] === Nothing
    for o in
        (grain_along(1; radial = 2), rings_about((0.0, 0.0); grain = 2), I(3), x -> I(3))
        @test _problem(_rectangle(); orientation = o).orientation === o
    end
    caught = @test_throws ArgumentError _problem(
        uniform_mesh(0.01, 4);
        orientation = grain_along(1; radial = 2),
    )
    @test occursin("a line takes no orientation", _message(caught))
    @test occursin("line_mesh(x; material_axis)", _message(caught))

    @test !occursin("Orientation", sprint(show, MIME("text/plain"), plain))
    for (o, shown) in (
        (grain_along(1; radial = 2), "Orientation: grain_along(1; radial = 2)"),
        (
            rings_about((0.0, 0.0); grain = 2),
            "Orientation: rings_about((0.0, 0.0); grain = 2)",
        ),
        ([1 0 0; 0 1 0; 0 0 1], "Orientation: the uniform frame [1 0 0; 0 1 0; 0 0 1]"),
        (x -> I(3), "Orientation: a function of the reference position"),
    )
        text = sprint(show, MIME("text/plain"), _problem(_rectangle(); orientation = o))
        @test occursin(shown, text)
    end
end
