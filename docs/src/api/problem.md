```@meta
CurrentModule = Pyrolysis
```

# Problem

A [`PyrolysisProblem`](@ref) holds the mesh, the material, the boundary
conditions, the initial conditions as functions of position, the time span
and the output times, and on a mesh of two or three dimensions the material's
orientation, which [`grain_along`](@ref) and [`rings_about`](@ref) build. See the User Guide's
[problem-building chapter](../guide/user_guide/07_building-problem-modes.md).

```@docs
PyrolysisProblem
grain_along
rings_about
Problem.initial_fields
Problem.step_profile
Problem.linear_profile
Problem.gaussian_profile
Problem.tanh_profile
validate_problem
```
