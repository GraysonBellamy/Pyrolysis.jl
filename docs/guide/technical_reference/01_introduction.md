# 1. Introduction, Scope, and Modeling Philosophy

This chapter establishes what Pyrolysis.jl is, the class of physical problems it solves, and the modeling decisions that govern every later chapter. Pyrolysis.jl is a one-dimensional (through-thickness) condensed-phase pyrolysis solver, which also runs conduction, reactions and gas transport on meshes of two dimensions, planar sections and the meridian sections of axisymmetric bodies, and on meshes of hexahedra (§1.2.2; of the moving meshes of more than one dimension, gas transport runs on those of two dimensions under the column closure): it integrates the coupled heat-conduction, multi-species reaction-transport, and (optionally) gas-pressure equations that describe a solid heated to thermal decomposition. We position the code relative to the three established reference solvers it is most often compared to — ThermaKin2Ds, Gpyro V2, and the FDS solid-phase pyrolysis model — and we state the binding conventions (coordinate orientation, flux sign, divergence sign, heat-of-reaction sign) and the energy equation that the remainder of the Technical Reference Guide derives and exploits. Everything asserted here is grounded in the actual implementation; where a textbook form and the code differ, the code is authoritative and the deviation is flagged.

---

## 1.1 Purpose and intended audience

Pyrolysis.jl simulates the thermal decomposition (pyrolysis) of condensed-phase materials subjected to an external heat flux — the canonical fire-science and materials-degradation problem of a solid that heats up, undergoes one or more Arrhenius-rate reactions, releases gaseous volatiles, and (in the charring/intumescent cases) changes its conductivity, porosity, and physical dimensions as it does so. The numerical core is a cell-centered finite-volume discretization on a face-based mesh that may move with the solid (Arbitrary Lagrangian–Eulerian, ALE; the mesh velocity is the solid velocity plus a correction, $w = v_s + c$). The semi-discrete equations form a mass-matrix differential-algebraic system $\mathsf M\,d\mathbf u/dt = \mathbf f(\mathbf u, t)$, advanced by the stiff Rosenbrock integrator `Rodas5P` with a Jacobian obtained by colored sparse forward-mode automatic differentiation of the residual on a sparsity pattern built from the mesh connectivity.

This document — the **Technical Reference Guide** — derives and justifies all of the mathematics and physics: the continuum governing equations (§3, Governing Equations of the Continuum Model), the constitutive closures (§4, Materials & Property Functions; §5, Effective Properties & Mixing Rules; §6, Reaction Kinetics; §8, Thermal Radiation), the discretization (§7, Heat Conduction, Gas Convection & Energy Assembly; §13, Finite-Volume Discretization), the moving-mesh framework (§10, Volume Change & Lateral Shrinkage; §11, The ALE Framework), the boundary treatment (§12, Boundary & Initial Conditions), burnout (§14, Cell Deactivation and Burnout), the temporal integration and Jacobian machinery (§15, Temporal Integration, the DAE, and the Colored Jacobian), and the conservation, sensitivity, and verification apparatus (§16 Conservation Ledgers and the Audit, §17, §18). It is a *reference*, not a tutorial: it states the equations as the code implements them, with file-and-function attribution, and explains why each modeling choice was made. The companion **User Guide** (Part II of the documentation) teaches workflow — how to build materials, set boundary conditions, choose the physics options, and run the solver.

The reader is assumed to be comfortable with the heat equation, the Arrhenius law, finite-volume / finite-difference discretization, and the basic vocabulary of stiff ODE integration. No prior knowledge of ThermaKin2Ds, Gpyro V2, or FDS is required, but readers familiar with any of them will find explicit notation-mapping and contrast subsections throughout.

### 1.1.1 How to read the two guides

The Technical Reference and the User Guide share a single, authoritative symbol table — the **unified nomenclature** reproduced verbatim in §2 (Nomenclature). Every chapter conforms to it. Three conventions in that table are *load-bearing* and are restated below in §1.5 because misreading any of them inverts a sign in a governing equation:

1. the spatial-coordinate orientation and the meaning of "top" and "bottom",
2. the positive-flux direction and the outflow-positive divergence operator, and
3. the heat-of-reaction sign convention.

A typical reading path for a first-time reader is: §1 (this chapter) → §3 (the PDE system) → the User Guide quick-start, returning to §4–§9 as constitutive questions arise, and to §13–§16 when numerical behavior needs explaining. A developer extending the code should additionally read §11 (ALE) and §15 (the DAE and the colored Jacobian) in full.

---

## 1.2 Scope: the class of problems modeled

Pyrolysis.jl targets the **one-dimensional, through-thickness** decomposition of a planar sample. The spatial domain is a column of material of thickness $L$ and cross-sectional area $A$; the only resolved spatial coordinate is the axial coordinate $z$ (see §1.5.1). The unresolved lateral plane carries the area $A$, which may itself vary in time to represent lateral (radial) shrinkage or swelling (§10). A line may also be read in cylindrical or spherical coordinates, $z$ then being the radius (the mesh's `coordinates`, §13). A mesh of two dimensions resolves a second coordinate for conduction, reactions and gas transport, on a fixed mesh or on one that moves with the solid (§1.2.2): a planar section of a given depth, or the meridian section $(r,z)$ of a body of revolution about the axis $r=0$.

The state of the material is described, in every finite-volume cell $i$, by:

- the **component masses** $m_{j,i}$ [kg] of every chemical component $j \in \{1,\dots,N_C\}$ — the integrated unknowns; the **mass concentrations** $\xi_{j,i} = m_{j,i}/V_i$ [kg·m⁻³] that every constitutive law reads are derived from them — and
- one **energy state**: the cell temperature $T_i$ [K] (the default), or the cell's sensible-enthalpy inventory $H_i = \sum_j m_{j,i}\,h_j(T_i)$ [J] (`energy_state = :enthalpy`), from which the temperature is recovered (§1.4.2).

The choice of mass concentration $\xi_j$ (rather than mass fraction $Y_j = \xi_j/\rho$) as the constitutive species variable is deliberate: it makes the species conservation law a plain transport equation with a reaction source, with no embedded density derivative, and it is the form first-order kinetics naturally produce; a reaction of any other order reads its reactant's conversion against a constant of the cell, its reference (§6.1, §6.4). Integrating the cell masses themselves makes the discrete mass balance exact: a cell's mass changes only by its reaction sources and its face fluxes, and a moving cell's change of volume needs no correction term (§3.2, §11.3.4). Further unknowns are introduced only when the corresponding physics is enabled — on a moving mesh (`use_ale = true`) the node positions $z_n$ (differential) and node velocities $w_n$ (algebraic, held by the cells' volume balances; §11.3), or, where a closure moves a mesh of two or three dimensions, the node positions and one multiplier $\phi_i$ per cell (algebraic; §11.3.5); under `RADIATIVE_TRANSFER` the hemispherical fluxes $I^\pm_f$ of every face and the beams of a collimated or cone heater (algebraic; §8); under a lateral-shrinkage law the conversion-history pair $(G_i, m_{\mathrm{dry},i})$ of every cell and the cross-section area $A$ with its lateral strain rate $\theta_A$ (algebraic; §10).

### 1.2.1 Intended applications

The solver is designed for, and validated against, the following experiment and material classes (the shipped `examples/` directory exercises each):

- **Cone calorimetry.** A sample is irradiated at a controlled flux (commonly 25–75 kW·m⁻²) while surface temperature, mass-loss rate (MLR), and a heat-release-rate proxy are recorded. The exposed top face takes a radiative-plus-convective boundary condition; the back face is typically adiabatic or a lumped loss, and impermeable. Examples `06_cone_calorimeter.jl` (5.8 mm of PMMA under 25 kW·m⁻² on a moving mesh, with cell deactivation) and `07_douglas_fir_cone.jl` (12 mm of charring Douglas fir under 75 kW·m⁻² on a moving mesh, with gas transport and surface absorption) are the reference configurations.
- **Idealized thermal-analysis experiments.** Thermogravimetric analysis (TGA), differential scanning calorimetry (DSC), and microscale combustion calorimetry (MCC) can be idealized as a thin, thermally-thin sample with a prescribed heating rate. In the limit of a single well-mixed cell, the species equations reduce to the 0-D Arrhenius mass-loss ODE that TGA inversion assumes; this idealization underpins the single-reaction verification case in §18 (Verification & Validation).
- **Charring, non-charring, and intumescent solids.** Non-charring polymers (PMMA) leave essentially no residue; charring solids (wood) form an insulating char layer with conductivity and porosity that differ sharply from the virgin material; intumescent coatings swell by orders of magnitude. The component/reaction/property-function machinery (§4) plus the bulk-density volume law and lateral-shrinkage law (§10) span all three.
- **Pressure-treated and wet wood / moisture transport.** Hygroscopic materials hold water that desorbs and evaporates endothermically, migrates as vapour under pressure and concentration gradients, and condenses or is resorbed wherever the vapour stands above its equilibrium pressure. The phase change of a liquid toward sorption equilibrium with its vapour (§6.7) and gas transport (§9, Gas-Phase Mass Transport & Pressure; declared by the material) handle these; `07_douglas_fir_cone.jl` and the moist-wood validation suites (§18.6.3) exercise them, and `08_pressure_treated_wood_cone.jl` carries ThermaKin's one-way drying step.

### 1.2.2 What is **not** modeled

The scope boundary is as important as the scope itself. The following are explicitly out of scope:

- **Multi-dimensional geometry without all of a line's physics.** On a line the cross-section $A$ is a scalar gauge, not a resolved 2-D/3-D field, and lateral shrinkage is a column-global area scaling driven by an empirical law (§10), not a resolved lateral transport. On a mesh of quadrilaterals (dimension $D=2$) `solve` runs conduction, isotropic, or anisotropic for a material whose conductivity is given per material axis (`PerAxis`, §4.4.11) under the problem's `orientation`, the frame of the material's axes, each face's conductivity tensor formed from the frame at the face and the cell's conductivities along the axes (§7.1.3); the material's reactions, per-tag thermal conditions and symmetry tags (§12.7.6); and gas transport (§9.6). The mesh is a planar section (`box_mesh`, `cell_mesh`, and the polar meshes `annulus_mesh` and `sector_mesh`, §13.9.7), whose cross-section measure is its depth [m], or, with `coordinates = Cylindrical()`, the meridian section $(r,z)$ of a body of revolution about the axis $r=0$, whose measure is the wedge angle $\Theta$ [rad] it is revolved over (§13.2.6). A meridian section holds a body, its material and its loads symmetric about the axis: no field varies with the angle, the azimuth is a principal direction of the material's frame, and on the axis the radial direction is a principal direction of the conductivity tensor and, where gas moves, of the gas transport's (§7.1.3). A solid disc in planar coordinates is run as an annulus with a small insulated hole, whose error the verification cases give (§13.9.7, §18.2.1). The mesh is fixed, or it moves in one of three ways: under the column closure (`closure = :column`, the default on a mesh of quadrilaterals that declares its columns), every node keeping to the direction of its column; under the potential closure (`closure = :potential`, the default on every other mesh), meant for a slab between slip walls with one free surface (§11.3.5); or with a prescribed mesh velocity, for verification, the material neither reacting nor changing phase (§11.7.7). On a meridian section the radial component of every node on the axis is held at zero in each. Under either closure symmetry planes and slip walls may lie at any angle (under the column closure along the columns or normal to them), and under `deformation = true` the cells carry the deformation gradient, a meridian section's included (§11.3.5). The potential closure without walls runs, but it is not a model of a body shrinking freely on several sides: its minimum-norm velocities are not the body's mechanics, and a body with no wall and no held end has no model under either closure. Gas transport, an orientation and a lateral shrinkage law run on a moving mesh of two dimensions under the column closure alone: its cells are the solid's, the material's frame at a face is convected by the gradient of the mesh map there (§7.1.3), and under the law the section stretches across its columns by $\lambda_A=(A/A_0)^{1/2}$, a planar section's depth by the same ratio (§10.6, §11.3.3). `setup` refuses each of the three under the potential closure, under a prescribed mesh velocity and on hexahedra that move, and the law also where the columns do not run along a coordinate axis, on a meridian section the axis of revolution. A full ring declares no columns and so moves under the potential closure, without the three; a sector between two symmetry planes is its form under the column closure (§13.9.7). Gas moves through every interior face between cells that hold it, and through every boundary tag under that tag's mass condition, whose parameters may vary along the tag (§9.4): each side of a face enters a line's interface law with its transport coefficients along the face normal, which under an orientation are formed from the values along the material axes where the permeability, the gas transfer coefficient or the conductivity differs between them (§9.6). The flux through a face is the two-point flux between the cell centres, which is the flux along the normal where the mesh is K-orthogonal for the gas, the direction $\mathbf C\hat{\mathbf n}$ of the flux on each side lying along the line of the centres; the part of the flux that runs along a face is not modeled. `setup` refuses a mesh whose largest defect at the start is above 1°, fixed or moving. On a fixed mesh where that direction changes with the state the solve ends at the first accepted step past 1°; on a moving mesh, whose rows can tilt further, it ends at the first accepted step where the two-point flux leaves out more of a face's conductance along the grain than `DROPPED_CONDUCTANCE_LIMIT`, or where the rows alternate from one column to the next by more than `ROW_ALTERNATION_LIMIT`, each end with outcome `:misaligned`. The two limits end a solve whose flux may be far off and do not bound the error of one that runs on (§9.6, §13.6.1). Where gas moves, `setup` also refuses an orientation that turns by more than 50° between the two cells of a face (§7.1.3). It refuses a pooling film on a moving mesh of more than one dimension, and on a fixed one on a tag whose faces do not all look along the mesh's last coordinate direction (§9.4.2). Where the gas cannot move (no open pore channel, and no mass condition other than `ImpermeableBC` or a zero `MassFluxBC`) a gas-bearing material runs on a mesh moved in any of the three ways: a gas a reaction produces stays in its cell, and the outflow through the boundary is zero except where a prescribed mesh velocity carries every component through a moving boundary face (§12.9.1). `setup` also refuses on a mesh of more dimensions in-depth radiation, the equidistribution correction, deactivation (element death, §14.5, is a building block `solve` does not call), an interface with a finite contact conductance or a seal (§12.8.4), and a per-axis property without an orientation (§4.4.11). Areas, volumes and every extensive output of a mesh of two dimensions are those of its cross-section measure: of its depth on a planar mesh, which a lateral shrinkage law moves, and of the wedge on a meridian section (§13.2.5, §13.2.6). Meshes of hexahedra ($D=3$) are planar and run on the same code, gas transport on a fixed mesh included, one verification case covering their steady conduction under a turned frame on a fixed mesh (V-HC-13, §18.2.1) and `test/multid/test_reduction.jl` holding the rows of a box of hexahedra that moves gas, with and without the material's frames, to the line's; moving, they take the potential closure by default, and on them the validity test of a moving mesh, positive Jacobian determinants at the cell corners, does not prove a trilinear cell unfolded (§11.8). A material's phase changes (§6.7) and regions that hold different components (§12.8.4) are not refused on a mesh of more dimensions either, planar or meridian: they run on the same code. The phase change of bound water runs, with gas transport, on the planar section of the Douglas fir deck open at both sides, fixed or moving with the solid (`examples/douglas_fir_deck.jl`, `test/multid/test_douglas_fir_section.jl`); regions have no test or verification case on such a mesh, and a region that holds gas and one that holds none meet only across a sealed interface, which such a mesh refuses.
- **Full two-temperature gas.** The gas phase is *not* given its own energy equation with a separate gas temperature. Gas is assumed to be in local thermal equilibrium with the matrix at the cell temperature $T$: it stores sensible heat like every other phase, and its flux relative to the skeleton carries its sensible enthalpy across the cell faces (§1.4.3, §7).
- **Liquid-water transport.** Moisture is water held in the cell wall: it rides the skeleton and leaves or arrives only through its vapour, by the phase change of §6.7, which also condenses and resorbs the vapour driven inward from the drying front. Below the fibre saturation point (a moisture content of about 0.3, dry basis) the bound water itself is immobile; its diffusion along the column, across the grain or along it, is what the vapour transfer coefficient of virgin wood stands for, as a constant. Across the grain its measured size rises from about $0.05$ to $2\times10^{-6}$ m²/s between 5 and 18 % moisture; along the grain it is 2–100 times larger (§9.2.1). Above fibre saturation, capillary flow of free water is missing (§1.8.1).
- **Multi-reactant reactions.** A `Reaction` has one reactant by construction: its `reactant` field is one component index. The reactant is consumed with unit mass stoichiometry and products are explicit yields summing to 1.0 (§6). ThermaKin supports bimolecular reactions and Gpyro V2 supports gas-consuming oxidative schemes; these cannot generally be reproduced by sequences of single-reactant steps. Several reactants, each with its own order and mass stoichiometry, are an open item (§1.8.1).
- **Pressure- or oxygen-dependent kinetics, and distributed activation energy.** The Arrhenius pre-exponential $A_i$ is temperature-independent, the rate has no explicit pressure or oxygen factor, and there is no built-in distributed-activation-energy (DAEM) tooling (§6). A reaction order other than one acts on the conversion of the reactant against its lineage inventory (§6.4); the networks with no such inventory are refused (§6.5.5).

These exclusions are not accidental: they are the modeling simplifications that make the 1-D solver fast, type-stable, and differentiable with respect to its state, and they are shared (to varying degrees) by the reference codes discussed in §1.6.

---

## 1.3 Design philosophy: a generalized model with optional physics

The organizing principle of Pyrolysis.jl is a **single generalized model with opt-in physics layers**. Rather than maintaining separate solvers for "simple conduction," "charring wood," and "pressure-driven char," the code expresses one general residual and selects which physical terms are active through the *types* of the definition it reads. `setup` turns a `PyrolysisProblem` and the solve keywords into a `ResidualDefinition` whose state layout, kernel tuple, gas-transport model and mesh closure are type parameters, so the residual specializes at compile time without runtime branching and without method explosion: there is exactly one residual method (`test/jacobian/test_allocations.jl` asserts it), and a physics option that is off contributes no kernel, no rows and no work.

### 1.3.1 What `setup` decides

`setup(problem; ...)` (file `src/Integration/setup.jl`; `solve` calls it) makes each of the following choices once, from the problem and the keywords:

| Choice | Decided by | What it changes |
|---|---|---|
| Energy state | `energy_state` (`:temperature`, the default, or `:enthalpy`) | the energy row of every cell carries $T_i$ or $H_i$ (§1.4.2, §3.3.5) |
| Mesh motion | `use_ale`; on a mesh of two or three dimensions `closure` and `slip` | node positions (differential) and node velocities (algebraic, the balance rows of `BalanceRowClosure`) join the state on a line and under a prescribed mesh velocity; on a mesh of more dimensions that a closure moves (`PotentialClosure`) the state holds one multiplier per cell and no velocities: `closure = :column`, the default on a mesh of quadrilaterals that declares its columns, keeps every node to the direction of its column, and `closure = :potential`, the default on every other mesh, leaves it every direction no wall holds; `slip` holds at zero on a tag's nodes a velocity component (`tag => k`) or the component along the normal the tag's faces share (`tag => :normal`) (§11.3.5); on a meridian section the radial component of every node on the axis is held at zero, and on a moving mesh the normal component of every node of a symmetry tag; without `use_ale` every node is pinned |
| Orientation | the problem's `orientation` (a fixed mesh of two or three dimensions, or one of two dimensions moving under the column closure) | the frame of the material's axes, evaluated once at every face centre of the reference geometry and checked there (finite, every entry of $\mathbf Q^{\mathsf T}\mathbf Q-\mathbf I$ within $10^{-8}$); where the material's conductivity law differs between two of its axes, the conduction and thermal boundary kernels hold the table of frames (`FaceFrames`; on a moving mesh `ConvectedFrames`, the frames convected by the mesh map's gradient at each face and formed once per residual) and form each face's tensor from the frame there and the cell's conductivities along the axes (§7.1.3); where gas moves and its conductivity, permeability or gas transfer coefficient law differs between two axes, the gas transport kernel and the gas-bearing boundary faces hold the frames too and take each cell's coefficients along the face normal (§9.6), the frame turning by at most 50° between the two cells of a face; otherwise one conductivity and one set of transport coefficients per cell |
| Mirror datum | the condition set's `symmetry` tags and the mesh's axis faces (two or three dimensions) | the cells on those faces take their mirror neighbour's datum in the gradient fit (`with_mirror`, §7.1.3), which the two-point form below has none of; under the material's frames, in either form, each such face's normal must be a principal direction of the frame there, for every group of axes that share a conductivity law or, where gas moves, a gas transport law, and of the tensor at the start (§7.1.3, §12.7.6) |
| Conduction form | the mesh, the orientation and the material's laws (fixed mesh of two or three dimensions) | where at every face that can carry heat or gas, and for every group of material axes that share a conductivity law or (where gas moves) a gas transport law, $\mathbf K\hat{\mathbf n}$ lies along the line the flux is taken along to $10^{-10}$ whatever the state (`_aligned`), the two-point form (`TwoPoint`, `with_two_point`): no gradient fit, mirror or held-face table, a boundary face conducting $(\hat{\mathbf n}\cdot\mathbf K\hat{\mathbf n})(T_s-T_i)/d$, and cell rows that reach the face neighbours alone in the Jacobian's pattern; otherwise the transmission flux with its cross part (§7.1.3, §15.10) |
| Mesh correction | `correction`; by default a rule | `EquidistributionCorrection` where the mesh moves, cells are deactivated and some cell, converted completely, would fall below the deactivation threshold; the inventories then cross the faces at the relative velocity (`RelativeFluxKernel`, §11.7) |
| Radiation | `radiation_model` | under `RADIATIVE_TRANSFER` the face fluxes of the radiation field (algebraic) and `RadiativeTransferKernel`; otherwise the incident flux enters the surface energy balance (§8) |
| Gas transport | material model, mass conditions and, on a mesh of more dimensions, the mesh | `LumpedTransfer` or `DustyGas`, with `GasTransportKernel` where gas can move (an open pore channel, or a mass condition other than `ImpermeableBC` or a zero `MassFluxBC`); sealed gas retains its pore EOS. On a mesh of more dimensions the K-orthogonality defect of the faces that carry gas at the start is logged above $10^{-8}$ rad and refused above 1° (`GAS_ORTHOGONALITY_TOLERANCE`); on a fixed mesh where the direction of the flux changes with the state it is read at every accepted step, and past 1° the solve ends with outcome `:misaligned` (§9.6). A moving mesh of more dimensions carries gas on two dimensions under the column closure alone, and there the solve ends with the same outcome where a face's dropped conductance or the rows' alternation passes its limit (`DROPPED_CONDUCTANCE_LIMIT`, `ROW_ALTERNATION_LIMIT`; §13.6.1) |
| Cross section | the material's `lateral_shrinkage_law` | the conversion-history pair per cell and the global rows of $A$ and $\theta_A$ (`LateralShrinkage`, §10); needs `use_ale = true`, on a line planar coordinates and on a mesh of more dimensions quadrilaterals under the column closure, their columns along a coordinate axis, where every node also moves across the columns by the law's uniform stretch (`LateralStretch`, §10.6, §11.3.3) |
| Burnout | `deactivation`, `threshold`, `band` | `CellDeactivation`: an event that removes cells whose reactive inventory falls below the threshold (§14) |
| Material axis | the line's `material_axis`; on a mesh of two or three dimensions the problem's `orientation` | on a line a material with per-axis $k$, $\kappa$ or $\lambda$ (`PerAxis`) is solved along that axis (`along_axis`, §4.4.11), and refused without one; on a mesh of more dimensions it is refused without an orientation, and under one its conductivity, permeability and gas transfer coefficient are each mixed along each axis (§4.4.11, §7.1.3, §9.3.1) |
| Regions and interfaces | the problem's `regions` and `interfaces` | the `ComponentMask` of the components each cell holds (identity rows for the others), the per-face contact resistances of `ConductionKernel`, the faces `GasTransportKernel` closes to gas, and the Lagrangian nodes of such interfaces under a correction (§12.8.4) |

The kernels run in a fixed order, each present only when its physics is: `ReactionKernel`, `PhaseChangeKernel`, `GasTransportKernel`, `RadiativeTransferKernel`, `ConductionKernel`, `ThermalBoundaryKernel`, `RelativeFluxKernel` (`_kernels`, `src/Integration/setup.jl`). The order matters where one kernel reads another's output: on a mesh of more dimensions the thermal boundary kernel reads the cell gradients that conduction writes and, under the material's frames, the cells' conductivities along the axes, and the blowing models of its surface balance read the outward gas fluxes of its own faces, which it solves with the balance, before the relative fluxes of a corrected mesh enter (§7.6, §15.3).

The layout's type parameters are read by `@inline` accessors with zero runtime cost:

```julia
@inline is_moving(::StateLayout{NC,E,Mov}) where {NC,E,Mov} = Mov
```

The entry point `residual!(du, u, def::ResidualDefinition, t, ws::ResidualWorkspace)` (file `src/Assembly/residual.jl`, reached through `Pyrolysis.Internal`) runs the same sequence for every configuration — the state mapping `derive!`, the node corrections, the kernels in order, the mesh closure's rows, the external sources, the row assembly (§15.3). Its buffers are built once per problem, and once per dual-number type the Jacobian evaluates the residual at (`ResidualWorkspace`, `src/Assembly/definition.jl`); a configuration without a moving mesh carries no position or velocity rows, every gas-bearing configuration evaluates its pore EOS, including sealed gas.

> **Implementation note.** `_gas_transport` chooses the transport model, `_installed_correction` the default correction, `_kernels` the kernel tuple, and `_require_supported` refuses a problem that needs physics its mesh does not support (`src/Integration/setup.jl`). The layout, closure and kernel types are not exported at the top level; they are reached through `Pyrolysis.Internal` or their submodules (`Pyrolysis.States`, `Pyrolysis.Closures`, `Pyrolysis.Kernels`).

### 1.3.2 Opt-in physics layers

The same opt-in philosophy governs the constitutive layers. Each of the following is off (or set to its cheapest closure) by default and is enabled only when the problem requires it:

- **Radiation in depth.** `SURFACE_ABSORPTION`, the default, routes the incident flux of a `RadiativeFluxBC` through the surface energy balance, with no volumetric deposit, at $O(1)$ cost; `RADIATIVE_TRANSFER` carries radiation through the solid, every cell absorbing and emitting, as a gray two-stream field of face fluxes that are algebraic unknowns of the state, which keeps the Jacobian banded. The two models are mutually exclusive (§8).
- **Gas transport.** The material declares lumped superficial transfer or dusty-gas
  friction. Both include independent Darcy permeability and use the same pore
  EOS and conservative total-flux interface matching (Chapter 9).

The cost of an optional layer is therefore paid only when it is used, and the selected configuration must be checked against the specific reference model before comparing results (§1.6).

### 1.3.3 Implementation goals stated up front

Three implementation properties are treated as first-class requirements throughout the code, and they drive many modeling micro-decisions documented in later chapters:

1. **Type stability.** Every hot-path function is written so the Julia compiler can infer concrete types, using heterogeneous tuples for the component/reaction lists and `@generated` or recursive tuple functions to unroll loops over $N_C$ components and $N_R$ reactions (e.g. `_sum_specific_vol`, `_heat_capacity_sum`, `_volume_change_rate`). The number of components $N_C$ and reactions $N_R$ are static type parameters of `Material{NC,NR,…}` (§4), and every physics option is a type parameter of the definition the residual reads.
2. **Allocation-free assembly.** The residual and the colored Jacobian evaluate with zero heap allocation per call. All scratch storage lives in the derived state and the kernel contributions of the `ResidualWorkspace`, with twins for each dual-number element type built on first use; the state mapping `derive!` is the only reader of the state vector and the row assembly the only writer of its derivative (§15.2). A dedicated test (`test/jacobian/test_allocations.jl`) asserts zero bytes for one residual and one Jacobian evaluation on every configuration it builds, in both energy forms.
3. **AD-compatible local derivatives.** Geometry, caloric inversion and property
   evaluations propagate `ForwardDiff.Dual` numbers. The colored Jacobian
   differentiates the evaluated residual on its selected branch. Trial-state
   guards use C¹ joins for temperature, positive masses and positive divisors
   (§13); these extensions do not make inadmissible physical pore volumes
   acceptable. Gas interface and coupled boundary solves supply implicit first
   derivatives only at qualified, converged roots with nonsingular local
   Jacobians (§9). Upwind choices use primal values, and their derivatives can
   differ across flow reversal. Degenerate channels and vacuum use the explicit
   branches specified in §9, without a claim of global smoothness or a unique
   derivative at every branch intersection. Sensitivity calculations (§17) must
   remain within the corresponding local differentiability assumptions.

These requirements make the evaluated constitutive branches and their numerical
qualification part of the residual's derivative contract.

---

## 1.4 The energy equation

The single most important modeling decision in Pyrolysis.jl is the form of the energy equation. The code solves the energy balance of a one-temperature porous medium: the pore gas is in local thermal equilibrium with the matrix, **every component stores sensible heat**, and the gas flux relative to the skeleton carries its sensible enthalpy across the cell faces. The conserved quantity is the sensible-enthalpy content of the material, and the integrator carries either the cell temperature or the cell's sensible-enthalpy inventory (§1.4.2). This subsection states the balance, derives the temperature equation from it, and explains how it maps onto the reference codes.

### 1.4.1 The energy equation and its derivation

Let $\xi_j$ be the bulk mass concentration of component $j$, $\mathbf v_s$ the velocity of the skeleton (every condensed component moves with it), and $\mathbf J_g = \xi_g(\mathbf v_g - \mathbf v_s)$ the gas mass flux *relative to the skeleton* — the quantity the lumped and dusty-gas closures return (§3.4, §3.5, §11.1.2). Every component's enthalpy is written on one datum as $h_j^0 + h_j(T)$, with $h_j^0$ its formation enthalpy at $T_{\text{ref}}$ and $h_j(T)=\int_{T_{\text{ref}}}^{T} c_{p,j}\,dT'$ its sensible enthalpy. The species balance is $\partial_t\xi_j + \nabla\!\cdot(\mathbf v_s\xi_j) = \omega_j - \nabla\!\cdot\mathbf J_j$, with $\mathbf J_j = 0$ for condensed $j$ and $\omega_j = \sum_r \nu_{r,j}\,r_r$ the net production by reaction.

**The conservative balance.** The total enthalpy has no reaction source: per bulk volume,
$\partial_t\sum_j \xi_j(h_j^0+h_j) + \nabla\!\cdot\big(\mathbf v_s\sum_j\xi_j(h_j^0+h_j)\big) + \nabla\!\cdot\sum_g (h_g^0+h_g)\mathbf J_g = -\nabla\!\cdot\mathbf q_{\text{cond}} + Q_{\text{rad}}$.
Subtracting $h_j^0$ times each species balance leaves the formation term $-\sum_j h_j^0\,\omega_j$ on the right. With the heat of reaction at the local temperature, $h_r(T) = \sum_j \nu_{r,j}\big(h_j^0 + h_j(T)\big)$ — the calibrated, DSC-style datum (§6.6.3) — that term is $-\sum_r r_r\big(h_r(T) - \sum_j\nu_{r,j}h_j(T)\big) = Q_{\text{rxn}} + \sum_j \omega_j h_j(T)$, so the sensible enthalpy obeys

$$
\partial_t\Big(\sum_j \xi_j h_j\Big) + \nabla\!\cdot\Big(\mathbf v_s \sum_j \xi_j h_j\Big) + \nabla\!\cdot\Big(\sum_g h_g \mathbf J_g\Big)
= -\nabla\!\cdot\mathbf q_{\text{cond}} + Q_{\text{rad}} + Q_{\text{rxn}} + Q_{\text{pc}} + \sum_j \omega_j\,h_j ,
\tag{1.1}
$$

with $Q_{\text{rxn}} = -\sum_r h_r r_r$ the reaction heat (§1.5.3) and $Q_{\text{pc}} = -\sum h_{\text{pc}} r_{\text{pc}}$ the heat of the phase changes (§6.7). The last term converts the heat of reaction, quoted at the local temperature, to the sensible-enthalpy datum. Equation (1.1) is what the cell rows of the code integrate (§1.4.4).

**The temperature equation.** The storage coefficient is the **mixture volumetric heat capacity**

$$
\rho c_{p}^{\text{eff}}(T,\boldsymbol\xi)
= \sum_{j=1}^{N_C} \xi_j\,c_{p,j}(T),
\tag{1.2}
$$

summed over **every** component, gas included (discretely, the cell's heat-capacity sum $C_i = \sum_j m_{j,i}c_{p,j}(T_i)$, §1.4.4). Expanding each $\xi_j h_j$ in (1.1) with the product rule, substituting the species balances, and using $\nabla h_g = c_{p,g}\nabla T$, the composition terms cancel: $\sum_j h_j\omega_j$ appears on both sides, and $-\sum_g h_g\nabla\!\cdot\mathbf J_g$ cancels the second half of $\nabla\!\cdot(\sum_g h_g\mathbf J_g) = \sum_g c_{p,g}\mathbf J_g\!\cdot\!\nabla T + \sum_g h_g\nabla\!\cdot\mathbf J_g$. Hence

$$
\Big(\sum_j \xi_j c_{p,j}\Big)\frac{D_s T}{Dt}
= -\nabla\!\cdot\mathbf q_{\text{cond}} - \sum_g c_{p,g}\,\mathbf J_g\!\cdot\!\nabla T + Q_{\text{rad}} + Q_{\text{rxn}} + Q_{\text{pc}},
\qquad \frac{D_s}{Dt} \equiv \partial_t + \mathbf v_s\!\cdot\!\nabla ,
\tag{1.3}
$$

whose storage and gas temperature-advection terms correspond to the 1D reduction of ThermaKin Eq. 17 when constitutive laws are matched (§7.8). On a fixed skeleton $D_s/Dt = \partial_t$; on a mesh that moves with the skeleton $D_sT/Dt$ is the mesh-frame rate. Skeleton motion then needs no additional mesh-relative advection term; gas transport remains. Where the equidistribution correction moves the mesh relative to the skeleton, every inventory crosses the faces at the relative velocity $-\mathbf c$ (§11.2.2, §11.6).

**Why the gas is stored.** The gas component mass is an integrated state, so the term $\xi_g c_{p,g}\,\partial_t T$ is retained without a separate gas-temperature unknown. Gpyro V2 neglects gas storage and gas conduction in its default thermal-equilibrium exchange model; `FULL_QSG` retains both. The standard FDS wall model has no pore-gas inventory. Its size is $\varphi\rho_g c_{p,g}$ against the matrix heat capacity: for a char of porosity 0.8 and bulk heat capacity $1.5\times10^5$ J·m⁻³·K⁻¹ holding pore gas at 1 atm and 800 K ($\rho_g \approx 0.44$ kg·m⁻³, $c_{p,g}\approx 1100$ J·kg⁻¹·K⁻¹), about a quarter of a percent of $\rho c_p$ — small for this example, but retained.

### 1.4.2 The two energy states

The integrator carries one energy unknown per cell, chosen by `energy_state`. Both rows are the discrete form of (1.1) on a cell (§1.4.4); they differ in which variable is integrated:

- **Temperature form** (`energy_state = :temperature`, the default): the cell temperature $T_i$, with the row $C_i\,dT_i/dt = E_i - \sum_j h_j(T_i)\,\dot M_{j,i}$, the cell integral of (1.3). Energy is conserved to the integrator's order.
- **Inventory form** (`energy_state = :enthalpy`): the sensible-enthalpy inventory $H_i = \sum_j m_{j,i}h_j(T_i)$, with the row $dH_i/dt = E_i + \sum_j \omega_{j,i}V_i\,h_j(T_i)$, the cell integral of (1.1). The inventory then changes by exactly the integral of its rate (the inventory less the integrated rate is a linear invariant of the semi-discrete system, which every Runge–Kutta step conserves to round-off); the temperature is recovered from $H_i$ and the masses by a regularized inversion of the caloric relation (§3.3.5).

The two rows are one equation: applying the product rule to $H_i$ with the mass rows $dm_{j,i}/dt = \omega_{j,i}V_i + \dot M_{j,i}$ turns either into the other. The conserved density is $\sum_j\xi_j h_j(T)$, not $\rho c_p^{\text{eff}}\,T$, which is not an enthalpy density ($h_j(T) \ne c_{p,j}\,T$ in general); both forms conserve it, and the energy ledger closes exactly in both, to round-off in the inventory form and at the integrator's order in the temperature form (§16.5.2). The temperature form is the default because the temperature is the observable that the property laws and the surface Newton solve read directly, and because it is the form of the reference codes (§1.6); the inventory form is the choice when the energy ledger must close to round-off.

### 1.4.3 Sources and boundary carried enthalpy

The energy equation includes Fourier conduction, the enthalpy carried by
conservative species fluxes, radiation absorption and reaction heat. The
reaction source includes the formation term $\sum_j\omega_jh_j(T)$ in the
inventory formulation (§6–8). Interior mass and energy assembly use the same
species flux; its carried enthalpy is taken at the distance-weighted face
temperature, with the conduction a face adds where its gas flux outweighs
conduction (§7.4.2).

At an exterior boundary the outward flux of species $j$ is $N_j$. Define
$H_s=\sum_jN_jh_j(T_s)$ and
$H_r=\sum_{N_j\ge0}N_jh_j(T_s)+\sum_{N_j<0}N_jh_j(T_{in,j})$.
The reservoir temperature therefore supplies incoming enthalpy even for an
adiabatic or prescribed-heat boundary. For those boundaries the total outward
energy flux is $E_{out}=H_r-q_{prescribed}$, with prescribed heat positive inward.

For an LTE thermal film, its surface-side heat $q_s$ is converted to the
reservoir control surface by $q_r=q_s+H_r-H_s$. The assembled total energy is
$E_{out}=H_r-q_r=H_s-q_s$. The coupled surface root accounts for this incoming
thermal adjustment exactly once; purely outward flow has $H_r=H_s$.
A blowing correlation modifies the film heat law and does not replace this
energy accounting. Chapter 12 derives the coupled temperature, composition
and pressure equations and specifies each boundary's control surface.

---

### 1.4.4 The discrete energy update

Integrating (1.1) over a finite-volume cell $i$ gives the rows the integrator advances (`_energy_row`, `src/Assembly/residual.jl`). With $s_{if} = +1$ when the normal of face $f$ points out of cell $i$ and $-1$ otherwise, the cell's energy right-hand side is

$$
E_i = \big(Q_{\text{rxn},i} + Q_{\text{pc},i} + Q_{\text{rad},i}\big)V_i - \sum_{f\in\partial i} s_{if}\,A_f\,F^{E}_{f},
\qquad
F^{E}_{f} = q_f + \sum_j F_{j,f}\,h_j(T_f),
\tag{1.4}
$$

with $F_{j,f}$ the mass flux of component $j$ through face $f$ along its normal, $F^E_f$ the face's energy flux (conduction plus the sensible enthalpy its mass fluxes carry) and $Q_{	ext{pc},i} = -\sum h_{\text{pc}}\,r_{\text{pc}}$ the heat of the cell's phase changes (§6.7), zero for a material without one. The energy row is then

$$
\text{temperature form:}\quad C_i\,\frac{dT_i}{dt} = E_i - \sum_j h_j(T_i)\,\dot M_{j,i},
\qquad
\text{inventory form:}\quad \frac{dH_i}{dt} = E_i + \sum_j \omega_{j,i}V_i\,h_j(T_i),
\tag{1.5}
$$

with $\dot M_{j,i} = -\sum_{f\in\partial i} s_{if}A_f F_{j,f}$ the face-flux part of the mass rate and $C_i$ the cell's heat-capacity sum $\sum_j m_{j,i}c_{p,j}$ at the trial temperature, smoothly floored at $\rho c_{p,\text{floor}}V_i(0)$ ($\rho c_{p,\text{floor}} = 10^3$ J·m⁻³·K⁻¹, `RHO_CP_FLOOR`) so that a cell emptied of all mass keeps a finite rate. The conductive face flux between the owner cell $o$ and the neighbour cell $n$ of a face is

$$
q_f = -k_f\,\frac{T_n-T_o}{d_o+d_n},
\qquad
k_f = \frac{(d_o+d_n)\,k_o k_n}{d_o k_n + d_n k_o + \eta\,(d_o+d_n)},
\tag{1.6}
$$

with $d_o$, $d_n$ the distances of the two cell centers from the face. The face conductivity $k_f$ is the **distance-weighted harmonic mean** (resistance-in-series) of the two cell conductivities, derived from flux continuity across the interface (the total thermal resistance $R = d_o/(k_o A) + d_n/(k_n A)$ inverts to it); it reduces to $2k_ok_n/(k_o+k_n)$ on a uniform mesh, and the guard $\eta = 10^{-20}$ W·m⁻¹·K⁻¹ makes it vanish continuously, with a finite derivative, as either side's conductivity does (`guarded_harmonic_mean`, `src/Properties/effective_properties.jl`). Gas transport instead matches total species flux across half-cell interface states (§9); independent averaging of its two channels cannot represent all legal material pairs.

> **Implementation note.** Each kernel adds its face fluxes, per unit area along the face normal, and its cell sources to the contributions: conduction in `ConductionKernel` (`src/Kernels/conduction.jl`), the gas mass fluxes and the enthalpy they carry in `GasTransportKernel` (`src/Kernels/gas_transport.jl`), the boundary energy fluxes with outgoing enthalpy at $T_s$ and incoming reservoir enthalpy in `ThermalBoundaryKernel` (`src/Kernels/thermal_boundary.jl`), the reaction sources in `ReactionKernel` and the phase-change sources in `PhaseChangeKernel` (`src/Kernels/phase_change.jl`). The row assembly `assemble_rows!` (`src/Assembly/residual.jl`) is the only writer of the derivative: it scatters each face flux as $-F_fA_f$ into the owner and $+F_fA_f$ into the neighbour and forms (1.5). The kernel order and the full residual sequence are documented in §7.6 and §15.3.

The species equation is solved in conservative form, the cell masses being the unknowns:

$$
\frac{dm_{j,i}}{dt}
= \omega_{j,i}\,V_i + \dot M_{j,i},
\qquad
\omega_{j,i}=\sum_r \nu_{r,j}\,r_{r,i} \pm r_{\text{pc},i},
\tag{1.7}
$$

where $r_{\text{pc},i}$ is the rate of a phase change (§6.7), added to the source of its vapour and taken from that of its liquid, the face fluxes of the gas transport carry gas components only, and where the equidistribution correction moves the mesh relative to the skeleton, every component also crosses the faces at the relative velocity (§3.2.3, §11.6).

---

## 1.5 Units and coordinate conventions

All quantities are SI (see §2 for the complete table). Three conventions are restated here because they fix signs in the governing equations.

### 1.5.1 Coordinate orientation

On a line the single spatial coordinate is the **axial / through-thickness coordinate $z$** [m]:

- $z=0$ is the **bottom / substrate**, at face 1 and the pinned node 1, tagged `:bottom` by default;
- $z=L$ is the **top / exposed surface**, at face $n+1$, tagged `:top` by default.

Heat enters from the **top** (the irradiated face); a charring/receding material shrinks **downward** toward the substrate. The lateral plane carries the cross-sectional area $A$. Boundary conditions are keyed by tag, any symbol the mesh gives a boundary face; there are no numeric boundary ids. Cells are numbered $i=1,\dots,n$ from bottom to top, and the state vector interleaves node and cell blocks in the order node 1, cell 1, node 2, …, cell $n$, node $n+1$ (§3.1.2, §15.1); a user who needs a field should read it through the solution (`sol.T`, `get_profile`, User Guide §9) rather than index the state. On a mesh of two dimensions the last axis plays the part of $z$: `box_mesh` tags its sides `:bottom` and `:top` along it and `:left` and `:right` along $x$, and the fields are read from the solution's snapshots (`snapshot`, `probe`; User Guide §9.4). On a meridian section (`coordinates = Cylindrical()`) the first coordinate is the radius $r\ge0$ and the second the height $z$; `box_mesh` tags the side on $r=0$ `:axis` in place of `:left`, and the faces tagged `:axis` have zero area and take no condition (§12.7.6). The polar meshes tag their inner and outer circles `:inner` and `:outer`, and a sector's first and last rays `:start` and `:stop` (§13.9.7).

### 1.5.2 Flux and divergence sign conventions

- **A face flux is the transport per unit face area along the face normal**, and the normal points from the face's owner cell to its neighbour, out of the domain on a boundary face. On a line every interior face and the last face ($z=L$) therefore have their normal along $+z$ (positive flux = transport bottom → top), and the first face ($z=0$) along $-z$ (positive flux = outflow through the back). Fourier's law $q_f=-k_f(T_n-T_o)/(d_o+d_n)$ gives $q_f>0$ on an interior face when $T_o>T_n$: heat flows upward, from hot to cold, opposite the gradient.
- **The discrete divergence is outflow-positive**: $(\nabla\!\cdot F)_i = (1/V_i)\sum_{f\in\partial i} s_{if}A_f F_f$ is positive when the quantity flows *out* of cell $i$. The rows are extensive (W, kg·s⁻¹): the energy right-hand side (1.4) carries $-\sum_f s_{if}A_fF^E_f$, so a net conductive outflow cools the cell, as physically required.

### 1.5.3 Heat-of-reaction sign convention

The internal (storage) convention is **$h>0$ endothermic (cools)** and **$h<0$ exothermic (heats)**, with $h$ measured per kilogram of the (single) reactant [J·kg⁻¹]. The volumetric reaction heat source carries the minus sign:

$$
Q_{\text{rxn}} = -\sum_r h_r\,r_r,
\tag{1.8}
$$

verified verbatim in `reaction_heat_source` (`src/Physics/kinetics.jl`, `Q -= heats[i]*rates[i]`). Hence an endothermic reaction ($h>0$, $r>0$) gives $Q_{\text{rxn}}<0$ (cooling), and an exothermic reaction ($h<0$) gives $Q_{\text{rxn}}>0$ (heating). The phase change of a liquid (§6.7) adds $Q_{\text{pc}} = -h_{\text{pc}}\,r_{\text{pc}}$ under the same convention: its heat $h_{\text{pc}}>0$ is per kilogram evaporated, so evaporation ($r_{\text{pc}}>0$) cools and condensation ($r_{\text{pc}}<0$) heats.

> **Overload caution (binding).** ThermaKin *publishes* the opposite sign — in its manual $h>0$ denotes an exothermic reaction — so a heat of reaction taken from ThermaKin input is entered in Pyrolysis.jl with its sign flipped and its reaction-extent basis normalized (§6.10.1). Gpyro V2 and FDS use the same convention as Pyrolysis.jl ($h>0$ endothermic; §6.10.2), but their heat basis, units and temperature datum must also be converted when necessary (§6.10). This is overload resolution H1 of the nomenclature (§2); the minus sign in (1.8) is what turns the stored heat into the volumetric source.

Two further nomenclature overloads that recur in this guide and are worth flagging here (full list in §2): the symbol $A$ denotes **cross-sectional area** in the physics chapters (and $A_f$ the area of face $f$), while the Arrhenius pre-exponential is always written subscripted, $A_i$ (or $A_{\alpha\beta}$); and $\chi$ always denotes **pyrolysis progress**, never a cross-section ratio (the area ratio is $A/A_0=\mathrm{law}(\bar\chi)$).

### 1.5.4 Fixed physical constants

The constants used throughout are defined in `src/Materials/constants.jl` (the air molar mass of the Chapman–Enskog estimate is `M_AIR` in `src/Properties/effective_properties.jl`) and match the nomenclature table exactly:

| Constant | Symbol | Value | Units |
|---|---|---|---|
| Universal gas constant | $R_g$ | 8.31446261815324 | J·mol⁻¹·K⁻¹ |
| Stefan–Boltzmann constant | $\sigma$ | 5.670374419×10⁻⁸ | W·m⁻²·K⁻⁴ |
| Reference temperature | $T_{\text{ref}}$ | 298.15 | K |
| Reference pressure | $P_{\text{ref}}$ | 101325 | Pa |
| Reference molar mass (air, Chapman–Enskog estimate) | $M_{\text{ref}}$ | 0.029 | kg·mol⁻¹ |

The numerical constants and defaults — the property bracket, the floors of the state mapping, the deactivation threshold and band — are tabulated in the numerical-constants table of §2 (Nomenclature).

---

## 1.6 Relation to ThermaKin2Ds, Gpyro V2, and the FDS solid-phase model

These codes share several conservation laws and constitutive models, but their
inputs and predictions are not interchangeable. Comparisons below concern the
versions and formulations listed in §1.6.5. A correspondence between individual
terms does not establish equivalence of the complete models.

### 1.6.1 ThermaKin2Ds

ThermaKin2Ds supports 1D, Cartesian 2D and axisymmetric 2D objects. Heat and gas
transport are resolved in both coordinates of its 2D formulations; deformation
and external radiative transfer are restricted to the primary coordinate.
Its numerical elements carry component masses and temperature, change thickness
with deformation, and are split or combined before a step (TK §§1.3, 2–3).

The all-component heat-capacity sum and gas temperature-advection term in
TK Eq. 17 correspond to the 1D temperature balance derived here, after matching
the heat convention, deformation and radiation terms. ThermaKin2Ds permits one
or two reactants; a Pyrolysis.jl `Reaction` has one. TK uses
positive reaction heat for exothermic reactions; Pyrolysis.jl uses positive
heat for endothermic reactions. Porting also requires matching the reaction
extent and mass basis (§6.10.1).

### 1.6.2 Gpyro V2

Gpyro V2 separates condensed and pore-gas inventories. It provides 0D,
1D and multidimensional transport calculations; the comparisons here use
its 1D formulation with the relevant transport and deformation options
enabled. Condensed species masses determine cell volume through the mixture
bulk density. The axial deformation modes and their limitations are described
in §11.9; multidimensional transport does not establish general
multidimensional deformation support.

With pressure and gas-species transport enabled, V2 combines Darcy flow with
mass-fraction diffusion. Its working thermal comparison uses a common gas
and solid temperature. The default equilibrium exchange omits gas heat
storage and gas conduction; `FULL_QSG` includes both. The documented
separate gas-energy equation has no corresponding solve in the pinned
driver (§7.8.2). V2 advances condensed species masses directly with a
reaction-rate correction for overconsumption and uses a directional thermal
solver (§§13.11 and 15.13). These choices affect both the model to be matched
and its numerical error.

### 1.6.3 The FDS solid-phase pyrolysis model

The comparison concerns FDS 6.11.0's standard 1D thermally thick wall model,
not the scope of FDS as a whole. FDS also documents an `HT3D` heat-transfer
option. The standard model combines conduction, reactions, a changing solid
grid, and coupling to the surrounding CFD gas. It assumes instantaneous
release of generated gas; it does not solve pore-gas storage or transport.
Reaction and gas/solid enthalpy accounting still matter (§7.8.3).

FDS permits concentration-order, oxygen and temperature factors in its reaction
rates. Pyrolysis.jl supports the concentration-order factor but omits the explicit
oxygen and temperature-power factors. FDS offers surface absorption by default
and a two-flux model for in-depth absorption and emission. Pyrolysis.jl's
radiative transfer is also a two-stream model with emission; it differs in the angular
factor, the exact cell integration and the implicit coupling (§8.9.3).
The implemented FDS thickness rule is discussed in §10.11.3, including a
discrepancy between the 6.11.0 manual and source.

### 1.6.4 Summary contrast

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Geometry in this comparison | full pyrolysis solves in 1D; planar and axisymmetric 2D, and 3D on hexahedra: conduction, reactions and gas transport, on a moving mesh in 2D alone and under the column closure (§1.2.2) | 1D, Cartesian/axisymmetric 2D | deforming 1D; multidimensional transport also available | standard 1D wall; `HT3D` separately documented |
| Pore-gas heat storage | included | included | optional in thermal equilibrium; no separate gas-enthalpy solve | no pore-gas inventory |
| Heat sign, positive | endothermic | exothermic | endothermic | endothermic |
| Gas transport | lumped superficial transfer or dusty-gas friction, each with optional Darcy flow | volume-fraction-gradient law | Darcy and mass-fraction diffusion when enabled (§9.12.2) | instantaneous release |
| Time integration | mass-matrix DAE; `Rodas5P` by default | Crank–Nicolson in primary direction, explicit transverse terms | direct mass updates; directional semi-implicit enthalpy solve | Crank–Nicolson conduction and separate reaction/grid updates |
| Deforming grid | node positions and velocities in the coupled system | changing elements with splitting/combining | changing 1D control-volume thicknesses | thickness update and remeshing |

Pyrolysis.jl forms its state Jacobian by colored automatic differentiation
(`src/ColoredJacobian/colored.jl`). This is an implementation fact, not evidence
that the other codes cannot be differentiated. Whole-solve parameter
sensitivities supported here use finite differences (§17).

### 1.6.5 Primary sources and version scope

Solver comparisons in both guides use **Gpyro V2** at commit
[`bff0126`](https://github.com/Gedeben/GPYRO-V2/tree/bff0126c68f2a35c084ef04490ae327185f281a3).
Gpyro V2 and FDS comparisons check the relevant guide equations against
active source paths. Where they disagree, the text identifies the difference
and follows the implementation for claims about executable behavior.
ThermaKin2Ds comparisons are supported by its manual. Its source is not
redistributable and is not in the repository, and the formulation statements
here are not checked against it. Behavior measured in the matched
ThermaKin2Ds 7 runs (§18.1.3), such as where its boundary conditions act, is
identified as measured.
A documented equation or input flag alone does not establish a working option.

The abbreviations used in the comparison sections identify these sources:

- **TK:** ThermaKin2Ds v2, especially Eqs. 1–23 and §3. This formulation
  is distinct from earlier ThermaKin.
- **GP:** the [technical guide distributed with Gpyro V2](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/documentation/gpyro_technical_guide.pdf),
  read alongside the [V2 user guide](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/documentation/gpyro_users_guide.pdf) and the
  pinned source linked in each comparison. The technical guide retains a
  0.800 cover label but includes revised mass and thermal solver sections
  (§§6.5 and 6.8); the program revision above defines the comparison scope.
- **FDS:** [FDS 6.11.0 mathematical model, solid-phase chapter](https://github.com/firemodels/fds/blob/FDS-6.11.0/Manuals/FDS_Technical_Reference_Guide/Solid_Chapter.tex),
  its user guide and [wall implementation](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90).
  Source behavior takes precedence where the manual and implementation disagree.

The Pyrolysis.jl side is checked against the implementation paths cited in each
chapter. Equation mappings state their assumptions and do not establish
whole-model equivalence. Numerical agreement requires matched runs; performance
claims also require matched workloads and timing boundaries.

All Gpyro verification overlays use the pinned V2 revision, all FDS overlays
run FDS 6.11.1, whose solid-phase formulation the comparison sections read in
the 6.11.0 manual and source cited above, and all ThermaKin2Ds overlays use
ThermaKin2Ds 7 built from its source with only a start-time-banner portability
change (§18.1.3). Each comparison runs at
coarser and finer time steps and a finer mesh, with mesh spacing and
observation conventions documented for each case. The same runs are timed,
and each case compares cost at matched accuracy.

The counts, times, memory peaks and results this guide quotes for Pyrolysis.jl were
measured up to December 2026 on Julia 1.13.0 with ForwardDiff 1.4.6, OrdinaryDiffEqCore
4.18.0, OrdinaryDiffEqRosenbrock 2.7.4, OrdinaryDiffEqSDIRK 2.9.6, LinearSolve 5.18.1 and
SciMLBase 3.56.1; other versions change the step counts and the last digits of the
results.


---

## 1.7 Document roadmap

The Technical Reference Guide proceeds from continuum theory to discretization to numerics to verification:

- **§2 Nomenclature** — the verbatim symbol table and the three sign conventions; binding overload resolutions.
- **§3 Governing Equations of the Continuum Model** — the full coupled PDE system and its discrete unknowns, the gas-vs-solid species transport, the energy balance and its two energy states, the ideal-gas pressure closure, deformation as mesh motion, and side-by-side comparison tables with the reference codes.
- **§4 Materials & Property Functions** and **§5 Effective Properties & Mixing Rules** — the constitutive layer: components, phases, property-function types and the derivatives automatic differentiation takes of them, skeletal porosity, and the conductivity/transfer/permeability mixing rules.
- **§6 Reaction Kinetics** — the Arrhenius rate law, smooth temperature gates, the one-sided depletion limiter, stoichiometry, and the heat-of-reaction source.
- **§7 Heat Conduction, Gas Convection & Energy Assembly** — Fourier conduction, the gas enthalpy flux, the energy rows, and the residual sequence.
- **§8 Thermal Radiation** — surface absorption and radiative transfer in the solid: the two-stream rows, the boundaries, the source and the mesh criterion.
- **§9 Gas-Phase Mass Transport & Pressure** and **§10 Volume Change & Lateral Shrinkage** — diffusive and Darcy fluxes, the ideal-gas pressure, the strain rate, the conversion-history pair and the cross-section rows.
- **§11 The ALE Framework**, **§12 Boundary & Initial Conditions**, **§13 Finite-Volume Discretization**, **§14 Cell Deactivation and Burnout** — the discretization, the moving mesh and its correction, and burnout.
- **§15 Temporal Integration, the DAE, and the Colored Jacobian**, **§16 Conservation Ledgers and the Audit**, **§17 Sensitivity Analysis**, **§18 Verification & Validation** — the numerical engine, the audits, and the V&V program.

Part II (the User Guide) mirrors this structure at the workflow level, beginning with installation and a quick-start cone-calorimeter run.

---

## 1.8 Limitations and open issues

The model carries several known limitations, recorded here so that users size their expectations correctly (each is revisited in the relevant chapter):

1. **Dimensionality and lateral transport.** Full solves are 1-D; a mesh of two dimensions, planar or the meridian section of an axisymmetric body, runs without in-depth radiation or burnout; on a moving mesh gas transport, anisotropic conduction and lateral shrinkage run on two dimensions alone, every node keeping to its column (§11.3.5); the gas crosses a face by the two-point flux between the cell centres alone, so a mesh whose faces at the start turn the gas's flux more than 1° off the line of the centres is refused rather than solved with a cross part (§9.6), and a moving mesh's solve ends where its rows tilt or alternate too far, limits that do not bound the error of the flux (§13.6.1); a pooling film runs on a fixed mesh or a line; a body that shrinks freely on several sides has no model (§11.3.5); and one verification case covers hexahedral meshes (§1.2.2). Lateral shrinkage is a column-global scaling driven by an *empirical* law $A/A_0=\mathrm{law}(\bar\chi)$, on a mesh of two dimensions a uniform stretch of the section, not a resolved field. The physical justification of the shrinkage law and its interaction with multi-dimensional geometry is an open question (§10); the column-wide law stretches unreacted cells as the area shrinks and suits modest area changes (§10.12).
2. **One temperature.** The matrix and the pore gas share one temperature (local thermal equilibrium); there is no two-temperature gas energy equation, so regimes with very fast, hot gas throughput are outside the model (§3.9).
3. **Single-reactant kinetics only.** Multi-reactant (bimolecular, competitive) reactions are unsupported, as are temperature-dependent activation energy, pressure dependence, and distributed-activation-energy tooling (§6).
4. **The heat-of-reaction datum.** The energy balance takes the heats of reaction at the local temperature (the DSC-style, inverse-calibrated convention), which the formation term $\sum_j\omega_j h_j(T)$ of (1.1) converts to the sensible-enthalpy datum exactly. A heat quoted at the datum $T_{\text{ref}}$ differs from the local-temperature heat by Kirchhoff's law, $h_r(T) = h_r(T_{\text{ref}}) + \sum_j\nu_{r,j}h_j(T)$, and must be converted before it is supplied (§6.6.3). The datum decides which heat is released, not whether energy is conserved: the energy ledger closes exactly in both energy forms for any composition change (§16.5.2).
5. **Transport closures and spatial accuracy.** Donor selection makes the advected composition first order in a composition gradient; the Darcy flux of each half cell, taken at its mean pressure, is second order in the pressure. The lumped model uses one superficial matrix coefficient; the dusty-gas model adds species-dependent wall friction and declared binary diffusivity. The pore-gas viscosity is one curve per material, without composition-dependent mixing (§5, §9).
6. **Burnout inside an envelope; sensitivities across events.** Cell deactivation is verified under joint refinement of the mesh and the tolerance inside the envelope stated in User Guide §10.9 — the threshold, the band, the cells across a vanishing layer, the tolerance — and outside it the end-of-layer transient need not converge with resolution (§14.2.4). Finite-difference parameter sensitivities remain valid across located deactivation events, whose times are smooth functions of the parameters, but an objective that samples an event at the data's times can be rough at small steps, so the step is chosen by a convergence check (§17.7.3).
7. **Material calibration.** Experimental comparison requires the complete species and energy boundary closure, declared pore structure and transport model. Numerical convergence does not establish the validity of material parameters (§18). A char's bulk density sets the residue thickness and is tied to the char conductivity through $k\rho$, so it is defined by the measured residue thickness at the heat flux of interest (§10.2).

These limitations bound the model's domain of applicability; within that domain — 1-D, single-reactant, atmospheric-to-moderate-pressure condensed-phase pyrolysis, and the part of it that runs on planar and axisymmetric 2-D meshes and on hexahedra — local roots, constitutive branches, solution accuracy and conservation must be qualified for each application.

### 1.8.1 Known gaps and missing physics

The physics below is absent from the model. It is ordered by its expected effect on the validation cases; items already listed above are cross-referenced rather than repeated.

**Likely to bias the validation cases**

1. **Flame heat-flux feedback.** There is no ignition-triggered flame heat-flux boundary condition. After ignition a cone-calorimeter flame returns roughly 20–30 kW·m⁻² (PMMA) or 10–15 kW·m⁻² (wood) to the surface, 40–60 % on top of a 50 kW·m⁻² exposure, so parameters calibrated without it absorb that net-flux bias. The natural form is a flame-flux BC switched on by a critical-MLR or critical-$T_s$ callback. Flame feedback and the blowing reduction of the convective coefficient (the `blowing` model of `ConvectiveBC`, §12.3.3) both raise the net surface flux when the film temperature is the ambient one the examples use, since blowing cuts a loss; they offset each other only when the film temperature is the flame's, so that blowing suppresses the flame's convective heating. Enabling a blowing model alone on a cone example calibrated without either therefore raises $T_s$ and MLR. Both belong in place before the cone examples are recalibrated.
2. **Multi-reactant kinetics** (item 3 above). A `Reaction` holds one reactant index and one order. This blocks char oxidation and autocatalysis (Prout–Tompkins fits cannot be represented). Several reactants, each with its own order and mass stoichiometry, would touch the reaction type, the kinetics, the volumetric strain rate, and the reaction kernel (the colored Jacobian differentiates whatever the kernel computes).
3. **Thermal expansion and swelling of PMMA.** A PMMA slab is taken to stay flat, dense and at its cold specific volume. Thermal expansion, about 18 % of the local volume at the surface and 5–10 % of the slab thickness, is absent (§10.12), and so is the swelling of bubbles and curl: unrestrained cast PMMA rises by millimetres in cone tests before recession takes over, more at low heat flux, while extruded PMMA bubbles without swelling. Expansion reaches the computed temperature through $k\rho$ of the hot layer only, and a conductivity fitted with this model to samples of known cold thickness already holds it. Swelling acts mainly on the experiment: it moves the surface toward the heater, which raises the absorbed flux and the mass loss rate, and it detaches a back-face thermocouple. Restrained or non-swelling samples are the ones to compare with.

**Relevant to near-term applications**

4. **Oxidative pyrolysis and char oxidation with O₂ ingress** (about 32.8 MJ per kg of carbon). It dominates at sub-critical fluxes, after flameout, and in smoldering, and it controls the late-time MLR tail and the residue mass of the Douglas-fir case. It needs multi-reactant kinetics (item 2) and an explicit reservoir composition supplied by `GasReservoir`. The upwind Darcy outflow suppresses ingress at high MLR.
5. **Backing layer and contact resistance at the back face.** A substrate is modelled as cells of its own region, meeting the sample through a finite contact conductance and, where it holds no gas, across a sealed interface (§12.8.4), both of them a line's (§1.2.2); its thickness is part of the mesh, and no semi-infinite-substrate $h(t)$ closes the column at a boundary face. An adiabatic back face over-predicts late-time back-half temperatures (the missing loss is about 0.7–3 kW·m⁻² for 25 mm of wood over 10–20 min); a lumped Robin condition on the bottom face (radiative + convective, as in example `06_cone_calorimeter.jl`) is the approximation without a substrate in the mesh. The contact conductance itself is an input: no model derives it from the pressure, roughness or interstitial gas of the joint. The back face is also taken gas-tight (`ImpermeableBC`), which the standard foil wrap is not at the pore pressures pyrolysis generates; a leaky back is represented by `ConvectivePressureBC` with a board or leak resistance, and a predicted pore pressure is a mean over a cracked char, credible to about 2 bar overpressure (§9.4.3).
6. **Kinetics expressiveness.** A $T^n$ pre-factor and DAEM-style stacking are absent. Any real order $n \ge 0$ acts on the conversion of the reactant against its lineage inventory, on fixed and moving meshes alike (§6.4); a lineage fed through the gas is refused, and a lineage whose reference would depend on the rates needs an explicit `basis` (§6.5.5).
7. **Transport-closure accuracy** (item 5 above). The gas viscosity is a material curve without composition-dependent mixing. Binary diffusivity and pore geometry must be supplied for the dusty-gas model. Both closures exclude thermal diffusion and gravity; the composition donor advection carries is first order in a composition gradient. A matrix endpoint supplies finite porous resistance, not a free-flow momentum model (§9).

8. **Attenuation of the incident flux by the pyrolysate plume.** The flux the
   surface receives is the set flux; the volatiles above the face absorb
   $6$–$14\,\%$ of it before ignition and $20$–$27\,\%$ at steady outgassing in
   a cone-type geometry (Zhou et al. 2009, 2010), $35\,\%$ under a coil heater
   (Kashiwagi 1979), while a cone flame lets more than $95\,\%$ through (Rhodes
   and Quintiere 1996). The effect depends on the apparatus and its extraction
   flow, so it is left to the calibration of $h$ and $a_s$ (§12.12).
9. **Free water and the vapour transport of wet wood.** Above the fibre saturation point (a moisture content of about 0.3, dry basis) water is free: it evaporates and condenses at $p_{\text{sat}}(T)$ through the cap of the activity law (§6.7.2), but it has no capillary flow (§1.2.2), and as one inventory with the bound water it holds its own volume (§10.2), so drying shrinkage is overstated and condensation above the cap swells a moving mesh. Below that point the drying rate is set by the vapour transport, whose coefficient is a deck input (§9.2.1), and the interior of a cracked or side-vented specimen can heat sooner than a one-dimensional model gives (a section of two dimensions open at its sides vents through them, §1.2.2): the bottom face of the 9 mm disks of Lee et al. (2025) heats as fast as measured at 63 kW·m⁻² only with a transfer coefficient about 200 times the measured one (§18.6.3). Wet wood is in scope below fibre saturation.

**Niche or future**

- Spectral (banded) radiation and a refractive index in the radiative transfer rows: each band would repeat the rows of §8.3 with its own absorption coefficient and share of the emission, and a refractive index would change the interface's reflectivities (§8.10).
- Substrate reflection; scattering ($\sigma_s$ is not modeled); view-factor edge fall-off.
- Species-pair-dependent molecular diffusivities and thermal-transpiration effects beyond the declared common-diffusivity dusty-gas closure.
- Liquid free-water capillarity (relevant only above the fiber-saturation point, about 30 % moisture content). Bound-water diffusion is carried by the vapour transfer coefficient as a constant (§9.2.1); a coefficient that rises with the moisture content would be a property law on the existing transport.
- Flux-dependent swelling: strain is a function of composition alone, so a product density fitted at one heat flux does not predict the expansion of an intumescent or foaming material at another (§10.2).
- Mechanics (char cracking, delamination, spalling), anisotropic transport within a column (a line takes the conductivity, permeability and transfer coefficient along the one material axis it declares, §4.4.11; a planar or axisymmetric 2-D mesh conducts heat and moves gas sideways, with per-axis conductivities, permeabilities and transfer coefficients under the problem's orientation where they are given, §7.1.3, §9.6, on a fixed mesh and on one that moves under the column closure, the frame turning with the solid; a moving mesh of hexahedra, and one whose nodes do not keep to columns, moves no gas and takes no orientation, §1.2.2), melting and dripping, and 2-D/3-D edge burning (about a 10–20 % effect on late-time MLR in cone tests; item 1 above).
