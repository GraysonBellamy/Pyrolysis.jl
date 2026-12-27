# 2. Nomenclature

This is the **single, authoritative symbol table** for the Pyrolysis.jl Technical
Reference Guide and User Guide. Every writer **MUST** conform to these symbols,
meanings, and SI units verbatim. Where a symbol is used differently in different
source subsystems, the **conflict has been resolved here** and the resolution is
binding. Conflicts and overloads are called out explicitly in the
"Overloaded / reserved symbols" section at the end.

Conventions:
- The spatial coordinate is **z** (axial, through-thickness). $z = 0$ is the
  **back / bottom / substrate** (face 1, at the pinned node 1, boundary tag
  `:bottom` by default); $z = L$ is the **exposed surface / top** (face $n + 1$,
  boundary tag `:top` by default). Heat enters from the top; the material shrinks downward. The
  transverse/lateral plane carries the cross-sectional area $A$. Boundary
  conditions are keyed by tag; there are no numeric boundary ids.
- On a mesh of two dimensions the coordinates are $(x,y)$ on a planar section
  and $(r,z)$, $r\ge0$, on the meridian section of a body of revolution about
  $r=0$ (`Cylindrical`). The cross-section measure $A$ completes the metric
  in every case: a line's face area, axial length or solid angle (planar,
  cylindrical, spherical), the depth of a planar mesh of quadrilaterals, the
  wedge angle $\Theta$ of a meridian section (the table of §13.2.1). The areas,
  volumes, inventories and integrated outputs of a mesh are those of its
  measure.
- Sign convention for fluxes: a face flux $F_f$ is the transport **per unit face
  area along the face normal**, and the normal points from the face's owner cell
  to its neighbour, out of the domain on a boundary face. On a line every
  interior face and the last face ($z=L$) therefore have their normal along **+z**
  (positive flux = transport bottom → top), and the first face ($z=0$) along **−z**
  (positive flux = outflow through the back). The discrete divergence
  $(1/V_i) \sum_f s_{if} A_f F_f$ is positive when the quantity flows *out* of cell
  $i$.
- Heat-of-reaction sign convention: **h > 0 endothermic (cools)**,
  **h < 0 exothermic (heats)**; the volumetric heat source is $Q_{\text{rxn}} = -\sum h_r r_r$,
  so endothermic reactions give $Q_{\text{rxn}} < 0$. (This is the storage convention used
  internally; note ThermaKin publishes $h > 0 = \text{exothermic}$; Gpyro V2 and FDS use this convention — see overload
  note H1.)
- "Bulk" density $\rho_j$ is the apparent density of component $j$, its own pores
  included, used by the mixing rules and the strain rate; "intrinsic/skeletal"
  density $\rho_{i,j}$ (cell-wall density) is used ONLY in the porosity (skeletal
  volume fraction) formula.
- Mass concentration $\xi_j$ (kg/m³) is the **constitutive species variable**, not
  mass fraction: $\xi_j = Y_j \rho$. The integrated discrete state is the cell
  inventory $m_{j,i} = \xi_{j,i} V_i$ (kg); every kernel reads
  $\xi_{j,i} = m_{j,i}/\tilde V_i$, with $\tilde V_i$ the smoothly floored cell volume.
- **Solver notation.** ThermaKin2Ds's mass concentration and FDS's component
  density describe the same quantity as $\xi_j$: component mass per whole
  current cell volume. For a condensed component, $\rho_{s,j} = \xi_j = m_j/V$.
  FDS's total condensed density is $\rho_s = \sum_{S,L} \xi_j$. These inventory
  densities are distinct from the material density properties $\rho_j$ and
  $\rho_{i,j}$ (§§3.8, 4.8).
- The chapters write their mathematics in LaTeX; this table gives each symbol in
  Unicode. Two pairs of glyphs are distinct symbols and must not be interchanged:
  porosity is **$\varphi$** (U+03C6, LaTeX `\varphi`) and the potential-closure
  multiplier is **$\phi$** (U+03D5, LaTeX `\phi`), overload note A8; the
  emissivities and the deactivation fractions are **$\varepsilon$** (LaTeX `\varepsilon`)
  and the numerical slope and regularization scales are **$\epsilon$** (LaTeX
  `\epsilon`), overload note E1.
- Calligraphic letters denote sets ($\mathcal{D}$, $\mathcal{F}_{\text{live}}$), the pooling conductance
  $\mathcal{G}$, the extended caloric relation $\mathcal{E}_i$, and the smooth guards $\mathcal{P}$,
  $\mathcal{S}$.

---

## 1. Latin letters

| Symbol | Meaning | SI units |
|---|---|---|
| $A$ | Cross-sectional area of the 1D column (the mesh's cross-section measure; an algebraic unknown under a lateral-shrinkage law); on a mesh of two dimensions the measure is the depth of a planar section or the wedge angle $\Theta$ of a meridian section (§13.2.1). Under a lateral-shrinkage law $A$ is an unknown there too, with $A/A_0$ the law's ratio: a planar section's depth is then $A_0\lambda_A$, and a meridian section's wedge angle stays $A_0$ (§10.6, §11.3.3) | m², m, sr or rad (§13.2.1) |
| $A_0$ | Initial / calibration-reference cross-sectional area (fixed at setup) | m² |
| $A_f$, $A_n$ | Area of face $f$ ($A$ in planar coordinates; $2\pi r A$, $A r^{2}$ on cylindrical and spherical lines; on a planar mesh of quadrilaterals the edge's length times the depth $A$, on a meridian section $\Theta L_f(r_1+r_2)/2$, the surface of revolution of an edge of length $L_f$ between radii $r_1$ and $r_2$ within the wedge, zero on the axis; §13.2.5, §13.2.6). On a line face $n$ sits at node $n$, so the balance rows' $A_i$, $A_{i+1}$ are the areas of the two faces of cell *i* (overload A3) | m² |
| $A_{\alpha\beta}$, $A_i$ | Arrhenius pre-exponential factor for reaction *i* (or *αβ*) | s⁻¹ |
| $a_j$ | Surface absorptivity of component *j* for incident radiation (`surface_absorptivity`; $\varepsilon_j(T)$ when unset, Kirchhoff) | – |
| $a_{\text{eff}}$ | Effective (composition-weighted) surface absorptivity, $\sum_j v_j a_j$ | – |
| $a$, $a_s$ | Absorptivity applied to the incident flux of a `RadiativeFluxBC`: the condition's own `absorptivity` when it has one, otherwise $a_{\text{eff}}$ of the outermost live cell; at the face under surface absorption, to the beams under radiative transfer (§8.2, §8.4.2, §12.3.5) | – |
| $a_i$, $a_n$ | Activation switch of cell *i* / node *n* of the equidistribution correction (§11; overload A9) | – |
| $a^{\text{lo}}_i$, $a^{\text{lo}}_n$ | Second switch of cell *i* / node *n*, through which a layer's second estimate enters the correction (§11.7.5; overload A9) | – |
| $a(X,T)$ | Activity of the liquid of a phase change, $p_{\text{eq}}/p_{\text{sat}}$, always written with its arguments (§6.7.2; overload A9) | – |
| $B$ | Spalding blowing number $\dot m''c_{p,g}/h$ of the convective blowing models (§12.3.3) | – |
| $B_{\lambda}$, $B_{\Gamma}$ | Film parameters of the blowing models: $B_{\lambda} = 2\lambda \sum_j N_j c_{p,j}(T_s)/h$ (`CouetteFilm`, $\lambda$ its film constant, overload A6); $B_{\Gamma} = (\dot m'' c_{p,\infty}/h)(\Gamma_{\infty}/\Gamma_g)^{n_{\Gamma}}$ (`PropertyRatioFilm`, `PoolingFilm`) (§12.3.3; overload B1) | – |
| $\mathbf B_g$ | In-plane block $\sum_{a\in g}\mathbf p_a\mathbf p_a^{\mathsf T}$ of the projector of a group *g* of material axes that share one conductivity law in every component (§7.1.3) | – |
| $\mathcal B_i$ | Emissive power of cell *i*, $\sigma\tilde T_i^4$ at its trial temperature (§8.3.2) | W·m⁻² |
| $b_1,\dots,b_6$ | Coefficients of the saturation curve of water, (6.12) | – |
| $C_i$ | Heat-capacity sum of cell *i*, $\sum_j m_{j,i} c_{p,j}(\tilde T_i)$ at the trial temperature, smoothly floored at $C_{\text{floor},i}$ | J·K⁻¹ |
| $\mathbf C_{i,f}$, $c_{i,a}$ | Tensor of a gas transport coefficient of cell *i* at face *f* (a wall coefficient, the molecular resistance or the Darcy mobility) under the material's frames on a mesh of more dimensions, $\sum_a c_{i,a}\mathbf p_a\mathbf p_a^{\mathsf T}$, with $c_{i,a}$ the cell's coefficient along material axis $a$; the face's interface law reads $\hat{\mathbf n}\cdot\mathbf C_{i,f}\hat{\mathbf n}=\sum_a c_{i,a}(\mathbf p_a\cdot\hat{\mathbf n})^2$ (§9.6) | as the coefficient |
| $c_{\text{tp}}$, $c_{\text{dr}}$ | Two-point and dropped coefficient of a gas transport coefficient at a face: the parts of $\mathbf C\hat{\mathbf n}=c_{\text{tp}}\,\hat{\mathbf c}+c_{\text{dr}}\,\hat{\mathbf t}$ along the line the face's flux is taken along (unit vector $\hat{\mathbf c}$) and along the face (unit vector $\hat{\mathbf t}$); the two-point flux carries the first (§13.6.1; overload C1) | as the coefficient |
| $c_g$ | Conductance of a gas transport coefficient along the grain, the first of the material's axes that has a part in the mesh's directions (§13.6.1; overload C1) | as the coefficient |
| $C_{\text{floor},i}$ | Capacity floor of cell *i*, $\rho c_{p,\text{floor}} V_i(0)$ (§5.4.3, §13.10.4) | J·K⁻¹ |
| $C_{\text{reg},i}$ | Regularizing capacity of the extended caloric relation: zero while the cell's guaranteed heat capacity is at least $2C_{\text{floor},i}$, rising to $C_{\text{floor},i}$ as that capacity vanishes (§5.4.3, §13.10.4, §16.4) | J·K⁻¹ |
| $c_{r,i}$ | Lineage coefficient of reaction *r* in cell *i*: its reference as a fraction of the cell's initial condensed mass (§6.5.5) | – |
| $c_p$, $c_{p,j}$ | Specific heat capacity (of component *j*) | J·kg⁻¹·K⁻¹ |
| $c_{p,j,\text{min}}$ | Half the sampled minimum of the heat-capacity law of component *j*, the guaranteed capacity of the caloric extension (§13.10.4) | J·kg⁻¹·K⁻¹ |
| $c_{p,\text{ref}}$ | Mass-weighted heat capacity of a cell at its initial temperature, the scale of its enthalpy-row tolerance (§13.10.5, §15.5.6) | J·kg⁻¹·K⁻¹ |
| $c$, $c_n$ | Node correction of a moving mesh, $c = w - v_s$: the mesh velocity relative to the solid's (overload C1) | m·s⁻¹ |
| $D_{AB}$, $D_j$, $D_{k,\infty}$ | Binary diffusion coefficient (Chapman–Enskog, §5.10); $D_{k,\infty}$ of species *k* into the free stream (pooling film, §12.3.3) | m²·s⁻¹ |
| $D_f$, $a_o$, $a_n$ | Conductivity an interior face adds to its gas enthalpy flux, $\max(0, a_o - k_f, a_n - k_f)$, $k_f$ the face conductivity of conduction from the two sides' conductivities along the face normal; the heat-capacity flux leaving the owner or the neighbour through the face times its center-to-face distance (§7.4.2) | W·m⁻¹·K⁻¹ |
| $\mathcal{D}$ | Set of dead cells that merge into the receiver *k* in one deactivation event, outermost first (§14.3.3, §16.7) | – |
| $d$, $d_L$, $d_R$, $d_o$, $d_n$, $d_{LR}$ | Distance from cell center to face (left/right, owner/neighbour) / between adjacent cell centers (overload D1) | m |
| $d_m$, $d_H$, $d_m^{\text{rel}}$, $d_H^{\text{rel}}$ | Mass and energy defects of the conservation audit, and each over the largest term of its balance (§16.3.3, §16.5.4; overload D1) | kg; J; – |
| $\mathbf{d}_k$ | Transmission image of neighbour *k* in a cell's least-squares gradient: the vector between the cell centres, moved across a material interface for the jump of the normal slope; across a symmetry or axis face the mirror image $2d\,\hat{\mathbf n}$, $d$ the centre-to-face distance (more dimensions, §13.6.4; overload D1) | m |
| $\hat{\mathbf d}_n$ | Unit direction of the column of node *n* on a mesh that declares its columns, the direction the column closure keeps the node's velocity to (§11.3.5; overload D1) | – |
| $E$, $E_{\alpha\beta}$, $E_i$ | Activation energy for reaction *i* | J·mol⁻¹ |
| $E_i$ (assembly) | Energy right-hand side of cell *i*, $S_{E,i} - \sum_f s_{if} A_f F^E_f$: its sources plus its face energy fluxes (§1.4.4, §7.3.3, §13.3.4) | W |
| $e$ | Euler's number / base of natural log (literal) | – |
| $\mathcal{E}_i(T; m)$ | Extended caloric relation of cell *i*: its sensible-enthalpy inventory as a function of the temperature at the masses $m$, $\sum_j (m_j)^{+} h_j(T) + C_{\text{reg},i}(m)(T - T_{\text{ref}})$ (§13.10.4, §14.3.3) | J |
| $F$ | Radiative view factor (overload F1) | – |
| $F_b(x)$ | Film factor $x/(e^x - 1)$ of the blowing models (§12.3.3; overload F1) | – |
| $F_i$, $\mathbf F_i$ | Deformation gradient of cell *i* (moving meshes of more dimensions, `setup`'s `deformation`); on a meridian section the gradient in the section, the circumferential stretch following from the node positions (§11.3.5, §15.3.2; overload F1) | – |
| $F_f$, $F_{j,f}$ | Face flux per unit area along the face normal (of component *j*: the mass flux the kernels write) | (flux units)·m⁻² |
| $F^E_f$, $F^E_{\text{rel},f}$ | Face energy flux per unit area along the normal, $q_f + \sum_j F_{j,f} h_j(T_f)$: conduction (at an interior face with the gas transport's added conduction $D_f (T_o - T_n)/(d_o + d_n)$) plus the sensible enthalpy the mass fluxes carry; $F^E_{\text{rel},f}$ its relative-flux part (§1.4.4, §7.3.3, §11.6.4, §16.5.1) | W·m⁻² |
| $\mathcal{F}_{\text{live}}$ | Set of live boundary faces: for each boundary face of the mesh, the face that bounds the live cells on its side (§16.3.2) | – |
| $f$ | Generic field, or Newton-residual function $f(T_s)$ ($\Phi$ where the face index $f$ is in the same formula) | varies |
| $G_i$ | Cumulative dry pyrolysis gas produced by cell *i*: first member of the conversion-history pair (variable cross section) | kg |
| $\mathbf G_s$ | Derivative of a prescribed temperature along a held face at its centre: the part tangential to the face of the gradient of the prescribed field there (§7.1.3) | K·m⁻¹ |
| $\mathbf G_f$, $\mathbf G_3$ | Gradient at face *f* of the map from the reference mesh to the moving one, $[\mathbf t\;\mathbf c]\,[\mathbf t_0\;\mathbf c_0]^{-1}$, with $\mathbf t$ the face's edge, $\mathbf c$ the vector between its two cells' centres (from its cell's centre to its own on a boundary face) and the subscript 0 the reference mesh; and its extension $\operatorname{diag}(\mathbf G_f,\lambda_\perp)$ by the direction the section does not resolve (§7.1.3; overload F1) | – |
| $\mathcal{G}$ | Gas-exchange conductance of the pooling film without outflow, for a gas with the free stream's molar mass that diffuses as fast as heat (`PoolingFilm` keyword `g`, default 0.0109; the heat–mass analogy gives $h/\bar c_{p,\infty}$) (§12.3.3) | kg·m⁻²·s⁻¹ |
| $g_{\psi}$ | Mass-film conductance of a face under the pooling model, $\psi\,\mathcal{G}\,s_v^{n_D}$ (§9.4.2) | kg·m⁻²·s⁻¹ |
| $g$ | Gravitational acceleration (Darcy buoyancy, comparison only) | m·s⁻² |
| $g$ (geometry) | Geometric dimension of a mesh of quadrilaterals, the dimension of the body it describes: 2 for a planar section, 3 for a meridian one (`geometric_dimension`; §10.6, §11.3.3; the $d$ of the volume identity of §13.2.5; overload G2) | – |
| $g(x)$ | One-sided onset of the depletion limiter, $x = \xi/\xi_{\text{th}}$ (§6.3) | – |
| $H(\cdot)$ | Heaviside step (implemented as smooth tanh ramp; overload H2) | – |
| $H_{\text{min},i}(T)$, $H_{\text{max},i}(T)$ | Smooth lower / upper temperature gates of reaction *i*, tanh ramps at $T_{\text{min},i}$, $T_{\text{max},i}$ (§6.2.2; overload H2) | – |
| $H_i$ | Sensible-enthalpy inventory of cell *i*, $\sum_j m_{j,i} h_j(T_i)$; the energy state of the enthalpy form (overload H2) | J |
| $H_{\text{live}}$ | Sensible-enthalpy inventory of the live cells, $\sum_{i\ \text{live}} H_i$ (§16.4) | J |
| $\dot H_{\text{in}}$ | Enthalpy rate of the live region, positive entering: $-F^E_f A_f$ over the live boundary faces plus the live cells' energy sources and formation terms (§16.5.1) | W |
| $H_m$ | Summed sensible enthalpy a deactivation receiver takes, less what the event loses (§16.7) | J |
| $H^{\text{lost}}_e$, $H^{\text{reg}}_e$ | Sensible enthalpy deactivation event *e* removes from the live region without passing it to the receiver (vented gas, the last cell's inventory) / caloric regularization the merged cells held that the receiver does not (§16.7) | J |
| $h$ (kinetics), $h_r$ | Heat of reaction, per kg of reactant | J·kg⁻¹ |
| $h_j(T)$ | Sensible enthalpy of component *j* on the $T_{\text{ref}}$ datum, $\int_{T_{\text{ref}}}^T c_{p,j} dT$ (overload H1) | J·kg⁻¹ |
| $h_{\text{pc}}$ | Heat a phase change takes per kg of liquid evaporated, (6.16) (overload H1) | J·kg⁻¹ |
| $h_{\text{conv}}$ | Convective heat-transfer coefficient (bare $h$ inside §12.3.3); $h_{\text{eff}} = R_b h_{\text{conv}}$ the coefficient under blowing | W·m⁻²·K⁻¹ |
| $h_m$ | External mass-transfer (film) coefficient | m·s⁻¹ |
| $h_P$ | Pressure-transfer coefficient (convective pressure BC) | m·Pa⁻¹·s⁻¹ |
| $\Delta h$, $\Delta h_g$ | Sensible enthalpy difference $\int c_p dT$ between two temperatures, e.g. $\Delta h_g(T_s, T_{\infty})$; $\Delta h_{c,\text{eff}}$ the effective heat of combustion (User Guide 2) | J·kg⁻¹ |
| $I^-$, $I^+$; $I^-_f$, $I^+_f$ | Hemispherical radiative flux toward the back / toward the exposed face; at face *f*, algebraic unknowns under radiative transfer (§8.3) | W·m⁻² |
| $I_h$, $I_{h,f}$ | Flux of the heater's beam of direction *h* across a face normal to $z$, toward the back; at face *f*, an algebraic unknown (§8.3.1, §8.4.2) | W·m⁻² |
| $J$ | Jacobian $\partial f/\partial u$ of the residual (linear-algebra context only) | mixed |
| $J_j$, $J_{j,f}$ | Mass flux of (gas) component *j* relative to the solid (at face *f*: the gas-transport flux, §9, §13.7) | kg·m⁻²·s⁻¹ |
| $J_j^{\text{diff}}$, $J_j^{\text{adv}}$ | Diffusive / advective part of the gas flux | kg·m⁻²·s⁻¹ |
| $J_{\text{bc},j}$ | Outward flux of component *j* prescribed at a boundary face (§12.4, §13.7.5) | kg·m⁻²·s⁻¹ |
| $\kappa$ | Effective condensed-matrix permeability | m² |
| $K_j$ | Species wall diffusivity in the gas-friction equations | m²·s⁻¹ |
| $K_{\text{pc}}$ | Exchange rate of a phase change, the inverse relaxation time of its pore vapour (`exchange_rate`, default $10^3$; §6.7.3; overload A4) | s⁻¹ |
| $\mathbf K_{i,f}$ | Conductivity tensor of cell *i* at face *f* on a mesh of more dimensions: $k_i\mathbf I$ where the cell has one conductivity, $\sum_a k_{i,a}\mathbf p_a\mathbf p_a^{\mathsf T}$ under the material's frames (§7.1.3); $\mathbf K$ without indices that of a uniform material | W·m⁻¹·K⁻¹ |
| $k$, $k_j$ | Thermal conductivity (of component *j*) | W·m⁻¹·K⁻¹ |
| $k_{\text{eff}}$, $k_f$ | Effective (mixture) / face-averaged thermal conductivity | W·m⁻¹·K⁻¹ |
| $k_a$, $k_{i,a}$ | Thermal conductivity along material axis $a\in\{1,2,3\}$: a component's per-axis entry (`PerAxis`, §4.4.11); of cell *i*, its components' entries along $a$ mixed by the material's rule (§5, §7.1.3) | W·m⁻¹·K⁻¹ |
| $k_B$ | Boltzmann constant (reduced temperature $T^* = k_B T/\varepsilon$) | J·K⁻¹ |
| $L$ | Domain thickness (total material length); also characteristic length in convection correlations | m |
| $L_{\text{ref}}$ | Reference length of a mesh (`reference_length`): its shortest edge at the positions it is built with (on a line the smallest node distance, on hexahedra the square root of the smallest face area); it sizes the floors of a collapsed face or cell (§13.2.4) | m |
| $L_{\text{layer}}$, $\dot L_{\text{layer}}$ | Thickness of a layer of the equidistribution correction, from its inner bounding node to its outermost live node, and its rate of change (§11.7.5) | m; m·s⁻¹ |
| $M$, $M_j$ | Molar mass (of component *j*) (overload M1) | kg·mol⁻¹ |
| $M_{\text{face}}$, $M_{\infty}$ | Molar mass of the gas at the face (lumped volatiles counted at their own molar mass) / of the free stream or reservoir (§9.4.2, §12.3.3) | kg·mol⁻¹ |
| $M$ (linear algebra) | The integrator's diagonal mass matrix: one on the differential rows, zero on the algebraic rows ($\mathsf{M}$ in §3 and §15) | – |
| $M_{\text{ref}}$ | Reference molar mass in the Chapman–Enskog combining rules (= 0.029, air; §5.10) | kg·mol⁻¹ |
| $M_{\text{dry}}$ | Total initial dry-solid mass in the column, $\sum_i m_{\text{dry},i}$ | kg |
| $m_{j,i}$ | Mass of component *j* in cell *i* — **the integrated state** | kg |
| $m_j$ | Total mass of component *j* in the domain, $\sum_i m_{j,i}$ | kg |
| $m_{\text{live}}$ | Mass inventory of the live cells, $\sum_{i\ \text{live}} \sum_j m_{j,i}$ (§16.3.1) | kg |
| $m^{\text{lost}}_{j,e}$, $m^{\text{lost}}_e$ | Mass of component *j* (summed over the components) that deactivation event *e* removes from the live region without passing it to the receiver: the vented gas on a fixed mesh, the last cell's inventory (§16.3.3, §16.7); $m^{\text{vent}}_{j,d}$ the gas mass vented from dead cell *d* (§14.3.3) | kg |
| $m^s_i(0)$ | Reference condensed mass of cell *i*: its initial solid and liquid mass (the deactivation reference and the scale of its mass tolerances); $m^s_i$ its current condensed mass | kg |
| $M_{\text{ref},r}$ | Reference of reaction *r*: the lineage inventory of its reactant at the material point (§6.4, §6.5.5) | kg |
| $m_{\text{dry},i}$ | Initial dry-solid mass of cell *i*: second member of the conversion-history pair (code `M`), the χ denominator | kg |
| $\hat m_{j,k}$, $\hat V_k$ | Mass of component *j* in, and volume of, the receiver *k* after a deactivation merge (§14.3.3) | kg; m³ |
| $\dot m_g$, $\dot m''$, $\dot m''_k$ | Outward gas mass flux at the surface ($\dot m''$ in the blowing models, $\dot m''_k$ of species *k*; §12.3.3) | kg·m⁻²·s⁻¹ |
| $\dot m_{\text{out}}$ | Outflow rate of the live region, positive leaving, $\sum_{f\in\mathcal{F}_{\text{live}}} \sum_j F_{j,f} A_f$ (§16.3.2) | kg·s⁻¹ |
| $\dot M_{j,i}$ | Face-flux part of the mass rate of component *j* in cell *i*, $-\sum_f s_{if} A_f F_{j,f}$ | kg·s⁻¹ |
| $\text{mob}_i$, $\text{mob}_f$ | Gas mobility $\kappa/\mu$ of cell *i*; interface fluxes use each half-cell mobility, under the material's frames on a mesh of more dimensions the cell's mobility along the face normal (§5.13.2, §9.6; overload M1) | m²·Pa⁻¹·s⁻¹ |
| $N_j$, $n_j$ | Species mass flux and molar flux relative to the skeleton | kg·m⁻²·s⁻¹; mol·m⁻²·s⁻¹ |
| $N_C$ (`NC`) | Number of chemical components (type parameter) | – |
| $N_R$ (`NR`) | Number of reactions (type parameter) | – |
| $N_{\text{state}}$ | Length of the state vector (§3.1.2, §15.1.1) | – |
| $N_{\text{node}}$, $N_{\text{cell}}$, $N_{\text{blk}}$ | Rows of a node block / of a cell block of the interleaved state on a line, and their sum, the stride (§15.1.1) | – |
| $N_{\text{rad}}$, $N_{\text{beam}}$ | Radiation rows per face under radiative transfer, $2 + N_{\text{beam}}$ / beam directions of the heaters at the column's entry (§8.1.2, §8.7.1) | – |
| $\mathsf{N}_i$ | Normal matrix of the least-squares gradient of cell *i*, $\sum_k w_k \mathbf{d}_k \mathbf{d}_k^{T}$, a mirror image contributing $\hat{\mathbf n}\hat{\mathbf n}^{T}$ (§13.6.4) | – |
| $n$ | Number of finite-volume cells | – |
| $n_c$ | Number of colors of the colored Jacobian (§15.6) | – |
| $n_{\rm ax}$ | Number of coordinate axes that some node of a moving mesh of quadrilaterals moves along, 1 or 2 (§15.6) | – |
| $n_{\text{layer}}$ | Number of cells across a layer of the equidistribution correction; its gain is $n_{\text{layer}}^{2}/\tau_{\text{eq}}$ (§11.7.2; overload N1) | – |
| $n_{\text{nodes}}$, $n_{\text{faces}}$ | Number of mesh nodes / faces (= n+1 in 1D) | – |
| $n_{i,j}$, $n_s$ | Reaction order of reaction *i* w.r.t. reactant *j*, an order on the conversion for $n \ne 1$ | – |
| $n_{\Gamma}$, $n_D$ | Exponents of the property-ratio film ($n_{\Gamma}$ on $\Gamma_{\infty}/\Gamma_g$, default 0.6) and of the pooling film's diffusivity ratio ($n_D$, default 0.6) (§12.3.3) | – |
| $P$ | Gas pressure in the porous medium | Pa |
| $P_{\text{ref}}$ | Reference pressure (= 101325) | Pa |
| $p_j$, $p_v$ | Partial pressure of gas component *j* in the pores, $P = \sum_j p_j$; $p_v$ that of the vapour of a phase change | Pa |
| $p_{\text{sat}}(T)$, $p_{\text{eq}}(X,T)$ | Saturation pressure of a liquid / partial pressure of its vapour in sorption equilibrium, $a\,p_{\text{sat}}$, (6.11)–(6.12) | Pa |
| $\mathbf p_a$ | In-plane part of material axis $a$ at a face centre: the first $D$ components of $\hat{\mathbf e}_a$ there (§7.1.3) | – |
| $p_c$, $T_c$ | Critical pressure and temperature of water (22.064 MPa, 647.096 K), (6.12) | Pa; K |
| $\mathbf Q$, $\hat{\mathbf e}_a$ | Frame of the material's axes at a reference position (the problem's `orientation`): a 3 × 3 matrix whose columns $\hat{\mathbf e}_1$, $\hat{\mathbf e}_2$, $\hat{\mathbf e}_3$ are the axes in priority order, written in the mesh's directions followed by the one it does not resolve; at a face of a moving mesh the frame convected there, $\hat{\mathbf e}^0_a$ then its axes at the start (§7.1.3) | – |
| $\boldsymbol\Pi_n$ | Orthogonal projection on the directions node *n* of a moving mesh of more dimensions is free to move in: the unit matrix at a free node, $\hat{\mathbf d}_n\hat{\mathbf d}_n^{\mathsf T}$ under the column closure, zero at a node at rest (`NodeDirections`; §11.3.5) | – |
| $Q_{\text{rxn}}$ | Volumetric reaction heat source, $-\sum h_r r_r$ | W·m⁻³ |
| $Q_{\text{pc}}$ | Volumetric heat source of the phase changes, $-\sum h_{\text{pc}} r_{\text{pc}}$, (6.17) | W·m⁻³ |
| $Q_{\text{rad}}$ | Volumetric radiative source, absorption less emission, (8.2) | W·m⁻³ |
| $q$, $q_{\text{cond}}$, $q_f$ | (Conductive) heat flux; at face *f*, along its normal | W·m⁻² |
| $q_{\text{BC}}$ | Boundary-condition heat flux (positive into domain) | W·m⁻² |
| $q_{\text{inc}}$ | Incident radiative flux of a `RadiativeFluxBC` | W·m⁻² |
| $q^{\text{in}}_e$, $q^{\text{in}}_b$ | Diffuse radiation arriving from outside at the exposed / back face: $F\sigma T_\infty^4$ per `RadiativeBC` and $q_{\text{inc}}$ per diffuse `RadiativeFluxBC` (§8.4) | W·m⁻² |
| $q_{\text{scale}}$, $q^{\text{arr}}$ | Scale of the radiation rows' tolerance, and the radiation arriving from outside at the exposed face and an open back that sets it (§8.7.3) | W·m⁻² |
| $R_b$ | Blowing ratio $h_{\text{eff}}/h$ of a convective condition's blowing model, 1 at zero species fluxes (§12.3.3; the code's $\chi$, overload B1) | – |
| $R_c$ | Contact resistance $1/h_c$ of a face on an interface between regions (§7.1.2, §13.7.1; overload R2) | m²·K·W⁻¹ |
| $\mathcal R$ | Ratio of the conductances along and across the grain of a gas transport coefficient (§13.6.1; overload R2) | – |
| $R_g$ ($R$, $R_{\text{gas}}$) | Universal gas constant (= 8.31446261815324) | J·mol⁻¹·K⁻¹ |
| $\mathrm{RH}$ | Relative humidity of a reservoir, $x_{v,\infty}P/p_{\text{sat}}(T_\infty)$ (§6.7.6, §12.4) | – |
| $r$, $r_i$ | Reaction rate (per unit volume) of reaction *i* | kg·m⁻³·s⁻¹ |
| $r_{\text{pc}}$ | Rate of a phase change, liquid to vapour per unit volume, positive on evaporation or desorption, (6.15) (the code's `ω_v`) | kg·m⁻³·s⁻¹ |
| $r$ (geometry), $r_1$, $r_2$ | Radius: the node position of a cylindrical or spherical line, the first coordinate of a meridian section $(r,z)$; $r_1$, $r_2$ the radii of a face's two nodes, $r_{\text{in}}$, $r_{\text{out}}$ the inner and outer radii of a polar mesh (§13.2, §13.9.7; overload R1) | m |
| $r_i^c$; $r_f$, $r_{f,0}$ | Radius of the centre of cell *i* of a meridian section; of the centre of face *f*, and in the reference mesh (§7.1.3, §11.3.5; overload R1) | m |
| $r_{\text{hi}}$, $r_{\text{lo}}$ | Activation bounds of the equidistribution correction, fractions of a cell's initial thickness (defaults 0.3, 0.1) | – |
| $S$ | Sutherland constant (= 110.4 K, air) in the viscosity law | K |
| $S_j$, $S_{j,i}$ | Species source term for component *j* (in cell *i*), $\sum_r \nu_{r,j} r_r \pm r_{\text{pc}}$ (= $\omega_{j,i}$); the rows carry the cell's reaction source $\omega_{j,i} \tilde V_i$ [kg·s⁻¹] | kg·m⁻³·s⁻¹ |
| $S_{\text{dry},i}$ | Dry-pyrolysis-gas source term in cell *i* (source of $G_i$) | kg·m⁻³·s⁻¹ |
| $\mathcal S$ | Set of the sorbing solids of a phase change (§6.7.1) | – |
| $S_{E,i}$ | Energy source of cell *i*: its reaction heat $Q_{\text{rxn},i} \tilde V_i$ and phase-change heat $Q_{\text{pc},i} \tilde V_i$ plus its radiative source $S^{\text{rad}}_i$ (§7.3.3, §13.3.4, §16.5.1) | W |
| $S_T$, $S_{T,i}$ | External temperature-rate source (manufactured solutions): $S_T$ on the temperature row, $C_i S_T$ on the enthalpy row (§7.3.3, §13.5.4) | K·s⁻¹ |
| $S^{\text{rad}}_i$ | Radiation absorbed by cell *i* less what it emits, under radiative transfer, (8.6) (§8.3.3) | W |
| $s_{if}$ | Orientation of face *f* relative to cell *i* (written $s_{if}$ or $s_{i,f}$; $s_f$ in §6, where *i* is the reaction index and the cell carries no index): +1 when its normal points out of *i* (*i* its owner), −1 otherwise | – |
| $s_k$, $s_v$ | Diffusivity ratio $D_{k,\infty}/\alpha_{\text{th},\infty}$ of species *k* in the pooling film; $s_v$ that of the one volatile a solved film carries (§9.4.2, §12.3.3) | – |
| $T$ | Absolute temperature | K |
| $T_s$ | Surface (boundary face) temperature | K |
| $T_{\text{cell}}$ | Temperature at the cell center adjacent to a boundary | K |
| $T_{\infty}$ | Ambient / surroundings temperature | K |
| $T_{\text{ref}}$ | Reference temperature for enthalpy datum (= 298.15) | K |
| $T_{\text{rad}}$ | The largest initial cell temperature, for the radiation rows' tolerance scale (§8.7.3) | K |
| $T_f$ | Face temperature of the enthalpy the gas fluxes carry: the distance-weighted interpolation $(d_n T_o + d_o T_n)/(d_o + d_n)$ at an interior face, the surface temperature for boundary outflow and specified incoming temperature for inflow (§13.6.2) | K |
| $\bar T_f$, $T_{\text{face}}$ | Face temperature; gas transport uses the distance-weighted interface state $T^*=(d_RT_L+d_LT_R)/(d_L+d_R)$, reducing to the arithmetic mean for equal half-cell distances (§9.6) | K |
| $\tilde T_f$ | Face temperature of the relative fluxes: the upwind van Albada reconstruction on the stencil of the mass flux it carries (§11.6.4, §13.6.2) | K |
| $T_{\text{trial}}$, $\tilde T_i$ | Trial temperature: $T$ smoothly clamped into the property bracket $[200, 3000]$ K with 1 K transitions | K |
| $T_m$ | Merged temperature of a deactivation receiver: the root of the extended caloric relation at $H_m$ and the merged masses (§14.3.3, §16.7) | K |
| $T_{\text{min},i}$, $T_{\text{max},i}$ | Lower / upper temperature gate for reaction *i* | K |
| $T^*$ | Reduced temperature $k_B T / \varepsilon_{AB}$ (collision integral) | – |
| $t$ | Time | s |
| $u$ | Flat DAE state vector | mixed |
| $du$ | Time derivative of state vector | mixed |
| $V$, $V_i$, $V_i(0)$ | Cell volume (of cell *i*; initial) | m³ |
| $\dot{\mathbf V}$ | Volume rates the node velocities of a closure have to sweep, one per live cell: the right-hand side of the consistent multipliers (§15.4) | m³·s⁻¹ |
| $\tilde V_i$ | Smoothly floored cell volume, $\operatorname{smooth\_floor}(V_i, 10^{-8} V_i(0))$, the volume the concentrations and the reaction sources use (code `V_eval`; §5.13.1, §13.10.2, §13.10.3) | m³ |
| $v_g$ | Bulk (Darcy, superficial) gas velocity at a face | m·s⁻¹ |
| $v_s$ | Solid (skeleton) velocity; at the nodes $v_s = w - c$ | m·s⁻¹ |
| $v_j$ | Volume fraction of component *j* | – |
| $v_j^{\text{solid}}$ | Condensed volume fraction, over the condensed (solid and liquid) components | – |
| $v_m$ | Matrix volume fraction, $\sum_j \xi_j/\rho_j$ over the condensed components (§5.1.3) | – |
| $v_{\text{out}}$ | Outward Darcy velocity a pressure condition drives at a boundary face (§12.5, §13.7.5) | m·s⁻¹ |
| $v_{\text{rel},f}$ | Velocity of the solid relative to face *f* along its normal, $(v_s - w)\cdot\hat n_f = -c_f \hat n_f$ (§11.6.1) | m·s⁻¹ |
| $W$ | The integrator's iteration matrix $J - M/(\gamma_{\text{RK}} \Delta t)$ | – |
| $W_{pp}$, $W_{pm}$, $W_{mp}$, $W_{mm}$ | Blocks of $W$ in the split linear solve, rows then columns, *p* the physics' unknowns and *m* the mesh's (§15.9) | – |
| $W_n$ | Lumped volume of node *n* over the live cells, the weight of its velocity in the closures' norm (§11.3.5; overload W1) | m³ |
| $w$, $w_n$ | Mesh node velocity (at node *n*), $w = v_s + c$; an algebraic unknown on a moving line and under a prescribed mesh velocity, a function of the multipliers $\phi_i$ where a closure moves a mesh of more dimensions (overload W1) | m·s⁻¹ |
| $w_k$ | Weight $\lvert\mathbf{d}_k\rvert^{-2}$ of neighbour *k* in the least-squares gradient (§13.6.4); a quadrature weight in §16.5.3 (overload W1) | m⁻²; – |
| $w_h$ | Share of a collimated or cone heater's flux carried by beam *h*, $\sum_h w_h = 1$ (§8.4.2; overload W1) | – |
| $X$, $X_0$ | Moisture content of a phase change's liquid over its weighted sorbing solids, (6.10) / the activity laws' vanishing scale (`X0`, default $10^{-4}$) | kg·kg⁻¹ |
| $X_{\alpha}$ | Volume fraction (FDS/Gpyro V2 comparison notation, Greek subscript; internally $v_j$) | – |
| $x$, $y$ | Transverse/lateral coordinates (the coordinates of a planar mesh of quadrilaterals, the polar meshes included, and comparison text) | m |
| $x_a$ | Conversion of reactant $a$ against its reference, $\xi_a/\xi_{\text{ref}}$ (§6.4) | – |
| $\mathbf X_i$ | Jacobian matrix of the multilinear map of cell *i* at its centre, on a mesh of more dimensions; $J_{i,c}$ the determinant of the map's Jacobian matrix at its corner *c* (§11.3.5, §11.8) | m; m², on hexahedra m³ |
| $x_0$ | Coordinate, across the columns, of the plane a section shrinks towards under a lateral-shrinkage law; zero on a meridian section (§10.6, §11.3.3) | m |
| $x_J$ | Join of the depletion limiter's onset, in units of its threshold (`join`, default 1; §6.3.2) | – |
| $x_j$, $x_{j,s}$, $x_{j,\infty}$ | Mole fraction of gas component *j* in the pooling film, at the face and in the reservoir (§9.4.2, §12.3.3); $x_{v,\infty}$ that of the vapour of a phase change in the reservoir (§6.7.6) | – |
| $x_{\text{th}}$, $\delta_x$ | Conversion scales of the depletion limiter's onset and finite base (`conversion_threshold`, `conversion_base`; §6.3.2) | – |
| $Y_j$ | Mass fraction of component *j*, $\xi_j/\rho$ ($Y_k$ of species *k* at the face in the pooling film, §12.3.3) | – |
| $Z$ | Pre-exponential factor (Gpyro V2 notation; FDS uses $A_{\alpha\beta}$; internally $A$) | varies |
| $z$ | Axial / through-thickness coordinate (primary spatial variable) | m |
| $z_n$ | Position of mesh node *n* (a differential unknown on a moving mesh) | m |
| $z_i^c$ | Cell-center position of cell *i* (on a mesh of more dimensions the guarded centroid of the cell, of its section on a meridian section, an `SVector`; §13.2.5, §13.2.6) | m |
| $\Delta z$, $\Delta z_i$, $\Delta z_i(0)$ | Cell thickness (of cell *i*; initial) | m |

---

## 2. Greek letters

| Symbol | Meaning | SI units |
|---|---|---|
| $\alpha$ ($\alpha_{\text{eff}}$) | Volumetric absorption (extinction) coefficient | m⁻¹ |
| $\alpha_j$ | Mass-basis absorption coefficient of component *j* | m²·kg⁻¹ |
| $\alpha_{\text{conv}}$ | Conversion / extent variable (Gpyro V2 kinetics comparison) | – |
| $\alpha_{\text{th},\infty}$ | Thermal diffusivity of the free stream (pooling film, §12.3.3; overload A5) | m²·s⁻¹ |
| $\beta$ | Weighting parameter of the WEIGHTED mixing rule, $k = \beta k_{\parallel} + (1-\beta)k_{\text{series}}$ | – |
| $\beta_1,\dots,\beta_6$ | Parameters of the CAST isotherm, (6.13) | K, kg·kg⁻¹, kJ·mol⁻¹ as the terms require |
| $\gamma_{\text{RK}}$ | Stage coefficient of the integrator in $W = J - M/(\gamma_{\text{RK}} \Delta t)$ | – |
| $\gamma_s$ | Weight of the sorbing solid *s* in the moisture content, (6.10) | – |
| $\Gamma$ | Thermal property ratio $k/c_p$ of a gas (property-ratio and pooling films, §12.3.3; overload G1) | kg·m⁻¹·s⁻¹ |
| $\Gamma_i$ | Volume rate the node corrections sweep through the faces of cell *i*, $A_{i+1} c_{i+1} - A_i c_i$ on a line (§11.5.2; overload G1) | m³·s⁻¹ |
| $\Delta$ | Forward-difference / change operator (prefix) | varies |
| $\Delta\bar g$ | Differential Gibbs energy of sorption of the CAST isotherm, (6.13) | kJ·mol⁻¹ |
| $\Delta h_{\text{vap}}(T)$, $\Delta h^{\text{ref}}_{\text{vap}}$ | Latent heat of a phase change at $T$, by Kirchhoff's law, and at $T_{\text{ref}}$ (`latent_heat`), (6.16) (overload H1) | J·kg⁻¹ |
| $\Delta h_{\text{sorp}}(X,T)$ | Differential heat of sorption of an activity law, (6.18) (overload H1) | J·kg⁻¹ |
| $\delta_{ij}$ | Kronecker delta | – |
| $\delta_i$ | Positive-part mass scale of cell *i*, $\text{reltol} \cdot \varepsilon_m \cdot m^s_i(0)$ (its mass tolerance) | kg |
| $\delta_b$ | Scale of the softplus finite base of the depletion limiter (`base_scale`, default 10⁻⁸; §6.3.2) | kg·m⁻³ |
| $\delta_a$ | Width of the soft cap at one of an activity law (`δ`, default 0.01; §6.7.2) | – |
| $\delta_{\text{mov}}$, $\delta_{\chi}$ | Configuration flags of the state layout: one on a moving mesh / under a lateral-shrinkage law, zero otherwise (§3.1.2, §15.1.1) | – |
| $\varepsilon$, $\varepsilon_j$ | Emissivity (of component *j*) | – |
| $\varepsilon_{\text{eff}}$ | Effective (composition-weighted) emissivity | – |
| $\varepsilon_e$, $\varepsilon_b$, $\varepsilon_l$ | Transmissivity of the exposed face, $\varepsilon_{\text{eff}}$ of the first live cell smoothly floored at $10^{-3}$ / of the back face, $\varepsilon_l$ or zero for a mirror / $\varepsilon_{\text{eff}}$ of the last cell (§8.4) | – |
| $\varepsilon_m$ | Deactivation threshold: fraction of a cell's reference below which it deactivates (`threshold`, default 1e-2, at an order other than one a tenth of the limiter's `conversion_threshold`; overload E1) | – |
| $\varepsilon_{\text{band}}$ | Near-threshold band of deactivation, $\varepsilon_m \le \varepsilon_{\text{band}} < 1$ (`band`) | – |
| $\varepsilon_{AB}$ | Lennard-Jones well depth (collision integral) | J |
| $\epsilon_{\xi}$, $\epsilon_T$, $\epsilon_G$ | Slope scales of the van Albada reconstruction for the concentrations, the temperature and the history values: the square of a tolerance over the upwind cell's reference thickness (§11.6.2; overload E1) | (field units)²·m⁻² |
| $\epsilon_{\text{LS}}$ | Relative regularization of the least-squares normal matrix, 10⁻⁸ (`GRADIENT_REGULARIZATION`), switched on smoothly by the fit's conditioning (§13.6.4; overload E1) | – |
| $\eta$ | Guard of the distance-weighted harmonic face means, 10⁻²⁰ in the property's units (`FACE_MEAN_GUARD`; §1.4.4, §5.12, §7.1.2); in §17 the relative finite-difference step (overload E2) | property units |
| $\eta_{\text{dr}}$ | Dropped share of a face that carries gas, $\lvert c_{\text{dr}}\rvert/c_g$: the conductance the two-point flux leaves out over the conductance along the grain (`dropped_conductance`; §13.6.1; overload E2) | – |
| $\theta$, $\theta_i$ | Volumetric strain rate (dilation) of cell *i*, $(1/V) dV/dt$ (bold $\theta$ in §17 is the parameter vector; overload A2) | s⁻¹ |
| $\theta_A$ | Column-global **radial** volumetric strain rate, $(1/A) dA/dt$ (an algebraic unknown under a lateral-shrinkage law) | s⁻¹ |
| $\theta_L$ | **Axial** volumetric strain rate ($\theta - \theta_A$) | s⁻¹ |
| $\theta_\perp$ | Strain rate normal to a section of two dimensions under a lateral-shrinkage law, the share of $\theta_A$ the section does not resolve and each cell's balance carries, $\theta_A(3-g)/2$: $\theta_A/2$ on a planar section, zero on a meridian one (§10.6, §11.3.3) | s⁻¹ |
| $\theta_i^j$ | Stoichiometric coefficient (ThermaKin comparison notation; internally $\nu_{i,j}$) | – |
| $\theta_1$, $\theta_2$ | Polar angles from the face normal bounding a cone heater, `Cone(θ₁, θ₂)` (§8.4.2; overload A2) | rad |
| $\Theta$ | Wedge angle of a meridian section: the cross-section measure $A$ of a cylindrical mesh of quadrilaterals, in $(0,2\pi]$, $2\pi$ by default (§13.2.6) | rad |
| $\kappa$ ($\kappa_j$, $\kappa_{\text{eff}}$) | Permeability (Darcy) of component *j* / of the cell's mixture | m² |
| $\kappa_a$, $\lambda_a$ | Permeability and gas transfer coefficient along material axis $a\in\{1,2,3\}$: a component's per-axis entry (`PerAxis`, §4.4.11); of cell *i* ($\kappa_{i,a}$, $\lambda_{i,a}$), its components' entries along $a$ mixed by the material's rule (§5.6, §5.7, §9.3.1) | m²; m²·s⁻¹ |
| $\kappa_s$ | Solid absorption coefficient (FDS; compare effective $\alpha_{\text{eff}}$, not mass-specific $\alpha_j$) | m⁻¹ |
| $\Lambda$ | Face buoyancy of the pooling film relative to the hot free stream, $[1 - (M_{\text{face}}/T_s)(T_{\infty}/M_{\infty})]/(1 - T_{\infty}/T_s)$ (§12.3.3; overload B1) | – |
| $\Lambda_c$, $\Lambda_w$ | Centre and width of the pooling factor's logistic switch in $\Lambda$ (`PoolingFilm` keywords `Λc`, `Λw`, defaults 0.383, 0.102; §12.3.3) | – |
| $\lambda$ ($\lambda_j$, $\lambda_{\text{face}}$, $\lambda_{\text{eff}}$) | Gas transfer (diffusion) coefficient | m²·s⁻¹ |
| $\lambda_{\tau}$ | Factor of the layer equidistribution time, $\tau_{\text{eq},k} = \lambda_{\tau} L_{\text{layer}}/\vert \dot L_{\text{layer}}\vert $ at each estimate (`ActivationTime`, default 1.8; overload A6) | – |
| $\lambda_A$ | Lateral stretch of a section of two dimensions under a lateral-shrinkage law, $(A/A_0)^{1/2}$ (§10.6, §11.3.3; overload A6) | – |
| $\lambda_\perp$ | Stretch at a face of the direction a section does not resolve: the hoop stretch $r_f/r_{f,0}$ on a meridian section, $\lambda_A$ on a planar one under a lateral-shrinkage law, 1 otherwise (§7.1.3; overload A6) | – |
| $\ell$ | Characteristic particle/pore diameter (Carman–Kozeny); in §17 the scalar loss | m |
| $\mu$, $\mu_i$ | Gas dynamic (Sutherland) viscosity (of cell *i*; overload M2) | Pa·s |
| $\bar\mu$ | Mean direction cosine of the two-stream closure, 2/3: a hemispherical flux is attenuated at $\alpha/\bar\mu$ (`DIFFUSIVITY` $=1/\bar\mu$; §8.3.1; overload M2) | – |
| $\mu_h$ | Direction cosine of the heater's beam *h* in the solid (§8.4.2; overload M2) | – |
| $\mu_{\text{ref}}$ | Reference viscosity (= 1.716×10⁻⁵ at 273.15 K, air) | Pa·s |
| $\nu$ | Kinematic viscosity (Gpyro V2 Darcy comparison) | m²·s⁻¹ |
| $\nu_{i,j}$ | Stoichiometric coefficient (yield) of component *j* in reaction *i* (negative reactant, positive product) | – |
| $\xi_j$, $\xi_{j,i}$ | Mass concentration of component *j* (in cell *i*), $m_{j,i}/\tilde V_i$ — **constitutive species variable** | kg·m⁻³ |
| $\xi^{+}_{j,i}$ | Positive-part concentration $(m_{j,i})^{+}/\tilde V_i$ at which the property laws are evaluated | kg·m⁻³ |
| $\xi_{\text{ref},i}$ | Reference concentration of reaction *i*, its reference over the cell volume (§6.1, §6.4) | kg·m⁻³ |
| $\xi_{\text{th}}$ | Concentration scale of the depletion limiter (`DepletionLimiter` `threshold`, default 1 kg·m⁻³) | kg·m⁻³ |
| $\xi_{\text{tol},i}$ | Mass tolerance of cell *i* over its initial volume, the positivity scale of the relative-flux face states (§11.6.2, §11.6.3) | kg·m⁻³ |
| $\xi^{\text{eq}}_v$ | Bulk concentration of the vapour of a phase change in equilibrium with its liquid, (6.15) | kg·m⁻³ |
| $\xi_{\mathcal S}$, $\xi_{\text{floor}}$ | Weighted concentration of a phase change's sorbing solids, $\sum_s \gamma_s\xi^{+}_s$, and its floor (`SORBENT_FLOOR`, $10^{-3}$), (6.10) | kg·m⁻³ |
| $\rho$ | Bulk density ($\sum \xi_j$ for the total inventory density) | kg·m⁻³ |
| $\rho_j$ | Bulk (apparent) density of component *j*, its own pores included | kg·m⁻³ |
| $\rho_{i,j}$ | Intrinsic / skeletal density of component *j* (skeletal volume fraction only) | kg·m⁻³ |
| $\rho_g$ | Gas-phase density (ideal-gas law) | kg·m⁻³ |
| $\rho_{v,\text{sat}}$ | Density of the saturated vapour of a phase change, $M_v p_{\text{sat}}/(R_g T)$ (§6.7.3) | kg·m⁻³ |
| $\rho_{s,j}$ ($\rho_{s,\alpha}$) | FDS component density: the condensed-component mass concentration $\xi_j = m_j/V$ | kg·m⁻³ |
| $\rho_s$ (FDS comparisons) | Total condensed-material density, $\sum_{S,L} \xi_j$ | kg·m⁻³ |
| $\rho c_p^{\text{eff}}$ | Effective (mixture) volumetric heat capacity, every component, $\sum_j \xi_j c_{p,j}$ (discretely $C_i/V_i$) | J·m⁻³·K⁻¹ |
| $\sigma$ | Stefan–Boltzmann constant (= 5.670374419×10⁻⁸) | W·m⁻²·K⁻⁴ |
| $\sigma_s$ | Scattering coefficient (not modeled) | m⁻¹ |
| $\sigma_{AB}$ | Lennard-Jones collision diameter | Å |
| $\varsigma_i$ | Corner fraction of cell *i* of a mesh of more dimensions, $\min_c J_{i,c}/\overline{J_i}$, with $J_{i,c}$ the Jacobian determinant of its map at its corner *c* and $\overline{J_i}$ their mean: 1 on a parallelogram, 0 where the map is singular at a corner (`corner_fraction`; LaTeX `\varsigma`; §11.8) | – |
| $\tau_{\text{eq}}$ | Equidistribution time of a layer in the correction (keyword `τ`; overload T1) | s |
| $\tau_{\text{eq},1}$, $\tau_{\text{eq},2}$ | A layer's first and second estimate of its equidistribution time under `ActivationTime` (§11.7.5; overload T1) | s |
| $\tau_i$ | Optical thickness of cell *i*, $\alpha_i \Delta z_i$ (always subscripted or called optical; overload T1) | – |
| $\tau_L$ | Optical thickness of a whole layer or slab, $\int\alpha\,\mathrm dz$ over it (§8; overload T1) | – |
| $\tau_w$ | Time in which bound water follows a change in its surroundings under a phase change (§6.7.3; overload T1) | s |
| $\varphi$ | Porosity (gas void fraction), $1 - \sum_{S,L} \xi_j/\rho_{i,j}$ (U+03C6, LaTeX `\varphi`; overload A8) | – |
| $\vartheta$ | Reduced temperature $1 - T/T_c$ of the saturation curve of water, (6.12) | – |
| $\vartheta_{\text{row}}$, $\vartheta_k$ | Tilt of a row of a moving mesh: the angle between a face across the columns and its direction at the start; $\vartheta_k$ that angle, signed, at row face $k$ (§13.6.1, §12.9.1; overload A2) | rad |
| $\phi_i$ | Multiplier of cell *i* in the closure of a moving mesh of more dimensions, the column closure or the potential closure (U+03D5, LaTeX `\phi`; overload A8) | m²·s⁻¹ |
| $\varpi_i$ | Weight of cell *i* in the column closure's norm on a meridian section whose columns run along the axis of revolution, $(\bar r_i/R)^{-2}$, with $\bar r_i$ the mean radius of its nodes and $R$ the section's largest radius, both at the start; every cell counts alike elsewhere (§11.3.5; overloads B1, W1) | – |
| $\chi$, $\chi_i$ | **Pyrolysis progress** in cell *i*, $G_i/m_{\text{dry},i}$ (cumulative dry-gas mass released per unit initial dry-solid mass) | – |
| $\bar{\chi}$ | Column conversion, $\sum_i G_i / \sum_i m_{\text{dry},i}$ (the $m_{\text{dry}}$-weighted mean of $\chi_i$) | – |
| $\bar{\chi}_c$ | Column conversion smoothly clamped into $[-10^{-3}, 1 + 10^{-3}]$ (`LATERAL_CLAMP_WIDTH`), the argument of the lateral-shrinkage law (§10.4) | – |
| $\psi$, $\psi_0$ | Pooling factor of the pooling film, the share of the no-outflow exchange the face keeps, and its floor (`PoolingFilm` keyword `ψ0`, default 0.577; §12.3.3; overload B1) | – |
| $\psi_{\text{VA}}(a, b; \epsilon)$ | Smooth van Albada slope of the relative-flux reconstruction (§11.6.2) | (field units)·m⁻¹ |
| $\Phi$ | Generic cell field in the two-point gradient, where the face index $f$ shares the formula (§13.6.1); $\Phi_a(v)$ the reach of reactant *a* from node *v* of a reaction network, the mass of *a* one unit of *v*'s inventory can become (§6.5.5); in §17 the terminal part of a loss | varies |
| $\Omega(t)$, $\Omega_i(t)$ | Live region of the column (§16.2); region of cell *i* (§7.2, §11.2.1) | – |
| $\Omega_D$ | Diffusion collision integral (Neufeld) | – |
| $\omega_{j,i}$ | Net volumetric production rate of component *j* by reactions and phase changes in cell *i*, $\sum_r \nu_{r,j} r_r \pm r_{\text{pc}}$ (= $S_{j,i}$; the code's $\omega$); the cell's source is $\omega_{j,i} \tilde V_i$ | kg·m⁻³·s⁻¹ |
| $\dot{\omega}'''$ | Volumetric reaction rate (Gpyro V2 comparison notation; internally $r$) | kg·m⁻³·s⁻¹ |

---

## 3. Subscripts

| Subscript | Meaning |
|---|---|
| $j$ | Component / species index (1…$N_C$) |
| $i$ | Cell index (1…n); also reaction index in kinetics context (see overload I1) |
| $n$ | Node index (1…n+1) in node quantities ($z_n$, $w_n$, $c_n$); bare $n$ is the cell count |
| $r$, $\alpha\beta$ | Reaction index; in §15, where stated, a row of the state vector ($f_r$, $s_r$, $J_{rc}$) |
| $k$ | Layer or cell index inside a sweep (closure and correction context); the receiver of a merge (§14, §16.7); a neighbour in the least-squares gradient (§13.6.4); a species of the pooling film (§12.3.3); a quadrature node (§16.5.3) |
| $q$ | Parameter index (§17); a node of a face in the multi-dimensional sweep vectors $s_{q,f}$ (§11.6.5) |
| $e$ | The exposed face, the upstream face of the first live cell ($I^\pm_e$, $A_e$, $\varepsilon_e$, §8); a deactivation event in the ledger ($m^{\text{lost}}_e$, §16) |
| $b$ | The back face ($I^\pm_b$, $A_b$, $\varepsilon_b$, §8) |
| $l$ | The last cell of the column, at the back ($\varepsilon_l$, §8.4.3) |
| $i_1$ | The first live cell, beside the exposed face (§8.3.3) |
| $u$, $d$ (radiation) | A cell's upstream face, toward the exposed face, and downstream face, toward the back (§8.3) |
| $h$ (radiation) | A beam direction of a collimated or cone heater ($\mu_h$, $w_h$, $I_{h,f}$, §8.4.2) |
| $g$ | Gas phase / gaseous component |
| $s$ | Solid / condensed phase |
| $\ell$, $\text{liq}$ | Liquid phase |
| $L$, $R$ | Left / right of a face |
| $o$, $n$ (face context) | Owner / neighbour cell of a face |
| $f$ | Face-centered quantity |
| $\text{face}$ | Face-averaged property |
| $\text{eff}$ | Effective (mixture) property |
| $\text{cell}$ | Cell-centered quantity |
| $s$ (boundary) | Surface (boundary face) — e.g. $T_s$, $\xi_{j,s}$ |
| $\text{inc}$ | Incident (a heater's radiation arriving at a face) |
| $\infty$ | Ambient / surroundings; the free stream of a blowing model |
| $\text{ref}$ | Reference value |
| $\text{in}$ | Arriving from outside ($q^{\text{in}}_e$, §8.4); entering the live region ($\dot H_{\text{in}}$) |
| $\text{out}$ | Leaving ($\dot m_{\text{out}}$, $v_{\text{out}}$) |
| $\text{live}$ | Restricted to the live cells or the live boundary faces (§16) |
| $\text{layer}$ | A layer of the equidistribution correction ($n_{\text{layer}}$, $L_{\text{layer}}$) |
| $\text{rel}$ | Relative to the moving mesh ($v_{\text{rel},f}$, $F^E_{\text{rel},f}$) |
| $\text{tol}$ | Tolerance scale ($\xi_{\text{tol},i}$) |
| $\text{floor}$, $\text{reg}$ | Floor / regularizing part of the caloric extension ($C_{\text{floor},i}$, $C_{\text{reg},i}$) |
| $\text{ext}$ | External source |
| $\text{min}$, $\text{max}$ | Lower / upper bound |
| $\text{dry}$ | Dry pyrolysis gas (the gases the solids give off) |
| $\text{init}$, $0$ | Initial value |
| $\text{top}$, $\text{bot}$ | Top (z=L) / bottom (z=0) boundary |
| $\text{rxn}$ | Reaction-source contribution |
| $\text{cond}$, $\text{conv}$, $\text{rad}$ | Conduction / convection / radiation contribution |
| $\parallel$, $\text{series}$ | Parallel / series mixing limit |
| $\text{total}$ | All-component total (e.g. $\rho_{\text{total}} = \sum_j \xi_j$) |

## 4. Superscripts and accents

| Mark | Meaning |
|---|---|
| $x^{\circ}$, $x^{o}$, $x_{\text{init}}$ | Value at previous time step / initial value |
| $x(0)$ | Value at the initial (reference) state, e.g. $V_i(0)$, $\Delta z_i(0)$, $m^s_i(0)$ |
| $x^{+}$, $x^{-}$ (radiation) | Hemispherical flux toward the exposed face / toward the back ($I^+$, $I^-$, §8) |
| $x^{+}$ | One-sided positive part, e.g. $\xi^{+}$, $(m)^{+}$ (zero at and below zero, the identity above the scale $\delta_i$); never a state after an event, which carries a hat |
| $\hat x$ (hat) | The receiver's state after a deactivation merge ($\hat m_{j,k}$, $\hat V_k$, §14.3.3); $\hat n_f$ the unit normal of face *f*, and on a bold letter a unit vector ($\hat{\mathbf n}$, $\hat{\mathbf c}$, $\hat{\mathbf t}$, $\hat{\mathbf d}_n$, $\hat{\mathbf e}_a$) |
| $x^{\text{solid}}$ | Restricted to the condensed (solid and liquid) components |
| $x^{\text{diff}}$, $x^{\text{adv}}$ | Diffusive / advective flux component |
| $x^{E}$ | Energy (the face energy flux $F^E_f$) |
| $x^{\text{rad}}$ | Radiative transfer in the solid ($S^{\text{rad}}_i$) |
| $x^{\text{lost}}$, $x^{\text{reg}}$ | What a deactivation event removes from the live region / the caloric regularization it writes to its record ($m^{\text{lost}}_e$, $H^{\text{lost}}_e$, $H^{\text{reg}}_e$) |
| $x^{\text{rel}}$ (on a defect) | Relative defect ($d_m^{\text{rel}}$, $d_H^{\text{rel}}$) |
| $x^{c}$ | Cell-center (e.g. $z_i^c$) |
| $\bar x$ (overbar) | Column / spatial average (e.g. $\bar{\chi}$, $\bar J_g$), a two-point face mean ($\bar T_f$), or Gpyro V2-style mixture average ($\bar{\rho}$); $\bar c_{p,\infty}$ the free-stream heat capacity averaged between $T_{\infty}$ and $T_s$ |
| $\tilde x$ (tilde) | Normalized, clamped or guarded trial-state quantity (e.g. $\tilde T_i$ the trial temperature, $\tilde V_i$ the floored volume); on a face temperature, $\tilde T_f$, the relative-flux reconstruction |
| $\dot x$ (overdot) | Time rate / flux (e.g. $\dot m$, $\dot M$, $\dot{\omega}$) |
| $x'$, $x''$, $x'''$ | Per-length / per-area / per-volume (blowing-model fluxes $\dot m''$; FDS/Gpyro V2 comparison notation) |

## 5. Operators

| Operator | Meaning |
|---|---|
| $\partial/\partial t$ | Partial time derivative (Eulerian, fixed point) |
| $D_s/Dt$ | Solid-following time derivative, $\partial/\partial t + v_s\cdot\nabla$ (the mesh-frame rate where the mesh moves with the solid) |
| $d/dt$ | Total time derivative; of a cell inventory, following the cell |
| $\nabla$, $\nabla\cdot$ | Gradient / divergence (1D: $\partial/\partial z$, $(1/V_i) \sum_f s_{if} A_f F_f$) |
| $\nabla^{2}$ | Laplacian / second derivative |
| $\sum$, $\int$ | Sum / integral |
| $\operatorname{clamp}(x,a,b)$ | Clamp $x$ to $[a,b]$ |
| `smooth_clamp`, `smooth_floor`, $(\cdot)^{+}$, $\mathcal{P}(x, \delta)$ | The C¹ guards of trial states (§13.10.3): clamp with cubic joins, floor, one-sided positive part (written $\mathcal{P}(x, \delta)$ with its scale $\delta$ in §11.6.3) |
| $\mathcal{S}(x)$ | Smoothstep $x^{2}(3 - 2x)$ clamped to $[0, 1]$ (the correction's activation, §11.7.3) |
| $\tanh$ | Hyperbolic tangent (smooth temperature gates; the depletion onset above its join) |
| $\Vert \cdot\Vert _2$, $\Vert \cdot\Vert _W$ | Euclidean norm / norm weighted by the matrix $W$ of a least-squares loss (§17, §18) |
| $\operatorname{diag}(v)$ | Diagonal matrix from vector $v$ |
| $J$, $M$, $W$ | Jacobian / mass matrix / iteration matrix (§15) |

---

## 6. Physical constants (fixed values)

| Constant | Symbol | Value | Units |
|---|---|---|---|
| Universal gas constant | $R_g$ | 8.31446261815324 | J·mol⁻¹·K⁻¹ |
| Stefan–Boltzmann constant | $\sigma$ | 5.670374419×10⁻⁸ | W·m⁻²·K⁻⁴ |
| Reference pressure | $P_{\text{ref}}$ | 101325 | Pa |
| Reference temperature | $T_{\text{ref}}$ | 298.15 | K |
| Reference molar mass (air) | $M_{\text{ref}}$ | 0.029 | kg·mol⁻¹ |
| Reference viscosity (air, 273.15 K) | $\mu_{\text{ref}}$ | 1.716×10⁻⁵ | Pa·s |
| Sutherland constant (air) | $S$ | 110.4 | K |
| Kozeny constant (spheres) | — | 180 | – |

### 6.1 Numerical constants and defaults

| Quantity | Symbol | Value | Units | Source |
|---|---|---|---|---|
| Property bracket | $[T_{\text{min}}, T_{\text{max}}]$ | [200, 3000] | K | `T_PROPERTY_MIN`, `T_PROPERTY_MAX` |
| Width of the trial clamp's joins | — | 1 | K | `TRIAL_TEMPERATURE_WIDTH` |
| Floor of the volumetric heat capacity | $\rho c_{p,\text{floor}}$ | 1.0×10³ | J·m⁻³·K⁻¹ | `RHO_CP_FLOOR` |
| Porosity floor (smooth) | — | 10⁻¹² | – | `POROSITY_FLOOR` |
| Viscosity floor (smooth) | — | 10⁻¹² | Pa·s | `MU_FLOOR` |
| Guard of the harmonic face means | $\eta$ | 10⁻²⁰ | property units | `FACE_MEAN_GUARD` |
| Regularization of the least-squares gradient | $\epsilon_{\text{LS}}$ | 10⁻⁸ | – | `GRADIENT_REGULARIZATION` |
| Conditioning of the gradient fit at and below which the regularization is full | — | 10⁻⁶ | – | `GRADIENT_SPAN` |
| Conditioning of the gradient fit at and above which the regularization vanishes | — | 10⁻⁴ | – | `GRADIENT_SUPPORT` |
| Relative normal conductivity of an insulating neighbour in the gradient fit | — | 10⁻¹² | – | `INSULATING_NEIGHBOUR` |
| Tolerance of the principal-direction tests under the material's frames: of a mirror face's normal for each group's projector $\mathbf B_g$ (absolute) and for the tensor at the start (relative to $\lvert\mathbf K\hat{\mathbf n}\rvert$), and of the azimuth of a meridian section for each group's projector (absolute); and of a pooling film's face normal along the mesh's last coordinate direction, $\hat n_D\ge1-10^{-8}$ | — | 10⁻⁸ | – | `MIRROR_PRINCIPAL_TOLERANCE` |
| Tolerance of a frame's orthonormality, on every entry of $\mathbf Q^{\mathsf T}\mathbf Q-\mathbf I$ | — | 10⁻⁸ | – | `FRAME_TOLERANCE` |
| Largest turn of the material's frame between the two cells of a face where gas moves, as the sine of the angle a group of axes turns | — | $\sin 50°$ | – | `FRAME_TURN` |
| Tolerance of an aligned face: the sine of the angle between each group's $\sum_{a\in g}\mathbf p_a(\mathbf p_a\cdot\hat{\mathbf n})$, or $\mathbf C\hat{\mathbf n}$, and the line of the flux; and the share of a tensor's largest coefficient along the axes at and below which $\lvert\mathbf C\hat{\mathbf n}\rvert$ carries no flux along the normal | — | 10⁻¹⁰ | – | `ALIGNED_TOLERANCE` |
| Largest K-orthogonality defect of the gas transport at the start, on a fixed or a moving mesh; and, on a fixed mesh where the flux's direction changes with the state, at every accepted state | — | 1° | rad | `GAS_ORTHOGONALITY_TOLERANCE` |
| Dropped share of a face's gas conductance along the grain above which a solve with gas transport on a moving mesh of two dimensions ends, read at every accepted state (§13.6.1) | $\eta_{\text{dr}}$ | 0.3 | – | `DROPPED_CONDUCTANCE_LIMIT` |
| Alternation of the rows from one column to the next, the slope of a zigzag, above which such a solve ends, read at every accepted state (§13.6.1) | — | 0.2 | – | `ROW_ALTERNATION_LIMIT` |
| Corner fraction of a live cell at which a solve on a moving mesh of more dimensions ends, and at or below which a moving mesh is refused at the start (§11.8) | $\varsigma_i$ | 0.05 | – | `CORNER_FRACTION_LIMIT` |
| Smooth floor of the squared length of a convected material axis (§7.1.3) | — | 10⁻¹⁶ | – | `AXIS_FLOOR` |
| Normal shared by the faces of a plane, a symmetry tag of a moving mesh or a slip wall `tag => :normal`: the least $\lvert\hat{\mathbf n}\cdot\hat{\mathbf n}'\rvert$ of a face's normal and the first face's, and the least $\lvert\hat n_k\rvert$ at which the plane counts as normal to coordinate axis $k$ (§11.3.5) | — | $1-10^{-12}$ | – | `_plane_normal` |
| Wall against a column under the column closure: the squared cosine between the wall's normal and the column's direction $\hat{\mathbf d}_n$ is at most this where the wall contains the column and at least one less this where it stops it; a column between the two crosses the wall obliquely and is refused (§11.3.5) | — | 10⁻¹² | – | `_free_directions` |
| Straightness of the columns a mesh declares: the largest part along the column, over its length, of a sweep vector of a cell's side that lies between two columns (§13.9.6) | — | 10⁻¹⁰ | – | `_COLUMN_TOLERANCE` |
| Floor of a centre-to-face distance, fraction of its reference value | — | 10⁻⁸ | – | `DISTANCE_FLOOR_FRACTION` |
| Floor of a cell volume, fraction of its initial value | — | 10⁻⁸ | – | `VOLUME_FLOOR_FRACTION` |
| Length floor of a collapsed face or cell, fraction of the reference length $L_{\text{ref}}$ | — | 10⁻⁸ | – | `LENGTH_FLOOR_FRACTION` |
| Floor of a face area in the relative velocity of a meridian section, fraction of its reference area | — | 10⁻⁸ | – | `AREA_FLOOR_FRACTION` |
| Smooth floor of the conductivity the gas transport and the gas-bearing boundary read, a cell's or its conductivity along the face normal | — | 10⁻⁶ | W·m⁻¹·K⁻¹ | `CONDUCTIVITY_FLOOR` |
| Half-width of the clamp band of $\bar{\chi}_c$ | — | 10⁻³ | – | `LATERAL_CLAMP_WIDTH` |
| Deactivation threshold | $\varepsilon_m$ | 10⁻² | – | `solve(...; threshold)` |
| Near-threshold band under a moving correction and on a fixed mesh | $\varepsilon_{\text{band}}$ | 0.1 | – | `CORRECTION_BAND` |
| Activation bounds | $(r_{\text{hi}}, r_{\text{lo}})$ | (0.3, 0.1) | – | `EquidistributionCorrection` |
| Layer-time factor | $\lambda_{\tau}$ | 1.8 | – | `ACTIVATION_TIME_FACTOR` |
| A fixed equidistribution time, for `EquidistributionCorrection(τ = …)` | $\tau_{\text{eq}}$ | 720 | s | `EQUIDISTRIBUTION_TIME` |
| Depletion-limiter scale | $\xi_{\text{th}}$ | 1.0 | kg·m⁻³ | `DepletionLimiter()` |
| Join of the depletion onset | $x_J$ | 1.0 | – (units of $\xi_{\text{th}}$) | `DepletionLimiter()` |
| Scale of the finite power base | $\delta_b$ | 10⁻⁸ | kg·m⁻³ | `DepletionLimiter()` |
| Diffusivity of the two-stream rows | $1/\bar\mu$ | 3/2 | – | `DIFFUSIVITY` |
| Floor of the exposed face's transmissivity | — | 10⁻³ | – | `INTERFACE_FLOOR` |
| Residual estimate at which the iteration of the split linear solve stops, over the right-hand side in the same scaled units (§15.9) | — | 10⁻⁹ | – | `SPLIT_TOLERANCE` |
| Most products with the matrix that iteration takes before the whole matrix is factored (§15.9) | — | 10 | – | `SPLIT_PRODUCTS` |
| Residual of the split solve's solution, formed with one product more, above which the whole matrix is factored (§15.9) | — | 10⁻⁸ | – | `SPLIT_ACCEPT` |

---

## 7. Overloaded / reserved symbols — resolutions (BINDING)

These symbols are overloaded somewhere in the source subsystems. The resolution
below is authoritative; writers must use the disambiguating subscript/context.

- **χ (chi) — A1 [pyrolysis progress vs. cross-section ratio].** The variable
  cross section defines $\chi_i = G_i/m_{\text{dry},i}$ as the **pyrolysis progress**
  (dimensionless, cumulative dry-gas mass released per unit initial dry-solid
  mass) and $\bar{\chi} = \sum G_i/\sum m_{\text{dry},i}$ as the column conversion; it is easily
  misread as the cross-section area ratio. **Resolution:** $\chi$ is *always*
  pyrolysis progress; the cross-section ratio is $A/A_0 = \text{law}(\bar\chi)$ and is never
  written as $\chi$. No time-derivative operator carries a $\chi$ subscript. The
  blowing ratio, which the code calls `χ`, is written $R_b$ (B1).

- **θ (theta) — A2 [strain rate vs. stoichiometry vs. parameters].** Internally
  $\theta$ is the **volumetric strain rate** (s⁻¹), with $\theta_A$ radial and $\theta_L$
  axial. ThermaKin uses $\theta_i^j$ for stoichiometric coefficients.
  **Resolution:** use $\nu_{i,j}$ for stoichiometry everywhere; reserve $\theta$ for
  strain rate. $\theta_i^j$ appears only in the ThermaKin-comparison passage and is
  immediately mapped to $\nu_{i,j}$. The one exception is §17 (sensitivity), where
  the bold $\theta \in \mathbb{R}^p$ is the vector of parameters and $\theta_q$ its *q*-th entry;
  the strain rate does not appear in that chapter. In Chapter 8 $\theta_1 < \theta_2$ are
  the polar angles of a cone heater, never a cell's strain rate. The tilt of a
  mesh's row is an angle and is written $\vartheta_{\text{row}}$ ($\vartheta_k$ at row face $k$), never $\theta$; bare $\vartheta$
  is the reduced temperature of (6.12).

- **A — A3 [area vs. pre-exponential factor].** $A$ is the **cross-sectional
  area** and $A_f$ the area of face $f$; the Arrhenius pre-exponential is $A_i$ /
  $A_{\alpha\beta}$ (always subscripted by reaction). **Resolution:** bare $A$ = area in
  physics chapters; $A_f$ = face area; $A_i$ = pre-exponential (kinetics). The
  Gpyro V2 pre-exponential $Z$ and FDS $A_{\alpha\beta}$ are compared with $A_i$; copying values requires matching the rate basis (§6.10). In the
  mesh-motion rows on a line (§10, §11, §15) a face is named by its node, so
  $A_i$ and $A_{i+1}$ there are the areas of the faces at nodes $i$ and $i + 1$,
  the two faces of cell $i$; a reaction subscript never appears in those rows.

- **κ vs. K — A4 [permeability].** Use **$\kappa$** for permeability throughout.
  $K$ (Gpyro V2 permeability) appears only in comparison text and is mapped to $\kappa$.
  $K_{\text{pc}}$ (label pc) is the exchange rate of a phase change (§6.7.3) and $K_j$ a
  species wall diffusivity; neither is a permeability. The bold $\mathbf K$
  ($\mathbf K_{i,f}$) is the conductivity tensor of a cell at a face (§7.1.3), and
  the bold $\mathbf C$ ($\mathbf C_{i,f}$) the tensor of one of its gas transport
  coefficients, the permeability's among them through the mobility (§9.6); a face is
  K-orthogonal where $\mathbf K\hat{\mathbf n}$, or for the gas transport each
  $\mathbf C\hat{\mathbf n}$, lies along the line its flux is taken along.

- **α — A5 [absorption vs. conversion vs. absorptivity].** $\alpha$ (or $\alpha_{\text{eff}}$) =
  **volumetric absorption coefficient** (m⁻¹); $\alpha_j$ = mass-basis absorption
  coefficient (m²·kg⁻¹). Conversion (Gpyro V2) is $\alpha_{\text{conv}}$; FDS $\kappa_s$ has the units of $\alpha_{\text{eff}}$, not $\alpha_j$; matching attenuation also requires the angular closure (§8.9.3).
  The absorptivity of a surface for incident radiation is **$a$** ($a_j$,
  $a_{\text{eff}}$, $a_s$), never $\alpha$; it equals $\varepsilon_{\text{eff}}$ under Kirchhoff's law unless a
  component sets its own `surface_absorptivity`. The free stream's thermal
  diffusivity in the pooling film is $\alpha_{\text{th},\infty}$.

- **λ — A6 [gas transfer vs. anything else].** $\lambda$ is reserved for the **gas
  transfer (diffusion) coefficient** (m²·s⁻¹). Do not use $\lambda$ for thermal
  conductivity (that is $k$) or eigenvalues. Two exceptions carry a code keyword
  $\lambda$: the factor of `ActivationTime` (default 1.8), written **$\lambda_{\tau}$** wherever a
  formula needs it (prose may call it "the layer-time factor λ = 1.8" when
  `ActivationTime` is named in the same sentence); and the film constant of
  `CouetteFilm` (default 1/2), which appears only inside $B_{\lambda} = 2\lambda \dot m'' c_{p,g}/h$
  in §12.3.3 and the User Guide's blowing passage, always with `CouetteFilm`
  named. The layer-time factor is never written $\Lambda$; $\Lambda$ is the pooling film's
  face buoyancy (B1). The stretches of a section of two dimensions always carry
  their subscript: $\lambda_A$ is the lateral stretch under a lateral-shrinkage law and
  $\lambda_\perp$ the stretch at a face of the direction the section does not resolve,
  while a numeral or the axis index $a$ in the subscript ($\lambda_a$, $\lambda_{i,a}$) marks
  the transfer coefficient along a material axis.

- **ρ subscripts — A7 [bulk vs. intrinsic].** $\rho_j$ = bulk density (mixing,
  mixture density); $\rho_{i,j}$ = intrinsic/skeletal density (skeletal volume
  fraction only). Never write a bare $\rho_i$ for skeletal density without the
  explicit "intrinsic" qualifier; prefer $\rho_{i,j}$.

- **h — H1 [heat of reaction; sign; sensible enthalpy].** $h$ (kinetics) and
  $h_r$ = heat of reaction per kg of reactant, with **h > 0 endothermic**
  internally; ThermaKin publishes $h > 0 = \text{exothermic}$ (Gpyro V2 and FDS do not). The conversion to the
  volumetric source carries the minus sign: $Q_{\text{rxn}} = -\sum h_r r_r$. With a
  *component* subscript, $h_j(T)$ is the component's **sensible enthalpy**
  $\int_{T_{\text{ref}}}^T c_{p,j} dT$; the two never share a subscript ($r$ reaction, $j$
  component). The sensible enthalpy on the datum is always $h_j(T)$, never
  $\Delta h_j(T)$; $\Delta h$ is reserved for a difference between two stated temperatures
  ($\Delta h_g(T_s, T_{\infty})$), for the effective heat of combustion $\Delta h_{c,\text{eff}}$, and for
  the latent heat $\Delta h_{\text{vap}}$ and heat of sorption $\Delta h_{\text{sorp}}$ of a phase
  change, whose heat per kg evaporated is $h_{\text{pc}}$ (§6.7.4). The
  convective coefficient is $h_{\text{conv}}$, the mass coefficient $h_m$, the pressure coefficient
  $h_P$, all subscripted (inside §12.3.3 the convective coefficient of the
  blowing formulas is the bare $h$, and $h_{\text{eff}} = R_b h$). A cell thickness is
  $\Delta z_i$, never $h_i$, even where the code names it $h$. In §17 $h_q$ is the
  finite-difference step of parameter $q$.

- **H — H2 [Heaviside vs. inventory].** $H(\cdot)$ with an argument is the
  Heaviside step (realized as a tanh ramp), and $H_{\text{min},i}(T)$, $H_{\text{max},i}(T)$
  are the smooth temperature gates of reaction $i$ (§6.2.2); $H_i$ with a cell
  subscript is the sensible-enthalpy inventory of cell $i$, and $H_{\text{live}}$, $H_m$,
  $H^{\text{lost}}_e$, $H^{\text{reg}}_e$ are the ledger's and the deactivation event's
  sensible enthalpies (§16).

- **i — I1 [cell index vs. reaction index].** $i$ is the **cell index** in
  discretization/geometry/mesh-motion chapters; in the kinetics chapter $i$ is
  the **reaction index** (with $j$ the component index). Each chapter states its
  convention in its first paragraph. Where both appear together, use $i$ = cell,
  $r$ = reaction.

- **φ — A8 [porosity only].** $\varphi$ (U+03C6, LaTeX `\varphi`) is **porosity**; do
  not reuse it for view factor (that is $F$), a potential or a generic field
  (that is $f$, or $q$ in a reconstruction). $\varphi$ denotes the intrinsic-density
  form $1 - \sum_{S,L} \xi_j/\rho_{i,j}$, one minus the skeletal volume fraction; it is
  evaluated unclamped where admissibility is tested and floored smoothly at
  10⁻¹² where the pressure closure divides by it. The all-phase gas volume
  fraction $\sum v_j^{\text{gas}}$ is a different quantity and is not written $\varphi$. The
  per-cell multiplier of the column and the potential closure (code `φ`) is written $\phi_i$ (U+03D5,
  LaTeX `\phi`); since the two glyphs are easily confused, $\phi$ appears only with
  its cell subscript and only in the multi-dimensional closure. The blowing
  models' film parameter, which the code calls `φ`, is written $B_{\lambda}$ or $B_{\Gamma}$
  (B1).

- **S — S1 [source vs. Sutherland constant].** $S$ with a subscript
  ($S_j$, $S_{\text{dry}}$, $S_{E,i}$, $S_T$, $S^{\text{rad}}_i$) is a source term; bare $S$ is
  the Sutherland constant in the viscosity law only. The lowercase $s_{if}$ is the
  face orientation sign; $s_r$ (row subscript, §15.5.4) is the equation scale of
  a row and $s_k$ (§12.3.3) the pooling film's diffusivity ratio. In §17,
  $S_{kq} = \partial y_k/\partial\theta_q$ is the sensitivity matrix and $S_q^1$, $S_q^T$ the
  first-order and total Sobol indices; no source term appears there.

- **ε — E1 [emissivity vs. thresholds vs. numerical scales].** $\varepsilon$, $\varepsilon_j$,
  $\varepsilon_{\text{eff}}$ are emissivities; $\varepsilon_m$ (deactivation threshold) and $\varepsilon_{\text{band}}$ (band)
  are fractions of a cell's reference condensed mass; $\varepsilon_{AB}$ is the
  Lennard-Jones well depth. The subscript always disambiguates. The numerical
  scales of the van Albada slope ($\epsilon_{\xi}$, $\epsilon_T$, $\epsilon_G$, and the $\epsilon$ argument of
  $\psi_{\text{VA}}$) and of the least-squares regularization ($\epsilon_{\text{LS}}$) use the lunate $\epsilon$
  (LaTeX `\epsilon`); the physical quantities and the deactivation fractions use
  $\varepsilon$ (LaTeX `\varepsilon`).

- **η — E2 [guards vs. finite-difference step].** $\eta$ is the guard added to the
  denominator of a guarded harmonic face mean, in the units of the averaged
  property (10⁻²⁰), for thermal conduction. In
  §17 $\eta$ is the relative finite-difference step and $\eta_{\text{abs}}$ its absolute
  floor; no face mean appears there. The share of a face's gas conductance the
  two-point flux leaves out is written $\eta_{\text{dr}}$, always with its subscript.

- **τ — T1 [optical thickness vs. equidistribution time].** $\tau_i$ with a cell
  subscript, or "optical thickness" in words, is $\alpha_i \Delta z_i$; $\tau_{\text{eq}}$ in the
  mesh-correction and burnout chapters (§11, §14) is a layer's equidistribution
  time [s], and $\tau_{\text{eq},1}$, $\tau_{\text{eq},2}$ its two estimates
  ($\tau_{\text{eq},k}$ for either; the subscript after "eq" counts the estimates,
  never a cell). $\tau_L$ is the optical thickness of a whole layer or slab, $\int\alpha\,\mathrm dz$
  over it (§8). $\tau_w$ (liquid subscript, §6.7.3) is the time in which bound water
  follows its surroundings. A time variable of integration is written $t$, never $\tau$.
  In §15.9 alone $\tau_i$ is the absolute tolerance of row $i$, the $\text{atol}_r$ of
  §15.5.4, in the test of the union's entries and in the norm $\lVert\cdot\rVert_\tau$ of the
  split solve.

- **M — M1 [molar mass vs. mass matrix vs. history].** $M$, $M_j$
  (and $M_{\text{face}}$, $M_{\infty}$) is molar mass; $M$ in the linear-algebra context of §15
  is the integrator's mass matrix (sans-serif $\mathsf{M}$ in §3 and §15). The second
  member of the conversion-history pair, which the code calls `M`, is written
  $m_{\text{dry},i}$, its rate $\dot m_{\text{dry},i}$. The gas mobility $\kappa/\mu$ is written
  $\text{mob}_i$ ($\text{mob}_f$ at a face), never $m$, which is a mass.

- **c — C1 [heat capacity vs. correction].** The specific heat capacity is
  always $c_p$ ($c_{p,j}$); bare $c$ (or $c_n$ at node $n$) is the node correction
  $w - v_s$. A gas transport coefficient at a face of a mesh of more dimensions
  carries a label: $c_{\text{tp}}$ and $c_{\text{dr}}$ its two-point and dropped parts, $c_g$ its
  value along the grain ($g$ for the grain, not the gas) and $c_{i,a}$ cell $i$'s
  along material axis $a$. The hatted $\hat{\mathbf c}$ is the unit vector of the line a
  face's flux is taken along and $\hat{\mathbf t}$ the unit vector along the face
  (§13.6.1). In $\mathbf G_f$ alone (F1) the bold $\mathbf c$ is the vector between the two
  cells' centres and $\mathbf t$ the face's edge; elsewhere the bold $\mathbf c$ is the
  vector of the node corrections, and in §7.1.3 $\mathbf t$ the part of $\mathbf K\hat{\mathbf n}$
  off the line of the flux.

- **a — A9 [absorptivity vs. activation].** $a_j$, $a_{\text{eff}}$, $a_s$ (component,
  effective or surface subscript) are surface absorptivities; $a_i$, $a_n$ (cell
  or node subscript, correction context only) are the correction's activation
  switches, and $a^{\text{lo}}_i$, $a^{\text{lo}}_n$ its second switches. A row's absolute tolerance is written $\text{atol}_r$ (§15.5.4), never
  $a_r$. The activity of a phase change's liquid is written with its arguments,
  $a(X,T)$, and the cap's width $\delta_a$ (§6.7.2).

- **N — N1 [species fluxes vs. counts].** $N_j$ is species mass flux and
  $n_j$ is species molar flux. Total pressure is $P = \sum_j p_j$.
  Every count carries a subscript: $N_C$, $N_R$,
  $N_{\text{state}}$, $N_{\text{node}}$, $N_{\text{cell}}$, $N_{\text{blk}}$. The number of cells across a layer of
  the equidistribution correction is $n_{\text{layer}}$, in the gain $n_{\text{layer}}^{2}/\tau_{\text{eq}}$.

- **Blowing — B1 [blowing ratio, film parameters, pooling].** The code's
  blowing ratio $\chi$ is written **$R_b$** ($h_{\text{eff}}/h$) and its film parameter $\varphi$
  is written **$B_{\lambda}$** (`CouetteFilm`) or **$B_{\Gamma}$** (property-ratio and pooling
  films), because $\chi$ is the pyrolysis progress (A1) and $\varphi$ the porosity (A8);
  $F_b(x) = x/(e^x - 1)$ is the film factor, $\psi$ the pooling factor ($\psi_0$ its
  floor) and $\Lambda$ the face buoyancy ($\Lambda_c$, $\Lambda_w$ the switch constants). Code
  keyword names (`λ`, `n_Γ`, `n_D`, `ψ0`, `Λc`, `Λw`) are kept as they are in
  code wherever a keyword is meant. The weight of a cell in the column closure's
  norm, which the code calls `ψ`, is written $\varpi_i$, never $\psi$.

- **d — D1 [distances vs. defects vs. least-squares vectors].** $d$ with a face
  or cell subscript ($d_L$, $d_o$, $d_{U,f}$, $d_{LR}$) is a distance;
  $d_m$, $d_H$ (and their relative forms $d^{\text{rel}}$) are the conservation audit's
  mass and energy defects (§16); the bold $\mathbf{d}_k$ is the centre-to-centre vector
  of the least-squares gradient (§13.6.4). The bold and hatted $\hat{\mathbf d}_n$ is the
  unit direction of the column of node $n$ (§11.3.5), where the bare $d_n$ is the
  distance from the neighbour's centre to a face.

- **F — F1 [view factor vs. fluxes vs. film factor vs. deformation].** Bare $F$
  is the radiative view factor; $F_f$, $F_{j,f}$, $F^E_f$ (face subscript) are
  face fluxes; $F_b(x)$ is the blowing models' film factor; $F_i$ or $\mathbf F_i$ (cell
  subscript, meshes of more dimensions) is the deformation gradient. The
  gradient of the mesh map at a face is $\mathbf G_f$ and its extension by the
  direction a section does not resolve $\mathbf G_3$ (§7.1.3), never $\mathbf F_f$; neither is
  the history unknown $G_i$ or the surface gradient $\mathbf G_s$ of a prescribed
  temperature.

- **Γ — G1 [thermal property ratio vs. sweep].** $\Gamma = k/c_p$ (with $\infty$ or $g$,
  free stream or leaving gas) belongs to the blowing models of §12.3.3; $\Gamma_i$
  with a cell subscript is the volume rate the node corrections sweep (§11.5.2).

- **g — G2 [geometric dimension vs. gravity vs. labels].** In the rows of a
  lateral-shrinkage law on a section of two dimensions (§10.6, §11.3.3) $g$ is the
  section's geometric dimension, 2 or 3; the gravitational acceleration $g$
  appears in comparison text only. As a subscript $g$ is the gas phase, in $c_g$
  the grain, and in $\mathbf B_g$ and $\sum_{a\in g}$ a group of material axes.

- **w — W1 [node velocity vs. weights].** $w$, $w_n$ is the mesh node velocity;
  $w_k$ (neighbour or quadrature-node subscript) is a weight of the
  least-squares gradient (§13.6.4) or of a quadrature rule (§16.5.3); $w_h$ (beam
  subscript, Chapter 8 only) is the share of a heater's flux carried by beam $h$.
  $W_n$ is a node's lumped volume (§11.3.5), $\varpi_i$ a cell's weight in the column
  closure's norm (B1). $w_{ij}$ with two subscripts (§15.9 alone) is an entry of the
  matrix $W$ of the stage solves.

- **R — R2 [gas constant vs. contact resistance vs. conductance ratio].** The gas
  constant is $R_g$. $R_c$ is the contact resistance $1/h_c$ of a face on an interface
  between regions (§7.1.2, §13.7.1). The ratio of a gas transport coefficient's
  conductances along and across the grain (§13.6.1) is the calligraphic $\mathcal R$,
  never $R_c$.

- **r — R1 [reaction rate vs. radius].** $r$, $r_i$, $r_r$ with a reaction
  subscript is the reaction rate (kinetics, energy); in the subscript list $r$
  names a reaction or, in §15, a state row. In the geometry of cylindrical and
  spherical lines and of meridian sections (§13.2, §11.5, §18) a bare $r$ or
  one with a face-node subscript ($r_1$, $r_2$) or a polar mesh's
  $r_{\text{in}}$, $r_{\text{out}}$ is the radius.

- **μ — M2 [viscosity vs. direction cosine].** $\mu$, $\mu_i$ is the gas viscosity;
  $\bar\mu$ (with the bar) and $\mu_h$ (beam subscript) are direction cosines of the
  radiation rows, in Chapter 8 only.
