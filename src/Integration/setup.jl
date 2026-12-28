# ============================================================================
# From a PyrolysisProblem to its definition, workspace and state
# ============================================================================

"""
	PreparedProblem

A `PyrolysisProblem` set up for integration: the problem, the
definition and workspace the residual reads, the
initial state, the relative tolerance and the absolute-tolerance vector, the
colored Jacobian, the initial temperatures and masses, and the
[`CellDeactivation`](@ref) state (`nothing` when cells are not deactivated).
"""
struct PreparedProblem{
    P,
    D<:ResidualDefinition,
    W<:ResidualWorkspace,
    J<:ColoredJacobianCache,
    X,
}
    problem::P
    def::D
    ws::W
    u0::Vector{Float64}
    reltol::Float64
    abstol::Vector{Float64}
    jacobian::J
    T0::Vector{Float64}
    m0::Matrix{Float64}
    deactivation::X
end

_energy_state(s::Symbol) =
    s === :temperature ? TemperatureState() :
    s === :enthalpy ? EnthalpyState() :
    throw(ArgumentError("energy_state must be :temperature or :enthalpy, got :$s"))

# The physics implemented on the problem's mesh. A problem that needs anything
# else is refused rather than solved without it.
function _require_supported(
    problem::PyrolysisProblem{<:Mesh{D}},
    use_ale::Bool,
    radiation_model,
    correction::Correction,
    deactivation::Bool;
    closure::Symbol,
    slip,
    history::Bool,
    deformation::Bool,
    moves::Bool,
) where {D}
    material = problem.material
    coordinates = problem.mesh.topology.coordinates
    if D == 1
        closure === :balance ||
            throw(ArgumentError("a line's mesh moves by its balance rows: give no closure"))
        for (name, given) in
            (:slip => !isempty(slip), :history => history, :deformation => deformation)
            given &&
                throw(ArgumentError("`$name` applies to meshes of two or three dimensions"))
        end
    else
        closure in (:column, :potential) ||
            throw(ArgumentError("closure must be :column or :potential, got :$closure"))
        line = (
            "in-depth radiation" => radiation_model !== SURFACE_ABSORPTION,
            "gas transport under a prescribed mesh velocity" =>
                use_ale && moves && correction isa PrescribedCorrection,
            "deactivation" => deactivation,
            "the equidistribution correction" =>
                !(correction isa Union{NoCorrection,PrescribedCorrection}),
        )
        for (what, needed) in line
            needed && throw(ArgumentError("$what is a line's: the mesh has $D dimensions"))
        end
        if use_ale && moves
            D == 2 || throw(
                ArgumentError(
                    "gas transport on a moving mesh needs a line or a mesh of two " *
                    "dimensions: the mesh has $D dimensions",
                ),
            )
            closure === :column || throw(
                ArgumentError(
                    "gas transport on a moving mesh is supported under the column " *
                    "closure alone (closure = :column, on a mesh that declares its " *
                    "columns)",
                ),
            )
        end
        _require_axis_free(problem.bc_set, problem.mesh.topology)
    end
    if problem.orientation !== nothing && use_ale
        correction isa PrescribedCorrection && throw(
            ArgumentError(
                "an orientation needs a mesh that moves with the solid: a prescribed " *
                "mesh velocity moves the mesh through a solid at rest, whose frame the " *
                "mesh's motion does not turn",
            ),
        )
        D == 2 || throw(
            ArgumentError(
                "an orientation on a moving mesh needs two dimensions: the frame at a " *
                "face is convected along the face's edge",
            ),
        )
        closure === :column || throw(
            ArgumentError(
                "an orientation on a moving mesh is supported under the column closure " *
                "alone (closure = :column, on a mesh that declares its columns)",
            ),
        )
    end
    if radiation_model !== SURFACE_ABSORPTION && !(coordinates isa Planar)
        # The radiation rows carry fluxes per unit face area and the cell
        # sources read the face areas, which agree only where the areas are equal.
        throw(ArgumentError("in-depth radiation needs planar coordinates"))
    end
    if use_ale
        # The strain rate holds each condensed bulk density constant: a density
        # law without the thermal dilation term would make a cell's volume
        # depend on its temperature history.
        for c in material.components
            (is_gas(c) || c.density isa ConstantProperty) && continue
            throw(
                ArgumentError(
                    "component :$(c.name) of material $(material.name) has a bulk " *
                    "density that is a law of temperature, which a moving mesh " *
                    "cannot use: the strain rate takes each solid's and liquid's " *
                    "bulk density as a constant, without the thermal dilation a " *
                    "density law implies. Give ρ as a number, or solve on a fixed mesh",
                ),
            )
        end
    end
    if material.lateral_shrinkage_law !== nothing
        use_ale || throw(
            ArgumentError(
                "material $(material.name) has a lateral_shrinkage_law, which needs a " *
                "moving mesh: solve with use_ale = true",
            ),
        )
        if D == 1
            coordinates isa Planar ||
                throw(ArgumentError("a lateral shrinkage law needs planar coordinates"))
        else
            _require_lateral(problem.mesh.topology, closure, correction)
        end
    end
    if correction isa PrescribedCorrection
        use_ale || throw(ArgumentError("a prescribed mesh velocity needs use_ale = true"))
        n_reactions(material) == 0 || throw(
            ArgumentError(
                "a prescribed mesh velocity moves the mesh over a solid at rest, so the " *
                "material must not react (it has $(n_reactions(material)) reactions)",
            ),
        )
        n_phase_changes(material) == 0 || throw(
            ArgumentError(
                "a prescribed mesh velocity moves the mesh over a solid at rest, so the " *
                "material must not change phase (it has " *
                "$(n_phase_changes(material)) phase changes)",
            ),
        )
        deactivation && throw(
            ArgumentError("cells are not deactivated under a prescribed mesh velocity"),
        )
    elseif !(correction isa NoCorrection)
        use_ale || throw(
            ArgumentError(
                "a correction moves the mesh relative to the solid, which needs " *
                "use_ale = true",
            ),
        )
    end
    if needs_lineage(material)
        name = first(r for r in material.reactions if r.order != 1).name
        correction isa NoCorrection || throw(
            ArgumentError(
                "reaction :$name has an order other than one, whose cells must keep " *
                "their material, which a correction moves between them: give no correction",
            ),
        )
    end
    return nothing
end

# How far a cell's initial condensed occupancy may depart from one, and a
# reaction's condensed products from its reactant's volume, before `setup`
# says so: below it lie densities rounded to four figures.
const OCCUPANCY_TOLERANCE = 1e-3

# The volume the condensed products of `rxn` hold per unit volume of its
# reactant, `Σ yⱼ ρ_A/ρⱼ`, at the densities at `T`; `Inf` for a gas reactant
# with a condensed product, one for a gas reactant without.
function _condensed_volume_ratio(material::Material, rxn, T)
    comps = material.components
    kept = sum(
        (
            last(p) / comps[first(p)].density(T) for
            p in rxn.products if !is_gas(comps[first(p)])
        );
        init = 0.0,
    )
    a = comps[rxn.reactant]
    return is_gas(a) ? (kept > 0 ? Inf : 1.0) : kept * a.density(T)
end

# Runs when some reaction of `material` changes the condensed volume by more
# than `OCCUPANCY_TOLERANCE` at the mean initial temperature, or the material
# has a phase change, whose vapour holds none of its liquid's volume. A moving mesh
# integrates that change from the initial volumes, so the condensed occupancy
# `Σ ξⱼ/ρⱼ` over the solids and liquids equals one later only if it does at the
# start: warn of the cells that start outside the tolerance of one, leaving out
# a gap, a cell with no condensed mass, unless `sources` add mass, which moves
# the occupancy whatever the start. A fixed mesh holds the skeleton rigid, so
# the change shows in the porosity alone: say so, once a session.
function _check_condensed_volume(
    material::Material{NC},
    T0,
    ξ0,
    use_ale::Bool,
    sources,
) where {NC}
    comps = material.components
    T = sum(T0) / length(T0)
    ratios = (
        map(rxn -> _condensed_volume_ratio(material, rxn, T), material.reactions)...,
        map(_ -> 0.0, material.phase_changes)...,
    )
    r = findfirst(ratio -> abs(ratio - 1) > OCCUPANCY_TOLERANCE, ratios)
    r === nothing && return nothing
    if use_ale
        _external_mass(sources) && return nothing
        filled = map(axes(ξ0, 2)) do i
            sum(
                (ξ0[j, i] / comps[j].density(T0[i]) for j = 1:NC if !is_gas(comps[j]));
                init = 0.0,
            )
        end
        off = findall(s -> s > 0 && abs(s - 1) > OCCUPANCY_TOLERANCE, filled)
        isempty(off) && return nothing
        lo, hi = round.(extrema(filled[off]); sigdigits = 4)
        spread = lo == hi ? "is $lo" : "runs from $lo to $hi"
        @warn "setup(): the condensed components do not fill $(length(off)) of " *
              "$(length(filled)) cells at the start, the first cell $(first(off)): " *
              "Σ ξⱼ/ρⱼ over the solids and liquids $spread there. A moving " *
              "mesh integrates the volume change from the initial volumes, so an " *
              "over-filled cell shrinks below the volume its solid holds and an " *
              "under-filled one keeps volume no component accounts for. Wood with " *
              "bound water at dry-basis moisture MC fills its cell at " *
              "ξ_wood = ρ/(1 + MC ρ/ρ_w)."
        return nothing
    end
    NR = n_reactions(material)
    step =
        r <= NR ? "reaction :$(material.reactions[r].name)" :
        "phase change :$(material.phase_changes[r-NR].name)"
    held =
        r > NR ? "turns its liquid into vapour, which holds none of the liquid's volume" :
        isinf(ratios[r]) ? "forms condensed mass from a gas" :
        "leaves condensed products holding $(round(ratios[r]; sigdigits = 3)) of its " *
        "reactant's volume"
    @info "setup(): $step of material " *
          "$(material.name) $held, but the mesh is fixed (use_ale = false): the " *
          "skeleton keeps its volume and the porosity takes up the difference. Solve " *
          "with use_ale = true to move the mesh with the solid." maxlog = 1
    return nothing
end

# Runs for a material with phase changes: warns, once per vapour and mass
# condition, of each open face whose reservoir (`AmbientGasBC`,
# `ConvectivePressureBC`) does not name the vapour at the start, `tspan[1]`,
# which makes that face a perfectly dry sink for it. A reservoir that names
# the vapour, at any mole fraction including zero, has stated its humidity.
function _check_vapour_reservoirs(problem)
    material = problem.material
    n_phase_changes(material) == 0 && return nothing
    t = first(problem.tspan)
    for (tag, bc) in pairs(problem.bc_set.mass)
        bc isa Union{AmbientGasBC,ConvectivePressureBC} || continue
        faces = mass_conditions_at(problem.mesh, problem.bc_set, tag, t)
        for pc in material.phase_changes
            vapour = material.components[pc.vapour].name
            all(b -> vapour in keys(_fractions(b.reservoir.mole_fractions, t)), faces) &&
                continue
            @warn "setup(): the reservoir of the :$tag mass condition does not name " *
                  ":$vapour, the vapour of phase change :$(pc.name), so the face is a " *
                  "perfectly dry sink for it. Give its mole fraction, RH p_sat(T∞)/P " *
                  "at a relative humidity RH, or zero for a dry ambient"
        end
    end
    return nothing
end

# How far a cell's initial vapour may lie from equilibrium with its liquid, as
# a fraction of the equilibrium concentration, before `setup` says so.
const EQUILIBRIUM_START_TOLERANCE = 1e-2

# Runs for a material with phase changes: warns, once, when the vapour of some
# cell holding the liquid starts farther than `EQUILIBRIUM_START_TOLERANCE` of
# the equilibrium concentration from it, giving the farthest cell. `T0` and
# `ξ0` are the initial temperatures and concentrations (`NC × n`).
function _check_phase_change_start(material::Material{NC}, T0, ξ0) where {NC}
    worst = (0.0, 0, 0, 0.0, 0.0)
    for (k, pc) in enumerate(material.phase_changes), i in axes(ξ0, 2)
        ξ0[pc.liquid, i] > 0 || continue
        ξ = ntuple(j -> ξ0[j, i], Val(NC))
        ξ_eq =
            Physics.equilibrium_vapour_concentration(material, ξ, T0[i]; phase_change = k)
        off = abs(ξ[pc.vapour] - ξ_eq)
        (off > EQUILIBRIUM_START_TOLERANCE * ξ_eq && off > worst[1] * ξ_eq) || continue
        worst = (off / ξ_eq, k, i, ξ[pc.vapour], ξ_eq)
    end
    _, k, i, ξ_v, ξ_eq = worst
    k == 0 && return nothing
    pc = material.phase_changes[k]
    vapour = material.components[pc.vapour].name
    @warn "setup(): the pore vapour :$vapour starts off equilibrium with the liquid " *
          "of phase change :$(pc.name), farthest in cell $i: " *
          "$(round(ξ_v; sigdigits = 4)) kg/m³ against " *
          "$(round(ξ_eq; sigdigits = 4)) kg/m³ in equilibrium. It relaxes in about " *
          "1/K = $(1 / pc.exchange_rate) s; equilibrium_vapour_concentration gives " *
          "the start in equilibrium"
    return nothing
end

# The mesh's topology with the nodes a solve moves: without `use_ale` every
# node pinned; with it the mesh's own pinned nodes, which must leave some
# free. `lagrangian` joins the mesh's Lagrangian nodes.
function _motion(
    topo::MeshTopology{D,C,FT,CT},
    use_ale::Bool,
    lagrangian::AbstractVector{<:Integer},
) where {D,C,FT,CT}
    nn = n_nodes(topo)
    use_ale &&
        is_fixed(topo) &&
        throw(ArgumentError("use_ale = true needs a mesh whose nodes are not all pinned"))
    lag = sort!(unique!(vcat(topo.lagrangian, Int.(lagrangian))))
    all(n -> 1 <= n <= nn, lag) ||
        throw(ArgumentError("lagrangian node ids must lie in 1:$nn"))
    return MeshTopology{D,C,FT,CT}(
        topo.coordinates,
        topo.faces,
        topo.cells,
        nn,
        topo.boundary_tags,
        use_ale ? topo.pinned : collect(1:nn),
        lag,
        topo.cross_section,
        topo.reference_length,
        topo.material_axis,
        topo.columns,
    )
end

# The interior nodes between two cells that start with different condensed
# components (`amounts`, `NC × n`, their initial masses or concentrations):
# the layer interfaces an equidistribution correction must not move across.
function _composition_interfaces(
    amounts::AbstractMatrix{Float64},
    material::Material{NC},
) where {NC}
    present(i) = [amounts[j, i] > 0 && !is_gas(material.components[j]) for j = 1:NC]
    return [nd for nd = 2:size(amounts, 2) if present(nd - 1) != present(nd)]
end

# Whether the solve's sources add mass to the cells.
_external_mass(::NoSources) = false
_external_mass(s::VolumetricSources) = s.mass !== nothing

"""
	lineage_references(graph, m0, condensed0, sources) -> references

The reference of every reaction of order other than one, from the rules of the
[`LineageGraph`](@ref) `graph` and the initial fields: `references[r]` holds the
per-cell reference [kg] `c_{r,i} M_{0,i}` of reaction `r` (empty for a first-order
reaction), zero where the cell holds none of the lineage. `m0` holds the initial
masses (`NC × n`) and `condensed0` the initial condensed mass `M_{0,i}` of each
cell.

With `Y_{v,i} = m_{v,i}/M_{0,i}`, exactly zero in a cell that starts empty, the
coefficient is `c_{r,i} = Σ_v Y_{v,i} Φ(v)` over the reactant's ancestors, `Φ` the
graph's reach, or under a `basis` `b` the value `b` on the cells holding some
ancestor. Throws an `ArgumentError` when the sources add mass (every condensed
node is then externally fed), when a cell holds a reactant that is also formed
there and the reaction has no `basis`, and when a positive coefficient is below
`1e-12` or a `basis` below `1e-6`, so that every positive reference is a normal
float and exact zero means absence.
"""
function lineage_references(
    graph::LineageGraph,
    m0::AbstractMatrix{Float64},
    condensed0::AbstractVector{Float64},
    sources,
)
    NC, n = size(m0)
    converted = findall(!=(1.0), graph.order)
    (_external_mass(sources) && !isempty(converted)) && throw(
        ArgumentError(
            "reaction :$(graph.names[first(converted)]) has an order other than one " *
            "in a solve whose sources add mass: its lineage has no initial inventory",
        ),
    )
    Y = zeros(NC, n)
    for i = 1:n
        condensed0[i] > 0 || continue
        for j = 1:NC
            graph.condensed[j] && (Y[j, i] = m0[j, i] / condensed0[i])
        end
    end
    references = [Float64[] for _ in graph.order]
    for r in converted
        a, b = graph.reactant[r], graph.basis[r]
        name = graph.names[r]
        !isnan(b) &&
            b < 1e-6 &&
            throw(
                ArgumentError(
                    "reaction :$name has basis = $b: a basis below 1e-6 is refused",
                ),
            )
        c = zeros(n)
        for i = 1:n
            if isnan(b)
                Φ = graph.reach[r]
                formed = sum(Y[v, i] * Φ[v] for v = 1:NC if v != a; init = 0.0)
                (Y[a, i] > 0 && formed > 0) && throw(
                    ArgumentError(
                        "reaction :$name: cell $i holds :$(graph.components[a]) and the " *
                        "ancestors it is formed from, so its reference is ambiguous: " *
                        "give `basis`",
                    ),
                )
                c[i] = Y[a, i] + formed
            else
                c[i] = any(v -> graph.ancestors[r][v] && Y[v, i] > 0, 1:NC) ? b : 0.0
            end
            0 < c[i] < 1e-12 && throw(
                ArgumentError(
                    "reaction :$name: the lineage fraction $(c[i]) of cell $i is below " *
                    "1e-12, too small to be a normalisation",
                ),
            )
        end
        references[r] = c .* condensed0
    end
    return references
end

# The reference of every reaction in every cell [kg], reactions × cells: zero
# for a first-order reaction and throughout an all-first-order material.
function _reaction_references(
    material::Material{NC,NR},
    m0,
    condensed0,
    sources,
) where {NC,NR}
    table = zeros(NR, size(m0, 2))
    needs_lineage(material) || return table
    references = lineage_references(lineage_graph(material), m0, condensed0, sources)
    for (r, reference) in enumerate(references)
        isempty(reference) || (table[r, :] = reference)
    end
    return table
end

# The fraction of its initial volume a cell may keep once fully converted and
# still be tested for deactivation. A cell that keeps more is a layer the
# front burns beneath: merged into its neighbour it would stop resolving that layer,
# and the reactant then taken in would burn at the temperature of the middle of it.
const VANISHING_VOLUME = 1e-2

# The fraction of its initial volume each cell keeps once its components are
# converted completely ([`retained_volumes`](@ref)), `m0` its initial masses
# (`NC × n`) and `T0` its initial temperatures. Zero in a cell with no condensed mass.
function _retained_volume(material::Material{NC}, m0, T0) where {NC}
    return map(axes(m0, 2)) do i
        v = retained_volumes(material, T0[i])
        kept, initial = 0.0, 0.0
        for j = 1:NC
            is_gas(material.components[j]) && continue
            kept += m0[j, i] * v[j]
            initial += m0[j, i] / material.components[j].density(T0[i])
        end
        initial > 0 ? kept / initial : 0.0
    end
end

# What the deactivation threshold of `material` reads: the component of each
# reaction with a condensed reactant, and each cell's reactive reference, the sum
# over those reactions of the reactant's initial mass for a first-order reaction
# and of the reaction's lineage reference at any other order, zero in a cell that
# keeps `VANISHING_VOLUME` or more of its volume, which is then never tested.
function _reactive_references(material::Material, references::Matrix{Float64}, m0, T0)
    reactants = Int[]
    reactive = zeros(size(m0, 2))
    for (r, reaction) in enumerate(material.reactions)
        a = reaction.reactant
        is_gas(material.components[a]) && continue
        push!(reactants, a)
        reactive .+= reaction.order == 1 ? view(m0, a, :) : view(references, r, :)
    end
    reactive[_retained_volume(material, m0, T0) .>= VANISHING_VOLUME] .= 0.0
    return reactants, reactive
end

# The pore volume each cell starts with per unit of its skeletal volume,
# `φ₀/(1 − φ₀)`: what its skeleton's own pores are, against which the gas a run
# holds beyond them is a gap ([`VOID_VOLUME`](@ref)). Zero for a cell with no
# skeleton. `volume` holds the cells' initial volumes.
function _pore_ratios(material::Material{NC}, m0, T0, volume) where {NC}
    return map(axes(m0, 2)) do i
        skeletal = skeletal_volume_fraction(ntuple(j -> m0[j, i], Val(NC)), T0[i], material)
        skeletal > 0 ? max(volume[i] - skeletal, 0.0) / skeletal : 0.0
    end
end

# The deactivation threshold of a solve that names none: below order one the
# rate dies only where the conversion onset acts, so a cell should leave once
# its conversion is a decade inside it.
_default_threshold(material::Material, deactivation::Bool) =
    deactivation && needs_lineage(material) ?
    material.depletion_limiter.conversion_threshold / 10 : 1e-2

# The correction of a solve that names none: the equidistribution correction
# where the mesh moves, cells are deactivated and deactivation at `threshold`
# can remove some cell ([`vanishes`](@ref)), so that a layer's cells thin
# together and leave in one event; no correction otherwise, and none at a
# reaction order other than one, whose cells keep their material. `ξ0` holds the
# cells' initial concentrations (`NC × n`).
function _installed_correction(
    material::Material{NC},
    ξ0::AbstractMatrix{Float64},
    use_ale::Bool,
    deactivation::Bool,
    threshold::Real,
) where {NC}
    (use_ale && deactivation && !needs_lineage(material)) || return NoCorrection()
    r = residues(material)
    condensed = ntuple(j -> !is_gas(material.components[j]), Val(NC))
    any(i -> vanishes(r, ξ0, i:i, condensed, threshold), axes(ξ0, 2)) ||
        return NoCorrection()
    return EquidistributionCorrection()
end

# An equidistribution correction needs every layer interface among the
# Lagrangian nodes, or it mixes the layers' compositions.
function _require_layers(::Correction, m0, material, lagrangian) end
function _require_layers(::EquidistributionCorrection, m0, material, lagrangian)
    loose = setdiff(_composition_interfaces(m0, material), lagrangian)
    isempty(loose) || throw(
        ArgumentError(
            "the cells beside node(s) $(loose) start with different condensed " *
            "components: give the layer interfaces as `lagrangian` nodes, so the " *
            "correction does not move the mesh across them",
        ),
    )
    return nothing
end

"""
	CORRECTION_BAND

The default near-threshold band `ε_band` of a solve whose bound
[`EquidistributionCorrection`](@ref) moves some layer, and of a solve on a
fixed mesh: cells beside a cell that crosses the threshold that hold less than
this fraction of their reference go with it, so a layer that the correction
carries to burnout together leaves in one invocation, and on a fixed mesh the
spent cells above a crossing leave with it instead of holding it in.
"""
const CORRECTION_BAND = 0.1

# Whether the bound correction of `closure` moves some layer: a gain already
# set, or layers whose times the solve estimates.
_moves(closure) =
    closure isa BalanceRowClosure &&
    closure.correction isa LayerCorrection &&
    (any(!iszero, closure.correction.gain) || estimates_layer_times(closure.correction))

# Pore state exists for every gas-bearing material, independently of mobility.
_gas_transport(problem::PyrolysisProblem) =
    has_gas(problem.material) ? problem.material.gas_transport : NoGasTransport()

function gas_can_move(problem::PyrolysisProblem)
    mat=problem.material
    has_gas(mat) || return false
    any(
        bc->!(bc isa ImpermeableBC) &&
            !(bc isa MassFluxBC && all(x->x isa Real && iszero(x), values(bc.fluxes))),
        values(problem.bc_set.mass),
    ) && return true
    return !closed_transport_channel(mat)
end

# Interior faces carry the names of the problem's interfaces only: a mesh
# tagged for interfaces the problem does not hold, as in a problem rebuilt from
# the fields of another without them, would lose their contact and seals.
function _check_interface_tags(problem)
    named = problem.interfaces === nothing ? () : keys(problem.interfaces)
    stray = setdiff(interior_tags(problem.mesh.topology), named)
    isempty(stray) || throw(
        ArgumentError(
            "the mesh tags interior faces :$(first(stray)), which is no interface of " *
            "the problem: a problem rebuilt from the fields of another passes " *
            "regions = problem.regions and interfaces = problem.interfaces",
        ),
    )
    return nothing
end

# The interfaces of `problem` that are not in perfect contact and open.
_material_interfaces(problem) =
    problem.interfaces === nothing ? () :
    Tuple(name for (name, c) in pairs(problem.interfaces) if !trivial_contact(c))

# The Lagrangian nodes of a solve: `lagrangian`, and under a correction the
# nodes of every interface with a finite contact conductance or a seal and of
# every face between cells that hold different components (`mask`), which
# must move with the solid so that no inventory crosses them relative to the
# mesh (refused when `given` lists the Lagrangian nodes without them). Such
# interfaces and masks are refused with deactivation and under a prescribed
# mesh velocity, which moves every node over the solid.
function _interface_lagrangian(problem, mask, correction, deactivation, lagrangian, given)
    names = _material_interfaces(problem)
    isempty(names) && mask === nothing && return lagrangian
    what =
        isempty(names) ? "the regions hold different components" :
        "the interface :$(first(names)) has a finite contact conductance or a seal"
    deactivation && throw(ArgumentError("$what, which deactivation does not support"))
    correction isa PrescribedCorrection && throw(
        ArgumentError("$what, which a prescribed mesh velocity would move over the solid"),
    )
    correction isa NoCorrection && return lagrangian
    topo = problem.mesh.topology
    nodes = Int[]
    for name in names, f in interior_faces(topo, name)
        append!(nodes, topo.faces[f].nodes)
    end
    if mask !== nothing
        for face in topo.faces
            o, nb = face.cells
            nb == 0 ||
                view(mask.held, :, o) == view(mask.held, :, nb) ||
                append!(nodes, face.nodes)
        end
    end
    sort!(unique!(nodes))
    if given
        missing = setdiff(nodes, lagrangian)
        isempty(missing) || throw(
            ArgumentError(
                "under a correction the nodes of the interfaces with a finite contact " *
                "conductance or a seal, and between regions that hold different " *
                "components, move with the solid: lagrangian lacks $missing",
            ),
        )
        return lagrangian
    end
    return sort!(unique!(vcat(lagrangian, nodes)))
end

# The contact resistance `1/h` of every face (zero off the interfaces of
# finite conductance `h`) and whether each face is closed to gas, sealed or
# beside a cell that holds no gas (`mask`); `nothing` for either where no
# face needs it.
function _interface_tables(problem, topo::MeshTopology{D}, mask) where {D}
    names = _material_interfaces(problem)
    gasfree = mask !== nothing && has_gas(problem.material) && !all(mask.gas)
    isempty(names) && !gasfree && return nothing, nothing
    isempty(names) ||
        D == 1 ||
        throw(
            ArgumentError(
                "an interface with a finite contact conductance or a seal is supported on a line only",
            ),
        )
    interfaces = problem.interfaces
    finite = any(name -> isfinite(interfaces[name].conductance), names)
    sealed = gasfree || any(name -> interfaces[name].gas === :sealed, names)
    R = finite ? zeros(n_faces(topo)) : nothing
    S = sealed ? fill(false, n_faces(topo)) : nothing
    for name in names, f in interior_faces(topo, name)
        c = interfaces[name]
        R === nothing || (R[f] = isfinite(c.conductance) ? 1 / c.conductance : 0.0)
        S === nothing || (S[f] = c.gas === :sealed)
    end
    if gasfree && S !== nothing
        for (f, face) in enumerate(topo.faces)
            o, nb = face.cells
            nb == 0 || (mask.gas[o] && mask.gas[nb]) || (S[f] = true)
        end
    end
    return R, S
end

# The boundary faces whose cell holds no gas (`mask`), which exchange none;
# `nothing` where every cell holds gas or the material has none.
function _closed_faces(topo, mask, material)
    (mask === nothing || !has_gas(material) || all(mask.gas)) && return nothing
    return [face.cells[2] == 0 && !mask.gas[face.cells[1]] for face in topo.faces]
end

# The kernels in assembler order: reactions, phase changes, gas transport
# (the interior faces; the thermal boundary writes the boundary faces' mass
# fluxes), in-depth radiation, conduction (whose cell gradients and
# conductivities along the material axes the thermal boundary reads), the
# thermal boundary, and under a correction the inventory fluxes relative to
# the mesh. `frames` holds the material's frames at the faces where its
# conductivity differs between its axes (`FaceFrames`; `ConvectedFrames` on a
# moving mesh), `nothing` otherwise (and on a line); `gas_frames` the frames
# the gas transport and the gas boundaries read their coefficients along the
# face normal with (in the same two forms), `nothing` where each cell has one
# set; `aligned` is whether every face of the fixed mesh is K-orthogonal
# (`_aligned`), which gives the conduction and the thermal boundary their
# two-point form; `moves` is whether gas moves, which builds the gas transport
# kernel.
function _kernels(
    problem,
    topo,
    g0,
    laws,
    gas::GasTransport,
    radiation_model,
    relative::Tuple,
    frames,
    gas_frames,
    aligned::Bool,
    moves::Bool,
    pressure_tolerance,
    references::Matrix{Float64},
    mask,
)
    material = problem.material
    contact, sealed = _interface_tables(problem, topo, mask)
    reactions =
        n_reactions(material) > 0 ? (ReactionKernel(material, references, mask),) : ()
    phase = n_phase_changes(material) > 0 ? (PhaseChangeKernel(material, mask),) : ()
    transport =
        !moves ? () :
        (
            GasTransportKernel(
                gas,
                topo,
                g0,
                problem.bc_set,
                material,
                laws;
                contact,
                sealed,
                frames = gas_frames,
            ),
        )
    radiation =
        radiation_model === RADIATIVE_TRANSFER ?
        (RadiativeTransferKernel(topo, g0, problem.bc_set, material),) : ()
    boundary = ThermalBoundaryKernel(
        topo,
        g0,
        problem.bc_set;
        radiation_model,
        laws = gas isa NoGasTransport ? nothing : laws,
        frames = aligned ? TwoPoint(frames) : frames,
        material,
        pressure_tolerance,
        closed = _closed_faces(topo, mask, material),
        gas_frames,
    )
    conduction = _conduction_form(
        with_frames(ConductionKernel(topo, g0; contact), frames),
        aligned,
        problem.bc_set,
        topo,
    )
    return (
        reactions...,
        phase...,
        transport...,
        radiation...,
        conduction,
        boundary,
        relative...,
    )
end

# The conduction kernel in the form the mesh takes: two-point where every face
# is K-orthogonal (`aligned`, a fixed mesh of more than one dimension), with the
# table of its symmetry faces otherwise. The form is chosen by the kernel's
# type, so that a line's kernel, which may hold contact resistances, never
# meets the two-point form.
_conduction_form(
    kernel::ConductionKernel{A,true,Nothing,Nothing},
    aligned::Bool,
    bc_set,
    topo,
) where {A} =
    aligned ? with_two_point(kernel) : with_mirror(kernel, _mirror_faces(bc_set, topo))
_conduction_form(kernel::ConductionKernel, aligned::Bool, bc_set, topo) =
    with_mirror(kernel, _mirror_faces(bc_set, topo))

# The largest K-orthogonality defect a problem with gas transport may have at
# its start [rad]: what the two-point flux drops on a face is at most the
# tangent of the defect times the flux a tangential gradient of the same size
# would drive along the normal, 1.7 % at one degree.
const GAS_ORTHOGONALITY_TOLERANCE = deg2rad(1.0)

# The K-orthogonality of the gas transport at the start: reported where it is
# above round-off, refused above the tolerance, with the angle and the face. The
# test is made once, on the mesh as built, whether or not it moves (`moving`): a
# moving mesh's refusal says what start carries gas.
_check_gas_orthogonality(::Nothing, boundary, ds, topo, moving::Bool) = nothing
_check_gas_orthogonality(
    ::GasTransportKernel,
    boundary,
    ds,
    ::MeshTopology{1},
    moving::Bool,
) = nothing
function _check_gas_orthogonality(
    kernel::GasTransportKernel,
    boundary,
    ds,
    topo::MeshTopology,
    moving::Bool,
)
    r = gas_orthogonality(kernel, ds, topo; exchanging = exchanging_faces(boundary, topo))
    r.largest <= GAS_ORTHOGONALITY_TOLERANCE || throw(
        ArgumentError(
            "the mesh is not aligned with the gas transport: at the face $(r.face) of " *
            ":$(topo.faces[r.face].tag) the flux direction K n lies " *
            "$(round(rad2deg(r.largest); sigdigits = 4))° off the line the two-point " *
            "flux is taken along (at most 1° is accepted; mean " *
            "$(round(rad2deg(r.mean); sigdigits = 4))° over $(r.faces) faces)" *
            (
                moving ?
                "; a moving mesh carries gas from a start that meets this, its rows " *
                "normal to its columns and the grain along either" : ""
            ),
        ),
    )
    r.largest > 1e-8 && @info "setup(): the gas transport is K-orthogonal to within " *
          "$(round(rad2deg(r.largest); sigdigits = 4))° (face $(r.face); mean " *
          "$(round(rad2deg(r.mean); sigdigits = 4))° over $(r.faces) faces)"
    return nothing
end

# A pooling film is the model of the flow over an apparatus's upward sample
# face: on a mesh of more than one dimension it applies on a tag whose faces
# all look along the mesh's last coordinate direction. The faces are read at the
# start alone, so the film is a fixed mesh's there: a face of a moving mesh
# turns with its nodes.
_check_pooling_faces(bc_set, ::MeshTopology{1}, g0) = nothing
function _check_pooling_faces(bc_set, topo::MeshTopology{D}, g0) where {D}
    for tag in boundary_tags(topo)
        Kernels._pooling_member(thermal_condition(bc_set, tag)) === nothing && continue
        is_fixed(topo) || throw(
            ArgumentError(
                "a pooling film on a moving mesh is a line's: the mesh has $D " *
                "dimensions, and the film of :$tag is the model of a face that keeps " *
                "looking along the last coordinate direction",
            ),
        )
        for f in boundary_faces(topo, tag)
            g0.face_normal[f][D] >= 1 - MIRROR_PRINCIPAL_TOLERANCE || throw(
                ArgumentError(
                    "the pooling film of :$tag is the model of an apparatus's upward " *
                    "sample face: on a mesh of $D dimensions it applies on a flat tag " *
                    "that looks along the last coordinate direction, and the face $f " *
                    "does not",
                ),
            )
        end
    end
    return nothing
end

# The boundary faces whose cells take the mirror datum in their gradient fits:
# the faces of the set's symmetry tags and the mesh's axis faces, flagged; none
# on a line (which fits no gradient: a symmetry tag there is an adiabatic,
# impermeable tag like any other) or where the mesh has no such face.
function _mirror_faces(bc_set, topo::MeshTopology{D}) where {D}
    D == 1 && return nothing
    faces = vcat(
        Int[f for tag in bc_set.symmetry for f in boundary_faces(topo, tag)],
        axis_faces(topo),
    )
    isempty(faces) && return nothing
    mirror = fill(false, n_faces(topo))
    mirror[faces] .= true
    return mirror
end

# How far the normal of a face that takes the mirror datum may be from a
# principal direction: of each group's projector, absolutely; of the tensor at
# the start, relative to `|K n|`. The same bound holds the azimuth of a
# meridian section principal.
const MIRROR_PRINCIPAL_TOLERANCE = 1e-8

# Every face of a symmetry tag or an axis (`mirror`, by face; `nothing` for
# none) has a normal that is a principal direction of its cell's conductivity
# tensor and, where gas moves, of its gas transport coefficients' tensors, so
# that the mirror image of the cell has the cell's own tensors, whichever form
# the conduction takes: such a plane is a symmetry of the problem only where it
# is one of the material. `frames` is the conduction's table of frames and
# `gas_frames` the gas transport's (each `nothing` where its laws are one per
# cell: every direction is principal); `T0` and `ξ0` are the initial
# temperatures and concentrations.
function _check_mirror_principal(frames, gas_frames, mirror, topo, g0, T0, ξ0)
    mirror === nothing && return nothing
    _check_mirror_conduction(frames, mirror, topo, g0, T0, ξ0)
    if gas_frames !== nothing
        groups = transport_groups(gas_frames.axes)
        for f in eachindex(mirror)
            mirror[f] || continue
            _check_mirror_face(
                gas_frames,
                groups,
                f,
                topo,
                g0,
                " for the gas transport coefficients",
            )
        end
    end
    return nothing
end

# The normal of face `f` is a principal direction of each group of axes in
# `groups`: of the in-plane block `B = Σ_a p_a p_aᵀ` of the group's projector,
# whatever the state. `what` ends the refusal's message.
function _check_mirror_face(frames::FaceFrames, groups, f, topo, g0, what)
    P = frames.frame[f]
    n = g0.face_normal[f]
    for g in groups
        v = sum(P[:, a] * dot(P[:, a], n) for a in g)
        norm(v - dot(n, v) * n) <= MIRROR_PRINCIPAL_TOLERANCE || throw(
            ArgumentError(
                "the face $f of :$(topo.faces[f].tag) takes the mirror datum, but its " *
                "normal is not a principal direction of the material's frame there$what",
            ),
        )
    end
    return nothing
end

# Under the material's frames the tensor at a face that takes the mirror datum
# changes with the state, so the face normal is a principal direction of each
# group of axes that share a conductivity law. And at the start, with the
# conductivities of the face's cell at the initial temperature and
# concentrations, the flux through the face is along its normal:
# `K n = P (k ⊙ (Pᵀ n))` has no tangential part beyond the tolerance of `|K n|`.
_check_mirror_conduction(::Nothing, mirror, topo, g0, T0, ξ0) = nothing
function _check_mirror_conduction(frames::FaceFrames, mirror, topo, g0, T0, ξ0)
    groups = conductivity_groups(frames.axes)
    for f in eachindex(mirror)
        mirror[f] || continue
        _check_mirror_face(frames, groups, f, topo, g0, "")
        P = frames.frame[f]
        n = g0.face_normal[f]
        i = topo.faces[f].cells[1]
        k = axis_conductivities(
            frames,
            _cell_concentrations(ξ0, i, first(frames.axes)),
            T0[i],
        )
        Kn = P * (k .* (P' * n))
        off = norm(Kn - dot(n, Kn) * n)
        off <= MIRROR_PRINCIPAL_TOLERANCE * norm(Kn) || throw(
            ArgumentError(
                "the face $f of :$(topo.faces[f].tag) takes the mirror datum, but at the " *
                "start the material's conductivities turn the flux through it off its " *
                "normal: the tangential part is $(off / norm(Kn)) of the flux, above " *
                "$MIRROR_PRINCIPAL_TOLERANCE",
            ),
        )
    end
    return nothing
end

# The material axes whose coefficients enter a flux: with a table of frames,
# each axis that has a part in the mesh's directions at some face (an axis
# normal to the plane everywhere carries a weight of zero at every face, and
# its coefficients enter no flux); without one, all three.
_flux_axes(::Nothing) = (1, 2, 3)
_flux_axes(frames::FaceFrames) =
    Tuple(a for a = 1:3 if any(P -> norm(P[:, a]) > ALIGNED_TOLERANCE, frames.frame))
# Convected frames keep an axis normal to the section normal to it at every
# state (the map is the section's own beside the stretch of the depth or the
# hoop): the axes of the reference frames.
_flux_axes(frames::ConvectedFrames{D}) where {D} = Tuple(
    a for a = 1:3 if any(Q -> norm(Q[SOneTo(D), a]) > ALIGNED_TOLERANCE, frames.reference)
)

# The transport-support check on a mesh of more than one dimension under an
# orientation, on the material as the kernels mix it: with a table of frames,
# along each material axis whose coefficients enter a flux (`_flux_axes`), the
# message naming the axis; without one (every law the same along the three
# axes) on `material`.
_validate_transport_support_axes(::Nothing, material, ξ0; kw...) =
    validate_transport_support(material, ξ0; kw...)
function _validate_transport_support_axes(frames::FaceFrames, material, ξ0; kw...)
    for a in _flux_axes(frames)
        try
            validate_transport_support(frames.axes[a], ξ0; kw...)
        catch e
            e isa ArgumentError || rethrow()
            throw(ArgumentError(string(e.msg, " (along material axis ", a, ")")))
        end
    end
    return nothing
end

# A gas-bearing cell starts inside its transport domain along each material
# axis whose coefficients enter a flux under the gas transport's frames
# (`_flux_axes`) and whose transport-matrix membership differs from the
# set-up material's (`domain_materials`), as the problem's validation holds it
# along the set-up material; `held` the components each cell holds
# (`nothing`: every one).
function _check_domain_axes(given::Material, material::Material, ξ0, T0, held, frames)
    has_gas(material) || return nothing
    gas = findfirst(is_gas, material.components)
    members(m) = map(participates_in_transport, m.components)
    for a in _flux_axes(frames)
        along = along_axis(given, a)
        members(along) == members(material) && continue
        for i in axes(ξ0, 2)
            held === nothing || held[gas, i] || continue
            domain = transport_domain(_cell_concentrations(ξ0, i, material), T0[i], along)
            domain.admissible || throw(
                ArgumentError(
                    "cell $i: $(domain.outcome) along material axis $a, matrix occupancy " *
                    "$(domain.q), skeletal occupancy $(domain.skeletal); supply " *
                    "applicable endpoint data or stay in the declared matrix domain",
                ),
            )
        end
    end
    return nothing
end

# The concentrations of cell `i` in `ξ` (`NC × n`), as a tuple.
_cell_concentrations(ξ, i, ::Material{NC}) where {NC} = ntuple(j -> ξ[j, i], Val(NC))

# The tags of the axis faces take no declaration: no condition (their faces
# have no area) and no symmetry (the axis is a symmetry line already).
function _require_axis_free(bc_set, topo)
    for tag in unique(topo.faces[f].tag for f in axis_faces(topo))
        (haskey(bc_set.thermal, tag) || haskey(bc_set.mass, tag)) && throw(
            ArgumentError(
                "the axis :$tag takes no boundary condition: its faces have no area",
            ),
        )
        tag in bc_set.symmetry && throw(
            ArgumentError(
                "the axis :$tag is a symmetry line of the mesh: it is not declared one",
            ),
        )
    end
    return nothing
end

# A lateral shrinkage law on a mesh of more than one dimension: a mesh of
# quadrilaterals under the column closure, its columns along a coordinate axis, on a
# meridian section along the axis of revolution.
function _require_lateral(topo::MeshTopology{D}, closure::Symbol, correction) where {D}
    law = "a lateral shrinkage law"
    D == 2 || throw(ArgumentError("$law moves a mesh of quadrilaterals, not of hexahedra"))
    correction isa PrescribedCorrection &&
        throw(ArgumentError("$law takes no prescribed mesh velocity"))
    closure === :column || throw(
        ArgumentError(
            "$law needs the column closure (closure = :column): under :$closure the " *
            "lateral velocities are the norm's, not the law's",
        ),
    )
    topo.columns isa Integer || throw(
        ArgumentError(
            "$law needs columns along a coordinate axis; the mesh declares " *
            (topo.columns === nothing ? "none" : "them node by node"),
        ),
    )
    topo isa MeridianTopology &&
        topo.columns == 1 &&
        throw(
            ArgumentError(
                "$law on a meridian section needs its columns along the axis: along the " *
                "radius the lateral direction is the axis of revolution",
            ),
        )
    return nothing
end

# The lateral law of a mesh of quadrilaterals under the column closure: its axis the
# coordinate axis the columns do not run along. A meridian section shrinks towards
# its axis of revolution, whether or not the mesh reaches it. A planar section
# shrinks towards the one plane across the lateral axis that holds it, a symmetry
# plane (`held`) or a slip wall, else towards the middle of its lateral extent at the
# start. Between two such planes the section cannot shrink, and a tag held across
# the axis whose nodes do not share one coordinate of it is no plane: the law would
# move its nodes along the axis the tag holds.
function _lateral_stretch(
    law::LateralShrinkage,
    topo::MeshTopology{D},
    positions,
    slip,
    held,
) where {D}
    axis = only(k for k = 1:D if k != topo.columns)
    lo, hi = extrema(p -> p[axis], positions)
    at(x, y) = abs(x - y) <= 1e-12 * (hi - lo)
    planes = Tuple{Symbol,Float64}[]
    for holds in (slip, held), (tag, k) in holds
        k isa Integer || throw(
            ArgumentError(
                "a lateral shrinkage law needs every wall and symmetry plane normal to a " *
                "coordinate axis; :$tag is not",
            ),
        )
        k == axis || continue
        faces = boundary_faces(topo, tag)
        x = positions[first(topo.faces[first(faces)].nodes)][axis]
        all(f -> all(nd -> at(positions[nd][axis], x), topo.faces[f].nodes), faces) ||
            throw(
                ArgumentError(
                    "a lateral shrinkage law needs every wall and symmetry plane across " *
                    "axis $axis to lie in one plane of it; the nodes of :$tag do not",
                ),
            )
        push!(planes, (tag, x))
    end
    if topo isa MeridianTopology
        for (tag, x) in planes
            at(x, 0.0) || throw(
                ArgumentError(
                    "a lateral shrinkage law shrinks a meridian section towards its " *
                    "axis of revolution; :$tag holds it at the radius $x",
                ),
            )
        end
        return LateralStretch(law, axis, 0.0, (3 - geometric_dimension(topo)) / 2)
    end
    for (tag, x) in planes, (other, y) in planes
        at(x, y) || throw(
            ArgumentError(
                "a lateral shrinkage law shrinks the section towards one plane across " *
                "axis $axis; :$tag and :$other hold it at two",
            ),
        )
    end
    origin = isempty(planes) ? (lo + hi) / 2 : planes[1][2]
    return LateralStretch(law, axis, origin, (3 - geometric_dimension(topo)) / 2)
end

# The axis of a meridian section as a held direction, `tag => 1`: the radial
# position of a node on the axis does not change. None on every other mesh.
function _axis_hold(topo)
    faces = axis_faces(topo)
    return isempty(faces) ? Pair{Symbol,Int}[] : [topo.faces[first(faces)].tag => 1]
end

# The relative-flux kernel of `topo`: on a mesh of quadrilaterals with a
# revolved direction its face areas floored in the relative velocity,
# elsewhere `kernel` itself (a line's areas are its coordinate system's, which
# its own kernel reads).
_floored_areas(kernel, ::MeshTopology{1}, g0) = kernel
_floored_areas(kernel, topo::MeshTopology{D}, g0) where {D} =
    geometric_dimension(topo) > D ? with_area_floors(kernel, g0) : kernel

# The direction each symmetry tag of a moving mesh is normal to, whose velocity
# component the tag's nodes hold at zero, so the plane stays in place: the
# coordinate axis `k` (`tag => k`) where every face of the tag has
# `|n_k| ≥ 1 − 10⁻¹²` at the reference positions, else the unit normal its faces
# share to the same bound; a tag whose faces share none is refused. None on a
# line.
function _symmetry_normals(bc_set, topo::MeshTopology{D}, g0) where {D}
    held = Pair{Symbol,Union{Int,SVector{D,Float64}}}[]
    D == 1 && return held
    for tag in bc_set.symmetry
        normal = _plane_normal(topo, g0, tag)
        normal === nothing && throw(
            ArgumentError(
                "the symmetry tag :$tag is not a plane: a symmetry face of a moving " *
                "mesh must be",
            ),
        )
        push!(held, tag => normal)
    end
    return held
end

# The normal the faces of boundary tag `tag` share at the reference geometry `g0`: the
# coordinate axis `k` where every face has `|n_k| ≥ 1 − 10⁻¹²`, else the unit normal of
# its first face where every face's lies along it to the same bound; `nothing` where
# the faces share none.
function _plane_normal(topo::MeshTopology{D}, g0, tag) where {D}
    normals = [g0.face_normal[f] for f in boundary_faces(topo, tag)]
    k = findfirst(k -> all(n -> abs(n[k]) >= 1 - 1e-12, normals), 1:D)
    k === nothing || return k
    plane = first(normals)
    return all(n -> abs(dot(n, plane)) >= 1 - 1e-12, normals) ? plane : nothing
end

# The holds of `slip` as the closure takes them: `tag => k` as given, and
# `tag => :normal` the normal the tag's faces share (`_plane_normal`: the component
# `k` where that normal is the coordinate axis `k`, so that a wall normal to an axis is
# held alike however it is written), refused by name where they share none. A vector
# is no hold: the faces' own normal is the one direction a plane wall holds.
_slip_holds(slip, topo::MeshTopology, g0) =
    map(((tag, held),) -> tag => _slip_hold(tag, held, topo, g0), slip)
_slip_hold(tag, held::Integer, topo::MeshTopology, g0) = held
_slip_hold(tag, held, topo::MeshTopology, g0) = throw(
    ArgumentError(
        "the slip wall :$tag holds `$(repr(held))`: a slip wall holds a component `k` " *
        "or `:normal`, the normal every face of the tag shares, and no vector written out",
    ),
)
function _slip_hold(tag, held::Symbol, topo::MeshTopology, g0)
    held === :normal || throw(
        ArgumentError(
            "the slip wall :$tag holds `$(repr(held))`: a slip wall holds a component " *
            "`k` or `:normal`",
        ),
    )
    normal = _plane_normal(topo, g0, tag)
    normal === nothing && throw(
        ArgumentError(
            "the slip wall :$tag is not a plane: `:$tag => :normal` holds the normal every " *
            "face of the tag shares",
        ),
    )
    return normal
end

# The closure a solve that names none gets: a line's balance rows; on a mesh of two
# dimensions that declares its columns the column closure; the potential closure on
# every other mesh.
_default_closure(::MeshTopology{1}) = :balance
_default_closure(topo::MeshTopology{2}) = topo.columns === nothing ? :potential : :column
_default_closure(::MeshTopology) = :potential

# `closure` and `slip` say how a closure moves a mesh's nodes: on a fixed mesh and
# under a prescribed mesh velocity no closure does, and naming one is refused.
function _require_moving_closure(use_ale::Bool, correction, closure, slip)
    mesh =
        !use_ale ? "on a fixed mesh (use_ale = false)" :
        correction isa PrescribedCorrection ?
        "under a prescribed mesh velocity, which gives every node's velocity" : nothing
    mesh === nothing && return nothing
    for (name, given) in (:closure => closure !== nothing, :slip => !isempty(slip))
        given && throw(ArgumentError("`$name` moves no node $mesh: remove it"))
    end
    return nothing
end

# The weight of each cell in the column closure's norm: on a mesh with a revolved
# direction whose columns are declared as the axis of revolution, the inverse square
# of the mean radius of the cell's nodes over the section's outer radius, so that the
# freedom of a level of cells does not grow towards the axis; none elsewhere, where the
# cells of a level count alike. The radius is the first coordinate and the axis the
# last. The outer radius makes the weight a number of the order of one at the outer
# surface: the multipliers keep the units, and there the size, their tolerance is
# stated in.
function _cell_weights(topo::MeshTopology{D}, positions) where {D}
    geometric_dimension(topo) > D && topo.columns === D || return nothing
    r = [
        sum(nd -> positions[nd][1], cell.nodes) / length(cell.nodes) for cell in topo.cells
    ]
    return (maximum(first, positions) ./ r) .^ 2
end

# The column closure needs one node at rest on every line of nodes along the columns,
# at one of its ends: with none the line floats, and one held inside it, or both its
# ends, take the freedom the cells' balances leave their level. A refusal names the
# line and, where it holds too much, the tags that do.
function _require_held_lines(cl::PotentialClosure, topo::MeshTopology, positions)
    rest = nodes_at_rest(cl, topo)
    (; lines, tags) = node_lines(topo, positions; at_rest = rest)
    for (line, ends) in zip(lines, tags)
        count(nd -> rest[nd], line) == 1 && rest[line[1]] && continue
        name = _line_name(line, ends)
        any(nd -> rest[nd], line) || throw(
            ArgumentError(
                "$name has no node at rest: under the column closure one end of every " *
                "line is held, by a pinned tag, a symmetry plane or the axis",
            ),
        )
        beyond = [nd for nd in line[2:end] if rest[nd]]
        holding = sort!(
            unique(
                topo.faces[f].tag for fs in values(topo.boundary_tags) for
                f in fs if any(in(beyond), topo.faces[f].nodes) &&
                    all(nd -> rest[nd], topo.faces[f].nodes)
            ),
        )
        throw(
            ArgumentError(
                "$name has $(count(nd -> rest[nd], line)) nodes at rest" *
                (isempty(holding) ? "" : ", held by $(join(repr.(holding), ", "))") *
                ": under the column closure every line has one, at one of its ends",
            ),
        )
    end
    return nothing
end

# A line of nodes along a mesh's columns, by its two ends and their boundary tags.
_line_name(line, ends) =
    "the line of nodes from node $(line[1]) ($(repr(ends[1]))) to node $(line[end]) " *
    "($(repr(ends[2])))"

# The (node, component) pairs the symmetry tags and the axis `held` hold at
# zero under a prescribed mesh velocity, which holds coordinate components
# alone. None on a line.
function _held_by_node(held, topo::MeshTopology)
    bound = Tuple{Int,Int}[]
    for (tag, k) in held
        k isa Int || throw(
            ArgumentError(
                "the symmetry tag :$tag is not normal to a coordinate axis: under a " *
                "prescribed mesh velocity a symmetry face must be",
            ),
        )
        nodes = unique(nd for f in boundary_faces(topo, tag) for nd in topo.faces[f].nodes)
        append!(bound, ((nd, k) for nd in nodes))
    end
    return unique!(sort!(bound))
end

# The radiation rows per face of a radiation model.
_radiation_rows(model::RadiationModel, bc_set, topo) =
    model === RADIATIVE_TRANSFER ? radiative_transfer_rows(bc_set, topo) : 0

# Cells leave a line from its last slots, at its last face, and the transfer
# column takes every cell past its first live one as live: under deactivation
# the radiation must enter there.
function _check_transfer_entry(kernels::Tuple, topo, deactivation::Bool)
    kernel = find_kernel(RadiativeTransferKernel, kernels)
    (kernel === nothing || !deactivation) && return nothing
    f = entry_face(kernel)
    f == n_faces(topo) || throw(
        ArgumentError(
            "with deactivation the radiation must enter the line at its last face, " *
            "where cells leave it; it enters at :$(topo.faces[f].tag), the face at " *
            "the first node",
        ),
    )
    return nothing
end

# The scale of the radiation rows' tolerances [W/m²], at least 1: under
# radiative transfer the larger of the largest radiation arriving at either
# face over the solve window (diffuse members, the surroundings' F σ T∞⁴ and
# the beams), sampled at 101 times at the faces' initial centres, and the
# emissive power of the hottest initial cell. The window is read whole, so a
# later end can raise the scale.
function _transfer_scale(kernels::Tuple, ds, g0, tspan)
    kernel = find_kernel(RadiativeTransferKernel, kernels)
    kernel === nothing && return 1.0
    times = range(Float64(tspan[1]), Float64(tspan[2]); length = 101)
    back = kernel.down[last(kernel.order)]
    conditions =
        kernel.back isa OpenBack ?
        ((kernel.entry, entry_face(kernel)), (kernel.back.condition, back)) :
        ((kernel.entry, entry_face(kernel)),)
    arriving = 0.0
    for t in times, (bc, f) in conditions
        bound = bind_face(bc, g0.face_center[f][1], t)
        arriving = max(arriving, abs(arriving_radiation(bound, t)))
    end
    return max(1.0, arriving, STEFAN_BOLTZMANN * maximum(ds.T)^4)
end

# The area and its lateral rate under a variable cross section: one kernel
# pass for the history rates, the lateral rows from the column sums, then a
# second pass at them. `du` and the workspace hold the last pass.
function _consistent_lateral!(du, u, def::ResidualDefinition, ws::ResidualWorkspace, t)
    layout = def.layout
    residual!(du, u, def, t, ws)
    ΣG, ΣM, ΣĠ, ΣṀ = 0.0, 0.0, 0.0, 0.0
    for i = 1:n_cells(layout)
        kG, kM = history_index(layout, i, 1), history_index(layout, i, 2)
        ΣG += u[kG]
        ΣM += u[kM]
        ΣĠ += du[kG]
        ΣṀ += du[kM]
    end
    A, θ_A = consistent_lateral(def.closure.lateral, ΣG, ΣM, ΣĠ, ΣṀ)
    u[area_index(layout)] = A
    u[lateral_rate_index(layout)] = θ_A
    residual!(du, u, def, t, ws)
    return du
end

# The algebraic unknowns of `u` that satisfy their rows at time `t`, given its
# differential unknowns, in the order the rows read each other: under a
# variable cross section its rows first, twice, since the radiation rows'
# optical depths and the history rates the lateral rate reads both read the
# concentrations at the area; then the radiation rows; then one kernel pass
# for the strain rates and the closure's unknowns. Returns `nothing`, or the
# residual and scale of a closure row left above round-off.
function _consistent_algebraic!(u, def::ResidualDefinition, ws::ResidualWorkspace, t)
    cl = def.closure
    du = similar(u)
    if has_chi(def.layout)
        _consistent_lateral!(du, u, def, ws, t)
        _consistent_lateral!(du, u, def, ws, t)
    end
    _consistent_radiation!(u, def, ws, t)
    cl === nothing && return nothing
    residual!(du, u, def, t, ws)
    return _consistent_unknowns!(u, du, cl, def, ws, t)
end

# The node velocities by the balance rows' sweep, or as prescribed.
function _consistent_unknowns!(u, du, cl::BalanceRowClosure, def, ws, t)
    layout = def.layout
    ds, c = ws.derived, ws.contributions
    D = dimension(layout)
    w = consistent_velocities!(copy(ds.w), cl, c, ds, def.setup.topology, t)
    for nd = 1:n_nodes(layout), k = 1:D
        u[velocity_index(layout, nd, k)] = w[D*(nd-1)+k]
    end
    residual!(du, u, def, t, ws)
    return _left_velocity(du, layout, ds, c, w)
end

# The first velocity row left above round-off at the consistent velocities, and
# its scale: on a line the terms of its balance; on a mesh of more dimensions,
# whose node velocities are prescribed, the largest terms over the mesh.
function _left_velocity(
    du,
    layout::StateLayout{NC,E,Mov,Rad,Chi,1},
    ds,
    c,
    w,
) where {NC,E,Mov,Rad,Chi}
    g = ds.geometry
    for nd = 1:n_nodes(layout)
        r = abs(du[velocity_index(layout, nd)])
        scale =
            sum(abs, c.θ .* ds.V_eval) +
            sum(abs, g.face_area .* w) +
            sum(abs, g.face_area .* ds.c) +
            abs(w[nd])
        r <= 1e-10 * scale || return (r, scale)
    end
    return nothing
end

function _left_velocity(du, layout::StateLayout, ds, c, w)
    D = dimension(layout)
    base = sum(abs, c.θ .* ds.V_eval) + sum(ds.geometry.face_area) * maximum(abs, w)
    for nd = 1:n_nodes(layout), k = 1:D
        r = abs(du[velocity_index(layout, nd, k)])
        scale = base + abs(w[D*(nd-1)+k])
        r <= 1e-10 * scale || return (r, scale)
    end
    return nothing
end

# The multipliers by one symmetric positive-definite solve.
function _consistent_unknowns!(u, du, cl::PotentialClosure, def, ws, t)
    layout = def.layout
    ds, c = ws.derived, ws.contributions
    φ = consistent_multipliers(cl, c, ds, def.setup.topology)
    for i = 1:n_cells(layout)
        u[multiplier_index(layout, i)] = φ[i]
    end
    residual!(du, u, def, t, ws)
    scale = sum(abs, c.θ .* ds.V_eval) + sum(ds.geometry.face_area) * maximum(abs, ds.w)
    for i = 1:n_cells(layout)
        r = abs(du[multiplier_index(layout, i)])
        r <= 1e-10 * scale || return (r, scale)
    end
    return nothing
end

"""
	consistent_state!(u, def, ws, t) -> u

Overwrite the algebraic unknowns of `u` with the values that satisfy their
rows at time `t`, given its differential unknowns: under a variable cross
section the area and its lateral rate first, since the radiation rows'
optical depths and the history rates read the concentrations at the area;
then the face fluxes of radiative transfer; then the node velocities or the
cells' multipliers by the mesh closure. The
integrator starts from such a state; a closure row left above round-off is
an error.
"""
function consistent_state!(
    u::AbstractVector,
    def::ResidualDefinition,
    ws::ResidualWorkspace,
    t,
)
    left = _consistent_algebraic!(u, def, ws, t)
    left === nothing || error(
        "the closure's consistent unknowns leave a row at $(left[1]) (scale $(left[2]))",
    )
    return u
end

# The face fluxes of `u` that satisfy the radiative transfer rows at time `t`.
function _consistent_radiation!(u, def::ResidualDefinition, ws::ResidualWorkspace, t)
    layout = def.layout
    kernel = find_kernel(RadiativeTransferKernel, def.kernels)
    kernel === nothing && return u
    ds = ws.derived
    derive!(ds, u, layout, def.setup)
    consistent_radiation!(ds.q, kernel, ds, def.setup.topology, t)
    for f in axes(ds.q, 2), k in axes(ds.q, 1)
        u[radiation_index(layout, f, k)] = ds.q[k, f]
    end
    return u
end

# The array of the slots' initial cells: the one a bound correction reads.
_slot_origin(cl::BalanceRowClosure{<:LayerCorrection}, n) = cl.correction.origin
_slot_origin(cl, n) = collect(1:n)

_register_kernel!(t::SlotTables, kernel) = t
_register_kernel!(t::SlotTables, k::ReactionKernel) = register_lineage!(t, k.reference)
_register_kernel!(
    t::SlotTables,
    k::Union{ConductionKernel,GasTransportKernel,ThermalBoundaryKernel},
) = register_tables!(t, :face, k.d_floor)
_register_kernel!(t::SlotTables, k::RadiativeTransferKernel) =
    register_tables!(t, :matrix, k.d_floor)
function _register_kernel!(t::SlotTables, k::RelativeFluxKernel)
    register_tables!(t, :matrix, k.ε)
    register_tables!(t, :cell, k.η, k.mass_scale)
    return register_tables!(t, :sides, k.d_floor)
end

_register_closure!(t::SlotTables, closure) = t
function _register_closure!(t::SlotTables, cl::BalanceRowClosure{<:LayerCorrection})
    corr = cl.correction
    push!(t.gains, () -> slot_gains!(corr))
    return t
end

# Every table of the solve that is read by slot. The caloric extension reads
# the mass scale and capacity floor of `reference`, the same arrays.
function _register_tables!(
    t::SlotTables,
    cells::CellDeactivation,
    reference::CellReference,
    def::ResidualDefinition,
    tol::Vector{Float64};
    scale::Float64,
    time_scale::Float64,
)
    register_tables!(
        t,
        :cell,
        reference.volume,
        reference.solid_mass,
        reference.mass_scale,
        reference.volume_floor,
        reference.capacity_floor,
        reference.thickness,
        cells.reference,
    )
    isempty(cells.reactive) || register_tables!(t, :cell, cells.reactive)
    register_tables!(t, :cell, cells.pore_ratio)
    register_tables!(t, :node, reference.positions)
    register_rows!(t, tol, reference.thickness; scale, time_scale)
    foreach(k -> _register_kernel!(t, k), def.kernels)
    return _register_closure!(t, def.closure)
end

"""
	setup(problem; energy_state = :temperature, reltol = 1e-6, abstol = 1e-8,
	      threshold = nothing, pressure_tolerance = 1.0, use_ale = false,
	      radiation_model = SURFACE_ABSORPTION, correction = nothing, lagrangian = nothing,
	      deactivation = false, band = nothing, closure = nothing, slip = (),
	      history = false, deformation = false, time_scale = problem.dt_initial,
	      sources = NoSources()) -> PreparedProblem

Set up `problem`, whose mesh is a `Mesh{D}` ([`uniform_mesh`](@ref)
and its siblings on a line, [`box_mesh`](@ref) and [`cell_mesh`](@ref) in two
and three dimensions): the initial inventories
`mᵢⱼ = ξⱼ(xᵢ) Vᵢ` and the energy state from `T(xᵢ)` at the cell centres `xᵢ`
([`initial_fields`](@ref)), the gas transport the material and the mass
conditions need, the kernels, the radiation rows consistent with the rest of
the state, the tolerance vector and the colored Jacobian. The coordinate system and the cross-section measure are the mesh's;
the thermal and mass conditions are keyed by its boundary tags. A material with
properties per material axis ([`PerAxis`](@ref)) is set up along the axis its
line declares ([`along_axis`](@ref)), and on a mesh of two or three dimensions
under the problem's `orientation`, evaluated at every face centre: there each
cell's conductivity is mixed along each material axis and the flux through a
face is formed in the frame at that face. On a fixed mesh of two or three
dimensions whose every face that carries heat or gas is K-orthogonal whatever
the state (for each group of material axes that share their conductivity or,
where gas moves, their transport laws, the in-plane block of the group's
projector applied to the face normal lies along the line between the two cell
centres, or the cell centre and the face centre of a boundary face; adiabatic
impermeable faces and faces of no area are not read), the conduction takes its
two-point form ([`Kernels.TwoPoint`](@ref)): no cell fits a temperature
gradient, no face carries a cross part, and the Jacobian's cell rows reach the
face neighbours alone. The prepared problem keeps `problem`.

`radiation_model` is `SURFACE_ABSORPTION` (the incident flux enters the surface
balance at the exposed cell's absorptivity, or the condition's own) or
`RADIATIVE_TRANSFER` (every cell absorbs and
emits, through the face fluxes of [`RadiativeTransferKernel`](@ref); the
`RadiativeBC` and `RadiativeFluxBC` members of the conditions of the line's two
ends are the radiation arriving from outside, and leave the surface balance;
a `RadiativeFluxBC` arrives diffuse or, at the column's entry, as the beams of
its `distribution`; with deactivation the entry is the line's last face).

`use_ale` moves the mesh with the solid: the mesh's pinned nodes (on a line
the back node) stay at rest and every other node follows the cells' reaction
strain rates through the mesh closure, with its unknowns consistent at the
start; without it every node is pinned. A moving mesh takes each solid's and
liquid's bulk density as a constant, and a density given as a law of
temperature is refused. When a reaction's condensed products hold a
different volume from its reactant (by more than `1e-3` of it), or the
material has a phase change, whose vapour holds none of its liquid's volume,
`setup` warns on a moving mesh if the condensed components do not fill some
cell that holds any (`Σ ξⱼ/ρⱼ` over the solids and liquids departs from one
by more than `1e-3`), since the mesh integrates the volume change from the
initial volumes, unless `sources` add mass; on a fixed mesh, where the
skeleton keeps its volume, it says so once a session.

A material with phase changes ([`PhaseChange`](@ref)) gets two warnings, once
per `setup`: when the reservoir of an open mass condition (`AmbientGasBC`,
`ConvectivePressureBC`) does not name a vapour at the start, which makes the
face a perfectly dry sink for it (a reservoir that names it at a mole
fraction of zero is dry on purpose); and when the initial vapour of some cell
holding the liquid lies farther than 1 % of the equilibrium concentration
from it
([`equilibrium_vapour_concentration`](@ref Pyrolysis.Physics.equilibrium_vapour_concentration)
gives the start in equilibrium). On a line the closure is the
balance rows of [`BalanceRowClosure`](@ref). On a line and on a section a
material with a lateral shrinkage law also carries the conversion-history pair
and its cross section's area and lateral rate. `correction` moves a line's mesh relative
to the solid ([`EquidistributionCorrection`](@ref); [`NoCorrection`](@ref)
keeps it with the solid), the balance rows then holding the solid velocity
`w − c`, and the inventories cross the faces at the relative velocity `−c`
([`RelativeFluxKernel`](@ref)). By default a solve gets the equidistribution
correction when the mesh moves, cells are deactivated and deactivation can
remove some cell (its components, converted completely, leave less condensed
mass than `threshold` of it, [`residues`](@ref)), and no correction
otherwise; a layer deactivation cannot remove keeps its mesh with the solid
under any equidistribution correction. `lagrangian` lists the mesh
nodes that always move with the solid, the layer interfaces, beside the
mesh's own; under an equidistribution correction every interior node between
cells that start with different condensed components must be among them, and
by default they are those nodes. A [`PrescribedCorrection`](@ref) prescribes the
velocity of every node instead, moving the mesh over a solid at rest
(verification; the material must neither react nor change phase), the
inventories crossing the faces at `−w`. `time_scale` [s], the first step, scales
the tolerances of the node velocities, or of the closure's multipliers, and of
the lateral rate.

A reaction of order other than one is evaluated on the conversion of its
reactant against its lineage inventory, a constant of each cell
([`lineage_references`](@ref)): the cells keep their material. Such a reaction
is refused with a correction, which would mix material at different
conversions.

`deactivation` deactivates, during the solve, every cell whose reactive
inventory, the mass of every reaction's condensed reactant, falls below the
fraction `threshold` (`ε_m`, 1e-2 by default; at a reaction order other than
one a tenth of the limiter's `conversion_threshold`, 1e-4 with the default
limiter) of its reference, the reactants' initial mass or lineage reference
([`below_threshold`](@ref), [`CellDeactivation`](@ref)); a cell that keeps a
hundredth or more of its volume once converted is never tested. A phase
change adds nothing to the reactive inventory, which reads the reactions'
reactants alone, so water that can condense back neither holds a spent cell
live nor empties a live one by drying; once converted, its liquid leaves
nothing. On a moving
mesh a cell goes wherever it sits, together with the contiguous cells around it
below the fraction `band` (`ε_band`, in `[threshold, 1)`; by default the larger
of the threshold and [`CORRECTION_BAND`](@ref) when the bound equidistribution
correction moves some layer, otherwise the threshold, so that only the cells
below it go), the live cells above moving down into their slots; on a fixed mesh
a run leaves from the line's last face only, the spent cells above a crossing,
each below `band` (by default [`CORRECTION_BAND`](@ref) there), going with it
([`deactivate!`](@ref)).
`threshold` also scales the mass and enthalpy tolerances, and those of the node
positions and velocities where the velocities are unknowns; `sources` is the
external-source hook.

On a mesh of quadrilaterals or hexahedra both closures hold one multiplier per
cell, with the node velocities of minimum lumped-volume norm that satisfy every
cell's volume balance ([`PotentialClosure`](@ref)), the pinned nodes at rest and
on the faces of each pair of `slip` a velocity component zero: the component `k`
(`tag => k`), or the component along the normal every face of the tag shares
(`tag => :normal`, a plane wall at any angle; refused where the faces share none).
Under `:column` every node
keeps to the direction of its column, which the mesh declares, so all of a
cell's volume change goes along the columns, and every line of nodes along them is
held at one end, by a pinned tag, a symmetry plane or the axis; under `:potential` a
node moves in every direction no wall holds, which is meant for a slab between
slip walls with one free surface, not for a body shrinking freely on several
sides. A problem that names no closure gets `:column` on a mesh of quadrilaterals
that declares its columns and `:potential` on every other mesh of more than one
dimension. `closure` and `slip` are refused on a fixed mesh and under a prescribed
mesh velocity, where no closure moves the nodes. `history`
carries the conversion-history pair (`G = 0`, `M` the cell's initial solid
mass), whose `G` a lateral shrinkage law alone gives a source: without one the
pair is carried with the solid as it starts, on a fixed mesh too. `deformation`
carries the deformation gradient (the identity at the start) and needs a moving
mesh. A material with a lateral shrinkage law moves a mesh of
quadrilaterals under `:column` alone, its columns along a coordinate axis (on a
meridian section along the axis of revolution): its depth, or on a meridian
section its radii, follow the law, every node moving along the other axis by the
uniform stretch: on a meridian section towards the axis of revolution, whether
or not the mesh reaches it; on a planar one towards the symmetry plane or the
slip wall across that axis, or else the middle of the section at the start. Two
such planes at different places are refused, and so is a tag held across that
axis whose nodes do not lie in one plane of it. A pinned node is held along its
column alone.
In-depth radiation, the equidistribution correction and deactivation are a
line's, and `slip`, `history` and `deformation` are the other meshes', as is every
`closure` but a line's own balance rows: a problem that names one on the other
kind of mesh is refused. Gas transport and
an orientation on a moving mesh are a mesh's of two dimensions under
`closure = :column` (gas transport a moving line's too): there the cells are the
solid's, and the
material's frame at a face is the frame of the start convected by the gradient
of the mesh map at that face, formed from the face's edge and the line between
its two cells' centres, with the stretch of the direction the section does not
resolve beside it (the radius on a meridian section, the depth under a lateral
shrinkage law). The first material axis follows the material line it starts
on, and the second is kept normal to it ([`Kernels.ConvectedFrames`](@ref)).
On a moving mesh of two or three dimensions gas transport and an orientation are
each refused under `closure = :potential`, under a prescribed mesh velocity and in
three dimensions, and a solve with gas transport on a moving mesh of two
dimensions ends where the two-point flux leaves out too much of a face's gas
conductance or the mesh's rows alternate too far from one column to the next
([`solve`](@ref)).
On a mesh of two or three dimensions gas
transport is refused where the flux direction at a face that carries gas
lies more than 1° off the line its two-point flux is taken along at the start
([`Kernels.gas_orthogonality`](@ref); a defect above round-off is reported), so
that a moving mesh carries gas from a start with its rows normal to its columns
and the grain along either,
and where the orientation turns by more than 50° between the two cells of an
interior face. Under an orientation there the gas transport reads each
cell's coefficients along the face normal in the material's frame, and a
mixing rule's transport support is checked along each material axis that
lies in the mesh's directions at some face; a pooling film applies on a tag
of a fixed mesh whose every face looks along the mesh's last coordinate
direction, and is refused on a moving mesh of more than one dimension.
On a meridian section (a `Cylindrical` mesh of quadrilaterals) the radial
component of every node on the axis is held at zero under each closure, the
cells on the axis take the mirror datum in their gradient fits where the
conduction fits gradients, the axis takes no boundary condition, and
`deformation` carries the gradient in the section, the circumferential stretch
following from the positions ([`hoop_stretch`](@ref Pyrolysis.Meshes.hoop_stretch));
under `:column` on a section whose columns are declared as
its axial coordinate each cell counts in the norm by the inverse square of its mean
radius at the start, so that the motion near the axis does not grow with the mesh
(columns given node by node count every cell alike). Under an orientation the normal
of every face of a
symmetry tag or the axis is a principal direction of the material's frame
there, in either form of the conduction, or the problem is refused.
"""
function setup(
    problem::PyrolysisProblem{<:Mesh{D}};
    energy_state::Symbol = :temperature,
    reltol::Real = 1e-6,
    abstol::Real = 1e-8,
    threshold::Union{Nothing,Real} = nothing,
    pressure_tolerance::Real = 1.0,
    use_ale::Bool = false,
    radiation_model::RadiationModel = SURFACE_ABSORPTION,
    correction::Union{Nothing,Correction} = nothing,
    lagrangian::Union{Nothing,AbstractVector{<:Integer}} = nothing,
    deactivation::Bool = false,
    band::Union{Nothing,Real} = nothing,
    closure::Union{Nothing,Symbol} = nothing,
    slip = (),
    history::Bool = false,
    deformation::Bool = false,
    time_scale::Real = problem.dt_initial,
    sources = NoSources(),
) where {D}
    given = problem
    problem = Problem.resolve_axis(problem)
    material = problem.material
    NC = n_components(material)
    mesh = problem.mesh
    threshold = something(threshold, _default_threshold(material, deactivation))
    T0, ξ0 = initial_fields(problem)
    _check_interface_tags(problem)
    held = Problem.held_components(problem)
    mask = held === nothing ? nothing : ComponentMask(held, material)
    mask === nothing ||
        !_external_mass(sources) ||
        throw(
            ArgumentError(
                "the regions hold different components, and external mass sources " *
                "would add mass to components a cell does not hold",
            ),
        )
    isfinite(pressure_tolerance) && pressure_tolerance>0 ||
        throw(ArgumentError("pressure_tolerance must be finite and positive"))
    errors=Problem.validate_initial_pore_state(problem)
    isempty(errors) || throw(ArgumentError(join(errors, "\n")))
    for tag in keys(problem.bc_set.mass),
        bc in mass_conditions_at(problem.mesh, problem.bc_set, tag, problem.tspan[1])

        validate_gas_boundary(bc, material, problem.tspan[1])
    end
    correction = something(
        correction,
        _installed_correction(material, ξ0, use_ale, deactivation, threshold),
    )
    # Under an orientation on a mesh of more than one dimension the transport
    # support is checked along the material axes once the frames are built.
    oriented = D > 1 && given.orientation !== nothing
    oriented || validate_transport_support(
        material,
        ξ0;
        moving_support = !(correction isa NoCorrection),
        held,
    )
    _require_moving_closure(use_ale, correction, closure, slip)
    closure = something(closure, _default_closure(mesh.topology))
    # Whether gas moves: on a line, along the line's own axis; on a mesh of
    # more dimensions on the material as given (resolved along one axis, a
    # channel closed along that axis alone would read as closed).
    moves = gas_can_move(D == 1 ? problem : given)
    _require_supported(
        problem,
        use_ale,
        radiation_model,
        correction,
        deactivation;
        closure,
        slip,
        history,
        deformation,
        moves,
    )
    _check_condensed_volume(material, T0, ξ0, use_ale, sources)
    _check_vapour_reservoirs(problem)
    _check_phase_change_start(material, T0, ξ0)
    lagrangian = _interface_lagrangian(
        problem,
        mask,
        correction,
        deactivation,
        something(
            lagrangian,
            correction isa EquidistributionCorrection ?
            _composition_interfaces(ξ0, material) : Int[],
        ),
        lagrangian !== nothing,
    )
    topo = _motion(mesh.topology, use_ale, lagrangian)
    n = n_cells(topo)
    x = reduce(vcat, mesh.positions)
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, x, topo.cross_section, topo)
    frames, gas_frames, aligned =
        _face_frames(problem.orientation, given.material, given.bc_set, topo, g0, moves)
    oriented && _validate_transport_support_axes(
        something(gas_frames, frames, Some(nothing)),
        material,
        ξ0;
        moving_support = !(correction isa NoCorrection),
        held,
    )
    oriented && _check_domain_axes(given.material, material, ξ0, T0, held, gas_frames)
    _check_pooling_faces(problem.bc_set, topo, g0)
    m0 = [ξ0[j, i] * g0.cell_volume[i] for j = 1:NC, i = 1:n]
    _require_layers(correction, m0, material, topo.lagrangian)
    condensed0 = [
        sum(m0[j, i] for j = 1:NC if !is_gas(material.components[j]); init = 0.0) for
        i = 1:n
    ]

    reference = CellReference(
        Mesh(topo, mesh.positions),
        m0,
        material;
        reltol = Float64(reltol),
        threshold = Float64(threshold),
        pressure_tolerance = Float64(pressure_tolerance),
    )
    energy = _energy_state(energy_state)
    laws = CaloricLaws(material)
    caloric =
        energy isa EnthalpyState ?
        CaloricExtension(laws, reference.mass_scale, reference.capacity_floor) : nothing
    gas = _gas_transport(problem)
    references = _reaction_references(material, m0, condensed0, sources)
    chi = material.lateral_shrinkage_law !== nothing
    convected, gas_convected =
        use_ale ?
        _convected_frames(frames, gas_frames, problem.orientation, topo, g0, chi) :
        (nothing, nothing)
    state_setup = StateSetup(
        topo,
        material,
        laws,
        reference,
        caloric,
        gas,
        mask,
        something(convected, gas_convected, Some(nothing)),
    )
    history = history || chi
    potential = use_ale && D > 1 && !(correction isa PrescribedCorrection)
    layout = StateLayout(
        NC,
        topo,
        energy;
        moving = use_ale,
        radiation_rows = _radiation_rows(radiation_model, problem.bc_set, topo),
        chi,
        history,
        deformation,
        unknowns = potential ? :multipliers : :velocities,
    )

    M0 = [
        sum(m0[j, i] for j = 1:NC if is_solid(material.components[j]); init = 0.0) for
        i = 1:n
    ]
    lateral = chi ? LateralShrinkage(material, topo.cross_section, sum(M0)) : nothing
    held =
        use_ale ? vcat(_symmetry_normals(problem.bc_set, topo, g0), _axis_hold(topo)) :
        Pair{Symbol,Int}[]
    walls = _slip_holds(slip, topo, g0)
    cl =
        !use_ale ? nothing :
        potential ?
        PotentialClosure(
            topo;
            slip = (walls..., held...),
            columns = closure === :column,
            cell_weight = closure === :column ? _cell_weights(topo, mesh.positions) :
                          nothing,
            lateral = lateral === nothing ? nothing :
                      _lateral_stretch(lateral, topo, mesh.positions, walls, held),
        ) :
        hold_components(
            BalanceRowClosure(
                topo;
                correction = bind_correction(
                    correction,
                    topo,
                    reference,
                    m0,
                    material,
                    threshold,
                ),
                lateral,
            ),
            _held_by_node(held, topo),
        )
    potential &&
        closure === :column &&
        _require_held_lines(cl::PotentialClosure, topo, mesh.positions)
    cl === nothing ||
        rank_check(cl, topo, g0) ||
        throw(ArgumentError("the closure's rows do not determine the mesh's motion"))
    relative =
        correction isa NoCorrection ? () :
        (
            _floored_areas(
                RelativeFluxKernel(
                    topo,
                    g0,
                    material,
                    laws,
                    reference;
                    history,
                    temperature_scale = Float64(abstol),
                    history_scale = Float64(reltol * threshold),
                ),
                topo,
                g0,
            ),
        )
    band = something(
        band,
        (_moves(cl) || !use_ale) ? max(threshold, CORRECTION_BAND) : threshold,
    )
    reactants, reactive = _reactive_references(material, references, m0, T0)
    cells =
        deactivation ?
        CellDeactivation(
            threshold,
            band,
            condensed0,
            map(c -> !is_gas(c), material.components),
            something(
                caloric,
                CaloricExtension(laws, reference.mass_scale, reference.capacity_floor),
            );
            origin = _slot_origin(cl, n),
            reactants,
            reactive,
            lineage = references,
            pore_ratio = _pore_ratios(material, m0, T0, reference.volume),
        ) : nothing
    kernels = _kernels(
        problem,
        topo,
        g0,
        laws,
        gas,
        radiation_model,
        relative,
        something(convected, frames, Some(nothing)),
        something(gas_convected, gas_frames, Some(nothing)),
        aligned,
        moves,
        pressure_tolerance,
        references,
        mask,
    )
    _check_transfer_entry(kernels, topo, deactivation)
    _check_mirror_principal(
        frames,
        gas_frames,
        _mirror_faces(problem.bc_set, topo),
        topo,
        g0,
        T0,
        ξ0,
    )
    def = ResidualDefinition(layout, state_setup, kernels, cl, sources)
    ws = ResidualWorkspace(def, T0)

    u0 = zeros(state_length(layout))
    for i = 1:n
        mi = ntuple(j -> m0[j, i], NC)
        for j = 1:NC
            u0[mass_index(layout, i, j)] = mi[j]
        end
        u0[energy_index(layout, i)] = energy_state_value(energy, state_setup, T0[i], mi, i)
        history && (u0[history_index(layout, i, 2)] = M0[i])
        if deformation
            for a = 1:D
                u0[deformation_index(layout, i, a, a)] = 1.0
            end
        end
    end
    if use_ale
        for nd = 1:n_nodes(topo), k = 1:D
            u0[position_index(layout, nd, k)] = x[D*(nd-1)+k]
        end
        chi && (u0[area_index(layout)] = topo.cross_section)
    end
    t0 = problem.tspan[1]
    consistent_state!(u0, def, ws, t0)
    tol = abstol_vector(
        layout,
        state_setup,
        m0,
        T0;
        reltol = Float64(reltol),
        abstol = Float64(abstol),
        threshold = Float64(threshold),
        radiation_scale = _transfer_scale(kernels, ws.derived, g0, problem.tspan),
        time_scale = Float64(time_scale),
    )
    cells === nothing || _register_tables!(
        cells.tables,
        cells,
        reference,
        def,
        tol;
        scale = reltol * threshold,
        time_scale = Float64(time_scale),
    )
    cj = ColoredJacobianCache(def, ws)
    cp=PreparedProblem(given, def, ws, u0, Float64(reltol), tol, cj, T0, m0, cells)
    derive!(ws.derived, u0, layout, state_setup)
    _report_support(find_kernel(ConductionKernel, kernels), ws.derived, topo)
    _check_gas_orthogonality(
        find_kernel(GasTransportKernel, kernels),
        find_kernel(ThermalBoundaryKernel, kernels),
        ws.derived,
        topo,
        use_ale,
    )
    check=DomainCheck(cp)
    (_porosity_out(check, ws.derived, gas) || _negative_gas_out(check, ws.derived, gas)) &&
        throw(ArgumentError(check.monitor.message))
    margin, cell = transport_margin(check, ws.derived, gas)
    margin < 0 &&
        throw(ArgumentError("cell $cell starts outside the declared transport domain"))
    return cp
end

# The live cells whose conduction gradient is a regularized fit at the
# initial state.
function _report_support(conduction::ConductionKernel, ds, topo)
    s = gradient_support(conduction, ds, topo)
    s.cells > 0 &&
        @info "setup(): the conduction gradients of $(s.cells) cells are regularized fits " *
              "(smallest normalized determinant $(s.worst))"
    return nothing
end

# The material's frames at the faces and whether the mesh is aligned,
# `(frames, gas_frames, aligned)`: the problem's orientation evaluated at every
# face centre of the reference geometry, its form checked there
# (`Problem.material_frame`; a refusal names the face and its tag beside the
# position). Both tables `nothing` without an orientation, and where `material`
# (the problem's, before it is resolved along an axis) has one conductivity
# law along every axis in every component and, where gas moves (`moves`), one
# permeability and one gas transfer coefficient law. Otherwise `frames` is the
# conduction's table, built where the conductivity differs between axes: the
# frames' in-plane rows, the material along each axis and, off the aligned
# path, the faces `bc_set` holds at a prescribed temperature; and
# `gas_frames`, built wherever gas moves, the same frames and materials without
# held faces, which the gas transport and the gas boundaries read their
# coefficients along the face normal with (the gas transport's upwinding switch
# reads the conductivity along the normal too). `aligned` is `_aligned` for the
# groups of axes of the conductivity and, where gas moves, of the transport
# laws, the faces that carry neither heat nor gas skipped (`_idle_faces`). On
# a mesh with a revolved direction the azimuth is a principal direction of
# every group of axes that share a conductivity law or, where gas moves, a gas
# transport law, or the material is not symmetric about the axis; where gas
# moves the frame does not jump across a face (`_check_frame_turn`).
_face_frames(::Nothing, ::Material, bc_set, topo::MeshTopology, g0::MeshGeometry, moves) = (
    nothing,
    nothing,
    _aligned(topo, g0, nothing, ([[1, 2, 3]],), _idle_faces(bc_set, topo)),
)
function _face_frames(
    orientation,
    material::Material,
    bc_set,
    topo::MeshTopology{D},
    g0::MeshGeometry,
    moves,
) where {D}
    Q = map(1:n_faces(topo)) do f
        try
            Problem.material_frame(orientation, g0.face_center[f])
        catch e
            e isa ArgumentError || rethrow()
            throw(ArgumentError("face $f, tagged :$(topo.faces[f].tag): $(e.msg)"))
        end
    end
    axes = ntuple(a -> along_axis(material, a), 3)
    conduction = conductivity_groups(axes)
    transport = moves ? transport_groups(axes) : [[1, 2, 3]]
    sets = moves ? (conduction, transport) : (conduction,)
    aligned = _aligned(topo, g0, Q, sets, _idle_faces(bc_set, topo))
    length(conduction) == 1 && length(transport) == 1 && return nothing, nothing, aligned
    moves && _check_frame_turn(orientation, topo, g0, sets)
    if geometric_dimension(topo) > D
        for f in eachindex(Q), groups in sets, g in groups
            length(groups) == 1 && continue
            u = sum(Q[f][SOneTo(D), a] * Q[f][3, a] for a in g)
            norm(u) <= MIRROR_PRINCIPAL_TOLERANCE || throw(
                ArgumentError(
                    "the material is not symmetric about the axis at the face $f of " *
                    ":$(topo.faces[f].tag): a meridian section holds a material whose " *
                    "frame has the azimuth as a principal direction (a body with the " *
                    "grain across its axis is a planar section)",
                ),
            )
        end
    end
    frame = [SMatrix{D,3,Float64,3 * D}(q[SOneTo(D), :]) for q in Q]
    held = aligned ? nothing : held_faces(bc_set, topo)
    return (
        length(conduction) == 1 ? nothing : FaceFrames(frame, axes, held),
        moves ? FaceFrames(frame, axes) : nothing,
        aligned,
    )
end

# The material's frames convected with a moving mesh of two dimensions whose
# cells are the solid's (`ConvectedFrames`), `(conduction, gas)` from the
# conduction's table `frames` and the gas transport's `gas_frames` at the
# reference mesh, each `nothing` without its table: the orientation at every
# reference face centre, the reference geometry `g0` and the stretch of the
# direction the section does not resolve (the radius on a meridian section, the
# depth on a planar one under a lateral law, `chi`), shared by both, with the
# materials along the axes and the held faces of each table. The two tables
# hold the same frames, so the frames the residual forms at a state serve both.
_convected_frames(::Nothing, ::Nothing, orientation, topo::MeshTopology, g0, chi) =
    (nothing, nothing)
function _convected_frames(
    frames,
    gas_frames,
    orientation,
    topo::MeshTopology{D},
    g0,
    chi,
) where {D}
    reference =
        [Problem.material_frame(orientation, g0.face_center[f]) for f = 1:n_faces(topo)]
    stretch =
        geometric_dimension(topo) > D ? HoopStretch([x[1] for x in g0.face_center]) :
        chi ? DepthStretch(topo.cross_section) : nothing
    table = something(frames, gas_frames)
    convected = ConvectedFrames(reference, topo, g0, table.axes, table.held, stretch)
    return _convected_table(convected, frames), _convected_table(convected, gas_frames)
end

# The convected frames `c` with the materials along the axes and the held faces
# of the table `table`; `nothing` without one.
_convected_table(c::ConvectedFrames, ::Nothing) = nothing
_convected_table(c::ConvectedFrames, table::FaceFrames) =
    ConvectedFrames(c.reference, c.inverse, table.axes, table.held, c.stretch)

# Whether every face of the fixed mesh is K-orthogonal to round-off at every
# state, for the conductivity and, where gas moves, for the gas transport
# coefficients: for each group of material axes that share their laws
# (`groups`, one set per property; `Q` the frames at the faces, `nothing`
# without an orientation, where every tensor is a multiple of the identity),
# the in-plane block `Σ_{a∈g} p_a (p_a·n)` of the group's projector applied to
# the face normal is zero or lies along the line between the two cell centres
# of an interior face, and between the cell centre and the face centre of a
# boundary face, to `ALIGNED_TOLERANCE` in the sine of the angle. Then `K n`
# lies along that line whatever the state, the coefficients along the axes
# being non-negative. A face that carries no flux is not read: one of no area
# (the axis of a meridian section) and a boundary face flagged in `idle`.
function _aligned(topo::MeshTopology{D}, g0, Q, groups, idle) where {D}
    (D > 1 && is_fixed(topo)) || return false
    for f = 1:n_faces(topo)
        g0.face_area[f] > 0 || continue
        idle[f] && continue
        o, nb = topo.faces[f].cells
        n = g0.face_normal[f]
        d =
            nb == 0 ? g0.face_center[f] - g0.cell_center[o] :
            g0.cell_center[nb] - g0.cell_center[o]
        e = d / norm(d)
        for set in groups, g in set
            v = if Q === nothing || length(set) == 1
                n
            else
                P = Q[f][SOneTo(D), :]
                sum(P[:, a] * dot(P[:, a], n) for a in g)
            end
            norm(v) <= ALIGNED_TOLERANCE && continue
            norm(v - dot(v, e) * e) <= ALIGNED_TOLERANCE * norm(v) || return false
        end
    end
    return true
end

# The boundary faces that carry neither heat nor gas whatever the state: those
# of the tags under an adiabatic thermal condition (a symmetry tag among them)
# and an impermeable mass condition.
function _idle_faces(bc_set, topo)
    flags = fill(false, n_faces(topo))
    for tag in boundary_tags(topo)
        thermal_condition(bc_set, tag) isa AdiabaticBC || continue
        mass_condition(bc_set, tag) isa ImpermeableBC || continue
        flags[boundary_faces(topo, tag)] .= true
    end
    return flags
end

# How far the frames at the two cell centres of an interior face may differ
# where gas moves, as the sine of the angle a group of axes turns between
# them: a ring field on eight cells about its pith turns 45°, and two layers
# whose axes differ, which one frame per face cannot hold, turn 90°.
const FRAME_TURN = sind(50)

# The frame field does not jump across a face: for every group of axes of the
# conductivity and the transport laws (`sets`), the projector of the group at
# the two cell centres of each interior face differs by at most
# `√2 FRAME_TURN` in the Frobenius norm, which a group turned by 50° reaches.
function _check_frame_turn(orientation, topo, g0, sets)
    for (f, face) in enumerate(topo.faces)
        o, nb = face.cells
        nb == 0 && continue
        Qo = Problem.material_frame(orientation, g0.cell_center[o])
        Qn = Problem.material_frame(orientation, g0.cell_center[nb])
        for groups in sets, g in groups
            length(groups) == 1 && continue
            Po = sum(Qo[:, a] * Qo[:, a]' for a in g)
            Pn = sum(Qn[:, a] * Qn[:, a]' for a in g)
            norm(Po - Pn) <= sqrt(2) * FRAME_TURN || throw(
                ArgumentError(
                    "the orientation turns by more than 50° between the two cells of " *
                    "the face $f: a frame is shared by the two cells of a face, so two " *
                    "layers whose axes differ cannot meet at one",
                ),
            )
        end
    end
    return nothing
end
