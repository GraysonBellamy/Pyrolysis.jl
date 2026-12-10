# =============================================================================
# Manufactured solution: steady conduction on the unit square, rotated tensor
# =============================================================================
#
# T = 300 + 100 sin(πx₁) sin(πx₂) [K] on the unit square, held at 300 K on its
# four sides, under the conductivity k K with K = R diag(4, 1) Rᵀ, R the
# rotation by 30°: the source −∇·(kK∇T)/(ρc) [K/s], evaluated at the cell
# centroids, makes it steady. ρc is well above the heat-capacity floor. The
# mesh is the box mesh of the unit square moved by a smooth distortion that
# keeps the square's outline, so faces are neither axis-aligned nor
# orthogonal to the lines joining the centroids.

using Pyrolysis.StaticArrays: SMatrix, SVector

# The conductor's density [kg/m³], specific heat [J/(kg·K)] and conductivity
# [W/(m·K)].
const PLANAR_MMS_ρ, PLANAR_MMS_c, PLANAR_MMS_k = 1000.0, 1000.0, 1000.0

"The dimensionless conductivity tensor `R diag(4, 1) Rᵀ`, `R` the rotation by 30°."
const PLANAR_MMS_K = let θ = π / 6
    R = SMatrix{2,2}(cos(θ), sin(θ), -sin(θ), cos(θ))
    R * SMatrix{2,2}(4.0, 0.0, 0.0, 1.0) * R'
end

"The manufactured temperature [K] at `x`."
planar_mms_T(x) = 300.0 + 100.0 * sin(π * x[1]) * sin(π * x[2])

"The temperature-rate source [K/s] that makes [`planar_mms_T`](@ref) steady."
function planar_mms_source(x, t)
    K = PLANAR_MMS_K
    s1, s2 = sin(π * x[1]), sin(π * x[2])
    c1, c2 = cos(π * x[1]), cos(π * x[2])
    div = 100π^2 * (-(K[1, 1] + K[2, 2]) * s1 * s2 + 2 * K[1, 2] * c1 * c2)
    return -PLANAR_MMS_k * div / (PLANAR_MMS_ρ * PLANAR_MMS_c)
end

"A smooth distortion of the unit square that keeps its outline."
planar_mms_square(x::SVector{2}) = SVector(
    x[1] + 0.04sin(π * x[1]) * sin(2π * x[2]),
    x[2] + 0.04sin(π * x[2]) * sin(2π * x[1]),
)
