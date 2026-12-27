# Written by split_acceptance_search.jl: candidate 8 of Xoshiro(1).
using SparseArrays: sparse

const SPLIT_ACCEPTANCE = let δ = 2.0^-34
    W = Float64[
        1 1 0 0 0 0 1 -2 8 0 -1 -2
        1+δ 1-δ 0 0 0 0 -1 2 -8 0 1 2
        0 0 4 0 0 0 -1 2 -8 0 1 2
        0 0 0 8 0 0 1 -2 8 0 -1 -2
        0 0 0 0 16 0 -1 2 -8 0 1 2
        0 0 0 0 0 2 0 0 0 0 0 0
        -2 -2 8 0 4 0 4 0 0 0 0 0
        -2 0 4 8 0 -4 0 8 0 0 0 0
        1 2 4 16 0 0 0 0 32 0 0 0
        0 -2 8 16 8 0 0 0 0 32 0 0
        -1 2 4 8 0 0 0 0 0 0 1 0
        -1 0 0 -8 0 -2 0 0 0 0 0 2
    ]
    mesh = BitVector([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    τ = 2.0 .^ [0, 0, -2, -3, -2, -1, 0, -1, -3, -3, 0, -1]
    b = Float64[-5, 7, 8, 4, 1, 7, -7, -3, 5, -2, -9, -6]
    (; W = sparse(W), mesh, τ, b)
end
