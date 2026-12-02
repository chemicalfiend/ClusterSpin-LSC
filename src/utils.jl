# Shared building blocks: spin matrices, canonical Hamiltonian, batched kernels, central-spin helpers.

using LinearAlgebra
using Random
using SparseArrays

"""Standard spin-S matrices (Sx,Sy,Sz) in the descending-m basis (m = S,...,-S)."""
function spin_matrices(S)
    n = round(Int, 2S + 1)
    Sp = zeros(ComplexF64, n, n)
    Sz = zeros(ComplexF64, n, n)
    for k in 1:n
        m = S - (k - 1)
        Sz[k, k] = m
        if k > 1
            Sp[k-1, k] = sqrt(S * (S + 1) - m * (m + 1))
        end
    end
    Sm = collect(Sp')
    Sx = (Sp + Sm) / 2
    Sy = (Sp - Sm) / (2im)
    return Sx, Sy, Sz
end

"""Precomputed spin operators for one site."""
struct SiteOps
    S::Vector{Matrix{ComplexF64}}
end

@inline kidx(i::Int, a::Int) = 3 * (i - 1) + a

"""Two-body spin Hamiltonian"""
struct Hamiltonian
    N::Int
    dims::Vector{Int}
    ops::Vector{SiteOps}
    single::Vector{Matrix{ComplexF64}}
    K::SparseMatrixCSC{Float64,Int}
end

"""Assemble the canonical Hamiltonian from a SpinModel"""
function build_hamiltonian(model::SpinModel)
    Nb = nbath(model)
    N = Nb + 1
    dims = [round(Int, 2s + 1) for s in model.ss]
    ops = Vector{SiteOps}(undef, N)
    for i in 1:N
        Sx, Sy, Sz = spin_matrices(model.ss[i])
        ops[i] = SiteOps([Sx, Sy, Sz])
    end
    single = [zeros(ComplexF64, dims[i], dims[i]) for i in 1:N]
    Sxc, Syc, Szc = ops[1].S
    if !model.puredeph
        single[1] .+= 2 * model.we .* Szc
    end
    if model.D != 0
        single[1] .+= model.D .* (Szc * Szc)
    end
    if model.E != 0
        single[1] .+= model.E .* (Sxc * Sxc - Syc * Syc)
    end
    for l in 1:Nb
        single[l+1] .+= -model.wb[l] .* ops[l+1].S[3]
    end
    if model.quad && model.Q !== nothing
        for l in 1:Nb, i in 1:3, j in 1:3
            single[l+1] .+= 4 * model.Q[l, i, j] .* (ops[l+1].S[i] * ops[l+1].S[j])
        end
    end
    rows, cols, vals = Int[], Int[], Float64[]
    function push2!(i, a, j, b, c)
        push!(rows, kidx(i, a)); push!(cols, kidx(j, b)); push!(vals, c)
        push!(rows, kidx(j, b)); push!(cols, kidx(i, a)); push!(vals, c)
    end
    irange = model.puredeph ? (3:3) : (1:3)
    for l in 1:Nb, i in irange, j in 1:3
        c = 4 * model.A[l, i, j]
        c == 0 && continue
        push2!(1, i, l + 1, j, c)
    end
    P = model.J
    for p in 1:npairs(P), i in 1:3, j in 1:3
        c = 4 * P.T[i, j, p]
        c == 0 && continue
        push2!(P.l[p] + 1, i, P.k[p] + 1, j, c)
    end
    K = sparse(rows, cols, vals, 3N, 3N)
    return Hamiltonian(N, dims, ops, single, K)
end

struct MFWork
    aoff::Vector{Int}
    dip::Matrix{Float64}
    F::Matrix{Float64}
end

MFWork(aoff::Vector{Int}, B::Int, P::Int) = MFWork(aoff, zeros(B, P), zeros(B, P))

workspace(::Any, ham, state) = nothing

amp_offsets(dims::AbstractVector{<:Integer}) = cumsum([0; dims[1:end-1]])

function batch_fields!(F::Matrix{Float64}, dip::Matrix{Float64}, K::SparseMatrixCSC{Float64,Int})
    B = size(dip, 1)
    rv, nz = rowvals(K), nonzeros(K)
    B8 = 8 * (B ÷ 8)
    @inbounds for col in 1:size(K, 2)
        ps = nzrange(K, col)
        for b0 in 0:8:(B8-1)
            Base.Cartesian.@nexprs 8 w -> a_w = 0.0
            for p in ps
                r, v = rv[p], nz[p]
                Base.Cartesian.@nexprs 8 w -> a_w += v * dip[b0+w, r]
            end
            Base.Cartesian.@nexprs 8 w -> F[b0+w, col] = a_w
        end
        for b in (B8+1):B
            a = 0.0
            for p in ps
                a += nz[p] * dip[b, rv[p]]
            end
            F[b, col] = a
        end
    end
    return F
end

function site_dipoles!(dip::AbstractMatrix{Float64}, k0::Int, Z::AbstractMatrix{ComplexF64}, c0::Int, n::Int,
                       S::Vector{Matrix{ComplexF64}})
    B = size(Z, 1)
    if n == 2
        @inbounds @simd for b in 1:B
            u, v = Z[b, c0+1], Z[b, c0+2]
            w = conj(u) * v
            dip[b, k0+1] = 0.5 * real(w)
            dip[b, k0+2] = 0.5 * imag(w)
            dip[b, k0+3] = 0.25 * (abs2(u) - abs2(v))
        end
        return dip
    end
    S1, S2, S3 = S
    @inbounds for b in 1:B
        dip[b, k0+1] = dip[b, k0+2] = dip[b, k0+3] = 0.0
    end
    @inbounds for mp in 1:n, m in 1:n
        s1, s2, s3 = S1[m, mp], S2[m, mp], S3[m, mp]
        for b in 1:B
            s = conj(Z[b, c0+m]) * Z[b, c0+mp]
            dip[b, k0+1] += real(s1 * s)
            dip[b, k0+2] += real(s2 * s)
            dip[b, k0+3] += real(s3 * s)
        end
    end
    @inbounds for b in 1:B, a in 1:3
        dip[b, k0+a] *= 0.5
    end
    return dip
end

function site_apply!(dZ::AbstractMatrix{ComplexF64}, Z::AbstractMatrix{ComplexF64}, c0::Int, n::Int,
                     H0::Matrix{ComplexF64}, S::Vector{Matrix{ComplexF64}}, F::AbstractMatrix{Float64}, k0::Int)
    B = size(Z, 1)
    if n == 2
        @inbounds begin
            h11, h12, h21, h22 = H0[1, 1], H0[1, 2], H0[2, 1], H0[2, 2]
            @simd for b in 1:B
                u, v = Z[b, c0+1], Z[b, c0+2]
                fp = 0.5 * complex(F[b, k0+1], F[b, k0+2])
                f3 = 0.5 * F[b, k0+3]
                dZ[b, c0+1] = -im * ((h11 + f3) * u + (h12 + conj(fp)) * v)
                dZ[b, c0+2] = -im * ((h21 + fp) * u + (h22 - f3) * v)
            end
        end
        return dZ
    end
    S1, S2, S3 = S
    @inbounds for m in 1:n
        for b in 1:B
            dZ[b, c0+m] = 0.0
        end
        for mp in 1:n
            h0, s1, s2, s3 = H0[m, mp], S1[m, mp], S2[m, mp], S3[m, mp]
            for b in 1:B
                dZ[b, c0+m] += (h0 + F[b, k0+1] * s1 + F[b, k0+2] * s2 + F[b, k0+3] * s3) * Z[b, c0+mp]
            end
        end
        for b in 1:B
            dZ[b, c0+m] *= -im
        end
    end
    return dZ
end

"""Initial single-site density matrix for the sensor qubit"""
function central_rho0(alpha::Vector{ComplexF64}, beta::Vector{ComplexF64})
    v = (alpha .+ beta) ./ sqrt(2)
    return v * v'
end

"""Coherence readout operator"""
coherence_op(alpha::Vector{ComplexF64}, beta::Vector{ComplexF64}) = beta * alpha'

"""Population readout operator"""
population_op(v::AbstractVector) = ComplexF64.(v) * ComplexF64.(v)'

"""Default central initial pure state"""
default_psi0(model) = (model.alpha .+ model.beta) ./ sqrt(2)

"""Default central observable"""
default_obs(model) = coherence_op(model.alpha, model.beta)

function focus_basis(psi0::AbstractVector)
    n = length(psi0)
    abs(norm(psi0) - 1) < 1e-10 || error("central initial state must be normalized (|psi0| = $(norm(psi0)))")
    M = Matrix{ComplexF64}(I, n, n)
    M[:, 1] = psi0
    return Matrix(qr(M).Q)
end

function qubit_sigma(alpha::Vector{ComplexF64}, beta::Vector{ComplexF64}, axis::Symbol)
    ab = alpha * beta'
    ba = beta * alpha'
    axis === :x && return ab + ba
    axis === :y && return -im * ab + im * ba
    axis === :z && return alpha * alpha' - beta * beta'
    error("qubit axis must be :x, :y, or :z, got $axis")
end

function qubit_flip_unitary(alpha::Vector{ComplexF64}, beta::Vector{ComplexF64}; axis::Symbol=:y)
    return exp(-im * (π / 2) * qubit_sigma(alpha, beta, axis))
end
