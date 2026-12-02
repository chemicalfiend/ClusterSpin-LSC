# Cluster spin-LSC: focused-W on the cluster D-sphere, exact intra-cluster dynamics (batched).

using LinearAlgebra
using Random
using SparseArrays

"""Method tag for cluster spin-LSC: the central spin plus `Nc` bath spins form one exactly-evolved cluster — the bath indices in `force` first, the rest the most strongly-coupled ones; all other bath spins remain singleton mean-field sites."""
struct ClusterSpinLSC
    Nc::Int
    force::Vector{Int}
end
ClusterSpinLSC(Nc::Int) = ClusterSpinLSC(Nc, Int[])
ClusterSpinLSC(; Nc::Int=5, force=Int[]) = ClusterSpinLSC(Nc, collect(Int, force))

"""Rank bath spins by the pseudosecular hyperfine magnitude `A⊥² = |A[l,3,1]|² + |A[l,3,2]|²` (purely secular nuclei are exact in mean field), and return the cluster member spin indices `[1, l₁+1, …]` (central `1` first, then the top-`Nc` bath spins, full-system 1-based). Bath indices in `force` are always members and count towards `Nc`."""
function select_cluster(model::SpinModel, Nc::Int; force::AbstractVector{<:Integer}=Int[])
    Nb = nbath(model)
    Nc = clamp(Nc, 0, Nb)
    all(in(1:Nb), force) || error("forced cluster members $force outside 1:$Nb")
    length(unique(force)) <= Nc || error("$(length(unique(force))) forced cluster members exceed Nc = $Nc")
    w = [abs2(model.A[l, 3, 1]) + abs2(model.A[l, 3, 2]) for l in 1:Nb]
    all(iszero, w) && (w = [norm(@view model.A[l, :, :]) for l in 1:Nb])
    order = sortperm(w; rev=true)
    order = vcat(unique(force), filter(!in(force), order))
    bath_in = sort(order[1:Nc])
    return vcat(1, bath_in .+ 1)
end

"""Grouped cluster Hamiltonian. Group 1 is the cluster; every other group is a singleton spin."""
struct ClusterHamiltonian
    dims::Vector{Int}
    mdims::Vector{Vector{Int}}
    mops::Vector{Vector{Vector{Matrix{ComplexF64}}}}
    extmap::Vector{Vector{Tuple{Int,Int}}}
    off::Vector{Int}
    single::Vector{Matrix{ComplexF64}}
    K::SparseMatrixCSC{Float64,Int}
    cdim::Int
    nc::Int
    dbath::Int
end

"""Embed a single-spin operator into a group's Hilbert space."""
function embed(op::AbstractMatrix, mdims::AbstractVector{<:Integer}, pos::Int)
    before = prod(@view(mdims[1:pos-1]); init=1)
    after = prod(@view(mdims[pos+1:end]); init=1)
    Ib = Matrix{ComplexF64}(I, before, before)
    Ia = Matrix{ComplexF64}(I, after, after)
    return kron(kron(Ib, op), Ia)
end

"""Embed several single-spin operators (`pos => op`) into a group's Hilbert space as one Kronecker product, identity on all other members."""
function embed(mdims::AbstractVector{<:Integer}, placed::Pair{Int,<:AbstractMatrix}...)
    factors = Matrix{ComplexF64}[Matrix{ComplexF64}(I, d, d) for d in mdims]
    for (pos, op) in placed
        factors[pos] = op
    end
    return reduce(kron, factors)
end

function build_cluster_hamiltonian(model::SpinModel, members::Vector{Int})
    ham0 = build_hamiltonian(model)
    N = ham0.N
    sdims = ham0.dims
    inclust = Set(members)
    groups = Vector{Vector{Int}}()
    push!(groups, copy(members))
    for i in 1:N
        i in inclust || push!(groups, [i])
    end
    G = length(groups)
    gdims = [prod(@view sdims[g]) for g in groups]
    mdims = [sdims[g] for g in groups]
    mops = [[ham0.ops[i].S for i in g] for g in groups]
    extmap = [[(i, a) for i in g for a in 1:3] for g in groups]
    off = cumsum([0; length.(extmap)])
    P = pop!(off)

    single = Vector{Matrix{ComplexF64}}(undef, G)
    for (gi, g) in enumerate(groups)
        D = gdims[gi]
        md = mdims[gi]
        S = zeros(ComplexF64, D, D)
        for (pos, i) in enumerate(g)
            S .+= embed(ham0.single[i], md, pos)
        end
        # exact internal two-body: ½ Σ_{i≠j∈g} Σ_ab K[(i,a),(j,b)] (emb Sⁱ_a)(emb Sʲ_b)
        for (pi, i) in enumerate(g), (pj, j) in enumerate(g)
            i == j && continue
            for a in 1:3, b in 1:3
                c = ham0.K[kidx(i, a), kidx(j, b)]
                c == 0 && continue
                S .+= (0.5 * c) .* embed(md, pi => ham0.ops[i].S[a], pj => ham0.ops[j].S[b])
            end
        end
        single[gi] = S
    end

    # cross-group couplings: canonical K permuted to extmap order, intra-group blocks removed
    perm = [kidx(i, a) for em in extmap for (i, a) in em]
    grp = [gi for (gi, em) in enumerate(extmap) for _ in em]
    rows, cols, vals = findnz(ham0.K[perm, perm])
    keep = [grp[r] != grp[c] for (r, c) in zip(rows, cols)]
    K = sparse(rows[keep], cols[keep], vals[keep], P, P)

    ncentral = sdims[1]
    D = gdims[1]
    return ClusterHamiltonian(gdims, mdims, mops, extmap, off, single, K, D, ncentral, D ÷ ncentral)
end

struct ClusterSpinLSCPrep
    dims::Vector{Int}
    gamma::Vector{Float64}
    aoff::Vector{Int}
    Vc::Matrix{ComplexF64}
    ncentral::Int
    dbath::Int
    M::Matrix{ComplexF64}
    trM::ComplexF64
end

_singleton_offsets(dims) = length(dims) > 1 ? vcat(0, amp_offsets(dims[2:end])) : [0]

function prepare(::ClusterSpinLSC, model::SpinModel, ham::ClusterHamiltonian;
                 psi0=default_psi0(model), obs=default_obs(model))
    issymmetric(ham.K) || error("mean-field K must be symmetric")
    gamma = [gamma_w(d) for d in ham.dims]
    size(obs) == (ham.nc, ham.nc) || error("central observable must be $(ham.nc)×$(ham.nc)")
    return ClusterSpinLSCPrep(copy(ham.dims), gamma, _singleton_offsets(ham.dims), focus_basis(psi0), ham.nc,
                              ham.dbath, Matrix{ComplexF64}(obs), tr(obs))
end

function _sample_slot!(Zc::Matrix{ComplexF64}, Zs::Matrix{ComplexF64}, b::Int, prep::ClusterSpinLSCPrep,
                       rng::AbstractRNG)
    Db = prep.dbath
    D = prep.dims[1]
    γ = prep.gamma[1]
    n = rand(rng, 1:Db)
    Vb = Matrix{ComplexF64}(I, Db, Db)
    if n != 1
        Vb[:, [1, n]] = Vb[:, [n, 1]]
    end
    V = kron(prep.Vc, Vb)
    r = fill(sqrt(γ), D)
    r[1] = sqrt(2 + γ)
    Zc[:, b] .= V * (r .* cis.(2π .* rand(rng, D)))
    for g in 2:length(prep.dims)
        Ni, gg, c0 = prep.dims[g], prep.gamma[g], prep.aoff[g]
        r2 = fill(sqrt(gg), Ni)
        r2[rand(rng, 1:Ni)] = sqrt(2 + gg)
        Zs[b, c0+1:c0+Ni] .= r2 .* cis.(2π .* rand(rng, Ni))
    end
    return nothing
end

function sample_initial(::ClusterSpinLSC, prep::ClusterSpinLSCPrep, rngs::AbstractVector{<:AbstractRNG})
    B = length(rngs)
    Zc = zeros(ComplexF64, prep.dims[1], B)
    Zs = zeros(ComplexF64, B, sum(prep.dims) - prep.dims[1])
    for (b, rng) in enumerate(rngs)
        _sample_slot!(Zc, Zs, b, prep, rng)
    end
    return [Zc, Zs]
end

sample_initial(m::ClusterSpinLSC, prep::ClusterSpinLSCPrep, rng::AbstractRNG) = sample_initial(m, prep, [rng])

function _member_dipoles!(dip, off::Int, z::AbstractVector{ComplexF64}, mdims::Vector{Int},
                          mops::Vector{Vector{Matrix{ComplexF64}}})
    D = length(z)
    before = 1
    for (pos, n) in enumerate(mdims)
        after = D ÷ (before * n)
        S1, S2, S3 = mops[pos]
        d1 = d2 = d3 = 0.0
        @inbounds for mp in 1:n, m in 1:n
            s = zero(ComplexF64)
            for ib in 0:(before-1), ia in 1:after
                base = ia + after * n * ib
                s += conj(z[base+after*(m-1)]) * z[base+after*(mp-1)]
            end
            d1 += real(S1[m, mp] * s)
            d2 += real(S2[m, mp] * s)
            d3 += real(S3[m, mp] * s)
        end
        k = off + 3 * (pos - 1)
        dip[k+1] = 0.5 * d1
        dip[k+2] = 0.5 * d2
        dip[k+3] = 0.5 * d3
        before *= n
    end
    return dip
end

function _member_apply!(dz::AbstractVector{ComplexF64}, z::AbstractVector{ComplexF64}, F, off::Int,
                        mdims::Vector{Int}, mops::Vector{Vector{Matrix{ComplexF64}}})
    D = length(z)
    before = 1
    for (pos, n) in enumerate(mdims)
        after = D ÷ (before * n)
        S1, S2, S3 = mops[pos]
        k = off + 3 * (pos - 1)
        F1, F2, F3 = F[k+1], F[k+2], F[k+3]
        @inbounds for mp in 1:n, m in 1:n
            c = F1 * S1[m, mp] + F2 * S2[m, mp] + F3 * S3[m, mp]
            c == 0 && continue
            for ib in 0:(before-1), ia in 1:after
                base = ia + after * n * ib
                dz[base+after*(m-1)] += c * z[base+after*(mp-1)]
            end
        end
        before *= n
    end
    return dz
end

workspace(::ClusterSpinLSC, ham::ClusterHamiltonian, state) =
    MFWork(_singleton_offsets(ham.dims), size(state[1], 2), size(ham.K, 1))

"""Batched in-place mean-field Schrödinger RHS ż_g = -i h_g z_g."""
function eom!(::ClusterSpinLSC, dstate::Vector{Matrix{ComplexF64}},
             state::Vector{Matrix{ComplexF64}}, ham::ClusterHamiltonian, ws::MFWork)
    Zc, Zs = state
    dZc, dZs = dstate
    dip, F = ws.dip, ws.F
    for b in axes(Zc, 2)
        _member_dipoles!(view(dip, b, :), ham.off[1], view(Zc, :, b), ham.mdims[1], ham.mops[1])
    end
    for g in 2:length(ham.dims)
        site_dipoles!(dip, ham.off[g], Zs, ws.aoff[g], ham.dims[g], ham.mops[g][1])
    end
    batch_fields!(F, dip, ham.K)
    mul!(dZc, ham.single[1], Zc)
    for b in axes(Zc, 2)
        _member_apply!(view(dZc, :, b), view(Zc, :, b), view(F, b, :), ham.off[1], ham.mdims[1], ham.mops[1])
    end
    dZc .*= -1im
    for g in 2:length(ham.dims)
        site_apply!(dZs, Zs, ws.aoff[g], ham.dims[g], ham.single[g], ham.mops[g][1], F, ham.off[g])
    end
    return dstate
end

eom!(m::ClusterSpinLSC, dstate, state, ham::ClusterHamiltonian) =
    eom!(m, dstate, state, ham, workspace(m, ham, state))

function observe(::ClusterSpinLSC, prep::ClusterSpinLSCPrep, state::Vector{Matrix{ComplexF64}})
    Zc = state[1]
    Db, M = prep.dbath, prep.M
    n = size(M, 1)
    tot = zero(ComplexF64)
    @inbounds for b in axes(Zc, 2), k in 1:Db
        s = zero(ComplexF64)
        for mp in 1:n
            zmp = Zc[k+Db*(mp-1), b]
            for m in 1:n
                s += conj(Zc[k+Db*(m-1), b]) * M[m, mp] * zmp
            end
        end
        tot += 0.5 * s
    end
    return tot - 0.5 * prep.gamma[1] * Db * prep.trM * size(Zc, 2)
end

"""Apply an instantaneous central-spin pulse to every trajectory (reshape, left-multiply the central index)."""
function apply_pulse!(::ClusterSpinLSC, state::Vector{Matrix{ComplexF64}}, U::Matrix{ComplexF64})
    Zc = state[1]
    Nc = size(U, 1)
    Db = size(Zc, 1) ÷ Nc
    for b in axes(Zc, 2)
        M = reshape(view(Zc, :, b), Db, Nc)
        M .= M * transpose(U)
    end
    return state
end
