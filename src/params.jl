# Model and simulation parameter types, plus coupling-file loaders (shared by all methods).

using LinearAlgebra

"""Sparse bath–bath couplings"""
struct BathPairs
    l::Vector{Int}
    k::Vector{Int}
    T::Array{Float64,3}
end

npairs(P::BathPairs) = length(P.l)

"""Pair list from a dense J[l,k,i,j] (ordered-sum convention); all-zero pairs are skipped."""
function BathPairs(J::AbstractArray{<:Number,4})
    Nb = size(J, 1)
    ls, ks, Ts = Int[], Int[], Matrix{Float64}[]
    for l in 1:Nb, k in (l+1):Nb
        T = Matrix{Float64}(J[l, k, :, :] .+ transpose(J[k, l, :, :]))
        all(iszero, T) && continue
        push!(ls, l); push!(ks, k); push!(Ts, T)
    end
    Tarr = zeros(3, 3, length(Ts))
    for p in eachindex(Ts)
        Tarr[:, :, p] .= Ts[p]
    end
    return BathPairs(ls, ks, Tarr)
end

"""Central-spin bath model in standard spin-S convention (Hilbert space). Site 1 is the
central spin; sites 2:end are bath spins. `J` is a sparse `BathPairs` list; a dense J[l,k,i,j] passed to the constructor is converted."""
struct SpinModel
    ss::Vector{Float64}
    we::Float64
    wb::Vector{Float64}
    A::Array{Float64,3}
    J::BathPairs
    Q::Union{Nothing,Array{Float64,3}}
    D::Float64
    E::Float64
    alpha::Vector{ComplexF64}
    beta::Vector{ComplexF64}
    puredeph::Bool
    quad::Bool
end

SpinModel(ss, we, wb, A, J::AbstractArray{<:Number,4}, Q, D, E, alpha, beta, puredeph, quad) =
    SpinModel(ss, we, wb, A, BathPairs(J), Q, D, E, alpha, beta, puredeph, quad)

"""Simulation controls: fixed RK4 step `dt`, number of steps, trajectory count, base seed."""
struct SimParams
    dt::Float64
    nsteps::Int
    n_traj::Int
    seed::Int
end

"""CPMG-N pulse-sequence controls: N pulses, Np total-time points up to T_max, RK4 step dt, trajectory count, base seed, and the (single) pulse axis."""
struct PulseParams
    N::Int
    Np::Int
    T_max::Float64
    dt::Float64
    n_traj::Int
    seed::Int
    axis::Symbol
end

PulseParams(; N, Np, T_max, dt, n_traj, seed, axis=:y) =
    PulseParams(N, Np, T_max, dt, n_traj, seed, axis)

pulse_times(p::PulseParams) = [k * p.T_max / p.Np for k in 1:p.Np]

nbath(model::SpinModel) = length(model.ss) - 1

function _read_values(path::AbstractString)
    lines = filter(!isempty, strip.(readlines(path)))
    return ComplexF64[parse(ComplexF64, replace(l, "(" => "", ")" => "", "j" => "im")) for l in lines]
end

function _real_values(v::AbstractVector{<:Complex})
    im_max = maximum(abs ∘ imag, v; init=0.0)
    im_max > 1e-12 * maximum(abs, v; init=0.0) && error("coupling file has imaginary parts (max $im_max)")
    return real.(v)
end

"""Load hyperfine A[l,i,j] and bath-bath J[l,k,i,j] (and optional quadrupole Q[l,i,j])
from the reference flat `.dat` files in `dir`, sliced to the first `Nbath` bath spins."""
function load_couplings(dir::AbstractString, Nbath::Int; quad::Bool=false)
    va = _real_values(_read_values(joinpath(dir, "sb-coupling.dat")))
    vj = _real_values(_read_values(joinpath(dir, "bb-coupling.dat")))
    Nfull_A = length(va) ÷ 9
    Nfull_J = round(Int, sqrt(length(vj) ÷ 9))
    Afull = zeros(Nfull_A, 3, 3)
    c = 1
    for k in 1:Nfull_A, i in 1:3, j in 1:3
        Afull[k, i, j] = va[c]; c += 1
    end
    Jfull = zeros(Nfull_J, Nfull_J, 3, 3)
    c = 1
    for k in 1:Nfull_J, l in 1:Nfull_J, i in 1:3, j in 1:3
        Jfull[k, l, i, j] = vj[c]; c += 1
    end
    A = Afull[1:Nbath, :, :]
    J = Jfull[1:Nbath, 1:Nbath, :, :]
    Q = nothing
    if quad
        vq = _real_values(_read_values(joinpath(dir, "quad.dat")))
        Qfull = zeros(length(vq) ÷ 9, 3, 3)
        c = 1
        for k in 1:size(Qfull, 1), i in 1:3, j in 1:3
            Qfull[k, i, j] = vq[c]; c += 1
        end
        Q = Qfull[1:Nbath, :, :]
    end
    return A, J, Q
end

const C_DD_13C = 14.617414

const JCUT_DEFAULT = 1e-5

jcut_from_distance(rc::Real; C::Real=C_DD_13C) = C / rc^3

function truncate_bath_couplings(model::SpinModel, jcut::Real=JCUT_DEFAULT)
    P = model.J
    keep = [0.5 * norm(@view P.T[:, :, p]) >= jcut for p in 1:npairs(P)]
    J = BathPairs(P.l[keep], P.k[keep], P.T[:, :, keep])
    m = SpinModel(model.ss, model.we, model.wb, model.A, J, model.Q, model.D, model.E,
                  model.alpha, model.beta, model.puredeph, model.quad)
    return m, count(keep), npairs(P) - count(keep)
end
