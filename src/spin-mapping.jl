# Generalized spin-LSC method: focused-W sampling, Schrödinger amplitude EOM, coherence readout (batched).

using LinearAlgebra
using Random

"""Method tag for the generalized spin-LSC (spin-mapping) method for the spin-bath Hamiltonian."""
struct SpinLSC end

gamma_w(N::Int) = (2 / N) * (sqrt(N + 1) - 1)

struct SpinLSCPrep
    dims::Vector{Int}
    gamma::Vector{Float64}
    aoff::Vector{Int}
    Vc::Matrix{ComplexF64}
    rc::Vector{Float64}
    M::Matrix{ComplexF64}
    trM::ComplexF64
end

function prepare(::SpinLSC, model::SpinModel, ham::Hamiltonian; psi0=default_psi0(model), obs=default_obs(model))
    issymmetric(ham.K) || error("mean-field K must be symmetric")
    gamma = [gamma_w(d) for d in ham.dims]
    Nc = ham.dims[1]
    size(obs) == (Nc, Nc) || error("central observable must be $Nc×$Nc")
    Vc = focus_basis(psi0)
    gc = gamma[1]
    rc = fill(sqrt(gc), Nc); rc[1] = sqrt(2 + gc)
    return SpinLSCPrep(ham.dims, gamma, amp_offsets(ham.dims), Vc, rc, Matrix{ComplexF64}(obs), tr(obs))
end

"""Focused-W sample of one trajectory's mapping amplitudes, written to row `b` of Z"""
function _sample_row!(Z::Matrix{ComplexF64}, b::Int, prep::SpinLSCPrep, rng::AbstractRNG)
    zc = prep.Vc * (prep.rc .* cis.(2π .* rand(rng, prep.dims[1])))
    Z[b, 1:prep.dims[1]] .= zc
    for i in 2:length(prep.dims)
        Ni, g, c0 = prep.dims[i], prep.gamma[i], prep.aoff[i]
        n = rand(rng, 1:Ni)
        ϕ = rand(rng, Ni)
        for m in 1:Ni
            Z[b, c0+m] = (m == n ? sqrt(2 + g) : sqrt(g)) * cis(2π * ϕ[m])
        end
    end
    return Z
end

function sample_initial(::SpinLSC, prep::SpinLSCPrep, rngs::AbstractVector{<:AbstractRNG})
    Z = zeros(ComplexF64, length(rngs), sum(prep.dims))
    for (b, rng) in enumerate(rngs)
        _sample_row!(Z, b, prep, rng)
    end
    return [Z]
end

sample_initial(m::SpinLSC, prep::SpinLSCPrep, rng::AbstractRNG) = sample_initial(m, prep, [rng])

workspace(::SpinLSC, ham::Hamiltonian, state) = MFWork(amp_offsets(ham.dims), size(state[1], 1), 3ham.N)

function eom!(::SpinLSC, dstate::Vector{Matrix{ComplexF64}}, state::Vector{Matrix{ComplexF64}},
              ham::Hamiltonian, ws::MFWork)
    Z, dZ = state[1], dstate[1]
    for j in 1:ham.N
        site_dipoles!(ws.dip, 3(j - 1), Z, ws.aoff[j], ham.dims[j], ham.ops[j].S)
    end
    batch_fields!(ws.F, ws.dip, ham.K)
    for i in 1:ham.N
        site_apply!(dZ, Z, ws.aoff[i], ham.dims[i], ham.single[i], ham.ops[i].S, ws.F, 3(i - 1))
    end
    return dstate
end

eom!(m::SpinLSC, dstate, state, ham::Hamiltonian) = eom!(m, dstate, state, ham, workspace(m, ham, state))

function observe(::SpinLSC, prep::SpinLSCPrep, state::Vector{Matrix{ComplexF64}})
    Z = state[1]
    M = prep.M
    n = size(M, 1)
    tot = zero(ComplexF64)
    @inbounds for b in axes(Z, 1)
        s = zero(ComplexF64)
        for mp in 1:n
            zmp = Z[b, mp]
            for m in 1:n
                s += conj(Z[b, m]) * M[m, mp] * zmp
            end
        end
        tot += 0.5 * s
    end
    return tot - 0.5 * prep.gamma[1] * prep.trM * size(Z, 1)
end

"""Apply an instantaneous central-spin pulse to every trajectory."""
function apply_pulse!(::SpinLSC, state::Vector{Matrix{ComplexF64}}, U::Matrix{ComplexF64})
    Z = state[1]
    n = size(U, 1)
    Z[:, 1:n] .= Z[:, 1:n] * transpose(U)
    return state
end
