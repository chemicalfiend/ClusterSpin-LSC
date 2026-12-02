# Method-agnostic trajectory driver: fixed-step RK4, trajectory averaging, output.

include("params.jl")
include("utils.jl")
include("spin-mapping.jl")
include("cluster-spin-mapping.jl")

using Printf
using Base.Threads

"""Build the Hamiltonian a method runs on. Default = the canonical per-spin Hamiltonian; the cluster method overrides this to a grouped `ClusterHamiltonian`."""
system_hamiltonian(::Any, model::SpinModel) = build_hamiltonian(model)
system_hamiltonian(m::ClusterSpinLSC, model::SpinModel) =
    build_cluster_hamiltonian(model, select_cluster(model, m.Nc; force=m.force))

function _with_serial_blas(f)
    nthreads() == 1 && return f()
    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.set_num_threads(nb)
    end
end

eom!(method, dstate, state, ham, ::Nothing) = eom!(method, dstate, state, ham)

batched(::Any) = false
batched(::SpinLSC) = true
batched(::ClusterSpinLSC) = true

function sample_initial(method, prep, rngs::AbstractVector{<:AbstractRNG})
    length(rngs) == 1 || error("$(method) is not batched; use B = 1")
    return sample_initial(method, prep, rngs[1])
end

default_batch(method, n_traj::Int) = batched(method) ? clamp(cld(n_traj, nthreads()), 1, 16) : 1

function _batches(method, n_traj::Int, B::Int)
    B >= 1 || error("batch size must be ≥ 1")
    (B == 1 || batched(method)) || error("$(method) is not batched; use B = 1")
    return [((k-1)*B+1):min(k * B, n_traj) for k in 1:cld(n_traj, B)]
end

_sample_batch(method, prep, seed::Int, trajs) = sample_initial(method, prep, [Xoshiro(seed + t) for t in trajs])

_make_buffers(method, state, ham) =
    (ntuple(_ -> [zeros(ComplexF64, size(m)) for m in state], 3)..., workspace(method, ham, state))

function rk4_step!(method, state, ham, dt, buf)
    k, tmp, acc, ws = buf
    eom!(method, k, state, ham, ws)
    for i in eachindex(state); @. acc[i] = state[i] + (dt / 6) * k[i]; @. tmp[i] = state[i] + (dt / 2) * k[i]; end
    eom!(method, k, tmp, ham, ws)
    for i in eachindex(state); @. acc[i] += (dt / 3) * k[i]; @. tmp[i] = state[i] + (dt / 2) * k[i]; end
    eom!(method, k, tmp, ham, ws)
    for i in eachindex(state); @. acc[i] += (dt / 3) * k[i]; @. tmp[i] = state[i] + dt * k[i]; end
    eom!(method, k, tmp, ham, ws)
    for i in eachindex(state); @. state[i] = acc[i] + (dt / 6) * k[i]; end
    return state
end

_init_kw(psi0, obs) = (; (psi0 === nothing ? () : (; psi0))..., (obs === nothing ? () : (; obs))...)

"""Run `method` on `model` with `sim`: returns (times, coherence, envelope), where
envelope = |coherence|/|coherence(0)|. Trajectories run in batches of `B` (one batch per thread at a time; B = 1 is one trajectory per state) and are averaged. `psi0` (central pure initial state) and `obs` (central operator M, read out as Tr(ρ_c M)) default to the FID superposition and the coherence |β⟩⟨α|; "coherence" is then the trajectory average of Tr(ρ_c M)."""
function run_dynamics(method, model::SpinModel, sim::SimParams; B::Int=default_batch(method, sim.n_traj),
                      psi0=nothing, obs=nothing)
    ham = system_hamiltonian(method, model)
    prep = prepare(method, model, ham; _init_kw(psi0, obs)...)
    nt = sim.nsteps
    times = collect(0:sim.dt:nt*sim.dt)
    partial = [zeros(ComplexF64, nt + 1) for _ in 1:Threads.maxthreadid()]
    batches = _batches(method, sim.n_traj, B)
    _with_serial_blas() do
        @threads :static for trajs in batches
            p = partial[threadid()]
            state = _sample_batch(method, prep, sim.seed, trajs)
            buf = _make_buffers(method, state, ham)
            p[1] += observe(method, prep, state)
            for s in 1:nt
                rk4_step!(method, state, ham, sim.dt, buf)
                p[s+1] += observe(method, prep, state)
            end
        end
    end
    coh = sum(partial) ./ sim.n_traj
    env = abs.(coh) ./ abs(coh[1])
    return times, coh, env
end

"""Step-doubling estimate of the RK4 error in the FID envelope at `sim.dt`."""
function dt_error(method, model::SpinModel, sim::SimParams; n_traj::Int=200, B::Int=default_batch(method, n_traj),
                  psi0=nothing, obs=nothing)
    e1 = run_dynamics(method, model, SimParams(sim.dt, sim.nsteps, n_traj, sim.seed); B=B, psi0=psi0, obs=obs)[3]
    e2 = run_dynamics(method, model, SimParams(sim.dt / 2, 2sim.nsteps, n_traj, sim.seed); B=B, psi0=psi0, obs=obs)[3]
    return maximum(abs.(e1 .- e2[1:2:end]))
end

"""Advance `state` by the exact duration `T`: floor(T/dt) full RK4 steps plus one partial step of the remainder."""
function evolve!(method, state, ham, T, dt, buf)
    T <= 0 && return state
    nfull = floor(Int, T / dt + 1e-9)
    for _ in 1:nfull
        rk4_step!(method, state, ham, dt, buf)
    end
    rem = T - nfull * dt
    rem > 1e-9 * dt && rk4_step!(method, state, ham, rem, buf)
    return state
end

"""Run a symmetric CPMG-N sequence for `method` over the total-time grid: returns (T_values, coherence, envelope). Each leg is evolved exactly; the same per-trajectory seed is reused across all T so the sampling is correlated. Trajectories run in batches of `B` as in `run_dynamics`. `Ts` overrides the uniform grid. Envelope is normalized by |⟨α|ρ0_c|β⟩|."""
function run_cpmg(method, model::SpinModel, pulse::PulseParams; B::Int=default_batch(method, pulse.n_traj),
                  Ts::AbstractVector{<:Real}=pulse_times(pulse))
    ham = system_hamiltonian(method, model)
    prep = prepare(method, model, ham)
    U = qubit_flip_unitary(model.alpha, model.beta; axis=pulse.axis)
    N, dt = pulse.N, pulse.dt
    coh0 = abs(tr(central_rho0(model.alpha, model.beta) * coherence_op(model.alpha, model.beta)))
    coh = zeros(ComplexF64, length(Ts))
    batches = _batches(method, pulse.n_traj, B)
    _with_serial_blas() do
        for (ki, T) in enumerate(Ts)
            τ = T / (2N)
            partial = zeros(ComplexF64, Threads.maxthreadid())
            @threads :static for trajs in batches
                state = _sample_batch(method, prep, pulse.seed, trajs)
                buf = _make_buffers(method, state, ham)
                evolve!(method, state, ham, τ, dt, buf)
                apply_pulse!(method, state, U)
                for _ in 1:(N-1)
                    evolve!(method, state, ham, 2τ, dt, buf)
                    apply_pulse!(method, state, U)
                end
                evolve!(method, state, ham, τ, dt, buf)
                partial[threadid()] += observe(method, prep, state)
            end
            coh[ki] = sum(partial) / pulse.n_traj
        end
    end
    return Ts, coh, abs.(coh) ./ coh0
end

function write_output(path::AbstractString, times, env)
    open(path, "w") do io
        for (t, e) in zip(times, env)
            @printf(io, "%.10g %.10g\n", t, e)
        end
    end
end
