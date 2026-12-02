include(joinpath(@__DIR__, "..", "src", "dynamics.jl"))
using Test, Random

rng = Xoshiro(7)
Nb = 6
A = 100 .* randn(rng, Nb, 3, 3)
J = 5 .* randn(rng, Nb, Nb, 3, 3)
ss = [1.0; fill(0.5, Nb - 1); 1.0]
Q = zeros(Nb, 3, 3)
Q[Nb, :, :] .= [1 0 0; 0 1 0; 0 0 -2] .* 30
model = SpinModel(ss, 0.0, fill(600.0, Nb), A, J, Q, 0.0, 0.0, ComplexF64[0, 0, 1], ComplexF64[0, 1, 0], true, true)
sim = SimParams(4e-5, 50, 37, 20240)

@testset "runs" begin
    for method in (SpinLSC(), ClusterSpinLSC(0), ClusterSpinLSC(2))
        t, coh, env = run_dynamics(method, model, sim; B=8)
        @test env[1] ≈ 1
        @test all(isfinite, coh)
        @test run_dynamics(method, model, sim; B=1)[2] ≈ coh rtol = 1e-12
    end
    pulse = PulseParams(; N=2, Np=4, T_max=2e-3, dt=4e-5, n_traj=37, seed=1)
    Ts, coh, env = run_cpmg(ClusterSpinLSC(1), model, pulse)
    @test length(Ts) == 4
    @test all(isfinite, coh)
end

@testset "Ising FID" begin
    a = [300.0, 200.0, 150.0, 100.0]
    Ai = zeros(4, 3, 3)
    Ai[:, 3, 3] .= a
    ising = SpinModel(fill(0.5, 5), 0.0, zeros(4), Ai, zeros(4, 4, 3, 3), nothing, 0.0, 0.0,
                      ComplexF64[1, 0], ComplexF64[0, 1], true, false)
    t, _, env = run_dynamics(SpinLSC(), ising, SimParams(4e-5, 100, 4000, 1))
    exact = [abs(prod(cos.(2 .* a .* ti))) for ti in t]
    @test maximum(abs.(env .- exact)) < 0.05
end
