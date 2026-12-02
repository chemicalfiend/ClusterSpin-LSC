include(joinpath(@__DIR__, "..", "src", "dynamics.jl"))

Nbath = 61
A, J, _ = load_couplings(@__DIR__, Nbath)
ss = vcat(1.0, fill(0.5, 60), 1.0)
wb = vcat(fill(672.82853, 60), 193.37796)
model = SpinModel(ss, 0.0, wb, A, J, nothing, 0.0, 0.0, ComplexF64[0, 0, 1], ComplexF64[0, 1, 0], true, false)

sim = SimParams(4e-5, 200, 2000, 20240)

for (name, method) in (("lsc", SpinLSC()), ("cluster-Nc1", ClusterSpinLSC(1)))
    t, coh, env = run_dynamics(method, model, sim)
    open(joinpath(@__DIR__, "fid-$name.dat"), "w") do io
        for k in eachindex(t)
            @printf(io, "%.10g %.10g %.10g %.10g\n", t[k], env[k], real(coh[k]), imag(coh[k]))
        end
    end
end
