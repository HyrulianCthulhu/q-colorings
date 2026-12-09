# PrecisionExperiments.jl
include("NumericalAnalysisQColorings.jl")
using .NumericalAnalysisQColorings
using Printf
using Statistics
using Random

const HAS_BENCHMARKTOOLS = try
    @eval using BenchmarkTools
    true
catch
    false
end

function run_overflow_experiment()
    println("\n=========================================================================")
    println(" EXPERIMENTO 1A: DESBORDAMIENTO (OVERFLOW) EN PRODUCTO DIRECTO")
    println("=========================================================================")
    @printf("Límites IEEE-754 -> typemax(Float16) = %.1f | typemax(Float32) = %.3e | typemax(Float64) = %.3e\n\n",
            Float64(typemax(Float16)), Float64(typemax(Float32)), typemax(Float64))

    cases = [(10, 5), (20, 10), (40, 20), (60, 31), (100, 40)]
    @printf("%-12s | %-13s | %-12s | %-12s | %-12s\n",
            "Grafo (n,q)", "Exacto P_G(q)", "Float16", "Float32", "Float64")
    println("-"^73)

    for (n, q) in cases
        g = path_graph(n)
        exact_lp = exact_log_chromatic_count(g, q)
        exact_str = exact_lp < 700 ? @sprintf("%.4e", exp(exact_lp)) : @sprintf("10^%.2f", exact_lp / log(10))

        e16 = estimate_direct(Float16, g, q, 200; seed = 10)
        e32 = estimate_direct(Float32, g, q, 200; seed = 10)
        e64 = estimate_direct(Float64, g, q, 200; seed = 10)

        s16 = isinf(e16.mean) ? "Inf16 (OVF)" : @sprintf("%.4e", e16.mean)
        s32 = isinf(e32.mean) ? "Inf32 (OVF)" : @sprintf("%.4e", e32.mean)
        s64 = @sprintf("%.4e", e64.mean)

        @printf("P_%-3d, q=%-2d  | %-13s | %-12s | %-12s | %-12s\n",
                n, q, exact_str, s16, s32, s64)
    end
end

function run_stagnation_experiment()
    println("\n=========================================================================")
    println(" EXPERIMENTO 1B: ABSORCIÓN / ESTANCAMIENTO EN SUMAS EN FLOAT16")
    println("=========================================================================")
    println("Cuando la suma parcial S en Float16 supera 128 o 256, el espaciado ULP = eps(Float16(S))")
    println("crece a 0.125 o 0.25, absorbiendo por completo sumandos pequeños (< ULP/2).\n")

    n_steps = 4000
    inc64 = -log(19.0 / 20.0)
    inc32 = Float32(inc64)
    inc16 = Float16(inc64)

    s16 = zero(Float16)
    s32 = zero(Float32)
    s64 = 0.0
    absorbed_steps = 0

    for _ in 1:n_steps
        prev = s16
        s16 = s16 + inc16
        if s16 == prev
            absorbed_steps += 1
        end
        s32 = s32 + inc32
        s64 = s64 + inc64
    end

    @printf("Suma acumulada de %d términos de -ln(19/20) ≈ %.5f:\n", n_steps, inc64)
    @printf("  - Float64 (referencia): %.6f\n", s64)
    @printf("  - Float32             : %.6f  (error rel = %.2e)\n", Float64(s32), abs(Float64(s32) - s64) / s64)
    @printf("  - Float16             : %.6f  (error rel = %.2e | estancado en %d/%d pasos = %.1f%%)\n\n",
            Float64(s16), abs(Float64(s16) - s64) / s64, absorbed_steps, n_steps, 100 * absorbed_steps / n_steps)

    g = erdos_renyi_graph(150, 180; rng = MersenneTwister(123))
    q = 12
    M = 1000
    r16 = estimate_log(Float16, g, q, M; seed = 77)
    r32 = estimate_log(Float32, g, q, M; seed = 77)
    r64 = estimate_log(Float64, g, q, M; seed = 77)

    @printf("Estimador logarítmico ln(P_G(q)) en grafo aleatorio (n=150, m=180, q=%d, M=%d):\n", q, M)
    @printf("  - Float64: ln(P) = %.6f ± %.4f (IC 95%%)\n", r64.log_mean, r64.ci95_log)
    @printf("  - Float32: ln(P) = %.6f | error redondeo vs Float64 = %.2e\n",
            r32.log_mean, abs(r32.log_mean - r64.log_mean) / abs(r64.log_mean))
    @printf("  - Float16: ln(P) = %.6f | error redondeo vs Float64 = %.2e (pasos absorbidos = %.1f%%)\n",
            r16.log_mean, abs(r16.log_mean - r64.log_mean) / abs(r64.log_mean), 100 * r16.absorption_rate)
end

function run_error_decomposition_experiment()
    println("\n=========================================================================")
    println(" EXPERIMENTO 1C: ERROR DE REDONDEO VS. ERROR MONTE CARLO (GRAFO EXACTO)")
    println("=========================================================================")
    g = erdos_renyi_graph(12, 22; rng = MersenneTwister(2026))
    q = 4
    M = 5000
    exact_lp = exact_log_chromatic_count(g, q)
    exact_p = exp(exact_lp)

    r16 = estimate_log(Float16, g, q, M; seed = 99)
    r32 = estimate_log(Float32, g, q, M; seed = 99)
    r64 = estimate_log(Float64, g, q, M; seed = 99)

    @printf("Grafo aleatorio n=12, m=22, q=%d | Valor exacto P_G(%d) = %.0f (ln = %.6f)\n\n", q, q, exact_p, exact_lp)
    @printf("%-10s | %-12s | %-16s | %-18s | %-12s\n",
            "Tipo", "ln(P) est.", "Err. Redondeo", "Err. Total vs Exacto", "Margen 95%")
    println("-"^78)
    for (name, res) in [("Float16", r16), ("Float32", r32), ("Float64", r64)]
        err_round = abs(res.log_mean - r64.log_mean) / abs(r64.log_mean)
        err_total = abs(exp(res.log_mean) - exact_p) / exact_p
        @printf("%-10s | %-12.6f | %-16.2e | %-18.4f | ±%-11.4f\n",
                name, res.log_mean, err_round, err_total, res.ci95_log)
    end
end

function run_benchmarks()
    println("\n=========================================================================")
    println(" EXPERIMENTO 1D: BENCHMARKS DE RENDIMIENTO POR PRECISIÓN")
    println("=========================================================================")
    g = erdos_renyi_graph(100, 300; rng = MersenneTwister(55))
    q = 15
    M = 1000

    for (name, T) in [("Float16", Float16), ("Float32", Float32), ("Float64", Float64)]
        if HAS_BENCHMARKTOOLS
            b = @benchmark estimate_log($T, $g, $q, $M; seed = 1) samples=15 seconds=10
            t_min = minimum(b).time / 1e6
            t_med = median(b).time / 1e6
            t_mean = mean(b).time / 1e6
            t_std = std(b).time / 1e6
            @printf("%-8s (M=%d, n=100): min = %6.2f ms | mediana = %6.2f ms | media = %6.2f ± %5.2f ms\n",
                    name, M, t_min, t_med, t_mean, t_std)
        else
            estimate_log(T, g, q, 10; seed = 1)
            times = [(@timed estimate_log(T, g, q, M; seed = k)).time * 1e3 for k in 1:10]
            @printf("%-8s (M=%d, n=100): min = %6.2f ms | mediana = %6.2f ms | media = %6.2f ± %5.2f ms\n",
                    name, M, minimum(times), median(times), mean(times), std(times))
        end
    end
end

function main_precision()
    run_overflow_experiment()
    run_stagnation_experiment()
    run_error_decomposition_experiment()
    run_benchmarks()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_precision()
end
