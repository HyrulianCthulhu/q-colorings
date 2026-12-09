# LinearRegressionAnalysis.jl
include("NumericalAnalysisQColorings.jl")
using .NumericalAnalysisQColorings
using LinearAlgebra
using Statistics
using Printf
using Random

"""
    ols_linear_fit(x, y)

Ajusta y = α * x + β por Mínimos Cuadrados Ordinarios usando Factorización QR
y reporta pendiente α, intercepto β, coeficiente R², error estándar de α e IC 95%.
"""
function ols_linear_fit(x::Vector{Float64}, y::Vector{Float64})
    k = length(x)
    @assert k == length(y) && k >= 3 "Se requieren al menos 3 puntos para regresión lineal."

    A = hcat(x, ones(Float64, k))
    F = qr(A)
    coeffs = F.R \ (Matrix(F.Q)' * y)
    α, β = coeffs[1], coeffs[2]

    y_hat = A * coeffs
    residuals = y .- y_hat
    sse = sum(residuals .^ 2)
    sst = sum((y .- mean(y)) .^ 2)
    r2 = sst > 0 ? 1.0 - sse / sst : 1.0

    s2 = sse / (k - 2)
    sxx = sum((x .- mean(x)) .^ 2)
    se_alpha = sqrt(s2 / sxx)
    ci95_alpha = 2.365 * se_alpha
    cond_ata = cond(A' * A)

    return (
        alpha = α,
        beta = β,
        r2 = r2,
        se_alpha = se_alpha,
        ci95_alpha = ci95_alpha,
        cond_normal = cond_ata,
        y_hat = y_hat
    )
end

function run_mc_convergence_regression()
    println("\n=========================================================================")
    println(" EXPERIMENTO 2A: REGRESIÓN LOG-LOG DE CONVERGENCIA MONTE CARLO")
    println(" Modelo: log10(RMSE_rel) = α * log10(M) + β  (Teoría: α = -0.50)")
    println("=========================================================================")

    g = erdos_renyi_graph(12, 20; rng = MersenneTwister(314))
    q = 4
    exact_p = exact_chromatic_count(g, q)

    M_grid = [50, 100, 250, 500, 1000, 2500, 5000, 10000]
    repetitions = 30
    rmse_rel = Float64[]

    @printf("%-10s | %-16s | %-16s | %-16s\n",
            "Muestras M", "RMSE Relativo", "log10(M)", "log10(RMSE_rel)")
    println("-"^66)

    for M in M_grid
        sq_errors = Float64[]
        for rep in 1:repetitions
            est = estimate_log(Float64, g, q, M; seed = 1000 * rep + M)
            p_hat = exp(est.log_mean)
            push!(sq_errors, ((p_hat - exact_p) / exact_p)^2)
        end
        err = sqrt(mean(sq_errors))
        push!(rmse_rel, err)
        @printf("%-10d | %-16.6f | %-16.4f | %-16.4f\n",
                M, err, log10(Float64(M)), log10(err))
    end

    x = log10.(Float64.(M_grid))
    y = log10.(rmse_rel)
    fit = ols_linear_fit(x, y)

    println("\nResultados del ajuste por Mínimos Cuadrados:")
    @printf("  - Pendiente empírica α  = %.4f ± %.4f (IC 95%%) | Valor teórico = -0.5000\n",
            fit.alpha, fit.ci95_alpha)
    @printf("  - Intercepto β          = %.4f\n", fit.beta)
    @printf("  - Coeficiente R²        = %.4f\n", fit.r2)
    @printf("  - Condición κ(XᵀX)      = %.2f\n", fit.cond_normal)

    open("resultados_convergencia.csv", "w") do io
        println(io, "M,rmse_rel,log10_M,log10_rmse,log10_rmse_ajustado")
        for i in eachindex(M_grid)
            @printf(io, "%d,%.8f,%.6f,%.6f,%.6f\n",
                    M_grid[i], rmse_rel[i], x[i], y[i], fit.y_hat[i])
        end
    end
    println("  -> Datos exportados a 'resultados_convergencia.csv'")
end

function run_scalability_regression()
    println("\n=========================================================================")
    println(" EXPERIMENTO 2B: REGRESIÓN LOG-LOG DE ESCALABILIDAD TEMPORAL")
    println(" Modelo: log10(Tiempo_ms) = γ * log10(n) + δ")
    println("=========================================================================")

    n_grid = [20, 40, 60, 80, 100, 120, 150]
    q = 15
    M = 400
    times_ms = Float64[]

    g_warm = erdos_renyi_graph(15, 25; rng = MersenneTwister(1))
    estimate_log(Float64, g_warm, q, 20; seed = 1)

    @printf("%-10s | %-10s | %-16s | %-16s\n",
            "Vértices n", "Aristas m", "Tiempo medio (ms)", "log10(Tiempo)")
    println("-"^62)

    for n in n_grid
        m = round(Int, 0.15 * n * (n - 1) / 2)
        g = erdos_renyi_graph(n, m; rng = MersenneTwister(500 + n))
        t_runs = [(@timed estimate_log(Float64, g, q, M; seed = k)).time * 1e3 for k in 1:5]
        t_med = median(t_runs)
        push!(times_ms, t_med)
        @printf("%-10d | %-10d | %-17.3f | %-16.4f\n",
                n, m, t_med, log10(t_med))
    end

    x = log10.(Float64.(n_grid))
    y = log10.(times_ms)
    fit = ols_linear_fit(x, y)

    println("\nResultados del ajuste de complejidad empírica:")
    @printf("  - Exponente empírico γ  = %.4f ± %.4f (t ∝ n^%.2f)\n",
            fit.alpha, fit.ci95_alpha, fit.alpha)
    @printf("  - Coeficiente R²        = %.4f\n", fit.r2)

    open("resultados_escalabilidad.csv", "w") do io
        println(io, "n,tiempo_ms,log10_n,log10_t,log10_t_ajustado")
        for i in eachindex(n_grid)
            @printf(io, "%d,%.6f,%.6f,%.6f,%.6f\n",
                    n_grid[i], times_ms[i], x[i], y[i], fit.y_hat[i])
        end
    end
    println("  -> Datos exportados a 'resultados_escalabilidad.csv'")
end

function run_chromatic_polynomial_lls()
    println("\n=========================================================================")
    println(" EXPERIMENTO 2C: AJUSTE DEL POLINOMIO CROMÁTICO P_G(q) POR MÍNIMOS CUADRADOS")
    println(" Comparación: Factorización QR vs. Ecuaciones Normales (VᵀV c = Vᵀy)")
    println("=========================================================================")

    n = 5
    g = cycle_graph(n)
    c_exact = [4.0, -10.0, 10.0, -5.0, 1.0]

    q_vals = collect(3:14)
    y_noisy = Float64[]
    for q in q_vals
        est = estimate_log(Float64, g, q, 2500; seed = 700 + q)
        push!(y_noisy, exp(est.log_mean))
    end

    V = [Float64(q)^j for q in q_vals, j in 1:n]

    F = qr(V)
    c_qr = F.R \ (Matrix(F.Q)' * y_noisy)
    c_norm = (V' * V) \ (V' * y_noisy)

    @printf("Condicionamiento κ(V) = %.3e  vs.  κ(VᵀV) = %.3e (κ(V)²)\n\n", cond(V), cond(V' * V))
    @printf("%-12s | %-14s | %-14s | %-14s\n",
            "Coeficiente", "Exacto C_5", "Ajuste QR", "Ec. Normales")
    println("-"^62)
    for j in 1:n
        @printf("c_%d (q^%d)    | %-14.4f | %-14.4f | %-14.4f\n",
                j, j, c_exact[j], c_qr[j], c_norm[j])
    end
end

function main_regression()
    run_mc_convergence_regression()
    run_scalability_regression()
    run_chromatic_polynomial_lls()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_regression()
end
