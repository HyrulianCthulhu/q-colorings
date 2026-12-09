# NumericalAnalysisQColorings.jl
module NumericalAnalysisQColorings

using Random

export SimpleAdjGraph,
       erdos_renyi_graph, cycle_graph, path_graph, complete_graph,
       exact_chromatic_count, exact_log_chromatic_count,
       sequential_sample_direct, sequential_sample_log, sequential_sample_neglog_prop,
       estimate_direct, estimate_log, estimate_neglog_prop,
       gibbs_step!, run_gibbs_sampler, is_proper_coloring

struct SimpleAdjGraph
    n::Int
    adj::Vector{Vector{Int}}
    kind::Symbol
end

function SimpleAdjGraph(n::Int, kind::Symbol = :custom)
    return SimpleAdjGraph(n, [Int[] for _ in 1:n], kind)
end

function add_edge!(g::SimpleAdjGraph, u::Int, v::Int)
    if u != v && !(v in g.adj[u])
        push!(g.adj[u], v)
        push!(g.adj[v], u)
    end
    return g
end

function path_graph(n::Int)
    g = SimpleAdjGraph(n, :path)
    for i in 1:(n - 1)
        add_edge!(g, i, i + 1)
    end
    return g
end

function cycle_graph(n::Int)
    g = path_graph(n)
    if n >= 3
        add_edge!(g, n, 1)
    end
    return SimpleAdjGraph(n, g.adj, :cycle)
end

function complete_graph(n::Int)
    g = SimpleAdjGraph(n, :complete)
    for i in 1:(n - 1), j in (i + 1):n
        add_edge!(g, i, j)
    end
    return g
end

function erdos_renyi_graph(n::Int, m::Int; rng::AbstractRNG = Random.default_rng())
    max_edges = n * (n - 1) ÷ 2
    target_m = clamp(m, 0, max_edges)
    g = SimpleAdjGraph(n, :random)
    possible = Tuple{Int, Int}[]
    sizehint!(possible, max_edges)
    for i in 1:(n - 1), j in (i + 1):n
        push!(possible, (i, j))
    end
    shuffle!(rng, possible)
    for idx in 1:target_m
        u, v = possible[idx]
        add_edge!(g, u, v)
    end
    return g
end

function exact_log_chromatic_count(g::SimpleAdjGraph, q::Int)
    n = g.n
    if q <= 0
        return -Inf
    end
    if g.kind == :path
        q == 1 && n > 1 && return -Inf
        return log(Float64(q)) + (n - 1) * log(Float64(q - 1))
    elseif g.kind == :cycle
        q == 1 && return -Inf
        if q == 2
            return iseven(n) ? log(2.0) : -Inf
        end
        val = (BigInt(q - 1))^n + (iseven(n) ? BigInt(q - 1) : -BigInt(q - 1))
        return val <= 0 ? -Inf : log(Float64(val))
    elseif g.kind == :complete
        q < n && return -Inf
        return sum(log(Float64(q - k)) for k in 0:(n - 1))
    end

    if n > 12
        return NaN
    end

    colors = zeros(Int, n)
    function backtrack(v::Int)::Int128
        if v > n
            return Int128(1)
        end
        total = Int128(0)
        for c in 1:q
            ok = true
            for u in g.adj[v]
                if u < v && colors[u] == c
                    ok = false
                    break
                end
            end
            if ok
                colors[v] = c
                total += backtrack(v + 1)
                colors[v] = 0
            end
        end
        return total
    end

    cnt = backtrack(1)
    return cnt == 0 ? -Inf : log(Float64(cnt))
end

function exact_chromatic_count(g::SimpleAdjGraph, q::Int)
    lp = exact_log_chromatic_count(g, q)
    isnan(lp) && return NaN
    isinf(lp) && return 0.0
    return exp(lp)
end

function sequential_sample_direct(::Type{T}, g::SimpleAdjGraph, q::Int,
                                  rng::AbstractRNG = Random.default_rng()) where {T <: AbstractFloat}
    n = g.n
    assigned = zeros(Int, n)
    used = falses(q)
    free_colors = Vector{Int}(undef, q)
    prod_val = one(T)

    @inbounds for v in 1:n
        fill!(used, false)
        for u in g.adj[v]
            cu = assigned[u]
            if cu != 0
                used[cu] = true
            end
        end
        cnt = 0
        for c in 1:q
            if !used[c]
                cnt += 1
                free_colors[cnt] = c
            end
        end
        if cnt == 0
            return zero(T)
        end
        assigned[v] = free_colors[rand(rng, 1:cnt)]
        prod_val = prod_val * T(cnt)
    end
    return prod_val
end

function sequential_sample_log(::Type{T}, g::SimpleAdjGraph, q::Int,
                               rng::AbstractRNG = Random.default_rng()) where {T <: AbstractFloat}
    n = g.n
    assigned = zeros(Int, n)
    used = falses(q)
    free_colors = Vector{Int}(undef, q)
    acc = zero(T)
    absorbed = 0

    @inbounds for v in 1:n
        fill!(used, false)
        for u in g.adj[v]
            cu = assigned[u]
            if cu != 0
                used[cu] = true
            end
        end
        cnt = 0
        for c in 1:q
            if !used[c]
                cnt += 1
                free_colors[cnt] = c
            end
        end
        if cnt == 0
            return (T(-Inf), absorbed, v - 1)
        end
        assigned[v] = free_colors[rand(rng, 1:cnt)]
        inc = T(log(Float64(cnt)))
        prev = acc
        acc = acc + inc
        if acc == prev && inc != zero(T)
            absorbed += 1
        end
    end
    return (acc, absorbed, n)
end

function sequential_sample_neglog_prop(::Type{T}, g::SimpleAdjGraph, q::Int,
                                       rng::AbstractRNG = Random.default_rng()) where {T <: AbstractFloat}
    n = g.n
    assigned = zeros(Int, n)
    used = falses(q)
    free_colors = Vector{Int}(undef, q)
    acc = zero(T)
    absorbed = 0

    @inbounds for v in 1:n
        fill!(used, false)
        for u in g.adj[v]
            cu = assigned[u]
            if cu != 0
                used[cu] = true
            end
        end
        cnt = 0
        for c in 1:q
            if !used[c]
                cnt += 1
                free_colors[cnt] = c
            end
        end
        if cnt == 0
            return (T(Inf), absorbed)
        end
        assigned[v] = free_colors[rand(rng, 1:cnt)]
        inc = T(-log(Float64(cnt) / Float64(q)))
        prev = acc
        acc = acc + inc
        if acc == prev && inc != zero(T)
            absorbed += 1
        end
    end
    return (acc, absorbed)
end

function estimate_direct(::Type{T}, g::SimpleAdjGraph, q::Int, M::Int;
                         seed::Int = 42) where {T <: AbstractFloat}
    rng = MersenneTwister(seed)
    vals = Vector{Float64}(undef, M)
    overflow_count = 0
    for m in 1:M
        w = sequential_sample_direct(T, g, q, rng)
        if isinf(w)
            overflow_count += 1
        end
        vals[m] = Float64(w)
    end
    valid = filter(!isinf, vals)
    mean_est = isempty(valid) ? Inf : sum(vals) / M
    std_est = length(valid) > 1 ? sqrt(sum((x - mean_est)^2 for x in valid) / (length(valid) - 1)) : NaN
    ci95 = isfinite(std_est) ? 1.96 * std_est / sqrt(M) : Inf
    return (mean = mean_est, ci95 = ci95, overflow_rate = overflow_count / M)
end

function estimate_log(::Type{T}, g::SimpleAdjGraph, q::Int, M::Int;
                      seed::Int = 42) where {T <: AbstractFloat}
    rng = MersenneTwister(seed)
    log_vals = Float64[]
    sizehint!(log_vals, M)
    total_absorbed = 0
    total_steps = 0

    for _ in 1:M
        s, abs_cnt, steps = sequential_sample_log(T, g, q, rng)
        total_absorbed += abs_cnt
        total_steps += steps
        if isfinite(s)
            push!(log_vals, Float64(s))
        end
    end

    if isempty(log_vals)
        return (log_mean = -Inf, ci95_log = NaN, valid_rate = 0.0, absorption_rate = 0.0)
    end

    max_s = maximum(log_vals)
    sum_exp = sum(exp(s - max_s) for s in log_vals)
    log_mean = max_s + log(sum_exp / M)

    weights = [exp(s - max_s) for s in log_vals]
    append!(weights, zeros(Float64, M - length(log_vals)))
    w_mean = sum(weights) / M
    w_std = M > 1 ? sqrt(sum((w - w_mean)^2 for w in weights) / (M - 1)) : 0.0
    rel_err = w_mean > 0 ? (1.96 * w_std / sqrt(M)) / w_mean : NaN

    return (
        log_mean = log_mean,
        ci95_log = rel_err,
        valid_rate = length(log_vals) / M,
        absorption_rate = total_steps > 0 ? total_absorbed / total_steps : 0.0
    )
end

function is_proper_coloring(g::SimpleAdjGraph, coloring::Vector{Int})
    for u in 1:g.n
        for v in g.adj[u]
            if coloring[u] == coloring[v]
                return false
            end
        end
    end
    return true
end

function gibbs_step!(coloring::Vector{Int}, g::SimpleAdjGraph, v::Int, q::Int,
                     rng::AbstractRNG = Random.default_rng())
    used = falses(q)
    @inbounds for u in g.adj[v]
        used[coloring[u]] = true
    end
    free_colors = [c for c in 1:q if !used[c]]
    old_c = coloring[v]
    new_c = free_colors[rand(rng, 1:length(free_colors))]
    coloring[v] = new_c
    return new_c != old_c
end

function run_gibbs_sampler(g::SimpleAdjGraph, q::Int, sweeps::Int;
                           systematic::Bool = false, seed::Int = 42)
    rng = MersenneTwister(seed)
    coloring = zeros(Int, g.n)
    for v in 1:g.n
        used = falses(q)
        for u in g.adj[v]
            if coloring[u] != 0
                used[coloring[u]] = true
            end
        end
        c = findfirst(!, used)
        c === nothing && error("El grafo requiere más de q=$q colores para inicialización voraz.")
        coloring[v] = c
    end

    flips = 0
    total_updates = sweeps * g.n
    for _ in 1:sweeps
        if systematic
            for v in 1:g.n
                flips += gibbs_step!(coloring, g, v, q, rng) ? 1 : 0
            end
        else
            for _ in 1:g.n
                v = rand(rng, 1:g.n)
                flips += gibbs_step!(coloring, g, v, q, rng) ? 1 : 0
            end
        end
    end
    return (coloring = coloring, flip_rate = flips / total_updates, proper = is_proper_coloring(g, coloring))
end

end # module NumericalAnalysisQColorings
