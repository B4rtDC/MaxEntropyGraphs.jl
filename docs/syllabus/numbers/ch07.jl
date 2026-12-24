# Numbers of chapter 7: solving the equations
include("common.jl")
using LinearAlgebra
const Gr = Graphs

# ---- the UBCM in classes: k = degree of a class, n = its number of nodes ---------------------------------
probabilities(θ) = [1 / (1 + exp(a + b)) for a in θ, b in θ]
partners(n) = n' .- I(length(n))                                              # how many nodes of class d a node of class c can link to
expected(θ, n) = vec(sum(probabilities(θ) .* partners(n), dims=2))
"Minus the derivative of the expected degrees: J[c, d] = -∂⟨k_c⟩/∂θ_d"
function slopes(θ, n)
    v = probabilities(θ) .* (1 .- probabilities(θ)) .* partners(n)
    return v + Diagonal(vec(sum(v, dims=2)))
end
likelihood(θ, k, n) = -sum(n .* k .* θ) - sum(log1p(exp(-θ[c] - θ[d])) * n[c] * (n[d] - (c == d)) / 2 for c in eachindex(θ), d in eachindex(θ))
chunglu(k, n) = -log.(k ./ sqrt(sum(n .* k)))
residual(θ, k, n) = maximum(abs, expected(θ, n) ./ k .- 1)
recipe(θ, k, n) = θ .+ log.(expected(θ, n) ./ k)

"Largest relative residual after 0, 1, 2, ... iterations of each method, until it is below `stop`"
function histories(k, n; stop=1e-10, limit=1000)
    run(step) = (θ = chunglu(k, n); h = [residual(θ, k, n)]; while h[end] > stop && length(h) <= limit; θ = step(θ); push!(h, residual(θ, k, n)); end; h)
    points, changes = Vector{Float64}[], Vector{Float64}[]
    function anderson(θ)                                                       # memory of 5 earlier points
        new = recipe(θ, k, n); push!(points, new); push!(changes, new .- θ)
        length(points) > 6 && (popfirst!(points); popfirst!(changes))
        length(points) == 1 && return new
        Δc = reduce(hcat, diff(changes)); Δp = reduce(hcat, diff(points))
        return new .- Δp * (pinv(Δc; rtol=1e-10) * changes[end])
    end
    return (plain = run(θ -> recipe(θ, k, n)), damped = run(θ -> (θ .+ recipe(θ, k, n)) ./ 2), anderson = run(anderson),
            newton = run(θ -> θ .+ slopes(θ, n) \ (expected(θ, n) .- k)))
end
"Eigenvalues of the derivative of the fixed-point recipe at the solution, for the system of all nodes"
function recipe_eigenvalues(m)
    θ = m.θᵣ[m.dᵣ_ind]
    C = slopes(θ, ones(Int, length(θ)))                                        # one node per class: the covariance matrix
    D = Diagonal(1 ./ sqrt.(m.d))
    return 1 .- eigvals(Symmetric(D * C * D))
end

numbers("ch07") do
    # the maximum in the figure with the contour lines: the path of five nodes, whose coordinates are typed
    let u = UBCM(Graphs.path_graph(5)); solve_model!(u, ftol=1e-12)
        θ = u.θᵣ[u.dᵣ_ind]; @assert round.((θ[1], θ[2]), digits=3) == (1.223, -0.408)
    end
    # ---- the hook: three solvers on the DECM of the rhesus macaques ---------------------------------------
    W = rhesus()
    runs = Dict(:BFGS => DECM(W), :Newton => DECM(W), :fixedpoint => DECM(W))
    solve_model!(runs[:BFGS], method=:BFGS, analytical_gradient=true)
    solve_model!(runs[:Newton], method=:Newton)
    solve_model!(runs[:fixedpoint], method=:fixedpoint)
    βout(m, i) = -log(m.yᵣ_out[m.dᵣ_ind[i]]); βin(m, i) = -log(m.yᵣ_in[m.dᵣ_ind[i]])
    node = only(findall(runs[:BFGS].s_out .== runs[:BFGS].d_out))              # the only node with strength = degree
    @assert node == 4 && isempty(findall(runs[:BFGS].s_in .== runs[:BFGS].d_in))
    for (name, m) in runs
        val!("rhesus-beta4-$name", βout(m, 4); digits=1)
        val!("rhesus-beta2-$name", βout(m, 2); digits=3)
        val!("rhesus-betain1-$name", βin(m, 1); digits=3)
        val!("rhesus-diff-$name", βout(m, 4) - βout(m, 2); digits=1)
        val!("rhesus-inv-$name", βout(m, 2) + βin(m, 1); digits=5)
        val!("rhesus-res-$name", texsci(constraint_residual(m, relative=true); digits=0))
    end
    largest = maximum(maximum(abs, Ŵ(m) - Ŵ(runs[:BFGS])) for m in values(runs))
    @assert largest < 1e-6
    val!("rhesus-dW", texsci(largest))
    val!("rhesus-maxW", maximum(Ŵ(runs[:BFGS])); digits=1)
    H = MaxEntropyGraphs.ForwardDiff.hessian(t -> -L_DECM_reduced(t, (getfield(runs[:BFGS], f) for f in (:dᵣ_out, :dᵣ_in, :sᵣ_out, :sᵣ_in, :f))...), runs[:BFGS].θᵣ)
    e = sort(abs.(eigvals(Symmetric(H)))); e ./= e[end]
    @assert count(<(1e-12), e) == 3 && length(e) == 64                         # two shifts and one parameter at infinity
    val!("rhesus-ev3", texsci(e[3]; digits=0)); val!("rhesus-ev4", texsci(e[4]; digits=0))

    # ---- karate club: size of the problem and quality of the first guess -----------------------------------
    karate_model = UBCM(karate()); _, solution = solve_model!(karate_model)
    k, n = karate_model.dᵣ, karate_model.f
    @assert (sum(n), length(n), maximum(k), Gr.ne(karate()), n[k .== 2]) == (34, 11, 17, 78, [11])
    val!("karate-guess-hub", expected(chunglu(k, n), n)[argmax(k)]; digits=1)
    val!("karate-guess-leaf", expected(chunglu(k, n), n)[argmin(k)]; digits=2)
    @assert minimum(k) == 1
    val!("karate-package-its", solution.iterations)

    # ---- path of five nodes, by hand -----------------------------------------------------------------------
    kp, np = [1, 2], [2, 3]
    path = UBCM(Gr.path_graph(5)); solve_model!(path, ftol=1e-13)
    u = 1 + cbrt(2)
    exact = [1.5 * log(u), -0.5 * log(u)]
    @assert path.dᵣ == kp && path.f == np && maximum(abs, path.θᵣ .- exact) < 1e-12 && residual(exact, kp, np) < 1e-14
    val!("path-1", exact[1]; digits=3); val!("path-2", exact[2]; digits=3)
    P = probabilities(exact); val!("path-p11", P[1, 1]; digits=3); val!("path-p12", P[1, 2]; digits=3); val!("path-p22", P[2, 2]; digits=3)
    @assert P[1, 1] ≈ 1 / (u^3 + 1) && P[1, 2] ≈ 1 / (u + 1) && P[2, 2] ≈ u / (u + 1)
    θ0 = chunglu(kp, np)
    @assert probabilities(θ0) ≈ [1/9 1/5; 1/5 1/3] && expected(θ0, np) ≈ [32/45, 16/15]
    @assert slopes(θ0, np) ≈ [16/81+12/25 12/25; 8/25 8/25+8/9]
    val!("path-guess-1", θ0[1]; digits=3); val!("path-guess-2", θ0[2]; digits=3)
    S = slopes(θ0, np)
    foreach(((name, x),) -> val!("path-slope-$name", x; digits=3), (("11", S[1, 1]), ("22", S[2, 2])))
    newton1 = θ0 .+ S \ (expected(θ0, np) .- kp); recipe1 = recipe(θ0, kp, np)
    val!("path-newton-1", newton1[1]; digits=3); val!("path-newton-2", newton1[2]; digits=3)
    val!("path-recipe-1", recipe1[1]; digits=3); val!("path-recipe-2", recipe1[2]; digits=3)
    newton2 = newton1 .+ slopes(newton1, np) \ (expected(newton1, np) .- kp)
    val!("path-newton2-err", texsci(maximum(abs, newton2 .- exact); digits=0)); val!("path-newton1-err", maximum(abs, newton1 .- exact); digits=3)

    # ---- size of the reduced system --------------------------------------------------------------------------
    for (name, m, full) in (("karate", karate_model, 34), ("food-dbcm", DBCM(chesapeake()), 78), ("food-rbcm", RBCM(chesapeake()), 117),
                            ("club", BiCM(corporateclub()), 40), ("rhesus-dbcm", DBCM(rhesus_binary()), 32), ("rhesus-uecm", UECM(rhesus_undirected()), 32))
        val!("full-$name", full); val!("reduced-$name", length(m.θᵣ))
    end

    # ---- convergence of the methods: karate club and a sparse network with hubs --------------------------------
    sparse_model = UBCM(Gr.barabasi_albert(1000, 3, rng=Xoshiro(1))); solve_model!(sparse_model, ftol=1e-12)
    for (name, m) in (("karate", karate_model), ("sparse", sparse_model))
        h = histories(m.dᵣ, m.f)
        for method in keys(h)
            table!("$name-$method", (t = collect(0:length(h[method])-1), r = h[method]))
            val!("its-$name-$method", length(h[method]) - 1)
        end
        λ = recipe_eigenvalues(m)
        @assert all(x -> -1 < x < 1, λ)                                        # theorem on the convergence of the recipe
        θ = 3 .* randn(Xoshiro(1), length(m.θᵣ)); L = [L_UBCM_reduced(θ, m.dᵣ, m.f)]                         # half steps never go down
        for _ in 1:50
            θ .= (θ .+ UBCM_reduced_iter!(copy(θ), m.dᵣ, m.f, zero(θ), zero(θ))) ./ 2; push!(L, L_UBCM_reduced(θ, m.dᵣ, m.f))
        end
        @assert all(diff(L) .>= -1e-9)
        val!("$name-eig-min", minimum(λ)); val!("$name-eig-max", maximum(λ))
    end
    val!("sparse-eig-half", (1 + minimum(recipe_eigenvalues(sparse_model))) / 2); val!("karate-eig-half", (1 + maximum(recipe_eigenvalues(karate_model))) / 2)
    val!("sparse-links", Gr.ne(sparse_model.G)); val!("sparse-kmax", maximum(sparse_model.d))
    val!("sparse-digit", ceil(Int, log(10) / -log(-minimum(recipe_eigenvalues(sparse_model)))))
    dense = UBCM(Gr.erdos_renyi(100, 0.9, rng=Xoshiro(2))); solve_model!(dense, ftol=1e-12)
    val!("dense-eig-max", maximum(recipe_eigenvalues(dense)))
    @assert all(x -> -1 < x < 1, recipe_eigenvalues(dense))

    # ---- integer weights: the recipe leaves the domain, block coordinate ascent does not ------------------------
    U = rhesus_undirected(); m = UECM(U); c = length(m.dᵣ)
    θ = initial_guess(m)
    after = copy(UECM_reduced_iter!(θ, m.dᵣ, m.sᵣ, m.f, zeros(c), zeros(c), zeros(2c), m.nz))
    @assert all(<(0), after[c+1:end]) && all(>(0), θ[c+1:end])
    val!("uecm-first-min", minimum(after[c+1:end]); digits=1); val!("uecm-first-max", maximum(after[c+1:end]); digits=1)
    for factor in (1, 10, 100)
        m = UECM(SimpleWeightedGraphs.SimpleWeightedGraph(factor .* Matrix(Gr.weights(U))))
        _, s = solve_model!(m, method=:fixedpoint, maxiters=20_000)
        val!("uecm-its-$factor", s.iterations); factor == 1 && val!("uecm-res", texsci(constraint_residual(m, relative=true); digits=0))
    end
    # very large weights: the optimiser alone reports success for a wrong solution
    m = UECM(SimpleWeightedGraphs.SimpleWeightedGraph(1e7 .* Matrix(Gr.weights(U))))
    let O = MaxEntropyGraphs.Optimization, u = length(m.dᵣ), x = zeros(u), y = zeros(u)
        gradient!(G, θ, p) = MaxEntropyGraphs.∇L_UECM_reduced_minus!(G, θ, m.dᵣ, m.sᵣ, m.f, x, y, u)
        f = O.OptimizationFunction((θ, p) -> -L_UECM_reduced(θ, m.dᵣ, m.sᵣ, m.f, u), O.AutoZygote(); grad=gradient!)
        lower = [fill(-Inf, u); [n > 1 ? 1e-10 : -Inf for n in m.f]]
        s = O.solve(O.OptimizationProblem(f, initial_guess(m); lb=lower, ub=fill(Inf, 2u)), MaxEntropyGraphs.backtracking_optimization_methods[:BFGS]; maxiters=1000)
        @assert O.SciMLBase.successful_retcode(s.retcode)
        m.θᵣ .= s.u; m.status[:params_computed] = true
    end
    @assert constraint_residual(m, relative=true) > 2     # "wrong by several times"
    val!("uecm-wrong", constraint_residual(m, relative=true); digits=1); val!("uecm-L-bfgs", L_UECM_reduced(m); digits=0)
    _, s = solve_model!(m, method=:Newton)
    val!("uecm-L-newton", L_UECM_reduced(m); digits=0)
    val!("uecm-newton", texsci(constraint_residual(m, relative=true); digits=0))
    solve_model!(m, method=:BFGS, analytical_gradient=true)                                  # the package checks and repeats
    @assert constraint_residual(m, relative=true) < 1e-5
    val!("uecm-scaled", texsci(constraint_residual(m, relative=true); digits=0))
    # one-parameter example: all pairs have the mean weight 9
    y = 0.5; @assert 0.5^2 / (1 - 0.5^2) ≈ 1/3 && y * 9 / (1/3) == 13.5

    # ---- shifts that change nothing: number per model, from the rank of the constraints ---------------------------
    rng = Xoshiro(1); N = 5
    undirected(w) = (A = zeros(Int, N, N); foreach(i -> foreach(j -> A[i, j] = A[j, i] = rand(rng, 0:w), i+1:N), 1:N); A)
    directed(w) = (A = rand(rng, 0:w, N, N); A[diagind(A)] .= 0; A)
    rows(A) = vec(sum(A, dims=2)); cols(A) = vec(sum(A, dims=1))
    both(A) = (A .> 0) .& (A' .> 0)
    bip() = rand(rng, 0:1, 4, 5)
    shifts(constraints, draw) = (X = reduce(hcat, [Float64.(constraints(draw())) for _ in 1:400]); X .-= X[:, 1]; size(X, 1) - rank(X))
    counts = (UBCM = shifts(rows, () -> undirected(1)), DBCM = shifts(A -> [rows(A); cols(A)], () -> directed(1)),
              RBCM = shifts(A -> [rows(A .* .!both(A)); cols(A .* .!both(A)); rows(both(A))], () -> directed(1)),
              BiCM = shifts(A -> [rows(A); cols(A)], bip), DBiCM = shifts(((A, B),) -> [rows(A); cols(A); rows(B); cols(B)], () -> (bip(), bip())),
              UECM = shifts(A -> [rows(A .> 0); rows(A)], () -> undirected(3)),
              DECM = shifts(A -> [rows(A .> 0); cols(A .> 0); rows(A); cols(A)], () -> directed(3)),
              CReM = shifts(rows, () -> undirected(3)), DCReM = shifts(A -> [rows(A); cols(A)], () -> directed(3)),
              CRWCM = shifts(A -> [rows(A .* .!both(A)); cols(A .* .!both(A)); rows(A .* both(A)); cols(A .* both(A))], () -> directed(3)))
    println(counts)
    @assert counts == (UBCM=0, DBCM=1, RBCM=1, BiCM=1, DBiCM=2, UECM=0, DECM=2, CReM=0, DCReM=1, CRWCM=2)
    # CReM on a given topology, a square: one shift (exercise)
    square = [0 1 0 1; 1 0 1 0; 0 1 0 1; 1 0 1 0]
    @assert shifts(rows, () -> (w = rand(rng, 1:9, 4, 4); w = w + w'; w .* square)) == 1

    # ---- food web: the shift between two solvers, and the eigenvalues ----------------------------------------------
    a, b = DBCM(chesapeake()), DBCM(chesapeake()); solve_model!(a); solve_model!(b, method=:BFGS)
    α(m, i) = -log(m.xᵣ[m.dᵣ_ind[i]]); β(m, i) = -log(m.yᵣ[m.dᵣ_ind[i]])
    @assert (a.d_out[1], a.d_in[1], a.d_out[36], a.d_in[36]) == (10, 1, 2, 29)
    for (name, m) in (("fp", a), ("bfgs", b))
        val!("food-alpha1-$name", α(m, 1); digits=4); val!("food-alpha36-$name", α(m, 36); digits=4); val!("food-beta36-$name", β(m, 36); digits=4)
        val!("food-sum-$name", α(m, 1) + β(m, 36); digits=4); val!("food-diff-$name", α(m, 36) - α(m, 1); digits=4)
        val!("food-p-$name", Ĝ(m)[1, 36]; digits=4)
    end
    shift = filter(isfinite, b.θᵣ .- a.θᵣ); live = isfinite.(b.θᵣ); U1 = length(a.xᵣ)
    s1 = filter(isfinite, b.θᵣ[1:U1] .- a.θᵣ[1:U1]); s2 = filter(isfinite, b.θᵣ[U1+1:end] .- a.θᵣ[U1+1:end])
    @assert maximum(s1) - minimum(s1) < 1e-6 && maximum(abs, s1[1] .+ s2) < 1e-6
    val!("food-shift", s1[1]; digits=4)
    val!("food-dP", texsci(maximum(abs, Ĝ(a) - Ĝ(b)); digits=0))
    V = Ĝ(a) .* (1 .- Ĝ(a)); C = [Diagonal(rows(V)) V; V' Diagonal(cols(V))]
    use = findall(!iszero, [a.d_out; a.d_in]); zeros_ = 78 - length(use)
    e = eigvals(Symmetric(C[use, use]))
    @assert count(x -> abs(x) < 1e-10, e) == 1
    val!("food-zeros", zeros_); val!("food-live", length(use)); val!("food-count", length(use) - 1)
    val!("food-ev1", texsci(abs(e[1]); digits=0)); val!("food-ev2", e[2]; digits=2); val!("food-evmax", e[end]; digits=1)
    val!("food-out0", count(iszero, a.d_out)); val!("food-in0", count(iszero, a.d_in))

    # ---- no finite solution: a wheel of ten nodes ------------------------------------------------------------------
    wheel = Gr.wheel_graph(10)
    @assert sort(Gr.degree(wheel)) == [fill(3, 9); 9]
    for (name, tol) in (("2", 1e-2), ("4", 1e-4), ("6", 1e-6), ("8", 1e-8), ("10", 1e-10))
        m = UBCM(wheel); solve_model!(m, ftol=tol)
        val!("wheel-rim-$name", m.θᵣ[1]; digits=4); val!("wheel-hub-$name", m.θᵣ[2]; digits=1)
        val!("wheel-res-$name", texsci(constraint_residual(m, relative=true); digits=0))
        val!("wheel-L-$name", L_UBCM_reduced(m); digits=4)
        p = MaxEntropyGraphs.A(m, 2, 3); val!("wheel-p-$name", p; digits=4)
    end
    limit = 36 * (0.25 * log(0.25) + 0.75 * log(0.75))                         # 36 pairs of rim nodes with p = 1/4
    val!("wheel-L", limit; digits=4); val!("wheel-rim", log(3) / 2; digits=4)
    m = UBCM(wheel); solve_model!(m, ftol=1e-10); @assert abs(L_UBCM_reduced(m) - limit) < 1e-6 && abs(m.θᵣ[1] - log(3)/2) < 1e-6
    # a nested network: the fixed-point method and BFGS give an error, a larger tolerance a usable solution
    nested = Gr.SimpleGraph(40); for i in 1:40, j in i+1:40; i + j > 40 && Gr.add_edge!(nested, i, j); end
    for method in (:fixedpoint, :BFGS)
        failed = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            try solve_model!(UBCM(nested); method); false catch e; e isa MaxEntropyGraphs.ConvergenceError end
        end
        @assert failed
    end
    m = UBCM(nested); solve_model!(m, ftol=1e-3)
    val!("nested-res", texsci(constraint_residual(m, relative=true); digits=0))
    # triangle with a tail at each corner (exercise): 3 links certain, 3 impossible, the other nine 1/3
    corner = Gr.SimpleGraph(6); foreach(((i, j),) -> Gr.add_edge!(corner, i, j), ((1, 2), (1, 3), (2, 3), (1, 4), (2, 5), (3, 6)))
    m = UBCM(corner); solve_model!(m, method=:BFGS); G6 = Ĝ(m); cL = 9 * (log(1/3) / 3 + 2log(2/3) / 3)
    @assert G6[1, 2] > 1 - 1e-6 && G6[4, 5] < 1e-6 && all(abs.(G6[1:3, 4:6] .- 1/3) .< 1e-6) && abs(L_UBCM_reduced(m) - cL) < 1e-5
    val!("corner-L", cL; digits=2)
    for (name, tol) in (("4", 1e-4), ("8", 1e-8))
        m = UBCM(corner); solve_model!(m, method=:BFGS, g_tol=tol)
        val!("corner-1-$name", m.θᵣ[1]; digits=1); val!("corner-3-$name", m.θᵣ[2]; digits=1); val!("corner-sum-$name", m.θᵣ[1] + m.θᵣ[2]; digits=3)
    end

    # ---- tolerance, residual and metric: karate club -----------------------------------------------------------------
    best = UBCM(karate()); solve_model!(best, ftol=1e-13); T = metric_mean(best, triangles); val!("karate-T", T; digits=4)
    for (name, tol) in (("1", 1e-1), ("2", 1e-2), ("4", 1e-4), ("6", 1e-6), ("8", 1e-8))
        m = UBCM(karate()); _, s = solve_model!(m, ftol=tol)
        val!("tol$name-its", s.iterations); val!("tol$name-rel", texsci(constraint_residual(m, relative=true); digits=0))
        val!("tol$name-abs", texsci(constraint_residual(m); digits=0)); val!("tol$name-T", metric_mean(m, triangles); digits=4)
    end
    @assert last.(filter(v -> first(v) in ("tol6-T", "tol8-T", "karate-T"), VALUES)) |> allequal
    # the likelihood is flat near its maximum
    for (name, tol) in (("4", 1e-4), ("6", 1e-6))
        m = UBCM(karate()); solve_model!(m, method=:BFGS, analytical_gradient=true, reltol=tol)
        r = expected(m.θᵣ, m.f) .- m.dᵣ; ΔL = L_UBCM_reduced(best) - L_UBCM_reduced(m)
        full = slopes(best.θᵣ[best.dᵣ_ind], ones(Int, 34)); quadratic = 0.5 * dot(r[m.dᵣ_ind], full \ r[m.dᵣ_ind])
        @assert isapprox(ΔL, quadratic; rtol=0.02)
        val!("rel$name-res", texsci(maximum(abs, r); digits=0)); val!("rel$name-dL", texsci(ΔL; digits=0))
    end
    val!("karate-L", L_UBCM_reduced(best); digits=1)
    full = slopes(best.θᵣ[best.dᵣ_ind], ones(Int, 34)); hub = argmax(best.d)
    val!("karate-sd-hub", sqrt(full[hub, hub]); digits=1)

    # ---- large networks -----------------------------------------------------------------------------------------------
    for (name, N) in (("3", 10^3), ("4", 10^4), ("5", 10^5), ("6", 10^6))
        G = Gr.barabasi_albert(N, 5, rng=Xoshiro(1))
        solve_model!(UBCM(G)); m = UBCM(G)
        time = minimum(@elapsed(solve_model!(m)) for _ in 1:5); _, s = solve_model!(m)
        @assert length(m.dᵣ) < 2sqrt(Gr.ne(G)) && constraint_residual(m, relative=true) < 1e-7
        val!("big$name-L", Gr.ne(G)); val!("big$name-U", length(m.dᵣ)); val!("big$name-its", s.iterations)
        val!("big$name-ms", (ms = round(1000time, sigdigits=1); ms < 1 ? string(ms) : string(Int(ms)))); val!("big$name-res", texsci(constraint_residual(m, relative=true); digits=0))
    end

    # ---- three shapes of the likelihood: contour lines ------------------------------------------------------------------
    drops = (0.1, 0.5, 1.5, 4.0, 8.0)
    bisect(f, lo, hi) = (for _ in 1:60; mid = (lo + hi) / 2; f(mid) > 0 ? (lo = mid) : (hi = mid); end; (lo + hi) / 2)     # f(lo) > 0 > f(hi)
    sp(x) = log1p(exp(x))
    # (a) path of five nodes: one maximum. Along every ray from the maximum the likelihood decreases
    x, y = Float64[], Float64[]
    for d in drops
        for φ in range(0, 2π, length=121)
            f(r) = likelihood(exact .+ r .* [cos(φ), sin(φ)], kp, np) - likelihood(exact, kp, np) + d
            r = bisect(f, 0.0, 50.0); push!(x, exact[1] + r * cos(φ)); push!(y, exact[2] + r * sin(φ))
        end
        push!(x, NaN); push!(y, NaN)
    end
    table!("shape-one", (a = x, b = y))
    # (b) directed cycle of three nodes: L depends on the sum of the two parameters only
    f3(s) = -3s - 6sp(-s) + 6log(2)
    x, y = Float64[], Float64[]
    for d in drops, sign in (-1, 1)
        s = sign * bisect(r -> f3(sign * r) + d, 0.0, 50.0)
        append!(x, [-10, 10, NaN]); append!(y, [s + 10, s - 10, NaN])
    end
    table!("shape-ridge", (a = x, b = y))
    # (c) wheel of ten nodes: the maximum is at infinity. For every value of the hub, an interval of the rim
    f10(rim, hub) = likelihood([rim, hub], [3, 9], [9, 1]) - limit
    x, y = Float64[], Float64[]
    for d in drops
        top(hub) = bisect(r -> f10(r + 1e-6, hub) - f10(r - 1e-6, hub), -20.0, 20.0)
        tip = bisect(h -> f10(top(h), h) + d, -30.0, 20.0)
        hubs = tip .- [0; exp10.(range(-4, log10(30), length=80))]
        low = [top(h) - bisect(r -> f10(top(h) - r, h) + d, 0.0, 40.0) for h in hubs]; high = [top(h) + bisect(r -> f10(top(h) + r, h) + d, 0.0, 40.0) for h in hubs]
        append!(x, [reverse(low); high; NaN]); append!(y, [reverse(hubs); hubs; NaN])
    end
    table!("shape-infinite", (a = x, b = y))
end
