
using GLMakie, Plots

# Lagrange Multiplier Origin: the shortest curve

f(x, y) = x^2 + y^2 # objective function
∇f(x, y) = (2x, 2y)

g(x, y) = x + y - 1 # constraint function (we want = 1)
∇g(x, y) = (1, 1)

ps = range(-2, 2, length = 333)
Z = [f(x, y) for x in ps, y in ps]

fig = Figure(size = (700, 700))
ax = Axis3(
    fig[1,1],
    title = "Lagrange Multipliers Visualised",
    titlesize = 21,
    xlabel = "x",
    ylabel = "y",
    zlabel = "z"
)
surface!(ax, ps, ps, Z, colormap=:greens, alpha = 0.7)

constraints = [(x, 1-x, f(x, 1-x)) for x in -2:0.05:2]
lines!(ax, constraints, color = :red, linewidth = 3)

scale = 0.3
for (x, y, z) in constraints
    fx, fy = ∇f(x, y)
    gx, gy = ∇g(x, y)
    # gradient of f
    arrows!(ax, [x], [y], [z+0.2], [fx*scale], [fy*scale], [0.0],
    color = :red, arrowsize = 0.05)
    # gradient of g (same everywhere)
    arrows!(ax, [x], [y], [z+0.2], [gx*scale], [gy*scale], [0.0],
            color=:orange, arrowsize=0.05)
end



# Lagrange Multipliers in Maximum Entropy Derivation



using Makie

# define entropy function
function entropy(p1, p2)
    if p1 <= 0 || p2 <= 0
        return NaN
    end
    return -(p1 * log(p1) + p2 * log(p2))
end

# grid
ps = 0:0.01:1



Hs = [entropy(p1, p2, p3) for p1 in ps, p2 in ps, p3 in ps];

# plot
fig = Figure(size = (600, 500))
ax = Axis3(
    fig[1,1],
    title = "Entropy",
    xlabel = "p1",
    ylabel = "p2", 
    zlabel = "p3" 
)

# entropy as heatmap
# hm = heatmap!(ax, ps, ps, Hs; colormap = :viridis)
scatter!(ax, xs)

# support constraint: p1 + p2 = 1 (normalisation)
lines!(ax, ps, 1 .- ps, color=:red, linewidth = 2)
scatter!(ax, [0.5], [0.5], color=:white, strokecolor=:black, markersize = 15)

display(fig)