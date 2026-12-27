using MriResearchTools
a, b = ARGS
for (root, _, files) in walkdir(a), f in filter(endswith(".nii"), files)
    p = relpath(joinpath(root, f), a)
    x, y = Float64.(niread(joinpath(a, p))), Float64.(niread(joinpath(b, p)))
    d = abs.(x .- y)
    println(rpad(p, 36), x == y ? "identical" : "largest $(maximum(d)) of $(maximum(abs, x)), mean $(sum(d) / length(d))")
end
