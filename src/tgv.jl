"""
qsm_tgv(phase, mask, res; TE, kwargs...)

Optional arguments:

Example:
    chi = qsm_tgv(randn(20,20,20), trues(20,20,20), [1,1,2]; TE=0.025, fieldstrength=3)

"""
function qsm_tgv(phase, mask, res; TE, B0_dir=[0, 0, 1], fieldstrength=3, regularization=2, alpha=get_default_alpha(regularization), step_size=3, iterations=get_default_iterations(res, step_size), erosions=3, dedimensionalize=false, correct_laplacian=true, laplacian=get_laplace_phase_del, type::Type{T}=Float32, gpu=nothing, nblocks=32, kernel=nothing) where {T}
    device, cu = select_device(gpu, nblocks)
    phase, res, alpha, fieldstrength, mask = adjust_types(T, phase, res, alpha, fieldstrength, mask)

    for _ in 1:erosions
        mask = erode_mask(mask)
    end

    phase, mask, box_indices, original_size = reduce_to_mask_box(phase, mask)

    mask0 = erode_mask(mask) # one additional erosion in mask0
    laplace_phi0 = laplacian(phase, res)

    # two calls, as de_dimensionalize changes the types of res and alpha
    chi = if dedimensionalize
        res_d, alpha_d = de_dimensionalize!(laplace_phi0, res, alpha)
        solve_tgv(T, laplace_phi0, mask, mask0, res_d, alpha_d, device, cu; B0_dir, step_size, iterations, correct_laplacian, kernel)
    else
        solve_tgv(T, laplace_phi0, mask, mask0, res, alpha, device, cu; B0_dir, step_size, iterations, correct_laplacian, kernel)
    end

    # Assign result to full size output array
    function full_size(chi)
        res_chi = zeros(T, original_size)
        view(res_chi, box_indices...) .= scale(chi, TE, fieldstrength)
        return res_chi
    end
    return iterations isa AbstractArray ? map(full_size, chi) : full_size(chi)
end

# Returns chi inside the mask box, or one chi for each entry if iterations is an array
function solve_tgv(::Type{T}, laplace_phi0, mask, mask0, res, alpha, device, cu; B0_dir, step_size, iterations, correct_laplacian, kernel) where {T}
    if correct_laplacian
        laplace_phi0 .-= mean(laplace_phi0[mask0]) # mean correction to avoid background artefact
    end

    alphainv, tau, sigma, resinv, laplace_kernel, dipole_kernel = set_parameters(alpha, res, B0_dir, cu; kernel)

    laplace_phi0, mask, mask0 = cu(laplace_phi0), cu(mask), cu(mask0) # send to device

    sz = size(laplace_phi0)
    chi, chi_, w, w_, phi, phi_, eta, p, q = initialize_device_variables(T, sz, cu)

    max_iterations = iterations isa AbstractArray ? iterations[end] : iterations
    ret = Array{T,3}[]

    progress = Progress(max_iterations)
    for k in 1:max_iterations
        #############
        # dual update
        synchronize(device)
        each_voxel!(update_eta!, device, sz, eta, phi_, chi_, laplace_phi0, mask0, sigma, laplace_kernel, dipole_kernel)
        each_voxel!(update_p!, device, sz, p, chi_, w_, mask, mask0, sigma * step_size, alphainv[2], resinv)
        each_voxel!(update_q!, device, sz, q, w_, mask0, sigma * step_size, alphainv[1], resinv)

        #######################
        # swap primal variables
        (phi_, phi) = (phi, phi_)
        (chi_, chi) = (chi, chi_)
        (w_, w) = (w, w_)

        ###############
        # primal update
        synchronize(device)
        each_voxel!(update_phi!, device, sz, phi, phi_, eta, mask, mask0, tau, laplace_kernel)
        each_voxel!(update_chi!, device, sz, chi, chi_, eta, p, mask0, tau * step_size, resinv, dipole_kernel)
        each_voxel!(update_w!, device, sz, w, w_, p, q, mask, mask0, tau * step_size, resinv)

        #####################
        # extragradient update
        synchronize(device)
        each_voxel!(update_extragradient!, device, sz, phi_, phi)
        each_voxel!(update_extragradient!, device, sz, chi_, chi)
        each_voxel!(update_extragradient!, device, size(w), w_, w)

        if iterations isa AbstractArray && k in iterations
            push!(ret, Array(chi))
        end
        update!(progress, k)
    end

    return iterations isa AbstractArray ? ret : Array(chi)
end

function initialize_device_variables(::Type{T}, sz, cu) where {T}
    # initialize primal variables
    chi = cu(zeros(T, sz))
    chi_ = cu(zeros(T, sz))
    w = cu(zeros(T, (3, sz...)))
    w_ = cu(zeros(T, (3, sz...)))
    phi = cu(zeros(T, sz))
    phi_ = cu(zeros(T, sz))
    # initialize dual variables
    eta = cu(zeros(T, sz))
    p = cu(zeros(T, (3, sz...)))
    q = cu(zeros(T, (6, sz...)))

    return chi, chi_, w, w_, phi, phi_, eta, p, q
end

function get_default_iterations(res, step_size)
    # Heuristic formula
    it = 3200 # default for res=[1,1,1]
    min_iterations = 1000 # even low res data needs at least 1000 iterations
    it = max(min_iterations, it / prod(res)^0.42)
    it /= step_size^0.6 # increasing the step size reduces the required iterations
    return round(Int, it)
end

function get_default_alpha(regularization)
    # Heuristic formula, regularization=2 is default, 1 is low regularization, 3 is high regularization
    alpha = [0.001, 0.001] + [0.001, 0.002] * (regularization - 1)
    alpha = max.(alpha, 0)
    return alpha
end

function de_dimensionalize!(laplace_phi0, res, alpha)
    res_corr = prod(res)^(-1 / 3)
    res = res .* res_corr
    alpha = (alpha[1] * res_corr^2, alpha[2] * res_corr)
    laplace_phi0 ./= res_corr^2

    return res, alpha
end

function dipole_kernel_orig(res)
    dipole_kernel = zeros(Float32, 3, 3, 3)
    dipole_kernel[3, 2, 2] = 1/3 / res[1]^2
    dipole_kernel[2, 3, 2] = 1/3 / res[2]^2
    dipole_kernel[2, 2, 3] = -2/3 / res[3]^2
    dipole_kernel[2, 2, 1] = -2/3 / res[3]^2
    dipole_kernel[2, 1, 2] = 1/3 / res[2]^2
    dipole_kernel[1, 2, 2] = 1/3 / res[1]^2    
    dipole_kernel[2, 2, 2] = -sum(dipole_kernel)
    return dipole_kernel
end

get_dipole_kernel(::Nothing, res, B0_dir) = stencil(; st=27, direction=B0_dir, res)
function get_dipole_kernel(kernel::Symbol, res, B0_dir)
    kernel === :original || error("kernel must be :original or a 3x3x3 array, got :$kernel")
    return dipole_kernel_orig(res)
end
function get_dipole_kernel(kernel::AbstractArray, res, B0_dir)
    size(kernel) == (3, 3, 3) || error("kernel must be a 3x3x3 array")
    return kernel
end

get_dipole_kernel(kernel, res, B0_dir) = error("kernel must be :original or a 3x3x3 array, got $kernel")

function get_norm_sqr(kernel::Symbol, dipole_kernel, res)
    grad_norm_sqr = 4 * sum(res .^ -2)
    return 2 * grad_norm_sqr^2 + 1
end
function get_norm_sqr(kernel, dipole_kernel, res)
    grad_norm_sqr = 4 * sum(res .^ -2)
    wave_norm = sum(abs.(dipole_kernel))
    return max_singular_value_sqr(promote(grad_norm_sqr, wave_norm)...)
end

# Largest singular value squared of [0 sqrt(g) 1; 0 0 sqrt(g); g w 0]. The 3x3
# eigenvalues of StaticArrays have a closed form, while svd needs LAPACK.
function max_singular_value_sqr(g::T, w::T) where {T}
    M = SMatrix{3,3,Float64}(0, 0, g, sqrt(g), 0, w, 1, sqrt(g), 0)
    return T(maximum(eigvals(Symmetric(M' * M))))
end

function set_parameters(alpha, res, B0_dir, cu; kernel=nothing)
    dipole_kernel = get_dipole_kernel(kernel, res, B0_dir)
    norm_sqr = get_norm_sqr(kernel, dipole_kernel, res)

    alphainv = 1 ./ alpha

    tau = 1 / sqrt(norm_sqr)
    sigma = (1 / norm_sqr) / tau # always identical to tau

    resinv = cu(1 ./ res)
    laplace_kernel = cu(res .^ -2)

    dipole_kernel = cu(dipole_kernel)

    return alphainv, tau, sigma, resinv, laplace_kernel, dipole_kernel
end

function adjust_types(::Type{T}, laplace_phi_0, res, alpha, fieldstrength, mask) where {T}
    T.(laplace_phi_0), collect(T.(abs.(res))), collect(T.(alpha)), T(fieldstrength), Array{Bool}(mask .!= 0) # kernels cannot take a BitArray
end

function reduce_to_mask_box(laplace_phi0, mask)
    if sum(mask) == 0
        error("Mask is empty")
    end
    original_size = size(laplace_phi0)
    box_indices = mask_box_indices(mask)
    laplace_phi0 = laplace_phi0[box_indices...]
    mask = mask[box_indices...]

    return laplace_phi0, mask, box_indices, original_size
end

struct CPUThreads end

# Returns the device and the function that sends an array to it. The method for
# the GPU packages is in the KernelAbstractions extension.
function select_device(::Nothing, nblocks)
    print_stdout("Using $(Threads.nthreads()) CPU threads\n")
    return CPUThreads(), identity
end
function select_device(gpu::Bool, nblocks)
    gpu && error("gpu=true does not name a GPU package, use e.g. gpu=CUDA")
    return select_device(nothing, nblocks)
end
select_device(gpu, nblocks) = error("gpu must be one of the modules CUDA, AMDGPU, oneAPI or Metal, which load KernelAbstractions, got $gpu")

synchronize(::CPUThreads) = nothing

# Calls update!(I, sz, args...) for every index I of an array of size sz
function each_voxel!(update!::F, ::CPUThreads, sz, args::Vararg{Any,N}) where {F,N}
    Threads.@threads for J in CartesianIndices(Base.tail(sz))
        for i in 1:sz[1]
            update!(CartesianIndex(i, J), sz, args...)
        end
    end
end

# 6-connectivity in 3D, replaces ImageMorphology.strel_diamond
function diamond_offsets(::Val{N}) where N
    return [CartesianIndex(ntuple(k -> k == d ? step : 0, N)) for d in 1:N for step in (-1, 1)]
end

function erode_mask(mask)
    SE = diamond_offsets(Val(ndims(mask)))
    erode_vox(I) = minimum(mask[I+J] for J in SE if checkbounds(Bool, mask, I + J))
    return [erode_vox(I) for I in eachindex(IndexCartesian(), mask)]
end

function scale(chi, TE, fieldstrength)
    GAMMA = 42.5781
    chi .*= 1 / (2pi * TE * fieldstrength * GAMMA)
    return chi
end

# get indices for the smallest box that contains the mask
function mask_box_indices(mask)
    inside = (I for I in CartesianIndices(mask) if mask[I])
    first, last = reduce(min, inside), reduce(max, inside) # per dimension
    return ntuple(d -> max(first[d] - 1, 1):min(last[d] + 1, size(mask, d)), 3)
end

# In a program compiled with juliac --trim, stdout and stderr cannot be called through
# (their declared type is abstract) and logging is turned off, which shows it is one.
static_binary() = Base.CoreLogging.current_logger_for_env(Base.CoreLogging.AboveMaxLevel, :tgv, @__MODULE__) === nothing
print_stdout(s::String) = static_binary() ? print(Core.stdout, s) : print(s)
print_stderr(s::String) = static_binary() ? print(Core.stderr, s) : print(stderr, s)

# Progress line, rewritten at most once per second
mutable struct Progress
    const n::Int
    const start::Float64
    last::Float64
end
Progress(n) = (t = time(); Progress(n, t, t))

function update!(p::Progress, k)
    t = time()
    shown = p.last > p.start
    (t - p.last >= 1 || (k == p.n && shown)) || return
    p.last = t
    remaining = round(Int, (t - p.start) / k * (p.n - k))
    print_stderr("\rTGV iteration $k of $(p.n), $remaining s left   " * (k == p.n ? "\n" : ""))
end
