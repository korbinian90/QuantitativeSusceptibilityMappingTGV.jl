# original version from Python TGV implementation
function get_laplace_phase3(phase, res)
    # Pad phase
    phase = cat(phase[[1], :, :], phase, phase[[end], :, :]; dims=1)
    phase = cat(phase[:, [1], :], phase, phase[:, [end], :]; dims=2)
    phase = cat(phase[:, :, [1]], phase, phase[:, :, [end]]; dims=3)
    phase = OffsetArray(phase, OffsetArrays.Origin(0)) # start indices at 0

    dx = phase[1:end, 1:end-1, 1:end-1] .- phase[0:end-1, 1:end-1, 1:end-1]
    dy = phase[1:end-1, 1:end, 1:end-1] .- phase[1:end-1, 0:end-1, 1:end-1]
    dz = phase[1:end-1, 1:end-1, 1:end] .- phase[1:end-1, 1:end-1, 0:end-1]

    (Ix, Jx) = get_best_local_h1(dx, axis=1)
    (Iy, Jy) = get_best_local_h1(dy, axis=2)
    (Iz, Jz) = get_best_local_h1(dz, axis=3)

    laplace_phi = (-2.0 * phase[1:end-1, 1:end-1, 1:end-1] +
                   (phase[0:end-2, 1:end-1, 1:end-1] + 2 * pi * Ix) +
                   (phase[2:end, 1:end-1, 1:end-1] + 2 * pi * Jx)) / (res[1]^2)

    laplace_phi += (-2.0 * phase[1:end-1, 1:end-1, 1:end-1] +
                    (phase[1:end-1, 0:end-2, 1:end-1] + 2 * pi * Iy) +
                    (phase[1:end-1, 2:end, 1:end-1] + 2 * pi * Jy)) / (res[2]^2)

    laplace_phi += (-2.0 * phase[1:end-1, 1:end-1, 1:end-1] +
                    (phase[1:end-1, 1:end-1, 0:end-2] + 2 * pi * Iz) +
                    (phase[1:end-1, 1:end-1, 2:end] + 2 * pi * Jz)) / (res[3]^2)

    return laplace_phi
end

function get_best_local_h1(dx; axis)
    F_shape = [size(dx)..., 3, 3]
    len = F_shape[axis]
    F_shape[axis] -= 1

    F = zeros(eltype(dx), F_shape...)
    for i in -1:1, j in -1:1
        F[:, :, :, i+2, j+2] = (selectdim(dx, axis, 1:len-1) .- (2pi * i)) .^ 2 .+ (selectdim(dx, axis, 2:len) .+ (2pi * j)) .^ 2
    end

    dims = (4, 5)
    G = dropdims(argmin(F; dims); dims)
    I = getindex.(G, 4) .- 2
    J = getindex.(G, 5) .- 2

    return I, J
end

# laplacian filter from laplacian unwrapping
function get_laplace_phase_del(phase, res)
    real = cos.(phase)
    imag = sin.(phase)

    del_real = laplacian_filter(real, res)
    del_imag = laplacian_filter(imag, res)

    laplacian_phase = del_imag .* real - del_real .* imag

    return laplacian_phase
end

# The border voxels are replicated outside the volume
function laplacian_filter(A::AbstractArray{<:Any,3}, res)
    Base.require_one_based_indexing(A)
    f1, f2, f3 = 1 ./ res .^ 2
    f0 = -2 * (f1 + f2 + f3)
    sz = size(A)
    out = zeros(promote_type(eltype(A), typeof(f0)), sz)
    each_voxel!(update_laplacian!, CPUThreads(), sz, out, A, (f0, f1, f2, f3))
    return out
end

@inline function update_laplacian!(I, R, out, A, (f0, f1, f2, f3))
    A0, A1m, A1p, A2m, A2p, A3m, A3p = stencil((I, R), A, nothing)
    @inbounds out[I] = A3m * f3 + A2m * f2 + A1m * f1 + A0 * f0 + A1p * f1 + A2p * f2 + A3p * f3
end

function get_laplace_phase_romeo(phase, res)
    return laplacian_filter(unwrap(phase), res)
end
