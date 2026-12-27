function dipole(x, y, z, r_treshold, direction=(0, 0, 1))
    r = sqrt(x * x + y * y + z * z)
    if r < r_treshold
        return NaN
    end
    xz = (direction[1] * x + direction[2] * y + direction[3] * z) / r
    kappa = 1 / 4pi * (3 * xz * xz - 1) / (r * r * r)
    return kappa
end

function stencil(; st=27, res=(1.0, 1.0, 1.0), singularity_cutout=4, direction=(0, 0, 1), gridsize=(64, 64, 64))
    # the messages leave out the values, as printing arrays does not compile with juliac --trim
    any(res .== 0) && error("The voxel size res must not contain 0")
    all(direction .== 0) && error("The B0 direction must not be the zero vector")
    any(gridsize .== 0) && error("The gridsize of the stencil computation must not contain 0")

    middle = floor.(Int, gridsize ./ 2) .+ 1

    coord = [((1:gridsize[i]) .- middle[i]) for i in 1:3]

    d = [dipole(x, y, z, singularity_cutout, direction) for x in coord[1], y in coord[2], z in coord[3]]
    d_mask = isfinite.(d)

    # stencil neighbours, without their mirror images, which have the same weight
    neighbours = filter(collect(CartesianIndices((-1:1, -1:1, -1:1)))[1:13]) do I
        n = count(!iszero, Tuple(I))
        st == 27 || n == 1 || (st == 19 && n == 2)
    end

    count(d_mask) >= length(neighbours) || error("The gridsize of the stencil computation is too small for the singularity_cutout")

    midInd = CartesianIndex(middle)

    # https://www.fftw.org/fftw3_doc/1d-Real_002dodd-DFTs-_0028DSTs_0029.html
    dst = FFTW.plan_r2r(zeros(gridsize), FFTW.RODFT00, (1, 2, 3))

    coord2 = [2 * sinpi.(((0:N-1) .+ 1) / (2 * (N + 1))) for N in gridsize]
    coord2_grid = (coord2[1] .^ 2) .+ reshape(coord2[2] .^ 2, 1, :) .+ reshape(coord2[3] .^ 2, 1, 1, :)
    # The solutions of the face neighbours add up to the discrete Laplacian's own, which is
    # zero outside the cutout, so their weights are only defined up to a common offset.
    # The last row sets their sum to zero, which gives the solution of minimum norm.
    A = map(neighbours) do I
        delta = zeros(gridsize)
        delta[midInd+I] = 1
        delta[midInd-I] = 1
        delta[midInd] = -2
        Fdelta = dst * delta
        Fdelta ./= -coord2_grid
        vdelta = dst * Fdelta
        vdelta ./= prod(2 .* (gridsize .+ 1))
        return push!(vdelta[d_mask], count(!iszero, Tuple(I)) == 1)
    end

    x = least_squares!(A, push!(d[d_mask], 0))

    stencil = zeros(Float32, 3, 3, 3)
    for (I, xi) in zip(neighbours, x)
        stencil[CartesianIndex(2, 2, 2)+I] = xi
        stencil[CartesianIndex(2, 2, 2)-I] = xi
    end
    weights = [(i^2 / res[1]^2 + j^2 / res[2]^2 + k^2 / res[3]^2) / (i^2 + j^2 + k^2) for i in -1:1, j in -1:1, k in -1:1]
    stencil .*= weights

    stencil[2, 2, 2] = 0
    stencil[2, 2, 2] = -sum(stencil)

    return stencil
end

# Minimizes |sum(x .* A) - b| for the columns A with the modified Gram-Schmidt
# method. Overwrites A and b.
function least_squares!(A, b)
    dot(u, v) = mapreduce(*, +, u, v)
    n = length(A)
    R = zeros(n, n)
    x = zeros(n)
    norms = zeros(n)
    for i in 1:n
        norms[i] = sqrt(dot(A[i], A[i]))
    end
    for i in 1:n
        R[i, i] = sqrt(dot(A[i], A[i]))
        # a small grid is symmetric, which makes columns linearly dependent
        R[i, i] > 1e-10 * norms[i] || error("The gridsize of the stencil computation is too small for the singularity_cutout")
        A[i] ./= R[i, i]
        for j in i+1:n
            R[i, j] = dot(A[i], A[j])
            A[j] .-= R[i, j] .* A[i]
        end
        x[i] = dot(A[i], b)
        b .-= x[i] .* A[i]
    end
    for i in n:-1:1
        for j in i+1:n
            x[i] -= R[i, j] * x[j]
        end
        x[i] /= R[i, i]
    end
    return x
end
