using QuantitativeSusceptibilityMappingTGV
using Test
using TestItemRunner

@run_package_tests

@testitem "QuantitativeSusceptibilityMappingTGV.jl" begin
    sz = (20, 20, 20)
    phase = randn(sz)
    mask = trues(sz)
    res = [1, 1, 1]
    TE = 1

    iterations = 10
    chi = qsm_tgv(phase, mask, res; TE, iterations)

    @test size(chi) == sz
    @test size(qsm_tgv(phase, mask, res; TE, iterations, erosions=0)) == sz
    @test size(qsm_tgv(phase, mask, res; TE, iterations, dedimensionalize=true)) == sz
end

@testitem "CUDA" begin
    using CUDA
    if CUDA.functional()
        sz = (20, 20, 20)
        phase = randn(sz)
        mask = trues(sz)
        res = [1, 1, 1]
        TE = 1

        iterations = 10
        chi_cpu = qsm_tgv(phase, mask, res; TE, iterations, gpu=false)
        chi_gpu = qsm_tgv(phase, mask, res; TE, iterations, gpu=CUDA)

        relative_diff(A, B) = sum(abs.(A .- B)) / sum(abs.(B))
        @test relative_diff(Array(chi_gpu), chi_cpu) < 2e-7
    end
end

@testitem "Laplacian" begin
    sz = (20, 20, 20)
    phase = randn(sz)
    mask = trues(sz)
    res = [1, 1, 1]
    TE = 1

    iterations = 10
    chi_3 = qsm_tgv(phase, mask, res; TE, iterations, laplacian=get_laplace_phase3)
    chi_conv = qsm_tgv(phase, mask, res; TE, iterations, laplacian=get_laplace_phase_del)
    chi_romeo = qsm_tgv(phase, mask, res; TE, iterations, laplacian=get_laplace_phase_romeo)

    @test chi_3 != chi_conv
    @test chi_romeo != chi_conv
    @test chi_3 != chi_romeo
end

@testitem "Stencil wrong settings Error" begin
    @test_throws ErrorException stencil(; res=(3,2,0))
    @test_throws ErrorException stencil(; direction=(0,0,0))
    @test_throws ErrorException stencil(; gridsize=(64,64,0))
    @test_throws ErrorException stencil(; gridsize=(4,4,4))
    @test_throws ErrorException stencil(; gridsize=(3,3,9))
    @test_throws ErrorException stencil(; st=7, gridsize=(5,5,7))
end

@testitem "Stencil" begin
    s = stencil()
    @test s[1, 2, 2] ≈ 0.275551f0 rtol = 1e-5
    @test s[2, 2, 1] ≈ -0.551102f0 rtol = 1e-5
    @test s[1, 1, 2] ≈ 0.0528681f0 rtol = 1e-5
    @test s[1, 2, 1] ≈ -0.0264341f0 rtol = 1e-5
    @test abs(sum(s)) < 1e-6
    oblique = stencil(; direction=(0.2, -0.3, 0.9), res=(1, 1, 2))
    @test oblique ≈ reverse(oblique)
    @test count(!iszero, stencil(; st=19)[[1, 3], [1, 3], [1, 3]]) == 0
    @test count(!iszero, stencil(; st=7)) <= 7

    A = [randn(50) for _ in 1:5]
    b = randn(50)
    x = stack(A) \ b
    @test QuantitativeSusceptibilityMappingTGV.least_squares!(deepcopy(A), copy(b)) ≈ x
end

@testitem "Largest singular value" begin
    using LinearAlgebra
    for g in (0.01, 1, 12, 400), w in (0, 0.5, 3, 100)
        M = [0 sqrt(g) 1; 0 0 sqrt(g); g w 0]
        @test QuantitativeSusceptibilityMappingTGV.max_singular_value_sqr(Float64(g), Float64(w)) ≈ opnorm(M)^2
    end
end

@testitem "Laplacian filter" begin
    A = [x^2 + 3y^2 + 5z^2 for x in 1.0:6, y in 1.0:5, z in 1.0:4]
    L = QuantitativeSusceptibilityMappingTGV.laplacian_filter(A, [1, 2, 0.5])
    @test all(L[2:end-1, 2:end-1, 2:end-1] .≈ 2 + 6 / 4 + 10 / 0.25)
    @test L[1, 2, 2] ≈ 3 + 6 / 4 + 10 / 0.25 # the border voxel is replicated
end

@testitem "Return type" begin
    phase = randn(12, 11, 10)
    mask = trues(12, 11, 10)
    kw = (; TE=0.02, erosions=1)
    @test (@inferred qsm_tgv(phase, mask, [1, 1, 2]; kw..., iterations=3)) isa Array{Float32,3}
    @test qsm_tgv(phase, mask, [1, 1, 2]; kw..., iterations=3, type=Float64) isa Array{Float64,3}
    chis = @inferred qsm_tgv(phase, mask, [1, 1, 2]; kw..., iterations=[2, 3])
    @test chis[2] == qsm_tgv(phase, mask, [1, 1, 2]; kw..., iterations=3)
end

@testitem "Unknown options Error" begin
    phase, mask = randn(8, 8, 8), trues(8, 8, 8)
    kw = (; TE=0.02, iterations=1, erosions=0)
    @test_throws ErrorException qsm_tgv(phase, mask, [1, 1, 1]; kw..., gpu=true)
    @test_throws ErrorException qsm_tgv(phase, mask, [1, 1, 1]; kw..., gpu=Base)
    @test_throws ErrorException qsm_tgv(phase, mask, [1, 1, 1]; kw..., gpu=:CUDA)
    @test_throws ErrorException qsm_tgv(phase, mask, [1, 1, 1]; kw..., kernel=:unknown)
    @test_throws ErrorException qsm_tgv(phase, mask, [1, 1, 1]; kw..., kernel=zeros(3, 3))
    @test_throws ErrorException qsm_tgv(phase, mask, [1, 1, 1]; kw..., kernel="original")
    @test_throws MethodError get_laplace_phase_del(randn(8, 8, 8, 2), [1, 1, 1])
end

@testitem "KernelAbstractions path" begin
    using KernelAbstractions
    phase = randn(17, 14, 11)
    mask = trues(17, 14, 11)
    mask[1:3, 1:4, :] .= false
    for kw in ((;), (; dedimensionalize=true), (; kernel=:original), (; type=Float64), (; B0_dir=[0.2, 0.3, 0.9], step_size=1))
        chi_cpu = qsm_tgv(phase, mask, [1, 1, 2]; TE=0.02, iterations=20, erosions=1, kw...)
        chi_ka = qsm_tgv(phase, mask, [1, 1, 2]; TE=0.02, iterations=20, erosions=1, gpu=KernelAbstractions.CPU(), kw...)
        @test chi_ka ≈ chi_cpu rtol = 1e-5
    end
end

@testitem "Aqua" begin
    using Aqua
    Aqua.test_ambiguities(QuantitativeSusceptibilityMappingTGV)
    Aqua.test_all(QuantitativeSusceptibilityMappingTGV; ambiguities=false)
end