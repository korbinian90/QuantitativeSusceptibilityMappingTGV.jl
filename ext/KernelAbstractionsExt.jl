module KernelAbstractionsExt

using QuantitativeSusceptibilityMappingTGV, KernelAbstractions

const TGV = QuantitativeSusceptibilityMappingTGV

struct KADevice{B}
    backend::B
    nblocks::Int
end

function TGV.select_device(library::Module, nblocks)
    backend, cu = if nameof(library) == :CUDA
        library.CUDABackend(), library.cu
    elseif nameof(library) == :AMDGPU
        library.ROCBackend(), library.ROCArray
    elseif nameof(library) == :oneAPI
        library.oneAPIBackend(), library.oneArray
    elseif nameof(library) == :Metal
        library.MetalBackend(), library.MtlArray
    else
        error("gpu must be one of the modules CUDA, AMDGPU, oneAPI or Metal, got $library")
    end
    println("Using the GPU via $library")
    return KADevice(backend, nblocks), cu
end

# The CPU backend runs the kernels of the GPU path without a GPU, for tests
TGV.select_device(backend::KernelAbstractions.CPU, nblocks) = KADevice(backend, nblocks), identity

TGV.synchronize(device::KADevice) = KernelAbstractions.synchronize(device.backend)

@kernel function voxel_kernel!(update!, args)
    update!(@index(Global, Cartesian), @ndrange, args...)
end

function TGV.each_voxel!(update!, device::KADevice, sz, args...)
    voxel_kernel!(device.backend, device.nblocks)(update!, args; ndrange=sz)
    return
end

end
