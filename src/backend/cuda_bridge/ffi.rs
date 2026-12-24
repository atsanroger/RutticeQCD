//! The functions of the kernels (`cuda_bridge/include/bridge_cuda.h`) and of the CUDA runtime,
//! the structures they take, and `DeviceReal`, which gives the kernels of one precision to the
//! generic code of the other modules.

use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Geometry {
    pub(super) dims: [i32; 4],
    pub(super) ls: i32,
    pub(super) bc: [i32; 4],
    pub(super) vol: i32,
    /// Rows of a link the operators read (`DeviceGauge`).
    pub(super) link_rows: i32,
}

#[repr(C)]
pub struct MdwfKernelParams {
    pub(super) m5: f64,
    pub(super) mass: f64,
    pub(super) b5: f64,
    pub(super) c5: f64,
}

/// `BridgeCudaSapBlockCut`: the blocks of the Schwarz smoother, their extent, the checkerboard
/// acted on and the shift of the blocks.
#[repr(C)]
pub struct SapBlockCut {
    pub(super) extent: [i32; 4],
    pub(super) checkerboard: i32,
    pub(super) shift: i32,
}

/// `BridgeCudaFoldSpec`: γ5 of the folded P (the column and the sign of the entry of every
/// row), and whether P is in half precision.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FoldSpec {
    pub(super) gamma5_col: [i32; 4],
    pub(super) gamma5_sign: [i32; 4],
    pub(super) half_precision: i32,
}

/// `BridgeCudaGaugeLinkDims`: the local lattice of the kernels on links and the depth of
/// the copies of the neighbors' links around it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GaugeLinkDims {
    pub(super) local: [i32; 4],
    pub(super) depth: [i32; 4],
}

// The sizes of the C structures (base/types.h), so that a field added on one side only does
// not compile.
const _: () = assert!(std::mem::size_of::<Geometry>() == 11 * 4);
const _: () = assert!(std::mem::size_of::<MdwfKernelParams>() == 4 * 8);
const _: () = assert!(std::mem::size_of::<SapBlockCut>() == 6 * 4);
const _: () = assert!(std::mem::size_of::<FoldSpec>() == 9 * 4);
const _: () = assert!(std::mem::size_of::<GaugeLinkDims>() == 8 * 4);

/// Largest fifth dimension is limited by the hop_gemm kernel.
/// The maximum is limited by its tile number of fp32 tensorcore.
pub(super) const MAX_LS: usize = 32;

pub(super) const HOST_TO_DEVICE: i32 = 1;
pub(super) const DEVICE_TO_HOST: i32 = 2;
pub(super) const DEVICE_TO_DEVICE: i32 = 3;

/// The default stream.
pub(super) const STREAM: *mut c_void = std::ptr::null_mut();

/// `cudaDevAttrMemoryPoolsSupported` and `cudaMemPoolAttrReleaseThreshold` of the runtime.
pub(super) const MEMORY_POOLS_SUPPORTED: i32 = 115;
/// 115: gpu supports memory pool or not
pub(super) const POOL_RELEASE_THRESHOLD: i32 = 4;

extern "C" {
    pub(super) fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub(super) fn cudaFree(ptr: *mut c_void) -> i32;
    pub(super) fn cudaMallocHost(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub(super) fn cudaMallocAsync(ptr: *mut *mut c_void, bytes: usize, stream: *mut c_void) -> i32;
    pub(super) fn cudaFreeAsync(ptr: *mut c_void, stream: *mut c_void) -> i32;
    pub(super) fn bridge_cuda_device_info(
        device: i32,
        name: *mut std::ffi::c_char,
        length: i32,
        compute_capability: *mut i32,
        memory: *mut usize,
    ) -> i32;
    pub(super) fn cudaGetDevice(device: *mut i32) -> i32;
    pub(super) fn cudaSetDevice(device: i32) -> i32;
    pub(super) fn cudaGetDeviceCount(count: *mut i32) -> i32;
    pub(super) fn cudaDeviceGetPCIBusId(id: *mut std::ffi::c_char, length: i32, device: i32)
        -> i32;
    pub(super) fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
    pub(super) fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
    pub(super) fn cudaStreamDestroy(stream: *mut c_void) -> i32;
    pub(super) fn cudaEventDestroy(event: *mut c_void) -> i32;
    pub(super) fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
    pub(super) fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
    pub(super) fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    pub(super) fn cudaGetErrorName(code: i32) -> *const std::ffi::c_char;
    pub(super) fn cudaDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> i32;
    pub(super) fn cudaDeviceGetDefaultMemPool(pool: *mut *mut c_void, device: i32) -> i32;
    pub(super) fn cudaMemPoolSetAttribute(
        pool: *mut c_void,
        attribute: i32,
        value: *mut c_void,
    ) -> i32;
    pub(super) fn cudaMemPoolTrimTo(pool: *mut c_void, keep: usize) -> i32;
    pub(super) fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    pub(super) fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn cudaEventSynchronize(event: *mut c_void) -> i32;
    pub(super) fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
    pub(super) fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
    pub(super) fn cudaDeviceSynchronize() -> i32;
    pub(super) fn cudaGetLastError() -> i32;
    pub(super) fn bridge_cuda_cast_f64_to_f32(
        d_dst: *mut f32,
        d_src: *const f64,
        total_elements: usize,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_cast_f32_to_f64(
        d_dst: *mut f64,
        d_src: *const f32,
        total_elements: usize,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_coarse_apply_half_f32(
        d_out: *mut f32,
        d_base: *const f32,
        d_diag_of: *const f32,
        d_hops_of: *const f32,
        d_diag: *const c_void,
        d_links: *const c_void,
        d_inverse: *const c_void,
        scales: *const f32,
        d_neighbor_sites: *const u32,
        d_odd: *const u32,
        n_coarse: i32,
        dim: i32,
        even_odd: i32,
        minus: i32,
        gamma5: i32,
        vectors: i32,
        d_neighbor_copies: *const f32,
        n_neighbor_copies: i32,
        d_sites: *const u32,
        n_sites: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_coarse_adjoint_apply_half_f32(
        d_out: *mut f32,
        d_v: *const f32,
        d_diag: *const c_void,
        d_links: *const c_void,
        scales: *const f32,
        d_from: *const u32,
        n_coarse: i32,
        dim: i32,
        vectors: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_coarse_largest_f32(
        d_largest: *mut u32,
        d_x: *const f32,
        n: usize,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_coarse_to_half_f32(
        d_out: *mut c_void,
        d_x: *const f32,
        scale: f32,
        n: usize,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_coarse_from_half_f32(
        d_out: *mut f32,
        d_x: *const c_void,
        scale: f32,
        n: usize,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_blocks_inverse(
        d_out: *mut f64,
        d_a: *const f64,
        d_scratch: *mut f64,
        d_fail: *mut u32,
        n_sites: i32,
        dim: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_blocks_abs_inverse_gamma5(
        d_out: *mut f64,
        d_a: *const f64,
        d_scratch: *mut f64,
        n_sites: i32,
        dim: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_fold_orthonormalize(
        d_p: *mut c_void,
        half: i32,
        d_w: *mut f64,
        d_sites: *const u32,
        d_fail: *mut u32,
        first_site: i32,
        count: i32,
        block_volume: i32,
        test_vectors: i32,
        kept_reals: i32,
        scale: f64,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_fold_orthonormalize_cholesky(
        d_p: *mut c_void,
        half: i32,
        d_w: *mut f64,
        d_sites: *const u32,
        d_fail: *mut u32,
        first_site: i32,
        count: i32,
        block_volume: i32,
        test_vectors: i32,
        kept_reals: i32,
        scale: f64,
        stream: *mut c_void,
    );
}

/// A real of the device, `f32` or `f64`: the kernels in that precision. The methods are the
/// functions of `cuda_bridge/include/bridge_cuda.h`; the pointers are device memory of the
/// sizes those read and write.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait DeviceReal:
    super::blas::DeviceBlas
    + super::exchange::CommReal
    + super::sap::SapReal
    + Copy
    + Default
    + PartialEq
    + std::fmt::Debug
    + 'static
{
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;

    /// The first two rows of the links `u`, 48 reals per site.
    unsafe fn links_two_rows(out: *mut Self, u: *const f64, vol: i32);
    unsafe fn clover_term(
        out: *mut Self,
        inp: *const Self,
        clover: *const Self,
        geometry: *const Geometry,
        even_odd: i32,
        vectors: i32,
    );
    unsafe fn mdwf_dslash(
        out: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        geometry: *const Geometry,
        params: *const MdwfKernelParams,
        vectors: i32,
    );
    unsafe fn hop(
        out: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        from: *const Self,
        clover: *const Self,
        geometry: *const Geometry,
        kappa: f64,
        mass: f64,
        b5: f64,
        c5: f64,
        dagger: i32,
        out_even_odd: i32,
        vectors: i32,
    );
    unsafe fn mdwf_fifth(
        out: *mut Self,
        x: *const Self,
        a1: f64,
        y1: f64,
        z: *const Self,
        a2: f64,
        y2: f64,
        sites: i32,
        ls: i32,
        mass: f64,
        dagger: i32,
    );
    /// `bridge_cuda_hop_gemm`, which ends the program where `hop_gemm_fits` is false.
    unsafe fn hop_gemm(
        out: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        from: *const Self,
        matrix: *const Self,
        geometry: *const Geometry,
        mass: f64,
        b5: f64,
        c5: f64,
        dagger: i32,
        out_even_odd: i32,
        vectors: i32,
    );
    unsafe fn fifth_gemm(
        out: *mut Self,
        inp: *const Self,
        from: *const Self,
        matrix: *const Self,
        sites: i32,
        ls: i32,
    );
    unsafe fn gamma5(out: *mut Self, inp: *const Self, sites: i32, ls: i32, reflect: i32);
    unsafe fn even_odd_copy(
        half: *mut Self,
        full: *mut Self,
        geometry: *const Geometry,
        even_odd: i32,
        to_half: i32,
        vectors: i32,
    );
    unsafe fn mdwf_walls(
        out: *mut Self,
        inp: *const Self,
        sites: i32,
        ls: i32,
        s_minus: i32,
        s_plus: i32,
        to_4d: i32,
        vectors: i32,
    );
    unsafe fn fold_restrict(
        coarse: *mut Self,
        fine: *const Self,
        p: *const c_void,
        sites: *const u32,
        n_coarse: i32,
        block_volume: i32,
        n: i32,
        dims: *const i32,
        ls: i32,
        even_odd: i32,
        fold: *const FoldSpec,
        neighbor: i32,
        block: *const i32,
        vectors: i32,
    );
    unsafe fn fold_prolong(
        fine: *mut Self,
        coarse: *const Self,
        p: *const c_void,
        coarse_of: *const u32,
        n_coarse: i32,
        n: i32,
        dims: *const i32,
        ls: i32,
        even_odd: i32,
        fold: *const FoldSpec,
        vectors: i32,
    );
    unsafe fn coarse_apply(
        out: *mut Self,
        base: *const Self,
        diag_of: *const Self,
        hops_of: *const Self,
        diag: *const Self,
        links: *const Self,
        inverse: *const Self,
        neighbor_sites: *const u32,
        odd: *const u32,
        n_coarse: i32,
        dim: i32,
        even_odd: i32,
        minus: i32,
        gamma5: i32,
        vectors: i32,
    );
    unsafe fn coarse_gamma5(v: *mut Self, n_coarse: i32, dim: i32, vectors: i32);
    /// `bridge_cuda_hop_aggregate_faces`: the hops of `inp` sorted by whether a neighbor term comes from another
    /// block of `block` sites, into `inside` (added) and `faces` (the faces of the 8 neighbor terms).
    unsafe fn hop_aggregate_faces(
        faces: *mut Self,
        inside: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        geometry: *const Geometry,
        kappa: f64,
        mass: f64,
        b5: f64,
        c5: f64,
        block: *const i32,
        vectors: i32,
    );
    unsafe fn fold_fill(
        p: *mut c_void,
        fine: *const Self,
        n: i32,
        first: i32,
        dims: *const i32,
        ls: i32,
        fold: *const FoldSpec,
        vectors: i32,
    );
    unsafe fn rotate(x: *mut Self, c: *const f64, n: i32, vectors: i32);
    /// `a`: a real for each vector; in `caxpy` and `caypx` its real and its imaginary part.
    unsafe fn scal(x: *mut Self, a: *const f64, n: i32, vectors: i32);
    unsafe fn caxpy(y: *mut Self, x: *const Self, a: *const f64, n: i32, vectors: i32);
    unsafe fn caypx(y: *mut Self, x: *const Self, a: *const f64, n: i32, vectors: i32);
}

/// `DeviceReal` for one type, on the functions of that precision.
macro_rules! device_real {
    ($t:ty: $clover_term:ident, $mdwf:ident, $hop:ident,
     $fifth:ident, $gemm:ident, $hop_gemm:ident, $gamma5:ident, $even_odd_copy:ident, $scal:ident,
     $caxpy:ident, $caypx:ident, $mdwf_walls:ident, $restrict:ident, $prolong:ident, $pass:ident,
     $coarse_gamma5:ident, $hop_aggregate_faces:ident, $fill:ident, $rotate:ident,
     $links_two_rows:ident) => {
        extern "C" {
            fn $links_two_rows(out: *mut $t, u: *const f64, vol: i32, stream: *mut c_void);
            fn $clover_term(
                out: *mut $t,
                inp: *const $t,
                clover: *const $t,
                geometry: *const Geometry,
                even_odd: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $mdwf(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                params: *const MdwfKernelParams,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $hop(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                from: *const $t,
                clover: *const $t,
                geometry: *const Geometry,
                kappa: f64,
                mass: f64,
                b5: f64,
                c5: f64,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $fifth(
                out: *mut $t,
                x: *const $t,
                a1: f64,
                y1: f64,
                z: *const $t,
                a2: f64,
                y2: f64,
                sites: i32,
                ls: i32,
                mass: f64,
                dagger: i32,
                stream: *mut c_void,
            );
            fn $hop_gemm(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                from: *const $t,
                matrix: *const $t,
                geometry: *const Geometry,
                mass: f64,
                b5: f64,
                c5: f64,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
                stream: *mut c_void,
            ) -> i32;
            fn $gemm(
                out: *mut $t,
                inp: *const $t,
                from: *const $t,
                matrix: *const $t,
                sites: i32,
                ls: i32,
                stream: *mut c_void,
            );
            fn $gamma5(
                out: *mut $t,
                inp: *const $t,
                sites: i32,
                ls: i32,
                reflect: i32,
                stream: *mut c_void,
            );
            fn $even_odd_copy(
                half: *mut $t,
                full: *mut $t,
                geometry: *const Geometry,
                even_odd: i32,
                to_half: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $mdwf_walls(
                out: *mut $t,
                inp: *const $t,
                sites: i32,
                ls: i32,
                s_minus: i32,
                s_plus: i32,
                to_4d: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $restrict(
                coarse: *mut $t,
                fine: *const $t,
                p: *const c_void,
                sites: *const u32,
                n_coarse: i32,
                block_volume: i32,
                n: i32,
                dims: *const i32,
                ls: i32,
                even_odd: i32,
                fold: *const FoldSpec,
                neighbor: i32,
                block: *const i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $prolong(
                fine: *mut $t,
                coarse: *const $t,
                p: *const c_void,
                coarse_of: *const u32,
                n_coarse: i32,
                n: i32,
                dims: *const i32,
                ls: i32,
                even_odd: i32,
                fold: *const FoldSpec,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $pass(
                out: *mut $t,
                base: *const $t,
                diag_of: *const $t,
                hops_of: *const $t,
                diag: *const $t,
                links: *const $t,
                inverse: *const $t,
                neighbor_sites: *const u32,
                odd: *const u32,
                n_coarse: i32,
                dim: i32,
                even_odd: i32,
                minus: i32,
                gamma5: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $coarse_gamma5(
                v: *mut $t,
                n_coarse: i32,
                dim: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $hop_aggregate_faces(
                faces: *mut $t,
                inside: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                kappa: f64,
                mass: f64,
                b5: f64,
                c5: f64,
                block: *const i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $fill(
                p: *mut c_void,
                fine: *const $t,
                n: i32,
                first: i32,
                dims: *const i32,
                ls: i32,
                fold: *const FoldSpec,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $rotate(x: *mut $t, c: *const f64, n: i32, vectors: i32, stream: *mut c_void);
            fn $scal(x: *mut $t, a: *const f64, n: i32, vectors: i32, stream: *mut c_void);
            fn $caxpy(
                y: *mut $t,
                x: *const $t,
                a: *const f64,
                n: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $caypx(
                y: *mut $t,
                x: *const $t,
                a: *const f64,
                n: i32,
                vectors: i32,
                stream: *mut c_void,
            );
        }

        impl DeviceReal for $t {
            fn from_f64(x: f64) -> Self {
                x as $t
            }
            fn to_f64(self) -> f64 {
                f64::from(self)
            }
            unsafe fn links_two_rows(out: *mut Self, u: *const f64, vol: i32) {
                $links_two_rows(out, u, vol, STREAM)
            }
            unsafe fn clover_term(
                out: *mut Self,
                inp: *const Self,
                clover: *const Self,
                geometry: *const Geometry,
                even_odd: i32,
                vectors: i32,
            ) {
                $clover_term(out, inp, clover, geometry, even_odd, vectors, STREAM)
            }
            unsafe fn mdwf_dslash(
                out: *mut Self,
                inp: *const Self,
                gauge: *const Self,
                geometry: *const Geometry,
                params: *const MdwfKernelParams,
                vectors: i32,
            ) {
                $mdwf(out, inp, gauge, geometry, params, vectors, STREAM)
            }
            unsafe fn hop(
                out: *mut Self,
                inp: *const Self,
                gauge: *const Self,
                from: *const Self,
                clover: *const Self,
                geometry: *const Geometry,
                kappa: f64,
                mass: f64,
                b5: f64,
                c5: f64,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
            ) {
                $hop(
                    out,
                    inp,
                    gauge,
                    from,
                    clover,
                    geometry,
                    kappa,
                    mass,
                    b5,
                    c5,
                    dagger,
                    out_even_odd,
                    vectors,
                    STREAM,
                )
            }
            unsafe fn mdwf_fifth(
                out: *mut Self,
                x: *const Self,
                a1: f64,
                y1: f64,
                z: *const Self,
                a2: f64,
                y2: f64,
                sites: i32,
                ls: i32,
                mass: f64,
                dagger: i32,
            ) {
                $fifth(out, x, a1, y1, z, a2, y2, sites, ls, mass, dagger, STREAM)
            }
            unsafe fn hop_gemm(
                out: *mut Self,
                inp: *const Self,
                gauge: *const Self,
                from: *const Self,
                matrix: *const Self,
                geometry: *const Geometry,
                mass: f64,
                b5: f64,
                c5: f64,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
            ) {
                $hop_gemm(
                    out,
                    inp,
                    gauge,
                    from,
                    matrix,
                    geometry,
                    mass,
                    b5,
                    c5,
                    dagger,
                    out_even_odd,
                    vectors,
                    STREAM,
                );
            }
            unsafe fn fifth_gemm(
                out: *mut Self,
                inp: *const Self,
                from: *const Self,
                matrix: *const Self,
                sites: i32,
                ls: i32,
            ) {
                $gemm(out, inp, from, matrix, sites, ls, STREAM)
            }
            unsafe fn gamma5(out: *mut Self, inp: *const Self, sites: i32, ls: i32, reflect: i32) {
                $gamma5(out, inp, sites, ls, reflect, STREAM)
            }
            unsafe fn even_odd_copy(
                half: *mut Self,
                full: *mut Self,
                geometry: *const Geometry,
                even_odd: i32,
                to_half: i32,
                vectors: i32,
            ) {
                $even_odd_copy(half, full, geometry, even_odd, to_half, vectors, STREAM)
            }
            unsafe fn mdwf_walls(
                out: *mut Self,
                inp: *const Self,
                sites: i32,
                ls: i32,
                s_minus: i32,
                s_plus: i32,
                to_4d: i32,
                vectors: i32,
            ) {
                $mdwf_walls(out, inp, sites, ls, s_minus, s_plus, to_4d, vectors, STREAM)
            }
            unsafe fn fold_restrict(
                coarse: *mut Self,
                fine: *const Self,
                p: *const c_void,
                sites: *const u32,
                n_coarse: i32,
                block_volume: i32,
                n: i32,
                dims: *const i32,
                ls: i32,
                even_odd: i32,
                fold: *const FoldSpec,
                neighbor: i32,
                block: *const i32,
                vectors: i32,
            ) {
                $restrict(
                    coarse,
                    fine,
                    p,
                    sites,
                    n_coarse,
                    block_volume,
                    n,
                    dims,
                    ls,
                    even_odd,
                    fold,
                    neighbor,
                    block,
                    vectors,
                    STREAM,
                )
            }
            unsafe fn fold_prolong(
                fine: *mut Self,
                coarse: *const Self,
                p: *const c_void,
                coarse_of: *const u32,
                n_coarse: i32,
                n: i32,
                dims: *const i32,
                ls: i32,
                even_odd: i32,
                fold: *const FoldSpec,
                vectors: i32,
            ) {
                $prolong(
                    fine, coarse, p, coarse_of, n_coarse, n, dims, ls, even_odd, fold, vectors,
                    STREAM,
                )
            }
            unsafe fn coarse_apply(
                out: *mut Self,
                base: *const Self,
                diag_of: *const Self,
                hops_of: *const Self,
                diag: *const Self,
                links: *const Self,
                inverse: *const Self,
                neighbor_sites: *const u32,
                odd: *const u32,
                n_coarse: i32,
                dim: i32,
                even_odd: i32,
                minus: i32,
                gamma5: i32,
                vectors: i32,
            ) {
                $pass(
                    out,
                    base,
                    diag_of,
                    hops_of,
                    diag,
                    links,
                    inverse,
                    neighbor_sites,
                    odd,
                    n_coarse,
                    dim,
                    even_odd,
                    minus,
                    gamma5,
                    vectors,
                    STREAM,
                )
            }
            unsafe fn coarse_gamma5(v: *mut Self, n_coarse: i32, dim: i32, vectors: i32) {
                $coarse_gamma5(v, n_coarse, dim, vectors, STREAM)
            }
            unsafe fn hop_aggregate_faces(
                faces: *mut Self,
                inside: *mut Self,
                inp: *const Self,
                gauge: *const Self,
                geometry: *const Geometry,
                kappa: f64,
                mass: f64,
                b5: f64,
                c5: f64,
                block: *const i32,
                vectors: i32,
            ) {
                $hop_aggregate_faces(
                    faces, inside, inp, gauge, geometry, kappa, mass, b5, c5, block, vectors,
                    STREAM,
                )
            }
            unsafe fn fold_fill(
                p: *mut c_void,
                fine: *const Self,
                n: i32,
                first: i32,
                dims: *const i32,
                ls: i32,
                fold: *const FoldSpec,
                vectors: i32,
            ) {
                $fill(p, fine, n, first, dims, ls, fold, vectors, STREAM)
            }
            unsafe fn rotate(x: *mut Self, c: *const f64, n: i32, vectors: i32) {
                $rotate(x, c, n, vectors, STREAM)
            }
            unsafe fn scal(x: *mut Self, a: *const f64, n: i32, vectors: i32) {
                $scal(x, a, n, vectors, STREAM)
            }
            unsafe fn caxpy(y: *mut Self, x: *const Self, a: *const f64, n: i32, vectors: i32) {
                $caxpy(y, x, a, n, vectors, STREAM)
            }
            unsafe fn caypx(y: *mut Self, x: *const Self, a: *const f64, n: i32, vectors: i32) {
                $caypx(y, x, a, n, vectors, STREAM)
            }
        }
    };
}

device_real!(f32: bridge_cuda_clover_term_f32, bridge_cuda_mdwf_dslash_f32, bridge_cuda_hop_f32,
    bridge_cuda_mdwf_fifth_f32, bridge_cuda_fifth_gemm_f32, bridge_cuda_hop_gemm_f32, bridge_cuda_gamma5_f32,
    bridge_cuda_even_odd_copy_f32, bridge_cuda_blas_scal_f32, bridge_cuda_blas_caxpy_f32,
    bridge_cuda_blas_caypx_f32,
    bridge_cuda_mdwf_walls_f32, bridge_cuda_fold_restrict_f32, bridge_cuda_fold_prolong_f32,
    bridge_cuda_coarse_apply_f32, bridge_cuda_coarse_gamma5_f32, bridge_cuda_hop_aggregate_faces_f32,
    bridge_cuda_fold_fill_f32, bridge_cuda_blas_rotate_f32,
    bridge_cuda_links_two_rows_f32);
device_real!(f64: bridge_cuda_clover_term_f64, bridge_cuda_mdwf_dslash_f64, bridge_cuda_hop_f64,
    bridge_cuda_mdwf_fifth_f64, bridge_cuda_fifth_gemm_f64, bridge_cuda_hop_gemm_f64, bridge_cuda_gamma5_f64,
    bridge_cuda_even_odd_copy_f64, bridge_cuda_blas_scal_f64, bridge_cuda_blas_caxpy_f64,
    bridge_cuda_blas_caypx_f64,
    bridge_cuda_mdwf_walls_f64, bridge_cuda_fold_restrict_f64, bridge_cuda_fold_prolong_f64,
    bridge_cuda_coarse_apply_f64, bridge_cuda_coarse_gamma5_f64, bridge_cuda_hop_aggregate_faces_f64,
    bridge_cuda_fold_fill_f64, bridge_cuda_blas_rotate_f64,
    bridge_cuda_links_two_rows_f64);

// Gauge links: products, exponentials, the gauge force and stout smearing (gauge.rs).
extern "C" {
    pub(super) fn bridge_cuda_links_axpy(
        d_y: *mut f64,
        a: f64,
        d_x: *const f64,
        n: usize,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_links_exp_update(
        d_u: *mut f64,
        d_p: *const f64,
        eps: f64,
        order: i32,
        vol: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_links_traceless_antihermitian(
        d_out: *mut f64,
        d_m: *const f64,
        s: f64,
        vol: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_links_mul(
        d_out: *mut f64,
        d_a: *const f64,
        d_b: *const f64,
        adjoint_a: i32,
        vol: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_gauge_force(
        d_f: *mut f64,
        d_u: *const f64,
        beta: f64,
        c_plaq: f64,
        c_rect: f64,
        dims: *const GaugeLinkDims,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_gauge_traces(
        d_plaq: *mut f64,
        d_rect: *mut f64,
        d_u: *const f64,
        with_rect: i32,
        dims: *const GaugeLinkDims,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_links_norm2(
        d_out: *mut f64,
        d_m: *const f64,
        vol: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_links_su3_check_blocks(vol: i32) -> i32;
    pub(super) fn bridge_cuda_links_su3_check(
        d_deviation: *mut f64,
        d_link: *mut f64,
        d_u: *const f64,
        tolerance: f64,
        vol: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_stout_step(
        d_v: *mut f64,
        d_u: *const f64,
        dims: *const GaugeLinkDims,
        rho: *const f64,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_stout_chain_local(
        d_sigma: *mut f64,
        d_itheta: *mut f64,
        d_sigma_prime: *const f64,
        d_u: *const f64,
        dims: *const GaugeLinkDims,
        rho: *const f64,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_stout_chain_staples(
        d_sigma: *mut f64,
        d_u: *const f64,
        d_itheta: *const f64,
        dims: *const GaugeLinkDims,
        rho: *const f64,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_links_extend(
        d_ext: *mut f64,
        d_local: *const f64,
        dims: *const GaugeLinkDims,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_links_comm_layers(
        d_buf: *mut f64,
        d_ext: *mut f64,
        mu: i32,
        first: i32,
        pack: i32,
        dims: *const GaugeLinkDims,
        stream: *mut c_void,
    );
}

// The clover term and its force (wilson.rs).
extern "C" {
    pub(super) fn bridge_cuda_clover_blocks(
        d_t: *mut f64,
        d_t_inv: *mut f64,
        d_ln_det: *mut f64,
        d_singular: *mut f64,
        d_u: *const f64,
        kappa_csw: f64,
        dims: *const GaugeLinkDims,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_clover_insertion(
        d_b_lo: *mut f64,
        d_b_hi: *mut f64,
        d_zeta: *const f64,
        d_eta: *const f64,
        coef: f64,
        vol: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_clover_log_det_insertion(
        d_b_lo: *mut f64,
        d_b_hi: *mut f64,
        d_t_inv: *const f64,
        coef: f64,
        even_odd: i32,
        dims: *const GaugeLinkDims,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_clover_leaves(
        d_m: *mut f64,
        d_u: *const f64,
        d_b_lo: *const f64,
        d_b_hi: *const f64,
        dims: *const GaugeLinkDims,
        stream: *mut c_void,
    );
}

// Dense matrices of the levels below the coarse lattice (levels.rs).
extern "C" {
    pub(super) fn bridge_cuda_dense_inverse_rows(
        d_inverse: *mut f64,
        d_a: *mut f64,
        d_rows: *const u32,
        rows: i32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn bridge_cuda_dense_abs_inverse_rows(
        d_out: *mut f64,
        d_a: *mut f64,
        d_rows: *const u32,
        rows: i32,
        n: i32,
        cutoff: f64,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn bridge_cuda_blocks_abs_inverse(
        d_out: *mut f64,
        d_a: *const f64,
        d_scratch: *mut f64,
        n_sites: i32,
        dim: i32,
        cutoff: f64,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_dense_assemble(
        d_dense: *mut f64,
        d_diag: *const f64,
        d_links: *const f64,
        d_neighbor_sites: *const u32,
        used: u32,
        n_sites: i32,
        level_dim: i32,
        stream: *mut c_void,
    );
}

// The domain-wall operator: the fifth-dimension matrices and the gemm (mdwf.rs).
extern "C" {
    pub(super) fn bridge_cuda_fifth_gemm_tf32_f32(
        d_out: *mut f32,
        d_in: *const f32,
        d_from: *const f32,
        d_m: *const f32,
        sites: i32,
        ls: i32,
        stream: *mut c_void,
    );
    pub(super) fn bridge_cuda_fifth_matrix_reals(ls: i32) -> i32;
    pub(super) fn bridge_cuda_fifth_matrix_f64(
        h_m: *mut f64,
        h_plus: *const f64,
        h_minus: *const f64,
        ls: i32,
    );
}

// The force of the hops (mdwf.rs, wilson.rs).
extern "C" {
    pub(super) fn bridge_cuda_hop_force(
        d_m: *mut f64,
        d_zeta: *const f64,
        d_eta: *const f64,
        d_g5zeta: *const f64,
        d_g5eta: *const f64,
        d_gauge: *const f64,
        geom: *const Geometry,
        coef: f64,
        comm_eta: *const super::exchange::CommInfo,
        comm_g5zeta: *const super::exchange::CommInfo,
        stream: *mut c_void,
    );
}
