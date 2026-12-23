//! The CUDA kernels of `cuda_bridge/` (extracted from Bridge++): fields on the device and the
//! operators on them. The Dirac representation, single or double precision (`DeviceReal`). One
//! process, or for the domain-wall operator several, each with its own device (`info`).
//!
//! A device field is the AoSoA layout of the kernels, 32 sites to a block: component `c` of
//! site `x` is at `((x / 32) * n + c) * 32 + x % 32` for `n` components per site, the number of
//! sites padded to a multiple of 32. The components of a spinor and of a link are in the order
//! of the fields here (spin outermost, then color, then real and imaginary part; a link row by
//! row, the four directions of a site one after the other).
//!
//! `DeviceSpinor` is a `Vector` (of one or several vectors) and the operators are `FermionOp`
//! and `EvenOdd` on it, so the solvers run on them as they are; a kernel takes all the vectors
//! of a field in one launch. Making a field or an operator returns a `CudaError` if the
//! device refuses (no memory); the operations of `Vector`, `FermionOp` and `EvenOdd` have no
//! error to return and panic if the CUDA runtime fails; a kernel that fails is noticed at the
//! next reduction or transfer, not where it was launched.

mod blas;
mod coarse;
mod coarse_neighbor_copies;
mod coarse_op;
mod columns;
pub(crate) mod correction;
mod exchange;
mod ffi;
mod field;
mod gauge;
pub mod hmc_mixed;
pub mod hmc_multigrid;
mod interpolation;
mod levels;
mod mdwf;
pub mod mdwf_backend;
pub mod multigrid;
mod pinned;
mod sap;
mod wilson;
mod wilson_multigrid;

pub use coarse::DeviceCoarse;
pub use coarse_op::DeviceCoarseOp;
pub use correction::{DeviceCorrection, DeviceParts};
#[cfg(feature = "mpi")]
pub(crate) use exchange::release_exchanges;
pub use exchange::{face_buffer_bytes, CommReal};
pub use ffi::DeviceReal;
pub use ffi::{Geometry, MdwfKernelParams};
pub(crate) use field::Stashed;
pub use field::{DeviceParities, DeviceSpinor};
pub use gauge::DeviceLinks;
pub use interpolation::DeviceBasis;
pub use levels::LevelReal;
pub use levels::{DeviceAbsMultilevel, DeviceMultilevel, MatrixFreeAdjoint};
pub use mdwf::CudaMdwf;
pub use sap::{device_sap, BlockOperator, DeviceBlocks, SapReal};
pub use wilson::{CudaClover, CudaWilson};
pub use wilson_multigrid::{device_multigrid, DeviceMultigrid, MultigridOperator, WilsonOnDevice};

use crate::app::OUT_OF_DEVICE_MEMORY;
use crate::fermion::{GaugeError, Su3Recon};
use crate::kernel::{NColorReals, NColorSpinorReals};
use crate::{Boundary, Field, Gauge, Lattice, NDim, Parity, Stencil};
use ffi::*;
use pinned::PinnedHost;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Sites per block of the device layout.
const W: usize = 32;
/// Reals of one row of the four links of a site.
const LINK_ROW: usize = NDim * NColorReals;

/// A call of the CUDA runtime failed with this code; for an allocation the device refused, how
/// much it was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaError(pub i32, pub Option<Refused>);

/// An allocation the device refused, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refused {
    pub asked: usize,
    /// Held by this program at the time (`device_memory`).
    pub held: usize,
    /// The memory of the device.
    pub total: usize,
}

/// `cudaErrorMemoryAllocation`.
const OUT_OF_MEMORY: i32 = 2;

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // SAFETY: the runtime returns a static string for any code.
        let name = unsafe { cudaGetErrorName(self.0) };
        let name = if name.is_null() {
            "unknown".into()
        } else {
            // SAFETY: a null-terminated static string of the runtime.
            unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy()
        };
        match self.1 {
            Some(r) if self.0 == OUT_OF_MEMORY => {
                let gb = |b: usize| b as f64 / (1u64 << 30) as f64;
                write!(
                    f,
                    "{OUT_OF_DEVICE_MEMORY}: {:.2} GB asked for while this program holds {:.2} GB of the {:.2} GB of the device ({name}). \
                     Less memory is needed with fewer test vectors (MultiGrid_Level1.number_of_test_vectors), \
                     fewer GCR or FGMRES directions (Solver.number_of_kept_directions), \
                     fewer right-hand sides per solve (Source.number_of_rhs_per_solve), \
                     fine_precision Single, or a smaller lattice on each device (more processes)",
                    gb(r.asked),
                    gb(r.held),
                    gb(r.total)
                )
            }
            _ => write!(f, "the CUDA runtime returned error {} ({name})", self.0),
        }
    }
}

impl std::error::Error for CudaError {}

fn check(code: i32) -> Result<(), CudaError> {
    if code == 0 {
        Ok(())
    } else {
        Err(CudaError(code, None))
    }
}

/// For the operations that have no error to return (see the top of the file).
fn must<T>(result: Result<T, CudaError>) -> T {
    result.unwrap_or_else(|e| panic!("{e}"))
}

/// Panics if a kernel launched so far could not be launched (too many threads or too much shared
/// memory for a block), without waiting for the kernels. The kernels are not waited for one by
/// one: what needs their result on the host waits (a reduction, a transfer), and an error a
/// kernel meets while it runs shows there.
fn launched() {
    // A kernel that could not be launched is not an error of the device: it is asked for.
    // SAFETY: no arguments.
    must(check(unsafe { cudaGetLastError() }));
}

static IN_USE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// exp/gpu-mem (RUTTICE_MEMDIAG): the buffers held, counted by size, printed when the device
/// refuses one (`live_buffers`).
static LIVE: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn memdiag_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::switch("RUTTICE_MEMDIAG"))
}

fn count_live(bytes: usize, add: bool) {
    if memdiag_on() {
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let n = live.entry(bytes).or_insert(0);
        if add {
            *n += 1;
        } else {
            *n = n.saturating_sub(1);
        }
    }
}

/// exp/gpu-mem (RUTTICE_MEMDIAG): the buffers of at least 32 MiB held now, by size.
pub(crate) fn live_buffers() -> String {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    live.iter()
        .rev()
        .filter(|(b, n)| **b >= 32 << 20 && **n > 0)
        .map(|(b, n)| format!("{n} x {:.3} GB", *b as f64 / (1u64 << 30) as f64))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The stream-ordered memory pool of the device the fields are allocated from, made to keep
/// what is freed for the next allocation (by default it gives it back at every
/// synchronization); null where the device has no pools, and then every field is a
/// `cudaMalloc` of its own and freeing one waits for the device.
///
/// The solvers and cycles make and drop work fields all the time (a few for every application
/// of a preconditioner): a `cudaMalloc` and a `cudaDeviceSynchronize` with `cudaFree` for each
/// costs tens of times an allocation from the pool, and every free stops the queue of kernels.
///
/// The pool is that of the device current at the first allocation; the process must use that
/// one device only (`select_device`), which is checked on every allocation.
fn pool() -> *mut c_void {
    static POOL: std::sync::OnceLock<(i32, usize)> = std::sync::OnceLock::new();
    let (pool_device, pool) = *POOL.get_or_init(|| {
        let (mut device, mut supported) = (0, 0);
        let mut pool: *mut c_void = std::ptr::null_mut();
        // SAFETY: places for the results.
        let usable = unsafe {
            cudaGetDevice(&mut device) == 0
                && cudaDeviceGetAttribute(&mut supported, MEMORY_POOLS_SUPPORTED, device) == 0
                && supported != 0
                && cudaDeviceGetDefaultMemPool(&mut pool, device) == 0
        };
        if !usable {
            // SAFETY: no arguments; the failed query is not an error of the kernels.
            unsafe { cudaGetLastError() };
            return (device, 0);
        }
        let mut keep = u64::MAX;
        let value: *mut c_void = (&mut keep as *mut u64).cast();
        // SAFETY: the attribute is a u64.
        if unsafe { cudaMemPoolSetAttribute(pool, POOL_RELEASE_THRESHOLD, value) } != 0 {
            // SAFETY: as above.
            unsafe { cudaGetLastError() };
        }
        (device, pool as usize)
    });
    let mut device = pool_device;
    // SAFETY: a place for the number.
    must(check(unsafe { cudaGetDevice(&mut device) }));
    assert_eq!(
        device, pool_device,
        "the memory pool belongs to device {pool_device}, but this thread uses device {device}: one device per process"
    );
    pool as *mut c_void
}

/// The device of this process: `RUTTICE_DEVICE` if set, else its rank among the processes of
/// its node (from MPI, else as a launcher tells it) modulo the devices it sees, so that the
/// processes of a node take one device each. Chosen once for each thread, before its first
/// allocation (the device is the runtime's state of a thread).
pub(crate) fn device_of_this_process() -> i32 {
    let mut count = 0;
    // SAFETY: a place for the number.
    if unsafe { cudaGetDeviceCount(&mut count) } != 0 || count < 1 {
        // SAFETY: no arguments; the failed query is not an error of the kernels.
        unsafe { cudaGetLastError() };
        return 0;
    }
    if let Some(d) = crate::env::parsed::<i32>("RUTTICE_DEVICE", "a device number") {
        assert!(
            (0..count).contains(&d),
            "RUTTICE_DEVICE={d}: this process sees devices 0 to {}",
            count - 1
        );
        return d;
    }
    crate::env::local_rank().unwrap_or(0) % count
}

/// Warns if processes of `comm` share a device: they compute one after another there, and their
/// fields must fit into its memory together. Every process calls it.
pub(crate) fn warn_of_shared_devices(comm: &dyn crate::Comm) {
    let mut id = [0u8; 32];
    // SAFETY: `id` has the length given with it.
    let code = unsafe {
        cudaDeviceGetPCIBusId(
            id.as_mut_ptr().cast(),
            id.len() as i32,
            device_of_this_process(),
        )
    };
    if code != 0 {
        // SAFETY: no arguments; the failed query is not an error of the kernels.
        unsafe { cudaGetLastError() };
    }
    // The node and the place on its bus name a device. A checksum of 48 bits is exact in a real.
    let mut of_rank = vec![0.0; 2 * comm.size()];
    of_rank[2 * comm.rank()] = comm.node() as f64;
    of_rank[2 * comm.rank() + 1] = (checksum_of(&id) >> 16) as f64;
    comm.sum(&mut of_rank);
    let devices: std::collections::BTreeSet<[u64; 2]> = of_rank
        .as_chunks::<2>()
        .0
        .iter()
        .map(|d| d.map(f64::to_bits))
        .collect();
    if devices.len() < comm.size() {
        crate::notice::warn(format!(
            "{} processes share {} GPU{}: start one process per GPU, or choose with RUTTICE_DEVICE",
            comm.size(),
            devices.len(),
            if devices.len() == 1 { "" } else { "s" }
        ));
    }
}

/// What the log says of the GPU of this process.
pub(crate) struct DeviceInfo {
    name: String,
    /// 80 for 8.0.
    compute_capability: i32,
    pub memory: usize,
}

impl std::fmt::Display for DeviceInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gib = self.memory as f64 / (1u64 << 30) as f64;
        write!(
            f,
            "{} (sm_{}, {gib:.1} GiB)",
            self.name, self.compute_capability
        )
    }
}

/// The GPU of this process; none where CUDA finds none.
pub(crate) fn device_info() -> Option<DeviceInfo> {
    let mut name = [0u8; 256];
    let (mut compute_capability, mut memory) = (0, 0usize);
    // SAFETY: `name` has the length given with it; places for the two numbers.
    let code = unsafe {
        bridge_cuda_device_info(
            device_of_this_process(),
            name.as_mut_ptr().cast(),
            name.len() as i32,
            &mut compute_capability,
            &mut memory,
        )
    };
    let end = name.iter().position(|c| *c == 0).unwrap_or(name.len());
    (code == 0).then(|| DeviceInfo {
        name: String::from_utf8_lossy(&name[..end]).into_owned(),
        compute_capability,
        memory,
    })
}

fn select_device() {
    thread_local! {
        static SELECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if !SELECTED.with(|s| s.replace(true)) {
        // SAFETY: a device number the runtime checks.
        must(check(unsafe { cudaSetDevice(device_of_this_process()) }));
    }
}

/// `bytes` bytes on the device, counted for `device_memory`: from the pool (`pool`), in the
/// order of the default stream. If the device refuses, what the pool keeps unused is given
/// back and the allocation tried once more.
fn device_alloc(bytes: usize) -> Result<*mut c_void, CudaError> {
    select_device();
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if bytes == 0 {
        return Ok(ptr);
    }
    let pool = pool();
    let code = if pool.is_null() {
        // SAFETY: `ptr` is a valid place for the pointer.
        unsafe { cudaMalloc(&mut ptr, bytes) }
    } else {
        // SAFETY: `ptr` is a valid place for the pointer; the pool is the device's.
        unsafe {
            match cudaMallocAsync(&mut ptr, bytes, STREAM) {
                0 => 0,
                _ => {
                    // The refusal is not an error of the kernels: not for `finish` to find.
                    cudaGetLastError();
                    cudaDeviceSynchronize();
                    cudaMemPoolTrimTo(pool, 0);
                    cudaMallocAsync(&mut ptr, bytes, STREAM)
                }
            }
        }
    };
    if code == OUT_OF_MEMORY {
        // The refusal is not an error of the kernels: not for `finish` to find.
        // SAFETY: no arguments.
        unsafe { cudaGetLastError() };
        if memdiag_on() {
            eprintln!(
                "memdiag refused {:.3} GB; held: {}\n{}",
                bytes as f64 / (1u64 << 30) as f64,
                live_buffers(),
                std::backtrace::Backtrace::force_capture()
            );
        }
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: places for the two numbers.
        if unsafe { cudaMemGetInfo(&mut free, &mut total) } != 0 {
            // SAFETY: no arguments.
            unsafe { cudaGetLastError() };
        }
        return Err(CudaError(
            code,
            Some(Refused {
                asked: bytes,
                held: IN_USE.load(Ordering::Relaxed),
                total,
            }),
        ));
    }
    check(code)?;
    count_live(bytes, true);
    PEAK.fetch_max(
        IN_USE.fetch_add(bytes, Ordering::Relaxed) + bytes,
        Ordering::Relaxed,
    );
    Ok(ptr)
}

/// Frees what `device_alloc` gave for `bytes` bytes, after the kernels that may still use it:
/// in the order of the default stream, which all of them are launched on (without a pool, by
/// waiting for the device).
///
/// # Safety
/// `ptr` came from `device_alloc(bytes)` and is not used afterwards.
unsafe fn device_free(ptr: *mut c_void, bytes: usize) {
    if bytes == 0 {
        return;
    }
    // A field may be dropped on a thread that has not allocated yet.
    select_device();
    if pool().is_null() {
        cudaDeviceSynchronize();
        cudaFree(ptr);
    } else {
        cudaFreeAsync(ptr, STREAM);
    }
    IN_USE.fetch_sub(bytes, Ordering::Relaxed);
    count_live(bytes, false);
}

/// FNV-1a of the bytes of `data`: what a buffer holds, to compare runs bit by bit.
fn checksum_of<T: Copy>(data: &[T]) -> u64 {
    // SAFETY: the bytes of a slice of plain numbers.
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    crate::numerics::fnv1a(bytes)
}

/// With `RUTTICE_CHECKSUM=1`, the checksum of `what` on the standard error: for the stages
/// inside the library (the application prints its own with its report).
pub(crate) fn trace_checksum(what: &str, sum: impl FnOnce() -> Result<u64, CudaError>) {
    if crate::env::switch("RUTTICE_CHECKSUM") {
        match sum() {
            Ok(s) => eprintln!("  checksum of {what}: {s:016x}"),
            Err(e) => eprintln!("  checksum of {what}: {e}"),
        }
    }
}

/// The bytes this program holds on the device, and the most it has held.
pub(crate) fn device_memory() -> (usize, usize) {
    (IN_USE.load(Ordering::Relaxed), PEAK.load(Ordering::Relaxed))
}

/// exp/gpu-mem (RUTTICE_MEMDIAG): the most held from here on, so that each step of the setup
/// shows its own peak.
pub(crate) fn reset_device_peak() {
    PEAK.store(IN_USE.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// The bytes of the device not held by this program now: its total memory less `device_memory`
/// (what the memory pool keeps unused counts as free, as the pool gives it out again).
pub(crate) fn device_room() -> usize {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: places for the two numbers.
    if unsafe { cudaMemGetInfo(&mut free, &mut total) } != 0 {
        // SAFETY: no arguments; the failed query is not an error of the kernels.
        unsafe { cudaGetLastError() };
        return 0;
    }
    total.saturating_sub(IN_USE.load(Ordering::Relaxed))
}

/// Reals on the device.
pub struct DeviceBuffer<T> {
    ptr: *mut T,
    len: usize,
    /// The memory is the device's: not to be sent between threads behind our back.
    _not_send: PhantomData<*mut T>,
}

impl<T: DeviceReal> DeviceBuffer<T> {
    fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    fn zeros(len: usize) -> Result<Self, CudaError> {
        let mut buffer = Self::uninitialized(len)?;
        if len > 0 {
            buffer.set_zero()?;
        }
        Ok(buffer)
    }

    fn uninitialized(len: usize) -> Result<Self, CudaError> {
        let ptr = device_alloc(len * std::mem::size_of::<T>())?;
        Ok(Self {
            ptr: ptr.cast(),
            len,
            _not_send: PhantomData,
        })
    }

    /// The reals `host`, in the precision of the buffer, on the device.
    fn from_host(host: &[f64]) -> Result<Self, CudaError> {
        let host: Vec<T> = host.iter().map(|x| T::from_f64(*x)).collect();
        Self::upload(&host)
    }

    /// The reals `host` as they are, on the device.
    fn upload(host: &[T]) -> Result<Self, CudaError> {
        let buffer = Self::uninitialized(host.len())?;
        // SAFETY: both ranges hold `len` reals: the device one was allocated with that size.
        check(unsafe {
            cudaMemcpy(
                buffer.ptr.cast(),
                host.as_ptr().cast(),
                buffer.bytes(),
                HOST_TO_DEVICE,
            )
        })?;
        Ok(buffer)
    }

    fn set_zero(&mut self) -> Result<(), CudaError> {
        // SAFETY: the range is the buffer's; all bits zero is the real 0.
        check(unsafe { cudaMemset(self.ptr.cast(), 0, self.bytes()) })
    }

    fn copy_from(&mut self, other: &Self) -> Result<(), CudaError> {
        assert_eq!(other.len, self.len);
        // SAFETY: two device ranges of `len` reals, which do not overlap (`self` is borrowed
        // mutably).
        check(unsafe {
            cudaMemcpy(
                self.ptr.cast(),
                other.ptr.cast_const().cast(),
                self.bytes(),
                DEVICE_TO_DEVICE,
            )
        })
    }

    fn download(&self) -> Result<Vec<f64>, CudaError> {
        Ok(self.download_raw()?.into_iter().map(T::to_f64).collect())
    }

    /// A checksum of the reals (`checksum_of`).
    fn checksum(&self) -> Result<u64, CudaError> {
        Ok(checksum_of(&self.download_raw()?))
    }

    /// The reals as they are, on the host.
    fn download_raw(&self) -> Result<Vec<T>, CudaError> {
        let mut host = vec![T::default(); self.len];
        self.download_into(&mut host)?;
        Ok(host)
    }

    /// The reals as they are, into `host`. Into memory already written this is several times
    /// faster than into a new `Vec`, whose pages the copy first has to fault in (0.035 s against
    /// 0.16 s for 0.27 GB on the GPU).
    fn download_into(&self, host: &mut [T]) -> Result<(), CudaError> {
        assert_eq!(host.len(), self.len, "the host range must hold the buffer");
        // SAFETY: both ranges hold `len` reals (asserted for the host one; the device one was
        // allocated with that size), and `host` is borrowed mutably, so nothing else reads it.
        check(unsafe {
            cudaMemcpy(
                host.as_mut_ptr().cast(),
                self.ptr.cast_const().cast(),
                self.bytes(),
                DEVICE_TO_HOST,
            )
        })
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `device_alloc` with this size and is freed once.
        unsafe { device_free(self.ptr.cast(), self.len * std::mem::size_of::<T>()) }
    }
}

/// Where component `c` of site `x` is, with `n` components per site.
#[inline]
fn at(c: usize, x: usize, n: usize) -> usize {
    ((x / W) * n + c) * W + x % W
}

fn padded(sites: usize) -> usize {
    sites.div_ceil(W) * W
}

/// The geometry the kernels take for fields of `ls` spinors per site on the local lattice of
/// `lat` (on several processes the boundaries of the directions cut between them are those of
/// `exchange::CommExchange`).
fn geometry(lat: &Lattice, boundary: [Boundary; NDim], ls: usize) -> Geometry {
    let sites = lat.num_sites();
    let bc = boundary.map(|b| match b {
        Boundary::Periodic => 1,
        Boundary::Antiperiodic => -1,
        Boundary::Dirichlet => 0,
        Boundary::Phase(..) => {
            panic!("the CUDA kernels take periodic, antiperiodic and Dirichlet boundaries")
        }
    });
    Geometry {
        dims: lat.local.map(|l| l as i32),
        ls: ls as i32,
        bc,
        vol: sites as i32,
        link_rows: 3,
    }
}

/// How every operator of this run keeps the links it takes, by the key `su3_recon` of the
/// parameter file. It is `Su3Recon::Auto` until `set_su3_recon`.
static SU3_RECON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets how the operators of the device keep the links they take from now on.
pub fn set_su3_recon(recon: Su3Recon) {
    let n = match recon {
        Su3Recon::Auto => 0,
        Su3Recon::Twelve => 1,
        Su3Recon::Eighteen => 2,
    };
    SU3_RECON.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// The choice `set_su3_recon` made.
pub fn su3_recon() -> Su3Recon {
    match SU3_RECON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Su3Recon::Twelve,
        2 => Su3Recon::Eighteen,
        _ => Su3Recon::Auto,
    }
}

/// The links of an operator on the device, zero until `set`. `su3_recon` says whether they are
/// kept whole or as their first two rows, from which `load_link` of `fermion/hops.cuh` rebuilds
/// the third.
struct DeviceGauge<T> {
    lat: Arc<Lattice>,
    links: DeviceBuffer<T>,
    rows: usize,
}

impl<T: DeviceReal> DeviceGauge<T> {
    fn new(lat: &Arc<Lattice>) -> Result<Self, CudaError> {
        Ok(Self {
            lat: lat.clone(),
            links: DeviceBuffer::zeros(padded(lat.num_sites()) * 3 * LINK_ROW)?,
            rows: 3,
        })
    }

    /// How many rows of each link to keep, where `outside` is the first link of this process that
    /// is not in SU(3). The processes agree, so an operator keeps its links on several processes
    /// as on one, and with `12` all of them refuse.
    fn rows_for(&self, outside: Option<GaugeError>) -> Result<usize, GaugeError> {
        let recon = su3_recon();
        if recon == Su3Recon::Eighteen {
            return Ok(3);
        }
        let mut count = [f64::from(u8::from(outside.is_some()))];
        if self.lat.comm.size() > 1 {
            self.lat.comm.sum(&mut count);
        }
        match (recon, count[0] == 0.0) {
            (_, true) => Ok(2),
            (Su3Recon::Twelve, false) => {
                Err(outside.unwrap_or(GaugeError::NotSpecialUnitaryElsewhere))
            }
            _ => Ok(3),
        }
    }

    /// The links `u`, and the geometry told how they are kept.
    fn set(&mut self, u: &Field<f64, Gauge>, geometry: &mut Geometry) -> Result<(), GaugeError> {
        if u.lattice().local != self.lat.local {
            return Err(GaugeError::LatticeMismatch);
        }
        let sites = self.lat.num_sites();
        let outside = match su3_recon() {
            Su3Recon::Eighteen => None,
            _ => crate::fermion::first_not_su3(u),
        };
        let rows = self.rows_for(outside)?;
        // The rows of a link one after the other, the links of a site one after the other.
        let (reals, kept) = (rows * LINK_ROW, 6 * rows);
        let mut host = vec![0.0; padded(sites) * reals];
        for mu in 0..NDim {
            for x in 0..sites {
                for (c, v) in u.site(mu, x)[..kept].iter().enumerate() {
                    host[at(kept * mu + c, x, reals)] = *v;
                }
            }
        }
        self.links = must(DeviceBuffer::from_host(&host));
        self.rows = rows;
        geometry.link_rows = rows as i32;
        Ok(())
    }

    /// As `set` for links already on the device, such as the smeared links of HMC. The device
    /// checks whether they are in SU(3).
    fn set_on_device(
        &mut self,
        u: &DeviceLinks,
        geometry: &mut Geometry,
    ) -> Result<(), GaugeError> {
        if u.lat.local != self.lat.local {
            return Err(GaugeError::LatticeMismatch);
        }
        let outside = match su3_recon() {
            Su3Recon::Eighteen => None,
            _ => u.first_not_su3(),
        };
        let rows = self.rows_for(outside)?;
        // Storing the links of an operator is not counted (nor on the CPU).
        self.links = if rows == 2 {
            u.two_rows()
        } else {
            let mut links = must(DeviceBuffer::<T>::uninitialized(u.data.len));
            cast(&mut links, &u.data);
            links
        };
        self.rows = rows;
        geometry.link_rows = rows as i32;
        Ok(())
    }
}

/// Bridge++'s count for the eight neighbor terms of the hops of one spinor.
const HOP_FLOPS: f64 = 1320.0;

/// Counts work on the fine lattice (`meter`): `sites` sites with `site_spinors` spinors each (the
/// fifth dimension times the vectors), `flops` and `spinors_moved` spinors read or written for
/// every one of them, and `site_reals` read once per site (links, clover blocks), shared by its
/// spinors. As QUDA counts its kernels: every value a site reads from memory, the caches left
/// out.
fn count_fine<T>(
    sites: usize,
    site_spinors: usize,
    flops: f64,
    spinors_moved: f64,
    site_reals: f64,
) {
    let n = (sites * site_spinors) as f64;
    let size = std::mem::size_of::<T>();
    let bytes = (n * spinors_moved * 24.0 + sites as f64 * site_reals) * size as f64;
    crate::meter::add(crate::meter::Work::Fine, size, n * flops, bytes);
}

/// The reals of the eight links the hops of a site read.
fn hop_link_reals(geometry: &Geometry) -> f64 {
    8.0 * 6.0 * geometry.link_rows as f64
}

/// Counts the hops of `inp` (`hops`, the parts of the several processes): eight neighbors and
/// the result a spinor, one more with `from`, whose subtraction is `subtract` flops.
fn count_hops<T: DeviceReal>(
    geometry: &Geometry,
    inp: &DeviceSpinor<T>,
    from: bool,
    subtract: f64,
    extra_flops: f64,
    extra_site_reals: f64,
) {
    let (flops, spinors) = if from {
        (HOP_FLOPS + subtract, 10.0)
    } else {
        (HOP_FLOPS, 9.0)
    };
    count_fine::<T>(
        inp.sites(),
        inp.ls * inp.vectors,
        flops + extra_flops,
        spinors,
        hop_link_reals(geometry) + extra_site_reals,
    );
}

/// The number the kernels have for the sites a field is on: the parity, or -1 for the whole
/// lattice.
fn parity_number(parity: Option<Parity>) -> i32 {
    parity.map_or(-1, |p| p.index() as i32)
}

/// The fifth dimension in the hops of an operator: the mass and (b, c) of `b − c Y`. Those of a
/// four-dimensional operator: no Y.
#[derive(Clone, Copy)]
pub struct FifthInHops {
    mass: f64,
    b: f64,
    c: f64,
}

impl FifthInHops {
    const NONE: Self = Self {
        mass: 0.0,
        b: 1.0,
        c: 0.0,
    };
}

/// `out = H (b − c Y) inp`, or with `H†`, H the hops of the Wilson kernel at `kappa`: on the
/// whole lattice (`to` none), or `out` on the sites of parity `to` and `inp` on the others.
/// With `from`, a field on the sites of `out`, `out = from −` that; with the clover blocks
/// `clover` as well, `out = T from + H inp` (the clover operator; one spinor a site). Every
/// vector of the fields. On several processes (`exchange`) the faces of `inp` travel while the
/// bulk is computed, then the boundary (`CommExchange::around`), with the result of one process.
#[allow(clippy::too_many_arguments)]
fn hops<T: DeviceReal>(
    (gauge, geometry, exchange): (
        &DeviceGauge<T>,
        &Geometry,
        Option<&exchange::CommExchange<T>>,
    ),
    out: &mut DeviceSpinor<T>,
    inp: &DeviceSpinor<T>,
    from: Option<&DeviceSpinor<T>>,
    clover: Option<&DeviceBuffer<T>>,
    kappa: f64,
    fifth: FifthInHops,
    dagger: bool,
    to: Option<Parity>,
) {
    let ls = geometry.ls as usize;
    assert!(inp.is(out, ls, to.map(Parity::flip)) && out.ls == ls);
    assert_eq!(out.data.len, inp.data.len);
    assert!(clover.is_none() || (from.is_some() && ls == 1));
    out.parity = to;
    // The clover term: NColor NSpin (2 + 48 NColor) flops a spinor and the 2 NColor NSpin additions that join it to
    // the hops (as the CPU's `CloverDiag`), its 72 reals read once a site.
    let (site_flops, site_reals) = if clover.is_some() {
        ((12 * (2 + 48 * 3) + 2 * 12) as f64, 72.0)
    } else {
        (0.0, 0.0)
    };
    // The B of domain-wall fermions is counted by `CudaMdwf`, which knows when it is there.
    let subtract = match ls {
        1 => 48.0,
        _ => crate::meter::flop_scheme().subtract(),
    };
    count_hops(
        geometry,
        inp,
        from.is_some(),
        subtract,
        site_flops,
        site_reals,
    );
    let from = match from {
        Some(f) => {
            assert!(f.is(out, ls, to) && f.data.len == out.data.len);
            f.data.ptr.cast_const()
        }
        None => std::ptr::null(),
    };
    let clover = clover.map_or(std::ptr::null(), |c| c.ptr.cast_const());
    let gauge = gauge.links.ptr.cast_const();
    let Some(exchange) = exchange else {
        // SAFETY: the spinor buffers hold the sites of the lattice or of one parity, as the
        // kernel is told; the links are those of the whole lattice, the clover blocks those
        // of every site; `out` is not `inp`; null `from` and `clover` are not read.
        unsafe {
            T::hop(
                out.data.ptr,
                inp.data.ptr,
                gauge,
                from,
                clover,
                geometry,
                kappa,
                fifth.mass,
                fifth.b,
                fifth.c,
                i32::from(dagger),
                parity_number(to),
                inp.vectors as i32,
            );
        }
        return;
    };
    exchange.around(
        geometry,
        gauge,
        inp,
        to,
        fifth,
        dagger,
        |info, computed_sites| {
            // SAFETY: as above; the buffers of `info` are those of this output.
            unsafe {
                T::hop_comm(
                    out.data.ptr,
                    inp.data.ptr,
                    gauge,
                    from,
                    clover,
                    geometry,
                    kappa,
                    fifth,
                    i32::from(dagger),
                    parity_number(to),
                    inp.vectors as i32,
                    info,
                    computed_sites,
                );
            }
        },
    );
}

/// `dst = src`, from one precision to another, counted as a copy of the whole buffer (for the
/// casts of a setup; fields count their lattice reals and call `cast`).
fn convert<T: DeviceReal, U: DeviceReal>(dst: &mut DeviceBuffer<T>, src: &DeviceBuffer<U>) {
    crate::solver::preconditioner::multigrid::count::copy(dst.len, std::mem::size_of::<T>());
    cast(dst, src);
}

/// `convert` without its count.
fn cast<T: DeviceReal, U: DeviceReal>(dst: &mut DeviceBuffer<T>, src: &DeviceBuffer<U>) {
    use std::any::TypeId;
    assert_eq!(dst.len, src.len);
    let n = dst.len;
    let (t, u) = (TypeId::of::<T>(), TypeId::of::<U>());
    // SAFETY: two device buffers of `len` reals, of the types the checks say.
    unsafe {
        if t == TypeId::of::<f32>() && u == TypeId::of::<f64>() {
            bridge_cuda_cast_f64_to_f32(dst.ptr.cast(), src.ptr.cast_const().cast(), n, STREAM);
        } else if t == TypeId::of::<f64>() && u == TypeId::of::<f32>() {
            bridge_cuda_cast_f32_to_f64(dst.ptr.cast(), src.ptr.cast_const().cast(), n, STREAM);
        } else {
            assert_eq!(t, u);
            must(check(cudaMemcpy(
                dst.ptr.cast(),
                src.ptr.cast_const().cast(),
                dst.bytes(),
                DEVICE_TO_DEVICE,
            )));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmc::Mseries;
    use crate::kernel::NLinkMatrixReals;

    extern "C" {
        fn bridge_cuda_gauge_from_bridge_f32(
            d_links: *mut f32,
            d_bridge: *const f32,
            dims: *const ffi::GaugeLinkDims,
            bridge_layout: i32,
            ieo_origin: i32,
            link_rows: i32,
            stream: *mut c_void,
        );
        fn bridge_cuda_gauge_from_bridge_f64(
            d_links: *mut f64,
            d_bridge: *const f64,
            dims: *const ffi::GaugeLinkDims,
            bridge_layout: i32,
            ieo_origin: i32,
            link_rows: i32,
            stream: *mut c_void,
        );
    }

    /// The number Bridge++ gives the link of direction `mu` at `x`: `AIndex_lex` with every
    /// direction padded (`ieo_origin` none), `AIndex_eo` with the even sites before the odd.
    fn bridge_site(x: usize, mu: usize, local: [usize; NDim], ieo_origin: Option<usize>) -> usize {
        let volume: usize = local.iter().product();
        let Some(origin) = ieo_origin else {
            return x + padded(volume) * mu;
        };
        let mut rest = x;
        let mut parity = origin;
        for extent in local {
            parity += rest % extent;
            rest /= extent;
        }
        x / 2 + (parity % 2 + 2 * mu) * (volume / 2)
    }

    /// The links in Bridge++'s layout, converted on the device, are those `DeviceGauge::set`
    /// stores, bit for bit.
    fn conversion_is_set<T: DeviceReal>(
        u: &Field<f64, Gauge>,
        rows: usize,
        ieo_origin: Option<usize>,
        convert: impl Fn(*mut T, *const T, *const ffi::GaugeLinkDims),
    ) {
        let lat = u.lattice().clone();
        let mut geometry = geometry(&lat, [Boundary::Periodic; NDim], 1);
        let mut expected = DeviceGauge::<T>::new(&lat).unwrap();
        expected.set(u, &mut geometry).unwrap();
        assert_eq!(expected.rows, rows);

        let mut host = vec![0.0; padded(lat.num_sites()) * NDim * NLinkMatrixReals];
        for mu in 0..NDim {
            for x in 0..lat.num_sites() {
                let site = bridge_site(x, mu, lat.local, ieo_origin);
                for (k, v) in u.site(mu, x).iter().enumerate() {
                    host[at(k, site, NLinkMatrixReals)] = *v;
                }
            }
        }
        let bridge = DeviceBuffer::<T>::from_host(&host).unwrap();
        let links = DeviceBuffer::<T>::zeros(expected.links.len).unwrap();
        let dims = ffi::GaugeLinkDims {
            local: lat.local.map(|n| n as i32),
            depth: [0; NDim],
        };
        convert(links.ptr, bridge.ptr.cast_const(), &dims);
        // Both begin as zeros, so the padding is equal too.
        let (links, expected) = (
            links.download().unwrap(),
            expected.links.download().unwrap(),
        );
        assert!(
            links.iter().zip(&expected).all(|(a, b)| a == b),
            "{:?}, {rows} rows, ieo_origin {ieo_origin:?}",
            lat.local
        );
    }

    #[test]
    fn links_of_bridge_are_converted_as_set_stores_them() {
        let text =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/conf_04040408.txt");
        let lat = Lattice::single_node([4, 4, 4, 8]);
        let su3 = crate::io::read_bridge_text(&text, &lat).unwrap();
        // Links outside SU(3), which are kept with 3 rows; the second lattice needs padding.
        let any = |lat: &Arc<Lattice>| {
            let mut u = Field::<f64, Gauge>::gauge(lat);
            let mut rng = Mseries::new(7);
            for mu in 0..NDim {
                for x in 0..lat.num_sites() {
                    u.site_mut(mu, x).fill_with(|| rng.uniform());
                }
            }
            u
        };
        let (any, small) = (any(&lat), any(&Lattice::single_node([2, 2, 2, 6])));
        for (u, rows, origin) in [
            (&su3, 2, None),
            (&su3, 2, Some(0)),
            (&su3, 2, Some(1)),
            (&any, 3, None),
            (&any, 3, Some(0)),
            (&any, 3, Some(1)),
            (&small, 3, None),
        ] {
            let (layout, ieo) = (origin.is_some() as i32, origin.unwrap_or(0) as i32);
            // SAFETY: device buffers of the sizes the kernel reads and writes for these
            // extents and rows, and extents that live through the call.
            conversion_is_set::<f64>(u, rows, origin, |links, bridge, dims| unsafe {
                bridge_cuda_gauge_from_bridge_f64(
                    links,
                    bridge,
                    dims,
                    layout,
                    ieo,
                    rows as i32,
                    STREAM,
                )
            });
            // SAFETY: as above.
            conversion_is_set::<f32>(u, rows, origin, |links, bridge, dims| unsafe {
                bridge_cuda_gauge_from_bridge_f32(
                    links,
                    bridge,
                    dims,
                    layout,
                    ieo,
                    rows as i32,
                    STREAM,
                )
            });
        }
    }
}
