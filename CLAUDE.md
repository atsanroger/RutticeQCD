# CLAUDE.md

RutticeQCD is lattice QCD in Rust on CPUs and NVIDIA GPUs. The CUDA kernels are in `cuda_bridge/`,
their Rust side in `src/backend/cuda_bridge/`. This file holds all the rules for working here.
In `docs/implementation/`, `ARCHITECTURE.md` explains the layers, `GPU_KERNELS.md` the reasons behind
the kernel rules, and `KERNELS_NOTE.pdf` and `MULTI_GPU_NOTE.pdf` the existing kernels.

## Principles

- Keep the architecture simple. Performance tricks stay inside a kernel or a backend.
- Write an algorithm once, against traits, for both the CPU and the GPU.
- Results on several processes equal those of one bit for bit, and runs repeat bit for bit.
- Check every feature against Bridge++ or another outside result. For a new algorithm or kernel,
  agree on the design and that check with the user before coding.
- Say what was checked and what was not. Give estimates as estimates.

## Rust

- A solver never knows the storage, the backend or the number of processes. Before writing a second
  version of an algorithm for a backend, find the trait that lets one version serve both.
- Backend code stays in its module behind its feature. The rest of the crate compiles without it.
- `pub` is only for what outside code uses; the rest is `pub(crate)` or `pub(super)`. Remove what a
  refactor leaves unused.
- Building something that can fail returns a `Result`. Operations of `Vector` and `FermionOp` panic
  on a broken invariant (`must`).
- Refuse a wrong parameter file with a message naming the key and the fix. Never ignore an option
  silently.
- Every `unsafe` block has a `// SAFETY:` comment, and shapes are checked with `assert!` before a
  kernel is called.
- Read environment variables only in `src/env.rs` and `src/diag.rs`. Options of the algorithm are keys
  of the parameter file.

## Names

- `NColor`, `NSpin`, `NDim`, never `Nc` or `Nd`. Counts of stored reals end in `Reals`.
- `color` is SU(3) only. Use `checkerboard` for SAP blocks and `graph_color` for probing.
- `Ls` and `s_5th` for the fifth dimension, `spin` for the Dirac index, `alpha` for Neff's parameter,
  `b` and `c` for the Möbius coefficients.
- No abbreviations, and never `halo`. Say `extended` links, `faces`, `neighbor_copies`.
- Flags or numbers whose meaning is their position are a named struct or separate arguments.
- In C, `d_...` is device memory, `h_...` host memory, and multi-process variants end in `_comm`.

## Writing a CUDA kernel

**Layout.** A field is stored in blocks of 32 sites, the same component of the 32 sites consecutive:

```
address(component c, site n) = (⌊n/32⌋ · N_c + c) · 32 + (n mod 32)
```

- A warp is 32 threads, so consecutive threads take consecutive sites and read one transaction. Loop
  over the components inside the thread.
- A field on one parity numbers sites by x/2. Vectors follow one another, each padded to whole blocks
  (`floats_per_vector`).

**Threads.** There are two launch patterns.

- Elements that share nothing (BLAS, casts, one link or site) use the loop `GridStride` with
  `grid_size_for`. Do not write that loop by hand.
- Spinors of a site share its links, so fermion kernels use `site_grid` and `site_block`.
  `threadIdx.x` is the site and `threadIdx.y` the spinor `vector * Ls + s`, one thread per element with
  an early return past the end, at most 256 threads a block.

**Where the code goes.**

1. The kernel is a template on the precision in `cuda_bridge/include/<area>/<name>.cuh`. Shared pieces
   are `__device__ __forceinline__` functions there.
2. The launcher is in `cuda_bridge/src/<area>/<name>.cu` inside `extern "C"`, one per precision
   (`..._f32`, `..._f64`), and takes a `cudaStream_t`. A new `.cu` goes into `BRIDGE_CUDA_SOURCES` in
   `CMakeLists.txt`. Only this `.cu` includes a header that defines a kernel outside a template.
3. The declaration with a comment is in `cuda_bridge/include/bridge_cuda.h`.
4. The Rust binding is a method of a trait over the precisions (`DeviceReal`, or one of its module such
   as `CommReal`, `LevelReal`).
5. The safe wrapper is a method that checks shapes, calls the kernel and counts its flops and bytes
   (`meter::add`, `count_fine`). Bytes are every value a site reads from memory, as QUDA counts.

Functions that build a stored matrix and multiply by it end in `_assemble` and `_apply`. Write one
declaration per line, and a blank line between the stages of a long kernel.

**Memory and streams.**

- Allocate with `DeviceBuffer`, which uses a stream-ordered pool, never `cudaMalloc` in a loop.
- Launch on `STREAM` and do not synchronize in a wrapper.
- Host memory that crosses the bus often is pinned (`PinnedHost`, about 20 GB/s). A copy into a fresh
  `Vec` runs at 1.8 GB/s.

**Speed.**

- Most kernels are bound by memory. Read each value once, and fuse passes where that saves a read.
- Check registers and spills after an edit (`-Xptxas -v`). Above about 128 a thread fewer blocks fit.
  Use `__launch_bounds__`, or split the work in double precision as `hops` does.
- Shared memory has 32 banks of 4 bytes. If a warp reads a column whose rows are 128 bytes apart,
  permute the columns (`k ^ f(row)`, see `fifth_gemm.cuh`).
- Use single precision for what is corrected afterwards, and TF32 only for products whose error is
  corrected.

**The same bits every time.**

- No atomic additions in sums. Use a fixed tree in each block, then one block over the block sums.
- Bulk, boundary and whole kernels add their terms in the same order.
- nvcc fuses `a * b + c` differently in each kernel. Write what two kernels both compute with explicit
  `fma`, and a product that must stay unfused with `mul_rn`.

**Several processes.** A kernel that reads neighbors must handle a cut lattice.

- Fermion hops are templates on `Sites` and read remote neighbor terms from a `CommInfo`.
- Gauge paths read an extended field (`GaugeLinkGeometry`).
- Coarse operators find neighbors in a table that may point at `neighbor_copies`.

**Document it.** Explain a new or changed kernel and its tricks in `KERNELS_NOTE` in the same commit.

## Tests

- The device is compared with the CPU in `tests/cuda_bridge.rs`.
- Several processes are compared with one through `LocalComm::run`, bit for bit. Break the code once on
  purpose to see the test fail.
- `RUTTICE_CHECKSUM=1` prints checksums of the stages of a device run, to compare two builds.

Run before a commit:

```bash
cargo fmt && cargo clippy --release --all-targets [--features cuda-bridge]
cargo test --release
cargo test --release --features cuda-bridge --test cuda_bridge -- --test-threads=1
# after a change of SIMD code, whose register types the lines above never compile
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=target/native \
  cargo test --release --lib --test simd --test wilson --test clover --test mdwf --test even_odd
# after a change of the HDF5 code
cargo test --release --features hdf5 --lib io::
```

`RUTTICE_CUDA_ARCH` picks the GPUs to build for. The feature `mpi` needs MPI and libclang, `nccl` needs
`NCCL_HOME`, and `hdf5` needs `HDF5_DIR` where pkg-config does not find it.

## Writing

- One idea per sentence, short, the point first. Comments explain why.
- Write "multi-GPU", not "several GPUs". Do not join a statement and its detail with a colon.
- Notes derive line by line for a new graduate student. Papers follow `~/.claude/WRITING_STYLE.md`.
- Keep `docs/USAGE.md`, `DEVELOPMENT.md`, `CHANGELOG.md` and `TODO.md` in step with features.
