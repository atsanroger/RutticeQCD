# CLAUDE.md

Guidance for Claude Code (and anyone) working in this repository. Read it first; the user should
not have to repeat any of this.

## What this is

RutticeQCD: lattice QCD in Rust — Wilson, clover and Möbius domain-wall fermions, Krylov solvers,
the multigrids, eigensolvers, gradient flow and HMC — on the CPU (threads, SIMD, MPI) and on NVIDIA
GPUs through CUDA kernels extracted from Bridge++ (`cuda_bridge/`, Rust side
`src/backend/cuda_bridge/`). One Cargo package. Start with:

- `docs/implementation/ARCHITECTURE.md` — the layers, the traits between them, the backends
- `docs/implementation/GPU_KERNELS.md` — how a CUDA kernel is written and bound to Rust
- `docs/implementation/KERNELS_NOTE.pdf`, `MULTI_GPU_NOTE.pdf` — every kernel; multi-GPU runs
- `docs/DEVELOPMENT.md` (layout, tests), `docs/USAGE.md` (parameter files), `docs/TODO.md` (open items)

## Principles

1. **The architecture is easy to understand; the complexity goes into the kernels.** Clear
   structure and high performance; kernel code may be hard. Performance tricks (fusion, swizzles,
   special layouts, overlap) stay inside a kernel or a backend and are explained in
   `docs/implementation/KERNELS_NOTE`; they do not leak into interfaces. If a speed-up needs an
   architectural complication, contain it.
2. **One algorithm, two backends.** Each algorithm is written once against traits; a backend
   supplies only what touches its memory. A feature added to the algorithm is on the CPU and the
   device at once, and the two offer the same features (table in `docs/DEVELOPMENT.md`).
3. **Exact and testable.** Operators on several processes give the result of one process bit for
   bit; reductions have a fixed order, so runs repeat bit for bit.
4. **An external check, not only CI.** An AI may not implement a thing the way it was meant,
   and tests written with the code share its assumptions. So every feature needs a check from
   outside the code: this project compares its results with Bridge++ (the same input, the same
   numbers — plaquettes, ΔH, iterations, eigenvalues, correlators). Where Bridge++ has no
   counterpart, name the outside check before coding (a published result, an exact solution, a
   conserved quantity). For a new algorithm or kernel, write down the design and that check, get
   the user's agreement, then code.
5. **Report faithfully.** Say what was checked and what was not; give estimates as estimates.
   This is for reports to the user. A paper states its results; the audit trail (commits, file
   names, seeds, which run failed) stays in `docs/mg_background/data/manifest.tsv`.

## Rust

**Structure**
- Algorithms (solvers, multigrid, eigensolvers, HMC) are generic over the traits of the layer below:
  `Vector`, `LinearFn`/`LinearOp`, `FermionOp`, `EvenOdd`, `SplitParity`, `CoarseOperator`,
  `Transfer`, `MdwfBackend`, `MultigridBackend`, `SapBlocks`, `LinkField`, `ForceOp`. A solver never knows the storage, the backend
  or the number of processes.
- A backend implements those traits for its types (`Field`, `DeviceSpinor`, `DeviceCoarse`,
  `DeviceLinks`). Backend-specific code stays in its module (`src/backend/cuda_bridge`,
  `src/backend/mpi.rs`) behind its feature (`cuda-bridge`, `mpi`, `nccl`); the rest of the crate
  compiles without it.
- Before writing a second version of an algorithm for a backend, find the trait that lets one
  version serve both.
- Reductions in a `Vector` impl are summed over the processes of its lattice (`comm.sum`), so the
  layers above never see processes.

**Visibility**
- `pub` only for what outside code (apps, other users of the library) is meant to use; internal
  items are `pub(crate)` / `pub(super)`. The compiler then reports dead code.
- Do not export implementation details of a backend (buffers, kernel argument structs).
- Remove what a refactor leaves unused.

**Errors**
- Building something that can fail (an operator, a field, a parameter file) returns a `Result`
  (`CliError` for files and runs, `CudaError` for the device, `MultigridError`, ...). Operations of
  `Vector`/`FermionOp` have no error to return and panic on a broken invariant (`must`).
- Parameter files are checked when read: refuse what would run wrongly with a message naming the
  key and the fix; never silently ignore an option.

**Unsafe**
- Every `unsafe` block has a `// SAFETY:` comment saying why the pointers, sizes and aliasing are
  right. Check the shapes with `assert!` before calling a kernel.

**Style**
- Names and comments say what a thing is or does, in plain words; comments explain why. Match the
  surrounding code's density.
- Comments explain the code and its mathematics. Timings with dates and the history of bugs go in
  `docs/implementation/KERNELS_NOTE` or `cuda_bridge/HISTORY.md`.

**Names** (Rust and CUDA alike; the physics in `docs/CONVENTIONS.md`)
- Physics symbols keep their meaning. Component counts are `NColor` (3), `NSpin` (4), `NSpinHalf`
  (2), `NDim` (4), and `NComplex` (2); real-element storage counts carry the `Reals` suffix:
  `NColorReals` (6), `NColorSpinorReals` (24), `NHalfColorSpinorReals` (12), `NLinkMatrixReals`
  (18), and `NCloverReals` (72) — the same names in `cuda_bridge/include/base/constant.h` and
  Rust `src/kernel/` / `src/lattice/`. Never `Nc`/`Nd` (Bridge++'s `Nd` counts spin). `color`
  is SU(3) color only: blocks of SAP and domain decomposition are a `checkerboard`, the colors of
  a probing graph `graph_color`, a count of components `n_dof` or `n_comp`.
- The fifth dimension is `Ls`/`ls` and its index `s_5th`; a Dirac spin index is `spin`. A name
  never means two things in one scope (the field of the lift s is not reused for t̂).
- Neff's parameter is `alpha`/`neff_alpha`, never `a` or `q`; his matrix is `Q`. Möbius
  coefficients are `b`, `c` (`b5`, `c5` in C); B5 s is `B5_s`, as in the note.
- No abbreviations that hide the meaning: `test_vectors`, `block_volume`, `level_dim`,
  `parent_dim`, `even_odd` for the parity of sites in the C interface. Never `halo`: links of the
  neighbors are `extended` to a `depth`, fine fields exchange `faces`, coarse fields
  `neighbor_copies`. A CPU store that bypasses the cache is not called a stream (`cudaStream_t`).
- Flags or coefficients of one type whose meaning is their position (`(bool, bool)`,
  `[f64; 3]`) are a named struct or separate arguments. A pair of objects of the same role
  named where it is taken apart (`(op, pv): (&O, &O)`) is fine.
- Environment variables are read in `src/env.rs` (choices of a run: `RUTTICE_EXCHANGE`,
  `RUTTICE_CHECKSUM`, ...) and `src/diag.rs` (the diagnostics of the notes) only; a solver or the
  multigrid asks them. Options of the algorithm are keys of the parameter file. No
  `thread_local!` passes settings to a solver or the multigrid.
- Tests that need nothing external go in the module (`#[cfg(test)]`) or `tests/<subject>.rs`; the
  device against the CPU in `tests/cuda_bridge.rs`; several processes against one with
  `LocalComm::run`, bit for bit, broken once on purpose to see the test fail.

## CUDA

The kernels live in `cuda_bridge/include/<area>/*.cuh` (templates), their launchers in
`cuda_bridge/src/<area>/*.cu`, declarations in `cuda_bridge/include/bridge_cuda.h`. Full guide:
`docs/implementation/GPU_KERNELS.md`.

**Layout and threads**
- Fields are blocks of 32 sites, the same component of the 32 sites consecutive
  (`base/field_layout.cuh`). Give consecutive threads consecutive sites (`threadIdx.x`) so a warp reads
  one transaction; loop over a site's components inside the thread.
- Fermion kernels use a 2D grid: `threadIdx.x` the site, `threadIdx.y` the spinor of the site
  (`vector * Ls + s`; a site holds Ls × vectors spinors); the spinors of a site share its links. At most 256 threads a block.
- A field on one parity numbers sites by x/2; several vectors follow one another, each padded to
  whole blocks (`floats_per_vector`).
- A kernel over n independent elements (BLAS, casts, per-site operations of one thread a site)
  uses the grid-stride loop `for (size_t i : GridStride(n))` (`base/field_layout.cuh`) with a capped grid
  (`grid_size_for`): it covers any n, and consecutive threads take consecutive indices. Do not
  hand-write the loop. Kernels with a 2D (site, spinor of the site) grid or a block per site keep one thread
  per element and return early past the end.

**Writing a kernel**
- One declaration per line (two only for the real and imaginary part of one number); a blank line
  between the stages of a long kernel.
- A template on the precision (`Float`), shared pieces as `__device__ __forceinline__` functions
  (`a_plus_y_Y`, `load_link`, a neighbor term of the hop).
- A launcher per precision inside `extern "C"` (`..._f32`, `..._f64`), taking a `cudaStream_t`,
  declared and commented in `bridge_cuda.h`. Pointers to device memory are `d_...`, to host memory
  that data crosses to or from `h_...`; parameter structs have no prefix. Names that could be read
  two ways say which (`hop_aggregate_faces`, `graph_color`); several-process variants end in `_comm`.
- Rust binds it in a trait over the precisions (`DeviceReal` in `ffi.rs`, or a module trait such
  as `CommReal`, `LevelReal`) and wraps it in a method that checks shapes.
- Kernels are asynchronous; do not synchronize in a wrapper. Memory comes from the stream-ordered
  pool (`DeviceBuffer`), never `cudaMalloc` in a loop.
- Host memory that data crosses the bus to or from often (the stash of the bootstrap's vectors,
  anything moved every round or every solve) is pinned (`PinnedHost`, reused from a cache): into
  a new `Vec` a copy runs at 1.8 GB/s, into pinned memory at about 20 GB/s on the GPU. A copy
  into pageable memory goes at least into memory already written, never into a fresh `Vec`.
- The wrapper counts the launch (`meter::add`, `count_fine`): its flops (Bridge++'s count) and
  bytes (QUDA's convention: every value a site reads from memory). The same for a new CPU
  operator or `Vector` operation, so the run reports stay complete.

**Performance rules**
- Most kernels are bound by memory: read each value once, fuse passes where it saves a read, keep
  the order of reads coalesced.
- Watch registers (`-Xptxas -v`): above ~128 a thread fewer blocks fit; use `__launch_bounds__`
  and check for spills. Double precision may need the work split (the hops take one neighbor term at a time).
- Shared memory has 32 banks of 4 bytes: when a warp reads a column whose rows are 128 bytes apart,
  permute the columns (`k ^ f(row)`, see `fifth_gemm.cuh`) and write down the bank arithmetic.
- Single precision for what is corrected afterwards (cycles, smoothers, inner solves); TF32 only
  for products whose error is corrected.

**Determinism**
- No atomic additions in sums: a fixed tree per block, then one block over the block sums. Any
  variant of a kernel (bulk/boundary, split/whole) adds terms in the same order.
- Write the multiply-adds of anything two kernels compute (a neighbor term of the hops, a link product) as
  explicit `fma` in a fixed order, and a product that must stay unfused as `mul_rn`: nvcc fuses
  `a * b + c` kernel by kernel, so otherwise two kernels round the same sum differently.

**Several processes**
- A kernel that reads neighbors handles a cut lattice: fermion hops through `CommInfo` and the
  bulk and boundary sites; gauge paths through an extended field; coarse operators through copies of
  the neighbors' sites in the neighbor table. A kernel that reads only its own site needs nothing.

**Documentation**
- Every kernel and every trick in it is explained in `docs/implementation/KERNELS_NOTE`
  (derivation line by line, thread layout, what limits its speed); update it with the kernel.

## Writing

- Comments and docs: one idea per sentence (under ~25  words), with a subject and verb, the point first (Hsiang-nan Li's advice). Split into short sentences instead of chaining semicolons, colons, or nested parentheses.
- Papers: every sentence serves a claim of the abstract or summary, or defines something used
  later (`~/.claude/WRITING_STYLE.md` A.0); a reviewer's question is answered in chat, and the text
  changes only when a claim is wrong or unsupported.
- Internal notes (LaTeX, `docs/implementation/`, `docs/mg_background/`): derivations written out
  line by line at the level of a new graduate student, every symbol defined; never labeled "for
  beginners". Prose meant for a future wiki in Markdown.
- Keep `docs/DEVELOPMENT.md`, `USAGE.md`, `CHANGELOG.md` and `TODO.md` in step with features.

## Building and testing

```bash
cargo build --release --features cuda-bridge        # + CUDA (cmake); RUTTICE_CUDA_ARCH picks GPUs
cargo test --release --features cuda-bridge --test cuda_bridge -- --test-threads=1
cargo clippy --release --all-targets [--features cuda-bridge]   # both clean
cargo fmt
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=target/native \
  cargo test --release --lib --test simd --test wilson --test clover --test mdwf --test even_odd
cargo clippy --release --all-targets --features hdf5 && cargo test --release --features hdf5 --lib io::
```

- The last line builds the SIMD register types (AVX2/AVX-512). Without native flags they are
  not compiled, so the other tests never check them.

- Features: `cuda-bridge` (CUDA kernels), `mpi` (needs MPI and libclang), `nccl` (`NCCL_HOME`),
  `hdf5` (the HDF5 library, run with 2.2.0; `HDF5_DIR` where pkg-config does not find it, e.g.
  `/usr/lib/x86_64-linux-gnu/hdf5/serial` on Debian and Ubuntu).
- `RUTTICE_CHECKSUM=1` prints checksums of the stages of a device run, to compare builds bit by bit.
- The small checks use the Bridge++ test configuration `examples/conf_04040408.txt` (4³×8).
