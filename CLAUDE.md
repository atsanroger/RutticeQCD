# CLAUDE.md

Guidance for Claude Code (and anyone) working in this repository. Read it first; the user should
not have to repeat any of this.

RutticeQCD is lattice QCD in Rust (Wilson, clover and Möbius domain-wall fermions, solvers,
multigrids, eigensolvers, gradient flow, HMC) on the CPU and on NVIDIA GPUs. The CUDA kernels come
from Bridge++ and live in `cuda_bridge/`, their Rust side in `src/backend/cuda_bridge/`.

| Read | Before |
|---|---|
| `docs/implementation/ARCHITECTURE.md` | changing a trait, a layer or a backend |
| `docs/implementation/GPU_KERNELS.md` | writing or changing a CUDA kernel or its Rust binding |
| `docs/implementation/KERNELS_NOTE.pdf`, `MULTI_GPU_NOTE.pdf` | touching an existing kernel or a multi-GPU path |
| `docs/DEVELOPMENT.md` | adding files or tests |
| `docs/CONVENTIONS.md` | writing physics |
| `docs/USAGE.md`, `docs/TODO.md` | changing parameter files, choosing work |

## Principles

1. **The architecture is easy to understand; the complexity goes into the kernels.** Performance
   tricks stay inside a kernel or a backend and do not leak into interfaces.
2. **One algorithm, two backends.** An algorithm is written once against traits, and a backend
   supplies only what touches its memory. Both backends offer the same features.
3. **Exact and testable.** Operators on several processes give the result of one process bit for
   bit. Reductions have a fixed order, so runs repeat bit for bit.
4. **An external check, not only CI.** Tests written with the code share its assumptions. Every
   feature is compared with Bridge++ on the same input, or with a published result, an exact
   solution or a conserved quantity. For a new algorithm or kernel, write down the design and that
   check, get the user's agreement, then code.
5. **Report faithfully.** Say what was checked and what was not. Give estimates as estimates.

## Rust

- Algorithms are generic over the traits of the layer below. A solver never knows the storage, the
  backend or the number of processes. Before writing a second version of an algorithm for a
  backend, find the trait that lets one version serve both.
- Backend code stays in its module behind its feature. The rest of the crate compiles without it.
- `pub` is only for what outside code uses; the rest is `pub(crate)` or `pub(super)`. Remove what a
  refactor leaves unused.
- Building something that can fail returns a `Result`. Operations of `Vector` and `FermionOp` panic
  on a broken invariant (`must`).
- A parameter file that would run wrongly is refused with a message naming the key and the fix.
  Never ignore an option silently.
- Every `unsafe` block has a `// SAFETY:` comment, and the shapes are checked with `assert!` before a
  kernel is called.
- Environment variables are read only in `src/env.rs` and `src/diag.rs`. Options of the algorithm are
  keys of the parameter file.

## CUDA

The rules with their reasons are in `GPU_KERNELS.md`. These are broken most easily.

- Consecutive threads take consecutive sites, and a value is read from memory once.
- No atomic additions in sums. Every variant of a kernel adds its terms in the same order, with
  explicit `fma`, since nvcc fuses `a * b + c` differently in each kernel.
- A kernel that reads neighbors handles a cut lattice.
- Memory comes from `DeviceBuffer`, and a wrapper does not synchronize.
- The wrapper counts the flops and bytes of its launch (`meter`).
- Check registers and spills after an edit (`-Xptxas -v`).
- A new or changed kernel is explained in `KERNELS_NOTE` in the same commit.

## Names (Rust and CUDA alike)

- Counts are `NColor`, `NSpin`, `NSpinHalf`, `NDim`, `NComplex`; counts of stored reals end in `Reals`
  (`NColorSpinorReals`). Never `Nc` or `Nd`.
- `color` is SU(3) color only. Blocks of SAP have a `checkerboard`, probing has a `graph_color`, and
  components are `n_dof` or `n_comp`.
- The fifth dimension is `Ls` with index `s_5th`, and a Dirac index is `spin`. A name never means two
  things in one scope.
- Neff's parameter is `alpha` and his matrix `Q`. Möbius coefficients are `b`, `c` (`b5`, `c5` in C).
- Names say what a thing is, without abbreviations (`test_vectors`, `block_volume`). Never `halo`.
  Links of the neighbors are `extended`, fine fields exchange `faces`, coarse fields
  `neighbor_copies`.
- Flags or numbers whose meaning is their position are a named struct or separate arguments.
- In C, device pointers are `d_...`, host pointers `h_...`, and multi-process variants end in `_comm`.

## Writing

- Comments and docs have one idea per sentence, under about 25 words, with the point first.
  Comments explain why. Timings and the history of bugs go in `KERNELS_NOTE` or
  `cuda_bridge/HISTORY.md`.
- Write "multi-GPU", not "several GPUs". Do not join a statement and its detail with a colon.
- Papers follow `~/.claude/WRITING_STYLE.md`. A reviewer's question is answered in chat, and the audit
  trail stays in `docs/mg_background/data/manifest.tsv`.
- Internal notes derive line by line at the level of a new graduate student, with every symbol
  defined. Never label them "for beginners".
- Keep `DEVELOPMENT.md`, `USAGE.md`, `CHANGELOG.md` and `TODO.md` in step with features.

## Building and testing

```bash
cargo build --release --features cuda-bridge        # + CUDA (cmake); RUTTICE_CUDA_ARCH picks GPUs
cargo test --release --features cuda-bridge --test cuda_bridge -- --test-threads=1
cargo clippy --release --all-targets [--features cuda-bridge]   # both clean
cargo fmt
# the SIMD register types, which the other tests never compile
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=target/native \
  cargo test --release --lib --test simd --test wilson --test clover --test mdwf --test even_odd
cargo clippy --release --all-targets --features hdf5 && cargo test --release --features hdf5 --lib io::
```

- Features are `cuda-bridge`, `mpi` (needs MPI and libclang), `nccl` (`NCCL_HOME`) and `hdf5`
  (`HDF5_DIR` where pkg-config does not find it).
- Tests go in the module or `tests/<subject>.rs`, the device against the CPU in
  `tests/cuda_bridge.rs`. Several processes are compared with one through `LocalComm::run`, bit for
  bit, and the test is broken once on purpose to see it fail.
- `RUTTICE_CHECKSUM=1` prints checksums of the stages of a device run.
- The small checks use the Bridge++ configuration `examples/conf_04040408.txt` (4³×8).
