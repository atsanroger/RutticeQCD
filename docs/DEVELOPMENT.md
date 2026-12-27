# Development

For those who change the code: how it is laid out, how it is checked, and what is not there
yet.

## Structure

One Cargo package, `ruttice`.

| Directory | Contents |
|---|---|
| `src/` | the library, one directory per subject (below) |
| `apps/` | the programs: `ruttice`, `ruttice-bench`, and with the feature `mpi` `ruttice-mpi`, `ruttice-bench-mpi` and `ruttice-mpi-check` |
| `tests/` | the checks described above, one file per subject; `tests/data/` holds reference values |
| `examples/` | the parameter-file examples and `pion.rs` (the library used directly), listed in `examples/README.md`; `bench/` the programs that time kernels and operators, `studies/` the diagnostics behind the notes (declared in `Cargo.toml` by name) |
| `docs/` | `COMPARISON.md`; `mg_background/`, the notes on the multigrid; `implementation/`, how the program is built: its architecture (`ARCHITECTURE.md`), writing a GPU kernel (`GPU_KERNELS.md`), every CUDA kernel (`KERNELS_NOTE`), multi-GPU runs (`MULTI_GPU_NOTE`, with an evaluation of NVSHMEM) |

| Directory under `src/` | Contents |
|---|---|
| `field` | fields, storage types, the vector and linear-operator interfaces |
| `lattice` | lattice geometry, neighbor tables, even-odd decomposition, loops over sites in parallel |
| `comm` | communication between processes |
| `backend` | backends that need an external library: the communicator on MPI (feature `mpi`) |
| `kernel` | arithmetic on single sites: complex numbers, color matrices, spinors, gamma matrices, SIMD lanes |
| `numerics` | small dense linear algebra; rational approximations |
| `io` | reading and writing gauge configurations |
| `gauge` | plaquette, field strength, gauge fixing, smearing, products of links along paths |
| `fermion` | the Wilson, clover and Möbius domain-wall operators; even-odd preconditioning |
| `solver` | Krylov solvers, mixed precision, and under `preconditioner` the polynomial preconditioners and the multigrids |
| `hmc` | actions and their forces, integrators |
| `measure` | sources; meson and proton correlators, with momentum; three-point functions by a sequential source through the sink (`Sink`, `sequential_source`, `current_insertion`, `conserved_charge`) |
| `app` | parameter files, building what they name, running and reporting |

Files with the same role have the same name. Under `fermion`, each fermion has

| File | Role |
|---|---|
| `mod.rs` | the operator, its parameters, what it is |
| `site.rs` | the part that acts within a site (the clover term; the fifth dimension) |
| `lexical.rs` | the operator on all sites, in lexical order |
| `even_odd.rs` | its even-odd blocks and the operators made of them |

and what only it has: `wilson/` the sweep of the hopping term (`sweep*.rs`), which the other
two are built on; `mdwf/quark_4d.rs` the four-dimensional quark fields of five-dimensional
ones. Clover fermions are the Wilson operator with another site term, so `clover/` has only
`mod.rs` and `site.rs`. The multigrids are named the same way
(`multigrid/wilson.rs`, `mdwf_even_odd.rs`, `mdwf_lexical.rs`; the even-odd one keeps its
cycle in `mdwf_cycle.rs` and its test vectors in `mdwf_vectors.rs`), and so are the actions of
HMC (`hmc/gauge_action.rs`, `fermion_action.rs`, `even_odd.rs`, `rational.rs`).

A field is `Field<T, Kind, Sites, Layout>`: the storage type (`f32`, `f64`), what it holds
(`Gauge`, `Spinor`, `Coarse`), which sites (`Lexical`: all of them in lexical order;
`Half`: those of one parity) and how they are laid out (`Aos`: site by site; `Aosoa<W>`:
blocks of W sites, one per SIMD lane). The solvers know only vectors and linear maps;
nothing outside `solver::preconditioner::multigrid` knows about fermions.

### One algorithm, two backends

The CPU and the device (`backend::cuda_bridge`) do the same things because each algorithm is
written once, against traits, and a backend supplies only the parts that touch its memory:
operators, fields, kernels. A feature added to the algorithm is then on both; a backend refuses
an option only where it lacks a kernel. For the domain-wall fermions (decided 2026-10-23, done
2026-10-24):

| Algorithm, written once | What a backend supplies |
|---|---|
| the operators of the even sites: `PvRatio`, `SchurFactor`, `AfterQ`, `adjoint_by_gamma5` (`fermion::even_odd`) | `EvenOdd` for its operator (`Mdwf`, `CudaMdwf`) |
| the pseudofermion actions of Wilson and clover fermions, Rational included, and how a parameter file wires them (`hmc::TwoFlavor`, `TwoFlavorEo`, `TwoFlavorRatio`, `Rational`; `app::hmc::wilson_type`) | `ForceOp`, `EvenOddForceOp`: the hop derivative, the clover term's insertion and leaves, ln det T (`Wilson`, `Clover`, `CudaWilson`, `CudaClover`) |
| the coarse correction and the cycle: `Correction`, `TwoGrid` (the cycle of both multigrids, over its smoothing `Smooths`), `Chebyshev` | P, the coarse operators, the levels below the coarse lattice |
| the steps of the setup of the multigrid: the filter (`low_modes`), the rounds of the bootstrap and which of them take the levels below the coarse lattice (`bootstrap_rounds`), the vectors s and t̂ that P is made of (`lifted_vectors`) | where the test vectors wait during a round (`Waiting`: in place, or on the host), P from s and t̂, the coarse correction of a round |
| the setup of the multigrid as the propagator runs and HMC take it: what the file asks (`MdwfMultigridSettings`, from `MultigridBlock::mdwf_settings` for both), the test vectors from a checkpoint or the filter and the bootstrap, P, the levels, the coarse parts, the tops of the smoothers, all of the cycle in its precision (`solver::preconditioner::multigrid::MdwfBackend::rebuild`) | `MdwfBackend`: its fields and the kernels of those steps, the cycles made of the parts (`OnCpu`, `cuda_bridge::mdwf_backend::OnDevice`) |
| the multigrid of HMC: when to set up, bootstrap or rebuild, the cache, the retries before CG, the solves with D (Neff's α by the left form and Q) and with D† (`hmc::dwf_multigrid::with_solves`) | — |
| the multigrid of Wilson and clover fermions: the setup (test vectors, setup iterations, P, the coarse operator, the levels) and the cycle (`multigrid::WilsonMultigrid`); its kept test vectors in HMC (`MultigridSetup::cycle_on`); the cycle on the even sites (`fermion::OnParity`) | `MultigridBackend`: P from test vectors, the coarse operator, the smoother (`WilsonOnCpu`, `cuda_bridge::WilsonOnDevice`) |
| SAP: the cycles, colors and minimal-residual steps (`multigrid::Sap`) | `SapBlocks`: the block operator, a step on every block, keeping one color (`CpuBlocks`, `cuda_bridge::DeviceBlocks`) |
| mixed precision: CG on D†D or K†K in single precision, with Q for Neff's α, for the defect correction of HMC and the reliable updates of the CGNE of the propagators (`fermion::SingleAll`, `SingleEven`) | `SingleOperator`: its operator in single precision |
| the eigensolver run: the operator of the mode, the start vector, Lanczos or Arnoldi (`app::eigen`) | `EigenBackend`: its operators, the start vector on it |
| the propagator run: sources, solves, the four-dimensional fields, the measurements (`app::mdwf::solve_sources`) | where the fields live |

Before this (2026-10-24), the multigrid of HMC, the mixed solvers and the setup of the
propagator runs were written once per backend, and the copies had drifted apart (Neff's α, the
levels and the precision of the cycle in the multigrid of HMC on the device only; mixed CGNE of
the propagators on the device only; the coarse operators of a cycle in single precision probed
in single precision by the propagator runs and in double by HMC on the device). The propagator
runs keep only what is theirs: the smoother of the CPU in the SIMD layouts
(`PvEoCycle::from_parts_in_layout`) and their reports.

### Using it as a library

The program is a thin layer over the library; anything it does can be done from Rust code.
The shortest complete example is [examples/pion.rs](../examples/pion.rs). Its core:

```rust
let lat = Lattice::single_node([4, 4, 4, 8]);
let u = read_bridge_text(&path, &lat)?;

let mut op = Wilson::<f64>::new(&lat, WilsonParams { kappa, boundary });
op.set_gauge(&u)?;

let b = point_source::<f64>(&lat, [0, 0, 0, 0]);   // twelve right-hand sides
let mut s = b.zeros_like();
solve_even_odd(&op, index, &mut s, &b, |schur, x_e, rhs| {
    solve_cgne(&mut Cg::new(stop), schur, x_e, rhs)
})?;

let c = pion_correlator(&s);                        // one value per time slice
```

## Tests

Two kinds of checks run with `cargo test`.

**Checks that need nothing else.** Properties the result must have whatever the numbers
are: gauge covariance, the free-field result for a plane wave, D† being the adjoint of D,
the solution of a linear system satisfying it when put back, the same answer from every
solver and every layout of the fields, the same bits for any number of threads, the
operators on several processes giving the bits of one and the global sums adding the
processes' parts in rank order (`LocalComm`, and MPI in `ruttice-mpi-check`), forces
being the derivatives of their actions, the charge of the conserved vector current in
three-point functions (constant between source and sink, its jump the number of quarks
times the two-point function).

**Comparisons with Bridge++.** The plaquette; the Wilson, clover and domain-wall operators
applied to a vector; solver iteration counts; meson correlators in thirteen channels on
every time slice, for one and two quark flavors and for point and smeared sources, with
and without Coulomb gauge fixing; meson correlators at ten momenta and the proton correlator
(numbers no Bridge++ test checks, printed by a driver linked to Bridge++); the domain-wall pion
correlator; and one trajectory of
Bridge++'s HMC tests of the actions Ruttice has (quenched, Wilson, clover, domain-wall over
Pauli-Villars fields, RHMC, even-odd Wilson). The comparisons of the solves are written down
in [docs/COMPARISON.md](COMPARISON.md). They are our comparisons with the numbers Bridge++
prints; the Bridge++ developers have not reviewed them. What Bridge++ does not compute (the
domain-wall multigrid, the low-mode probe, `A4_A4`) has only the checks above.

The comparisons read a Bridge++ test configuration, `conf_04040408.txt` (4³ × 8), that ships
with Bridge++ under the GPL; a copy is in `examples/`, where `cargo test` finds it. A file of
the same name in `run/` takes its place, and a directory of your own can be named instead:

```bash
RUTTICE_BRIDGE_TESTS=/path/to/that/directory cargo test
```

**Without the file those comparisons print `SKIPPED` and count as passed**, and the rest
still run: to know that the comparisons ran, look for `SKIPPED` in the output of
`cargo test -- --nocapture`.

**Build the SIMD tests a second time with native flags.** The register lane types (AVX2,
AVX-512) are compiled only with `-C target-cpu=native`. Without the flags the tests check the
portable fallback, not the register types. Kept in a target directory of its own:

```bash
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=target/native \
  cargo test --release --lib --test simd --test wilson --test clover --test mdwf --test even_odd
```

## Continuous integration

GitHub runs `.github/workflows/ci.yml` on every push to a branch that changes more than documents.
Its machines have no GPU.

| Job | What it checks |
|---|---|
| fmt and clippy | the format, and no warnings of clippy without features |
| tests | all CPU tests, with debug assertions and checks for integer overflow; fails where a comparison with Bridge++ was skipped |
| AVX2 tests, AVX-512 clippy | the tests of the SIMD code with AVX2; for AVX-512 only that it compiles |
| MPI | clippy, and the programs under `mpirun` against one process |
| HDF5 | clippy, and the reading and writing of configurations |
| CUDA and NCCL, compiled only | the kernels compile for one architecture, clippy, and the GPU tests link |

**No result of the GPU is checked there.** The GPU tests run by hand on a machine with a GPU, before
a merge into `main`:

```bash
.github/gpu_tests.sh
```

With `--report` the script also marks the commit on GitHub as passed or failed. This needs a token in
`RUTTICE_GITHUB_TOKEN` that may write commit statuses. The log is not sent.

The version of Rust is fixed in the workflow (`RUST_VERSION`), so that a new clippy cannot fail an
unchanged commit. Raise it now and then.

## Branches

`main` is the code we release; every release on GitHub, and its Zenodo DOI, is cut from it.
Each branch named `exp/*` holds an experiment, a method under test or a diagnostic of one. They
keep the record of those runs and are not maintained. A result from such a branch holds for
its commit; the commits behind the numbers of the multigrid note are listed in
`docs/mg_background/data/manifest.tsv`. Code taken into another program, such as Bridge++,
should come from a release of `main`.

The domain-wall multigrid is still changing. The multigrid note
(`docs/mg_background/MDWF_MULTIGRID_NOTE`, Sec. III) defines two coarse operators of the quark
factor. The first is P† D P with one basis shared by the quark and Pauli–Villars factors, the
coarsening of D itself; `main` runs it by default, and the note uses it for every result at
L_s = 8 (32 test vectors). The second is P_q† D B5⁻¹ P_q, with B5 = b − cY and separate bases
for the two factors (the split basis), chosen by `MultiGrid.basis : Split` (the default is
`Shared`, [USAGE.md](USAGE.md)); the note uses it at L_s = 16 in setup B (M5 = 1.8, bare
links), where the shared basis stalls, and compares the two at L_s = 8 and 16 (Sec. V.E). The
variables `RUTTICE_DSYM` and `RUTTICE_SPLIT` that chose it before stop a run. The bootstrap of
the note is the automatic rule with rounds added where GCR stalls
(`Setup.bootstrap_maximum_number_of_rounds : 8`, [USAGE.md](USAGE.md)).

Three `RUTTICE_*` variables run diagnostics of the note on the device (`src/diag.rs`):
`RUTTICE_DAGGER_TEST=1` (the solves with D† of Sec. IV), `RUTTICE_GHOST_DIAG=k` (the k
smallest singular triplets of the quark coarse operator at the first correction, and their
spurious-mode measures) and `RUTTICE_BASIS_LIFTS` (`st`, `sds` or `s`: the lifts of the basis).
They are not part of the method; nor is `RUTTICE_MEMDIAG=1`, which prints the memory held at
each step of the setup. The switches of earlier experiments are refused with a message
when set (`env::refuse_removed`). The variables for tuning listed in [USAGE.md](USAGE.md) stay.

## Status and plans

The changes of each version are in [CHANGELOG.md](../CHANGELOG.md). What is known and not done (structure,
performance, continuous integration, the multigrid paper, open questions) is listed with the
reasons and how to check it in [TODO.md](TODO.md).

Not there yet:

- Landau gauge fixing; baryons
- the device backend (`backend::cuda_bridge`) on more than one GPU, and the Wilson and clover
  multigrids on the device
- the domain-wall multigrid measured on volumes beyond 24³×48, and on more than one
  configuration per volume

The repository holds programs that time the kernels (`ruttice-bench`,
`examples/bench/`), not timings: those depend on the machine.
