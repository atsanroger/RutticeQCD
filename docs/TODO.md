# To do

Work that is known and not done, so that the next person (or session) can pick it up without
rediscovering it. Each item says why, where, how, how much, and how to check it. Nothing here
changes results; items marked *performance* change speed, the others only the structure.

Priorities: finishing the multigrid paper (`docs/mg_background/MDWF_MULTIGRID_NOTE.tex`) comes
first; the structural items after it, in the order given. Last reviewed 2026-10-21 (the
paper's numbers at 6d5bf18, released as 0.3.2).

## Where things stand (2026-12-22)

The sections below were written as the work went and are not all current; this one is.

1. **Next: the MG note on arXiv.** The requirements set on 2026-10-26 ("Multigrid paper" below):
   - More configurations, the third baseline, the volume trend: done. Four 24³×48 configurations;
     Table `tab:volume` (12⁴ to 24³×48) with BiCGStab on Ã_L and Chebyshev-preconditioned GCR(2).
   - A dynamical ensemble: not done; HMC is in the note's Future work. Open decision: the first
     arXiv version without it (recommended: the note is a method paper, and HMC goes into its own
     paper, decided 2026-10-27), or wait for it (needs compute access, see 2).
   - The journal's length: not done. The note is `article` class, 51 pages; revtex and a cut to
     PRD length remain. MG_WALKTHROUGH (28 pages) already holds the line-by-line derivations.
   - For the final build: `\shownewfalse` (146 `\New` marks); `check_manifest.py` lists 29
     numbers as NOCHECK (not compared with a log by the script), to be looked at once.
2. **Then: the multigrid in HMC (second paper), the theme of 0.12** (user, 2026-12-28). At Ls 8 it is
   faster than CG on 24³×48 at mass 0.001 (CHANGELOG 0.11.2). Open for 0.12:
   - Large Ls. At Ls 8 the residual mass is as large as m = 0.001, so a smaller mass needs a larger Ls.
     To be measured on 24⁴: the residual mass at Ls 8, 12 and 16; the solves with D and D† at Ls 12
     and 16 on a thermalized configuration; then trajectories at Ls 16 against CG.
   - The basis. `MultiGrid.basis` is not chosen by the program, in propagator runs or in HMC. Setup S needs
     `Shared` at Ls 16 and setup B `Split` (USAGE). `Split` has not been run in HMC.
   - The rule for the update of the multigrid.
3. **The way to 1.0**: the section after the next one. Real multi-GPU runs come first there.
4. **Low priority:** a HIP port (on hold).
5. **Done:** the review of the CUDA code against CLAUDE.md (2026-12-11 to 12-15), and 0.11.0,
   released 2026-12-22 on GitHub and crates.io (CHANGELOG).

## The aim of 1.0 (decided 2026-10-21)

Production MDWF propagators and HMC, on one GPU and on several, that people outside can use
with confidence:

- **Parameter files**: the format frozen and documented in full (`docs/USAGE.md`); after 1.0
  an incompatible change only in a major version.
- **Correct**: propagators, HMC (ΔH, reversibility) and the ILDG I/O checked against Bridge++,
  Grid and QUDA; the multigrid reliable for D and for D† (the dual cycle of "Known, not
  understood" solved).
- **Multi-GPU**: the device backend over multiple GPUs (face exchange of the fine operator, the
  coarse operators and the levels below), with the single-GPU results reproduced.
- **Fast**: the multigrid clearly faster than mixed CGNE on one GPU, and on an A100 at least
  comparable with Grid's HDCG, or a documented reason why not.
- **Engineering**: CI green on the CPU paths; running out of device memory a readable error,
  not a panic (done 2026-11-09); published on crates.io (0.10.0, 2026-11-08).
- **The paper**: the MG note on arXiv as the reference for the method.

Not needed for 1.0: autotuning, CUDA graphs, a QUDA backend.

## The way to 1.0 (2026-12-22)

What the aim above still lacks, in this order. Items 1, 3 and 4 need compute access (R-CCS).

1. **Real multi-GPU runs.** So far several processes shared one GPU. The runs to do are NCCL and
   CUDA-aware MPI between GPUs and between nodes, the results against one GPU, and the scaling. The
   domain-wall HMC example takes 79 s on two processes that share a GPU against 2.8 s on one, also
   by the exchange through the host. Whether real GPUs show it is to be measured first.
2. **The open entries of "Bugs"**: the two of the parameter files were fixed on 2026-12-23.
3. **A long HMC chain**: ⟨exp(−ΔH)⟩ = 1 within its error, reversibility, and the plaquette against
   Bridge++ or a published value. The checks so far are of a few short trajectories.
4. **Grid or QUDA**: propagators and HMC against one of them (`docs/COMPARISON.md` has Bridge++ only),
   and the speed against Grid's HDCG, or a documented reason for the difference.
5. **Interfaces frozen**: the keys of the parameter files; the public items of the Rust library, cut to
   those meant for users; the C interface after Bridge++ has used it once.
6. **The MG note on arXiv.**

After 1.0: a HIP port, a GPU backend in Rust, other gauge groups, solver steps in HMC (24).

| Version | Contents (proposed) |
|---|---|
| 0.12 | domain-wall HMC with the multigrid, complete at large Ls |
| 0.13 | item 1, and changes of the interfaces after the handover to Bridge++ |
| 1.0-rc | items 3 to 5 |
| 1.0 | after people outside have used the rc |

## Release 0.4.0: the multigrid in HMC (decided 2026-10-22)

**A separate paper** (decided 2026-10-27): the HMC results of this release go into their own
paper, not the MG note; not to be written yet.

0.4.0 is released when HMC with the domain-wall multigrid is usable and compared fairly with CG:

1. **Runs**: HMC with the multigrid on 24⁴ on the GPU with room to spare (20.5 GB with GCR(2)
   since the solves with D† use Γ5 M Γ5, 2026-10-22).
2. **Neff's α in the multigrid of HMC** (CG has it, so the comparison is not fair without it).
   The right form Ã_R, which HMC uses, does not depend on α (Sec. V of the note); the solves
   must move to the left form Ã_L^(α): for D the correction of the propagator runs with the
   factors of Q (Table "factors"). For D† nothing is needed (checked 2026-11-15): with
   `dagger_solve : Through_D`, the default where B5 is invertible, D⁻† = Γ5 B5 D⁻¹ B5⁻¹ Γ5 is one
   solve with D in the left form with α (`adjoint_even` → `forward_even` with `d_alpha`); on the
   Γ5 M Γ5 route D^(α)† = Q D†, so α only scales the right-hand side. Then the refusal in `hmc_params.rs`
   ("without Fopr.neff_alpha") goes.
3. **Faster**: on 24⁴, m 0.001, a trajectory with the multigrid (setup and rebuilds included)
   faster than with mixed CG, both at α 0.6, measured. The setup (87 s on 24⁴) and the rebuilds
   are part of that.
4. **Correct**: the HMC tests with the multigrid give the trajectories of CG (plaquette, ΔH),
   with α too.
5. **Documented**: USAGE says how to set the multigrid of HMC (GCR(8) or what replaces it,
   the cache, `fine_precision`, α); the note has the HMC results.

**HMC cost, measured (2026-10-23):** on a dynamical 16⁴ configuration (thermalized from the
quenched one: 60 trajectories at m 0.05, 40 at m 0.01, `therm16/`) CG needs about 300
iterations a solve at m 0.01 and at m 0.001 (finite volume), and the multigrid is 3.4 (m 0.01) and
4.2 (m 0.001) times slower a trajectory; tuning (smoother 4/6/8, coarse 1e-1, inner 1e-14,
bootstrap 1 round, GCR(4)) gains at most 6%. The 24⁴ quenched configuration, where CG needs 6400,
blows up in a trajectory of length 1. So there are no data yet that the multigrid is faster in
HMC: the volumes thermalized here are finite-volume limited. These data were in the note ("In HMC") until 2026-10-27; the note now
leaves HMC to future work (Open problems), to be filled from the runs of this release. Next: a volume
where CG needs more than about 1300 iterations a solve. That 16⁴ configuration
(`therm16/conf16_m0.01_000102.bin`, N_f 2, β 6.0 plaquette action, from the quenched one) has a
flat plaquette after 100 trajectories but its topological charge has not been measured; it is not
used as dynamical data until it is thermalized further (2026-10-26; the intermediate
configurations were deleted).

**Released 2026-10-23** on the user's call, with: 1 done (19.1 GB live with 20 test vectors);
2 done (the left form for D, D† unchanged; CG on the even-odd Ratio takes α too, on K Q_e);
3 measured on one short trajectory only (24⁴, m 0.001, length 0.01: multigrid 242 s with its
setup against mixed CG at α 0.6 264 s) — a trajectory of length 1 is still to be run; 4 by ΔH
on the device runs only (the HMC tests with the multigrid and the CPU path were not run: the test machine's
CPU is shared); 5 USAGE yes, the note's HMC results not yet. After 0.4.0: optimization (item 20).

**0.4.1 (2026-10-23)**: the setup and prolongation faster (24⁴ short trajectory 242 → 203 s),
the retries before CG where the multigrid stalls (device and CPU), CG with α on the even-odd Ratio
on the CPU, the note's α discussion and HMC results, the walkthrough. Checked: both builds compile
clippy-clean, the device HMC on 16⁴ gives ΔH and iterations of before bit for bit. Not run: the
CPU paths (the retries and α on the CPU compile only), the HMC tests.

**HMC on 24³×48 on one 24 GB GPU (2026-11-15, 6dde884, `multiconf/hmcmem2448/`)**: setup S, m 0.001,
GCR(2), fine_precision single, trajectory length 0.01. With 32 test vectors out of device memory
after 164 s (22.8 of 23.6 GB held). With 24 no error, about 22.3 GB in use, but the trajectory
did not end within the hour of the time limit; where the time went is not known (the run prints
nothing per solve). Next: the same with the per-solve report, or 24³×48 on two GPUs.

**0.5.0 (2026-10-24)**: the domain-wall fermions the same on the CPU and the device
(DEVELOPMENT.md, "One algorithm, two backends"). Checked on 4³×8 (`conf_04040408.txt`, Ls 4,
4 CPU threads): the propagators (CGNE, mixed CGNE, the multigrid with P in half and in single
precision) give the same iterations, coarse applications and residuals on both; HMC (CG, mixed CG
with α on the even-odd Ratio, the even-odd Standard action, the multigrid with α, levels,
`fine_precision : single`, `basis_precision : single` and the cache, Lexical and Even_odd) the
same ΔH and iterations on both, the multigrid's ΔH that of CG to 1e-10. The propagator runs as
before (the device's checksums of every stage bit for bit). The device on 16⁴ (`therm16/tune`):
CG bit for bit; the multigrid with `fine_precision : single` the same iterations, ΔH within 1e-7
(its coarse operators now probed in single precision). Tests run: CPU lib, hmc, mdwf,
multigrid, run, simd; device cuda_bridge — all pass.

**Eigensolvers on the device (2026-10-24)**: `app::eigen` written once over `EigenBackend`
(CPU, device). Checked on 4³×8, CPU and device: clover H (Lanczos, Bridge++'s 0.152031949234),
Wilson D†D, clover D (Arnoldi), domain-wall D† (Arnoldi), `PV_right` D (Arnoldi), `PV_left` D†D
with α 1.3, `PV_right` DD† after stout — the same restarts and applications, eigenvalues within
1e-14. Still CPU only: the gradient flow, the Wilson multigrid, MPI. (The Wilson and clover HMC
and RHMC came to the device on 2026-10-24, below.)

**Wilson and clover HMC on the device (2026-10-24)**: DESIGN §7.8 step 1. The clover term and its
inverse made from the links on the device (`fermion/clover_links.cuh`), the clover force by an
insertion summed over the pairs and one leaf walk (a rational action walks the leaves once, not
once a pole; on the CPU too), ln det T for the even-odd action. Checked: the derivatives of the
device against the CPU to 1e-16 relative, ln det T to 1e-15; Bridge++'s test_HMC_Clover_RHMC_Nf2p1
on the device gives the CPU's trajectory (plaquette 0.627668186553636, Bridge++
0.627668186553629) and so do its even-odd clover Standard and a Wilson even-odd Ratio variant.
Next (§7.8): multi-GPU Wilson and clover, then their multigrid on the device.

**Multi-GPU Wilson and clover (2026-10-25)**: DESIGN §7.8 step 2. The operators are the
hop kernel (`FourD`, `Clover`), with its bulk and boundary sites and `CommExchange`; the clover
blocks and force read extended links. Checked with `LocalComm` on 1×1×1×2, 2×1×1×2 and 2×2×2×2
against one process: D, D†, γ5 D, the hops, T, T⁻¹ and the HMC derivatives bit for bit, ln det T
to 1e-12, CGNE within 0.2% of the iterations; broken once on purpose (boundary skipped). The
fused multiply-adds of a neighbor term had to be fixed (CHANGELOG). Not run yet: two MPI processes for
Wilson and clover HMC (as was done for domain-wall fermions). Next: their multigrid on the device.

**Measurements (2026-10-25)**: DESIGN §7.10. Meson correlators with momentum and the proton
correlator, checked against Bridge++'s numbers; connected three-point functions by a sequential
source through the sink, for mesons and the proton, checked by the conserved vector current
(exact Ward identity) and by the sequential source through the current; in the parameter files
as `Measure.momenta`, `proton`, `three_point`. Open: the current on the antiquark line of a meson (swap the two
propagators of the sink; not tested); three-point functions on several processes (written for
them, no `LocalComm` test); the conserved current of domain-wall fermions (five-dimensional);
g_A and other charges against published numbers.

**The Wilson and clover multigrid on the device (2026-10-25)**: DESIGN §7.8 step 3; the device
now does every fermion, solver and multigrid of the CPU on one GPU or several, but these:
the levels below the coarse lattice and `precondition_diagonal` of the Wilson multigrid
(refused when the file is read), the gradient flow, boundary phases other than ±1 and 0. Checked
against the CPU (iterations, correlators, HMC trajectories) and several processes against one
(P bit for bit, the same iterations). Not checked: NCCL and multiple real GPUs, two MPI processes
for the Wilson and clover multigrid (LocalComm only), the speed of the device multigrid beyond
4³×8 (its P is made on the host: a setup on a large lattice spends its time there).

**Multi-GPU (2026-10-24)**: domain-wall fermions without the multigrid on multiple GPUs
(CHANGELOG). Not checked: NCCL itself and multiple real GPUs (the test machine has one GPU; there NCCL is
refused for ranks sharing a device and the host path runs), the speed of the exchanges (on one
GPU shared by two processes every exchange pays a context switch: HMC with the multigrid 48 s
against 1.6 s). The multigrid, its levels and the exact adjoint of the second factor run on multiple
GPUs, and the CPU's multigrid on several processes (checked with two MPI processes: the same
iterations). NVSHMEM: evaluated, not implemented (docs/implementation/MULTI_GPU_NOTE, Sec. 4.2: the coarse
neighbor copies are latency-bound, an estimated 1.5-3x faster coarse solve; nothing to gain on the fine
operator of a large local lattice); to be measured on a multi-GPU machine, after checking
whether NCCL's own symmetric memory does the same. Notes:
`docs/implementation/` (the layout of the faces, coalescing, the transports, Bridge++, every kernel).

## Structure

### 0. Neff's α on every MDWF operator (user, 2026-11-01)

The solver, the eigensolver and HMC take α (`neff_alpha`, `set_alpha`), but the examples and apps that
build `Mdwf`/`CudaMdwf` themselves do not: `preconditioned_fov(_device)`, `dagger_precond`,
`coarse_hermiticity`, `correction_spectrum`, `adjoint_cycle`, `dual_basis`, `dminus_cost`,
`mobius_gamma5_check`, `hmc_solve_cost`, the benches, `apps/low_modes`, `apps/bench_cuda`. Give each an
α (D of the solved operator and of the cycle with α; setup and coarse operators with α = 1, as
`app/mdwf_cuda.rs`), so that the spectral quantities of the MG note can be measured at α = 0.6, the α of
the solves (the note's Sec. V.D is at α = 1). A first `--alpha` for `preconditioned_fov_device --left`:
multiconf/alpha06/alpha_option_on_d9ef1a7.patch (not committed).

### 1. One propagator driver for the CPU and the device (done 2026-10-24)

What follows the setup is written once (`solve_sources`, 2026-10-19), and since 2026-10-24 the
setup too: the settings (`MultigridBlock::mdwf_settings`), the test vectors, P, the levels and
the coarse parts by the backend (`MdwfBackend::rebuild`, `OnCpu`, `OnDevice`), the same as HMC.
The drivers keep their reports and, on the CPU, the smoother in the SIMD layouts. Checked: the
propagators on 4³×8 (CGNE, mixed, the multigrid in PV_left with α, Normal_left, the levels,
P in half and single, the cycle in single, SIMD) the same iterations, coarse applications and
residuals on the CPU and the same checksums of every stage on the device as before.

### 2. One solver dispatch (done 2026-10-19)

`SolverBlock::solve` (`src/app/params/blocks.rs`) is the one `match` on `SolverType`; the CPU and
device propagator drivers call it, and item 1 should too. `src/app/wilson.rs` keeps its own: it
reads another configuration (`SolverConfig`, `SolverKind`) with other solvers and the even-odd
split inside the dispatch.

### 3. Split `src/app/hmc.rs`

- **Why.** 1600 lines holding three things: the configuration types, their validation
  (`HmcConfig::check`, about 250 lines) and the construction of the actions (`terms`, about 210;
  `device_terms`). The HMC parameters also exist twice: `app/hmc_params.rs` reads the file into
  its blocks, which are then converted into `HmcConfig` (the same two-layer pattern as
  `params::Params` to `config::Config` for the Wilson propagators).
- **How.** `app/hmc/{config,check,build,run}.rs`; whether the two layers can become one is a
  separate decision.
- **Effort.** Medium. Mechanical apart from the second point.
- **Check.** `cargo test --release --test hmc`, and `--features cuda-bridge` for the device terms.

### 4. Move the CUDA FFI declarations out of `src/backend/cuda_bridge/mod.rs` (done 2026-10-19)

`cuda_bridge/ffi.rs` holds the `extern` functions, the `#[repr(C)]` structures and `DeviceReal`;
`mod.rs` (450 lines) keeps the buffers, geometry and helpers.

### 5. Argument parsing of the examples

- **Why.** Every example parses its command line with its own `value` closure and positional
  arguments (`examples/studies/preconditioned_fov_device.rs` has twenty options this way).
- **How.** A small shared module for the examples (`#[path]` include), or the examples that are
  used as tools turned into `apps/` with a real parser.
- **Effort.** Small to medium.

### 6. Parameter structures instead of argument tuples

- **Why.** 27 `#[allow(clippy::too_many_arguments)]` in `src/`; arguments are grouped as tuples
  (`(d, pv)`, `(even, odd)`, `(exact, hi)`) where a named structure would say what they are.
- **Effort.** Small each; do it when touching a function anyway.

Not an issue: `src/hmc/mod.rs` is 1600 lines, but about 130 of them are code and the rest its
tests.

## Performance

### 7. CPU multigrid: the coarse operator build

- **Why.** `CoarseOp::build` is most of the CPU setup (about 134 s per `PvEoCycle::new` on 12⁴,
  three times with two bootstrap rounds: about 400 of 681 s; the device does the whole setup
  in about 14 s). It builds one component of a coarse site at a time with the unfused
  `HopTerms`, and sorts the hops in a serial loop over the fine sites
  (`src/solver/preconditioner/multigrid/coarse.rs`).
- **How.** Several components at once as the vectors of the fields, the sorting in parallel
  (`for_sites`), the restriction of a crossing hop reading only the faces of the aggregates (as
  the device does).
- **Partly done 2026-10-20.** Blocks of more than two sites took D of φ kept on one face for
  each of the eight hops (nine applications of D a batch); now the hops of `HopTerms` like the
  smaller blocks, through `HopTerms::each_hop`, which `Mdwf` overrides to make w = b ψ − c Y ψ
  once for the eight and to compute each hop on the face it is restricted from only
  (`WilsonOp::hop_term_where`). `examples/bench/coarse_build_bench.rs` (8⁴, 4⁴ blocks, Ls 8, dim 64,
  24 threads): 6.0 s against 3.7 s a build, D_c the same bit for bit. Left (perf): the one
  application of D (15%), Q and the fifth dimension of w (21%), the hops (11%), the
  restrictions (10%).
- **Check.** Coarse operators equal to rounding (`--test multigrid`); setup time of
  `examples/mdwf_pv_eo_mg.yaml`; `cargo run --release --example coarse_build_bench`.

### 8. CPU multigrid in single precision above the coarse lattice (done 0.2.0, 2026-10-14)

The CPU's cycle runs in single precision above the coarse lattice (`MultiGrid.fine_precision`,
`OnCpu` with `fine_single`), in the SIMD layouts too (`CycleOperators<f32, L>`). The CPU and the
device have one cycle (`TwoGrid` with the Chebyshev smoother) and one coarse correction
(`Correction` over `CoarseOperator`, which `CoarseOp` and `DeviceCoarseOp` implement); since
2026-10-25 also one filter (`low_modes`), one bootstrap (`bootstrap_rounds`) and one making of
the vectors of P (`lifted_vectors`). What each backend makes on its own is what touches its
memory: P from those vectors, the coarse operators, the inverses of their blocks, the levels.

Not worth doing on the CPU: the prolongation in half precision; reading it once for several
vectors (the CPU already loops over the vectors inside a site).

### 9. Device: the coarse operator kernel (done 2026-10-20)

`coarse_apply_kernel` had a thread for each row of a site's matrices and read the rows of a warp
2 dim reals apart; it now has a warp for each row (`cuda_bridge/HISTORY.md`): 3.59 ms against
1.13 ms per application on 2592 sites of dim 64 in single precision on an RTX 3080. Setup of
16⁴ with Level2 + Level3 of 2: 45 s against 35 s; 12⁴: 18 s against 17 s, the solve 1.2 s
(15 iterations) against 0.9 s (14). The checksums differ from earlier runs from the first
bootstrap vector on (another order of the sums); runs agree with each other. On the GPU
(24³×48 setup S, 7009fbb = items 9, 10 and the filter step of 15, without `RUTTICE_CHECKSUM`,
one run each, 2026-10-20): setup 391 s against 368 s (filter 85 s either way; bootstrap rounds
106 and 125 s against 101 and 111 s; levels 15 against 11 s), solve 25.4 s (27 iterations)
against 21.5 s (27).

### 10. Device: the work fields from a memory pool (done 2026-10-20)

Every `DeviceBuffer` was a `cudaMalloc`, and every drop a `cudaDeviceSynchronize` and `cudaFree`;
the cycles make and drop several for every application of a preconditioner (`solve_shared`,
`DeviceMultilevel::vcycle`, a solver made for every coarse solve). They now come from the
stream-ordered pool of the device (`src/backend/cuda_bridge/mod.rs`, `pool`). 12⁴ setup and
one solve: 5340 `cudaMalloc` (2.6 s) and 5357 `cudaDeviceSynchronize` against 5319
`cudaMallocAsync` (0.19 s) and 21; setup of 16⁴ with levels 35 s against 30 s, of 12⁴ 17 s
against 15 s; the checksums the same bit for bit. Not seen to run: the path where the device
refuses and the pool gives back what it keeps (WSL pages device memory to the host instead).

### 11. Device: the bootstrap one vector at a time

- **Why.** `bootstrap` (`src/backend/cuda_bridge/multigrid.rs`) runs FGMRES with the cycle on
  one test vector after the other, so P (8 GB in half precision on 24³×48), the coarse matrices
  and the links are read once per vector; the kernels take several vectors in one launch. The
  bootstrap is about two thirds of the setup (12⁴: rounds of 7–8 s in 18 s).
- **How.** Two to four vectors at a time (the solvers already take sets with a coefficient per
  vector). Device memory on 24³×48 (about 22 of 24 GB) limits how many; the cycle in single
  precision helps.
- **Check.** Setup time; the test vectors to the tolerance of the solves.

### 12. The Gram matrix one pair at a time (done 2026-10-20)

`gram` copied a vector with `select` for every pair and reduced each pair alone (1024 dot
products and 1024 copies of fine vectors for 32 vectors). It is now `Subspace::gram`: on the
CPU one sweep over the sites (a site holds every vector of a set), on the device
`blas_gram_kernel`, tiles of 4 × 4 pairs in double precision in a fixed order (a vector read
once for every four of the other set). 16⁴ with levels: setup 30 s against 29 s, the same
iterations; tests `test_mg_gram_matrix_in_one_sweep` (`tests/multigrid.rs`) and in
`tests/cuda_bridge.rs`. Not measured on the GPU (estimated about 2 s for each of the six Gram
matrices of a setup before).

### 13. Device: the coarse operator made on the host (done 2026-10-20)

`CudaMdwf::coarse_operator` brought P† of each of the eight hops and of the block to the host
for every batch of components (`DeviceCoarse::values`), put them into the matrices there, and
`DeviceCoarseOp::new` sent them back (in double precision, then converted); the unit vectors
of a batch were made on the host too. Now `coarse_operator_on_device`: the matrices are written
on the device as they are made (`coarse_store_columns_kernel`, the links directly in the precision of
the coarse solves; `coarse_unit_vectors_kernel`), and only the tables of the coarse lattice (its
neighbors and parities) go up from the host. The checksums of P†DP and of the whole run the
same bit for bit; setup of 16⁴ with levels 29 s against 27 s, of 12⁴ 15 s against 14 s. The
device holds the links while the fine fields of the build are there: peak of the bootstrap on
16⁴ 1.76 GB against 1.68 GB (estimated about 0.3 GB more on 24³×48). `coarse_operator` (on the
host, for the tests) is the same matrices brought down once.

What the setup and the solves still move between host and device, on purpose: the test vectors
wait on the host during each bootstrap round (`Stashed`, to leave the device to P and the cycle:
about 16 GB a round on 24³×48 over pageable memory; page-locked memory would make it faster);
the right-hand side of a solve waits on the host during it (one field); the results of every
reduction (a few numbers); the tables of the coarse lattices and the coefficients of a change of
basis (kilobytes); sources and propagators.

### 14. Device: CGNE

Mixed CGNE on 16⁴ (setup S, m = 0.01, RTX 3080): 355 iterations, 0.7 s, about 2.0 ms an
iteration; in double 349 iterations, 4.7 s (the RTX 3080 has little FP64). What an iteration
should move (four passes of the Schur factor and the vectors of CG) is about 0.5 GB, 0.66 ms
at the bandwidth of the card: it runs at about a third of it (on the GPU, 24³×48: about 21–24 ms
an iteration against about 5.5 ms). Nsight Compute (`ncu` works under WSL; nsys does not trace
kernels there), one iteration:

- `hop_gemm_kernel` four times, 215 µs each, 112 MB from DRAM where about 62 MB is needed
  (input, output, links): the neighbors read again from DRAM.
- `fifth_gemm_columns_kernel` about three times, 85 µs: `B Q` before the hops of K (twice) and
  `(C Q)⁻†` before K†, passes of their own. **Done 2026-10-20:** two of them. `B Q (C Q)⁻¹ =
  B C⁻¹`, so the matrix of the second hops of K goes into the product after the first
  (`EvenOdd::inverse_hops_twice`, overridden by `CudaMdwf` with α; `Matrices::pre_inv`): two
  passes fewer a K†K, 355 iterations as before, about 85 µs an iteration less (16⁴ mixed 0.7 s against
  0.6 s). Without α there was no such pass. Every Schur factor of the left form with α on the
  device has it (the outer operator of the multigrid too).
- `blas_caxpy`, `blas_caypx`, `reduce<AxpyNorm>` at 84–88% of the bandwidth;
  `reduce<Norm>` (|A p|² of `Normal::mult_dot`) at 30%: 114 µs for 25 MB. Probably the
  RTX 3080's FP64 (1/64 of FP32: two conversions and two FMAs in double for every complex
  number), as `reduce<AxpyNorm>` takes as long for three times the bytes; not expected on the
  GPU.
- The kernels make about 1.7 of the 2.0 ms; the rest is launches and the waits of the
  reductions.

`hop_gemm_kernel` itself (`ncu`, 16⁴): 128 registers a thread, 256 threads and 25.6 KB of shared
memory a block, so two blocks on an SM: 16 warps, a third of the RTX 3080's 48 (a quarter of the
GPU's 64), 70% of the bandwidth; 74–104 MB read where 38–63 MB is needed (L2 hits 53–63%), 5.3
sectors a request (coalesced). Fewer registers by `-maxrregcount` spill and are slower (96: 2.5
times, 80: 5.6 times the time): for a kernel that waits on memory, more warps bought with local
or shared memory move more bytes and gain little. What helps is fewer bytes (the neighbors
read again from DRAM: an order of the sites that keeps them in L2; the fields in half precision
in the inner solve; the links of several right-hand sides read once) and more loads in flight
from each thread (all the neighbor loads of a site issued before the arithmetic, wider loads).

On the GPU (24³×48 setup S, m = 0.001, 702c471, 2026-10-20; `ncu` locks the clocks and flushes
the caches, so its times are longer than those of a plain run): 21.7 ms an iteration in a plain
run (about the RTX 3080's 2.0 ms on 16⁴ times the volume). `hop_gemm_kernel` 5.4 ms a launch at
27% of the DRAM bandwidth, 12% active warps, 1.30 GB a launch, L2 hits 55%: four of them are
about three quarters of an iteration. `fifth_gemm_columns_kernel` 1.12 ms at 48%; the BLAS
kernels at 73–85% (`reduce<Norm>` too: its 30% on the RTX 3080 was the FP64 of that card). So
on the GPU the hop kernel is the whole question: it waits on memory, at 27% of the bandwidth
and with 1.30 GB a launch where about 0.64–0.89 GB is needed (input, output, links, and the
field it is subtracted from where there is one). At the bandwidth of the BLAS kernels and with
the bytes it needs it would take about 1–1.5 ms instead of 5.4, and an iteration about half its
time. That is the next step for CGNE (and for the smoother and outer operator of the multigrid,
which use the same kernel); see above for the means.

On the GPU at 4826b93 (24³×48 setup S, point source, 12 columns, 2026-10-20): CGNE in double at
m = 0.001 3613–3619 iterations a column, 109 s each (30.2 ms an iteration), 1333 s in all; the
multigrid 637 s (setup 329 s, 23.8 s a column), so 2.1 times faster with its setup. PS of the
two agree to about 1e-8; CGNE at t = 0 is Bridge++ 2.1.3's to the digits printed.

**Done 2026-10-20, the hop kernel on the GPU.** Its stalls (`ncu`, GPU, 24³×48 mixed CGNE): nvcc
gave `hop_gemm_kernel<float>` 168 registers for sm_80 (128 for sm_86, by chance), so one block of
256 threads on an SM, 8 warps of 64; and the second hop of K, the one with `d_from`, took 6.79
ms against 4.13 for the first (long scoreboard 4.0 against 1.0): `d_from` was read when the
result was written, its latency after everything else. Now: `__launch_bounds__(256, 2)` for
the float kernel (128 registers, no spill for sm_80 and sm_86 by `ptxas -v`; in double 128
spills 4 KB, so none there), `d_from` read before the product of the fifth dimension, and
without α `B C⁻¹` as the matrix of the first hops of K (`Matrices::pre_inv`), so the second
read one spinor of a neighbor and not three. GPU, mixed CGNE, one right-hand side: α = 0.6
83.1 → 59.1 s (4012 iterations both, 14.7 ms an iteration), α = 1 130.3 → 89.6 s (6237 → 6157
iterations: B in the matrix rounds differently in single precision). A launch 4.13/6.79 → 3.18/
3.37 ms, active warps 12 → 25%. It is no longer waiting on DRAM (39–46% of it): it issues
(math pipe throttle 1.35, not selected 1.55), 367 million instructions a launch. Next: fewer
instructions (every one of the Ls threads of a site rebuilds the third row of the same links;
the index arithmetic), then the fields in half precision.

Tried and not kept:
- The blocks in chunks of time slices, so that the neighbors in t are still in L2: DRAM read
  of a launch 894 → 464 MB, L2 hits 60 → 74%, the time the same. Worth trying again once the
  kernel waits on DRAM.
- Q made by the hop kernel as it reads (`(b − c Y) Q ψ`), instead of the `B Q` pass before the
  first hops of K with α: that hop 3.18 → 4.52 ms against the 1.11 ms of the pass saved, so
  2.6–3.8% slower in all (mixed α 0.6 and 1, double α 0.6), though 1.2 GB less device memory.

**Done 2026-10-20, mixed precision by reliable updates.** The defect correction restarted CG
from zero at each correction: on 24³×48 at m = 0.001 (point source, a5df341) 5261–5951
iterations a column against 3613–3619 in double precision, and two of the 12 columns stopped at
|Dx−b|² 4e-15 for a target of 1e-18 (the rule is on the residual of K†K; an error in the low
modes meets it while |Dx−b| does not), their PS 3e-6 off. Now one CG in single precision with
the solution and the residual made again in double precision each time |r|² falls by 1e-2
(`solver::reliable_cg`, `SingleCuda::reliable_normal`; `convergence_criterion_squared_inner`).
16⁴ point source, RTX 3080: at m = 0.001 365–374 iterations a column, the same as double
precision (404–495 before), |Dx−b|² 4e-18–8e-18 as in double (8e-20–7e-17 before), PS 2e-11
from double (2.5e-8 before), 0.9 s a column against 5.6 in double. HMC keeps the defect
correction (`hmc::mixed`).

On the GPU (24³×48, m = 0.001, 85fea29) only half of it holds. The point source at α = 0.6:
4220–4574 iterations a column (5261–5951 before, 3613–3619 in double), 65 s (80.7), 804 s for
the 12 columns (994), PS 2e-7 from the multigrid (3e-6); but |Dx−b|² ends at 5e-17–3e-16, not
1e-18. One random right-hand side: α = 1 6802 iterations, 98.9 s (old mixed 6157, 89.6 s;
double 5576), α = 0.6 4091 (4012; double 3602). On this condition number CG in single
precision loses the conjugacy of its directions, and the rule on the residual of K†K lets an
error in the low modes through. QUDA does the same: CG with sloppy single 6360 iterations
against 5580 in double, its own check of the true residual |r|/|b| 1.8e-8 against 3.4e-9
(ours: |Dx−b|² 4e-16, |r|/|b| 2e-8). What to try (item 17).

What to try in CG: the norm of `mult_dot` in the last pass of the operator; x of CG updated in
the pass that updates p (one read of p fewer).

### 15. CPU: Neff's α in the sweeps (done 2026-10-20)

With α ≠ 1 the even-odd blocks of `Mdwf` were made of passes of their own: Q on the input of
every hop, the hop without C⁻¹ and the subtraction in its sweep (`hop_then_of_blocks`), and
C^(α)⁻¹ through a temporary field. CGNE (Normal_left) took 87 ms an iteration on 12⁴ against 40
without α. Now Q goes into the factor B of the hop's input (`Fifth::q`, `neff_q`), Q or Q⁻¹ on
its output and C⁻¹ into the same sweep, the Q⁻¹ and Q between the two hops of K cancel
(`inverse_hops_twice`, as on the device), and C⁻¹ takes Q⁻¹ in its pass: 42 ms an iteration.

Against Bridge++ (with_alpha 5540a26, core code: the QXS code has no α; -O3, OpenMP) on the
same CPU (i9-12900), 12⁴ setup S stout 0.1×3, m = 0.01, point source, 12 columns, 1e-18, even-odd
CG on the normal equation: the plaquette after smearing, the iterations of every column and the
PS correlator (to about 1e-11) are the same.

| α | Bridge++ (16 threads, its best) | RutticeQCD cpu (16 rayon threads) |
|---|---|---|
| 1.0 | 3974 iterations, 323.6 s, 81.4 ms | 3974, 158.9 s, 40.0 ms |
| 0.6 | 2597 iterations, 214.6 s, 82.6 ms | 2597, 109.9 s, 42.3 ms (227.0 s before) |

Bridge++ with 24 threads (with the E-cores) took 3253 ms an iteration: a barrier after every
four-dimensional operation of each slice. The `simd` backend is 10% slower than `cpu` here
(both built without `-C target-cpu`).

The lexical operator (`lexical.rs`) and `mult_site` (C^(α), used by `Schur`) still apply Q in a
pass of its own.

### 16. Smaller ones

- `DeviceBasis::pv_eo_coarse_vectors` computes s and t̂ again that `pv_eo` has just made; they
  could be restricted there. Estimated 2026-11-13 from the nsys profile of the 24³×48 setup (T_ms_S
  m 0.001): every kernel that makes s and t̂ (`mdwf_dslash`, `hop_kernel`, `even_odd_copy`,
  `fold_fill`) sums to about 2.3 s over the whole setup, both calls together (the second about
  half), and the second call restricts 32 pairs of vectors per cycle with levels, about 0.3 s
  (10 ms per launch, three cycles): about 2 s of 204 s, 1%. Not worth it for the time (rule 2 of item 18: below 5% end to end).
- (Done 2026-10-20.) A step of `ChebyshevFilter` was the operator and five passes over the
  vectors (scale, axpy, scale, axpy, norm: 11 reads and writes of a field); it is now the
  operator and `Vector::scale_axpy2_norm_sqr` (4), on the CPU and the device. Below the one
  second the setup is reported in on 12⁴ and 16⁴; the Ritz values the same to the digits
  printed. The smoother (`Chebyshev`) has the same kind of passes (8 a step besides the
  operator) and is in every cycle: not done.
- `RUTTICE_CHECKSUM`: the checksums are taken inside the timed setup, by downloading the whole
  buffer and an FNV-1a over its bytes (about 0.9 GB/s); about 56 GB on 24³×48. Timings of runs
  with it are not those of the setup.
- MPI face exchanges as persistent requests (found 2026-10-26): `MpiExchange::start` posts a new
  `MPI_Irecv` and `MPI_Isend` for every face of every exchange. Bridge++ 2.1.3 makes them once
  (`MPI_Send_init`, `MPI_Recv_init` in `Communicator/MPI/channel.cpp`) and starts them each
  time (`MPI_Start`), which saves setting up the requests. Not measured how much that is
  against the transfer itself; the buffers of an exchange are already kept, so the requests
  could be too. (Bridge++'s `reduce_sum` is `MPI_Allreduce`, in the library's order; Ruttice
  adds in rank order on purpose, since c32e4c4.)
- The clover term on the CPU (found 2026-10-26): `CloverDiag::set_gauge` takes 0.40 s on 16⁴
  (24 threads), about 50 applications of D, and HMC calls it at every force. 0.36 s of it is
  `gauge::field_strength`, which makes 26 shifted copies of the whole gauge field (the eight
  neighbors, then three more for each of the six planes: about 1 GB moved on 16⁴) and then
  reads the leaves from them. Reading the neighbors through the stencil (with an extension of the
  links on several processes, as the device's extended field) would move a fraction of that.
  The blocks and their inverses after it are made by the threads of the pool since this date
  (by the difference of the two timings: 0.15 s to 0.04 s).
- Arrays of four indexed by a direction known only at run time go to local memory (found
  2026-12-21 with ncu). In `hop_aggregate_faces_kernel` the aggregate-face helpers
  (`on_aggregate_face`, `sites_in_aggregate_face`, `index_in_aggregate_face`) take the neighbor
  term outside the `switch` that makes it a constant for `hops`; ncu counts 21% of the L1
  sectors as local memory and estimates up to 22.5% of the kernel, which took 4.66 s (2.6%) of
  an MG run in the nsys profile: an estimated 1 s at most. `shift` of `gauge/link_matrix.cuh`
  in `stout_step_kernel` likewise (HMC, not the MG setup). Moving the helpers into the
  `switch` would make the indices constants; to be designed and timed on a whole run.

### 17. Where to look next (collected 2026-10-20)

From the GPU runs (24³×48 setup S, m = 0.001, 12 columns of a point source) and the comparison
with QUDA develop e75ee88 on the same links. The final benchmarks are for the A100 of the
collaborators; these say where the time goes.

End to end, the 12 columns: multigrid 584 s (setup 311, solves 251, the rest 22), mixed CGNE
α 0.6 804 s, double CGNE 1333 s. QUDA, one random right-hand side, α 1 (it has no α): CG double
5580 iterations 133.5 s (23.9 ms an iteration; ours 30.7), sloppy single 6360 76.6 s (12.0
ms; ours 14.5), sloppy half 11074 96.6 s (8.7 ms).

Where the multigrid's time goes (nsys, one solve at m = 0.001, 85fea29). The solve, 18.4 s
busy of 18.7: the coarse operator `coarse_apply_kernel` 30% (370 launches a GCR iteration,
558 µs each), restriction and prolongation 26% (`fold_restrict<float,half>` only 2 launches an
iteration but 32.5 ms each, `fold_prolong` 15 ms, `level_restrict` 11%), the fine hops 25%
(`hop_gemm` float 22%, double 3%), BLAS 12%. The setup, 314 s: `fold_restrict` about 82 s
(3800 launches of 21.7 ms; 1280 in each bootstrap round), `hop_split` 29 s, `coarse_apply`
28 s, the unfused `hop_kernel<float, many>` 15.8 s of the filter's 46 s (34%),
`fold_orthonormalize` about 12 s; about 19 s of host work before the first kernel and about
40 s of the GPU idle between the phases.

**Priorities (2026-10-20): the multigrid first.** CGNE gets the fix of the double hop kernel
(one block an SM, item b) and is then left as it is.

The multigrid, in this order:
1. *Restriction and prolongation* (`fold_restrict`, `fold_prolong`): 82 s of the setup and 14%
   of the solve. A launch takes 21–32 ms where reading P once in half precision should take a
   few: why is in the ncu asked of the GPU. Then the bootstrap's 1280 restrictions a round one
   vector at a time (item 11): several vectors for one read of P.
2. *The coarse operator* (`coarse_apply_kernel`): 30% of the solve, 370 launches a GCR
   iteration (about 107 coarse applications), 558 µs each; how far from the bandwidth, and
   whether fewer, larger launches (several vectors) are possible.
3. *The setup's host time and idle GPU*: 19 s before the first kernel and about 40 s between
   the phases (the nsys trace says which calls).
4. *The filter's unfused hops* (done 2026-10-20): `hop_kernel<float, many>` (34% of the
   filter) was the last hop of `hop_then` without C⁻¹, which now goes through `hop_gemm` with
   the unit matrix (bit for bit the same; the 16⁴ filter on the RTX 3080 7 → 5 s).
5. *Fewer instructions in the hop kernel* (item 14): 735 warp-instructions a 5D site and CG
   iteration against QUDA's 343 (ncu); `hop_gemm` 366–401 million a launch, DRAM 39–46%.
   Every one of the Ls threads of a site rebuilds the third row of the same links and repeats
   the neighbors' index arithmetic: links of three rows (the bytes are no longer the limit),
   or links and indices once a site. It is 22% of the multigrid's solve, and its filter and
   bootstrap. Then the chunked order of the blocks again (DRAM read −48% on the GPU, no time
   gained while the kernel issues).
6. *Half precision* where the result is approximate anyway: the smoother and the coarse
   correction (QUDA's half is 27% faster an iteration than its single).
7. *`level_restrict`* (11% of the solve).
8. *Launch parameters by measurement* (QUDA autotunes every kernel): nvcc gave the same kernel
   128 or 168 registers by architecture and by small changes.
9. *Multi-GPU*, later: the CPU side has the communicator and the face exchange; the device
   kernels need an interior and a boundary part and their own streams (QUDA's pattern),
   splitting in t first.

CGNE:
- (b) *The double hop kernel* (done 2026-10-20, not yet timed on the GPU):
  `hop_gemm_kernel<double>` used 255 registers; at Ls 8 its blocks are 128 threads (16 sites:
  32 would not fit the shared memory), two an SM by the registers, 8 warps; a bound of 128
  registers spilled 4 KB. Now the neighbor terms one at a time in double and `__launch_bounds__(192, 2)`:
  168 registers, no spill, so three blocks of 128 an SM, 12 warps. The last change to CGNE.
  ncu of a double CG iteration on the GPU at 85fea29 (24³×48): 40.1 ms, the four hops 30.7 ms
  (77%; 9.5, 7.8, 5.7, 7.7 ms) at 12% warps active with the FP64 pipe 39–52% busy, the
  fifth-dimension product on the DMMA tensor cores (also inside the hops), the BLAS at 86–89% of
  the DRAM bandwidth; 6.7 kB of DRAM traffic and 757 warp-instructions a 5D site.
  At 7b2c1fc (one run each against 85fea29): the four hops 30.7 → 25.1 ms (−18%; warps
  active 12.4 → 18.5%, FP64 pipe 39–52 → 49–60%, the same instructions), a double CG
  iteration 31.0 → 28.0 ms (−9.7%). The multigrid, one column (24³×48, m 0.001): setup 315 →
  299 s (filter 64 → 59 s, bootstrap rounds 90/99 → 84/94 s), solve 18.6 → 18.1 s, the
  program 338.6 → 322.3 s (−4.8%).
- Not pursued: the mixed CG at this condition number (iterations 13–22% above double,
  |Dx−b|² 1e-16; stop on |ρ − K x|, or the direction in double), the `B Q` pass with α (1.11 ms
  an iteration), the BLAS of CG (4 kernels, caxpy and caypx each reading and writing 0.8 GB).

More directions, decided 2026-10-20:
- *Several right-hand sides a solve*: a YAML/TOML parameter, never fixed in the code (a fixed
  number may not fit the memory of a larger lattice); it is one already
  (`Source.number_of_rhs_per_solve`). On the GPU (24³×48 MG, 85fea29) 2 does not fit: the
  setup peaks at 16.4 GB, a solve of one right-hand side at 21.8 GB of the 24, and the first
  solve of two dies with `cudaErrorMemoryAllocation` (a panic: "the CUDA runtime returned
  error 2"). To measure on an A100 (40/80 GB). The message should say what ran out and that
  fewer right-hand sides a solve would fit.
- *The Chebyshev smoother* (done 2026-10-20): `out += d`, `r −= A d` and `d = c d + a r` one
  pass over the vectors (`Vector::chebyshev_step`), bit for bit the same.
- *Stout smearing on the device* (done 2026-10-20): `load_links_on_device` for the
  `cuda_bridge` backend (it was on the device only for HMC); agrees with the CPU to rounding,
  not bit for bit. APE stays on the CPU. On the GPU (24³×48) it saves nothing: the CPU smeared
  in 1.9 s in a plain run; the 11.7 s idle GPU that was the reason was the nsys run's own
  start-up. Kept for larger volumes and more steps.
- *Bootstrap and filter parameters* (rounds, steps, the interval): tune on the GPU.
- *`hop_split`* (29 s of the setup): look at it with the hop kernel.
- *`blocks_abs_inverse_kernel`*: one launch a setup (Jacobi with many block
  synchronizations); low priority.
- Not pursued: the setup reused across masses (not how the propagators are used), CUDA graphs
  (not now).

What QUDA has for domain-wall fermions (its source, develop e75ee88): CG with reliable updates in
mixed precision, MSPCG as PCG with an MR preconditioner in half precision and additive Schwarz
(no domain splitting on one GPU), the MADWF accelerator (reduced Ls 4 with a trained transfer),
fused 4d dslash with M5⁻¹ and M5 on tensor cores, EOFA, eigCG; no multigrid for domain-wall
fermions in develop, but an unmerged branch `feature/dwf-pv-operator` (E. Weinberg, 2024-10 to
2026-01: a two-level `dwf_4d / PV† dwf_4d` multigrid, the line of Brower, Clark, Howarth and
Weinberg). Grid (Boyle) has HDCG in production.

### 18. Closing this phase (decided 2026-10-20)

After the Grid comparison and the multigrid items of 17 (at least `fold_restrict`), on the
GPU at one commit, without `RUTTICE_CHECKSUM`, the numbers of the MG note that are timings
run again and put in `docs/mg_background/results.tex`; then this phase ends.

- Timings (change with the code): the mass scan (Table `tab:massscan`, Fig. `fig:massscan`,
  `data/massscan_24.tsv`; seven masses, setups S and B; about 1.5 h MG and 40 min CGNE on
  the GPU, plus the mixed CGNE of the figure, now by reliable updates); the point-source
  propagators (Table `tab:pointsource`, MG against mixed CGNE, 12 columns); the costs of the
  parameter changes on 12⁴ (Table `tab:costs`, at 8ce4c14 now). The commit in each caption.
- Iterations and spectra (the field of values, Arnoldi, pseudospectra, GCR(k), the residual
  histories, Hermiticity, MINRES, sensitivity) do not depend on the speed of the code: kept,
  unless the iterations of a rerun differ.
- New: the comparison with Grid's HDCG (and QUDA's CG) on the same links, each code with its
  best method (our Neff α included: it is a right preconditioner, the physics is the same),
  as a subsection of the results. On the GPU (2026-10-21, Grid develop 3232b43,
  `examples/Example_hdcg_multigrid.cc` with Boyle's parameters, Ls 8, m 0.001, block
  {4,4,6,4}): **Grid's HDCG does not fit in 24 GB**. NBASIS 24 and 16 (production: 62) run out
  of memory building the 81-point coarse operator; NBASIS 8 spends 877 s making the subspace
  (Chebyshev order 500) and then dies in the same build. Ruttice's multigrid does the whole
  setup and solve in 19.9 GB. Grid's plain CG on the same links: plaquette equal to all digits,
  double 6102 iterations at 38.0 ms (ours 30.7, QUDA 23.9). The comparison of the multigrids
  waits for an A100 80 GB. Grid's PVdagM multigrid (Boyle, Lattice 2026) is in develop
  (`Grid/algorithms/multigrid/PVdagM*`); not run, same memory constraints.
- The figures `fig_massscan.pdf` and `fig_history.pdf` are regenerated then; until now they
  are kept out of the commits.
- With the GPU numbers (decided 2026-10-21): the results section in the order of the
  abstract, the analysis of why it converges first (field of values, spectrum,
  pseudospectra, truncated GCR), then the comparison with CGNE (mass scan, point source).
  **Done 2026-10-21 at 6d5bf18**: mass scan (MG 13–28 / 7–26 iterations, at m 0.001 7.5× (S)
  and 9.0× (B) faster than double CGNE, 4.5× and 4.8× than mixed; setup 200–237 s, paid back
  after 2.4/2.1 rhs against double, 4.4/4.3 against mixed), point source (wall 396/409 s
  against 810/918 s at m 0.001; 305/331 against 264/324 at m 0.01), the abstract; the
  implementation and the reproduction in Appendix B, the precision row in Table setups. The
  regenerated `fig_massscan.pdf` committed with the OK (5dfa821). Fewer test vectors on
  24³×48 (S, m 0.001, point source): 16 stagnate (910–940 iterations or the 2000 cap),
  24 need 162 for column 0; 32 stay (29–32). In the sensitivity text.
- Readability, with the same pass (from a review of the PDF, checked against the text; done
  2026-10-21: Fig. 4, Table 2, "Why both forms", the roadmap of Sec. XI.C, and the figures
  placed `[tbp]` — Fig. 3 had drifted to page 26):
  (a) a figure of one factorized coarse correction, Eq. (5.2) read from the right: the even
  sites, the whole lattice and the coarse lattice as three lanes, the first coarse solve
  returning t̂, whose even part a is the right-hand side of the second (Proposition 1); drawn
  from the equation, in TikZ. (b) The abstract's long sentence split, and a table in Sec. I or
  V.A: outer system, operator coarsened, coarse stencil (HDCG: the squared Schur complement,
  81 points; HDCR: nearest neighbor on the whole lattice; D_PV†D: two hops, 1 + 8 + 24 = 33
  points for blocks of at least 2, to be derived in the text; ours: D and D_PV apart, 9 points
  each), with device memory once the A100 comparison is there. (c) The end of Sec. IV: why
  both forms — Ã_R gives the exact factorized correction on the lifted basis, only Ã_L keeps
  Neff's α (Q cancels in D Q (C Q)⁻¹). (d) A roadmap at the start of Sec. XI.C: the coarse
  correction amplifies by 10³–10⁴ and the field of values leaves the right half-plane, yet the
  eigenvalues stay at Re λ ≥ 0.78 and the pseudospectra bound full GMRES, and truncated GCR(2)
  converges because the coarse solves stop at 10⁻²; subsection titles that say so.

**The aim and the end of the optimization.** The measure is the whole two-point function on
the GPU: 24³×48, m = 0.001, point source, 12 columns, setup included; 584 s at 85fea29 (setup
311, solves 251). The aim is about 400 s, from the bandwidth floors of the ncu profiles
(estimates, each to be measured):

| | now | near the bandwidth (estimate) | saved |
|---|---|---|---|
| `fold_restrict` (setup 3800 launches, solve 2 an iteration) | 32.5 ms, DRAM 11% | about 5 ms (done: P read coalesced through shared memory; RTX 3080 16⁴ 4.64 → 1.31 ms, DRAM 31% with 256 blocks for 68 SMs; GPU to measure) | setup −65 s, solves −17 s |
| `coarse_apply` (30% of a solve, 28 s of the setup) | DRAM 22–37% | DRAM 60–70% (done: fields in shared memory, 16-byte matrix loads; RTX 3080 16⁴ 82.5 → 62.6 µs, DRAM 62 → 82%; GPU to measure) | solves −38 s, setup −14 s |
| setup host time and idle GPU | 19 + 40 s under nsys; the 19 s before the first kernel is nsys's own (plain run: smearing done at 1.9 s) | to be measured in a plain run | unknown |
| `level_restrict` (11% of a solve) | 47 single-block launches an iteration, 1.2 ms each (8.4%) | a warp an output (done; RTX 3080: 187 → 11 µs, 16⁴ setup 32 → 25 s) | GPU, 6269f81: solves 251.2 → 215.5 s with 7b2c1fc's hop, setup unchanged |

`level_restrict` on the GPU at 6269f81 (ncu): the last level 1.2 ms → 133 µs (16 blocks, still
latency-bound, but under 1% of a solve now), the grid-41 level 392 → 140 µs at 67% of the DRAM
bandwidth: done.

Measured on the GPU (12 columns, one run): 85fea29 584 s; 6269f81 535.9 s (setup 298 s,
solves 215.5 s, the rest 22 s; 362 GCR iterations as before, PS within 7.3e-9); f63b8ad
(`fold_restrict` coalesced, `coarse_apply` fields in shared memory) **460.9 s** (setup 244 s:
bootstrap rounds 83 → 67 and 94 → 75 s; solves 191.6 s; the rest 25 s; 365 GCR iterations;
worst |Dx−b|² 2e-18 in one column, the others ≤ 1e-18; PS within 1.85e-8 of 6269f81); 68b76e7
(|H|⁻¹ by rounds, `hop_split` two blocks an SM, `coarse_apply` without hops apart) **433.8 s**
(filter 61 s, bootstrap rounds 59 and 68 s, setup 225 s; solves 186.5 s; the rest 22 s; 364
GCR iterations; one column at 2e-18; PS within 1.17e-8 of f63b8ad). 34 s from the aim.
6ccca76 (`coarse_apply` with hops ≤ 85 registers — 62 with CUDA 13, no spill —, `fold_restrict`
by `cp.async`, |H|⁻¹ with V in shared memory) **404.6 s** (filter 60 s, bootstrap rounds 56 and
63 s, levels 6 s, setup 212 s; solves 171.1 s; the rest 21 s; every column's iterations,
coarse applications and residual as at 68b76e7, the PS bit for bit the same). 4.6 s from the
aim. Its ncu: `coarse_apply` with hops 810/884–916 → 540/590–603 µs (DRAM 68–70%, warps 47%:
done), without 140/242 → 129/223 µs; `fold_restrict` −15% everywhere (long scoreboard 2.6 →
0.7, DRAM 34%; a 96-byte stack frame, 0.5 GB of local loads a solve launch, mostly L1 hits);
|H|⁻¹ 1.2 → 0.37 s a launch.
6d5bf18 (no run-time indexing of the fold kernels' geometry: `fold_restrict` without its stack
frame; the prolongation by pairs) **401.1 s** (filter 58 s, setup 207 s, solves 170.1 s, the
rest 24 s against 21 before; iterations, residuals and PS bit for bit those of 6ccca76). From
85fea29: −31%, setup 311 → 207 s, solves 251 → 170 s. Its ncu: `fold_restrict` without local
memory (0.26–0.5 GB of loads before), 3% faster on the GPU, now held up by wait and short
scoreboard at 35% of the DRAM bandwidth; `fold_prolong` 17.4 ms a solve launch (19.9 at
85fea29), still long scoreboard 14. **The kernel work of this phase ends here (2026-10-21,
the aim taken as met).** Left for later: `fold_restrict` and `fold_prolong` at 27–35% of the
bandwidth, the filter (58 s, its cost the number of operator applications).
The ncu of 68b76e7 (ncu times): `hop_split` 13.5 → 7.9–8.6 ms (DRAM 39–41%, warps 24%,
long scoreboard); |H|⁻¹ 4.8 → 1.2 s a launch, now latency-bound (2 blocks of 64 an SM, 6% warps,
waiting on V in global memory: V in shared memory too fits the GPU's 164 kB, not the RTX
3080's); `coarse_apply` without hops 219/397 → 140/242 µs, with hops unchanged at 810–916 µs:
128 registers there with CUDA 13 (96 with 12.5), warps 24% — `__launch_bounds__(256, 3)` gives
62 registers without spills.
| `fold_prolong` | DRAM 31% | | −6 s |
| `blocks_abs_inverse_gamma5` | 3 launches a setup, 3.8 s each, 1.15 TB of DRAM traffic | H in shared memory, rounds of disjoint pairs (done; RTX 3080 0.70 → 0.10 s; GPU to measure) | −11 s |
| `hop_split<float>` (2 × 1024 launches, 9.4 ms) | 168 registers, one block an SM | two blocks an SM, 128 registers (done; RTX 3080 −20%, DRAM 88%; GPU to measure) | about −8 s |
| `fold_orthonormalize` | 42 blocks, 12% warps active | more blocks | a few s |

`fold_restrict_tiled_kernel` on the GPU (f63b8ad): 11.6–12.2 ms in a solve (was 32.5), 5.8 ms in
the bootstrap (was 21.7), DRAM 29–34%, warps active 30%: shared memory (28 kB a block) allows 5
blocks an SM, and it waits on its loads (long scoreboard, wait). Tried on the RTX 3080 and not
kept: four loads of a thread issued before their stores (72 registers instead of 56, 10–15%
slower); P read straight into registers, no tiles (31% warps active, but the half-used sectors
are fetched again from DRAM: 307 → 510 MB a launch, the heavy shape 5.0 → 5.4 ms). Left:
copies to shared memory that do not go through registers (`cp.async`, sm_80), double-buffered.
`coarse_apply_kernel` on the GPU (f63b8ad): the passes with the hops 19–21% faster (DRAM 37 →
46%), those without 18% slower (128 registers for the unrolled links, warps 35 → 24%); now a
kernel of its own without the hops (RTX 3080: 70 → 44 registers, 19 → 16 µs).

The ncu of the setup (85fea29): the filter's `hop_kernel<float, many>` (728 launches, 15.8 s)
was the Chebyshev step's last hop, which 7b2c1fc sends through `hop_gemm`. `fold_restrict` in the
bootstrap has the shape of the solve's (DRAM 11–12%, L1 hits 92%, long scoreboard and LSU
throttle): a thread for each (coarse site, component) reads its part of P one half at a time,
neighboring threads 192 B apart, so nothing is coalesced.

Rules:
1. A kernel is done at 60–70% of the DRAM bandwidth, or within 1.5 times its floor. Beyond
   that only fewer bytes help (half precision, several right-hand sides): the next phase.
2. A change that gains less than 5% end to end on the GPU is reverted.
3. The phase ends when no part is above 10% of the total and far from its floor.
4. Against Grid's HDCG: if we are clearly faster (1.5 times or more), finish the table and
   stop. If not, find where: more iterations or coarse applications is the algorithm (next
   phase, noted here), more time an application is this phase.
5. GPU budget: one ncu and one plain run a change; the final numbers of the note about 3 h.

Not in this phase: multi-GPU, autotuning, CUDA graphs, half precision, a QUDA backend,
cuda-rust, CGNE (the double `hop_gemm` was the last change). Several right-hand sides a solve
as a parameter (item 17) only if the GPU memory test allows it.

### 19. CPU multigrid: the next optimization phase (decided 2026-10-21)

After the dual cycle ("Known, not understood") is settled: that work runs long CPU jobs (12⁴
runs of 87 min on about 8 cores), and CPU timings taken next to it are not to be trusted.
The device phase (items 9–18) is the model: measure, change one thing, keep it only if it
gains, results the same to rounding.

**The measure.** 12⁴, setup S (stout 0.1×3, M5 1.0), m 0.001 and 0.01, a point source of 12
columns, setup included, i9-12900 with 16 rayon threads on the P-cores (Bridge++ with 24 threads,
the E-cores included, took 40 times longer an iteration: check our scaling at 16 and 24 too).
`examples/mdwf_pv_eo_mg.yaml` as the run. The reference is our CPU even-odd CGNE on the same
propagator (m 0.01: 158.9 s, α 1; 109.9 s, α 0.6; item 15) — Bridge++ has no domain-wall
multigrid. **Aim:** the multigrid with its setup faster than that CGNE at m 0.01, and clearly
faster at m 0.001. First step: a `perf` profile of setup and solve, as the ncu profiles were
for the device, to put the items below in order.

**Directions,** roughly in the order expected to pay:
1. **Build flags.** `-C target-cpu=native` (AVX2 and FMA on the i9-12900; Alder Lake has no
   AVX-512) for the `cpu` and the `simd` backend; `simd` was 10% slower than `cpu` without it
   (item 15). A proposed session, "CPU SIMD backend with target-cpu=native vs Bridge++", has
   the brief. Decide whether release builds of `ruttice` should default to it (portability of
   the binary).
2. **The coarse operator build** (item 7): most of the CPU setup. Left after the partial fix:
   the one application of D (15%), Q and the fifth dimension of w (21%), the hops (11%), the
   restrictions (10%); the hop sorting is a serial loop over the fine sites.
3. **Fused vector passes.** The CPU `Field` takes the default `Vector::chebyshev_step` (axpy,
   axpy, scale, axpy: four passes over the vectors), where the device does one (2026-10-20);
   the smoother is in every cycle. Same for any other default `Vector` method that `Field`
   does not override: list them, fuse those in the cycle and the setup. Memory-bound on the
   CPU as on the GPU, so the gain is the passes saved.
4. **Single precision above the coarse lattice** (item 8, done): `fine_precision : single` on
   the CPU, the CPU and the device on one cycle (`TwoGrid`).
5. **Restriction and prolongation** (`basis.rs`, `restrict_site`, `prolong_site`): the device
   gained most from reading P in the order it is stored (`fold_restrict`, 32.5 → 12 ms).
   On the CPU check that a thread walks P of one aggregate contiguously and that all vectors
   of a site are done in one pass; P in f32 (not half: item 8's note).
6. **The coarse operator apply** (`coarse_op.rs`): on the device, reading a coarse site's and
   its neighbors' fields once and the matrices in wide words gave 25–35%. On the CPU: the
   nine 2n_v × 2n_v blocks as a small complex GEMV per neighbor, vectorized (or a small GEMM
   when several right-hand sides are solved together), the neighbor fields kept in cache by
   the site order.
   **Partly done 2026-12-22**: a row of a block times a vector is two real dot products of the row
   as it is stored, Re = m · (x_re, −x_im) and Im = m · (x_im, x_re), each in two registers of 8
   lanes (`two_dots` in `coarse.rs`). The matrices are stored as before. `coarse_bench` (16⁴, 4⁴
   blocks, double, 2 threads, native): dim 64 15.5 → 8.6 ms, dim 32 6.9 → 3.3 ms, 12 right-hand
   sides at dim 64 159 → 37.8 ms. Not measured in a whole multigrid run. The same serial sums are
   left in `restrict_site`, `dot` and `norm_sqr`.
7. **The levels below and the small coarse solves.** On the device the last level was a single
   block until each output got a warp; on the CPU the analogue is rayon overhead on tiny
   levels: below a size threshold, serial. The dense inverse of the last level and the |H|⁻¹
   of the blocks (setup, once) only if the profile shows them.

**Rules** (as item 18): a change that gains less than 5% end to end is reverted; iterations
and the PS correlator as before, to rounding; the commit and the numbers in this item.

### 20. Device: the HMC multigrid profiled (2026-10-23)

One short trajectory on 24⁴ (stout, m 0.001, 20 test vectors, levels below), nsys and ncu
(`ruttice_20261016/prof/`). 242 s wall, 211 s of it in kernels
(87%): not launch latency, the kernels themselves. By GPU time: the fine hops 41%
(`hop_gemm<float>` alone 27%), the coarse operator 29% (`coarse_apply<float,1>` 24%), P
(restrict 12%, prolong 8%, orthonormalize 5%) 24%.

| kernel | DRAM of peak | occupancy | what limits it |
|---|---|---|---|
| `hop_gemm<float>` | 28–44% | 25% (128 registers) | the FMA pipe (70%), issue; 5900 instructions a thread |
| `coarse_apply<float,1>` | 55–62% | 47–50% | near enough to bandwidth |
| `fold_prolong` | 27% | 49% | the access pattern, 10–20 ms a call |
| `fold_restrict_tiled` | 35% | 34% | the same |
| `coarse_apply` of the levels below | 13–25% | 18% | 81 blocks: too little to fill the device; small in total |

**`hop_gemm<float>`: tried and reverted** (`examples/hop_gemm_bench`, 24⁴ Ls 8, D 1.53 ms, D†
1.15 ms; the gap is c Y applied at the neighbors, three spinors read for each):
- three blocks an SM (`__launch_bounds__(256, 3)`, 80 registers): 3.13 ms, a variant spills;
- (b − c Y) with one sum per projector and multiply-adds instead of the projected spinors:
  1.60 ms, double 2.94 ms (the compiler had folded the multiplications already);
- the neighbors' Ls spinors through the shared memory, each read once (16 barriers): 1.98 ms,
  bitwise the same results; the triple reads hit L1 (68%), and the barriers stop two blocks
  from hiding the loads.
What is left for it is a redesign (more sites a thread for independent loads, or the loads of
the next neighbor term in flight across the barrier), not a local change.

**P (2026-10-23, `examples/fold_bench`, 24⁴ Ls 8, 20 test vectors):** prolong 15.9 → 7.3 ms
(`fold_prolong_tiled_kernel`: a block for 32 sites, a site's threads together reading P in
32-byte sectors, the field written whole through shared memory; bitwise the same; HMC on 24⁴
242 → 230 s, the same iterations and ΔH). A site to each lane was slower (21 ms: 32 places of P
7.7 kB apart). Restrict (12.8 ms) tried and reverted: six sites a round 11.5 ms (sums in another
order, 10%), double-buffered rounds 29.6 ms (52 kB of shared memory, three blocks an SM).

**The setup (2026-10-23, 24⁴ m 0.001, 20 test vectors, levels below):** the filter 34.5 s, the
bootstrap 101 s (two rounds: making the correction 18 s each — P 3.9, P†DP 6.5, P†D_PV P 6.0,
|H|⁻¹ 0.8, the top 1.3 —, and the vectors 20 s and 45 s). Done: the levels below for the
bootstrap from its second round (45 → 26 s; in the first they gained nothing for 7 s of making),
the probing of the coarse operators four columns at a time (6.5 → 4.4 s each). Batching the
bootstrap's vectors (four at a time through FGMRES) gained nothing (136 → 138 s, +3.6 GB):
`coarse_apply` reads the matrices again for every vector. Setup 141 → 117 s. Left: making the
levels (7 s a round), P (4 s), the filter (35 s), and a `coarse_apply` that applies its matrices
to several vectors in one pass (then batching pays, and the tensor cores fit). The filter cannot
lose its second round: with one, HMC on 24⁴ at m 0.001 did not finish in 1500 s (the vectors too
poor). P by CholeskyQR2 instead of Gram-Schmidt (800 sweeps over W for 40 columns): 4.0 → 1.8 s,
P bitwise the same; HMC 210 → 203 s.

**Next, by the profile:** P (`fold_prolong`/`fold_restrict` at 27–35% of the bandwidth: read
it in the order it is stored, several columns a block; 2–2.5× on 20% of the time); the coarse
matrices in half precision for `coarse_apply` (bytes halved, about 1.6×); the bootstrap in
batches of 4–5 vectors, which makes `coarse_apply` a block product (the tensor cores) and saves
about a third of the setup (item 11).
Reference for the several-vector `coarse_apply`: Grebe, arXiv:2610.35526 (Lattice 2026, Wilson-clover
multi-RHS multigrid on CPUs, the `qc` library): a coarse link applied to one vector is about
1 flop/byte, to N vectors 2MN/(2M + N) (12.8 at M 32, N 16), and the same for P. Here the meter
already gives Coarse single 0.98 Flop/byte; the 12 columns of a point source would give about 10
(2M = 64, estimated, not measured). No gain for HMC, one right-hand side a solve.

### 21. CPU domain-wall: the factor b − c Y once, not on eight neighbor terms (done 2026-12-22)

The even-odd hops of the CPU applied B = (4 − M5)(b − c Y) to the input as the sweep read it, so
every neighbor term made it again: 8 × 312 Flop a spinor beside the hops' 1320. Now a first pass
makes B φ and the hops read it (`Mdwf::hop_plain`, `apply_factor`). It costs one field on half the
sites for each `MdwfHalfWork`. The checksums are the same bit for bit (27 combinations of layout,
precision, c, α and vectors). Xeon Silver 4310, 2 threads, `target-cpu=native`, 16⁴, Ls 8:

| layout | c, α | hop before, after (ms) | Ã before, after (ms) |
|---|---|---|---|
| double, sites | 0.5, 1 | 100.8, 48.3 | 376.6, 270.7 |
| double, 4 lanes | 0.5, 1 | 46.4, 25.5 | 187.4, 142.4 |
| double, 4 lanes | 0, 1 | 33.3, 24.1 | 158.2, 135.8 |
| double, 4 lanes | 0.5, 0.6 | 63.2, 27.2 | 222.0, 146.8 |
| single, 8 lanes | 0.5, 1 | 25.3, 13.7 | 99.4, 74.5 |

### 21a. CPU domain-wall: C⁻¹ on half spinors (done 2026-12-22)

`site_inv_in_place` ran the substitution twice for each chirality on whole spinors, of which only
12 of the 24 reals are independent. Now it keeps the half spinors of the two chiralities in the
place of the spinors and solves both in three sweeps along s: 984 → 192 Flop per spinor, with no
memory of its own. C⁻¹ in its own pass uses the same code. |C C⁻¹ x − x| / |x| is as before (1e-16
double, 7e-8 single; Ls 2 to 16, m 0.001 to 1). Xeon Silver 4310, 2 threads, native, 16⁴, Ls 8, 2
vectors:

| layout | C⁻¹ before, after (ms) | Ã before, after (ms) |
|---|---|---|
| double, sites | 32.4, 10.8 | 531, 434 |
| double, 4 lanes | 21.5, 10.5 | 277, 231 |
| double, 8 lanes | 26.1, 12.2 | 264, 229 |
| single, 8 lanes | 10.8, 5.2 | 146, 121 |

### 21a'. CPU: the restriction P† (domain-wall done 2026-12-22, Wilson open)

`restrict_site` uses the sums of the coarse operator (`two_dots`). Xeon Silver 4310, 2 threads,
native, 8⁴, blocks 4⁴, before and after in ms: Ls 8, 16 basis vectors, 1 vector: double 32.3, 25.5;
single 25.1, 12.5; single with P in half precision 22.3, 9.6. Ls 8, 24 basis vectors, 4 vectors:
double 130, 79; single 119, 39.5. Wilson (Ls 1) with 12 vectors: 26.1, 26.9. Open: a site of
Wilson has only 24 reals per product, so it needs sums over several sites.

### 21a''. CPU: norms and inner products (done 2026-12-23)

`norm_block` keeps eight partial sums and `dot_block` one per lane, in registers. Without lanes the
inner product keeps the plain loop: a register would first have to sort the pairs into real and
imaginary parts. Measured with 2 threads while another job used 12 of the 24 cores.

### 21b. CPU: the memory of a run (user, 2026-12-22, not started)

After the performance work: measure the peak memory of a domain-wall solve and of the multigrid
(setup and solve apart), list the fields, links, P and coarse matrices behind it, then decide what
to share or drop. To look at first:
- `MdwfHalfWork` has kept B φ, one field on half the sites, since item 21. `PvEvenOdd` holds two such
  works (quark and Pauli-Villars) that are never used at the same time and could share it.
- `share_links` sets the links again in the SIMD layouts, so the quark and the Pauli-Villars
  operator each keep a copy; in the usual layout they share one.
- `CoarseOp` keeps the inverses of the diagonal blocks for both parities.

### 22. The work report: complete (2026-10-25)

Every kernel and CPU operation counts itself (DESIGN §7.11); where the backends differ by design
is listed in USAGE (domain-wall fifth dimension, the CPU's ln det of even-odd clover, the setup
of the Wilson and clover multigrid, bytes of links and P). `tests/cuda_bridge.rs` compares every
kind of a clover RHMC trajectory and of a clover multigrid solve on the two backends; in the
trajectory the solvers take other iterations and restarts on the two, so the fine work agrees
up to whole applications of D†D and the vectors to 1e-3 (2026-10-26). Open: the
Jacobi sweeps of |H|⁻¹ are an estimate (six); nothing compares the domain-wall counts or the
setups across the backends; the face exchanges are not counted (communication).

Planned (agreed 2026-10-25, after the work on the structure and the bugs): the report against
Nsight Compute on 16⁴ or 24⁴, clover and domain-wall solves: the bandwidth the report implies
(GFlop/s over its Flop/byte) against the DRAM GB/s ncu measures, kernel by kernel, to see how
far the model (no caches) is from the traffic.

### 23. Readable output and where the time goes (planned 2026-10-26, not started)

The run output is hard to read: the header repeats the lattice (`src/app/wilson.rs:900`), one
solve line holds iterations, residual, time, flops, GFlop/s, the share and intensity of every
kind of work and the count of counts (`wilson.rs:914`, `meter::Counts::line`), and the
correlator table is not aligned, with exponents as `e1` where Bridge++ writes `e+01`
(`wilson.rs:949`). Its GFlop/s is the counted flops of the whole solve over its wall time, so it
says nothing about one kernel or one step. Plan, on an `exp/*` branch (not main):

- **Header**: one key a line (lattice once, version and commit, gauge and plaquette, fermion,
  solver, source).
- **Solve summary** as a small table (quark, iterations, restarts, |DS−b|²/|b|², seconds); the
  per-kind shares and the count of counts only with `--verbose`.
- **Correlators**: the same columns and order as Bridge++'s reference files (pair, channel, t,
  Re, Im; `tests/spectrum.rs` compares them), aligned, exponents with sign and two digits.
- **Where the time goes**: nested spans `meter::span("…")` in the algorithm code written once
  (outer Krylov, residual, cycle, pre- and post-smoother, restriction, each coarse factor and the
  levels below, prolongation, vector operations; the setup: filter, bootstrap rounds, P, the
  probing of the coarse operators, the LU of the last level). Each span keeps calls, inclusive
  and exclusive time, and the flops and bytes counted inside it, so each step gets its own
  GFlop/s. On the device the times come from **CUDA events recorded on the stream at the span
  boundaries** and read at the end (no synchronization); the CPU uses the clock. Spans also emit
  NVTX ranges.
- **Output**: the span tree in the terminal; a tsv (span path, calls, seconds, flops, bytes) in
  `Output.file` for scripts, so the terminal format can change without breaking parsers.
- **Checks**: the exclusive times add up to the solve; the span times against Nsight Systems on
  one run; the solve time with spans on and off (their overhead); the proportions against the
  V-cycle breakdown of the Bridge++ work (`bridge_cuda/docs/latex/pvprec_amg.tex`, Table
  vctime: smoother 65%, coarse solve 13%, restriction 11%).
- **Parsers to update with it**: `tests/spectrum.rs`, `tests/run.rs`, the examples in
  `docs/USAGE.md`, and scripts that read the `seed …: … iterations` lines (e.g.
  `collect_results_20261026.py`). The other apps (`mdwf.rs`, `mdwf_cuda.rs`, `hmc.rs`)
  get the same layout.

### 24. Residual histories in HMC (propagator runs done 2026-12-22)

Every solver tells its operator of each step (`LinearFn::solver_step`), and the propagator runs
print the steps by `Main.verbose_level`. HMC prints the solves of the domain-wall multigrid and the
forces (2026-12-25), not the steps of CG. The coarse solves of the Wilson and clover multigrid and the multishift solver do
not report steps.

### 25. GCR(2): a safeguard against the fixed point (found 2026-10-27, not started)

With exact coarse solves (1e-20, BiCGStab on the exact PV adjoint) GCR(2) on 12⁴ S reaches a
residual with |⟨r, Ã M r⟩|/(|r||Ã M r|) ≈ 1e-10 after ~15 steps and keeps it: |r|² does not change
in any digit for the next 480 steps (2e-11, 6e-8, 5e-10 for three rhs). A fixed M repeats the step.
Measured (`ruttice_20261016/gcr_rescue2`, `gcr_rescue3`, `gcr_blocks12`, `gcr_angle12`, binaries
`fflowHPC_gcrtest3`–`7`, example patches there): exact cycle 0/5 on 12⁴ (also with 3⁴ blocks 0/3,
2⁴ blocks 2/3), 5/5 on quenched and dynamical 16⁴, 2/2 on 24⁴ (Q +4); random perturbations of the
exact cycle 75/75 on 12⁴ (δ 0.02–0.5); fixed ones stagnate on 12⁴, δΓ5M also on 24⁴. The solver's
cycle (MINRES, 1e-2) converged in every run. Not the topology (24⁴ Q = +4 converges), not the
parity of the coarse lattice (3⁴ blocks give 4⁴ and stagnate). Open: why 12⁴ reaches it.
- **Safeguard.** In `solver/gcr.rs`: |⟨r, q⟩|/(|r||q|) is one inner product per step (q = A z is
  made anyway); below a threshold (1e-3?) change the direction, e.g. a small random perturbation of
  z (δ 0.02 sufficed on 12⁴) or keep more directions for a few steps. Report how often it triggers
  in the production runs (expected 0). A `fix/` or `feat/` branch.
- **Tests.** The 12⁴ S exact cycle converges with it; production iteration counts unchanged.

### 26. When the bootstrap ends (rule by the residual of the probe since 2026-12-27)

The bootstrap ends when four steps on Ã x = y, with y the lowest Ritz vector, leave |y − Ã x|²/|y|² at 0.03
or below (`Setup.bootstrap_convergence_criterion_squared`), or when two probes in a row gain less than 1.5.
Before, it ended when the Ritz value fell by less than 4. A small fall also comes from a cycle that is still
weak. On 24⁴ S 000602 the third probe gains 1.5 and leaves 0.77, and GCR(2) then does not converge in 200.

HMC at m 0.001, seconds per trajectory, setup and updates included (one trajectory on 24³×48, mean of two
on 24⁴; mixed CG 1984 and 802 s). The two volumes do not have the same setup, 24 test vectors on 24³×48
and 32 on 24⁴, so the rules can be compared within a column only. With 32 vectors on 24³×48 the last rule
takes 1194 s (below).

| rule | 24³×48 | 24⁴ |
|---|---|---|
| gain below 4 (before) | 1490 | 503 |
| gain below 2 | 1446 | 516 |
| two gains below 4 in a row | 1375 | 551 |
| residual 0.1 | 1446 | 498 |
| residual 0.1, update when the extra solve time equals its cost | 1365 | 509 |
| **residual 0.03** | **1356** | **512** |

Propagators of 12 columns to 1e-18, setup S, v2, 24 test vectors, solve and setup: 24³×48 393 s against 842 s of mixed CGNE
(2.1×), 24⁴ 132 against 257 s (1.9×).

- **Open: no rule should make HMC faster and the propagators slower, nor 24⁴ slower than before.** The rule
  was merged on 2026-12-27 by the user's decision, with 24⁴ 2% slower than before (512 against 503 s).
  Two causes were found.
  1. Too few test vectors on 24³×48. Propagators of 12 columns (point source, v2), setup + solves in
     seconds, with mixed CGNE 842 on 24³×48 and 257 on 24⁴:

     | lattice | vectors | rule | rounds | setup | iterations | setup + solves |
     |---|---|---|---|---|---|---|
     | 24³×48 | 24 | gain 4 | 4 | 151 | 55.7 | 386 |
     | 24³×48 | 24 | residual 0.03 | 6 | 202 | 46.5 | 393 |
     | 24³×48 | 28 | residual 0.03 | 4 | 177 | 25.8 | 296 |
     | 24³×48 | 32 | both | 3 | 167 | 19.0 | 257 |
     | 24⁴ | 32 | both | 3 | 80 | 15.3 | 115 |

     So with 32 vectors the rules agree, and with 24 the new one is 2% slower. In HMC a new setup gives 47
     iterations per solve on 24³×48 with 24 vectors, and 22 on 24⁴ with 32. HMC on 24³×48 with 32 vectors
     fits in 24 GB since work fields that wait are given back (peak 22.81 GiB, about the limit). One
     trajectory takes 1194 s, 1.66 times faster than CG (1984 s) and 1.14 times faster than 24 vectors
     (1355 s). Solves of the forces 554 against 768 s, updates 313 against 244 s
     (`rounds_20261227/a2448_nv32.log`).
  2. The update in HMC on 24⁴. The first trajectory takes 538 s against 524 s with the old rule. The first
     update does one round instead of two (updates 130 against 148 s), the solves after it start at 31
     iterations instead of 26, and the next update waits for 1.5 times that larger start, so the solves
     take 248 against 215 s. The time of the update has to be settled together with the stopping rule.
- With the residual at most 0.1 the solves took 12-32 iterations in nine runs with fixed rounds. Above 0.5
  they took 44-154 or did not converge. This was the basis of the rule.
- Rejected: leaving out the vectors that are already good (at most 2 of 48-60 improvements in a setup gain
  less than 2); updates in HMC without a bootstrap round on 24⁴ (516 s with it): P made again of the old
  vectors 645 s, only the coarse matrices made again 663 s, the last 8 solutions as test vectors 674 s, each
  with two stalls. Sixteen solutions are nearly dependent.
- Not tried: the update when the extra iterations since the last one cost as much as it does, counted in
  iterations so that runs repeat; a scan of the interval of the smoother.
- An idea of 2026-11-11, a floor of the lowest Ritz value from the quark mass (σ ≈ 0.23 m on 12⁴ and 16⁴
  with topological charge), would save the probe. It does not hold without such modes (16⁴ v2).

### 26c. The time of the solves with D† (measured 2026-12-28, for the MG note)

Every solve of the multigrid HMC is one with D† and one with D, so the time of D† belongs beside Table
`tab:b5`, which has iterations only. Seconds per right-hand side without the setup, median of four
configurations, GCR(2) to 1e-18, commit 6b7ee25, mass 0.001, Ls 8, a random and a residual right-hand side:

| lattice | setup | D | D† through D | D† by Γ5MΓ5 |
|---|---|---|---|---|
| 24³×48 | S | 8.7, 10.0 | 8.2, 10.1 | 9.3, 11.6 |
| 24³×48 | B | 8.9, 10.3 | 9.0, 10.4 | 10.2, 11.4 |
| 24⁴ | S | 3.6, 3.7 | 3.5, 4.1 | 4.3, 5.3 |
| 24⁴ | B | 4.4, 4.8 | 4.1, 4.8 | 4.9, 5.6 |

An iteration takes the same time in all three, so the times follow the iterations. To do: add these
columns to `tab:b5` when the elapsed times of the note are rerun from one commit, and change its cell of
12⁴ S (random, Γ5MΓ5: two of four configurations stall, three before) with the paragraph on GCR(8).

### 26a. Reference numbers for whoever puts the multigrid HMC into Bridge++ (user, 2026-12-27, not started)

The kernels can be called from C++, but the setup, its end, the updates and the treatment of stalls are in
Rust. A port has to reach the same speed, so text and numbers must let its author find the first step
that differs. After the rules of item 26 are settled and all numbers come from one version of the code:

- `MG_HMC_WALKTHROUGH` holds every rule with its reason and its default, so that it can be written again
  without reading Rust.
- A table with fixed configuration and parameter file, for 24⁴ and 24³×48 with the same number of test
  vectors: the largest eigenvalue and the Ritz values of the filter, the Ritz value, gain and residual of the
  probe before every round, the iterations of the coarse solves with D and with Pauli-Villars, the GCR iterations
  and the residual after each, the seconds of each part of the setup and of one cycle.
- One HMC trajectory: the iterations of every solve, where the updates were made and why, plaquette and ΔH.
- How closely a port should agree: quantities without random numbers to rounding, those that depend on the start
  vectors within a stated range from several seeds. To be measured.
- What costs speed without an error: too few test vectors, no levels below the coarse lattice, a late or a
  weak update, each with its measured cost.

### 26b. The initial guess of HMC and the device memory (review of 2026-12-28, not urgent)

`Chrono::guess` has all kept solutions on the device at once. With the multigrid on 24³×48, 6 did not fit in
24 GB and 4 did. More of them would need single precision or one at a time.

### 27. Findings of the reviews of 2026-11-12

Four independent reviews (the bootstrap stop, the HMC multigrid and D† through D, the device
code of 0.10.0, the HMC parameter file), all from reading the code and small CPU runs.

Fixed (CHANGELOG, Unreleased): the regularized coarse CG that panicked once it dropped converged
vectors (`cycle_on_vectors_that_converge_apart`, which panicked before the fix); HMC keys that
gave another action than the file states (the Fopr checks of the propagator files, the
Pauli-Villars mass, `c_plaq`/`c_rect` with the plaquette action, a domain-wall boundary of 0, a
denominator of another L_s or boundary or with `neff_alpha`, L_s out of range); `matrix_free_adjoint`
above 128 test vectors (the copy instead); `tikhonov_epsilon` not finite; a breakdown of the HMC
inner solver (CG instead); the stall retry with 0 rounds; ranges of `trajectory_length`, the
stops, the flow, `beta`, `lambda_Omelyan`, `Rational.upper_bound`, `maximum_number_of_restart`;
the refresh tick of a retried solve; the FGMRES step limit; the test named `minres` (now the
regularized solve, MINRES and BiCGStab); KERNELS_NOTE on `coarse_adjoint_apply_kernel`; USAGE on
the stop of the coarse CG; the "exp:" labels.

Fixed afterwards: a `MultiGrid_HMC` block without the multigrid, start keys of another start,
multigrid keys of the other fermion kind (refused for domain-wall fermions, noted for Wilson and
clover where they differ from their defaults), the Chebyshev default of HMC (8 steps with the
block or without), and the device test of `matrix_free_adjoint` (⟨c, A A† c⟩ = |A† c|² with the forward
operator; 2 to 128 test vectors).

Left:

- Keys HMC does not use are now notes printed after the header (`# note:`): a start format
  with a cold or hot start, an output format without an output file, `lambda_Omelyan` with
  Leapfrog, `GaugeSmearing` no action uses, kept directions with CG or BiCGStab,
  `Main.verbose_level` and `simd_lanes`, a flow that skips every trajectory.
- `dagger_solve : Through_D` refuses b = 0 with c = 0 or m = 0, where B5 = b − cY is singular
  (Y^L_s = ±m on each chirality, so |λ|^L_s = |m| for the eigenvalues of Y). B5 is also
  singular when b/c is exactly an eigenvalue of Y, (b/c)^L_s = ±m with the sign of the corner of
  Y; that case, of measure zero, is not refused, and the sign was derived and has not been checked
  numerically.
- Under the regularized solve the PV block inverses are still made and unused (setup time; a
  singular PV block stops the setup for nothing). Removing them changes `CoarseParts` on both
  backends; measure the setup time first.
- (Fixed 2026-11-13 on exp/small-fixes.) The launchers of `fold.cu` did not check
  `cudaFuncSetAttribute` (`coarse_apply_launch_as` neither); all six now go through
  `allow_shared`. The static limit is per process, which is per device (one device per process).
- A regression test of HMC by CG, Gamma5_cycle and Through_D on 4³×8 (about 4 minutes on the
  CPU; the reviewer's runs gave the same plaquette to 15 digits).

### 28. Setup time (2026-11-12, in progress)

With `bootstrap_number_of_rounds : auto` the setup on 24³×48 (S, m 0.001, v2) takes 305 s
against 203 s with 2 rounds: the filter 59 s, rounds 1–3 50, 70 and 67 s, the probe of round 4
33 s, the final P, coarse operators and levels 26 s. From the probe's 33 s a cycle takes about
30 s to make and the 16 vectors about 40 s per round (an estimate by difference; nothing timed
inside the setup yet). The rerun with `auto` (`rerunA/`) keeps the worst configuration at
21–22 iterations against 43–44 with 2 rounds at m 0.001, and stops after 1 round at m 0.1–0.05.

Two changes are made and checked on the device (2026-11-13):
- The final setup takes the cycle the probe ended the bootstrap on (P, P†DP, P†D_PV P, the
  levels) instead of making it again, when the bootstrap's cycle settings are the solve's and
  the coarse operators are in single precision. The inputs are the same (the same function on
  the same vectors; the level vectors f32 → f64 → f32 are exact). Checked with
  `RUTTICE_CHECKSUM=1` on `rerunA/T_ps_S__v2` with the old and the new binary
  (`filterscanA/checksum_*.log`): the probe's P†DP, P†D_PV P and their block inverses have the
  checksums of the old final setup, P the same, and the 12 solutions the same checksums,
  iterations, coarse applications and residuals.
- The top of the smoother (50 steps of the power iteration on Ã) once for all rounds of the
  bootstrap: it is that of Ã, which the vectors do not change. Its checksum is the same in every
  round and in both binaries.

Without checksums the setup of the same job takes 273 s against 305 s (`filterscanA/keep_*`).

A profile by nsys (`filterscanA/prof_T_ms_S_v2*`) found the device idle while the host worked:
- 16 s at the start of the filter: `random_even` drew the 2·10⁹ reals of the 16 start vectors
  one after the other on one thread, the odd sites included. SplitMix64 adds a constant to its
  state per draw, so each site now starts at its own draw (`TestRng::skipped`) and the sites
  are filled in parallel; `random_spinor` the same. A test compares both with the draws one
  after the other, on one process and on a split lattice.
- 2.2 s per round in `Stashed::set_vector`: each vector came back into a new `Vec` (0.16 s for
  0.27 GB, the pages faulted in during the copy) and was then copied. It now goes straight into
  the stash (`download_into`; 0.035 s in a test program).
- 2.3 s per round in `stash`, the 4 GB of the vectors into a new `Vec` (1.8 GB/s). Into pinned
  memory the copy takes 0.22 s (test program), but pinning 4 GB takes 2.0 s. `Stashed` now
  holds its fields in pinned memory (`PinnedHost`) from a cache of the process: a dropped block
  is taken again by a request of at least half its size. Checksums of `rerunA/T_ps_S__v2` the
  same at every stage (`filterscanA/checksum_pinned_*`); setup 246 s against 258 s. The cache
  keeps the host memory of the process 3.8 GB higher after the setup (4.6 GB against 0.8 GB);
  the peak (19.7 GB) is the same.

With both changes the checksums of `rerunA/T_ps_S__v2` are those of the build before at every
stage (`filterscanA/checksum_hostfast_*`), and the setup of T_ms_S m 0.001 v2 takes 258 s
(262 s with `RAYON_NUM_THREADS=2`): the filter 50 s, the rounds 48, 65 and 62 s, the probe 31 s.

The kernels of that setup by device time: the fine hops (`hop_gemm`) 73 s, the coarse
operator in the cycles (`coarse_apply`) 36 s, the restriction (`fold_restrict_tiled`) 34 s,
the probing of the coarse operators (`hop_split`) 26 s, the prolongation 8 s. The restriction
reads all of P per call (4 GB in half precision, 6.7 ms); each coarse operator is made with
about 1000 of them.

The filter scan (`filterscanA/F*`, m 0.001, α 0.6, 4 configurations): with 1 filter round
instead of 2 the filter takes 42 s against 59 s, but the bootstrap needs 4 rounds on S (setup
344–358 s against 305–323 s), and on S 000802 it stops after 2 rounds with the gain of the
probe 3.9 and the solve takes 86 iterations (18 with 2 filter rounds). With none the bootstrap
needs 4–5 rounds (setup 315–396 s). Two filter rounds stay.

Next:
- The making of the coarse operators, 15 s per cycle and 4 cycles per setup. Per operator and
  batch of components: 8 `hop_split` (6.2 ms each), 8 restrictions of a neighbor term (4.7 ms; they read
  only the face sites already) and one of the inside (18.3 ms), one prolongation (11.6 ms). The
  batch is 1 component on 24³×48: the budget is a quarter of the free device memory, at most
  3 GB, and a component takes three fine fields (1.5 GB). So P is read 9 times per component
  and operator, 64 components, 2 operators: the restrictions are 7.2 s per cycle.
  (a) Done: a budget of half the room, at most 6 GB. The checksums of `rerunA/T_ps_S__v2` the
  same at every stage (`filterscanA/checksum_batch_*`); the setup of T_ms_S m 0.001 v2 takes
  233 s against 246 s, its device peak 18.4 GB against 17.0 GB (the solve's 20.6 GB the same).
  (b) Done for the hops: `hop_aggregate_faces_kernel` makes the 8 neighbor terms in one pass, adds those within
  an aggregate to `inside` in the order of the neighbor terms (`__fadd_rn`) and writes the others into
  compact faces, which the restriction reads in its neighbor term mode. 20 ms per two components against
  8 × 6.2 ms per component, 25.6 s → 5.2 s per setup (`filterscanA/prof_faces2*`). The
  checksums of `rerunA/T_ps_S__v2` the same at every stage (`checksum_faces2_*`); the setup of
  T_ms_S m 0.001 v2 takes 219 s against 233 s, its device peak 17.9 GB.
  (c) Done: a budget of 3/4 of the room, at most 8 GB, gives batches of 3 (fewer reads of P):
  restriction 24.1 → 20.9 s, prolongation 11.2 → 9.6 s, setup 219 → 214 s, its device peak
  17.9 → 19.8 GB (the solve's 20.6 GB the same); checksums the same (`checksum_batch3_*`).
  Not done: the 8 restrictions of the faces in one pass, P read once per site for all its neighbor terms
  (an estimated 2.5 s per cycle). The sites of a face would fall into other groups of the
  tiled restriction, so the sums would round differently: the coarse operators would no
  longer be those of before bit for bit.
- Done: `DeviceSpinor::upload` put the reals in the order of the device on one thread, through
  a buffer in double precision (9.5 s for the 16 start vectors of the filter, 10⁹ reals, and
  4 s at the first round). The sites now go in parallel straight into the precision of the
  device. Checksums the same (`checksum_upload_*`); setup 214 → 204 s, the filter 49 → 41 s,
  the host peak 19.7 → 12.1 GB.
- The face exchange of several processes without NCCL (`Transport::Host`) copies the faces
  through pageable host buffers every hop; they are reused, but not pinned.
- The PV block inverses made and unused under the regularized solve (item 27).
- `bootstrap_number_of_steps` (4): a scan once the profile is in.
- The 16 vectors of a round through the cycle together: the coarse operators would be read once
  for all of them, but 16 FGMRES(4) at once need about 50 GB on 24³×48 (estimated: about 3 GB per
  vector in single precision), beyond the GPU; at most 2 at a time there.

### 29. `su3_recon`: one rule for how the operators keep the links (device done 2026-12-23, CPU open)

The key `su3_recon : auto | 12 | 18` (QUDA's numbering) is in `Gauge` and in `HMC`. On the device both
paths read it (`DeviceGauge::set` and `set_on_device`) and give the same bits for the same links. The
choice holds for the whole run (`cuda_bridge::set_su3_recon`).

Open:
- The CPU. It keeps whole links (`LinkFormat::Full`; only `app/bench.rs` uses `TwoRows`) and
  refuses `12`. Measured 2026-10-07 on a 12-core Xeon (ms per Wilson application, whole / two
  rows): 1 thread 16⁴ 26.6 / 32.3; 12 threads 16⁴ 2.60 / 3.09, 32⁴ 38.7 / 44.8; AVX2 12 threads
  32⁴ 33.8 / 31.6. So `auto` on the CPU would keep whole links, except perhaps the AVX2 build on
  large lattices: decide what `auto` means there (user, 2026-12-17: "auto的選擇有點微妙") and
  how to explain it to Kanamori and Matsufuru. The SIMD layout (`Aosoa`) has no two-row sweep.

Measured on 16⁴ (2026-12-23, short trajectories with stout links, two runs each): clover HMC in double
precision takes 6% less time with `12` than with `18`. Domain-wall HMC at Ls 8 in mixed precision takes
the same time within the scatter of the runs (0.6%).

## Ideas from the literature (to evaluate later)

- **Test vectors from a renormalization-group blocked lattice** (Eick and Mawhinney,
  PoS LATTICE2025 048): their coarse low modes, interpolated, as the starting vectors of the
  filter and bootstrap, to cut the setup (207 s on 24³×48 at 6d5bf18), above all for HMC.
- **Chiral SVD truncation of a larger set of test vectors** (Whyte, Stathopoulos, Romero,
  arXiv:2505.14399): more vectors truncated per aggregate and Γ5 chirality to the present
  coarse size, streamed to save device memory. It breaks the exactness of the correction on
  {s, t̂}; measure whether the gain outweighs it.
- **The fifth-dimensional structure of the low modes** (from Eick and Mawhinney: their coarse
  low modes fall off more slowly in s and are more jagged than the fine ones). Two steps:
  (a) look first — the s-profile of our filtered low modes per aggregate, and how many
  different profiles a block sees (the singular values of a test vector's restriction to one
  aggregate, arranged as s × (sites, spin, color)); (b) if there are several, split each
  test vector in s as it is split in chirality now (the walls apart from the bulk), which
  enlarges the coarse space without more setup vectors and keeps s and t̂ in the span
  (Proposition 1 still exact); the coarse operator grows as the square of its dimension.
  Motivation: on 24³×48 (S, m 0.001) 16 test vectors stagnate and 24 need 162 iterations
  against 29–32 with 32 (6d5bf18), while 16 suffice on 12⁴.

## Continuous integration

There is none (`.github/` does not exist; note that `.gitignore` ignores every top-level entry
not listed, so `!/.github/` must be added). Evaluated, not set up:

- **Every push:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
  `cargo test --release` on the CPU (about 10–15 minutes, mostly `tests/hmc.rs`).
- **Separate job:** `cargo clippy --all-targets --features cuda-bridge` with the CUDA toolkit and
  cmake installed (`RUTTICE_CUDA_ARCH=80` to shorten the nvcc build): compile check only.
- **Not on hosted runners:** the GPU tests (`tests/cuda_bridge.rs`) need a self-hosted runner with
  an NVIDIA GPU. The `mpi` feature needs OpenMPI and libclang (`tests/mpirun.rs` skips without
  `mpirun`); `hdf5` 0.8 has known problems with HDF5 1.14.
- A green CI would cover the CPU paths only; every number of the multigrid paper is from the
  device.

## Multigrid paper (`docs/mg_background/`)

> **To be run again before the paper is submitted (user, 2026-12-27).** After the end of the bootstrap
> (item 26) is settled, all from one committed version, whose hash the log prints:
>
> - **The solves with D†** (results.tex, Table `b5` and the GCR(8) paragraph under it). The present
>   numbers are of 2026-12-08 (`multiconf/autoR/daggerT76`, `daggerT77`, code 7c36162), before the kernels
>   were made faster (from 2026-12-18) and with the old end of the bootstrap. Checked 2026-12-27: they agree
>   with their logs, and the table has iterations only, which the kernels change by rounding at most. The
>   new end of the bootstrap can change them. The caption should then say that GCR with Γ5 M Γ5 does not
>   restart from the true residual every 100 steps, while the solves with D do.
> - **Every elapsed time and speed-up over CGNE** (mass scan, point source, volume). The runs are of late
>   November and early December, before the faster kernels, which changed both the multigrid and CGNE.
>
> MG_WALKTHROUGH and the note still describe the old end of the bootstrap (gain below 4).

Target (2026-10-26): arXiv, then Phys. Rev. D. Needed before submitting: more configurations,
the third baseline and the volume trend (below), a dynamical ensemble, a rewrite to the
journal's length (revtex, the line-by-line derivations to MG_WALKTHROUGH).

- **The automatic bootstrap: a stop that tells a weak cycle from vectors at the lowest modes**
  (2026-11-14). Found (results.tex, Sec. autorounds, from `autoR/rerunT` and `rerunT/old1`): the
  rounds are as many as θ needs to fall from the filter (1.5e-2 S, 4e-2 B) to a level set by the
  mass (S: 2e-4 at m 0.1, 1-4e-7 at m 0.001), by 10-150 per round; the probe gain is a lower estimate of
  the round's gain (32 pairs r_min 1 / r_min 2 from identical first rounds: round/probe 1.06-20.6,
  median 1.15), so the rule never does a round that gains less than 4, but it stops too early when
  a weak round comes before a strong one (12⁴ S blocks 6⁴: 3.5, then 280), which r_min 2 covers
  for the first round only. Open: 12⁴ B with 6 smoother steps, configuration 1, stops after two
  rounds at θ 4.4e-4 and GCR(2) stalls (1000 iterations; configuration 2 goes on to 1.9e-6, 21).
  Since 2026-12-27 the residual of the probe decides (item 26); this 12⁴ case was not run again.
- **`examples/coarse_hermiticity` on the device**: done 2026-11-15 (`--device`, a1d84fe on
  exp/coarseherm-device): the setup on the device, P†DP and P†D_PV P in double precision on the
  host. Table pvsv rerun with it and the automatic bootstrap (`autoR/pvsvD/`). Check on 12⁴ v2,
  stout, two fixed rounds: σ_min 1.2552e-2 on the device against 1.2860e-2 on the CPU
  (`pvsvB12_sm1__v2`), 2.4% apart; the two filters start from different random vectors, so the
  check is not bit for bit.

- Not measured, listed in the note: more configurations (the main request to whoever has GPUs:
  see `reproduce.tex`), Lüscher's coherence test for the
  mass-scan basis, a rigorous lower bound on `sigma_min` (Kato–Temple), the spectrum on
  `24^3x48` (does not fit in 24 GB).
- **More 24³×48 quenched configurations** (2026-10-26, plan; not on the test machine). Continue the chain of
  `conf_quench_24x24x24x48_v2` (trajectory 602; β 6.0 plaquette action, trajectories of length
  0.5, Omelyan [22], acceptance 0.87, 45 s a trajectory on 12 CPU threads; the plaquette is flat
  at 0.59370–0.59373 from about trajectory 300, τ_int(plaquette) ≈ 4 trajectories). Save 3–5
  configurations far enough apart: the separation to be set from the topological charge
  (gradient flow, `gauge/flow.rs`), not from the plaquette; keep only the saved ones. Memory of
  the quenched HMC was not recorded; from the field sizes (one gauge field 382 MB in double) it
  should be 2–3 GB (an estimate), so a 16 GB machine is enough. Measured peaks on the GPU for the
  solves of 24³×48 (S, m 0.001): the multigrid host 19.7 GB, device 20.2 GB; CGNE mixed host
  3.5 GB, device 7.2 GB; 24⁴ multigrid host 10.0 GB, device 10.1 GB. The CPU multigrid on 32⁴
  (`cpu32/mg_32_m0.005`) stopped with exit status 1 after 6 min and left no memory record.
- **The two lifts {s, t̂} against y alone** (2026-10-26). The note now says the lifts give one
  basis per coarse solve and make the correction exact for the right form only; the left form
  used in practice misses y' by 1.6–24 on 12⁴, about as much as random vectors. Not measured:
  the left-form iterations and time with P from {s, t̂} (2n columns) against P from y alone
  (n columns, half of P and of the coarse operators), and against 2n vectors y. Without it the
  note cannot claim that the two lifts help in practice.
  **Measured on 12⁴ (2026-10-26, branch exp/basis-lifts, RUTTICE_BASIS_LIFTS; note Sec. V,
  "Choice of the prolongation basis", data/basis_12.tsv):** {s, t̂} best in three of four cases,
  left form in S 14 against 35 ({s, Ds}) and 155–311 ({s}). 16⁴ run (`basis16/`),
  24³×48 left form at m 0.001 running (`basis2448/`); both to be tabulated into the note.
- **Krylov on Ã without the multigrid, as a third baseline** (2026-10-26; after the basis-lift
  runs). The note compares the multigrid with CGNE only, so its 4.5–4.8× mixes A′ (Kanamori,
  Chen and Matsufuru: Krylov without squaring) with the multigrid. To separate them, on the
  24³×48 mass scan (`runs/mg_24.yaml`, seven masses, S and B): BiCGStab (or GCR) on Ã_L with no
  preconditioner, and with the Chebyshev smoother alone as preconditioner, same precision and
  stopping rule as the multigrid; report Ã applications and wall time. The prototype log
  (16⁴, m 0.005) had 310 BiCGStab steps (622 Ã), Chebyshev alone 62 (622 Ã), the multigrid 29
  (322 Ã), and on 12⁴ the multigrid did not beat the polynomial once its coarse cost was counted,
  so the gain is expected only at large volume and light mass. Also a volume axis at
  m 0.001 and 0.01: 12⁴, 16⁴, 24⁴ and 24³×48, CGNE (double, mixed), BiCGStab on Ã_L,
  Chebyshev alone and the multigrid, S and B, all with one binary (the e044050 export), to
  see from which volume the multigrid wins once its setup and coarse cost are counted.
  BiCGStab on Ã runs in double only (mixed precision is CG on Normal_left only), so compare
  its time with double CGNE and its Ã applications with all. **All 100 runs done (2026-10-26,
  `baseline3/`, e044050)**, none at the 30 min cap; the Chebyshev-only runs were rerun
  after a wrong parameter file (the `Chebyshev` block belongs under `Solver`; `ruttice` returned
  0 on the parse error). To be tabulated into the note.
- **Coarsening structures compared in one implementation** (2026-10-26, design agreed; after the
  24³×48 basis runs; branch to be made, e.g. `exp/coarsening-comparison`). Four MG variants, GCR
  outer, one right-hand side: (a) whole lattice, F = D(1)†D(m), product Galerkin P†FP (33 points,
  Boyle–Oare); (b) whole lattice, A′, product Galerkin (33 points: Boyle's scheme on the operator of
  Kanamori, Chen and Matsufuru); (c) whole lattice, A′, the two factors apart (9 points each,
  BCHW-like with C); (d) even-odd Ã, factors apart (the note). (a)↔(b) operator, (b)↔(c) product
  against factors, (c)↔(d) even-odd. Reuse: `PvPreconditioned`, `MdwfAt`, `Adjoint`, `Product`,
  `Multigrid`/`mdwf_lexical.rs` (its `MdwfCoarse::Galerkin` cuts P†AP to 8 neighbors; (a)(b) need
  the exact 33 points), 5D folded bases, Chebyshev, levels, dense LU. New: a 2-hop coarse operator
  (`coarse_op.rs`) and its probing (colors ≥ 5 apart), `MdwfCoarse::ProductGalerkin`, the whole-lattice
  factorized correction and its lifts (to derive), a shift in the Chebyshev smoother (Boyle's m_adj),
  device kernels (2-hop coarse pass, probing, a whole-lattice MDWF MG backend), parameter keys.
  External checks: F and A′ against Bridge++ `afopr_Domainwall(_PVprec)` on 4³×8; the 2-hop P†FP
  against a dense product on a small lattice; solutions against CGNE; iterations against the
  prototype's product Galerkin (12⁴ 20, 16⁴ 38, conditions to check). Risks: 2-hop aliasing needs
  coarse extents ≥ 5 (12⁴ with 4⁴ blocks gives 3⁴); the 33-point coarse solve at 24³×48
  (~1.7e5 dims, no dense inverse); fairness (Boyle's Grid tuning is known only from slides).
  Phases (revised 2026-10-27, deferred): write and check on the CPU at 12⁴/16⁴ (2⁴ blocks for
  coarse extents ≥ 5); compare on the GPU at 16⁴/20⁴, where all four fit (estimated, not measured:
  ~6 GB at 16⁴), porting only the 2-hop coarse kernel; 24³×48 only if asked (whole-lattice (a)–(c)
  estimated 60–80 GB host, beyond the GPU). State results as a comparison at fixed volume.
- **Coarse deflation with the present basis** (2026-10-26). The only test of deflating the coarse
  factors (Lanczos, 32 Ritz pairs; H⁻¹ subspace iteration) used the basis {s, Ds}, which the
  basis-lift runs show to be a poorer coarse space (2.5× the iterations of {s, t̂} on 12⁴). Its
  failure and the reading "the coarse low spectrum is too dense" may come from that basis. The
  note now says only what was measured with {s, Ds}. To do: the same test with {s, t̂} (needs a
  coarse eigensolver in src; the old one was in the prototype only).
- **The cost of the Pauli–Villars factor** (2026-10-26). D_PV = D(m=1) has no low modes, yet it
  gets the same P and may get the levels below. Not measured: the time of the Pauli–Villars
  coarse solve against the quark one per cycle, and the outer iterations and time when it is
  solved more cheaply (fewer MINRES steps, no levels below, or a cheaper approximation).

## Optimization after the Tikhonov merge (2026-10-30)

- Optional: precondition the Tikhonov CG of the Pauli-Villars factor. (A†A+τ) is Hermitian positive
  definite, so the additive levels (`|B_ℓ|⁻¹ + Q M Q†`) apply without the c=0 restriction. Upper bound of
  the gain on 24³×48 conf 2: all coarse work is 22% (S) / 6% (B) of the solve (multiconf/tikhonov logs).
- **Tikhonov merged into main (2026-11-01, `fix/tikhonov-merge-prep`).** Done: the yaml default of
  `Coarse_Solver_PV` is CG with `tikhonov_epsilon 1e-3`; the CPU cycle has the regularized solve;
  `Cg::inner`; `levels_for_pauli_villars` and `Normal_left` refuse CG when read; `PvEoParams::default()`
  regularized too (e55771c); `FactorSolve` in place of `CoarseKrylov::Cg` and the ε fields, adjoints given
  to `Correction::new` (61f05b0). MINRES, `|H_xx|⁻¹` and the Pauli-Villars levels stay (user, 2026-11-01); `RUTTICE_BASIS_LIFTS` stays on `exp/basis-lifts-tikhonov` (not merged).
  Review: multiconf/ARCH_REVIEW_20261101.md on the GPU.

- **Adjoint coarse kernel for the regularized Pauli-Villars solve: done (2026-11-01, 0bced8a).**
  `coarse_adjoint_apply_kernel` applies A† from A's blocks on one GPU (`RUTTICE_COARSE_ADJOINT=copy`
  keeps the copy, as several processes do); 24³×48 conf 1 S: device peak of the run 21.06 → 20.11 GB. Left: the
  CPU path still stores a copy (`CoarseOp::mult_adjoint` could replace it); the MG note's memory
  numbers (20.3–21.1 GB) are from before the kernel.

## Device robustness

- **The 24³×48 setup on the GPU was about 30% slower than in the mass scan** (505–511 s at
  cbe655b against 389–393 s at 6c7ff42, setup S and B; the solve is unchanged within an
  iteration). Not the code: the runs at cbe655b were those with `RUTTICE_CHECKSUM=1`
  (29 checksums), and the checksums are taken inside the timed setup (item 16). Measured on the
  GPU on 2026-10-20: cbe655b without the variable 391 s, a fresh build of 6c7ff42 395 s; with it
  7376a0f, 0c13b18, 192657f, 1371927 and cbe655b all 509–512 s (+118 s, all in the two
  bootstrap rounds). The barrier of 0c13b18 costs nothing measurable (2592 blocks of dim 64:
  12 s either way on the RTX 3080). The run-to-run differences are gone: two runs at cbe655b
  gave the same checksums (`cuda_bridge/HISTORY.md`).
- **Running out of device memory panics inside the library** (readable since 2026-11-09).
  `Vector` has no `Result`, so `zeros_like`, `zeros_with` and `select` of the device fields
  panic (`must`) when the device refuses. The message says how much was asked for, held and
  available, and which parameters need less; `command_line` prints it as an error and exits
  with 1 (several processes: aborts them all). A solver that narrows its vectors (`Narrowed::narrow`) holds the
  old set and at most three quarters of it at once. Making `Vector` fallible would touch every
  solver; not planned. (`Subspace::rotate` of more than 32 vectors used to make n full copies
  one after the other; since 2026-10-19 it needs one more set only.)

## What is left for multi-GPU runs (2026-12-23)

- **Not run yet.** Multiple real GPUs, multiple nodes and weak scaling.
- **Copies.** CUDA-aware MPI copies each face twice more on the device, into buffers the library
  can register. The path through the host copies it once more on the host.
- **Kernels of a coarse application.** One GPU needs 1. A cut in one direction makes it 6, and cuts in
  four directions 18, since each face has a gather and a place. One gather and one place for all faces would
  make it 4.
- **Waits of the coarse solve.** The HMC of `examples/hmc_domainwall_mg.yaml` on two processes makes
  79359 exchanges and 65478 sums in 427 iterations. NCCL takes the host out of the exchanges, not
  out of the sums.
- **Sums.** `MpiComm::sum` gathers the terms of every process, so its data grows with their number.
  That is small up to tens of GPUs and has to be looked at for thousands.
- **The last level.** Its LU factorization still needs the matrix of the whole level on every GPU
  during the setup, which grows with the square of the number of GPUs at a fixed local lattice. With
  one site per GPU and 48 components, 64 GPUs need 0.14 GiB and 512 GPUs 9 GiB. Beyond that the last
  level needs a factorization over the GPUs or an iterative solver.

## Hop kernel (from the review of 2026-12-17)

- **Single-precision hops read the neighbor terms they drop.** The single-precision branch of
  `hops()` (`hops.cuh`) loads both spinors and both links of a direction before it tests the
  mask of neighbor terms. SAP masks the terms that leave a block at run time, so on 4⁴ blocks
  about a quarter of the loads go unused (estimate). Loading under the test may also lose the
  overlap of the four loads; measure the SAP time both ways before changing it.
- **The kernels index a vector with an int** (`field_layout.cuh`), so one vector holds at most 2^31
  reals: 8.9e7 five-dimensional sites, e.g. less than 48³×96 at Ls 12 on the whole lattice.
  `DeviceSpinor::new` refuses a larger field. Indexing with `size_t` lifts it at the cost of
  registers; measure `hop_gemm_kernel` (168 in double) before changing it.

## Bugs

- (Fixed 2026-11-13 on exp/small-fixes, CHANGELOG.) The Γ-method gave an error of 0 and a
  negative τ_int on short series, silently (the flow of 24⁴ 602/702, N = 2). `gamma_method` now
  returns `GammaFailure::Pathological` with the mean when C_F(W) ≤ 0 after the bias correction,
  as UWerr; the flow prints that the measurements are too few. Checked against pyerrors 2.17.0
  (errors to 9 digits on long AR(1) series). Open: pyerrors takes τ_int ≥ ½ always, Wolff and
  we do not, so on 10 anti-correlated measurements we give τ_int 0.32 and an error 0.72 times
  pyerrors'. Whether to floor τ_int at ½ (never an error below that of independent
  measurements) is undecided.
- (Fixed 2026-12-23, CHANGELOG.) `bootstrap_minimum_gain` was ignored silently with
  `bootstrap_number_of_rounds : N` for N ≤ 2. The two together are now refused.
- (Fixed 2026-12-23, CHANGELOG.) `Through_D` was accepted where B5 = b − cY is singular at m > 0
  (odd L_s, (b/c)^L_s = m) and for |c| > |b|, where its condition number is 199 at b/c = 0.5,
  L_s 16, m 0.01, against 2 at b/c = 3.
- (Open, from the review of ac8a6bb, 2026-11-18.) The HMC unit tests in `src/hmc/mod.rs` run only
  Through_D, so Γ5 M Γ5 has no unit test there; `b5_of` builds B5 again for every solve.

- (Open, 2026-12-23.) A `[WARN]` of one process other than 0 (`notice::warn_here`, the fallback to
  Gram-Schmidt) is printed but not in the count of the last line of the log. Sum the counts of the
  processes before that line.
- (Open, 2026-12-23.) The launchers of `bridge_cuda` do not refuse a vector of more than 2^31 - 1
  reals; RutticeQCD does (`DeviceSpinor::new`). The README of `cuda_bridge` says so. A test in
  `check_hop` would refuse it for other callers. `fifth_gemm` also numbers its threads with 32 bits,
  which end at 8.9e7 sites times vectors (69 GB for one single-precision field at Ls 8).

## Known, not understood

- **The filter is weak** (2026-10-23, 24⁴ m 0.001, 20 test vectors). Its degree is
  1.5 √(hi/lo) between 40 and 1000, lo = hi/1000 in the first round and the largest Ritz value
  of the block after it. After the first round (degree 48) that Ritz value is still 0.34 hi, so
  the second round has degree 40 and damps only the top two thirds of the spectrum: the filter
  hardly separates the low modes, and the bootstrap does the work. To try: keep lo at hi/1000 (or
  at the m-th Ritz value of a larger block) in the later rounds, more rounds; then whether 16
  test vectors converge on 24⁴ (P 25% smaller) and the bootstrap can be shorter. With one round
  instead of two, HMC there did not finish (1500 s).
- **Where α acts on Ã_L^(α)** (2026-10-23). In the mass scan on 24³×48 α 0.6 saves the multigrid
  2–3 iterations at every mass in setup B, but in S only at heavy masses (none from m 0.01 down;
  HMC on 24⁴ at m 0.001: 362 against 356), while CG gains about 20%. The note reads it as α
  improving only what the smoother sees (the coarse grid takes the low modes). Measured on 12⁴
  (2026-10-26, `docs/alpha_study/`, kept out of the MG note): α 0.6 lowers |I − Ã_L S| by 13%
  at m 0.1, and the cycle treats the low modes of Ã_L^(α) worse (most in S); the two effects not
  separated in a solve. Future work: P and the coarse operators from D^(α) (now from the plain D,
  one setup for every α; the device coarse operator asserts α = 1).

- **The dual cycle on 12⁴** (superseded 2026-10-22 by Γ5 M Γ5 below; the dual cycle is gone
  from HMC) (`examples/correction_exactness`, CPU, 2026-10-21): setup S,
  m 0.001, GCR(2) on Ã_R with M converges in 23 iterations, on Ã_R† with the dual cycle not
  in 1000. The HMC multigrid (`src/hmc/dwf_multigrid.rs`) used this dual cycle for the
  normal equations; its comment reports 17 (S) and 57 (B) iterations on 16⁴. To check: the
  dual on 16⁴ with the example, and a basis for D† (low modes of Ã_R Ã_R†, or closed under Γ5).
  Later (2026-10-22, a lost uncommitted fix of the example: the bootstrap with the run's
  smoother, MINRES on the Pauli-Villars factor): primal 12 (S) and 15 (B), dual on the same P
  27 (B, GCR(2); 23 GCR(8)), S stalls near 1e-3 also with MINRES or double coarse solves;
  u_j = Ã y_j as the basis is worse.
- **Why Γ5 does not give D† for Möbius (found 2026-10-22).** D = D+ − D- Y with
  D+ = 1 + b W, D- = c W − 1 (Brower-Neff-Orginos) standing *left* of the fifth-dimension hop
  Y. With Γ5 = γ5 R5 (`mult_gamma5`): Γ5 D Γ5 = D+† − D-† Y†, but D† = D+† − Y† D-†; W has γ_μ, which do not
  commute with the P± in Y, so the two differ unless c = 0. The exact relation is
  **D- Γ5 D† = D Γ5 D-†**, i.e. D† = Γ5 D-⁻¹ D Γ5 D-†, and a near-null vector v of D gives
  the near-null vector (D-†)⁻¹ Γ5 v of D†. Checked on the 12⁴ v2 configuration, stout 0.1×3,
  M5 1.0 (`examples/mobius_gamma5_check`): |Γ5DΓ5 b − D†b|/|D†b| =
  0.147 (b 1.5, c 0.5), 0.22 (b 2, c 1), 0 (Shamir); the relation holds to 3e-16.
  **D- cannot be inverted in practice:** D- = c (W − 1/c) is c times the Wilson operator at mass
  −M5 − 1/c (−3 in S, −3.8 in B), deep among the doublers; its spectrum surrounds the origin.
  On the GPU (12⁴, `examples/dminus_cost`), D- and D-† by GCR(8) stall at
  |r|² 0.74 (S) and 0.96 (B) after 20000 iterations, BiCGStab diverges. So the exact map of
  the basis, or solving D† through D, costs more than the solve itself. On smooth modes D- is
  about −(1 + c M5) (a number), so Γ5 v is close to a dual near-null vector up to its high
  modes: a possible reason why the dual on P converges in B but slowly, and stalls with stout
  links (not checked). For the note.
- **Solved (2026-10-22): D† by Γ5 M Γ5.** D† Γ5 D⁻¹ Γ5 = Γ5 (1 − c [Y, W] D⁻¹) Γ5, so the
  cycle of D between two Γ5 preconditions D†; on the even sites C_e† Γ5 M Γ5 for K† (MG note,
  "Solving with D†"; `fermion::adjoint_by_gamma5`, `examples/dagger_precond`). 2–3 iterations
  more than the solve with D, in S and B, on random and HMC-like right-hand sides; HMC uses it
  with GCR(2). Open: the 12⁴ S configuration with Q = +1 at m 0.001 needs GCR(8) on the
  residual of a sweep (topological mode?); a bound on ‖N²‖. The CPU path of HMC with it has
  not been run (the test machine's CPU is shared). The items below record what was tried before.
- **A P for D† from the test vectors of D** (2026-10-22, GPU, `examples/dual_basis`;
  m 0.001, 32 vectors, blocks 4⁴, GCR(8) to 1e-12). The Galerkin P†ÃP needs both sides: for Ã† the left near-null vectors are y (those of D), the right ones close
  to Γ5 y. span(Γ5 y) is almost orthogonal to span(y) (0.001 of its norm in it). Iterations
  (Ã with P(y): 7 S, 9 B on 12⁴; 7, 9 on 16⁴; 9, 13 on 24⁴):

  | P of Ã† | S 12⁴ | B 12⁴ | S 16⁴ | B 16⁴ | S 24⁴ | B 24⁴ |
  |---|---|---|---|---|---|---|
  | P(y), shared | stall (1e-6) | 14 | 10 | 12 | 21 | 20 |
  | P(Γ5 y) | 14 | 50 | 15 | 60 | | |
  | P(y and Γ5 y), 64 vectors | 10 | 9 | 8 | 9 | out of memory | out of memory |

  Half of y and half of Γ5 y (32) fails; a full setup of its own for Ã† stalls in S 12⁴ too
  (only the right side). The 64 vectors cost 2–4× a solve of the shared P (four times the
  coarse operators), so they were an option (`MultiGrid_HMC.dual_with_gamma5`, removed with the
  dual cycle), not the default. Not tried: Petrov-Galerkin with P† as restriction and Γ5 P as prolongation (no
  more memory than the shared P). The first lexical MDWF multigrid (6830b9c) had a Petrov-
  Galerkin restriction, but no coarse operator helped there (random test vectors), so it says
  nothing about this one.
- **Device memory of HMC with the multigrid** (2026-10-22, 24⁴, stout, m 0.01, 16 test vectors,
  `fine_precision : single`, GCR(8)). Measured with the allocation counter (`device_memory`):
  links, smeared levels, operators in f64 and f32, pseudofermion 3.5 GB; the test vectors
  (f32) 2.2 GB, on the host between the solves since 19b8af9; P (f16, folded on the fifth
  dimension) 4.1 GB; the coarse parts of Ã and Ã† 0.4 GB; the fields of the sweeps on D†D
  (`two_solves_half`, f64) 3.3 GB; GCR(8), 19 vectors on the even sites in f64, 4.8 GB; the
  work fields of one cycle about 1.5 GB (the cycles of Ã and Ã† made in turn since 19b8af9).
  Solves 19.5 GB, peak 21.3 GB (the filter of the setup 12.3 GB). Per volume twice a propagator
  run: two systems (D and D†), GCR(8) against GCR(2), the sweeps on D†D, the fields of HMC.
  **2026-10-23** (m 0.001, 20 test vectors, levels below, GCR(2), Γ5 M Γ5 for D†, after the
  savings of 2d07414): HMC 3.3 GB, the multigrid kept between the solves 6.6 GB (P 4.75 GB),
  the sweeps 2.6 GB, the solve with D† on top 6.4 GB (GCR 1.7, the two Schur factors' work,
  the preconditioner, the cycle); peak 19.1 GB live, 20.1 GB with the pool. Left to save:
  one set of work fields for K, X_PV and the K of the residual (about 1.5 GB), the whole-
  lattice fields of the sweeps (about 1 GB).
  Since then the solves with D† use Γ5 M Γ5 and GCR(2) (no cycle or coarse operator of Ã†):
  20.5 GB on 24⁴ (nvidia-smi). Left: the sweep fields in f64. 24³×48 needs about twice all of
  it: not on the GPU.
- **The example's GCR(2) does not converge in setup B on 12⁴**, with either cycle, even with
  B's smoother (`--steps 12 --ratio 30`), where the solver of the note needs 15 (Ã_R, Table
  gcrk). Its differences from the solver: both coarse factors by BiCGStab (the note's B with
  BiCGStab on the Pauli-Villars factor: 19, on Ã_L), the cycle in double precision, no levels
  below, Ã_R, `PvEoParams::default()` otherwise.

- With the multigrid, BiCGStab on the exact adjoint for the Pauli-Villars coarse factor is far
  worse than MINRES on `H_c`, also for `c = 0` (373 against 14 outer iterations, stout 12⁴).
- The Bridge++ `alt_eo` references for the domain-wall even-odd Pauli-Villars ratio differ from
  Ruttice by 7e-6 and 1e-5, because Bridge++ reorders the noise of the pseudofermion. The
  distribution is the same (`tests/hmc.rs`).

## HMC multigrid after the rebuild fix (2026-11-07)

Found while bisecting a +29% in the iterations of the 16⁴ HMC (therm16/t_mg_m0.001.yaml, m 0.001,
α 0.6) to beeeb18: the cause was the rebuild of the cache, which made P of the kept test vectors
for links that had moved away (5-9× the iterations after it), not the Tikhonov default; a rebuild
now runs the bootstrap first and the cache is the default (`rebuild_iteration_growth` 1.5, 0 for
none). Logs: ruttice_20261016/therm16/regcheck_20261106/REPORT.md. Left:

- **`number_of_kept_directions` of HMC defaults to 32** (`hmc_params.rs`, `kept()`), while the files
  use 2 (24³×48 fits only with 2). Decide the default.
- **Without the cache** (`rebuild_iteration_growth : 0`) every solve still makes P of the kept
  vectors for the links of now, the bad rebuild; with a bootstrap for every solve it converges
  but the setup takes 784 of 1031 s (16⁴). Decide what this mode is for, or drop it.
- **The stall of the second sweep's D solve on quenched 24⁴** (hmc2424, m 0.001): GCR(2), GCR(3),
  GCR(4), FGMRES(2) stall, GCR(8), GCR(16), FGMRES(3) converge. Measured 2026-11-09 on conf v2,
  setup S, outside HMC (`RUTTICE_DAGGER_TEST` in exp/dagger-2448, uncommitted; logs
  multiconf/daggerD1_20261109):
  - The stall reproduces outside HMC: random b and r = b − D†D x0 converge in 7-15 iterations;
    only D x1 = w1 with w1 = D⁻† r stalls (GCR(2) 0.83 after 1000), with or without restarts.
  - Not the cause (stall unchanged): coarse D solve to 1e-8, coarse double, Pauli-Villars ε
    1e-5 or its solve to 1e-8. 16 Chebyshev steps converge that solve but only delay the stall
    in HMC (9394 iterations, stalled at outer 5e-14 instead of 1e-10).
  - At the stalled residual s, cos(s, ÃM s) ≈ 1e-4 and |ÃM s|/|s| ≈ 6-10, while the Ritz values
    of ÃM lie in 0.6-1.7: ÃM is strongly non-normal there, its field of values reaches 0.
  - Sweep by sweep: w = D e (e the error of the sweep before); its |D† w|²/|w|² is 1.7 where
    GCR(2) stalls against 12 where the other settings go on (40 for a random vector). A stalled
    δ applied anyway raises the outer residual 64× (2.75e-10 → 1.75e-8), and every later sweep
    stalls: HMC applies it too.
  - The lowest singular modes of Ã, by Lanczos on Ã†Ã with a Chebyshev polynomial (lo 1e-3,
    degree 300, residuals ~1e-10; the earlier Lanczos without it had not converged and gave
    wrong σ and wrong negative results), conf v2: σ = 2.3, 2.6, 3.1, 4.8, 7.5, 11 × 10⁻⁴, a
    cluster of four below 5e-4. ÃM gains 10-12 on the lowest three, 6 on
    the fourth, 3 above; |<u_i, v_i>| 0.96-0.82 for the four, |<u, Γ5 v>| ≤ 0.07.
  - Cause on conf v2 (verified): solving the four lowest exactly, or adding v0..v3 to the coarse
    space (M' = Q + M(1 − ÃQ), Q = Z(Z†ÃZ)⁻¹Z†), makes GCR(2) converge (14 and 13 its); one or
    two modes, u0..u3, or four random vectors do not (solving them exactly removes their
    components from the right-hand side; only H8 changes the operator). M amplifies a cluster of
    near-zero modes, and the right-hand side D⁻†(·) of the second solve lies on them. Conf 000602 (converged): σ = 2.8, 3.4, 4.2, 6.4, 7.7, 10 × 10⁻⁴, ÃM gains 19 and 16 on the lowest two; solving the lowest one exactly, or
    adding v0 alone to the coarse space, makes GCR(2) converge (15, 14 its); u0..u3 and random
    vectors do not. The modes needed are those with a large gain and weight in the right-hand
    side (one on 000602, four on v2), not |Q| of them (its "second sweep" there starts from the stalled first sweep). Not
    measured: how much of these modes P holds; |J† P P† J v|²/|v|² (H6, H9 "holds", 32-41% for
    every mode alike) is a block of the projector, not a projection (review 2026-11-10); the
    projection of the lift of v is the right measure. The gains times σ are about constant
    (2.5-6 × 10⁻³ on both configurations): a fixed error of M amplified by 1/σ fits as well. P
    is kept in half precision by default (`basis_precision`), not ablated yet: P1 queued. The
    setup's filter ends at Ritz values 1.4e-2..2.8e-2 of Ã†Ã, against λ0 = 5.5e-8; H9 (after the
    bootstrap; local coherence) pending. Whether the near-zero modes are topological (count =
    |Q|, σ ∝ m): T1 queued (multiconf/topo_T1_20261110).
  - Four configurations (v2, 000502, 000602, 000702; GCR(2)): the second sweep stalls on all
    four; on 000602 and 000702 the first already does (rhs D⁻† b with b random, 2000 its; also
    in the 11-05 logs, daggerA/A24_S__*); cos(s, ÃM s) ~1e-4 at every stall. GCR(8) converges on
    all four (000702 second sweep: 361 its). The per-mode numbers there were taken with
    unconverged Lanczos vectors and are not reliable.
  - Fixes: on the Krylov side FGMRES(3) (works now), stall detection (|r|² down < 2× in 100
    iterations: 0 false alarms in 355 converging solves, therm16/fgmres_hmc_20261109) and not
    applying a stalled δ; on the MG side the near-zero modes deflated or added to the coarse
    space (cures conf v2, above). Where to write it (MG note or the HMC walkthrough): to discuss
    with Kanamori (2026-11-29); for now the HMC walkthrough only.
- **ΔH = +1.29e4 on that 24⁴ file with GCR(8)** (rejected; the same with main), a one-step
  trajectory of length 0.01 from a quenched configuration: not looked into.
- **Which Krylov solver and size cannot be known before the run.** 16⁴ dynamical needs only
  GCR(2); quenched 24⁴ stalls with GCR(2), GCR(4) and FGMRES(2) (the same memory as GCR(2), 2m + 3
  vectors) and converges with FGMRES(3) (38/23/20 iterations, 148 s), FGMRES(5) (15, 138 s) and
  GCR(8) (18-20, 143 s). FGMRES is a choice of HMC since 2026-11-09 (`solver_type : FGMRES`);
  at the same memory FGMRES(3) takes 305 iterations (148 s, as the experiment) and GCR(3) 9506
  (2498 s), FGMRES(2) 9454 (2395 s): the last two stall once at |r|²/|b|² 1.0e-10 and 3.7e-11,
  just above the inner tolerance 1e-10, after the 1000 iterations, and converge after one
  bootstrap (therm16/fgmres_hmc_20261109). Proposal: the largest Krylov space that fits (`device_room`, the k rule),
  stagnation detected (e.g. |r|² down by less than 10× in 50 iterations, thresholds to be fitted
  to real histories) and then a larger space or an early end handed to the retries. Needs: the
  propagator comparison (therm16/regcheck_20261106/propfg).
- **The stall retries are two bootstraps in a row** since a rebuild bootstraps first (before:
  P of the kept vectors, then a bootstrap). Decide whether one retry before CG is enough. The
  baseline of the cache after a retry is the retry's count, which may be low; not checked.
- **`DwfMultigridSetup::new` keeps `rebuild_growth` 0** (the library default) while parameter
  files default to 1.5; `examples/studies/hmc_solve_cost.rs` and the unit tests in `src/hmc/mod.rs`
  measure the no-cache mode only (the field is `pub(crate)`).
- **`dagger_solve : Through_D` (D† through D, MG note Sec. IV.D) on quenched 24⁴ with GCR(8)**: the
  forward solve of the second sweep plateaus at |r|²/|b|² ≈ 7e-9 (inner tolerance 1e-10) where
  the default route converges in 18-20; GCR(16) converges in both (258 against 256 iterations).
  Decide which route stays once this is understood (both are kept, the default is `Through_D`).
- **Both D† routes stay** (`MultiGrid_HMC.dagger_solve`, default `Through_D`): the solve through D needs b and c
  independent of s (Γ5 B5† Γ5 = B − YC ≠ B5 for diagonal B, C), while Γ5 M Γ5 and the exact D₋
  relation of BNO also hold for reflection-symmetric b_s, c_s. When s-dependent coefficients are
  added to `MdwfParams`, `MdwfBackend::b5_of` must refuse them instead of computing a wrong B5.

## Beyond SU(3) (evaluated 2026-11-09, not started)

- **Colors as a parameter.** `NColor = 3` (`src/kernel/mod.rs`) and `NColor = 3`
  (`cuda_bridge/include/base/constant.h`) become a const generic N, one monomorphized copy per N
  (Grid fixes Nc at configure time, `Grid/qcd/QCD.h`: one build per Nc). Code valid for any N
  (hopping, `exp_update` by Taylor series) needs only the constant. SU(3)-only code picks its
  version by `if N == 3` (no specialization in stable Rust; `if constexpr` on the device):
  `reunitarize` (third row by a cross product), `random_su3`, and the stout `exp` and `lambda`
  (Morningstar–Peardon, 3 × 3 only). The stout force for general N is the largest part; quenched
  SU(N) without smearing is the cheap first step.
- **Heat bath and overrelaxation** for quenched configurations: none (overrelaxation exists only in
  gauge fixing). Natural to add with SU(N), by Cabibbo–Marinari SU(2) subgroups.
- **Dimension**: `NDim = 4` (`src/lattice/mod.rs`); also fixes the γ matrices and the fifth
  dimension of domain-wall fermions. Only when a project needs it.
- **Python**: a separate crate on the public API (pyo3), as GPT is on Grid; not in ruttice.
- **Quantum simulation** (Hamiltonian lattice gauge theory, tensor networks): a separate project;
  at most a shared SU(N) algebra crate.
