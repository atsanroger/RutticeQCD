# Changelog

## Unreleased

- `MultiGrid.basis : Split` coarsens the domain-wall operator D itself, with P_q of the lifts s. It
  coarsened D_B = D B5⁻¹ with P_q of B5 s before. With separate bases the two take the same number of
  iterations within 2 in setup B (24⁴ at Ls 16, 24³×48 at Ls 8, mass 0.001), so D_B is removed.
  Iteration counts with the split basis change slightly.

## 0.11.2 (2026-12-28)

HMC of domain-wall fermions with the multigrid is faster than with CG. On 24³×48 at mass 0.001, Ls 8,
with an intermediate mass of 0.05 and 20 steps, a trajectory took 1011 s instead of 1804 s with CG, and
the light action 754 s of it instead of 1556 s. These are means of two trajectories. HMC at larger Ls is not
measured yet.


- The bootstrap of the domain-wall multigrid ends when its cycle solves the lowest Ritz vector to
  `Setup.bootstrap_convergence_criterion_squared` (0.03), or when two rounds in a row gain less than 1.5.
  The key `Setup.bootstrap_minimum_gain` is gone and refused. A small gain also came from a cycle still
  too weak, and the setup ended too early. In HMC on 24³×48 at mass 0.001 the first solve then stalled.
  Setups may do more or fewer rounds than before, so iteration counts change.
- HMC: the multigrid is updated when the GCR iterations have grown to `rebuild_iteration_growth` times the
  fewest since the last update, no longer times those of the first solve after it. With
  `number_of_initial_guess` that first solve can have no earlier solutions, and the update came too late.
- HMC: the solutions kept for `number_of_initial_guess` wait on the host, so that they fit beside the
  multigrid on the device.
- HMC with the domain-wall multigrid needs less device memory. Work fields are given back while another
  solve or the cycle runs, the pseudofermion waits on the host during a multigrid solve, and the force of a
  Ratio action holds the fields of one term at a time. The coarse operators are given back after the energy
  solve, since the next trajectory makes them anew. The forces kept for the other levels of the integrator
  wait on the host during a multigrid solve. A solution kept for the initial guess goes there without a second
  copy on the device. 24³×48 with 32 test vectors fits in 24 GB.
- HMC: where a multigrid that was just made does not converge and CG finishes the solve, the next solve improves
  the test vectors again. Before, it reused the failed coarse operators.
- HMC with the domain-wall multigrid: `maximum_number_of_iteration` no longer bounds the CG of the heat bath,
  which solves with the denominator of a Ratio action. A bound of a few hundred suits the multigrid but
  restarted that CG too early, and it failed with a denominator of small mass (0.005 on 24⁴).
- The version in the log says when the program was compiled from changes not committed, with a hash of them.
- GPU: the key `su3_recon` (`auto`, `12`, `18`; in `Gauge`, or in `HMC` for HMC) says how the operators
  keep the links. `12` keeps two rows and rebuilds the third where a link is read, `18` keeps whole links.
  `auto`, the default, is `12` when every link is in SU(3) to 1e-10. This is what links from the host did
  before. The smeared links of HMC were kept whole and now follow the same rule, so the results of such
  runs change by rounding. `12` refuses links outside SU(3), and all processes make the same choice.
  The CPU keeps whole links and refuses `12`.
- `Main.flop_scheme` (`quda` or `bridge`) picks the formulas that count the fifth dimension of
  domain-wall fermions. The default is QUDA's. Its Flop and GFlop/s differ from those of older logs
  for the same speed and must not be compared with them. Use `bridge` to compare with Bridge++.
- The example `roofline` times the kernels of the domain-wall solvers and compares each with the
  memory bandwidth it measures.
- `bridge_cuda_coarse_apply_*` reads the matrices once for eight vectors, 4.3 times as fast on eight
  vectors with 64 components a site in single precision. The setup of the multigrid on 24³×48 with 32
  test vectors takes 182 s instead of 194 s. The results are the same bit for bit.
- `MultiGrid.coarse_precision : half` keeps the matrices of the coarse operators of domain-wall fermions
  in half precision on the device, with the coarse solves in single precision. On 24³×48 at Ls 8 and
  mass 0.001 the setup takes 165 s instead of 176 s and a solve 7.0 s instead of 8.0 s, with the same 18
  outer iterations. The default stays `single`.
- `bridge_cuda_fold_restrict_f32` multiplies by P in half precision on the tensor cores, 1.4 times as
  fast on eight vectors for P of 32 test vectors at Ls 8. The coarse vector differs from the older one in
  the last bits, so iteration counts may differ.
- The restriction of a four-dimensional field by P in half precision gave wrong numbers. Nothing used
  it, since the Wilson and clover multigrid keeps P in single precision.
- `bridge_cuda_hop_aggregate_faces*` no longer spills registers when compiled for sm_100 (up to
  616 bytes before). The results are the same bit for bit.
- HMC with the domain-wall multigrid: GCR takes its first step in full, x = M b, where one cycle M gives
  |A M b|² > 2 |b|², a source near the lowest modes. The energy solves to 1e-24 stalled there in three of
  five trajectories on 24⁴ at mass 0.001. A test trajectory that stalled no longer does. A round of the two
  solves that does not lower the residual is taken back and the test vectors are improved at once, where
  up to ten rounds were done before.
- HMC gives back the forces and the momenta before the energies at the end of a trajectory, three fields of
  links less at the peak of the device memory. On 24³×48 at Ls 8 with 24 test vectors that solve ran out
  of 24 GB before.
- HMC with the domain-wall multigrid: GCR ends where it stalls (|r|²/|b|² falls by less than 10 over 10
  steps) instead of at `maximum_number_of_iteration`, so a multigrid that fails reaches its bootstraps in
  seconds. The messages name the trajectory, the action and the solve.
- `MultiGrid_HMC.if_failure` (`CG` or `Stop`) says what happens where the multigrid still fails after
  its bootstraps. `CG`, the default, finishes the solve as before. `Stop` ends the run.
- HMC with the domain-wall multigrid: without `MultiGrid_HMC.convergence_criterion_squared_inner` the
  solves with D† and D stop a hundred times below what `Solver.convergence_criterion_squared` still
  needs, instead of at 1e-10. One round then usually suffices. The repeated solves that 1e-10 needed
  could stall at small masses (24³×48, mass 0.001).
- HMC: the section `ResidualMass` measures the residual mass of the domain-wall fermions after every
  `measurement_interval` trajectories, with one solve on Z2 noise, and adds it to the data file.
- HMC: the domain-wall multigrid serves a Ratio action with a `Fopr_denominator` of another mass
  (Hasenbusch), on all sites and even-odd.
- The difference of the even-odd domain-wall HMC from Bridge++ is explained. Bridge++ reorders the
  noise of the pseudofermion, which leaves the distribution as it is.
- `Main.verbose_level` works in HMC. `Detailed` prints every force and every solve of the domain-wall
  multigrid, `Paranoiac` also the steps of GCR. Messages about a multigrid that does not converge
  appear after the force at work instead of after the trajectory, and say when the source of a stalled
  solve is near the lowest modes.
- A link with a NaN no longer passes as a link in SU(3).
- `bridge_cuda` has `bridge_cuda_links_su3_check`, which finds the first link outside SU(3), and
  `bridge_cuda_links_two_rows_f32` and `_f64`, which copy the first two rows of the links.

## 0.11.1 (2026-12-23)

- **Parameter files:** `Setup.bootstrap_number_of_rounds : N` together with
  `Setup.bootstrap_minimum_gain` is refused. Before, N was the most rounds, and for N ≤ 2 the gain was
  ignored silently. Remove one of the two keys; `auto` ends the rounds on the gain.
- `examples/multi_gpu_check.py` checks RutticeQCD on several GPUs against one, through each transport,
  and measures weak scaling. `cuda_bridge/tests/example_several_processes.c` shows the hop and stout
  smearing on several processes, and `cuda_bridge/README.md` describes the exchange of the smearing.
- HMC with the domain-wall multigrid: `dagger_solve : Through_D` is refused where B5 = b − cY is
  singular, (−b/c)^L_s = −m, or badly conditioned, |c| > |b|. Without the key such a file now uses
  `Gamma5_cycle`. Before, only b = 0 was looked at. Files with b > c ≥ 0 and 0 ≤ m < 1 are not affected.
- `bridge_cuda_hop_gemm*` and `bridge_cuda_fifth_gemm_tf32_f32` print an error and end the program
  for an Ls they do not take. Before, they did nothing and left the old values in the output. Both
  take Ls up to 32. In double precision `bridge_cuda_hop_gemm*` takes 2-6, 8, 10, 12, 16, 20 and 24.
  RutticeQCD itself uses two kernels for the other values, as before.
  `bridge_cuda_fifth_gemm_f32` and `_f64` do the same above Ls = 64.
- The hops of `bridge_cuda` end the program with an error when the output is the input, or when
  `link_rows` is neither 2 nor 3. The clover term takes its volume from `dims`, as the hops do.
- `cuda_bridge/README.md` lists the mistakes the library cannot detect.
- Several GPUs: the buffers of the faces are shared by the operators, the parities and the numbers of
  vectors, and grow only to the largest exchange. Before, each combination kept its own for the life
  of the operator, and a solve that went on with fewer vectors added a set for each number. By the
  size of the faces, on 24⁴ × 8 sites per GPU in double precision with four directions cut, one set
  is 85 MB per vector. A propagator of 12 columns by CG on 16⁴ × 8, cut in t between two processes,
  has a peak of 4.37 GiB per process (4.51 GiB before). Single GPUs are not affected.
- Several processes: an error of one process alone (a file only its node cannot read) ends the run
  with its message, and every process that ends by itself has the exit code of a failure. Before, the
  other processes waited for ever and nothing was printed.
- Several processes: a run ends with an error if the processes find different input files (parameters,
  configuration, random numbers, rational approximations, test vectors) or have different `RUTTICE_*`
  variables. Before, it went on and could report a wrong result as converged. Files are compared by
  their length and by their first, middle and last 64 KiB.
- Several GPUs: MPI itself tells a process its number on the node, which chooses its GPU. Before, a
  launcher that sets none of the variables Ruttice knew put every process of a node on GPU 0. The log
  warns if processes share a GPU.
- Several GPUs: the processes build the coarse operator with batches of one size. Before, each took
  its own from the memory of its GPU, so GPUs with different memory could disagree on the exchanges.
- The log warns if a launcher started several processes and each of them runs alone, which happens
  with the launcher of another MPI library.
- A process no longer holds a whole configuration file in memory. It reads its own layers of the
  binary format of Bridge++ and of the NERSC format, and the text format a line at a time. Long
  reductions gather in parts, so their buffer no longer grows with the length.
- Several GPUs: each GPU keeps only the rows of the dense inverse of the last multigrid level that
  belong to its sites. Before, each kept and applied the whole matrix. The setup holds one whole
  matrix at a time (three before). If that does not fit, the error says to add a level.
- `bridge_cuda` has `bridge_cuda_dense_inverse_rows`, `bridge_cuda_dense_abs_inverse_rows` and
  `bridge_cuda_dense_apply_rows_*` for some rows of a dense matrix.
- With several processes only process 0 writes the file of the eigenvalues.
- Propagator files with `backend : cuda_bridge` do the stout smearing on the GPU on several processes
  too, as HMC did. Before, they did it on the CPU. The links agree to rounding.
- The `simd` backend computes `axpy` and `aypx` in registers when built with `target-cpu=native`. The
  results are the same bit for bit. On 16⁴ with 2 threads, an iteration of CG for Wilson fermions
  with 4 lanes takes 17.8 ms (29.0 ms before), and one of BiCGStab 22.7 ms (45.5 ms).
- `simd_lanes : 2` is no longer slower than the usual layout. The hop of the domain-wall operator on
  8⁴ × 8 takes 4.4 ms (55 ms before). The compiler had made gather instructions from the loops over
  lanes, which are slow on processors with the microcode against Gather Data Sampling.
- The even-odd hop of the domain-wall operator on the CPU makes the factor (4 − M5)(b − c Y) of its
  input once, not on each of the eight neighbor terms. The results are the same bit for bit. On
  16⁴ × 8 with 2 threads and 4 lanes the hop takes 25.5 ms (46.4 ms before) and Ã 142 ms (187 ms);
  with α = 0.6, Ã takes 147 ms (222 ms). It needs one more field on half the sites per operator.
- C⁻¹ of the domain-wall operator on the CPU works on half spinors: 192 Flop per spinor (984 before).
  Results change by rounding. On 16⁴ × 8 with 2 vectors, 2 threads and 4 lanes, C⁻¹ takes 10.5 ms
  (21.5 ms before) and Ã 231 ms (277 ms).
- The restriction P† of the domain-wall multigrid on the CPU sums in registers. Results change by
  rounding. On 8⁴ × 8 with 2 threads, 24 basis vectors and 4 vectors, it takes 79 ms in double
  precision (130 ms before) and 39.5 ms in single (119 ms). With one spinor per site it is as before.
- The norms and inner products of the solvers on the CPU sum in registers. The terms are added in
  another order, so results change by rounding; runs still repeat bit for bit. On 16⁴ × 8 with 2
  threads in double precision with 4 lanes, a norm takes 3.9 ms (9.8 ms before) and an inner product
  7.1 ms (9.7 ms). Without lanes the norm takes 3.9 ms (9.9 ms) and the inner product is as before.
- The coarse operator of the multigrid on the CPU sums the rows of its blocks in registers. The sums
  are added in another order, so results change by rounding; runs still repeat bit for bit. On
  256 coarse sites of dimension 64 in double precision with 2 threads, one application takes 8.6 ms
  (15.5 ms before), and one on 12 right-hand sides 37.8 ms (159 ms).

## 0.11.0 (2026-12-22)

The main changes, each with its entries below:

- **Ghosts of the domain-wall multigrid**: the split basis (`MultiGrid.basis : Split`) for L_s = 16,
  and bootstrap rounds added where the outer solver stalls.
- **Several processes**: errors at the end of NCCL runs and in the exchange through the host are
  fixed, and the faces may travel by CUDA-aware MPI.
- **Output**: one layout for the logs of all runs, the residual of every solver step, a data file
  for HMC, warnings with their count, `--check` and `--version`.
- **Speed**: faster hops, setup kernels and exchanges on the GPU, with the same results.
- **Readability**: names, structure and comments of the CUDA and Rust code, and a CUDA library that
  C and C++ programs can call.

- `ruttice --check FILE` checks a parameter file without a GPU and without reading the links.
  `ruttice --version` prints the version, the features and the compiler flags.
- `[WARN]` lines in the log mark what a person must look at, and the last line counts them. How the
  faces between processes travel is in the log too, no longer on stderr.
- Every failed run ends its log with a `FAILED` line, also where the GPU had no memory left.
- `Main.verbose_level : Detailed` prints the residual of every step of the outer solver of a
  domain-wall run while it runs, for every solver (it was GCR only, after the solve). With the
  multigrid it adds a line for each coarse solve of the quark and of the Pauli-Villars factor,
  and `Paranoiac` prints every step of those. The steps are the same on the CPU and the device.
- The logs of Wilson, clover, eigensolver and HMC runs have the blocks of the domain-wall log.
  Text for people has no `#`; the files of `Output` keep it on the lines that are not data.
  `verbose_level : Detailed` prints the solver steps of Wilson and clover runs too.
- HMC prints its integrator, steps and actions, a row for each trajectory with its solves, and the
  averages of the plaquette, ΔH and exp(−ΔH). `Output.file` is new for HMC: a line of numbers for
  each trajectory, on the disk as soon as the trajectory is over.
- A solve of HMC that does not converge ends the run with an error that names the action and exit
  code 2, not with a panic.
- The table of an eigensolver run says which eigenvalues are past the threshold and which did not
  converge. `Output.file` has the numbers without these words.
- The log of `ruttice` begins with the version, the build and the hardware, and ends with whether
  every solve converged. The program exits with 2 where a solve did not reach its tolerance, and
  with 1 where the run failed.
- The log of a domain-wall run has a block for each part of the run (`[Main]`, `[Gauge]`,
  `[FermionOperator]`, `[Solver]`, `[MultiGrid]`, `[Source]`, `[Multigrid Setup]`, `[Solve]`,
  `[Performance]`), the same on the CPU and the device. The coarse applications are per right-hand
  side on both. The work is the sum over all processes.
- `cuda_bridge/tests/test_mdwf_dslash.cu` compares the operator with the exact result on unit links
  and fails above 1e-13. The cmake targets of `cuda_bridge` have the names of their sources.
- The counts of real elements have the names of `cuda_bridge/include/base/constant.h` in CUDA and
  Rust alike: `NColorReals` (6), `NColorSpinorReals` (24), `NHalfColorSpinorReals` (12),
  `NLinkMatrixReals` (18), `NCloverReals` (72), with `NSpinHalf` and `NComplex` (2).
- `bridge_cuda_gauge_from_bridge_f32` and `_f64` convert the links of a Bridge++ `AField` on the
  device, in its lexical or even-odd layout, to the layout of the kernels with 2 or 3 rows.
  `cuda_bridge/README.md` has the layouts and the call. `cuda_bridge/tests/example_dslash.c` is a
  caller in plain C, checked against the exact result on unit links.
- New `examples/hmc_domainwall_mg.yaml`: HMC of Möbius domain-wall fermions with every solve by
  the multigrid on the GPU, on the 4³ × 8 configuration of `examples/`.
- Names by the rules of `CLAUDE.md`: the index of the fifth dimension is `s_5th` and that of the
  Dirac spin `spin`, in Rust and CUDA. The CPU stores that bypass the cache are `nontemporal`
  (`Storage::store_nontemporal`, `nontemporal_min_bytes`; were `stream`), and
  `RUTTICE_STREAM_MIN_BYTES` is `RUTTICE_NONTEMPORAL_MIN_BYTES`: a run that sets the old name
  stops and gives the new one. Environment variables are read in `src/env.rs` and `src/diag.rs`
  only.
- The build finds the CUDA toolkit on machines where `CUDA_HOME` is not set: the first of
  `CUDA_HOME`, `CUDA_PATH`, `CUDA_ROOT` that is set (an error without `bin/nvcc` there), else the
  toolkit of the nvcc on `PATH` as nvcc itself reports it (`TOP` of `nvcc --dryrun`), if it has
  the runtime, else `/usr/local/cuda`; it prints the toolkit and where it came from, gives it to
  cmake as `CUDAToolkit_ROOT`, and links the runtime, cuBLAS and cuSOLVER of that toolkit (the
  `math_libs` of the HPC SDK, which keeps them apart; with `CUDA_HOME` at the toolkit of the HPC
  SDK the linker took the system's cuBLAS of another CUDA), with an rpath. A cmake build made with another nvcc is made again
  from nothing (cmake dropped the architectures when it deleted its cache). cmake runs with the
  jobs of cargo (`NUM_JOBS`) in place of an unbounded `-j`. `NCCL_HOME` may hold `lib64` or
  `lib`. The default architectures of cmake are `80;86;90` again: a GPU of 8.9 runs the code of
  8.6.
- `examples/` holds at its top the parameter files, the test configuration and `pion.rs`, with
  `examples/README.md` as the way in; the programs that time kernels are in `examples/bench/`,
  the diagnostics behind the notes in `examples/studies/`, declared in `Cargo.toml` under their
  old names, so `cargo run --example NAME` is unchanged. New `mdwf_pv_eo_mg_small.yaml`: the
  domain-wall multigrid on the GPU on the 4³ × 8 configuration of `examples/`, on one process
  or two (9 GCR iterations on both, 1.5 s). `mdwf_pv_eo_mg.yaml` solves the Pauli–Villars factor
  by the regularized CG of the note (`tikhonov_epsilon : 1.0e-3`, the default) in place of
  MINRES, and so is the run of `mdwf_pv_eo_mg.toml`.
- Names in the Rust code that a reader of lattice QCD would take for something else: the numbers
  of colors, spin components and dimensions are `NColor`, `NSpin` and `NDim`, as in cuda_bridge
  (`NC`, `NS`, `ND` before; `ruttice::NDim` in programs that use the library); Neff's α in
  `Fifth` and the hops of `Mdwf` is `neff_alpha` (was `q`), and the matrix Q in `AfterQ` is `Q`,
  as in the multigrid note; `B5_s` for B5 s, as in the note (was `bs`); in `lifted_vectors` the field that holds
  s and then t̂ is `lift`; the device's hops on several processes take the mass and (b, c) as
  `FifthInHops` and κ apart (were arrays of three and four reals); `Mdwf::combine` takes
  `Combine` (`PLAIN`, `Y_DAGGER`, `GAMMA5`) in place of two booleans. The fields of the
  correction's steps say what each holds. USAGE has a table of the basis of each setup and L_s
  of the multigrid note (setup S takes the shared basis at L_s = 16 too), and the sections of
  the note are cited by their numbers in the built note (Sec. V.E, Appendix E).
- The faces between processes may travel by a CUDA-aware MPI library from device memory
  (`DeviceMpiTransport`, `Comm::device_exchange`): used without NCCL where the library of every
  process answers 1 to `MPIX_Query_cuda_support` (looked up when the program runs, so other
  libraries link too), or with `RUTTICE_EXCHANGE=cuda-mpi` (refused where the library answers 0).
  MPI moves the faces from buffers of the transport allocated by `cudaMalloc`, copied to and
  from on the device while the bulk runs. The order of choice is NCCL, CUDA-aware MPI, the host.
- The coarse operator on several processes computes the sites whose hops read no neighbor copy
  while the copies travel, and the others after them, as the fine hops do: the table of the
  copies splits the sites of each pass (all, even, odd) into an inside and an edge list
  (`PassSites`), the sites of the other parity of an even-odd pass with the inside (they are set
  to zero), and `bridge_cuda_coarse_apply_comm` takes a list of sites (`d_sites`, `n_sites`; an
  empty list launches nothing). Each site is still computed by one block of one kernel, so the
  results are those of one launch bit for bit. The pass without hops does not read the list
  (it runs at its register cap); ptxas reports the same registers and spills for every kernel.
  The test of the coarse lattice on several processes starts the Schur complement from fields
  that hold values, so that a site left out of both lists fails it.
- The split basis of the domain-wall multigrid is chosen in the parameter file,
  `MultiGrid.basis : Split` (default `Shared`), on the CPU and the device, in propagator runs and
  HMC; `RUTTICE_DSYM` and `RUTTICE_SPLIT`, which chose it before, stop a run with the key to
  give. The basis knows whether it is split (`Transfer::is_split`): the coarse operators and the
  correction read it there, and the correction applies B⁻¹ (`NeffQ::mult_b_inverse`) only on a
  split basis. `RUTTICE_DSYM` without `RUTTICE_SPLIT` (P_q† D B⁻¹ P_q on a shared basis), which
  the note does not use, is gone. The Pauli–Villars restriction and prolongation are methods of
  `Transfer` (`restrict_pv`, `prolong_pv`, `pv_coarse_field`) in place of a thread-local switch;
  `RUTTICE_OM_FINE` is the test parameter `PvEoParams::middle_on_fine`. New example
  `examples/mdwf_pv_eo_mg_ls16.yaml` (setup B at L_s = 16).

- The C library for callers outside RutticeQCD. The head of `bridge_cuda.h` says what the
  library needs (compute capability 8.0, cuSOLVER and cuBLAS), which functions synchronize
  (the BLAS reductions, `dense_inverse`, `dense_abs_inverse`), what is kept between calls for
  each host thread and device (the reduction scratch, the cuSOLVER and cuBLAS handles), that
  arrays without a prefix are host memory, and the shapes `hop_gemm` takes. The device pointers
  of `BridgeCudaCommInfo` are `d_recv` and `d_boundary`. The BLAS reductions and the Gram
  matrix return zeros for no complex numbers and nothing for no vectors, without launching a
  grid of no blocks (the Gram matrix divided by zero). CMake compiles the sources once for both
  libraries (an object library), gives them their include directory, installs them with the
  public header (`cmake --install`); the
  `args` warning of `fifth_gemm.cu` is gone. `cuda_bridge/README.md` keeps the conventions; the
  history of the device code with its measurements is `cuda_bridge/HISTORY.md`; the library
  has the license of RutticeQCD (`cuda_bridge/LICENSE`). KERNELS_NOTE and MULTI_GPU_NOTE rebuilt.

- The experiments of the domain-wall multigrid that the note does not use are removed: the
  damped coarse step (`RUTTICE_COARSE_OMEGA`), GCR with single-precision directions
  (`RUTTICE_GCR_F32`), the coarse operators `RUTTICE_DSYM_PV`, `RUTTICE_DSYM_T`,
  `RUTTICE_SPLIT_QT` and `RUTTICE_DL` (with the `pre`/`post` factors of `coarse_blocks`), the
  repairs of the basis (`RUTTICE_REPAIR*`, `RUTTICE_BLOCKCOND`), the low-mode deflation of the
  coarse solve (`RUTTICE_MR*`), the round probes (`RUTTICE_ROUND_PROBE*`), `RUTTICE_DUMP_QUARK`,
  the prints of `RUTTICE_DIAG`, and the old names `RUTTICE_B5_DAGGER` and `RUTTICE_HALO`. A run
  with one of them set stops with a message naming it. The three diagnostics of the note stay,
  switched in `src/diag.rs`: `RUTTICE_DAGGER_TEST`, `RUTTICE_BASIS_LIFTS` and
  `RUTTICE_GHOST_DIAG=k` (was `RUTTICE_GHOST_DIAG=1` with `RUTTICE_MR_K=k`). The coarse cycle
  (`TwoGrid`) is the plain pre-smoothing, correction, post-smoothing.
- Rust readability: the device's coarse lattice is split into `coarse.rs` (fields),
  `interpolation.rs` (P), `coarse_op.rs` (the coarse operator) and `coarse_neighbor_copies.rs`;
  the C functions are all declared in `ffi.rs`, their arguments named as in `bridge_cuda.h`
  (`d_`/`h_`); the solves of HMC's multigrid take `SolveKind { fresh, force }` in place of a
  pair of booleans; `nq`/`pd` of the CPU levels are `level_dim`/`parent_dim`.

- C interface for Neff's operator: `bridge_cuda_fifth_matrix_reals`, `bridge_cuda_fifth_matrix`
  and `bridge_cuda_fifth_matrix_dense` pack the matrices of `bridge_cuda_fifth_gemm` on the host,
  `bridge_cuda_neff_q` packs Q, and `bridge_cuda_mdwf_dslash_alpha` applies D^(alpha) = D Q or
  Q D^dag on one process with the launches of the Rust backend; the Rust backend packs its
  matrices through `bridge_cuda_fifth_matrix_f64`; `tests/test_mdwf_alpha.cu` checks the adjoint
  and the vectors.

- Exchanges between processes: the NCCL communicator and the kept transports are destroyed
  before `MPI_Finalize` (they lived in thread-local caches dropped after it); the host transport
  copies through pinned buffers of its own (`PinnedHost`) in place of `cudaHostRegister` on the
  buffers of `Comm`, which the driver refused for buffers sharing a page; the vote on the
  transport is taken once per process, and `exchange_now` (the layers of an extended field of
  links) keeps its transports; `bridge_cuda_hop_pack` launches no idle warps when a site has fewer
  than 8 spinors; the memory pool checks that the process uses one device.

- The copies of the neighbors' sites a cut coarse lattice reads (the coarse operator on several
  processes) are called neighbor copies, no longer ghosts, which the multigrid papers use for
  spurious low modes: `CoarseNeighborCopies` (was `CoarseGhosts`), `neighbor_copy_sites`,
  `d_neighbor_copies` and `n_neighbor_copies` in `bridge_cuda_coarse_apply_comm_*` and
  `bridge_cuda_coarse_place_*`; the notes follow.

- The C interface stands alone for a C or C++ caller. `base/types.h` compiles as C
  (`BRIDGE_CUDA_NDIM` in place of `bridge_cuda::NDim`, checked equal); the values of
  `even_odd` and `computed_sites` are public enums (`BridgeCudaEvenOdd`, `BridgeCudaSites`),
  checked equal to the kernels' own; the fields no kernel read are gone (`vol5d`, `vol_pad`,
  `gamma_rep` of `BridgeCudaGeometry`, `alpha` of `BridgeCudaMdwfParams`: the kernels compute
  the plain operator, Neff's alpha = 1, in the Dirac representation). Arrays of ints became
  structures: `BridgeCudaSapBlockCut` (hop_sap_blocks), `BridgeCudaFoldSpec` (fold_*),
  `BridgeCudaGaugeLinkDims` (the kernels on links); `bridge_cuda_hop_force` takes the
  geometry. The head of `bridge_cuda.h` says how to call the functions and what they return.
  The casts take `size_t` counts (a 5D field of 48^3 x 96, Ls 16 has more than 2^31 reals), and
  the BLAS reductions keep their scratch for each thread and device. The Rust structures are
  `#[repr(C)]` with their sizes checked when compiling.

- CUDA style. The launchers of `fermion/` are split by header: `hops.cu` (hop, hop_comm,
  hop_sap_blocks, hop_pack, hop_aggregate_faces, even_odd_copy), `mdwf.cu` (mdwf_dslash,
  mdwf_walls, mdwf_fifth, gamma5) and `fifth_gemm.cu` (fifth_gemm, hop_gemm), sharing
  `fermion/launch.cuh` (`volume`, `comm_info_of`, also used by `force.cu`).
  `bridge_cuda_mdwf_dslash_1pass` is `bridge_cuda_mdwf_dslash` (there is no other pass), with a
  comment that it is the plain operator, Neff's alpha = 1; `coarse_apply_ghost` is
  `coarse_apply_comm`; `links_ta` is `links_traceless_antihermitian`, `links_layers`
  `links_comm_layers`, the force's `h_eta`/`h_g5zeta` `comm_eta`/`comm_g5zeta`. The matrices of
  the paths of links are in namespace `bridge_cuda::gauge` with the stout and link kernels
  (`StoutGeometry` is `GaugeLinkGeometry`), the clover kernels of the links in
  `bridge_cuda::clover_links`; no `using namespace` at the scope of `bridge_cuda`. The comment
  of `bridge_cuda_hop` lists its three forms (d_from, d_clover). Named constants for bare
  numbers (`WarpSize`, `NDim * NLinkMatrix`, `CoarseApplyMaxWarps` in the launch bounds,
  `BlockLinalgMaxDim`, `DefaultBlockSize`, `DBL_EPSILON`); `blas_mul_rounded` is `mul_rn`;
  pointer arguments of the BLAS and cast kernels `d_...`; clearer names in the fold kernels
  (`s_5th`, `spin`, `chirality_part`, `test_vectors`, `kept_reals`), block_linalg (`threads`,
  `blocks_abs_inverse_kernel` for both cases of `gamma5`) and the clover kernels
  (`chirality_sign`, `spin_col`). The test `test_mdwf_1pass` is `test_mdwf_dslash`.

- Names of the C interface that could be read two ways: `hop_faces` is `hop_aggregate_faces` (the
  faces of the multigrid aggregates, for the coarse operator; declared with it), the variants for
  several processes end in `_comm` (`hop_comm`, `mdwf_dslash_comm`, `hop_gemm_comm`, as
  `hop_aggregate_faces_comm`), `hop_block` is `hop_sap_blocks`, `walls` is `mdwf_walls`,
  `coarse_units` and `coarse_columns` are `coarse_unit_vectors` and `coarse_store_columns`; the
  levels below the coarse lattice say `graph_color` for the coloring of the probing,
  `level_dim` and `parent_dim` for `nq` and `pd`. The pointers of `bridge_cuda_blas_*` and the
  casts are `d_...` on the device and `h_...` on the host (GPU_KERNELS, CLAUDE.md). The Rust
  bindings follow.

- The kernels that walk paths of links share `gauge/link_matrix.cuh` (namespace
  `bridge_cuda::link_math`): the 3 x 3 matrix `LinkMatrix` (was `M3`), `Complex` (was `C`), the
  extended lattice (`StoutGeometry`, `extended`, `shift`), `walk`, `traceless_antihermitian` and
  the launchers' `geometry`. `gauge/stout.cuh`, `gauge/links.cuh` and
  `fermion/clover_links.cuh` include only it, and `gauge/stout.cu` is split into
  `gauge/stout.cu`, `gauge/links.cu` and `fermion/clover_links.cu`. Their pointer arguments
  carry the prefix `d_`, `StoutExp::lambda` is split into its stages, and the long kernels have
  blank lines between stages. `base/su3.cuh` stays apart, with the reason in the header. The
  machine code is the same up to the order of the factors of eight products in
  `clover_blocks_kernel`.

- Twelve multigrid kernels that took one element per thread and returned past the end use
  `GridStride` with a grid from `grid_size_for`, `blockIdx.y` still the vector: the restriction,
  prolongation and filling of P (`fold_restrict`, `fold_prolong`, `fold_fill`), the coarse
  ghosts, Gamma_5, unit vectors and columns (`coarse_gather`, `coarse_place`, `coarse_gamma5`,
  `coarse_units`, `coarse_columns`), the levels below (`level_prolong`, `level_sources`,
  `level_probe`) and `dense_apply`. Their element counts are in `size_t`.

- Layout of the CUDA kernels: at most two variables declared on a line (a real and imaginary
  part, or two entries of one complex number, share one); in `fermion/`, `linalg/` and
  `multigrid/` blank lines between the stages of long kernels, and the timings that stood in comments
  moved into `KERNELS_NOTE` (P restriction and prolongation, CholeskyQR2, the Jacobi rounds,
  the registers of `coarse_apply_kernel`, `level_restrict`). Spelling in `base/types.h`. The
  machine code of every kernel is the same.

- `multigrid/fold.cuh` and `fold.cu` split by what they compute, each header compiled by the
  `.cu` of its name: `interpolation` (P, its restriction and prolongation, filling and
  orthonormalizing it), `coarse_op` (the coarse operator applied, assembled, its adjoint and
  its ghosts; `coarse_adjoint_kernel` moved in from `levels.cuh`), `block_linalg` (the inverses
  of the matrices of the coarse sites). The kernels keep the prefix `fold_`, which says how P
  is stored. The checks of shared memory per device (`shared_optin`, `allow_shared`) are in
  `base/alloc.cuh`, one copy for the three files. `clover_site` and `hermitian6_mul` moved
  from `fermion/hops.cuh` to `fermion/clover.cuh`, which `hops.cuh` now includes.
- Names: a function that builds a stored matrix ends in `_assemble`, one that multiplies by it in
  `_apply`, where an operator has both. `coarse_pass` is `coarse_apply` (and `_ghost`, and its
  helpers), `coarse_adjoint_pass` is `coarse_adjoint_apply`, `coarse_adjoint` is
  `coarse_adjoint_assemble`, `level_dense` is `dense_assemble`; on the Rust side
  `DeviceCoarseOp::adjoint_pass` is `matrix_free_adjoint` and `AdjointPass` is
  `MatrixFreeAdjoint`. The machine code of every kernel is the same.

- `base/aosoa.cuh` is now `base/field_layout.cuh`, and holds what every field shares:
  `floats_per_vector` (was in `fermion/hops.cuh`), `real_part_index` and `complex_field_reals`
  (one copy instead of `blas_real_index`, `coarse_index` / `coarse_reals` and `level_at` /
  `level_reals`), and `grid_size_for`, the grid of a `GridStride` launch, instead of a
  `get_grid_size` in each of six launch files. Every grid is the same as before (at most 2^18
  threads); the count of blocks is computed in `size_t`, where two of the copies used `int`.

- `bridge_cuda.h` declares every C entry point of the CUDA library (70 were defined but not
  declared), in sections that follow the kernel headers: MDWF and hops, linear algebra, the
  Schwarz smoother, interpolation, the coarse operator, block linear algebra, the levels below
  the coarse lattice, the gauge field, and the HMC fermion forces.

- Names in the CUDA kernels and their Rust callers: `test_vectors` (was `n_t`), `block_volume`
  (`bs`), `eight_row_tiles` / `sixteen_row_tiles` (`nt`), `out_even_odd` / `in_even_odd`
  (`out_sites` / `in_sites`), `s_5th` (`s_slice`), and descriptive names for one-letter `t`
  indices (`index`, `link_index`, `block_vector`, `pair`, `tangent`, ...). The SAP smoother's
  block color is now the block's checkerboard, (X_0 + X_1 + X_2 + X_3) mod 2 of its block
  coordinates, to keep it apart from the even/odd parity of sites: `SAPBlockCut::checkerboard`,
  `sap_keep_checkerboard_kernel`, `bridge_cuda_sap_keep_checkerboard_f32/_f64`, and the
  `SapBlocks` trait. The machine code of every kernel is the same.

- CUDA face exchange through the host (MPI without NCCL, `LocalComm`): the faces are copied off
  the device and back with `cudaMemcpyAsync` on a stream of their own, into host buffers pinned
  in place once (`cudaHostRegister`), instead of one blocking `cudaMemcpy` per face into
  pageable memory. The bulk kernel is launched before the host waits for the copies off the
  device, and the default stream, not the host, waits for the copies back. `CommBuffers`
  buffers keep their addresses (`LocalExchange` copies what arrives into its buffer). Rank 0
  says once which way the faces travel, also when NCCL could not be had. 16^4, Ls 8, on one
  GPU shared by the processes: on 1, 2 and 4 processes the checksums of the build before, bit
  for bit; MG setup
  52 -> 43 s (2 processes) and 94 -> 67 s (4), MG solve 3.0 -> 2.3 s and 8.0 -> 5.3 s, mixed
  CGNE 3.3 -> 2.6 s and 5.4 -> 4.1 s.

- CUDA `fifth_gemm_tf32_kernel` and `fifth_gemm_columns_kernel`: the names of
  `fifth_gemm_mma_kernel` (`first_column`, `first_k`, `group`, `in_group`, `m_fragment`,
  `x_fragment`, `sum`, `out_index`), and the TF32 mma accumulates into `sum` directly. The
  machine code is the same apart from one equivalent mask in the TF32 kernel.

- CUDA `hop_gemm_kernel` on several processes: a template parameter `ComputedSites` (bulk or
  boundary, as `hop_kernel`) and the entry points `bridge_cuda_hop_gemm_part_f32/_f64` and
  `bridge_cuda_hop_gemm_fits_f32/_f64`. `hops_then` (the even-odd domain-wall operators) on
  several processes runs the hops and the product by the matrix in one pass around the exchange
  of the faces (`CommExchange::around`) instead of the hops into a scratch field and the product
  after it. The result is that of one process bit for bit; the test of several processes against
  one runs in single precision as well. The single-process instances compile to the same
  registers as before, with no spill in any instance.

- CUDA `hop_gemm_kernel` in single precision: an instance with the block of 32 sites fixed at
  compile time (`SitesInBlock`, chosen by the launcher), and the swizzle of the tile applied
  once per row (exact when the sites of the block are a multiple of 16); 3.60 ms per call
  instead of 3.80 ms on 24^3x48, Ls 8, the same checksums bit for bit. Setup 195 s, MG solve
  8.3 s, mixed CGNE 103.1 s. Sharing the spinors of the fifth term through shared memory was
  tried and gave nothing (KERNELS_NOTE).

- CUDA hops: the gamma_4 case of `spin_project` and `spin_reconstruct_add` uses fixed row
  numbers (a choice between two values, two branches); the row computed from `dagger` put
  `site_out` and the neighbor spinor in local memory (288 bytes of stack per thread in single
  precision, 576 in double, no spill reported). `hop_gemm_kernel<float>` takes 3.8 ms per call
  instead of 7.7 ms (24^3x48, Ls 8); the multigrid setup 199 s instead of 264 s, its solve 8.4 s
  instead of 12.2 s, mixed CGNE 106.7 s instead of 183.0 s, with the same checksums bit for bit.
  KERNELS_NOTE explains it.

- CUDA hops: how a field numbers its sites is a template parameter, `SiteIndex` (`Lexical`, or
  `EvenOdd` for a field of the even or the odd sites numbered x/2, as Bridge++'s `Index_lex` and
  `Index_eo`), of `hops()`, `hop_kernel` and `hop_gemm_kernel`; the launchers pick the instance
  from `out_sites`, whose interface is unchanged. `HopLattice::out_sites` is `out_even_odd`
  (EvenSites or OddSites). `coords_to_field_site` gives the even-odd site as the lexical one
  halved (dims[0] is even), which keeps `hop_gemm_kernel<double>` within its 168 registers.
  `HopCoefficients::sign` is `bool dagger`; `hop_neighbor`, `spin_project` and
  `spin_reconstruct_add` take `plus_gamma`, the projector (1 + gamma_mu) or (1 - gamma_mu): a
  forward neighbor term has `plus_gamma = dagger`, a backward one `!dagger`. Names in the
  fifth-dimension kernels: `dynamic_shmem` (the extern shared array, was `shared_bytes`,
  `fold_shared`, `chol_shared`, `abs_shared`), `sites_in_block` and `site_in_block` (were `lanes`,
  `lane`), `m_row_stride`, `m_shared_row_stride`, `m_rows` (were `k4`, `k16`, `k32`, `rows8`),
  `floats_before_vector` (was `first`), `has_site` (was `site_in_lattice`); the mma operands are
  `m_fragment`, `x_fragment` and `sum` (out = M X), the accumulator read and written by the
  instruction (`"+d"`).

- CUDA: the hops take their lattice and coefficients as two structs, `HopLattice` (extents,
  boundary conditions, Ls, the sites of the output) and `HopCoefficients` (sign, kappa, mass, b5,
  c5), made by the launchers (`hop_lattice` from the geometry); `hops()`, `hop_kernel`,
  `hop_gemm_kernel`, `hop_faces_kernel` (with `AggregateBlock`), `mdwf_dslash_1pass_kernel` and
  `hop_force_kernel` no longer take nx, ny, nz, nt, bcx, ... one by one. "Parity" is gone from the
  CUDA code: the sites of a field or of an output are `EvenOdd` (`EvenSites`, `OddSites`,
  `WholeLattice`, `aosoa.cuh`), `target_parity` is `out_sites`, `one_parity` is `half_lattice`,
  the copy between a half and a whole field `even_odd_copy` (was `parity_copy`). In
  `hop_gemm_kernel`, `live` is `site_in_lattice`. `hops()` branches with `if constexpr ... else`
  in place of `continue` and `return`. The kernels copy the arrays of the structs into local
  arrays, and those with a fixed sign, kappa or set of sites (`mdwf_dslash_1pass_kernel`,
  `hop_faces_kernel`, `hop_gemm_kernel`, `hop_force_kernel`) set them as constants before
  `hops()`: a pointer into a parameter, or a value known only at run time, put spinors in local
  memory (hop_faces_kernel<float> 6 times slower). Registers, stack and spills are those of
  before for every kernel but `hop_kernel`, whose registers moved by up to 18, with no spill.
- CUDA setup kernels: `blocks_inverse_kernel` keeps its scratch [A | 1] column after column, so
  the threads of a warp read consecutive addresses (3.0 s to 0.8 s in the 24³×48, Ls = 8 setup);
  the tile of `fold_orthonormalize_cholesky_kernel` has rows of 65 doubles, against bank
  conflicts in the Gram matrix (6.0 s to 3.3 s). The setup takes 254 s against 259 s under nsys.
- `cuda_bridge/tools/ptxas_table.py`: registers, stack and spills of every kernel with the flags
  of the release build, and the kernels that differ from a table made before.
- Names: the sites a hop launch computes are `AllSites`, `BulkSites` and `BoundarySites`
  (`enum Sites`, was `Part` with `Whole`, `Interior`, `Surface`), as Bridge++'s bulk and
  boundary; `CommInfo` lists `boundary` sites, `on_boundary` tests a site, and the CPU sweep's
  parts are `bulk` and `boundary`. The flag that makes the hops read the receive buffers is
  `Comm` (was `Split`; `CommReal`, was `SplitReal`). The fifth coordinate of the kernels is
  `s_slice` (was `is`); the face helpers are `index_in_face`, `sites_in_face` and
  `face_buffer_index(vector, s_slice, Ls, half_row, color, ri, face_site, face_sites)`.
  In `hops()` the output of a site is `site_out` (was `acc`), the neighbors are `xc_forward`
  and `xc_backward`, a site at the last or first coordinate of the local lattice is
  `at_forward_edge` or `at_backward_edge`, the boundary factors are `bc_forward` and
  `bc_backward`, a field's site is `coords_to_field_site` (`aosoa.cuh`), and the backward bit
  of the mask is `NDim + mu`. `CommInfo::cut` is `do_comm`, as Bridge++ names it.
  The template flags of the hop kernels are `MultiRHS` (was `Many`) and `SAPBlock` (was `Cut`,
  with `SAPBlockCut`); the faces of the aggregates use `on_aggregate_face`,
  `sites_in_aggregate_face` and `index_in_aggregate_face`, and the unused
  `aggregate_faces_offset` is removed.
- `fifth_gemm.cuh`: the tile counts of the kernels are `EightRowTiles` and, in the TF32
  kernel, `SixteenRowTiles` (both were `NT`); `hop_gemm_kernel` writes its result through
  `aosoa_5d_idx` (`aosoa.cuh`, which `aosoa_5d_spinor_idx` now calls) instead of its own copy
  of the layout, and names its constants (`NSpinorHalf`, `NSpinor`). A device field whose one
  vector would hold more than 2^31 reals is refused when made, since the kernels index a vector
  with an int.
- CUDA: arrays over the four directions are sized `NDim` (coordinates, extents, boundary
  conditions, `do_comm`, stout's rho), gamma_5's tables `NSpin`; the 4 of an mma fragment, of a
  `uint4` and of the four links of a plaquette stay.
- Device hops: the spin projection and its reconstruction are written out for each direction,
  as Bridge++'s `set_sp2` and `set_sp4`, instead of read from the gamma table
  (`spin_project`, `spin_reconstruct_add`; were `leg_half`, `add_leg`); the unused
  `mult_gamma_dirac` is removed.
- Names: "leg" is gone from the code and the notes. A term of the hops is a neighbor term
  (`hop_neighbor`, `add_neighbors`, `neighbor_of`, `Stencil::NEIGHBORS`); the tables that held
  the neighbors themselves are `neighbor_sites` and `neighbor_ranks`. In the CUDA base headers
  `W` is `WarpSize`, `vector_reals` is `floats_per_vector`, `fifth_term` is `a_plus_y_Y`, the
  index helpers name their arguments (`float_in_site`, `in_chunk`), and the coordinate helpers
  take arrays (`site_to_coords(site, xc, dims)`); `half_site_to_coords` moves to `aosoa.cuh`.
- CUDA constants named in full, N and CamelCase (`NColor`, `NSpin`, `NDim`, `NComplex`,
  `NSpinor`, `NClover`, `NColorVector`, `NLinkMatrix`, `NSpinorHalf`, `NSpinHalf`,
  `NCloverBlockRows`, `NFieldStrength`); the short aliases (`Nc`, `Nd`, `Ns`), the C macros
  `BRIDGE_CUDA_N*` and `BRIDGE_CUDA_WARP_SIZE`, and the `GPU_FER_*` aliases removed. The gamma
  helpers default to the Dirac representation, that of every operator.
- Names: the "fiber" of the fermion kernels is now the spinor of a site (`site_spinor` =
  vector × Ls + s; `MaxSiteSpinorsInBlock`, `FacesSiteSpinors`), and `lanes` in `site_block` is
  `sites_in_block`; comments and notes say "the spinors of a site".
- Names: American spelling throughout (neighbor, color, flavor, fiber, -ize), identifiers
  included (`bridge_cuda_fold_orthonormalize`, `sap_keep_color`, `examples/clover_two_flavors.yaml`).
  "Halo" is gone: what a kernel reads of an exchange is `CommInfo` (`BridgeCudaCommInfo`), the
  send and receive buffers of the faces are `CommBuffers` with their `ExchangeSpec`, the device's
  exchange of an operator is `CommExchange` (`backend::cuda_bridge::exchange`), and the links
  extended by the neighbors' layers come from `extended_by(depth)`. The environment variable
  `RUTTICE_HALO` is now `RUTTICE_EXCHANGE`; the old name is still read, with a note.
- Device: the kernels over independent links or sites (the gauge, stout and clover kernels,
  `hop_force`, `level_dense`, `coarse_adjoint`, the dense helpers, `fifth_gemm_columns`) walk
  their elements by `GridStride` with a grid capped at 2^18 threads, as the BLAS kernels do. The
  launchers of `fold.cu` keep the shared-memory limit and each kernel's allowed shared memory
  per device, in atomics, so that two devices or several host threads (`LocalComm`) do not
  share one cached value. The results are unchanged.
- Device: the dense inverse and |H|⁻¹ of the last level (`dense.cu`) run on the caller's stream,
  with scratch from the stream-ordered pool and cuSOLVER and cuBLAS handles for each thread and
  device; each waits once, at its end, for the infos of cuSOLVER (before: `cudaMalloc`, the
  default stream and two device-wide waits). A failed query of the device or a refused
  allocation no longer clears an error a kernel left pending before it.
- Device: the restriction P† and the block inverses of the multigrid launch at most 256 threads
  per block for any coarse dimension (before: up to 1024). Above 256 rows the restriction splits the
  rows of P among blocks, which makes it faster (17.0 → 14.7 ms at 260 rows in `fold_bench`);
  the inverses let a thread take several rows. The results are unchanged.
- Device: the Rust wrappers of the block inverses, |H|⁻¹, the dense inverses of the last level
  and the orthonormalization of P no longer wait for the whole device (`cudaDeviceSynchronize`,
  two of them around each dense inverse); they check that the kernel was launched, and the
  transfer that reads a result waits for it. The dense wrapper and that of |H|⁻¹ check the
  sizes of their matrices.
- Domain-wall propagator runs: `MultiGrid.Setup.bootstrap_maximum_number_of_rounds : n`. Where
  GCR stalls (|r|²/|b|² falls by less than 10 over 10 steps), one more bootstrap round of the
  kept test vectors, P and the coarse parts made again, and the solve goes on from its
  solution, up to n rounds in all; on the CPU and the device. The added round is the round a
  run with one round more does (`BootstrapParams::first_round`; equal Ritz values on 24⁴
  L_s = 16). With the automatic rule (`auto`, a gain) the rounds are added after those it
  did, and n is also its limit. Refused with another solver and in HMC files. The CPU prints
  the rounds of the automatic rule and its end, as the device does.
- HMC with the domain-wall multigrid solves with D† through one solve with D by default
  (`MultiGrid_HMC.dagger_solve : Through_D`, D⁻† = Γ5 B5 D⁻¹ B5⁻¹ Γ5), which is exact for the
  constant b and c of this code. Before, the default was GCR with Γ5 M Γ5, which on 12⁴ in
  setup S at m = 0.001 stalls on the residual right-hand side of a sweep on every configuration
  (the MG note, Table 3) where the solve through D converges in 7 to 8 iterations.
  `Gamma5_cycle` stays the default where B5 = b − cY is singular (b = 0 with c = 0 or m = 0).
  `DwfMultigridSetup::new` chooses the same way, from the b, c and m of the operator
  (`MdwfParams::b5_invertible`).
- The automatic bootstrap does at least two rounds from the filtered vectors (`min_rounds` 2 in
  `BootstrapParams::automatic`). After one round a cycle of few test vectors or few smoother
  steps can gain less than the factor 4 on vectors still far from the lowest modes: with one
  round, 12⁴ with 6 smoother steps and 24⁴ with 24 test vectors in setup S did not converge in
  1000 and 2000 iterations; on 24⁴ v2, which went on to four rounds, the same setting converges
  in 27. A bootstrap of HMC from the vectors of an earlier solve keeps no minimum.
- The Γ-method no longer prints an error of 0 and a negative τ_int for a short series. When the
  variance of the mean it estimates, C_F(W)/N after the bias correction, is not positive (two
  or three anti-correlated measurements, as the flow of 24⁴ 602/702 gave), `gamma_method`
  returns `GammaFailure::Pathological` with the mean, as UWerr stops with "Gamma
  pathological", and the flow summary prints the mean and that the measurements are too few.
  On long series the errors are those of pyerrors 2.17.0 to 9 digits (AR(1), ρ 0.5 and 0.9,
  1000 and 5000 measurements, S = 1.5; τ_int within 0.3%, from another form of the bias
  correction). pyerrors refuses fewer than 5 measurements and never takes τ_int below ½;
  `gamma_method` follows Wolff and does (10 AR(1) measurements: τ_int 0.32, pyerrors 0.59).
- The launchers of `fold.cu` that allow a kernel more than 48 kB of shared memory check
  `cudaFuncSetAttribute` (`allow_shared`) and record the larger limit only when it is set.
- The build compiles the kernels for the GPUs of the machine it runs on (`nvidia-smi`), for
  `80;86;90` with `RUTTICE_CUDA_ARCH=all` or where it sees no GPU, or for the list the
  variable gives; it can be set in `.cargo/config.toml`, and the build prints its choice.
  Before, the default was `80;86`, and an H100 ran the PTX of sm_86 compiled when the program
  started. The default of cmake alone is `80;86;90` (it had 89 besides). With ptxas of CUDA 13.1 no kernel spills
  on sm_90 where it does not on sm_80, except `hop_faces_kernel` in double precision (16 bytes,
  8 on sm_80); the stout kernels spill on both.
- The device setup no longer makes the cycle twice when the probe ends the bootstrap: the solve
  takes that cycle's P, coarse operators and levels (printed as "kept for the solve") when its
  settings are those of the bootstrap and the coarse operators are in single precision. The
  bootstrap computes the top of the smoother once for all its rounds. Neither changes a number
  of the solve: on 24³×48 (12 point sources) the checksums of P, the coarse operators and the
  12 solutions are those of the previous build.
- The random start vectors of the device setup are drawn per site in parallel, each site from
  its own draw of the generator (the same numbers as before), and a vector the bootstrap
  brings back to the host goes straight into its place. Fields stashed on the host wait in
  pinned memory, reused from a cache of the process (a copy at about 20 GB/s against 1.8 GB/s
  into a new `Vec`). The coarse operators are made from as many components at a time as fit
  in 3/4 of the free device memory (a quarter before), at most 8 GB, so P is read fewer
  times. The probing makes the 8 neighbor terms of the hops in one pass (`hop_faces_kernel`), the neighbor terms
  that leave an aggregate kept on its faces only; the coarse operators are the same bit for
  bit. Fields go to the device through a host buffer in the device's precision, filled in
  parallel. With the changes above the setup on 24³×48 (S, m 0.001) takes 204 s against
  305 s; the host keeps about 4 GB more after the setup (its peak 12.1 GB against 19.7 GB), and
  the device peak of the setup is 19.8 GB against 17.0 GB.
- The regularized coarse CG of the Pauli-Villars factor no longer panics when some of its
  vectors converge before others (it applied A to a scratch of the original width after CG had
  dropped the converged vectors): a propagator with `number_of_rhs_per_solve` above 1 and the
  default `Coarse_Solver_PV` panicked when the vectors converged on different iterations, and at
  once on a zero coarse right-hand side. More than 128 test vectors on one GPU take the stored
  adjoint instead of panicking; `tikhonov_epsilon` must be finite.
- HMC refuses what would run another action than the file states: `quark_mass_PauliVillars` or
  `neff_alpha_PauliVillars` other than 1, Fopr keys of the other fermion kind (the checks of the
  propagator files, their notes made errors), `c_plaq`/`c_rect` with `Action_G_Plaq`, a
  domain-wall boundary of 0, a `Fopr_denominator` with another `extent_of_5th_dimension` or
  boundary or with `neff_alpha`, and L_s outside 2 to 64. It refuses `trajectory_length`, the
  solver stops and the flow's `step_size`/`max_flow_time` that are not finite and above 0, a
  `beta`, `lambda_Omelyan` or `Rational.upper_bound` that is not finite, and
  `maximum_number_of_restart : 0`, a start key of another start (`seed_for_random_number` with
  Continue or Cold_start, `config_filename_input` with Cold_start or Hot_start), and a
  `MultiGrid_HMC` block without `preconditioner_type : MG`. HMC's `Solver.Chebyshev` block
  defaults to 8 steps, as without the block (it gave 5).
- `dagger_solve : Through_D` is refused for coefficient_b 0 with coefficient_c 0 or quark_mass
  0, where B5 = b − cY is singular.
- HMC prints a note after its header (`# note: …`) for keys it is given but does not use: a
  start format with a cold or hot start, an output format without an output file,
  `lambda_Omelyan` with Leapfrog, `GaugeSmearing` when no action is smeared,
  `number_of_kept_directions` with CG or BiCGStab, `Main.verbose_level` and `simd_lanes`, and a
  `GradientFlow.skip_trajectories` that leaves every trajectory out.
- Multigrid keys of the other fermion kind: refused for domain-wall fermions
  (`precondition_diagonal`, `Smoother.number_of_cycles`, `convergence_criterion_squared`,
  `pre_smoothing`), noted as not used for Wilson and clover where they differ from their
  defaults (the filter and bootstrap steps, `Smoother.interval_ratio`, the level bootstraps,
  `Coarse_Solver_D` keys of the domain-wall solve).
- HMC's domain-wall multigrid: a breakdown of GCR or FGMRES hands the solve to CG (from 0 when
  the solution so far is not finite), as a stall does; the bootstrap after a stall does a round
  also with `bootstrap_number_of_rounds : 0`; the force solve retried after a stall counts
  towards `refresh_interval`; FGMRES takes at most `maximum_number_of_iteration` rounded up to
  whole cycles.

- The bootstrap of the domain-wall multigrid ends by itself. After every round it measures the
  lowest Ritz value of Ã†Ã on the test vectors, and the next round begins by improving the lowest
  Ritz vector alone with its cycle: when that gains less than `Setup.bootstrap_minimum_gain` (4)
  the round is not done and the bootstrap ends, after at most 8 rounds. This is
  `Setup.bootstrap_number_of_rounds : auto`, and the default without the key; a number there
  does exactly that many rounds, as before, and is the most rounds when the gain is given too.
  Two rounds, the earlier default, leave the test vectors a factor 40-60 above the lowest modes
  on quenched 24⁴ at m 0.001 (lowest Ritz value 2.1e-6 to 3.1e-6, lowest eigenvalue 5.5e-8 to
  7.8e-8), and the solves with D of HMC then stall. With `auto` the setup takes three rounds
  there and 141-146 s against 95 s. Files that give `bootstrap_number_of_rounds : 2` keep two
  rounds. The device prints the lowest Ritz value after every round. When a solve of HMC
  stalls, the bootstrap before the retry does at least one round whatever the gain. On the
  device the test vectors move to the host before the probe, so the probe needs no more device
  memory than a round. `bootstrap_minimum_gain` must be finite and above 1, and a
  `bootstrap_number_of_rounds` that is neither a number nor `auto` (-1, 2.0, true) is refused
  with the key named; a number in quotes counts as the number.

- HMC with the domain-wall multigrid takes `solver_type : FGMRES` as well as GCR: FGMRES restarted
  after `number_of_kept_directions` steps, with as many vectors as GCR keeping as many directions.
  On quenched 24⁴ (m 0.001, stout, one trajectory) FGMRES(3) takes 305 iterations and 148 s where
  GCR(3) stalls once and takes 9506 iterations and 2498 s.

## 0.10.1 (2026-11-09)

- HMC prints one line per action after its header: the action, the fermion, even-odd or the full
  lattice, the solver with its stops, and the preconditioner with its choices (`dagger_solve`,
  `rebuild_iteration_growth`, `refresh_interval`, ...).
- A device that runs out of memory is an error, `ruttice: out of device memory: …`, with exit
  code 1, instead of a panic with "the CUDA runtime returned error 2": it says how much was asked
  for, held and available, and which parameters need less. Other CUDA errors carry their names.

## 0.10.0 (2026-11-08)

- The Pauli-Villars coarse factor of the domain-wall multigrid is solved by CG on its
  Tikhonov-regularized normal equations, (A†A + ε) w = A† g with ε = 10⁻³, by default
  (`Coarse_Solver_PV: solver_type CG, tikhonov_epsilon`), on the CPU and the device; the exact
  adjoint of the coarse operator is applied from its own blocks on the device. On smeared links
  the Galerkin Pauli-Villars coarse operator is spuriously near-singular, and MINRES on it left a
  long tail of slow GCR(2) solves (12⁴ setup S: 6 of 40 seeds); with the regularized solve all 40
  take 10 to 17 iterations. MINRES, BiCGStab and GCR remain choices.
- Domain-wall solves stop on the residual of D, |D x − b|²/|b|², on the CPU as on the device,
  instead of the residual of the preconditioned even-site system.
- HMC parameter files: `MultiGrid_HMC.dagger_solve` (`Gamma5_cycle`, the default, or
  `Through_D`) chooses how the domain-wall multigrid solves with D†;
  `Solver.maximum_number_of_restart` (10 by default, at least 1; with the domain-wall multigrid
  the sweeps of D†D); `Solver.maximum_number_of_iteration` defaults to 1000 with the domain-wall
  multigrid (10000 otherwise), so that a stalled solve reaches its retries in minutes. The removed
  variable `RUTTICE_B5_DAGGER` is reported when set.
- Tests pin the iteration counts of the domain-wall multigrid (propagator, setups S and B) and of
  its HMC (both D† routes) within max(2, 5%) above and max(2, 10%) below; the HMC case is chosen so
  that the rebuild from stale test vectors of before this release fails it (787 against 703).
- HMC with the domain-wall multigrid: `dagger_solve : Through_D` solves with D† by one solve with D,
  D⁻† = Γ5 B5 D⁻¹ B5⁻¹ Γ5 with B5 = b − cY (exact for constant b, c; MG note Sec. IV.D), on all
  sites and on the even sites; the default stays GCR with Γ5 M Γ5. 16⁴ dynamical, m 0.001: 2223
  against 2792 iterations per trajectory; on quenched 24⁴ with GCR(8) it stalls where the default
  does not (TODO).
- HMC with the domain-wall multigrid: about 3.3 GB less on the device during the MD solves of
  24³×48 (fields shared and borrowed between the solves, the solution and the links of the start
  on the host meanwhile), the same arithmetic.
- HMC with the domain-wall multigrid: a rebuild of the cache (`rebuild_iteration_growth`)
  improves the test vectors by a bootstrap first; P made of the kept vectors for links that had
  moved away took 5-9 times the iterations of the P kept (16⁴ dynamical, m 0.001: 5852 against
  2792 iterations, 243 against 143 s per trajectory). The cache is now the default
  (`rebuild_iteration_growth` left out: 1.5; `0`: P made for every solve, as before by default).
- APE smearing: the sum that stops the projection to SU(3) is added in a fixed order
  (`reduce_sites_mut`); rayon's `sum` changed its last bits with the number of threads, and so
  could change the number of sweeps (`ape_sweep_sum_does_not_depend_on_threads`, which failed
  with 1 thread against 2, 3 and 8 before).
- Parameter files refuse what ran wrongly or was ignored: `GaugeSmearing` with APE's
  `convergence_criterion` or `maximum_number_of_iteration` under stout (ignored before), a
  `rho_uniform` that is not a number, an APE criterion or iteration count that is not positive
  (a panic before); `GaugeFixing.iteration_to_reset` that is no multiple of
  `interval_of_measurement` (no reset ever happened); `order_of_exp_iP : 0` in
  `Builder_Integrator` and `GradientFlow` (the links never moved); a `step_size` of NaN for the
  flow.
- Docs of `field_strength`, `coulomb_violation`, `channel` and `meson_correlator` have their
  formulas back, lost in an earlier cleanup.

- The feature `hdf5` builds with the HDF5 library of today: the bindings are the maintained
  `hdf5-metno` (0.15) in place of `hdf5` 0.8, which refused HDF5 2.x at build time
  (`Invalid H5_VERSION: "2.2.0"`). The code is unchanged; `hdf5_on_several_processes` passes
  with HDF5 2.2.0.

- HMC saves the state of the random numbers with the configurations (`rand_filename_output`,
  the format of Bridge++'s `RandomNumbers_Mseries::write_file`) and goes on from it
  (`rand_filename_input`): the run repeats the trajectories of the run that saved them bit for
  bit (`hmc_goes_on_from_the_saved_random_numbers`; without the state it does not), where no
  solver carries something from one trajectory to the next (the multigrid's test vectors).
- Gauge files (all formats) and the state of the random numbers are written beside their name
  and renamed when complete: a run stopped while saving leaves the file of before
  (`a_failed_write_leaves_the_file_of_before`).
- NERSC files: the header's `PLAQUETTE` and `LINK_TRACE` are checked against the links read, as
  Grid checks them (1e-5, 1e-6); a byte order read wrong, which a header without a checksum let
  through, is refused (`the_plaquette_of_the_header_catches_the_wrong_byte_order`). The
  meaning of `IEEE32` and `IEEE64` differs between programs (qlua, Grid); Bridge++ reads only
  `IEEE64BIG`.

- The rectangle gauge action (`RectangleAction::action`, the CPU's Iwasaki and DBW2 actions) is
  summed in a fixed order (`reduce_sites_n`); rayon's `reduce` added the sites in an order that
  depended on how the threads stole work, so ΔH could change in its last bits from run to run
  and with the number of threads (`rectangle_action_does_not_depend_on_thread_count`, which
  failed with 2 threads before).
- HMC files: `number_of_steps` with a level of 0 steps (its forces and those of every level
  inside it left out) and `save_config_interval : 0` (a division by zero after the first
  trajectory) are refused when the file is read (`hmc_refuses_zero_steps_and_a_zero_save_interval`).
- The domain-wall multigrid of HMC: when a solve stalls and is done again, the force solve
  counts once towards `refresh_interval` (it counted once per attempt).
- The `RUTTICE_*` variables are checked when read (`src/env.rs`): a value that does not parse or
  is not one of the choices stops the run with a message naming the variable and what it takes;
  before, it was taken for unset (`RUTTICE_PIN=yes` did not pin, `RUTTICE_POOL_SPIN=4k` spun the
  default). `RUTTICE_CHECKSUM` and `RUTTICE_PIN` take 0 or 1 (`RUTTICE_CHECKSUM=0` printed
  checksums), `RUTTICE_DEVICE` a device the process sees. An empty value is unset. Documented in
  `docs/USAGE.md` (Threads), with the tuning variables that were not.
- The negation of the register lanes (`-C target-cpu=native`, AVX2/AVX-512) gave +0 for +0; it
  is −0, as for `f64`, now (a multiplication by −1, not a subtraction from 0). The checks of
  `kernel::lanes` test it; the normal build (no native flags) does not use these types.
- `src/kernel`, `src/lattice`: comments put back on their items and two corrected.
- A breakdown of the single-precision CG of mixed precision (a NaN since 5cc9799) is returned to
  the outer defect correction as `Breakdown`, as for any other solver; it panicked
  (`hmc::mixed`, `a_nan_in_single_precision_is_a_breakdown`).
- The clover blocks and their inverses of the CPU operator are made by the threads of the pool
  (`set_gauge` on 16⁴: 0.51 s to 0.40 s; the rest is the field strength, in `docs/TODO.md`).
  The same blocks; the first singular site is still the one reported.
- `src/fermion`: the message of `GaugeError::NotSpecialUnitary` lost a run of spaces; the
  documentation of the SIMD Wilson and domain-wall operators no longer says they run on one
  process only (they run on several, `tests/simd.rs`); two comments put back where they belong.
- The setup of the domain-wall multigrid has fewer copies: the vectors s and t̂ that P is made
  of (`lifted_vectors`) and the rounds of the bootstrap (`bootstrap_rounds`) are written once
  for the CPU and the device (they were three and two). The device gives the same bits as
  before at every stage (`RUTTICE_CHECKSUM`); on the CPU s is now scaled before t̂ is made of
  it, as on the device, which changes P at rounding (4³×8: the propagators with the same
  iterations and coarse applications, correlators within 3e-10; of five HMC runs, one with an
  iteration more or fewer in a trajectory, ΔH within 1e-10).
- The defect correction on the normal equations (A†A + σ) x = b is written once
  (`refine_normal`): the two-step solves of HMC, mixed precision, and the two solves of the
  domain-wall multigrid had four copies of the loop. The operations are the same, in the same
  order.
- `multigrid/mdwf_even_odd.rs` (1362 lines) is three files: P and the operator, the cycle
  (`mdwf_cycle.rs`), and the test vectors, low modes and bootstrap (`mdwf_vectors.rs`). The code
  is moved, not changed.
- The multigrid of Wilson and clover fermions runs the cycle of the domain-wall one (`TwoGrid`)
  instead of a copy of it: `TwoGrid` takes its smoothing as a trait (`Smooths`: the Chebyshev
  polynomial of the domain-wall multigrid; x = b or a pre-smoother, then a post-smoother, for
  Wilson), and the Wilson coarse correction is a `Corrects`. The same operations in the same
  order: the propagator runs of `examples/clover_mg.yaml` (even-odd, lexical, double coarse,
  SIMD, a level below, GMRES smoothing with pre-smoothing, BiCGStab, Wilson; on the device
  even-odd, lexical, double coarse) print the same iterations, residuals, work and correlators,
  digit for digit, before and after.
- The iterations of the clover multigrid on the Bridge++ test configuration are pinned by a
  test (`tests/run.rs`, `tests/cuda_bridge.rs`), with the final residual within a factor 1.5:
  the comparisons with Bridge++ only asked that the multigrid help. Started from zero instead of
  x = b, the cycle fails it.

### Fixed

- A propagator run stops with an error when a solve reported convergence but the solution's
  residual |Dx−b|²/|b|² is more than 1000 times the tolerance (and above 1e-20): the solver was
  misled by a broken operator or exchange. Sound runs end within a few times the tolerance
  (Wilson and clover at most 0.4 of it, domain-wall 2); a run of the domain-wall multigrid on
  two processes with the NCCL receives in the wrong order ended at 8e-2 against 1e-22 and
  exited 0 before, and now fails. Wilson, clover and domain-wall, CPU and device.
- The NCCL face exchange (feature `nccl`): `RUTTICE_EXCHANGE` must be the same on every process, and only
  `host`, `nccl` or unset (a process with `host` skipped the collective calls the others waited
  in, and a misspelt value was taken for unset); the communicator's stream and events are
  destroyed with it; the ranks of a `LocalComm` on one GPU go through the host instead of
  trying NCCL (with `NCCL_MULTI_RANK_GPU_ENABLE=1` NCCL accepted them, and the exchange never
  completed on the default stream they share); an error NCCL reports from an earlier exchange
  stops the run at the next one. Two processes on one GPU by `mpirun` give the same results
  through the host and NCCL, as before.
- On MPI the global sums add the processes' parts in rank order (`MPI_Allgather`, then the
  sum on every process), as `LocalComm` does: `MPI_Allreduce` added them in an order of its
  own (Open MPI 5.0 on 4 processes: 1, 1e16, −1e16, 1 summed to 0, in rank order to 1), so a
  run on MPI was not the run the `LocalComm` tests check, and the MPI standard does not even
  require every process to get the same bits. `ruttice-mpi-check` checks it, and also the
  gather and a single-precision face exchange.
- `LocalComm`'s face exchanges refuse their buffers between `start` and `wait`, as the MPI
  ones do, and `wait` without `start` does nothing: a test on `LocalComm` finds an access that
  would race under MPI. The contract is written on `CommBuffers`.
- A NaN or infinity from the operator or the preconditioner is a `Breakdown` in every solver,
  found at the first residual that has it. Before, a NaN residual counted as neither converged
  nor active: CG and reliable CG applied the operator to the end of their iterations (6000 in
  the test) and FGMRES to the end of every cycle, and reported `NotConverged`, which HMC takes
  for a slow solve (the two-step solves go on, the domain-wall multigrid makes P again and
  falls back to CG); MINRES returned `Ok` with a NaN solution (`max` dropped the NaN, γ became
  zero and the solve looked converged). MINRES outside an inner solve now returns `Ok` only on
  the true residual (the recurrence's is in the norm of the preconditioner), and CG with a
  preconditioner refuses ⟨r, M r⟩ ≤ 0. Finite solves are unchanged, bit for bit
  (`tests/solver.rs`, `a_nan_from_the_operator_is_a_breakdown`).
- The `# cost` lines of an HMC run leave out no action: the Rational action and the Standard
  action on the even sites now report their solves and iterations too (a multi-shift solve is
  one solve, a pole solved on its own one).
- `the_work_of_a_trajectory_is_counted_alike_on_both` failed on an RTX 3080 since 0.9.0: the
  CPU and the device took 5 iterations and some CG restarts more or fewer (11 applications of
  D†D, 1.26e-3 of the fine work, above the test's 1e-3). The test now asks what does not depend
  on the solvers: the gauge work and the forces equal, the fine work equal up to whole
  applications of D†D, the vectors to 1e-3. A force counted twice on the device fails it.
- With levels below the coarse lattice, the bootstrap of the CPU now takes them from its second
  round on, as the device has done since 0.4.1 in HMC and since 0.5.0 in the propagator runs: the
  test vectors of the two backends had drifted apart from the third round on (4³×8, three rounds
  and `MultiGrid_Level2`: 188 against 192 coarse applications for a right-hand side).
  `tests/cuda_bridge.rs` compares the two with three rounds and a level.
- The Rational action refuses `Solver.precision : mixed`, `Solver.number_of_initial_guess` and
  `Fopr.neff_alpha` when the file is read, and every action a `Solver.Chebyshev` section
  without `preconditioner_type : Chebyshev`; they were ignored (the Rational action since
  0.1.0: the same iterations and plaquette with and without them).
- The `# cost` lines of HMC with the domain-wall multigrid count the GCR iterations of a solve
  that stalled and of the attempts after it (P made again, a bootstrap, CG); a stalled
  attempt counted none, on the CPU and the device.
- A coarse operator built with a right factor (P† D C_PV⁻¹ P, the lexical domain-wall
  multigrid's `RightPreconditioned`) refuses `mult_dag`: its adjoint is not Γ5 D_c Γ5, and
  `mult_dag` gave a wrong one (13% off in ⟨y, D_c x⟩ against ⟨D_c† y, x⟩ at c = 0). No program
  applied it; with levels or CGNE on that coarse operator it would have been wrong.
- A Bridge++ coefficient file whose first pole is not the smallest is refused when it is read:
  the multi-shift CG stops on the residual of the first pole, so the others would have been
  left unconverged. Bridge++'s files and the computed coefficients have the poles in
  increasing order.

### Corrections to earlier releases

- 0.9.0 said the CPU and the device count every kind of a trajectory and of a multigrid solve
  alike. `tests/cuda_bridge.rs` compares a clover RHMC trajectory and a clover multigrid solve
  without its setup; domain-wall fermions are counted differently by design (the 0.9.0 bullet
  on the fifth dimension), and the Wilson operator, domain-wall trajectories and the setups of
  the multigrids are not compared.
- 0.9.0 called the work report complete. Open: the face exchanges are not counted, and the
  Jacobi sweeps of |H|⁻¹ are counted as six, an estimate (TODO 22).
- 0.9.0: the momenta, the proton and the three-point functions are for Wilson and clover
  fermions; a domain-wall file with them is refused when it is read.
- 0.7.0: of the Wilson and clover HMC on the device, `Even_odd` is for the Standard action and
  the Ratio of Wilson fermions; Rational is `Lexical` only, and the even-odd Ratio of clover
  fermions is not written (refused on the CPU too).
- 0.5.0 said every option of the domain-wall files does the same on both backends; the
  bootstrap with levels below the coarse lattice did not (fixed above).
- 0.3.0 said every trajectory prints the cost of each fermion action; the Rational action and
  the even-odd Standard action printed none (fixed above).

## 0.9.0 (2026-10-25)

Measurements beyond the zero-momentum mesons, and a work report that counts everything. Meson
correlators at momenta and the proton correlator give Bridge++'s numbers (1008 values that no
Bridge++ test checks, printed by a driver linked to Bridge++); connected three-point functions by a
sequential source through the sink, for mesons and the proton, satisfy the Ward identity of the
conserved vector current to 1e-15. All of it in the parameter files (`Measure.momenta`, `proton`,
`three_point`; examples/clover_measurements.yaml), on the CPU and the device. The work report now
counts the gauge field and the fermion forces (a clover RHMC trajectory: 3.6e9 Flop of `Gauge`,
2.0e9 of `Force`, 2.8e10 of fine operators) and the setup of the multigrids, and the CPU and the
device count every kind of a trajectory and of a multigrid solve alike.

- Fixed (found by a code review): domain-wall parameter files accepted `Measure.momenta`,
  `proton` and `three_point` without computing them, and the header said they ran; they are now
  refused when the file is read. `Measure.momenta` took the phase origin of quark 1 for every
  pair; quarks with their sources elsewhere are now refused for it. With `[0, 0, 0]` among the
  momenta the proton at zero momentum was printed twice. The device's domain-wall force counted
  its two γ5 passes, which the CPU's does not.

- Fixed: the work report counted different Flop for the same solve on the CPU and the device
  (a clover even-odd solve: 1.36e9 on the CPU, 2.97e9 on the device). The CPU did not count the
  site blocks T and T⁻¹ of the even-odd solves (now `count_site_block`, Bridge++'s
  Nc Nd (2 + 48 Nc) as the device); the device counted its vector operations over the padding
  of the last block of 32 sites (now the lattice reals only). The CPU, the SIMD layout and the
  device give the same count; `tests/cuda_bridge.rs` checks the Schur complement of the Wilson
  and clover operators to be counted alike.
- The work report of the CPU counts the fifth dimension of domain-wall fermions (the factor
  b − c Y, which the hops recompute on each of their eight neighbor terms, C⁻¹ by substitution, Neff's Q,
  `combine`) and the copies of `select` and `assign`. A domain-wall solve on the CPU now reports
  its arithmetic (4.5e9 Flop for a column of a 4³×8×8 CG solve, 1.7e9 before); the device counts
  its dense Ls × Ls products instead (2.8e9), so the two differ by design (USAGE).
- The work report is complete: two kinds of work more, `Gauge` (plaquettes, the gauge actions
  and forces, stout and APE smearing and the chain rule, the algebra of links and momenta in HMC,
  the clover blocks) and `Force` (the hop force of the three fermions, the clover insertion, its
  leaves and the log det insertion), and the setup of the multigrids (block and dense inverses,
  |H|⁻¹, the bases and the levels), the CPU's level V-cycle, SAP's block operations and the
  even-odd restriction on the CPU, copies, casts and γ5 counted. One formula for each operation
  where both backends do the same arithmetic (`gauge::count`, `hmc::count`,
  `multigrid::count`). A clover HMC trajectory now counts 3.6e9 Flop of `Gauge` and 2.0e9 of
  `Force` beside 2.8e10 of fine operators (none before). The device's clover operator counts the
  2 Nc Nd additions of its term and the bytes of its blocks, as the CPU. `tests/cuda_bridge.rs`
  compares every kind of a trajectory and of a multigrid solve on the two backends; the test
  fails with one count taken out.

- Meson correlators with momentum (`measure::meson_correlator_with_momentum`): the sink weighted by
  e^{+i p·(x − x0)}, p = 2π n / L, as Bridge++'s `meson_momentum_correlator`. Checked against
  Bridge++'s numbers (PS, V1–V3 at ten momenta, three flavor pairs of clover propagators:
  960 values, which no Bridge++ test checks, printed by a driver linked to Bridge++). The
  `measure` module is split into `source` and `meson`, its correlators unchanged to the last
  bit.
- The proton correlator (`measure::proton_correlator`): ε_abc (u_a^T Cγ5 d_b) u_c with
  C = γ4γ2 and a projection Γ, as Bridge++'s `proton_correlator`, with an optional momentum.
  Checked against Bridge++'s numbers (Γ = 1, γ4 and (1 + γ4)/2; u and d of different masses and
  of one: 48 values, which no Bridge++ test checks).
- Connected three-point functions by a sequential source through the sink
  (`measure::sequential_source`, `current_insertion`, `conserved_charge`), for any sink that
  gives its contraction and the derivative of it by the propagator the current acts on (trait
  `Sink`; `MesonSink`, `ProtonSink` with a projection Σ w Γ and the current on u or d). Bridge++
  has none, so they are checked by the conserved vector current of the Wilson and clover
  operators: its charge does not change between source and sink and jumps there by the number of
  quarks times the two-point function (1 for the meson, 2 for u and 1 for d in the proton), to
  1e-15 on a random configuration with u and d of different masses; and by the sequential source
  through the current with momenta at the sink and the current (to 1e-15).
- In the parameter files, `Measure` takes `momenta`, `proton` and `three_point` (`t_sink`,
  `sink`, `current_on`, `currents`, `momenta`); see USAGE and
  `examples/clover_measurements.yaml`. Through the program the mesons at momenta and the proton
  give Bridge++'s numbers, and the conserved charge of the three-point functions its Ward
  identity, for a meson sink with the current on u and a proton sink with it on d. The
  sequential source is solved by the solver, multigrid and backend of the file.

## 0.8.0 (2026-10-25)

The device does every fermion on one GPU or several, now with the Wilson and clover multigrid.
A clover propagator with the multigrid (examples/clover_mg.yaml, 4³×8) takes the CPU's 7
iterations and gives its correlators, in 0.26 s on the GPU against 2.7 s on two CPU threads; HMC
with the multigrid gives the CPU's plaquettes and ΔH. Wilson and clover operators and their
multigrid on several processes give the result of one (P and the test vectors bit for bit, the
same iterations). Parameter files are unchanged; on the device the Wilson multigrid refuses its
`levels` and `precondition_diagonal` when the file is read. In the library, the Wilson
multigrid, SAP and `OnParity` are generic over a backend (`WilsonMultigrid<B>`, `Sap<B, V>`,
`OnParity<.., P>`); `Multigrid` stays the CPU's type.

- The Wilson and clover multigrid on the device, for propagators and HMC
  (`preconditioner_type : MG` with `backend : cuda_bridge`), on one GPU or several: P made from
  the test vectors on the host by the CPU's code and kept on the device folded in spin (a vector
  of one chirality has spins 2, 3 equal to ± spins 0, 1, so the domain-wall folding serves with
  Ls = 1), the coarse operator made on the device by one function for all three operators
  (`coarse::coarse_blocks`), SAP on the device (the block operator an instance of the hop kernel
  with a `BlockCut`, the block minimal-residual steps with sums by a fixed tree), the cycle in
  single or double precision, on the even sites for an even-odd solve. The setup and the cycle
  are written once over a backend (`WilsonMultigrid`, `MultigridBackend`: `WilsonOnCpu`,
  `WilsonOnDevice`), and so are SAP (`Sap`, `SapBlocks`), the cycle on one parity (`OnParity`
  over `SplitParity`) and the kept test vectors of HMC (`MultigridSetup::cycle_on`); the CPU's
  results are those of before to the last digit. We checked that the device takes the CPU's iterations
  (clover_mg.yaml: 7, 0.26 s against 2.7 s on two CPU threads) and gives its correlators, that HMC
  with the multigrid gives the CPU's trajectory, and that on several processes P and the test
  vectors are those of one bit for bit and FGMRES takes the same iterations. Refused on the device so far:
  the levels below the coarse lattice and `precondition_diagonal` of the Wilson multigrid.
- Fixed: the Wilson and clover multigrid with even-odd solves (`coarse_even_odd`, set by an
  even-odd solver) prepared its coarse operator for solves on the even coarse sites only
  before the setup iterations, so with any (the default is 4) the coarse solves ran on the
  whole coarse lattice. Now the coarse operator of the last setup iteration is prepared too;
  even-odd multigrid runs on the CPU change at the level of the coarse solves (the outer
  iterations stayed the same in the tests).

- Wilson and clover fermions on several GPUs: the operators, their even-odd blocks, the solves
  and HMC (Standard, Ratio, Rational; the clover term and its force on extended links), each
  process with its GPU, the result of one GPU bit for bit (checked up to 16 ranks with
  `LocalComm`). The Wilson and clover operators are now the hop kernel of the domain-wall
  operator, specialized (`hop_kernel` with `FourD`, `Clover`), so they take the interior and
  surface parts of several processes; `wilson_interior_kernel` and `clover_dslash_kernel` are
  removed. On the GPU at 16⁴ the time is that of the old kernels within 2%, the results the same
  to the last bit.
- The sums of a neighbor term of the hops are explicit fused multiply-adds in a fixed order (`c_macc`,
  `spin_reconstruct_add`, the third row of a link, the clover blocks): nvcc chooses which `a b + c` to fuse
  kernel by kernel, which made the surface of the Wilson operator differ from one process in the
  last bit. Results change at the rounding level; the CG on several processes may take a few
  iterations in a thousand more or fewer than on one (its sums go in another order).
- `su3_reconstruct_row3` and `c_mult`, unused (and the former wrong in one term), are removed.

## 0.7.0 (2026-10-24)

Wilson and clover HMC on the device, and every run reporting the work it did. Bridge++'s
test_HMC_Clover_RHMC_Nf2p1 (Ratio, Standard and Rational clover actions on stout links) now runs
on the GPU and gives the trajectory of the CPU and of Bridge++ (plaquette 0.627668186553636;
Bridge++ 0.627668186553629). Each solve and trajectory prints Flop, GFlop/s and Flop/byte by kind
of work, for a roofline estimate: a 16⁴ domain-wall trajectory on the GPU runs its fine operator
in single precision at 2.38 Flop/byte, 1570 GFlop/s in all. Parameter files are unchanged; the
library's public interface is narrower (a breaking change for code using its internals).

- Every solve and trajectory reports the work it did: Flop, GFlop/s and Flop/byte, split into the
  fine operators, the coarse operators, restriction and prolongation, and vector operations, in
  single and double precision (`src/meter.rs`). Each operator application and vector operation
  counts itself where it runs, as QUDA counts its kernels; the bytes follow QUDA's convention, so
  the intensity is an estimate for a roofline. A count costs about 3 ns on the host. The ad hoc
  GFlop/s of the domain-wall solve lines is replaced by it.

- HMC with Wilson and clover fermions on the device (`Main.backend : cuda_bridge`): the Standard,
  Ratio and Rational actions, Lexical or Even_odd, on one process. The clover term, its inverse and
  ln det T are made from the links on the device (`fermion/clover_links.cuh`; the clover operator
  no longer builds them on the host), and its force too. The clover force sums the insertions of
  all pairs before walking the leaves once, so a rational action walks them once instead of once
  a pole, on the CPU as on the device (`ForceOp::clover_derivative` takes weighted pairs; a
  breaking change for code implementing `ForceOp`). `Rational` is generic over the links.

- The public interface of the library narrowed to what programs and users are meant to use:
  1151 public items and 608 public fields became 893 and 478; the rest is `pub(crate)`, so the
  compiler reports what nothing uses. Internal pieces (site arithmetic helpers, the parallel
  loops, the force kernels of HMC, the steps of the multigrid setup, the kernel argument
  structures of the device) are no longer exported; parameter files and programs are unchanged.
  This is a breaking change for code that used those internals.
- What the narrowing showed unused, removed: `gauge::paths::path_product`, the chiral split and
  join of spinors, two pairs of `len`/`is_empty`, `HalfSpinor`'s conversions to and from reals;
  earlier the leftovers of the refactors (`on_several_processes`, `ColorMatrix::REALS`, ...).
- Every CUDA grid-stride loop goes through `GridStride` (in `size_t`); the same time as the
  hand-written loops.

## 0.6.0 (2026-10-24)

Domain-wall fermions on several GPUs: the propagators (with the multigrid, its levels and every
coarse solver), the eigensolvers and HMC (with stout smearing and the multigrid), each process
with its GPU, the operators giving the result of one GPU bit for bit. The eigensolvers and
pseudospectra on the device. Parameter files are unchanged; `Main.grid_size` now applies to
`backend : cuda_bridge` for domain-wall fermions. New feature `nccl`.

- Several GPUs for domain-wall fermions (`ruttice-mpi` with `cuda-bridge`, one GPU a process):
  the hops pack the faces of the local lattice into half spinors (`fermion/hops.cuh`, `CommInfo`),
  which travel while the interior is computed, the surface summed in the order of one process,
  so the operators give one process's result bit for bit; the reductions of the fields on the
  device are summed over the processes. Stout smearing, its chain rule, the gauge force and
  action and the fermion force read an extended field of links (`gauge/stout.cuh`, extended by one
  or two layers, corners included, as `gauge::paths::Extended`). The faces travel by NCCL
  (feature `nccl`) or through the host (`backend::cuda_bridge::exchange`), NCCL where every process
  can have it. Propagator solves without the multigrid, eigensolvers, pseudospectra and HMC
  without the multigrid on several processes; checked against one process with `LocalComm`
  (up to 16 ranks on one GPU) and with two MPI processes (CG, mixed CG, eigenvalues, the HMC of
  a smeared Ratio action with α: the same iterations and ΔH).
- The multigrid of domain-wall fermions on several GPUs, for the propagators and HMC: the
  aggregates within a process, the coarse operator probed across the cuts (the faces of the
  probing vectors exchanged), its hops reading ghost sites filled by an exchange of the faces of
  the coarse field before each application (`coarse_pass_kernel` with a ghost field), the coarse
  fields summed over the processes. P, the coarse operator and its applications are those of one
  process bit for bit; with two MPI processes the propagator and HMC take the same iterations.
  The levels below the coarse lattice too: each level a lattice cut as the one above (a
  super-block within a process), its operator probed through ghosts with colors by the global
  coordinates, the last level gathered over the processes and inverted whole on every GPU; bit
  for bit those of one process. The exact adjoint of the second factor (a `Coarse_Solver_PV`
  other than MINRES) too: the links of the ghost sites exchanged once at setup, their conjugate
  transposes made on the host. Checked with two MPI processes on the GPU and on the CPU, whose
  multigrid of domain-wall fermions (levels included) also runs on several processes: the same
  iterations as one process.

- The eigensolver files on the device (`Main.backend : cuda_bridge`): Lanczos and Arnoldi on
  Wilson, clover and domain-wall fermions, every `fermion_mult_mode` and `operator_type` of the
  CPU (`PV_right`, `PV_left`, Neff's α). The run is written once (`app::eigen`), a backend
  supplying its operators and the start vector moved to it; on 4³×8 the CPU and the device take
  the same restarts and agree to 1e-14. The checks of `Main` every device run needs are one
  function (`MainBlock::check_cuda_bridge`).
- Pseudospectra from the eigensolver files: a `Pseudospectrum` section (`points`, `circles`,
  `lines`) adds σ_min(z − A) at each z for the operator of `Eigensolver`, on the CPU and the
  device (`eigen::resolvent_norms`, until now reached only from
  `examples/preconditioned_fov_device.rs`). `examples/pseudospectrum_mdwf.yaml`.
- The CUDA code extracted from Bridge++ but never called (domain decomposition, an older
  transfer and coarse operator, multi-right-hand-side Wilson, APE and plaquette on the device,
  and others; 460 lines) is removed.
- `docs/implementation/`: the architecture, how to write a GPU kernel, every CUDA kernel derived
  line by line, and several GPUs with an evaluation of NVSHMEM.

We have not checked NCCL itself or several real GPUs (the test machine has one GPU, so the
faces went through the host), nor the speed of the exchanges.

## 0.5.0 (2026-10-24)

The domain-wall fermions the same on the CPU and on the device: each algorithm written once,
against traits, a backend supplying operators, fields and kernels (docs/DEVELOPMENT.md, "One
algorithm, two backends"). Every option of the propagator and HMC files for domain-wall
fermions now does the same on both. Parameter files are unchanged; the library's interfaces of
the mixed solvers and of the HMC multigrid setup changed (`DwfMultigridSetup::new` takes an
`MdwfMultigridSettings`).

- The multigrid of HMC has one driver (`hmc::dwf_multigrid::with_solves`): when to set up,
  bootstrap or rebuild, the cache, the retries before CG, and the solves with D (Neff's α by the
  left form and Q) and with D† (Γ5 M Γ5). A backend (`Backend`: `OnCpu`, the device's
  `OnDevice`) supplies the test vectors, P and the coarse parts, and the cycles made of them.
  The CPU gains what only the device had: Neff's α, the levels below the coarse lattice (kept in
  the cache with the coarse operators: `CoarseParts` shared, `PvEoCycle::parts`), and
  `fine_precision : single` (the operators converted with `Mdwf::converted_from`).
- `basis_precision` on both, in the propagator runs and in HMC: `PvEoBasis` keeps P in half or
  single precision (`BasisStorage`); before, the CPU always kept it in half and HMC refused the
  key.
- Mixed precision written once (`fermion::SingleAll`, `fermion::SingleEven` over a backend's
  `SingleOperator`): the CPU gains the mixed CGNE of the propagators (with reliable updates, in
  the SIMD layouts too) and mixed CG with Neff's α on the even-odd Ratio; `SingleMdwf`,
  `SingleMdwfEo` and the device's `SingleCuda` are gone.
- The setup of the multigrid is one for the propagator runs and HMC: the settings of the file
  (`MdwfMultigridSettings`, `MultigridBlock::mdwf_settings`), and the test vectors (from a
  checkpoint or the filter, the bootstrap), P, the levels, the coarse parts and the tops of the
  smoothers by the backend (`MdwfBackend::rebuild`, `cycles`), the same steps on the CPU and the
  device. The propagator runs give the same numbers as before (bit for bit on the device).
- The device's multigrid of HMC with `fine_precision : single` probes the coarse operators and
  takes the tops of the smoothers in single precision, as the propagator runs and the CPU did
  (it probed in double before): on 16⁴ the same iterations, ΔH within 1e-7, the rebuild
  2.75 → 1.64 s. With the cycle's operators converted to single precision, Neff's α is kept
  (`CudaMdwf::converted_from` takes the parameters only).
- The device gains the even-odd Standard action of domain-wall fermions (`TwoFlavorEo` over any
  links; `EvenOddForceOp` without the host links).
- An HMC file with `Main.backend : cuda_bridge` is refused by a program built without the
  feature cuda-bridge, as the propagator files are. Before, it passed the checks of the device
  and ran on the CPU without Neff's α and the levels.
- HMC with APE smearing on a smeared fermion action is refused when the file is read; the force
  needs the derivative of the smearing, which stout has. Before, both builds panicked at the
  first force.

## 0.4.1 (2026-10-23)

Faster setup and prolongation of the domain-wall multigrid on the device. HMC on 24⁴ with stout
links at m 0.001 (one short trajectory, 20 test vectors, levels below): 242 → 203 s, the
setup 141 → 113 s.

- The prolongation P for one vector (`fold_prolong_tiled_kernel`): a block for 32 fine sites, a
  site's threads reading P in 32-byte sectors, the field written whole through shared memory;
  bitwise the same results. `examples/fold_bench`, 24⁴, Ls 8, 20 test vectors: 15.9 → 7.3 ms.
- The bootstrap of HMC takes the levels below the coarse lattice for its coarse solves, from its
  second round on (`device_correction_with_levels`): the second round's vectors 45 → 26 s. In
  the first round they gained nothing and cost 7 s to make.
- The coarse operators are probed with as many columns at a time as a quarter of the free device
  memory holds (between 0.5 and 3 GB; `device_room`), so that P is read once for several: on
  24⁴, P†DP in single precision 6.5 → 4.4 s.
- P made orthonormal on its aggregates by CholeskyQR2 (`fold_orthonormalize_cholesky_kernel`:
  twice the Gram matrix, its Cholesky factor and W R⁻¹, two sweeps over the vectors a pass
  instead of one for every pair), with as many coarse sites per launch as an eighth of the free
  device memory holds (up to 2 GB): the same Q as modified Gram-Schmidt, and P, kept in half
  precision, bitwise the same on 24⁴. Where a pivot is below 1e-12 of its diagonal (nearly
  dependent vectors), Gram-Schmidt does those sites. 24⁴, 20 test vectors (40 columns):
  making P 4.0 → 1.8 s.
- HMC with the domain-wall multigrid does not stop where the multigrid stalls: the solve is
  done again with P and the coarse parts made for the links of now, then after a bootstrap as
  well, each from the solution so far; if it still stalls, CG finishes it (at least 50000
  iterations, whatever the file's limit for the GCR of the multigrid), with a warning. Found on
  a trajectory of length 1 from a quenched 24⁴ configuration at m 0.001 (ΔH 4e9, the links far
  from where P was made), where the sweeps stalled at |r|²/|b|² 7e-11 and the run panicked.
  The same on the CPU.
- CG with Neff's α on the even-odd Ratio on the CPU too, in double precision (0.4.0 had it on
  the device only).
- The note: why Neff's α helps CG more than the multigrid (K^(α) = Q_e⁻¹ K Q_e), over setups S
  and B.

## 0.4.0 (2026-10-23)

The multigrid in HMC. The domain-wall Ratio action over Pauli-Villars fields solves with the
multigrid on the device: D† by the multigrid of D (no second setup), the levels below the
coarse lattice, Neff's α, and the memory to run 24⁴ on the GPU. On 24⁴ with stout links at
m 0.001 (one short trajectory, 5 solves, 20 test vectors, levels below) the multigrid takes
242 s with its setup (141 s), mixed CG on the even-odd Ratio 264 s at α 0.6 and 301 s at α 1;
the solves alone 63 s against 264 s. ΔH the same.

- CG on the even-odd Ratio takes `Fopr.neff_alpha` on the device: with K^(α) = Q_e⁻¹ K Q_e,
  (K†K)⁻¹ = Q_e ((K Q_e)†(K Q_e))⁻¹ Q_e, CG on the normal equations of K Q_e
  (`fermion::AfterQ`, `TwoFlavorRatioEo::with_neff`), mixed precision too; the action and its
  force are those of K. 24⁴, stout, m 0.001, mixed CG: 40912 → 31996 iterations, 301 → 264 s
  at α 0.6, ΔH the same to six digits. On the CPU refused.
- HMC with the domain-wall multigrid on the device takes `Fopr.neff_alpha`: the solves with D
  are those of D^(α) = D Q in the left form (Ã_L^(α), as in the propagator runs), x = Q x^(α),
  with the setup, P and the coarse operators of D and the smoother on the range of the left
  form; the solves with D† are unchanged (D^(α)† = Q D†). Also for the even-odd Ratio. On 24⁴ (stout, m 0.001, 20 test vectors, levels below) α = 0.6 gives the
  same ΔH as α = 1 and about the same iterations (362 against 356), as α does in the
  propagator runs. 20 test vectors are the fewest that converge there (16 stagnate, also
  filtered from 24 or with the left vectors Ã y in P): setup 141 s, solves 63 s, 19.1 GB.
- HMC with the domain-wall multigrid on the device takes the levels below the coarse lattice
  (`MultiGrid_Level2` and on, `levels_for_pauli_villars`), made with P and kept with the
  coarse parts (`DeviceParts`). On 24⁴ with stout links at m 0.001 (24 test vectors, levels
  with super-blocks 2 and 3) a correction takes 46–67 applications of the coarse operator
  instead of 2000–2900, and the solves of a short trajectory 61 s instead of 840 s. With 16
  test vectors the solves of D there stagnate, levels or not: P lacks the lowest modes.
- The solves with D† take less device memory: the preconditioner of `adjoint_by_gamma5`
  applies X_PV† to its fields directly (the right-hand side of Ã for a source with nothing on
  the odd sites) and makes its fields once, and the sweeps of `two_solves_half` reuse one work
  field. On 24⁴ the peak of HMC went from 22.9 to 20.7 GB (24.1 to 21.9 GB with what the
  memory pool keeps); iterations and ΔH unchanged.
- HMC with the domain-wall multigrid solves with D† by the multigrid of D: flexible GCR on K†
  (K = C_e⁻¹ S) preconditioned by C_e† Γ5 M Γ5, M the cycle of Ã (`fermion::adjoint_by_gamma5`).
  For Möbius fermions D† Γ5 D⁻¹ Γ5 = Γ5 (1 − c [Y, W] D⁻¹) Γ5 (the MG note, "Solving with
  D†"). The cycle of Ã† on the P of Ã, its coarse operators and the top of its smoother are
  gone: GCR(2) now converges where the old dual cycle needed GCR(8) or stagnated (16⁴, stout,
  m 0.01, one short trajectory: 313 iterations in 60 s, against 306 iterations of GCR(8) in
  73 s; the rebuild 24 → 15 s; ΔH the same), and on 12⁴ with stout links at m 0.001, where
  the old dual cycle did not converge, a solve takes 10–20 iterations of GCR(8). On 24⁴
  (m 0.01, GCR(2), 16 single-precision test vectors) a short trajectory takes 174 s and
  20.5 GB on the GPU.
- HMC with the domain-wall multigrid on the device takes less memory: the test vectors are
  kept on the host between the solves (`DeviceSpinor::stash`) and on the device only while P
  is made or the bootstrap runs, and the cycle is made for each solve on the even sites and
  dropped after it. On 24⁴ (stout, m 0.01) HMC went from out of memory on the GPU to fitting.
- The examples on the device only (`dminus_cost`, `dual_basis`) need the feature
  `cuda-bridge`, so that `cargo check --all-targets` passes without it.
- `examples/hop_gemm_bench`: the even-odd hop of the Möbius operator on the device alone, its
  time and checksums.

## 0.3.2 (2026-10-21)

Faster device kernels for the MDWF multigrid; no new features and no change to parameter
files. Some kernels add in another order, so the last digits, and at times an iteration or
two, move. On the GPU (24³×48, m 0.001, a point-source
propagator of 12 columns, setup included): 584 → 401 s, the setup 311 → 207 s, the solves
251 → 170 s, the same iterations.

- `cuda_bridge` multigrid: the restriction P† reads P coalesced (`fold_restrict_tiled_kernel`):
  a block for each coarse site reads the P of two fine sites at a time in 16-byte words into
  shared memory, and the fine spinors folded by chirality, where a thread for each output read
  its own row of P one number at a time (11% of the bandwidth on the GPU). RTX 3080, 16⁴:
  4.64 → 1.31 ms a launch, setup 25 → 21 s, solve 0.6 → 0.5 s, the same iterations; the sums
  are in another order, so the last digits move. The old kernel stays for where the new one's
  shared memory does not fit.
- `cuda_bridge` coarse operator (`coarse_pass_kernel`): the fields at a coarse site and its
  eight neighbors, the same for every row, are read once into shared memory instead of once a
  row, and the matrices two columns at a time in 16-byte words, the eight links of a row read
  before they are used. RTX 3080, 16⁴: 82.5 → 62.6 µs a pass with the hops, DRAM 62 → 82%,
  instructions −42%; the coarse dimension must be even (it is twice the test vectors).
  A pass without the hops is a kernel of its own, without the registers of the unrolled links
  (on the GPU those passes had become 18% slower): RTX 3080, 70 → 44 registers, 19 → 16 µs.
- `cuda_bridge`: `hop_split_kernel` in single precision runs two blocks an SM (128 registers,
  no spill, where nvcc chose 168): RTX 3080, 16⁴, 1.9–2.1 → 1.5–1.6 ms a launch, DRAM 66 → 88%.
- `cuda_bridge`: |H|⁻¹ of the coarse blocks (`blocks_abs_inverse_gamma5_rounds_kernel`) by the
  cyclic Jacobi method in rounds of disjoint pairs at once, with H in shared memory, where the
  pairs went one at a time with H and V in global memory (3.8 s per launch on the GPU, 1.15 TB of
  DRAM traffic). RTX 3080, 16⁴: 0.70 → 0.10 s per launch. The old kernel stays where the shared
  memory does not fit. Where H and V both fit (the GPU and the A100 at a coarse dimension of 64,
  not the RTX 3080), V is in shared memory too: on the GPU the kernel with V in global memory
  had 6% of its warps active, waiting on V.
- `cuda_bridge`: the coarse operator with the hops at most 85 registers (`__launch_bounds__(256,
  3)`; CUDA 13 gave 128 for sm_80, 24% warps active on the GPU), and the restriction copies P to
  shared memory with `cp.async`, its copies in flight while the fine fields are folded.
- `cuda_bridge`: the kernels of P read the entries of their geometry (γ5's columns and signs,
  the blocks) without an index known only at run time, which had put the whole kernel argument
  on the stack (a 96-byte frame and 0.5 GB of local loads a launch of the restriction on the
  GPU); the prolongation reads P a complex number at a time. RTX 3080, 16⁴: restriction 1.29 →
  1.15 ms, prolongation 2.93 → 2.85 ms; the results the same bit for bit.
- `cuda_bridge` multigrid: the restriction to the levels below the coarse lattice takes a warp
  for each output instead of a thread (`level_restrict_kernel`); on the last level that was a
  single block. RTX 3080, 16⁴ with two levels below: 187 → 11 µs a launch on that level, the
  setup 32 → 25 s, the solve 0.7 → 0.6 s, the same iterations; the sums are in another order,
  so the last digits move.
- Corrections to 0.3.0: the double-precision `hop_gemm` at Ls 8 runs blocks of 128 threads
  (192 is the bound of its launch), three an SM with 168 registers where two fitted with 255.
  On the GPU (24³×48) it is 18% faster, a double CG iteration 31.0 → 28.0 ms. The stout
  smearing on the device saves nothing there yet: the CPU smeared in about 2 s (the 11.7 s
  that was the reason came from a run under nsys).
- Example `correction_exactness` (CPU): how exact the factorized coarse correction is on the
  vectors its prolongation is made from, for the right form, the left form and the dual
  correction, and GCR(2) on Ã_R with the cycle against Ã_R† with the dual cycle.
  `preconditioned_fov_device` prints, for the leftmost vector of the field of values, what the
  cycle does to it at several coarse tolerances.
- MG note: the timings again at 6d5bf18 on the GPU (mass scan, point-source propagators), the
  results in the order of the abstract, the implementation in an appendix.

### Known issues

- The dual multigrid cycle for Ã_R† (used by the HMC multigrid for the normal equations) did
  not converge in GCR(2) on the 12⁴ test configuration, setup S, m 0.001, where the cycle for
  Ã_R needs 23 iterations (`examples/correction_exactness`); being investigated. Propagators
  use the cycle for Ã_R or Ã_L and are not affected.

## 0.3.1 (2026-10-21)

- ILDG files are written with the record `ildg-data-lfn` (the logical file name, here the
  file's name), which the ILDG format asks for: Grid's reader refused our files without it.
  Files written before can still be read by Ruttice and QUDA; for Grid, write them again.

## 0.3.0 (2026-10-20)

**Fixed: the known issue of 0.2.0.** The domain-wall multigrid on the GPU gave different last
digits from run to run on large lattices: a race in the Jacobi kernel of |H_xx|⁻¹ (threads of
different warps for blocks of dimension above 32, without a barrier before a_pq was
overwritten). Runs of the same program now agree to the bit on the GPU too.

### Changes that affect existing parameter files or results

- HMC files: the multigrid of an action is the `MultiGrid` section, as in the propagator files;
  what only HMC has is in `MultiGrid_HMC`. **`Solver.MultiGrid` is refused** with where its keys
  went (`number_of_setup_iterations` is `Setup.bootstrap_number_of_rounds`; the Wilson
  multigrid's `Setup.seed` is 21 by default, 1 before). The domain-wall smoother is
  `MultiGrid.Smoother`, not `Solver.Chebyshev`; `number_of_test_vectors` counts the columns of P
  as in the propagator files. What HMC does not have yet is refused rather than ignored.
- Propagator files, `Solver.precision : mixed` (CGNE on `cuda_bridge`): one CG in single
  precision with reliable updates in double precision. `convergence_criterion_squared_inner` is
  now the fall of |r|² after which the solution and residual are made again in double precision
  (1e-2), no longer the tolerance of an inner CG (1e-10).
- The default smoother of the domain-wall multigrid is Chebyshev 8 steps on [hi/10, hi] (was 5
  on [hi/30, hi], with which stout-smeared 12⁴ solves at m = 0.001 stagnated). M5 = 1.8 without
  smearing takes 12 steps on [hi/30, hi]; the example files say so.
- `cuda_bridge`: stout smearing of the propagator runs is done on the device; the links agree
  with those of the CPU to rounding, not to the bit. The coarse operator kernel sums in
  another order than in 0.2.0, so the multigrid's results move in the last digits (the
  iterations the same or within one).
- The CUDA kernels are compiled for the architectures 80 and 86 by default (A100, RTX 30
  series); `RUTTICE_CUDA_ARCH` takes a cmake list. It was 86 only.
- Precisions are read in their usual spellings, in any case (`single`, `float`, `f32`, `FP32`,
  `double`, `f64`, `FP64`, `half`, `f16`, …).

### HMC

- HMC on the device (`Main.backend : cuda_bridge`): links, momenta, integrator, gauge actions,
  stout smearing and its chain rule, and the domain-wall Ratio action with its solves and force;
  the links cross over only for the flow and to be saved. Bridge++'s
  test_HMC_Domainwall_Nf2_PV gives the trajectories of the CPU.
- The even-odd ratio of two flavors over two Pauli-Villars (or Hasenbusch) flavors
  (`hmc::TwoFlavorRatioEo`, as Bridge++'s `Action_F_alt_Ratio_eo`), Wilson and domain-wall, on
  the CPU and the device. Bridge++'s test_HMC_Wilson_Nf2_alt_eo_ratio agrees to 1e-11.
- The domain-wall multigrid in HMC, on the CPU and on the device, for the Ratio action on all
  sites and even-odd; kept as a cache from solve to solve and rebuilt when the iterations grow
  (`MultiGrid_HMC.rebuild_iteration_growth`); the cycle in single precision on the device
  (`fine_precision : single`). D† x = b through Ã† for the force solves.
- Mixed precision for the domain-wall actions (`Solver.precision : mixed`), on the CPU and the
  device: the energy and force of CG in double precision.
- Every trajectory prints what the solves of each fermion action cost (solves, iterations,
  seconds, multigrid setups and reuses). `HMC_General.reversibility_checks`.
- The gradient flow (`gauge::flow`, Lüscher's RK3): t0, the energy density and the
  topological charge, as Bridge++ and checked against its tests; measured during HMC
  (`GradientFlow`) and by `ruttice-flow` / `ruttice-flow-mpi`, with the error by Wolff's
  Γ-method (`numerics::gamma_method`).
- The force of the plaquette action is faster (staples walked site by site), same numbers.

### Propagators and solvers

- Eigensolver files: an `Eigensolver` section prints eigenvalues of the fermion operator with
  the keys of Bridge++ (IRLanczos, IRArnoldi; D, D†, D†D, DD†, H; the four orders; Chebyshev).
  Bridge++'s `Eigensolver` test agrees to 1e-13. CPU only.
- The whole domain-wall multigrid is on the device, levels below the coarse lattice and the
  exact adjoint of the Pauli-Villars coarse operator included, and in the library
  (`backend::cuda_bridge::multigrid`) for any program.
- `Main.verbose_level : Detailed` prints the residual history of GCR.
- The Chebyshev filter of the test vectors no longer overflows in single precision (it
  panicked on stout-smeared links).

### Performance

On the GPU, 24³×48, Möbius m = 0.001 with stout links, a point-source two-point function (12
columns): the multigrid 584 s with its setup, mixed CGNE 804 s, double CGNE 1333 s.

- Device hop kernel: two blocks of 256 threads an SM in single precision (128 registers; sm_80
  gave 168), the field it is subtracted from read early, the matrix of Neff's α folded into
  the next hop. GPU mixed CGNE at α = 0.6: 83.1 → 59.1 s. In double precision blocks of 192
  threads with the neighbor terms one at a time (168 registers instead of 254).
- Device multigrid: the coarse operator kernel reads a row per warp (3.6 → 1.1 ms an
  application on an RTX 3080); work fields from the stream-ordered memory pool; the Gram
  matrix in one pass; the coarse operators made on the device; reductions finished on the
  device; the Chebyshev filter and smoother steps and the filter's last hop fused.
- CPU: Neff's α inside the even-odd sweeps, CGNE on 12⁴ 87 → 42 ms an iteration (Bridge++'s
  core code: 82 ms on the same i9-12900, the same iterations and correlator); the coarse
  operator build 6.0 → 3.7 s (8⁴ benchmark).

### Analysis tools

- `eigen`: Krylov-Schur Arnoldi for non-Hermitian operators, the complex Schur form,
  shifted and shift-invert transforms, smallest singular values and resolvent norms
  (ε-pseudospectra); the orders, tolerances and thresholds of Bridge++ for Lanczos.
- `preconditioned_fov` and `preconditioned_fov_device`: the field of values of Ã and of Ã M,
  their eigenvalues with condition numbers (`--arnoldi`), pseudospectra (`--pseudo`), the
  smoother and coarse correction apart (`--parts`).
- `ruttice-low-modes` (feature `cuda-bridge`): the lowest singular values of the even-odd
  Pauli-Villars operator and their chirality; `--coherence` (Lüscher's local coherence),
  `--fov`.
- `examples/smeared_ildg`: a configuration stout-smeared as a run does it, written as ILDG.

### Documentation

- `docs/mg_background/MDWF_MULTIGRID_NOTE`: the domain-wall multigrid, its construction and
  results. `docs/CONVENTIONS.md`: the notation against Brower-Neff-Orginos, Kanamori et al. and
  Bridge++. `docs/TODO.md`: what is known and not done.
- The README asks users to cite Bridge++; it and `docs/DEVELOPMENT.md` say the comparisons with
  Bridge++ are ours. `cargo test` finds the Bridge++ test configuration in `examples/`.

### Known issues

- Mixed CGNE on 24³×48 at m = 0.001: |Dx−b|² ends at 5e-17–3e-16 for a target of 1e-18;
  the correlator is 2e-7 from that of the multigrid. Use double precision where the true
  residual matters. QUDA's sloppy CG shows the same.
- Bridge++'s even-odd domain-wall HMC tests test_HMC_Domainwall_Nf2_PV_alt_eo and _nosmr (8⁴)
  end 7e-6 and 1e-5 from their plaquettes while the lexical ratio agrees to 1e-11; not
  understood (`#[ignore]` with the numbers).
- Running out of device memory panics.

## 0.2.0 (2026-10-14)

Known issue: on the GPU, the domain-wall multigrid on large lattices (28^4, 24^3x48) gives
different last digits from run to run of the same program, from the first round of the
bootstrap on; not on 12^4, and not on an RTX 3080. Not understood yet. (Fixed in 0.3.0: a race
in the Jacobi kernel of |H_xx|⁻¹.)

- `backend : cuda_bridge`: Wilson, clover and domain-wall propagators on an NVIDIA GPU with
  the CUDA kernels extracted from Bridge++ (feature `cuda-bridge`), in double, single and
  mixed precision, several right-hand sides in one launch, optionally TF32 on the tensor cores.
  The domain-wall multigrid is on the device with its setup (the filter, the bootstrap, P, the
  coarse operators and their solves). Not on the device: the multigrid of Wilson and clover
  fermions, HMC. On the GPU, large lattices gave different last digits from run to run: not
  understood yet.
- The domain-wall multigrid of the CPU: single precision above the coarse lattice
  (`MultiGrid.fine_precision`), P in half precision (`F16`, with F16C where the processor has
  it), the coarse operators built from the operator itself a few columns at a time; less
  memory (start vectors drawn on the even sites, scratch fields made when needed, test vectors
  dropped once the cycle is made). One coarse correction and one cycle for the CPU and the
  device (`Correction`, `TwoGrid`).
- `app::mdwf` reads the gauge field in the format `gauge_config_type_input` names; it read
  Bridge++ text only.
- `fermion::PvRatio`: the Pauli-Villars preconditioned operator on the even sites for any
  operator with even-odd blocks; `fermion::solve_even_odd` for any kind of field.

## 0.1.0 (2026-10-13)

The first tagged version.

### What is in it

- **Fermions.** Wilson, clover and Möbius domain-wall operators, on all sites and in
  even-odd form; fields in the usual layout or in blocks of 2, 4 or 8 sites for SIMD; on one
  process or on several (MPI).
- **Solvers.** CG, BiCGStab, FGMRES, GCR, MINRES, multi-shift CG; mixed precision.
- **Multigrid.** For Wilson and clover fermions (SAP or GMRES smoother), and for domain-wall
  fermions on the even sites (the Pauli-Villars preconditioned operator, a factorized
  coarse correction, Chebyshev smoother, levels below the coarse lattice). The coarse
  systems are solved on the even coarse sites.
- **Measurements.** Meson two-point functions in fourteen channels for any pair of quarks;
  the pion correlator and the residual mass of domain-wall fermions; point and smeared
  sources; Coulomb gauge fixing; stout and APE smearing of the links.
- **Generating configurations.** HMC with the plaquette and rectangle gauge actions; two
  flavors of Wilson, clover or domain-wall fermions, on all sites or on the even sites;
  ratios to Pauli-Villars fermions; RHMC with rational approximations computed by a Remez
  iteration; leapfrog and Omelyan integrators on several time scales; initial guesses from
  earlier solutions; saving configurations on several processes.
- **Input and output.** Gauge configurations as Bridge++ text and binary, NERSC, ILDG, SciDAC and HDF5.
- **Solvers of HMC.** CG, BiCGStab, FGMRES and GCR for the two-flavor actions, multi-shift CG
  or CG pole by pole for RHMC; Chebyshev and (Wilson, clover) multigrid preconditioners; Neff's
  α for domain-wall fermions.
- **Block GCR** (`Block_GCR`) for domain-wall fermions: the right-hand sides of a solve share
  their directions. On the lattices tried it takes as many steps as GCR and more time.
- **Threads.** `cpu_thread` in a parameter file, or `RAYON_NUM_THREADS`.
- **Compared with the results of Bridge++** (our comparisons; not reviewed by its
  developers): operators, solver iteration counts, correlators, and one trajectory of its
  HMC tests of the actions Ruttice has. The domain-wall multigrid has no counterpart there.

### Changed since the last state of `main` (0.0.1, 2026-10-10)

- **Parameter files.** Solves are described in the sections of Bridge++ only (`Main`,
  `Gauge`, `Fopr`, `Solver`, `Source`, `MultiGrid`, …). The earlier format (`lattice`,
  `[solver]`, `[[quark]]`) is no longer read; what it could say that the Bridge++ sections
  could not has been added to them: `Quark_2` … `Quark_4`, `GaugeFixing`, `Measure`,
  `Output`, the `Exponential` source, Dirichlet boundaries, the `SciDAC` and `HDF5` formats.
  HMC files have the sections of Bridge++'s (`HMC_General`, `Builder_Integrator`, `Action_G`)
  and list their fermion actions as `Action_F_1`, `Action_F_2`, ….
- **Even-odd or lexical is one choice** (`Solver.operator_type : Even_odd | Lexical`), for
  the fine lattice and the coarse lattice of the multigrid alike. `Full` is still read for
  `Lexical`.
- **Names.** In the library the marker of a field on all sites is `Lexical` (it was
  `Full`). Files are named by their role: under `fermion`, every fermion has `mod.rs`,
  `site.rs`, `lexical.rs`, `even_odd.rs`; `lattice/for_sites.rs`; the polynomial
  preconditioners are under `solver/preconditioner`; the tests are named by subject
  (`tests/wilson.rs`, `tests/mdwf.rs`, …) instead of `stage` numbers.
- **Speed of the domain-wall operator.** The even-odd Pauli-Villars operator is five passes
  over the field instead of ten: the factor in the fifth dimension, the inverse of the
  site-local part and the difference with the input are done in the sweeps of the hopping
  term, and large outputs are written past the cache.
- **Speed of the multigrid.** Coarse systems are solved on the even coarse sites (the Schur
  complement of the coarse operator); inner solves no longer compute a first and a last
  residual.
- **HMC.** One driver (`Hmc`); the earlier quenched-only one is gone.
- **Repository.** The study programs of the domain-wall multigrid left `examples/` (tag
  `mdwf-mg-studies`); the working notes are on the branch `notes`.

### Known limits

- No GPU backend.
- The multigrids were developed and measured on 12⁴ and 16⁴ lattices.
- The LIME and HDF5 files have not been exchanged with other programs.
