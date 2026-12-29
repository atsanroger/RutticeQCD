# Usage

The parameter files, the ways of running, and the files of gauge configurations. The
README has the short version and says which solver to choose.

### Parameter files

A parameter file has the sections and keys of a Bridge++ parameter file, in YAML (`.yaml`,
`.yml`) or TOML (`.toml`). Keywords (the values of choices) are read in any case and with or
without `_`: `BiCGStab`, `bicgstab` and `BICG_STAB` are the same. A key that does not exist
is an error when the file is read, with the alternatives; a key that is there but not used
by the run is named in a note (a line `Note` after the parameters). A key that would make the run differ from what the file states (an
HMC Pauli-Villars mass other than 1, a clover coefficient with `fermion_type : Wilson`) is an
error with the key named and the fix.

`ruttice --check FILE` reads a parameter file and says whether it can run, for the number of
processes the file asks for. It needs no GPU and does not read the links, so it runs on a login node
before the job is queued. The exit code is 1 where the file is refused. A gauge configuration that
is not there gives a `[WARN]` line only, since an earlier job may write it. `ruttice --version`
prints the version, the git commit, the features and the compiler flags.

In the log a line that begins with `[WARN]` is something to look at: a solve that did not converge,
a solve of HMC that CG had to finish, faces between processes that travel through the host though
nobody asked for it, or test vectors that were nearly dependent. The last line counts them. `[INFO]`
says what the program chose, as the way the faces travel.

The commented examples show every key ([examples/README.md](../examples/README.md) says where to
begin and which configuration each reads):

| File | What it runs |
|---|---|
| [examples/wilson_pion.yaml](../examples/wilson_pion.yaml) | Wilson fermions, point source, pion correlator |
| [examples/clover_two_flavors.yaml](../examples/clover_two_flavors.yaml) | clover fermions, two quarks, smeared sources, every channel |
| [examples/clover_mg.yaml](../examples/clover_mg.yaml) | clover fermions with the multigrid |
| [examples/mdwf_pv_eo_mg.yaml](../examples/mdwf_pv_eo_mg.yaml) | Möbius domain-wall fermions with the multigrid (and `.toml`: the same in TOML, the multigrid from a file of its own) |
| [examples/mdwf_pv_eo_mg_ls16.yaml](../examples/mdwf_pv_eo_mg_ls16.yaml) | the same at L_s = 16 on the GPU: setup B of the multigrid note, the split basis |
| [examples/mdwf_pv_eo_mg_small.yaml](../examples/mdwf_pv_eo_mg_small.yaml) | the domain-wall multigrid on the GPU on the 4³ × 8 configuration of `examples/`, on one process or two: a check in seconds |
| [examples/hmc_domainwall_pv.yaml](../examples/hmc_domainwall_pv.yaml) | HMC: two flavors of domain-wall fermions over Pauli-Villars, stout links |
| [examples/hmc_domainwall_mg.yaml](../examples/hmc_domainwall_mg.yaml) | HMC: the same action with Möbius fermions, every solve by the multigrid on the GPU |
| [examples/hmc_clover_rhmc_nf2p1.yaml](../examples/hmc_clover_rhmc_nf2p1.yaml) | HMC: 2 + 1 flavors of clover fermions, the strange quark by RHMC |

The sections of a file that solves for propagators:

| Section | What it holds |
|---|---|
| `Main` | `lattice_size`; `grid_size` (processes per direction); `backend` (`cpu`, `simd` or `cuda_bridge`) and `simd_lanes`; `verbose_level` (how much of the solves is printed, see [below](#the-residuals-of-every-step)); `flop_scheme` (`quda`, the default, or `bridge`), whose formulas count the Flop of the report |
| `Gauge` | `config_filename_input` and `gauge_config_type_input` (`Text`, `Binary`, `NERSC`, `ILDG`, `SciDAC`, `HDF5`); `su3_recon` (`auto`, `12` or `18`), how the GPU keeps the links |
| `GaugeFixing` | optional: `gauge_fixing_type : Coulomb` and its parameters (Bridge++'s keys; `iteration_to_reset` a multiple of `interval_of_measurement`, since a reset uses the violation measured at that sweep) |
| `GaugeSmearing` | optional: `smear_type` (`Stout`, `APE`), `rho_uniform`, `number_of_smearing`, `spatial_only`; APE also `convergence_criterion` (1e-15) and `maximum_number_of_iteration` (100) of its projection to SU(3), refused with stout |
| `Fopr` | the fermion: `fermion_type` (`Wilson`, `Clover`, `Mobius`) and its parameters |
| `Source` | `source_type` (`Local`, `Exponential`), `source_position` |
| `Quark_2` … `Quark_4` | Wilson and clover: further quarks, each a `Fopr` and a `Source` |
| `Solver` | `solver_type`, `operator_type`, the stopping rule, `preconditioner_type` |
| `MultiGrid` | the multigrid, used with `preconditioner_type : MG` |
| `Measure` | Wilson and clover: `channels` (`all`, or a list), `momenta`, `proton`, `three_point` |
| `Output` | `file`: Wilson and clover, the table of the correlators; an eigensolver run, the eigenvalues; HMC, a row of numbers for each trajectory |

`Solver.operator_type` says where the system is solved, for the fine lattice and for the
coarse lattice of the multigrid alike: `Even_odd` (the default) solves the Schur complement
on the even sites, and the coarse system on the even coarse sites; `Lexical` solves on all
sites of both. Domain-wall fermions are always solved on the even sites
(`PV_right`, `PV_left`, `Normal_left` choose the form of the operator).

An HMC file has the sections of Bridge++'s HMC files (`HMC_General`, `Builder_Integrator`,
`Action_G`) and, where Bridge++ fixes the actions in the test program, lists them:
`Action_F_1`, `Action_F_2`, … each with its `Fopr`, its level and its `Solver`. `Main`, `Fopr`
and `GaugeSmearing` are the sections of the propagator files. See the two examples.

### The residuals of every step

`Main.verbose_level` chooses what a propagator run prints of its solves, for every kind of
fermion, on the CPU and the device alike. The lines appear while the solver runs.

| `verbose_level` | Outer solver | Coarse solves of the domain-wall multigrid |
|---|---|---|
| `General` (default), `Crucial` | one row per solve | nothing |
| `Detailed` | every step | one line per solve: its iterations and last residual |
| `Paranoiac` | every step | every step |

```text
    c0 s0 GCR step    0: |r|^2/|b|^2 1.000e0
      coarse PV CG on A^dag A + eps: 9 iterations, |r|^2/|b|^2 8.390e-3
      coarse D  BiCGStab: 19 iterations, |r|^2/|b|^2 4.220e-3
    c0 s0 GCR step    1: |r|^2/|b|^2 1.368e-4
```

`coarse D` is the solve of the quark factor and `coarse PV` that of the Pauli-Villars factor. The
coarse lines stand before the outer step they lead to. Each residual is the solver's own, of the
system it works on. With `tikhonov_epsilon` the Pauli-Villars factor is solved by CG on
(A†A + ε) x = A†b, and the residual is that of this equation. With several right-hand sides a line
has one number for each vector the solver still works on, so a converged vector may drop out;
with more than four vectors the line has the largest. The coarse solves of the multigrid setup and
of the Wilson and clover multigrid are not printed.

HMC prints the solves, iterations and seconds of each action after every trajectory. With `Detailed`
it also prints a line for every force and every solve of the domain-wall multigrid, as soon as the
force is there. `Paranoiac` adds |r|²/|b|² before every step of GCR.

```text
    Action_F_1 multigrid made in 152.3 s (new pseudofermions)
    Action_F_1 solve 1: 43 + 56 iterations | coarse D 20 + 21 | coarse PV 12 + 12 | 35.4 s
    Action_F_1 force: |F|^2/2 = 5.3084e6
```

The two numbers of a solve are those of its solves on the even sites, first the one with D† and then
the one with D. The coarse numbers are mean iterations. A force that grows from step to step means
that the integrator is unstable, whatever the solver. Messages about a multigrid that does not
converge appear after the force at work, at every `verbose_level`.

### The data of an HMC run

`Output.file` of an HMC file names a data file for plots and analysis. Its lines are the numbers
of the trajectory, the plaquette, ΔH, exp(−ΔH), 1 or 0 for accepted, the seconds, the solves and
the iterations. With `GradientFlow` t0/a², t, Q_clover and Q_imp follow (`nan` where the flow was
not measured), and with `ResidualMass` m_res (likewise).
Each line is on the disk when its trajectory is over. A run never removes lines: it
adds a line of names that begins with `#` and then its own. After a restart from an earlier
configuration the later line of a trajectory is the valid one.

A solve of HMC that does not reach its tolerance ends the run, since the trajectory would be wrong.
The log names the action, and the program exits with 2. A solve that the multigrid does not bring
to its tolerance is finished by CG, and the line of the action counts it.

### What is computed

For domain-wall fermions `Solver.convergence_criterion_squared` is a bound on the residual of D
itself, |D ψ − η|²/|η|², whatever system the solver works on (the normal equations for CGNE, the
Pauli-Villars preconditioned system for the multigrid). On the CPU and on the device alike, CG,
mixed-precision CG and GCR check it when they meet the tolerance on their own system and, where
it is missed, lower their own tolerance and go on with the same iteration (one more field on the
even sites). A solve that still ends above the bound (after the checks a solve allows, or with a
solver that does not check) is repeated on its residual, D δ = η − D ψ, ψ ← ψ + δ, up to five
times; the line of each solve gives the iterations of all of them and the number of these
corrections.

For every quark the propagator is computed for all twelve spin-color components of the
source. Wilson and clover runs print the meson correlators of every pair of quarks (i, j)
with i ≤ j; domain-wall runs print the pion correlator and the residual mass.

The channels are named after the gamma matrices at the sink and at the source:

| Name | Sink ← source | Name | Sink ← source |
|---|---|---|---|
| `PS` | γ5 ← γ5 | `S` | 1 ← 1 |
| `V1` `V2` `V3` | γ_k ← γ_k | `G51` `G52` `G53` | γ5γ_k ← γ5γ_k |
| `A4_PS` | γ4γ5 ← γ5 | `S12` `S23` `S31` | iγ2γ1, iγ3γ2, iγ1γ3 at both ends |
| `PS_A4` | γ5 ← γ5γ4 | `A4_A4` | γ4γ5 ← γ5γ4 |

All but `A4_A4` were checked against Bridge++; `A4_A4` is not in Bridge++ and has no
reference values from another program.

`Measure` also takes (example: `examples/clover_measurements.yaml`):

| Key | What it adds | Printed as |
|---|---|---|
| `momenta : [[1,0,0], ...]` | the channels (and the proton) at momenta p = 2π n / L; the sink weighted by e^{+i p·(x − x0)}, x0 the source, as in Bridge++ | `PS[1,0,0]` |
| `proton : true` | the proton ε_abc (u_a^T Cγ5 d_b) u_c, C = γ4γ2, projected by Γ = 1, γ4 and (1 + γ4)/2; u is quark 1, d quark 2 (quark 1 if there is one) | `proton_unity`, `proton_gamma4`, `proton_upper` |
| `three_point:` | a connected three-point function by a sequential source through the sink (one more solve, by the solver of the file) | `C2_<sink>`, `C3_<current>[n]`, `C3_conserved_V4` |

The keys of `three_point`: `t_sink` (time slices from the source to the sink), `sink` (a
meson channel, or `proton_upper`; at zero momentum), `current_on` (`u` or `d`: the quark whose
line the current is on; for a meson sink `u` is the first quark of the pair), `currents` (`S`,
`P`, `V1`…`V4`, `A1`…`A4` = γ_μγ5, and `conserved_V4`, the time component of the conserved
vector current of the Wilson and clover operators, at zero momentum, on the link t → t + 1),
and `momenta` (of the current; `[[0,0,0]]` when absent). The quarks of the proton and of the
three-point function need their sources at the same place.

`C3_conserved_V4` is a check that the three-point function is right: its charge does not
change between the source and the sink, and at the sink it jumps by the number of quarks of
that flavor (1 for a meson; 2 for u and 1 for d in the proton) times `C2_<sink>` there, on
every configuration, to the precision of the solves.

### Eigenvalues

A file with an `Eigensolver` section in place of `Solver` prints eigenvalues of the fermion
operator instead of propagators (`Main`, `Gauge`, `GaugeSmearing` and `Fopr` as above). The keys
are those of Bridge++'s `Eigensolver`:

| Key | Values |
|---|---|
| `eigensolver_type` | `IRLanczos` (thick-restart Lanczos; Hermitian modes) or `IRArnoldi` (Krylov-Schur; any) |
| `fermion_mult_mode` | `D`, `Ddag`, `DdagD`, `DDdag`, `H` (γ5 D; for domain-wall fermions Γ5 D, Γ5 = γ5 R, Hermitian for `coefficient_c: 0` only) |
| `operator_type` | `Lexical` (default: D on the whole lattice, five-dimensional for domain-wall fermions); for domain-wall fermions `PV_right` or `PV_left`, the even-odd Pauli-Villars operator Ã |
| `eigensolver_mode` | `ascending`, `descending` (by the real part with Arnoldi), `abs_ascending`, `abs_descending` |
| `number_of_wanted_eigenvectors` | Nk |
| `number_of_working_eigenvectors` | Np: the Krylov space holds Nk + Np vectors |
| `number_of_kept_vectors` | kept at a restart, Nk + Np/2 by default (not in Bridge++) |
| `convergence_criterion_squared` | converged when \|A x − λ x\|² is below it |
| `maximum_number_of_iteration` | restarts |
| `threshold_value` | stop once the eigenvalues up to the first one at or beyond it have converged |
| `seed` | of the random start vector |
| `Chebyshev` | Lanczos on T_d of the operator, small on [`threshold_value`, `upper_bound`] (`degree_of_polynomial`, even); for `abs_ascending` on H², on [t², u²], as Bridge++'s `Fopr_Chebyshev` on D†D |

The magnitudes of an indefinite H come from Lanczos on H² followed by the Rayleigh-Ritz
procedure of H. The table has λ (Re and Im with Arnoldi) and \|A x − λ x\|² of each pair; with
`Output.file` it is also written there. `examples/eigen_clover.yaml` is Bridge++'s test
`Eigensolver` (expected result 0.15203194923405; Ruttice 0.15203194923408772);
`examples/eigen_mdwf_arnoldi.yaml` is Ã of Möbius fermions by Arnoldi. The eigenvectors are not
written.

`Main.backend : cuda_bridge` runs the same on the GPU, for every operator above (Wilson,
clover, the five-dimensional domain-wall D, `PV_right` and `PV_left` with Neff's α): the same
random start vector, moved to the device, gives the same restarts and applications of the
operator, and eigenvalues within 1e-14 of the CPU's on 4³×8. Stout smearing is done on the
device; one process.

**Pseudospectra.** A `Pseudospectrum` section adds σ_min(z − A) = 1/‖(z − A)⁻¹‖ at points z,
for the same operator A (`operator_type` and `fermion_mult_mode` as above): the
ε-pseudospectrum of A is where σ_min(z − A) < ε, and a lower bound of it on a contour around
the spectrum is what the pseudospectral bound of GMRES needs. Each point is the lowest
eigenvalue of (z − A)†(z − A) by Lanczos, with the sizes, `convergence_criterion_squared`,
`maximum_number_of_iteration` and `seed` of `Eigensolver`; the eigenvalue table comes first.

| Key | |
|---|---|
| `points` | `[Re z, Im z]` each |
| `circles` | `[Re c, Im c, r, n]` each: n points c + r e^(2πik/n) |
| `lines` | `[Re z0, Im z0, Re z1, Im z1, n]` each: n points from z0 to z1, both ends included |

The table has Re z, Im z, σ_min(z − A) and the applications of (z − A)†(z − A) it took; with
`Output.file` it follows the eigenvalues there. For a Hermitian A, σ_min(z − A) is the distance
from z to its spectrum (Bridge++'s clover test: σ_min(0 − H) = 0.15203194923405, the
eigenvalue of smallest magnitude). `examples/pseudospectrum_mdwf.yaml` is Ã of Möbius fermions
near the origin. On the CPU and the device alike.

### Threads

A run uses every core of the machine unless told otherwise, by `Main.cpu_thread` in the
file or by the environment variable
`RAYON_NUM_THREADS`; the file wins. With MPI this is the number of threads of each process, so
processes × threads should not exceed the cores. The kernels are limited by memory bandwidth:
more threads than a few per memory channel gain little.

Variables for tuning, all optional: `RUTTICE_SCHEDULE` (`steal`, the default, `static` or
`pool`: how a loop over sites is dealt out to the threads), `RUTTICE_PIN=1` (pin the threads to
cores), `RUTTICE_POOL_SPIN` (turns a thread of `pool` spins before it sleeps, 100000),
`RUTTICE_MIN_SITES_PER_TASK` (sites a task takes at least, above zero) and
`RUTTICE_NONTEMPORAL_MIN_BYTES` (outputs from this size on are written past the cache, 32 MiB).
Every `RUTTICE_*` variable is checked when read: a value it cannot take (`RUTTICE_PIN=yes`,
`RUTTICE_POOL_SPIN=4k`, `RUTTICE_EXCHANGE=gpu`, a `RUTTICE_DEVICE` the process does not see) stops
the run with a message naming the variable and what it takes. An empty value is unset.

On several processes every process needs the same parameter file and the same `RUTTICE_*` variables,
or the run stops with an error. Only `RUTTICE_DEVICE`, `RUTTICE_MEMDIAG` and the variables for tuning
may differ. Open MPI passes a variable on to other nodes with `mpirun -x NAME`.

### GPU

With `backend : cuda_bridge` the solve runs on an NVIDIA GPU, with the CUDA kernels extracted
from Bridge++ (`cuda_bridge/`). The program must be built with the feature, which needs the CUDA
toolkit and cmake:

```bash
CUDA_HOME=/usr/local/cuda cargo build --release --features cuda-bridge
```

The toolkit is the first of `CUDA_HOME`, `CUDA_PATH` and `CUDA_ROOT` that is set (a build stops
where it has no `bin/nvcc`); with none set, that of the `nvcc` on `PATH`, as nvcc reports it
(after `module load cuda`, the module's toolkit, through a symlink or the wrapper of the HPC
SDK), and then `/usr/local/cuda`. The build prints the toolkit it uses and where it found it,
and takes nvcc, cmake, the runtime, cuBLAS and cuSOLVER from that toolkit alone (in the HPC SDK
cuBLAS and cuSOLVER are in its `math_libs`). cmake compiles with as many nvcc at once as cargo
has jobs (`-j`).

(`RUTTICE_CUDA_ARCH` chooses the architectures the kernels are compiled for. Unset or `auto`:
those of the GPUs `nvidia-smi` sees on the machine that builds, so a build on an A100 compiles
only `80`; where it sees none (a login node), `all`. `all`: `80;86;90`, the A100, the
RTX 30 series and the H100. Anything else is a list as cmake takes it, e.g. `80;90`. The build
prints its choice. A binary built for one architecture does not run on a GPU of a lower one
(built on an H100, it does not run on an A100); a build for other machines sets the list. It
can be kept in the project's or the user's `.cargo/config.toml`:

```toml
[env]
RUTTICE_CUDA_ARCH = "80;90"
```
)

**The links on the GPU.** The key `su3_recon` says how the operators keep the links. It stands in
`Gauge`, and in `HMC` in an HMC file. A link in SU(3) is fixed by its first two rows, since the third
is the conjugate of their cross product.

| `su3_recon` | Kept |
|---|---|
| `12` | two rows, the third rebuilt where a link is read; a link farther than 1e-10 from SU(3) is refused |
| `18` | whole links |
| `auto` (default) | as `12` if every link is in SU(3) to 1e-10, else as `18` |

The smeared links of HMC are checked on the GPU each time the operators take them. The CPU keeps whole
links, because rebuilding the third row made its hops slower, and refuses `12`.

Wilson and clover fermions take the solvers and operator types of the CPU; domain-wall fermions
everything the CPU has: the outer solvers and operator types, mixed-precision CGNE, no
preconditioner, `Chebyshev` or the multigrid with its setup, the same keys meaning the same
thing (above the coarse lattice in single precision unless `MultiGrid.fine_precision : double`,
the outer solver in double precision either way; the prolongation in half precision unless
`basis_precision : single`, which is most of its memory). `MultiGrid.coarse_precision : half` keeps the
matrices of the coarse operators in half precision, with the coarse solves in single precision. It is
for domain-wall fermions on the device, in propagator runs and in HMC. With `basis : Split` it needs a
`number_of_test_vectors` that is a multiple of 4. The default is `single`. The
domain-wall multigrid makes one
prolongation for both factors unless `MultiGrid.basis : Split`, which makes P_q of the B s lifts
for the quark factor (coarsened as P_q† D B⁻¹ P_q, B = b − cY) and P_v of the t̂ lifts for the
Pauli–Villars factor. Which basis each setup of the multigrid note needs (its Sec. V.E, Tables
9 and 10; 4⁴ blocks, m = 0.001):

| setup | M5, links | L_s = 8 | L_s = 16 |
|---|---|---|---|
| S | 1.0, stout 0.1 × 3 | `Shared`, 16 vectors | `Shared`, 16 vectors (`Split` stalls) |
| B | 1.8, unsmeared | `Shared`, 16 vectors | `Split`, 20 vectors per factor (`Shared` stalls) |

The vectors are those of `Setup.filter_number_of_vectors`; each gives the two lifts ŝ and t̂.

At L_s = 8 both bases converge in both setups; at L_s = 16 on 24⁴ each converges in one setup
only. `examples/mdwf_pv_eo_mg.yaml` is setup S at L_s = 8 and names the changes for setup B;
`examples/mdwf_pv_eo_mg_ls16.yaml` is setup B at L_s = 16. `Setup.filter_number_in_block`
vectors are filtered at a time: fewer take less memory. The bootstrap of the domain-wall
multigrid ends by itself: after every round it measures the lowest Ritz value of Ã†Ã on the test
vectors (printed on the device), and from the third round on a round begins by improving the
lowest Ritz vector y alone, by four steps on Ã x = y with the cycle of the round. When these leave
|y − Ã x|²/|y|² at `Setup.bootstrap_convergence_criterion_squared` (0.03) or below, the round is not done
and the bootstrap ends, after at least 2 and at most 8 rounds. It also ends when two rounds in a row
lower the Ritz value by less than 1.5. A larger criterion makes the setup shorter and the solves longer,
which can pay where few solves follow. `Setup.bootstrap_coarse_convergence_criterion_squared` is where
the coarse solves of the bootstrap stop. Without it they stop where those of the solve do. With 1.0e-4
beside 1.0e-2 in the solve, setup S at L_s = 16 on 24⁴ took 4 to 8 s more for the setup, and the solve on
configuration 000602 took 21 iterations instead of 33. HMC, when it
improves the vectors of an earlier solve, may end the bootstrap before its first round. That is `Setup.bootstrap_number_of_rounds : auto`,
the same as no key or an empty value. A file with `Setup.bootstrap_number_of_rounds : N`
does exactly N rounds; N together with the criterion is refused. Two rounds, the
earlier default, leave the vectors short of the lowest modes on 24⁴ at m = 0.001, and the solves
with D of HMC then stall. GCR in HMC ends where it stalls, the largest |r|²/|b|² falling by less than
10 over 10 steps, and does not run to `Solver.maximum_number_of_iteration`. The messages name the
trajectory, the action and the solve. Where one cycle M gives |A M b|² > 2 |b|², the source b is near the
lowest modes, and GCR in HMC takes its first step in full, x = M b. The step that minimizes the residual
is then very short, and with it the energy solves to 1e-24 stalled. A round of the two solves that does
not lower the residual is taken back, and the bootstrap follows at once. That bootstrap does at least one
round whatever the probe finds. FGMRES has no such check. A propagator run can add rounds the same way:
`Setup.bootstrap_maximum_number_of_rounds : n` with GCR as the solver, after the rounds of the
setup: N of `bootstrap_number_of_rounds : N`, or those of the automatic rule, which then ends at
n rounds at most. Where GCR stalls, the largest |r|²/|b|² falling by less than 10 over 10 steps,
the test vectors get one more round (without a probe: the round a run with one round more
does), P and the coarse parts are made again, and the solve goes on from its solution, up to n
rounds in all. On 24⁴ at m = 0.001, L_s = 16 and
12, N = 3 rounds converged on every configuration without an added round, and solves started
from the rounds that stall (2, 4, 5, 6) converged after one or two added rounds of about 70 s
each. The device and the CPU measure the gain in different
precisions, so near the threshold they can end after different rounds. The levels below the
coarse lattice
(`MultiGrid_Level2` and on, `levels_for_pauli_villars`) are there too, the last of them
inverted densely by cuSOLVER (any size that fits in memory), and so is the exact adjoint of the
second factor (`Coarse_Solver_PV` other than `MINRES`).
`Coarse_Solver_PV` solves the Pauli-Villars factor by default with `solver_type : CG` on its
regularized normal equations (A†A + ε) w = A† g, A = P†D_PV†P, `tikhonov_epsilon : 1.0e-3`, on the
CPU and the device; `BiCGStab` and `GCR` on the exact adjoint and `MINRES` on its Γ5-Hermitian form
remain. With `operator_type : Normal_left` the second factor is P†D†P: `BiCGStab` or `GCR`.
The CG stops on the residual of the normal equations, |A†g − (A†A + ε)w|² below
`convergence_criterion_squared` times |A†g|², where the other solvers stop on |g − Aw|²/|g|².
`tikhonov_epsilon` must be finite and above 0.
On one GPU the regularized solve applies A† from the blocks of A (no second coarse operator), up
to 128 test vectors; above that, on several processes (where the adjoint needs the links of the
neighboring process) and with `RUTTICE_COARSE_ADJOINT=copy` it keeps a copy of A†. The two add
the terms in different orders, so one GPU and several differ by rounding in A†.
Each solve and each HMC trajectory reports the work it did: Flop, GFlop/s and Flop/byte over the
whole solve or trajectory, split into the fine
operators (`Fine`), the coarse operators and the setup of the multigrids (`Coarse`), restriction
and prolongation (`Transfer`), vector operations, copies and casts (`Vector`), what is made of the
links alone (`Gauge`: plaquettes, the gauge actions and forces, smearing and its chain rule, the
algebra of links and momenta in HMC, the clover blocks) and the fermion forces (`Force`), each in
single or double precision. The block `[Performance]` at the end of the log gives it, and HMC adds
a line `Work` to each trajectory. The file of `Output` for Wilson and clover has it on a `# perf`
line per quark, after its `# solve` lines, with the kinds in lower case. The hops of the operators
count as in Bridge++, 1320 a spinor. `Main.flop_scheme` picks the formulas of the fifth dimension
of domain-wall fermions, `quda` (the default, C⁻¹ as a dense Ls × Ls matrix) or `bridge`
(`flop_count` of Bridge++ 2.1.3, C⁻¹ by its substitution). To compare GFlop/s with Bridge++, use
`bridge`. The kernels do the same work under both,
and only the Flop, GFlop/s and Flop/byte of the report change. The block `[Performance]` names the
scheme. The rest is the arithmetic of the code (a product of two 3 × 3 complex matrices
198, a sum 18, as QUDA); the bytes are a model (QUDA's: every value a kernel reads from memory,
no caches), so the intensity is an estimate to place a run on a roofline before measuring it with
Nsight Compute. On several processes the log has the sum over them, the file of `Output` the
numbers of the first process.

Every kernel and every operation of the CPU counts itself. The same file reports the same work of
every kind on the CPU and on the device for Wilson and clover fermions (to the iterations the
solvers take, which may differ by a few), where both do the same arithmetic; but for:

- domain-wall fermions: the even-odd solves count the same Flop on both, and the operator on the
  whole lattice counts its parts on the CPU;
- ln det T of even-odd clover HMC, which the CPU recomputes from twelve columns of T (counted
  under `Gauge`) and the device takes from the blocks it made;
- the setup of the Wilson and clover multigrid, whose coarse operator the two make in other ways;
- bytes where the storage differs: two rows of a link on the device and three on the CPU, P
  folded in spin on the device.

Not counted: the face exchanges between processes (communication), the copies of fields to and
from the device, and the storing of the links of an operator. The Jacobi method of |H|⁻¹ (the
domain-wall multigrid) is counted at six sweeps, an estimate.
With `RUTTICE_CHECKSUM=1` in the environment a run on the device prints checksums of what its
stages made (the test vectors, P, the coarse operators, the solutions), to compare two runs bit
by bit. HMC files with `backend : cuda_bridge` run the domain-wall Standard and Ratio actions
(Lexical or Even_odd) on the device with everything the CPU has for them: CG, mixed CG, Neff's
α, `Chebyshev`, and for the Ratio action the multigrid (the same code as on the CPU, its test
vectors, P, the coarse operators and the cycles on the device). The Wilson and clover Standard,
Ratio and Rational actions run on the device too (Lexical or Even_odd as on the CPU; CG, the
two-step solvers, `Chebyshev`, the multigrid), with the clover term and its force made on the
device; on one process or several (`Main.grid_size`, local extents even). The Wilson and clover
multigrid is on the device for propagators and HMC alike (`preconditioner_type : MG` with
FGMRES or BiCGStab): P made from the test vectors as on the CPU and kept on the device, the
coarse operator, SAP or GMRES and the coarse solves there, the cycle in single or double
precision (`coarse_precision`), on the even sites for an even-odd solve. Refused on the device so
far: the levels below the coarse lattice (`MultiGrid_Level2`) and `precondition_diagonal` of the
Wilson and clover multigrid. Not on the device yet: the flow, boundary phases other than ±1
and 0.

**Multi-GPU runs.** `examples/multi_gpu_check.py` checks a machine and writes a report. `ruttice-mpi` (features `mpi` and `cuda-bridge`) runs every fermion on
several processes, one GPU each (its number on the node, from MPI, modulo the GPUs it sees, or
`RUTTICE_DEVICE`; the log warns if processes share a GPU), the lattice cut by `Main.grid_size` into local lattices of even extents:
the propagator solves without the multigrid (CGNE, mixed CGNE, Chebyshev), the eigensolvers and
pseudospectra, stout smearing, and HMC with the Standard and Ratio actions without the multigrid
(smeared or not, Neff's α, Lexical or Even_odd, CG or mixed CG), and the multigrid of both
(an aggregate within the local lattice of a process; the coarse lattice exchanges its faces into
neighbor copies). The hops exchange the faces of
the local lattice while the bulk is computed; the gauge field's paths (staples, rectangles,
the chain rule) read an extension of one or two layers, corners included. The faces go from GPU to GPU
by NCCL with the feature `nccl` (`NCCL_HOME` to build); without NCCL, by the MPI library from
device memory where the library of every process says it can (`MPIX_Query_cuda_support` of
Open MPI built with CUDA); through the host otherwise. `RUTTICE_EXCHANGE=host`, `nccl` or
`cuda-mpi` chooses, the same on every process (`cuda-mpi` is refused where the library says it
cannot send device memory, and taken on trust where it cannot say), and rank 0 says once which way the faces travel. The operators give what one process gives bit for bit, the solvers the same up to the
order of the sums over the processes. The levels below the coarse lattice run there too, a
super-block within a process (the last level is gathered and solved whole on every GPU), and so
does a `Coarse_Solver_PV` other than `MINRES` (the exact adjoint of the second factor). The CPU's
multigrid of domain-wall fermions runs on several processes as well. Wilson and clover fermions:
the operators, their solves and HMC (the clover term and its force on extended links), and their
multigrid (an aggregate and a SAP block within a process).

### SIMD

With `backend : simd` the fields are kept in blocks of `simd_lanes` sites, and the operator
and the solvers work on whole blocks. In double precision 4 lanes fill a 256-bit register
(AVX2) and 8 a 512-bit one (AVX-512); the program must have been built for a processor that
has them (`target-cpu=native`, above), otherwise the blocks are computed with ordinary
instructions. The results are those of `cpu` up to the order of the sums in the solver. The
lattice is cut into that many equal parts by halving it, t first, then z, y, x; with
`Even_odd` the parts must have even extents, so a 4×4×4×8 lattice allows up to 8.

Whether blocks are faster depends on the machine: the kernels are limited by the memory
they move before they are limited by arithmetic.

### Several processes

The MPI version is a second program, `ruttice-mpi`, built when the feature `mpi` is turned
on. Building it needs an MPI installation (Open MPI, MPICH or Intel MPI) and libclang:

```bash
cargo build --release --features mpi
mpirun -np 4 target/release/ruttice-mpi run/wilson_pion.yaml
```

It reads the same parameter files and prints the same table. `Main.grid_size` is the number
of processes in x, y, z, t; the product must be the number of processes, and each number
must divide the lattice extent in its direction. Without it the lattice is split
automatically. With `Even_odd`, the part of the lattice on each process must have even
extents; with `simd`, it is that part that is cut into blocks.

`mpirun` must come from the same MPI installation the program was built with. If it does
not, every process believes it is alone, and the program stops with a message saying that
the process grid needs more processes than there are. After switching to another MPI
installation, run `cargo clean -p mpi-sys` before building again.

Every process reads the whole configuration file and keeps its part, so this is meant
for files that fit in memory. The results agree with a single process up to rounding.

### Generating configurations

`ruttice` given an HMC file runs trajectories and saves configurations. The actions: the
plaquette and rectangle (Iwasaki, …) gauge actions; two flavors of Wilson, clover or
domain-wall fermions, on all sites or on the even sites; their ratio to Pauli-Villars
fermions; and fractional powers of the determinant by a rational approximation (RHMC), with
the coefficients computed by the program. The links the fermions see can be stout smeared.
The integrator is leapfrog or Omelyan on several time scales; the force solves can start
from the solutions before them.

The `HMC` section says where the run starts, what it saves, and with `su3_recon` how the GPU keeps
the links. `save_config_interval` and
`config_filename_output` save the configuration after every so many trajectories and after the
last (`{n}` in the name is the trajectory number, six digits). `rand_filename_output` saves the
state of the random numbers with each of them, in the format of Bridge++'s
`RandomNumbers_Mseries::write_file`; a run with `gauge_config_status : Continue`, that
configuration and `rand_filename_input` that state goes on with the random numbers the first run
would have drawn next, and repeats its trajectories bit for bit (`trajectory_number` then only
numbers them). Without it the random numbers are made from `trajectory_number`, as Bridge++
makes them. Bit for bit only where no solver carries something from one trajectory to the next:
the multigrid's test vectors (`MultiGrid_HMC`) are not saved, so a run with them goes on
validly but not bit for bit. Every file is written beside its name and renamed when complete,
so a run stopped while saving leaves the file of before.

The `Solver` section of a fermion action says how its forces and energies are solved:

| `Solver` key | Values |
|---|---|
| `solver_type` | `CG` (the default): CG on D†D. `BiCGStab`, `FGMRES`, `GCR`: D† y = φ and then D x = y; Wilson and clover fermions only. A `Rational` action without it uses multi-shift CG; with `CG` one solve per pole; with the others the poles through γ5 D: D†D + σ = γ5 (D + i√σ γ5) γ5 (D − i√σ γ5) |
| `operator_type` | what the solver works on, as in the propagator files; only what the action solves is accepted: `Lexical` (on all sites), `Even_odd` (Wilson and clover, `operator_type : Even_odd` of the action), `Normal_left` (the even-odd domain-wall Ratio), `PV_right` (the domain-wall multigrid) |
| `preconditioner_type` | `Chebyshev`, with `CG`, for any fermions (`Chebyshev: {number_of_steps: 8, interval_ratio: 30}`, a polynomial of D†D; the same defaults with the block or without it). `MG`, with `BiCGStab`, `FGMRES` or `GCR` for Wilson and clover fermions, with `GCR` or `FGMRES` for the domain-wall Ratio action (Lexical or Even_odd, over Pauli-Villars fields or a `Fopr_denominator` of another mass; FGMRES restarts after `number_of_kept_directions` steps and needs as many vectors as GCR keeping as many directions) |
| `precision` | `double` (the default) or `mixed`: CG in single precision on the same operator, corrected in double on the residual of D†D (K†K even-odd) until the tolerance; domain-wall fermions, the Standard (Lexical) and Ratio (Lexical or Even_odd) actions, CG without a preconditioner |
| `convergence_criterion_squared_inner` | `mixed`: where each CG in single precision stops (1e-10) |
| `number_of_initial_guess` | `Standard`, and `Ratio` with `operator_type : Even_odd`: start the force solves from the best combination of the last n solutions (0, the default: from zero). On the device they wait on the host, one field of the even sites each. The trajectory is then reversible to the tolerance of the solves |
| `number_of_kept_directions` | the cycle of FGMRES, the directions GCR keeps (32) |
| `convergence_criterion_squared`, `convergence_criterion_squared_H`, `maximum_number_of_iteration` | the stopping rule of the force solves and of the energy solves; `maximum_number_of_iteration` 10000, or 1000 with the domain-wall multigrid (a stalled solve then reaches its retries in minutes; the CG of the heat bath and the CG after a failed multigrid have at least 50000); FGMRES counts all its iterations, the other solvers those of one cycle |
| `maximum_number_of_restart` | restarts of each solve from its true residual (10, at least 1); with the domain-wall multigrid the sweeps of D†D, whose two solves never restart |

`Fopr.neff_alpha` solves domain-wall fermions with Neff's D Q at that α, the action unchanged:
CG on all sites; CG on the even-odd Ratio (CG on the normal equations of K Q_e, no
preconditioner, mixed precision too); and the multigrid of the Ratio action (its solves with D
in the left form with α, the setup that of D).

With `preconditioner_type : MG` the action has a `MultiGrid` section beside its `Solver`: the
`MultiGrid` section of the propagator files, the same keys and defaults (`MultiGrid_Level1`
with `block_size`, `number_of_test_vectors` and the coarse solvers, `Setup`, `Smoother`), so a
multigrid tuned on propagators is copied over as it is. The domain-wall coarse solves are in
single precision unless `coarse_precision : double` (`half` as in the propagator files); the rest of
the cycle is in single precision unless `fine_precision : double`, as in the propagator files (the
outer GCR in double either way, so the solves reach the same tolerance); P in half precision unless `basis_precision :
single`, `basis` as in the propagator files. The levels below the coarse lattice (`MultiGrid_Level2` and on,
`levels_for_pauli_villars`) are made with P and kept with it; at small masses on large lattices
they are what keeps the coarse solves cheap. All of it is the same on the CPU and on the device.
`Setup.checkpoint` is refused: HMC makes its test vectors for the links of each trajectory.
What only HMC has is in `MultiGrid_HMC`:

| `MultiGrid_HMC` key | Values |
|---|---|
| `refresh_interval` | improve the test vectors again after this many force solves (0: when a trajectory starts) |
| `reuse_vectors`, `number_of_reuse_iterations` | Wilson and clover: start each setup but the first from the vectors before, improved this many times (`false`: from random vectors) |
| `convergence_criterion_squared_inner` | domain-wall fermions: where each of the two solves on the even sites stops, before they are repeated on the residual of D†D. Without it they stop a hundred times below what is still needed (not below 1e-20), so that one round usually suffices. With a larger value they are repeated, and GCR may stall on the repeated solve with D, whose source is then nearly the lowest mode |
| `rebuild_iteration_growth` | domain-wall fermions: keep P and the coarse operators (and the tops of the smoothers) from solve to solve, the cycles made from them for the links of each solve, and make them again, after improving the test vectors for the links of that solve, when the GCR iterations per solve have grown to this many times the fewest since the last rebuild (above 1; left out: 1.5; 0: made for every solve). The test vectors are improved, and everything made again, as `refresh_interval` says |
| `dagger_solve` | domain-wall fermions: how the solves with D† are made. `Through_D` (the default): one solve with D, D⁻† = Γ5 B5 D⁻¹ B5⁻¹ Γ5 with B5 = b − cY (exact for b and c independent of s, as they are here; the MG note, Sec. IV.A). `Gamma5_cycle`: GCR on K† with Γ5 M Γ5, the default only where B5 is singular, (−b/c)^L_s = −m, or badly conditioned, \|c\| > \|b\|; `Through_D` is refused there |
| `if_failure` | domain-wall fermions: what happens where the multigrid does not converge even after two more bootstraps. `CG` (the default) finishes the solve with a warning, which can be slow. `Stop` ends the run with an error; go on from the last saved configuration (`save_config_interval`) |

The multigrid keeps its test vectors along a trajectory and makes the cycle of every solve
from them for the operator on the links of that solve. The domain-wall multigrid solves
(D†D)⁻¹ as D† through the Pauli-Villars operator with D and D_PV exchanged and D through Ã,
both by GCR (or FGMRES) on the even sites. Without the multigrid, domain-wall fermions are solved by CG:
BiCGStab and GMRES do not converge on D itself.

The momenta, the pseudofermions and the Metropolis test use the random numbers of
Bridge++, in its order, so a run of Bridge++'s `HMC_General` can be repeated number by
number.

### The gradient flow

`ruttice-flow` (`ruttice-flow-mpi` on several processes, built with `--features mpi`) runs
the Wilson flow on saved configurations, for the history of a Monte Carlo chain:

```bash
ruttice-flow 24 24 24 48 binary conf_*.bin              # --step 0.01 --t-max 10 by default
mpirun -np 4 ruttice-flow-mpi 32 32 32 32 binary conf_*.bin
```

For every file it prints the plaquette, t0/a² (where t² E = 0.3, E of the clover field
strength) and the topological charge there, of the clover field strength and improved with
rectangles. The flow (Lüscher's third-order Runge-Kutta), E and Q follow the conventions of
Bridge++ and agree with its tests.

An HMC file measures the same along the run with a `GradientFlow` section; the chain goes on
from the configuration, the flow works on a copy:

```yaml
GradientFlow:
  measurement_interval : 10        # after every 10 trajectories
  step_size            : 0.01      # the default
  max_flow_time        : 10.0      # the default: give up on t0 there
  skip_trajectories    : 200       # thermalization: measured, left out of the analysis
```

Each measurement is a line `# flow N  ... t0/a^2 t Q_clover Q_imp`. At the end of the run
(and of `ruttice-flow`, over its files in the order given) the series of t0, Q_clover and Q_imp
get the Γ-method of Wolff (Comput. Phys. Commun. 156 (2004) 143, S_τ = 1.5): the mean, its
error with the autocorrelations, and τ_int with its error, in trajectories (in files for
`ruttice-flow`). "window not found" means the series is too short for τ_int. A chain is
thermalized from where t0 and Q no longer drift: leave out the trajectories before that and
several τ_int more, by `skip_trajectories` (for `ruttice-flow`, `--skip N` files). A drift left
in biases the mean and shows up as a long τ_int.

### The residual mass along an HMC run

A `ResidualMass` section measures the residual mass of the lightest domain-wall fermions of the
actions, on the links they see. The trajectories stay the same bit for bit.

```yaml
ResidualMass:
  measurement_interval          : 10        # after every 10 trajectories
  number_of_noise_sources       : 1         # the default: one solve
  minimum_time                  : 4         # the default: m_res(t) is averaged over t = 4 ... T - 4
  convergence_criterion_squared : 1.0e-16   # the default
  maximum_number_of_iteration   : 50000     # the default
```

m_res(t) = C_J5q(t) / C_PS(t) is that of the propagator runs. Those use a point source and twelve
solves. Here the source is Z2 noise on the time slice 0, so one solve averages over all points of the
slice. The two have the same mean and differ by noise on one configuration. The solve is that of a
propagator run with CG on the even sites in mixed precision, whatever the solver of the actions.
Each measurement is a line `Residual   : m_res ... | seconds` below its trajectory. If the solve
fails, the line says so and the run goes on.

### The gauge configuration file

| `gauge_config_type_input` | File |
|---|---|
| `Text` | plain text with one real number per line, the format Bridge++ calls `Text` |
| `Binary` | big-endian double precision reals without a header, the format Bridge++ calls `Binary` |
| `NERSC` | the NERSC (Gauge Connection) format: a text header, then whole matrices (`4D_SU3_GAUGE_3x3`) or their first two rows (`4D_SU3_GAUGE`), single or double precision, either byte order; the checksum is verified, and the header's `PLAQUETTE` and `LINK_TRACE` against the links read (to 1e-5 and 1e-6, as Grid checks them), which catches a byte order read wrong: `FLOATING_POINT = IEEE32` is read as big-endian (QIO's qlua, Grid reads it little-endian), `IEEE64` as little-endian (Grid). Written as whole matrices in big-endian double precision. Not yet checked against a file of another program (Bridge++ reads only `IEEE64BIG` whole matrices and writes none) |
| `ILDG` | the ILDG format: a LIME container with the records `ildg-format` and `ildg-binary-data` |
| `SciDAC` | a lattice-color-matrix record written by the SciDAC QIO library: a LIME container with `scidac-binary-data` |
| `HDF5` | the dataset `gauge` of an HDF5 file, double precision, of shape `[Lt, Lz, Ly, Lx, 4, 3, 3, 2]`; needs a program built with `--features hdf5` and the HDF5 library (on Debian and Ubuntu `libhdf5-dev`, built with `HDF5_DIR=/usr/lib/x86_64-linux-gnu/hdf5/serial`) |

All six keep the numbers in the same order, from the outermost loop to the innermost:

1. site, with x running fastest: `site = x + Lx * (y + Ly * (z + Lz * t))`
2. direction mu = x, y, z, t
3. the 3×3 link matrix row by row, real part then imaginary part of each entry

A file of the wrong length or for another lattice is rejected. The LIME formats hold
big-endian reals in single or double precision; `ILDG` and `SciDAC` are read by the same
code, which accepts either kind of binary record and verifies the SciDAC checksum when the
file has one.

The LIME and HDF5 readers and writers were written from the descriptions of the formats and
have not yet been tried on files from other programs; the HDF5 layout is this program's own.
