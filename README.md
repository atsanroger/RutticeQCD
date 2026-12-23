# RutticeQCD

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23627792.svg)](https://doi.org/10.5281/zenodo.23627792)

```text
 ____          _    _    _               ___    ____  ____
|  _ \  _   _ | |_ | |_ (_)  ___   ___  / _ \  / ___||  _ \
| |_) || | | || __|| __|| | / __| / _ \| | | || |    | | | |
|  _ < | |_| || |_ | |_ | || (__ |  __/| |_| || |___ | |_| |
|_| \_\ \__,_| \__| \__||_| \___| \___| \__\_\ \____||____/
```

Lattice QCD in Rust.

## Introduction

RutticeQCD is a lattice QCD toolkit written in Rust. We aim to combine clean, readable code with
fast solvers and HMC, working toward pure-Rust simulations across CPUs and GPUs.

- **Fermions**: Wilson, clover, and Möbius domain-wall fermions.
- **Solvers**: Krylov solvers and multigrid preconditioners for propagators and HMC.
- **Measurements**: meson correlators in all channels (including non-zero momenta), the proton
  correlator, and connected three-point functions via sequential sources through the sink (local
  currents and the conserved vector current).
- **Gauge generation**: pure gauge, HMC, and RHMC.
- **GPUs**: NVIDIA GPU acceleration via `backend : cuda_bridge` (using CUDA kernels derived from
  Bridge++), supporting propagators, multigrid, and HMC for all three fermion actions on single or
  multiple GPUs. A native Rust GPU backend is planned once official Rust CUDA support matures, while
  keeping `cuda_bridge`.
- **Run logs**: each run prints its version, git commit, compiler flags, and hardware at startup,
  and reports convergence status (exiting with code 2 if any solve fails to converge) and `[WARN]`
  counts at the end. Setting `Main.verbose_level : Detailed` prints every outer solver step for
  propagator runs, along with coarse-solve summaries for domain-wall multigrid.
- **Performance reporting**: every solve and HMC trajectory reports Flop, GFlop/s, and modeled
  Flop/byte broken down by work type and precision.

We try to keep the codebase straightforward and modular, trading simplicity only inside hot kernels
(fused operators, SIMD layouts, explicit memory control, and Tensor Core PTX).

Whenever [Bridge++](https://bridge.kek.jp/Lattice-code/) implements the same operator or
observable, we verify our numbers directly against it ([docs/COMPARISON.md](docs/COMPARISON.md)),
including momentum-projected mesons and the proton. Features not present in Bridge++ (such as the
domain-wall multigrid, low-mode probes, the `A4_A4` channel, and three-point functions) are tested
against exact identities such as conserved-current charge conservation
([docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)). These checks are our own; the Bridge++ developers
have not reviewed RutticeQCD.

## Quick start

Install a stable Rust toolchain (see [rust-lang.org](https://rust-lang.org/tools/install/) if needed),
then clone and build:

```bash
git clone https://github.com/atsanroger/RutticeQCD.git
cd RutticeQCD
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Run an example using the bundled 4³ × 8 test configuration from Bridge++
(`examples/conf_04040408.txt`):

```bash
target/release/ruttice examples/wilson_pion.yaml
```

Use `ruttice --check FILE` to validate a parameter file without running a simulation, or
`ruttice --version` to see how the binary was compiled. After printing the build, hardware, and
input summary, the run outputs:

```text
[Solve]
  Source         Iter Restarts    |Dx-b|^2/|b|^2   Time (s)   Status
  quark 1          40        0          8.83e-29       0.20   OK

[Correlators]
  pair  channel    t                 Re C(t)                 Im C(t)
11      PS         0   1.422503945020827e+01   0.000000000000000e+00
11      PS         1   6.530367660173256e-01   0.000000000000000e+00
...

Finished: 1 solve, all converged | 0 warnings | wall 00:00:00
```

### Domain-wall multigrid on a GPU

Building GPU support requires the CUDA toolkit and CMake. The build script finds the CUDA toolkit
from `CUDA_HOME` or from `nvcc` on your `PATH`:

```bash
cargo build --release --features cuda-bridge
target/release/ruttice examples/mdwf_pv_eo_mg_small.yaml
```

This example solves all 12 columns of a point source on the 4³ × 8 configuration in about a second,
printing meson correlators and the residual mass. With `verbose_level : Detailed`, the log tracks
each solver step live:

```text
[Solve]
  Source         Iter   Coarse    |Dx-b|^2/|b|^2   Time (s)   Status
    c0 s0 GCR step    0: |r|^2/|b|^2 1.000e0
      coarse PV CG on A^dag A + eps: 9 iterations, |r|^2/|b|^2 8.390e-3
      coarse D  BiCGStab: 19 iterations, |r|^2/|b|^2 4.220e-3
    c0 s0 GCR step    1: |r|^2/|b|^2 1.368e-4
...
```

Setting `verbose_level : Paranoiac` also prints every inner step of the coarse solves
([docs/USAGE.md](docs/USAGE.md#the-residuals-of-every-step)).
See [examples/mdwf_pv_eo_mg.yaml](examples/mdwf_pv_eo_mg.yaml) for documented multigrid options.

## Usage

Parameter files follow the sections and keys of Bridge++ in YAML or TOML format. Start from one of
the commented examples below (see [examples/README.md](examples/README.md) for a guide):

| Example | What it runs |
|---|---|
| [wilson_pion.yaml](examples/wilson_pion.yaml) | Wilson fermions, pion correlator |
| [clover_two_flavors.yaml](examples/clover_two_flavors.yaml) | Clover fermions, two quarks, smeared sources |
| [clover_mg.yaml](examples/clover_mg.yaml) | Clover fermions with multigrid |
| [clover_measurements.yaml](examples/clover_measurements.yaml) | Momentum-projected mesons, proton, and three-point function |
| [mdwf_pv_eo_mg.yaml](examples/mdwf_pv_eo_mg.yaml) | Möbius domain-wall fermions with multigrid |
| [mdwf_pv_eo_mg_ls16.yaml](examples/mdwf_pv_eo_mg_ls16.yaml) | Same at L_s = 16 on GPU, using the split basis (setup B) |
| [mdwf_pv_eo_mg_small.yaml](examples/mdwf_pv_eo_mg_small.yaml) | Quick 4³ × 8 GPU domain-wall multigrid check |
| [hmc_domainwall_pv.yaml](examples/hmc_domainwall_pv.yaml) | Two-flavor domain-wall HMC (Shamir) |
| [hmc_domainwall_mg.yaml](examples/hmc_domainwall_mg.yaml) | Two-flavor Möbius domain-wall HMC with GPU multigrid solves |
| [hmc_clover_rhmc_nf2p1.yaml](examples/hmc_clover_rhmc_nf2p1.yaml) | 2 + 1 flavor clover RHMC |

Most examples run out of the box on the bundled 4³ × 8 configuration. The exceptions are
`mdwf_pv_eo_mg.yaml` (12⁴) and `mdwf_pv_eo_mg_ls16.yaml` (24⁴). Point
`Gauge.config_filename_input` to your own configuration, or download sample quenched β = 6.0
configurations from
[this Google Drive folder](https://drive.google.com/drive/folders/1-OUysaybUd8ViKQbliD7gu7_wPPNpM4S?usp=drive_link).

Full parameter documentation is in [docs/USAGE.md](docs/USAGE.md).

### Backends

Choose the execution backend with `Main.backend`:

| Backend | Description |
|---|---|
| `cpu` | Default scalar CPU backend (one site at a time) |
| `simd` | Packs `simd_lanes` (2, 4, or 8) sites into SIMD registers; compile with `target-cpu=native` |
| `cuda_bridge` | NVIDIA GPU backend using `cuda_bridge` kernels; requires `--features cuda-bridge` |

Current GPU support (`backend : cuda_bridge`):

| Supported on GPU | Not yet on GPU |
|---|---|
| Wilson, clover, and domain-wall propagators with all CPU solvers (double, single, mixed precision, and multi-RHS) | |
| Full domain-wall multigrid setup and solve (filter, bootstrap, prolongation, coarse operators, deeper levels `MultiGrid_Level2+`, and regularized CG, MINRES, or exact adjoint for Pauli-Villars) | |
| Wilson and clover multigrid (coarse operator, SAP smoother, and coarse solves on GPU; P built on host) for propagators and HMC | Deeper coarse levels and `precondition_diagonal` (rejected on input) |
| HMC: gauge links, momenta, integrator, gauge actions, stout smearing and its force, domain-wall Standard/Ratio actions, and Wilson/clover Standard/Ratio/Rational actions with clover force | Gradient flow (links transfer to CPU for flow and I/O) |
| Multi-GPU via `ruttice-mpi` (one GPU per process) for all fermions and multigrid; operators match single-process results bit for bit | Verified so far with multiple processes sharing one GPU; NCCL and multi-GPU nodes are not yet tested on hardware |
| Measurements run on CPU after GPU solves (sequential sources for three-point functions are solved on GPU) | Boundary phases other than ±1 and 0 |

See [docs/USAGE.md](docs/USAGE.md) for usage details and [cuda_bridge/README.md](cuda_bridge/README.md)
for the standalone CUDA library and verification list.

### Parallelism

CPU backends (`cpu`, `simd`) support multithreading, MPI, or hybrid MPI + threads. The GPU backend
(`cuda_bridge`) assigns one GPU per MPI process.

| Layer | Configuration |
|---|---|
| Threads | Uses all cores by default; set `Main.cpu_thread` or `RAYON_NUM_THREADS` (also controls host work under `cuda_bridge`) |
| MPI | Build with `--features mpi` and run `ruttice-mpi`; set the process grid via `Main.grid_size` |
| Multi-GPU | One GPU per process (its number on the node, from MPI, modulo visible GPUs, or `RUTTICE_DEVICE`); build `ruttice-mpi` with `--features mpi,cuda-bridge` (face exchange uses NCCL with `--features nccl`, CUDA-aware MPI, or host staging) |

```bash
cargo build --release --features mpi        # requires an MPI installation and libclang
mpirun -np 4 target/release/ruttice-mpi examples/wilson_pion.yaml
```

### Choosing a solver

| Fermions | Solvers | Preconditioners |
|---|---|---|
| Wilson, clover | CG, BiCGStab, FGMRES (`Lexical` or `Even_odd`) | Multigrid |
| Möbius domain-wall | GCR, block GCR, BiCGStab, FGMRES, CG (always `Even_odd`) | Multigrid, Chebyshev polynomial |

Recommended setups for propagators (tested up to 24³ × 48 on one GPU and 16⁴ on CPU; entries marked
*expected* have not been benchmarked yet):

| Fermions | Volume | Recommendation |
|---|---|---|
| Wilson, clover | Small | `CG` on `Even_odd` |
| Wilson, clover | Large | `FGMRES` or `BiCGStab` with multigrid (*expected*) |
| Domain-wall | Small | `CG` on `Normal_left` with `neff_alpha : 0.6` |
| Domain-wall | Large | `GCR` or `FGMRES` with multigrid |

For HMC, two-flavor actions default to CG on D†D and RHMC defaults to multi-shift CG. Wilson and
clover actions also support BiCGStab, FGMRES, or GCR with multigrid; domain-wall actions
support CG (with Neff's α), and the domain-wall Ratio action also BiCGStab, FGMRES, or GCR with
multigrid. See [docs/USAGE.md](docs/USAGE.md)
for the corresponding YAML keys.

### Domain-wall multigrid

- The multigrid targets the **Pauli-Villars preconditioned operator** of Kanamori, Chen, and
  Matsufuru, PoS(LATTICE2024)414, in even-odd form (`operator_type : PV_right` or `PV_left`).
- **Neff's α** (`neff_alpha`) implements the better-conditioned domain-wall formulation of Neff,
  [arXiv:1501.04950](https://arxiv.org/abs/1501.04950), studied for Möbius fermions in Chen,
  Kanamori, Matsufuru, and Neff, [arXiv:2602.14454](https://arxiv.org/abs/2602.14454). It speeds up
  `CG` on `Normal_left` and solves on `PV_left`, both with and without multigrid.

### Supported gauge configuration formats

RutticeQCD reads and writes the following gauge configuration formats (`src/io`):

| Format (`gauge_config_type_input`) | Description | Precision / Notes |
|---|---|---|
| `ILDG` | International Lattice Data Grid LIME container (`ildg-format` and `ildg-binary-data`). | Single or double precision (`FilePrecision`); compatible with QIO/SciDAC. |
| `SciDAC` | SciDAC QIO lattice-color-matrix LIME container (`scidac-binary-data`). | Single or double precision; verifies SciDAC checksum when present. |
| `Binary` | Headerless binary format of Bridge++. | Big-endian double precision. |
| `Text` | Plain ASCII text format with one real number per line (Bridge++ Text format). | Double precision text. |
| `NERSC` | Standard NERSC format (`4D_SU3_GAUGE` or `4D_SU3_GAUGE_3x3`). | Single or double precision, big or little endian, checksum verified. Written as full 3 × 3 matrices in big-endian double. |
| `HDF5` | HDF5 dataset (`gauge` with shape `[Lt, Lz, Ly, Lx, 4, 3, 3, 2]`). | Double precision; requires `--features hdf5`. |

All formats use lexicographical site ordering ($x$ fastest), followed by Lorentz direction
$\mu \in \{0, 1, 2, 3\}$, and the $3 \times 3$ SU(3) matrix row by row (real then imaginary).

## Documentation

| File | Contents |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | Parameter files and run options |
| [docs/CONVENTIONS.md](docs/CONVENTIONS.md) | Operators, gamma matrices, and correlator definitions |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Code layout, tests, library API, and open items |
| [docs/COMPARISON.md](docs/COMPARISON.md) | Numerical cross-checks against Bridge++ |
| [CHANGELOG.md](CHANGELOG.md) | Release history |

## Bug Reports & Contributing

If you run into bugs, numerical discrepancies, or unexpected behavior, please open an issue on
GitHub ([atsanroger/RutticeQCD/issues](https://github.com/atsanroger/RutticeQCD/issues)) or email
`wlchenba@gmail.com`.

If you use AI coding assistants on this repository, please have them follow `CLAUDE.md`, keep
`unsafe` blocks minimal and documented, and avoid `atomicAdd` in floating-point GPU reductions
(use fixed-order tree reductions so results stay reproducible).

## Acknowledgements

This project builds heavily on [Bridge++](https://bridge.kek.jp/Lattice-code/): its algorithms,
conventions, parameter structure, and regression tests. Much has been redesigned to fit Rust, and
the goals differ, since Bridge++ prioritizes readability and generality above all else. Without
Bridge++, RutticeQCD would not exist.

The CUDA kernels under `cuda_bridge/` originate from Bridge++, and the Bridge++ developers have
agreed to their release here. They have not reviewed RutticeQCD, and any bugs are ours.

If Ruttice is of use in your research, please cite Bridge++ as its developers ask of its own
users: J. Phys. Conf. Ser. 523 (2014) 012046 and J. Phys. Conf. Ser. 2207 (2022) 012053, and
its website, <https://bridge.kek.jp/Lattice-code/>.

## License

The code is released under GPL-3.0-or-later (see [LICENSE](LICENSE)). The multigrid note in
`docs/mg_background/` (text, PDF, figures produced here, and data) is licensed under CC BY 4.0,
also in the earlier releases, except three figures reproduced from PoS LATTICE2024 (2025) 414, which remain CC BY-NC-ND 4.0
(see [docs/mg_background/LICENSE](docs/mg_background/LICENSE)).
