# Examples

Each parameter file here is commented and runs with the program `ruttice` (or `ruttice-mpi` on
several processes). The sections and keys are those of Bridge++; [docs/USAGE.md](../docs/USAGE.md)
explains every one.

## First runs

1. **The CPU.** Build and run the pion correlator on the 4³ × 8 configuration that comes with
   the repository:

   ```bash
   cargo build --release
   target/release/ruttice examples/wilson_pion.yaml
   ```

2. **The GPU and several processes.** The domain-wall multigrid on the same configuration takes
   seconds:

   ```bash
   cargo build --release --features cuda-bridge
   target/release/ruttice examples/mdwf_pv_eo_mg_small.yaml
   ```

   With `--features cuda-bridge,mpi` and `grid_size : [1, 1, 1, 2]` in the file,
   `mpirun -np 2 target/release/ruttice-mpi examples/mdwf_pv_eo_mg_small.yaml` runs it on two
   processes. The comment at the head of the file says how to make it the mixed-precision CGNE
   that the multigrid note compares with.

   To check a machine with several GPUs, `multi_gpu_check.py` runs the same lattice on 1, 2, 4, ...
   GPUs through each transport, then weak scaling. It compares everything with one GPU and writes
   `report.txt`:

   ```bash
   python3 examples/multi_gpu_check.py --program target/release/ruttice-mpi \
       --conf examples/conf_04040408.txt --gpus 1 2 4 --launch "mpirun -np {n}"
   ```

3. **The multigrid of the note.** `mdwf_pv_eo_mg.yaml` is setup S at L_s = 8 on 12⁴, and
   `mdwf_pv_eo_mg_ls16.yaml` setup B at L_s = 16 on 24⁴ with the split basis
   (docs/mg_background/MDWF_MULTIGRID_NOTE.pdf; USAGE.md has the basis of each setup). Both read
   larger configurations. Give your own with `Gauge.config_filename_input`, or take one from
   [this Google Drive folder](https://drive.google.com/drive/folders/1-OUysaybUd8ViKQbliD7gu7_wPPNpM4S?usp=drive_link).

4. **The rest.** HMC, eigenvalues and pseudospectra run from the files below; `pion.rs` is the
   pion correlator written against the library directly, without a parameter file:

   ```bash
   cargo run --release --example pion -- examples/conf_04040408.txt 4 4 4 8 0.12
   ```

## The files

On the 4³ × 8 configuration `conf_04040408.txt` (Bridge++'s test configuration):

| File | What it runs |
|---|---|
| `wilson_pion.yaml` | Wilson fermions, point source, pion correlator |
| `clover_two_flavors.yaml` | clover fermions, two quarks, smeared sources, every channel |
| `clover_mg.yaml` | clover fermions with the multigrid |
| `clover_measurements.yaml` | mesons at momenta, the proton, a three-point function |
| `mdwf_pv_eo_mg_small.yaml` | Möbius domain-wall fermions with the multigrid, on the GPU |
| `hmc_domainwall_pv.yaml` | HMC, two flavors of domain-wall fermions over Pauli–Villars |
| `hmc_domainwall_mg.yaml` | the same action with Möbius fermions, every solve by the multigrid, on the GPU |
| `hmc_clover_rhmc_nf2p1.yaml` | HMC, 2 + 1 flavors of clover fermions (RHMC) |
| `eigen_clover.yaml` | eigenvalues of H = γ5 D for clover fermions (Bridge++'s test) |
| `eigen_mdwf_arnoldi.yaml` | eigenvalues of the even-odd Pauli–Villars operator of Möbius fermions |
| `pseudospectrum_mdwf.yaml` | the pseudospectrum of that operator |
| `pion.rs` | the pion correlator through the library |
| `multi_gpu_check.py` | a check of several GPUs, one process per GPU, with a short report |

On larger configurations, not in the repository:

| File | What it runs |
|---|---|
| `mdwf_pv_eo_mg.yaml` | the domain-wall multigrid, setup S, L_s = 8, 12⁴ |
| `mdwf_pv_eo_mg.toml` | the same in TOML, the multigrid from `mg_pv_eo.yaml` |
| `mdwf_pv_eo_mg_ls16.yaml` | setup B, L_s = 16, 24⁴, the split basis, on the GPU |

`bench/` holds programs that time kernels and operators, and `studies/` the diagnostics behind
the notes in `docs/`. Neither is needed to use the code. They run by name as before
(`cargo run --release --example coarse_bench`), and the head of each file gives its arguments.
