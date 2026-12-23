#!/usr/bin/env python3
"""Checks multi-GPU runs of RutticeQCD, one process per GPU, and writes a short report.

  python3 multi_gpu_check.py --program target/release/ruttice-mpi --conf examples/conf_04040408.txt \\
      --gpus 1 2 4 8 --local 16 24 --launch "mpirun -np {n}"

Part 1 solves one fixed lattice on every number of GPUs through each transport (host, cuda-mpi, nccl).
The results have to agree with one GPU.
Part 2 is weak scaling with the default transport: every GPU keeps local^4 x 8 sites.
The configurations are periodic copies of a small one, so the physics means nothing.
Everything goes to --out. Send back report.txt, and the .log files if it shows an ANOMALY.
Python's standard library is enough."""
import argparse, array, os, re, shlex, subprocess, sys, time

GRIDS = {1: [1, 1, 1, 1], 2: [1, 1, 1, 2], 4: [1, 1, 2, 2], 8: [1, 2, 2, 2], 16: [2, 2, 2, 2],
         32: [2, 2, 2, 4], 64: [2, 2, 4, 4]}
SMALL = [4, 4, 4, 8]

YAML = """Main:
  lattice_size : {lattice}
  grid_size    : {grid}
  backend      : cuda_bridge
Gauge:
  gauge_config_type_input : Binary
  config_filename_input   : {conf}
Fopr:
  fermion_type             : Domainwall_5din
  gamma_matrix_type        : Dirac
  quark_mass               : 0.01
  quark_mass_PauliVillars  : 1.0
  domain_wall_height       : 1.0
  extent_of_5th_dimension  : 8
  coefficient_b            : 1.5
  coefficient_c            : 0.5
  boundary_condition       : [1, 1, 1, -1]
Solver:
  solver_type                   : GCR
  operator_type                 : PV_right
  number_of_kept_directions     : 2
  maximum_number_of_iteration   : 300
  maximum_number_of_restart     : 0
  convergence_criterion_squared : 1.0e-18
  preconditioner_type           : MG
MultiGrid:
  coarse_precision : single
  basis            : Shared
  Setup:
    filter_number_of_vectors   : 8
    filter_number_of_rounds    : 2
    filter_number_in_block     : 4
    bootstrap_number_of_rounds : 2
    bootstrap_number_of_steps  : 4
    seed                       : 21
  Smoother:
    smoother_type   : Chebyshev
    number_of_steps : 8
    interval_ratio  : 10
  MultiGrid_Level1:
    block_size             : [{block}, {block}, {block}, {block}]
    number_of_test_vectors : 16
    Coarse_Solver_D:
      solver_type                   : BiCGStab
      maximum_number_of_iteration   : 2000
      convergence_criterion_squared : 1.0e-2
    Coarse_Solver_PV:
      solver_type                   : CG
      tikhonov_epsilon              : 1.0e-3
      maximum_number_of_iteration   : 2000
      convergence_criterion_squared : 1.0e-2
GaugeSmearing:
  smear_type         : Stout
  rho_uniform        : 0.1
  number_of_smearing : 3
Source:
  source_type             : Local
  source_position         : [0, 0, 0, 0]
  number_of_rhs_per_solve : 1
"""


def make_conf(small, lattice, path):
    """Periodic copies of the 4^3 x 8 configuration, big-endian doubles, site after site."""
    if os.path.exists(path) and os.path.getsize(path) == 576 * lattice[0] * lattice[1] * lattice[2] * lattice[3]:
        return
    site = 72 * 8
    with open(path, "wb") as f:
        for t in range(lattice[3]):
            for z in range(lattice[2]):
                rows = []
                for y in range(4):
                    first = site * 4 * (y + 4 * (z % 4 + 4 * (t % 8)))
                    rows.append(small[first:first + 4 * site] * (lattice[0] // 4))
                f.write(b"".join(rows) * (lattice[1] // 4))


def number(pattern, text):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def first_error(text):
    """The first error of a log. The message of a Rust panic is on the line after it."""
    lines = [l.strip() for l in text.splitlines() if "UCX" not in l]
    for i, l in enumerate(lines):
        if "panicked at" in l and i + 1 < len(lines):
            return lines[i + 1][:160]
        if "ERROR" in l:
            return l[:160]
    return "failed, see the log"


def run(a, name, n, lattice, block, transport):
    conf = "conf_" + "_".join(map(str, lattice)) + ".bin"
    make_conf(a.small, lattice, os.path.join(a.out, conf))
    yaml = os.path.join(a.out, name + ".yaml")
    with open(yaml, "w") as f:
        f.write(YAML.format(lattice=lattice, grid=GRIDS[n], conf=conf, block=block))
    env = dict(os.environ)
    env.pop("RUTTICE_EXCHANGE", None)
    if transport:
        env["RUTTICE_EXCHANGE"] = transport
    launch = a.launch.format(n=n)
    if transport and a.export:
        launch += " " + a.export.format(name="RUTTICE_EXCHANGE", value=transport)
    log = os.path.join(a.out, name + ".log")
    print(f"  {name} ...", flush=True)
    with open(log, "w") as f:
        # A hang is one of the faults looked for, so every run has a time limit.
        p = subprocess.Popen(shlex.split(launch) + [a.program, yaml], stdout=f, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
        try:
            code = p.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 15)
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
            code = "hang"
    text = open(log, errors="replace").read()
    travel = re.search(r"faces between processes travel (.*)", text)
    how = travel.group(1) if travel else "-"
    return {
        "name": name, "n": n, "code": code, "ok": code == 0 and "all converged" in text,
        "how": "nccl" if "NCCL" in how and "neither" not in how else "cuda-mpi" if "CUDA-aware MPI)" in how
        else "host" if "host" in how else "-",
        "plaquette": (re.search(r"Plaquette\s*:\s*(\S+)", text) or [None, None])[1],
        "iterations": number(r"Average\s+([\d.]+)", text),
        "solve": number(r"Solve \(12 RHS\)\s*:\s*([\d.]+)", text),
        "setup": number(r"MG Setup\s*:\s*([\d.]+)", text),
        "memory": number(r"GPU peak\s*:\s*([\d.]+)", text),
        "correlator": [float(x) for x in re.findall(r"C_PS ([\d.e+-]+)\)", text)],
        "ucx": len(re.findall(r"cuIpc|UCX\s+ERROR", text)),
        "gpu": (re.search(r"^GPU\s*:\s*(.*)$", text, re.M) or [None, "?"])[1],
        "error": f"no end after {a.timeout} s" if code == "hang" else first_error(text),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--program", required=True)
    p.add_argument("--conf", required=True, help="examples/conf_04040408.txt")
    p.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 4], choices=sorted(GRIDS))
    p.add_argument("--local", type=int, nargs="+", default=[16], help="extent per GPU, a multiple of 8")
    p.add_argument("--transports", nargs="+", default=["host", "cuda-mpi", "nccl"])
    p.add_argument("--launch", default="mpirun -np {n}")
    p.add_argument("--export", default="", help='how the launcher passes a variable, for Open MPI "-x {name}={value}"')
    p.add_argument("--timeout", type=int, default=900, help="seconds until a run counts as hanging")
    p.add_argument("--out", default="multi_gpu_check")
    a = p.parse_args()
    if any(l % 8 or l < 8 for l in a.local):
        p.error("--local must be a multiple of 8")
    a.program = os.path.abspath(a.program)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    reals = array.array("d", map(float, open(a.conf).read().split()))
    if len(reals) != 72 * 512:
        p.error("--conf is not the 4^3 x 8 configuration of examples/")
    if sys.byteorder == "little":
        reals.byteswap()
    a.small = reals.tobytes()
    gpus = sorted(set(a.gpus) | {1})
    bad, lines = [], [f"RutticeQCD multi-GPU check, {time.strftime('%Y-%m-%d %H:%M')}"]

    def say(text):
        print(text, flush=True)
        lines.append(text)

    # The fixed lattice has local extents of 8 at least on the largest grid.
    big = GRIDS[max(gpus)]
    lattice = [max(8, 8 * g) for g in big]
    lattice[3] = max(16, lattice[3])
    print("Part 1: the same lattice on every number of GPUs")
    one = run(a, "same_1", 1, lattice, 2, None)
    say(f"GPU: {one['gpu']}\n\nPart 1. Lattice {lattice}, Ls 8")
    say(f"{'GPUs':>5} {'asked':>9} {'used':>9} {'iterations':>11}  verdict")
    say(f"{1:>5} {'-':>9} {'-':>9} {one['iterations'] or 0:>11}  {'reference' if one['ok'] else 'ANOMALY: ' + one['error']}")
    if not one["ok"]:
        bad.append("same_1")
    for n in gpus[1:]:
        for t in a.transports:
            r = run(a, f"same_{n}_{t}", n, lattice, 2, t)
            why = []
            if not r["ok"]:
                why.append(r["error"])
            else:
                if r["how"] != t:
                    why.append("another transport was used (the variable did not reach the processes? see --export)")
                if r["plaquette"] != one["plaquette"]:
                    why.append(f"plaquette {r['plaquette']}, one GPU {one['plaquette']}")
                if one["iterations"] and abs(r["iterations"] - one["iterations"]) > max(1, 0.02 * one["iterations"]):
                    why.append(f"one GPU takes {one['iterations']} iterations")
                c = max((abs(x / y - 1) for x, y in zip(r["correlator"], one["correlator"])), default=1.0)
                # The solves stop at |r|/|b| = 1e-9, so the correlators agree far better than this.
                if len(r["correlator"]) != len(one["correlator"]) or c > 1e-5:
                    why.append(f"the correlator differs by {c:.1e}")
            if r["ucx"]:
                why.append(f"{r['ucx']} UCX messages")
            say(f"{n:>5} {t:>9} {r['how']:>9} {r['iterations'] or 0:>11}  {'ok' if not why else 'ANOMALY: ' + '; '.join(why)}")
            if why:
                bad.append(r["name"])

    print("Part 2: weak scaling")
    for l in a.local:
        say(f"\nPart 2. {l}^4 x 8 sites per GPU, default transport")
        say(f"{'GPUs':>5} {'used':>9} {'iterations':>11} {'s/iteration':>12} {'efficiency':>11} {'setup s':>8} {'GiB/GPU':>8}  verdict")
        base = None
        for n in gpus:
            r = run(a, f"weak_{l}_{n}", n, [l * g for g in GRIDS[n]], 4, None)
            why = []
            if not r["ok"]:
                why.append(r["error"])
                say(f"{n:>5} {r['how']:>9}  ANOMALY: {why[0]}")
                bad.append(r["name"])
                continue
            r["each"] = r["solve"] / (12 * r["iterations"])
            base = base or r
            if r["each"] > 1.5 * base["each"]:
                why.append("an iteration takes over 1.5 times as long")
            if r["setup"] > 1.5 * base["setup"]:
                why.append("the setup takes over 1.5 times as long")
            if r["memory"] > 1.2 * base["memory"] + 0.1:
                why.append("over 20% more memory")
            if abs(r["iterations"] - base["iterations"]) > max(2, 0.1 * base["iterations"]):
                why.append("other iterations")
            say(f"{n:>5} {r['how']:>9} {r['iterations']:>11} {r['each']:>12.4f} {base['each'] / r['each']:>10.0%} "
                f"{r['setup']:>8.2f} {r['memory']:>8.2f}  {'ok' if not why else 'ANOMALY: ' + '; '.join(why)}")
            if why:
                bad.append(r["name"])
    say("\n" + ("Nothing unusual." if not bad else "ANOMALY in: " + ", ".join(bad)))
    with open(os.path.join(a.out, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Report:", os.path.join(a.out, "report.txt"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
