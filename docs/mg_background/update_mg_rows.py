#!/usr/bin/env python3
"""Replace the multigrid rows of the data files by the runs of the adopted method.

Timed rows: setup S fflowHPC_T72, setup B fflowHPC_T74 (a copy of it), both exp/ghost-mr 766016a
(main merged in, M_c in the coarse space, M_c made at the setup). Iteration-only rows (Table ls16comp, Tikhonov): fflowHPC_T71 = 571bf6e, which differs
from 766016a only in when M_c of a run with stall rounds is made.

Both setups use the shared coarse operator P^dag D P with 32 test vectors at L_s = 8 (make_T74.py
rebuilds the setup-B runs of T72, which used the split basis, with the yamls of setup S's rule); the
split basis appears only in Table ls16comp. Automatic
bootstrap rounds with stall rounds up to 8; variants with fixed rounds keep them. Runs in
multiconf/autoR/ls16paper: T72_* (S), T74_* (B), T71_comp_*, T71s_*, T71t_* (make_T71.py, jobs_T7*.txt). CGNE
and the runs without multigrid stay.

Configuration numbers: each row's old log (3500a58, multiconf/autoR/rerunT) is found by matching
the row against the old logs of the four configurations; the new log of the same configuration
replaces it. Configurations 1-4 are v2, 000502, 000602, 000702 (12^4, 16^4, 24^4) and v2, 000702,
000802, 000902 (24^3 x 48); this order decides only where two old logs print the same numbers. A
row matched by no old log stops the script. Run it on the data files of commit fa05068.
"""
from decimal import Decimal, ROUND_HALF_UP
import csv, re, statistics, sys
from pathlib import Path

# the run directory, red_gpu/*/multiconf as in check_manifest.py
AR = Path(sorted(Path.home().glob("red_gpu/*/multiconf"))[0]) / "autoR"
NEW = AR / "ls16paper"
DATA = Path(__file__).resolve().parent / "data"
RUNS = {"S": "T72", "B": "T74"}
TAGS = {s: f"766016a fflowHPC_{r} (shared P^dag D P; auto + stall rounds)" for s, r in RUNS.items()}
TAG = "766016a fflowHPC_T72 (S) / fflowHPC_T74 (B) (shared P^dag D P; auto + stall rounds)"


def parse(log):
    t = Path(log).read_text()
    solves = re.findall(r"(?:seed \d+|columns \[\d+\]): GCR (\d+)(!?) iterations on the device; (\d+) coarse "
                        r"applications;.*?worst \|Dx−b\|² (\S+);.*? ([\d.]+) s, ", t)
    peak = max(float(x) for x in re.findall(r"device [\d.]+ GB, peak ([\d.]+)", t))
    s = re.search(r"setup on the device: (\d+) s", t)
    # rounds added after a stall are setup work: their seconds count into setup_s
    added = sum(int(x) for x in re.findall(r"bootstrap rounds added \d+ \((\d+) s\)", t))
    k = t.find("PS:\n")
    ps = [float(m) for m in re.findall(r"^\s+[0-3]\s+([+-][\d.e+-]+)", t[k:], re.M)[:4]] if k >= 0 else []
    return dict(it=[int(a) for a, *_ in solves], nc=any(b for _, b, *_ in solves),
                coarse=[int(c) for _, _, c, *_ in solves], worst=[w for *_, w, _ in solves],
                solve=[float(x) for *_, x in solves], setup=(int(s.group(1)) if s else 0) + added, peak=peak, ps=ps)


def read(name):
    with open(DATA / name) as f:
        r = list(csv.DictReader(f, delimiter="\t"))
    return r, list(r[0].keys())


def write(name, rows, cols):
    with open(DATA / name, "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def itstr(p):
    return f"{p['it'][0]}{'!' if p['nc'] else ''}"


def mapping(rows, old_of, match, cfgs):
    """config number -> configuration tag, from the rows whose old log matches."""
    cand = {}
    for r in rows:
        ok = {c for c in cfgs if Path(old_of(r, c)).exists() and match(r, parse(old_of(r, c)))}
        cand.setdefault(r["config"], set(cfgs))
        cand[r["config"]] &= ok
    out = {}
    for k, v in cand.items():
        # identical old logs on two configurations: the numbering of the other files decides
        if len(v) > 1 and cfgs[int(k) - 1] in v:
            v = {cfgs[int(k) - 1]}
        if len(v) != 1:
            sys.exit(f"config {k}: old logs matching {sorted(v)}")
        out[k] = v.pop()
    if len(set(out.values())) != len(out):
        sys.exit(f"two configs share a log: {out}")
    return out


def f1(x):
    """One decimal, half up (the rule of the note's tables; f"{0.35:.1f}" gives 0.3)."""
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


C2448 = ["v2", "000702", "000802", "000902"]
C4 = ["v2", "000502", "000602", "000702"]
C12 = ["v2", "502", "602", "702"]
MS = {"S": "sharedS", "B": "sharedB"}

# ---- mass scan, 24^3 x 48
rows, cols = read("massscan_24_configs.tsv")
cfg1 = {}
for su in "SB":
    b = [r for r in rows if r["setup"] == su and r["solver"] == "MG"]
    old = lambda r, c: AR / f"rerunT/T_ms_{su}_m{r['mass']}_a{r['alpha']}__{c}.log"
    cm = mapping(b, old, lambda r, p: str(p["it"][0]) == r["iterations"] and str(p["coarse"][0]) == r["coarse_apps"], C2448)
    print("mass scan", su, cm)
    for r in b:
        p = parse(NEW / f"{RUNS[su]}_ms_{MS[su]}_m{r['mass']}_a{r['alpha']}__{cm[r['config']]}.log")
        r.update(iterations=itstr(p), solve_s=f1(p["solve"][0]), setup_s=str(p["setup"]), coarse_apps=str(p["coarse"][0]),
                 worst=p["worst"][0], source=f"multiconf/autoR/ls16paper {RUNS[su]} ({TAGS[su]})")
        if r["config"] == "1":
            cfg1[(su, r["alpha"], r["mass"])] = (r, p)
write("massscan_24_configs.tsv", rows, cols)
rows, cols = read("massscan_24.tsv")
for r in rows:
    if r["solver"] == "MG":
        n, p = cfg1[(r["setup"], r["alpha"], r["mass"])]
        r.update(iterations=n["iterations"], solve_s=n["solve_s"], setup_s=n["setup_s"], coarse_apps=n["coarse_apps"],
                 **{"worst_Dx-b_sq": n["worst"], "device_peak_GB": f"{p['peak']:.2f}", "commit": TAGS[r["setup"]]})
write("massscan_24.tsv", rows, cols)

# ---- volume, m = 0.001
rows, cols = read("volume_configs.tsv")
for su in "SB":
    b = [r for r in rows if r["setup"] == su and r["method"] == "mg" and r["mass"] == "0.001"]
    for vol in sorted({r["volume"] for r in b}):
        bv = [r for r in b if r["volume"] == vol]
        old = lambda r, c: AR / f"rerunT/T_vol_{su}_{r['volume']}__{c}.log"
        cm = mapping(bv, old, lambda r, p: str(p["it"][0]) == r["iterations"] and f1(p["solve"][0]) == r["solve_s"]
                     and p["worst"][0] == r["worst_Dx_b_sq"], C4)
        print("volume", su, vol, cm)
        for r in bv:
            p = parse(NEW / f"{RUNS[su]}_vol_{su}_{vol}__{cm[r['config']]}.log")
            r.update(iterations=itstr(p), solve_s=f1(p["solve"][0]), setup_s=str(p["setup"]),
                     worst_Dx_b_sq=p["worst"][0], commit=TAGS[su])
write("volume_configs.tsv", rows, cols)


# ---- point source; wall_s is the runner's wall time, as for the old rows
def status_wall(tag):
    m = re.search(rf" {re.escape(tag)} rc=0 wall=(\d+)s", (NEW / f"status_{tag[:3]}.txt").read_text(errors="replace"))
    return m.group(1) if m else None


def rel_ps(p, cg_log):
    q = parse(cg_log)["ps"] if Path(cg_log).exists() else []
    return f"{max(abs(a - b) / abs(b) for a, b in zip(p['ps'], q)):.1e}" if len(q) == 4 else ""


def ps_update(r, p, tag, cg_log):
    r.update(setup_s=str(p["setup"]), iterations_per_column=f"{min(p['it'])}-{max(p['it'])}",
             seconds_per_column=f"{f1(min(p['solve']))}-{f1(max(p['solve']))}", wall_s=status_wall(tag),
             commit=f"{TAGS[r['setup']]} (PS_rel_diff vs truestop/ps_*)")
    worst = max(p["worst"], key=float)
    d = rel_ps(p, cg_log)
    for k in r:
        if k.startswith("worst"):
            r[k] = worst
        if k.startswith("PS_rel") and r[k]:
            r[k] = d


CG = {"S": "stout", "B": "m18"}
rows, cols = read("pointsource_24_configs.tsv")
for su in "SB":
    b = [r for r in rows if r["setup"] == su and r["solver"] == "MG" and r["mass"] == "0.001"]
    old = lambda r, c: AR / f"rerunT/T_ps_{su}__{c}.log"
    cm = mapping(b, old, lambda r, p: f"{min(p['it'])}-{max(p['it'])}" == r["iterations_per_column"]
                 and f"{f1(min(p['solve']))}-{f1(max(p['solve']))}" == r["seconds_per_column"], C2448)
    print("point source", su, cm)
    for r in b:
        c = cm[r["config"]]
        ps_update(r, parse(NEW / f"{RUNS[su]}_ps_{su}__{c}.log"), f"{RUNS[su]}_ps_{su}__{c}",
                  AR / f"truestop/ps_{CG[su]}_m0.001__{c}.log")
write("pointsource_24_configs.tsv", rows, cols)
rows, cols = read("pointsource_24.tsv")
for r in rows:
    if r["solver"] == "MG":
        su = r["setup"]
        t = f"{RUNS[su]}_ps_{su}__v2" if r["mass"] == "0.001" else f"{RUNS[su]}_ps_{su}_m0.01__v2"
        p = parse(NEW / f"{t}.log")
        ps_update(r, p, t, AR / f"truestop/ps_{CG[su]}_m{r['mass']}__v2.log")
        r["device_peak_GB"] = f"{p['peak']:.2f}"
        r["commit"] = f"{TAGS[su]} (multiconf/autoR/ls16paper {RUNS[su]})"
write("pointsource_24.tsv", rows, cols)

# ---- sensitivity, 12^4
rows, cols = read("sensitivity_12_configs.tsv")
sens = {}
for su, pre in [("S", "stout_"), ("B", "m18_")]:
    b = [r for r in rows if r["setup"] == su]
    old = lambda r, c: AR / f"rerunT/T_sens_{r['change']}__{c}.log"
    cm = mapping([r for r in b if "!" not in r["iterations"]], old,
                 lambda r, p: str(p["it"][0]) == r["iterations"] and str(p["setup"]) == r["setup_s"]
                 and f1(p["solve"][0]) == r["solve_s"], C12)
    print("sensitivity", su, cm)
    for r in b:
        p = parse(NEW / f"{RUNS[su]}_sens_{su}_{r['change'][len(pre):]}__{cm[r['config']]}.log")
        r.update(iterations=itstr(p), setup_s=str(p["setup"]), solve_s=f1(p["solve"][0]), commit=TAGS[su])
        sens.setdefault((su, r["change"][len(pre):]), []).append(r)
write("sensitivity_12_configs.tsv", rows, cols)


# ---- costs: medians of the four configurations
def num(x):
    return f"{x:g}"


rows, cols = read("costs_12.tsv")
NAMES = {"base": "base", "block2": "block_2", "block3": "block_3", "block6": "block_6", "nvec16": "vectors_16",
         "nvec24": "vectors_24", "nvec48": "vectors_48", "steps4": "steps_4", "steps6": "steps_6",
         "steps16": "steps_16", "boot1": "bootstrap_1", "boot3": "bootstrap_3"}
for r in rows:
    su = r["setup"]
    # the base of B smooths with 12 steps, that of S with 8 (S has a steps_12 variant)
    name = NAMES.get(r["change"]) or ("base" if su == "B" else "steps_12")
    s = sens[(su, name)]
    it = [x["iterations"] for x in s]
    nc = sum("!" in x for x in it)
    r["iterations"] = "n.c." if nc >= 3 else num(statistics.median([int(x) if "!" not in x else 10 ** 9 for x in it]))
    r["setup_s"] = num(statistics.median([float(x["setup_s"]) for x in s]))
    r["solve_s"] = f1(statistics.median([float(x["solve_s"]) for x in s]))
    r["commit"] = f"{TAGS[su]} (median of 4)"
write("costs_12.tsv", rows, cols)

# ---- GCR(k), 12^4
rows, cols = read("gcrk12_configs.tsv")
join = lambda v: " ".join(str(x) for x in v)
old = lambda r, c: AR / f"rerunT/T_gcrk12_{r['case']}__{c}.log"
for su in "SB":
    b = [r for r in rows if r["case"].startswith(su + "_")]
    # a point-source case (_ps) lists its 12 columns in one cell
    cm = mapping(b, old, lambda r, p: join(p["it"]) == r["iterations"] and join(p["coarse"]) == r["coarse_applications"],
                 C12)
    print("gcrk", su, cm)
    for r in b:
        p = parse(NEW / f"{RUNS[su]}_gcrk12_{r['case']}__{cm[r['config']]}.log")
        if p["nc"]:
            sys.exit(f"{r['case']} config {r['config']}: a solve stalled")
        r.update(iterations=join(p["it"]), coarse_applications=join(p["coarse"]), solve_s=" ".join(f1(x) for x in p["solve"]),
                 commit=TAGS[su])
write("gcrk12_configs.tsv", rows, cols)

# ---- Table ls16comp: the GCR(2) rows of shared S and split B (three fixed rounds), rerun as T71_comp_<old log>
COMP = ["T21_vol_B_12_y20r3", "T21_vol_B_16_y20r3", "T49_split_y20_B24L8", "T21_2448_B_y20r3", "T49_plain_S24L12",
        "T22p_P_16_S_L16_plain", "T22_P_16_B_L16_y20r3", "T60_shared_S_24L16_r3", "T60_split_B_24L16_r3",
        "T49_split_y16_B24L20", "T36_plain_S_L12_k0"]
lines = (DATA / "ls16comp.tsv").read_text().splitlines(keepends=True)
out = []
for line in lines:
    f = line.rstrip("\n").split("\t")
    src = f[-1].split(";") if len(f) == 7 else []
    if len(f) == 7 and f[4] == "it" and src and all(any(s.startswith(c) for c in COMP) for s in src):
        new, its = [], []
        for s in src:
            log, rest = s.split("[")
            cfg = rest.split(":")[0]
            n = f"T71_comp_{log}"
            p = parse(NEW / n)
            its.append(p["it"][0])
            new.append(f"{n}[{cfg}:{itstr(p)}:fflowHPC_T71]")
        if any(parse(NEW / n.split("[")[0])["nc"] for n in new):
            sys.exit(f"ls16comp {f[:4]}: a solve stalled")
        f[5] = f"{min(its)}-{max(its)}" if min(its) != max(its) else str(its[0])
        f[6] = ";".join(sorted(new, key=lambda x: x.split("[")[1]))
        print("ls16comp", f[:5], f[5])
        line = "\t".join(f) + "\n"
    out.append(line)
(DATA / "ls16comp.tsv").write_text("".join(out))

# ---- Table ls16comp, L_s = 8: shared B (automatic + stall rounds) and split S (three fixed rounds) on the
# binary of T72 (fflowHPC_T73 = fflowHPC_T72, 766016a; make_T73.py), when T73 has run
CFG8 = {"12": C4, "16": C4, "24": C4, "2448": ["v2", "000802", "000902", "000702"]}
if all((NEW / f"T73_{k}_2448L8__000702.log").exists() for k in ("sharedB", "splitS")):
    out = []
    for line in (DATA / "ls16comp.tsv").read_text().splitlines(keepends=True):
        f = line.rstrip("\n").split("\t")
        if len(f) == 7 and f[1] == "8" and f[4] == "it" and (f[2], f[3]) in (("B", "shared"), ("S", "split")):
            k = "sharedB" if f[2] == "B" else "splitS"
            new, its = [], []
            for i, c in enumerate(CFG8[f[0]]):
                n = f"T73_{k}_{f[0]}L8__{c}.log"
                p = parse(NEW / n)
                if p["nc"]:
                    sys.exit(f"ls16comp {f[:4]}: {n} stalled")
                its.append(p["it"][0])
                new.append(f"{n}[c{i + 1}:{itstr(p)}:fflowHPC_T73]")
            f[5] = f"{min(its)}-{max(its)}" if min(its) != max(its) else str(its[0])
            f[6] = ";".join(new)
            print("ls16comp", f[:5], f[5])
            line = "\t".join(f) + "\n"
        out.append(line)
    (DATA / "ls16comp.tsv").write_text("".join(out))

# ---- Tikhonov shift: the same yamls with stall rounds up to 8 added (the rule of the method):
# T71s_* (seeds at tau = 1e-3) and T71t_* (the rest), binary fflowHPC_T71; the cycle of a run with
# stall rounds counts M_c in its first solve there, which changes no iteration.
for name, pre in [("tikhonov_default_seed.tsv", "T71t"), ("tikhonov_seeds_12.tsv", "T71s")]:
    rows, cols = read(name)
    for r in rows:
        d, log = re.match(r"multiconf/autoR/(?:ls16paper/T71_)?(\w+?)[/_](\S+)\.log", r["source"]).groups()
        p = parse(NEW / f"{pre}_{d}_{log}.log")
        r.update(iterations=itstr(p),
                 source=f"multiconf/autoR/ls16paper/{pre}_{d}_{log}.log (571bf6e fflowHPC_T71, auto + stall rounds)")
    write(name, rows, cols)
    print(name, "updated")

# ---- GCR(2) residual histories, 24^3 x 48 (T72_hist_mg_*; configurations 1-3 = v2, 702, 802)
HIST = {"1": "v2", "2": "702", "3": "802"}
STEP = re.compile(r"seed 91 GCR step\s+\d+: \|r\|\^2/\|b\|\^2 (\S+)")
RUN = "T72"
if all((NEW / f"{RUN}_hist_mg_{t}_m0.001_a0.6__802.log").exists() for t in ("stout", "m18")):
    for name in ["gcr_steps_24_configs.tsv", "gcr_steps_24.tsv"]:
        rows, cols = read(name)
        for r in rows:
            t = "stout" if r["setup"] == "S" else "m18"
            p = NEW / f"{RUN}_hist_mg_{t}_m{r['mass']}_a{r['alpha']}__{HIST[r.get('config', '1')]}.log"
            r["r2_over_b2"] = " ".join(STEP.findall(p.read_text(errors="replace")))
            if "commit" in r:
                r["commit"] = TAG
        write(name, rows, cols)
        print(name, "updated")
