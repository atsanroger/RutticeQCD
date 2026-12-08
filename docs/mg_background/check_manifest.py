#!/usr/bin/env python3
"""Check data/manifest.tsv: for every row, re-extract the printed value from the .tex at file:line,
and, where the row names a data file or logs, recompute it from them and compare.

    python3 -I check_manifest.py            # all rows
    python3 -I check_manifest.py -v         # also the rows that agree

Output: one line per row, OK / MISMATCH / TEX-CHANGED / NOCHECK (no automatic source), then the
counts. Run directories are found as red_gpu/*/multiconf; paths are printed as red_gpu/X/...
Read only: it writes nothing.
"""
import csv
import glob
import math
import os
import re
import statistics
import sys
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
_mc = sorted(glob.glob("/home/chen/red_gpu/*/multiconf"))
MC = _mc[0] if _mc else None
G = os.path.dirname(MC) if MC else None
AR = MC + "/autoR" if MC else None
VERBOSE = "-v" in sys.argv


def hide(s):
    return re.sub(r"/home/chen/red_gpu/[^/ ]+", "red_gpu/X", str(s))


def real(p):
    """red_gpu/X/... of the manifest -> the path on this host."""
    return p.replace("red_gpu/X", G, 1) if p.startswith("red_gpu/X") else p


# ---------------------------------------------------------------- formatting
def hu(x, nd=0):
    """Round half up (the rule of the note's appendix)."""
    d = Decimal(repr(round(float(x), 9)))  # round(.., 9) removes the float error of a mean (9.15 -> 9.149999...)
    if nd < 0:
        f = Decimal(10) ** (-nd)
        return str(int((d / f).quantize(Decimal(1), rounding=ROUND_HALF_UP) * f))
    return str(d.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def med(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def rng(v, nd=0):
    a, b = hu(min(v), nd), hu(max(v), nd)
    return a if a == b else f"{a}-{b}"


def mean(v):
    return sum(v) / len(v)


def norm(s):
    """A printed cell or value to a comparable string."""
    s = str(s)
    s = re.sub(r"\\textcolor\{red\}\{New!!!\}", "", s)
    s = re.sub(r"\\New\b\s*", "", s)  # the marker of new text in the draft
    s = s.replace("\\,", "").replace("~", " ").replace("$", "").replace("{", "").replace("}", "")
    s = s.replace("--", "-").replace("\\times10^", "e").replace("\\ge", ">=").replace("\\le", "<=")
    s = s.replace("\\", "").replace("n.c.", "nc").replace("  ", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------------------------------------------------------- tex
_tex = {}


def tex_lines(f):
    if f not in _tex:
        _tex[f] = open(os.path.join(HERE, f)).read().split("\n")
    return _tex[f]


def cells(f, line):
    """The cells of the table row at file:line, without the trailing \\\\."""
    t = tex_lines(f)[line - 1].strip()
    t = re.sub(r"\\\\\s*$", "", t)
    return [norm(c) for c in t.split("&")]


# Rows are found by the table's \label and by the text they hold, never by fixed line numbers, so
# that edits elsewhere in the note do not move them.
TEX_FILES = ("MDWF_MULTIGRID_NOTE.tex", "results.tex", "results_tables.tex")


def float_span(kind, label):
    """(file, first line, last line) of the table or figure environment holding \\label{kind:label}."""
    env = {"tab": "table", "fig": "figure"}[kind]
    for f in TEX_FILES:
        L = tex_lines(f)
        for i, l in enumerate(L, 1):
            if f"\\label{{{kind}:{label}}}" in l:
                lo = max(j for j in range(1, i + 1) if re.search(r"\\begin\{" + env, L[j - 1]))
                hi = min(j for j in range(i, len(L) + 1) if re.search(r"\\end\{" + env, L[j - 1]))
                return f, lo, hi
    raise KeyError(f"no {env} {kind}:{label}")


def table_span(label):
    return float_span("tab", label)


def table_blocks(label):
    """The data rows of a table as blocks separated by \\midrule: [[(line, cells), ...], ...]. Rows
    before the first \\midrule (the header) and lines that are only a \\multicolumn label are left out."""
    f, lo, hi = table_span(label)
    blocks, cur, started = [], [], False
    for i in range(lo, hi + 1):
        l = tex_lines(f)[i - 1].strip()
        if l.startswith("\\midrule"):
            if started and cur:
                blocks.append(cur)
            cur, started = [], True
        elif l.startswith("\\bottomrule"):
            break
        elif started and "&" in l and l.rstrip().endswith("\\\\"):
            cur.append((i, cells(f, i)))
    if cur:
        blocks.append(cur)
    return blocks


def table_rows_of(label, block=0):
    return [c for _, c in table_blocks(label)[block]]


def paragraph_span(f, phrase):
    """(first line, last line) of the paragraph of file f holding `phrase` (matched after norm)."""
    L = tex_lines(f)
    want = norm(phrase)
    hits = [i for i in range(1, len(L) + 1) if want in norm(L[i - 1])]
    if len(hits) != 1:
        raise KeyError(f"{f}: phrase {phrase!r} found {len(hits)} times")
    i = hits[0]
    lo = i
    while lo > 1 and L[lo - 2].strip():
        lo -= 1
    hi = i
    while hi < len(L) and L[hi].strip():
        hi += 1
    return lo, hi


def locate(where):
    """file:where of the manifest -> (file, first line, last line). `where` is a line range (a-b), a
    table or figure (tab:label, fig:label) or a phrase in quotes ("...") naming the paragraph."""
    f, w = where.split(":", 1)
    if w.startswith(("tab:", "fig:")):
        ft, lo, hi = float_span(w[:3], w[4:])
        if ft != f:
            raise KeyError(f"{w} is in {ft}, not {f}")
        return f, lo, hi
    if w.startswith('"') and w.endswith('"'):
        lo, hi = paragraph_span(f, w[1:-1])
        return f, lo, hi
    a = [int(x) for x in w.split("-")]
    return f, a[0], a[-1]


# ---------------------------------------------------------------- data files
def tsv(name):
    with open(os.path.join(DATA, name)) as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"))


# ---------------------------------------------------------------- logs
P_SOLVE = re.compile(r"(GCR|CG(?: \(mixed precision\))?|BiCGStab) (\d+)(!?) iterations on the device; "
                     r"(?:(\d+) coarse applications; )?(?:bootstrap rounds added \d+ \(\d+ s\); )?worst \|Dx−b\|² (\S+); ([\d.]+) s")
P_SETUP = re.compile(r"setup on the device: (\d+) s")
P_ADDED = re.compile(r"bootstrap rounds added \d+ \((\d+) s\)")
P_ROUND = re.compile(r"bootstrap round (\d+): lowest Ritz value of \S+ ([\d.e+-]+)")
P_PEAK = re.compile(r"device [\d.]+ GB, peak ([\d.]+) GB")
_logc = {}


def resolve(path):
    """The configuration tags differ between run groups (__502 or __000502): try both."""
    path = real(path)
    if os.path.exists(path):
        return path
    for alt in (re.sub(r"__000(\d{3})", r"__\1", path), re.sub(r"__(\d{3})(?=[._])", r"__000\1", path)):
        if os.path.exists(alt):
            return alt
    return path


def has(path):
    return os.path.exists(resolve(path))


def log(path):
    path = resolve(path)
    if path not in _logc:
        _logc[path] = open(path, errors="replace").read()
    return _logc[path]


def solves(path):
    """(iterations, converged, coarse applications, seconds) of every solve line of a ruttice log."""
    out = []
    for m in P_SOLVE.finditer(log(path)):
        out.append(dict(it=int(m.group(2)), ok=m.group(3) != "!", coarse=int(m.group(4) or 0),
                        s=float(m.group(6)), worst=float(m.group(5))))
    return out


def setup_s(path):
    """Setup seconds; rounds added after a stall count into the setup (as in the data files)."""
    m = P_SETUP.findall(log(path))
    added = sum(int(x) for x in P_ADDED.findall(log(path)))
    return int(m[-1]) + added if m else None


def rounds(path):
    return [float(b) for _, b in P_ROUND.findall(log(path))]


def peak(path):
    v = [float(x) for x in P_PEAK.findall(log(path))]
    return max(v) if v else None


CFG = {"12": ["v2", "000502", "000602", "000702"], "16": ["v2", "000502", "000602", "000702"],
       "24": ["v2", "000502", "000602", "000702"], "2448": ["v2", "000702", "000802", "000902"]}


def cfgs(vol):
    return CFG[str(vol)]


# ---------------------------------------------------------------- checks
CHECKS = {}



def tklog(p):
    """The Tikhonov runs were rerun with the stall rounds of the method (fflowHPC_T71,
    ls16paper/T71t_<directory>_<name>): the log of an old tikhonov/tikhonov2/noshift16 path."""
    d, n = p.rsplit("/", 2)[-2:]
    return f"{AR}/ls16paper/T71t_{d}_{n}"


def newlog(p):
    """The multigrid runs of the tables were rerun with the adopted method (shared P^dag D P, auto +
    stall rounds; S fflowHPC_T72, ls16paper/T72_*; B fflowHPC_T74, ls16paper/T74_*, the same
    binary): the log of an old rerunT/psT path."""
    d, n = p.rsplit("/", 1)
    n = re.sub(r"^T_ms_S_", "T72_ms_sharedS_", n)
    n = re.sub(r"^T_ms_B_", "T74_ms_sharedB_", n)
    n = re.sub(r"^T_sens_stout_", "T72_sens_S_", n)
    n = re.sub(r"^T_sens_m18_", "T74_sens_B_", n)
    n = re.sub(r"^T_(ps|vol|gcrk12)_([^_]+)_", lambda m: f"{'T74' if m.group(2).startswith('B') else 'T72'}_{m.group(1)}_{m.group(2)}_", n)
    return f"{AR}/ls16paper/{n}"

def check(name):
    def deco(f):
        CHECKS[name] = f
        return f
    return deco


def ms_rows():
    return tsv("massscan_24_configs.tsv")


def ms_sel(setup, solver, alpha, mass):
    return [r for r in ms_rows() if r["setup"] == setup and r["solver"] == solver and r["alpha"] == alpha
            and r["mass"] == mass]


MASSES = ["0.1", "0.05", "0.02", "0.01", "0.005", "0.002", "0.001"]


def nrhs_fmt(x):
    """N_rhs, or --- where the multigrid solve is not faster (setup never recovered)."""
    if x < 0:
        return "-"
    return hu(x, 0) if x >= 10 else hu(x, 1)


def ms_table(setup):
    """The cells of Table massscan for one setup, from massscan_24_configs.tsv."""
    out = []
    for m in MASSES:
        cg, mg, m1 = ms_sel(setup, "CGNE_mixed", "0.6", m), ms_sel(setup, "MG", "0.6", m), ms_sel(setup, "MG", "1.0", m)
        f = lambda L, k: med([float(r[k]) for r in L])
        nr = f(mg, "setup_s") / (f(cg, "solve_s") - f(mg, "solve_s"))
        sp = [float(c["solve_s"]) / float(x["solve_s"]) for c in cg for x in mg if c["config"] == x["config"]]
        out.append([m, hu(f(cg, "iterations")), hu(f(cg, "solve_s"), 1), hu(f(mg, "iterations")),
                    hu(f(mg, "solve_s"), 1), hu(f(m1, "iterations")),
                    hu(f(m1, "solve_s"), 1), nrhs_fmt(nr), rng(sp, 1)])
    return out


def table_rows(f, first, n):
    return [cells(f, first + i) for i in range(n)]


def cols_cmp(tex, comp, cols):
    """Mismatches of the columns `cols` between tex rows and computed rows."""
    bad = []
    for t, c in zip(tex, comp):
        for j in cols:
            if norm(t[j]) != norm(c[j]):
                bad.append(f"row {t[0]} col {j}: tex {t[j]} vs {c[j]}")
    return bad


def ms_check(setup, cols):
    return cols_cmp(table_rows_of("massscan", 0 if setup == "S" else 1), ms_table(setup), cols)


for s in "SB":
    for name, cols in [("cgit", [1]), ("cgs", [2]), ("mg06", [3, 4]), ("mg10", [5, 6]), ("nrhs", [7]),
                       ("speedup", [8])]:
        CHECKS[f"massscan.{s}.{name}"] = (lambda s=s, cols=cols: ms_check(s, cols))


@check("massscan.logs")
def _():
    """massscan_24_configs.tsv against the logs: MG rows (autoR/rerunT/T_ms_*), CGNE rows (autoR/final)."""
    bad = []
    for r in ms_rows():
        c = cfgs("2448")[int(r["config"]) - 1]
        if r["solver"] == "MG":
            p = newlog(f"{AR}/rerunT/T_ms_{r['setup']}_m{r['mass']}_a{r['alpha']}__{c}.log")
            s = solves(p)[0]
            got = (s["it"], hu(s["s"], 1), setup_s(p), s["coarse"])
            want = (int(r["iterations"]), hu(float(r["solve_s"]), 1), int(r["setup_s"]), int(r["coarse_apps"]))
        else:
            kind = "mixed" if r["solver"] == "CGNE_mixed" else "double"
            p = f"{AR}/final/C_2448_{r['setup']}_{r['mass']}_{kind}__{r['config']}.log"
            s = solves(p)[0]
            got, want = (s["it"], hu(s["s"], 1)), (int(r["iterations"]), hu(float(r["solve_s"]), 1))
        if got != want:
            bad.append(f"{hide(p)}: log {got} tsv {want}")
    return bad


def ratio_growth(setup, solver):
    v = []
    for c in "1234":
        a = [r for r in ms_sel(setup, solver, "0.6", "0.1") if r["config"] == c][0]
        b = [r for r in ms_sel(setup, solver, "0.6", "0.001") if r["config"] == c][0]
        v.append(int(b["iterations"]) / int(a["iterations"]))
    return v


@check("text.growth.mg")
def _():
    v = ratio_growth("S", "MG") + ratio_growth("B", "MG")
    return [] if rng(v, 1) == "2.0-2.4" else [f"MG growth {rng(v, 1)} (per configuration, S and B)"]


@check("text.growth.cg")
def _():
    v = ratio_growth("S", "CGNE_mixed") + ratio_growth("B", "CGNE_mixed")
    return [] if rng(v, 0) == "20-32" else [f"CGNE mixed growth {rng(v, 0)}"]


@check("text.speedup.2448")
def _():
    v = []
    for s in "SB":
        cg, mg = ms_sel(s, "CGNE_mixed", "0.6", "0.001"), ms_sel(s, "MG", "0.6", "0.001")
        v += [float(c["solve_s"]) / float(x["solve_s"]) for c in cg for x in mg if c["config"] == x["config"]]
    return [] if rng(v, 1) == "6.5-10.6" else [f"speed-up {rng(v, 1)}"]


@check("text.payback")
def _():
    v = []
    for s in "SB":
        cg, mg = ms_sel(s, "CGNE_mixed", "0.6", "0.001"), ms_sel(s, "MG", "0.6", "0.001")
        v += [float(x["setup_s"]) / (float(c["solve_s"]) - float(x["solve_s"])) for c in cg for x in mg
              if c["config"] == x["config"]]
    return [] if rng(v, 1) == "2.5-4.7" else [f"payback {rng(v, 1)}"]


@check("text.payback.ps")
def _():
    bad = []
    for s in "SB":
        for t in ms_table(s):
            if float(t[0]) <= 0.01 and float(t[7]) > 12:
                bad.append(f"{s} m={t[0]}: N_rhs {t[7]} > 12")
    return bad


@check("text.alpha1.extra")
def _():
    d = []
    for s in "SB":
        for t in ms_table(s):
            d.append(int(t[5]) - int(t[3]))
    return [] if (min(d), max(d)) == (1, 3) else [f"alpha=1 minus 0.6: {min(d)}..{max(d)}"]


@check("text.faster.every.mass")
def _():
    bad = []
    for s in "SB":
        for t in ms_table(s):
            # the text states m = 0.1 apart: similar times (S 3.4 vs 3.2 s, B 3.7 vs 3.9 s)
            if t[0] == "0.1":
                if (t[2], t[4]) != {"S": ("3.2", "3.4"), "B": ("3.9", "3.7")}[s]:
                    bad.append(f"{s} m=0.1: CGNE {t[2]} s, MG {t[4]} s (text)")
            elif float(t[8].split("-")[0]) <= 1:
                bad.append(f"{s} m={t[0]} speed-up {t[8]}")
    return bad


# ---- memory
def mg2448_logs():
    return sorted(glob.glob(f"{AR}/ls16paper/T72_ms_sharedS_*.log") + glob.glob(f"{AR}/ls16paper/T74_ms_sharedB_*.log"))


def ps2448_logs():
    return sorted(glob.glob(f"{AR}/ls16paper/T72_ps_S*.log") + glob.glob(f"{AR}/ls16paper/T74_ps_B*.log"))


@check("text.memory.mg")
def _():
    v = [peak(p) for p in mg2448_logs() + ps2448_logs()]
    r = f"{min(v):.1f}-{max(v):.1f}"
    return [] if (round(min(v)) >= 20 and math.ceil(max(v)) <= 23) else [f"device peak of 24^3x48 MG runs {r} GB"]


@check("text.memory.k")
def _():
    v = [peak(p) for p in mg2448_logs() + ps2448_logs()]
    return [] if (round(min(v)) == 18 and math.ceil(max(v)) == 21) else [f"device peak of 24^3x48 MG runs {min(v):.1f}-{max(v):.1f} GB (text 18-21)"]


@check("text.memory.cg")
def _():
    v = [peak(p) for p in glob.glob(f"{AR}/final/C_2448_*_mixed__*.log")]
    d = [peak(p) for p in glob.glob(f"{AR}/final/C_2448_*_double__*.log")]
    out = []
    if hu(max(v), 1) != "7.7":
        out.append(f"mixed peak {min(v)}-{max(v)}")
    if hu(max(d), 1) != "7.4":
        out.append(f"double peak {min(d)}-{max(d)}")
    return out


# ---- CGNE double vs mixed (appendix)
@check("text.mixed.vs.double")
def _():
    it, tm = [], []
    for r in ms_rows():
        if r["solver"] != "CGNE_mixed":
            continue
        d = [x for x in ms_sel(r["setup"], "CGNE", "0.6", r["mass"]) if x["config"] == r["config"]][0]
        it.append((r["setup"], float(r["mass"]), int(r["iterations"]) / int(d["iterations"])))
        tm.append(float(r["solve_s"]) / float(d["solve_s"]))
    within = [x for s, m, x in it if not (s == "S" and m <= 0.002)]
    out = []
    if max(abs(x - 1) for x in within) > 0.01:
        out.append(f"iterations outside S m<=0.002 differ up to {max(abs(x-1) for x in within):.3f}")
    worst = max(x for s, m, x in it)
    if hu((worst - 1) * 100) != "67":
        out.append(f"up to {(worst-1)*100:.1f}% more")
    if rng(tm, 2) != "0.53-0.88":
        out.append(f"time ratio {rng(tm, 2)}")
    return out


# ---- bandwidth
@check("text.bandwidth")
def _():
    t = log(f"{MC}/cgneT/C_2448_S_0.001_double__1.log")
    m = re.search(r"([\d.]+) GFlop/s, ([\d.]+) Flop/byte", t)
    gbs = float(m.group(1)) / float(m.group(2))
    return [f"counted bandwidth {gbs:.0f} GB/s (to compare with the spec peak by hand)"]


# ---- Bridge++
@check("bridge.table")
def _():
    rows = tsv("bridge_cgnr_24.tsv")
    tex = table_rows("results.tex", 113, 3)
    comp = [[r["mass"], f"{r['bridge_iter_min']}-{r['bridge_iter_max']}", r["ruttice_iter"],
             hu(float(r["bridge_s_per_iter"]) * 1000, 1), hu(float(r["ruttice_s_per_iter"]) * 1000, 1),
             r["ratio_per_iter"]] for r in rows]
    bad = cols_cmp(tex, comp, [1, 2, 3, 4, 5])
    for r in rows:
        p = f"{MC}/cgneT/C_2448_S_{r['mass']}_double__1.log"
        s = solves(p)[0]
        if (s["it"], hu(s["s"], 1)) != (int(r["ruttice_iter"]), hu(float(r["ruttice_s"]), 1)):
            bad.append(f"{hide(p)} {s['it']} {s['s']} vs tsv {r['ruttice_iter']} {r['ruttice_s']}")
    return bad


@check("text.bridge")
def _():
    rows = tsv("bridge_cgnr_24.tsv")
    dev = [abs(int(r["ruttice_iter"]) - int(x)) / int(r["ruttice_iter"]) for r in rows
           for x in (r["bridge_iter_min"], r["bridge_iter_max"])]
    rat = [float(r["ratio_per_iter"]) for r in rows]
    out = []
    if max(dev) >= 0.05:
        out.append(f"iterations differ up to {max(dev):.3f}")
    if rng(rat, 2) != "1.56-1.84":
        out.append(f"ratio {rng(rat, 2)}")
    return out


# ---- point source
def ps_row(s, m):
    """The cells of the row (setup s, mass m) of Table pointsource."""
    return [c for c in table_rows_of("pointsource") if c[0] == s and c[1] == m][0]


def ps_rows():
    return tsv("pointsource_24_configs.tsv") + [dict(r, config="1") for r in tsv("pointsource_24.tsv")]


@check("ps.mg.0001")
def _():
    bad = []
    for s in "SB":
        t = ps_row(s, "0.001")
        su, it, sec = [], [], []
        for c in cfgs("2448"):
            p = newlog(f"{AR}/rerunT/T_ps_{s}__{c}.log")
            su.append(setup_s(p))
            sv = solves(p)
            it += [x["it"] for x in sv]
            sec += [x["s"] for x in sv]
        comp = [rng(su), rng(it), rng(sec, 1)]
        for j, v in zip((2, 3, 4), comp):
            if norm(t[j]) != v:
                bad.append(f"{s} col {j}: tex {t[j]} vs logs {v}")
    return bad


@check("ps.mg.001")
def _():
    bad = []
    for s in "SB":
        t = ps_row(s, "0.01")
        p = newlog(f"{AR}/psT/T_ps_{s}_m0.01__v2.log")
        sv = solves(p)
        comp = [str(setup_s(p)), rng([x["it"] for x in sv]), rng([x["s"] for x in sv], 1)]
        for j, v in zip((2, 3, 4), comp):
            if norm(t[j]) != v:
                bad.append(f"{s} col {j}: tex {t[j]} vs logs {v}")
    return bad


def ps_cg_logs(s, m):
    tag = "stout" if s == "S" else "m18"
    if m == "0.01":
        return [f"{AR}/truestop/ps_{tag}_m0.01__v2.log"]
    return [f"{AR}/truestop/ps_{tag}_m0.001__{c}.log" for c in cfgs("2448")]


@check("ps.cg")
def _():
    bad = []
    for s, m in (("S", "0.001"), ("B", "0.001"), ("S", "0.01"), ("B", "0.01")):
        t = ps_row(s, m)
        sv = [x for p in ps_cg_logs(s, m) for x in solves(p)]
        comp = [rng([x["it"] for x in sv]), rng([x["s"] for x in sv], 1)]
        for j, v in zip((5, 6), comp):
            if norm(t[j]) != v:
                bad.append(f"{s} m={m} col {j}: tex {t[j]} vs logs {v}")
    return bad


def ps_wall(s, m):
    """Wall time (setup + 12 solves) of MG and of CGNE per configuration, from the data files."""
    mg = {r["config"]: float(r["wall_s"]) for r in ps_rows() if r["setup"] == s and r["mass"] == m and r["solver"] == "MG"}
    cg = {r["config"]: float(r["wall_s"]) for r in ps_rows() if r["setup"] == s and r["mass"] == m
          and r["solver"] == "CGNE_mixed"}
    return mg, cg


@check("ps.wall")
def _():
    bad = []
    for s, m in (("S", "0.001"), ("B", "0.001"), ("S", "0.01"), ("B", "0.01")):
        t = ps_row(s, m)
        mg, cg = ps_wall(s, m)
        comp = [rng(list(mg.values())), rng(list(cg.values()))]
        for j, v in zip((7, 8), comp):
            if norm(t[j]) != v:
                bad.append(f"{s} m={m} col {j}: tex {t[j]} vs tsv {v}")
        # wall_s of the data file against setup + the seconds of the 12 solves of the logs
        if m == "0.001":
            off = []
            for i, c in enumerate(cfgs("2448")):
                p = newlog(f"{AR}/rerunT/T_ps_{s}__{c}.log")
                off.append(mg[str(i + 1)] - setup_s(p) - sum(x["s"] for x in solves(p)))
                off.append(cg[str(i + 1)] - sum(x["s"] for x in solves(ps_cg_logs(s, m)[i])))
            bad.append(f"INFO: {s} wall_s minus (setup + 12 solves) of the logs: {min(off):.0f}..{max(off):.0f} s "
                       "(how wall_s was taken is not recorded)")
    return bad


def mres_rows():
    """m_res per configuration on 24^3x48 from the point-source logs: the mean of C_J5q/C_PS over
    4 <= t <= T-4."""
    out = {}
    for s, pre in (("S", "T72_ps_S"), ("B", "T74_ps_B")):
        for k, c in enumerate(cfgs("2448")):
            p = f"{AR}/ls16paper/{pre}__{c}.log"
            txt = open(real(p) if not os.path.exists(p) else p).read()
            rows = re.findall(r"^\s+(\d+)\s+([-0-9.e+]+)\s+\(C_J5q", txt[txt.index("residual mass m_res"):], re.M)
            v = [float(x) for t, x in rows if 4 <= int(t) <= len(rows) - 4]
            out[(s, k + 1)] = sum(v) / len(v)
    return out


@check("mres.2448")
def _():
    bad, m = [], mres_rows()
    for r in tsv("mres_2448.tsv"):
        if f"{m[(r['setup'], int(r['config']))]:.3e}" != r["m_res"]:
            bad.append(f"{r['setup']} {r['config']}: log {m[(r['setup'], int(r['config']))]:.3e} vs tsv {r['m_res']}")
    want = {s: f"{min(v for (x, _), v in m.items() if x == s) / e:.1f}--{max(v for (x, _), v in m.items() if x == s) / e:.1f}"
            for s, e in (("S", 1e-4), ("B", 1e-3))}
    row = [c for blk in table_blocks("setups") for _, c in blk if "residual mass" in c[0]]
    if not row or [norm(x) for x in row[0][1:]] != [norm(f"({want['S']})\\times10^-4"), norm(f"({want['B']})\\times10^-3")]:
        bad.append(f"Table setups m_res {row[0][1:] if row else None} vs logs {want}")
    return bad


@check("text.ls16.cgne")
def _():
    """24^4 L_s=16: CGNE iterations, solve ratios and payback of Sec. ls16comp from the logs."""
    import statistics
    D = f"{AR}/ls16paper"
    bad, rows = [], []
    for s, mg in (("S", "shared_S"), ("B", "split_B")):
        for k, c in enumerate(cfgs("24"), 1):
            a = open(f"{D}/T75_C_24_{s}_L16_mixed__{k}.log").read()
            b = open(f"{D}/T72_ls16_{mg}_24L16_automax8__{c}.log").read()
            m = re.search(r"GCR (\d+) iterations on the device;.*?bootstrap rounds added \d+ \(([0-9.]+) s\).*?; ([0-9.]+) s,", b)
            rows.append(dict(setup=s, config=str(k),
                             cg_it=re.search(r"CG \(mixed precision\) (\d+) iterations", a).group(1),
                             cg_s=re.search(r"; ([0-9.]+) s,", a).group(1), mg_it=m.group(1), mg_s=m.group(3),
                             setup_s=re.search(r"setup on the device: (\d+) s", b).group(1), added_s=m.group(2)))
    for r, f in zip(rows, tsv("ls16_cgne.tsv")):
        if any(norm(r[k]) != norm(f[k]) for k in r):
            bad.append(f"log {r} vs tsv {f}")
    txt = " ".join(tex_lines("results.tex"))
    for s in "SB":
        R = [r for r in rows if r["setup"] == s]
        it = rng([int(r["cg_it"]) for r in R])
        ratio = {r["config"]: float(r["cg_s"]) / float(r["mg_s"]) for r in R}
        pay = rng([(float(r["setup_s"]) + float(r["added_s"])) / (float(r["cg_s"]) - float(r["mg_s"])) for r in R], 1)
        main = rng([v for k, v in ratio.items() if not (s == "B" and k == "3")], 1)
        for want in (it, main, pay):
            if norm(want.replace("-", "--")) not in norm(txt):
                bad.append(f"{s}: {want} not in results.tex")
    if hu(float(rows[6]["cg_s"]) / float(rows[6]["mg_s"]), 1) != "2.1":
        bad.append("B config 3 ratio")
    return bad


@check("text.ps.ratio")
def _():
    v = []
    for s in "SB":
        mg, cg = ps_wall(s, "0.001")
        v += [mg[c] / cg[c] for c in mg]
    out = [] if rng(v, 2) == "0.29-0.48" else [f"0.001 ratio {rng(v, 2)}"]
    for s, want in (("S", "0.79"), ("B", "0.88")):
        mg, cg = ps_wall(s, "0.01")
        if hu(mg["1"] / cg["1"], 2) != want:
            out.append(f"{s} m=0.01 ratio {mg['1']/cg['1']:.3f}")
    return out


@check("ps.correlator")
def _():
    v = [float(r.get("PS_rel_diff_t0_3") or r.get("PS_rel_diff_t0-3") or "nan") for r in ps_rows()
         if r["solver"] == "MG" and (r.get("PS_rel_diff_t0_3") or r.get("PS_rel_diff_t0-3"))]
    return [f"pseudoscalar correlator MG vs CGNE, relative difference t=0..3: max {max(v):.1e} ({len(v)} runs)"]


# ---- volume
def vol_rows():
    return tsv("volume_configs.tsv")


def vol_sel(setup, vol, method):
    if vol == "2448":
        solver = {"cgm": "CGNE_mixed", "mg": "MG", "cgd": "CGNE"}[method]
        return [dict(iterations=r["iterations"], solve_s=r["solve_s"], setup_s=r["setup_s"]) for r in
                ms_sel(setup, solver, "0.6", "0.001")]
    return [r for r in vol_rows() if r["setup"] == setup and r["volume"] == vol and r["mass"] == "0.001"
            and r["method"] == method]


def vol_cells(setup):
    out = {"cgit": [], "cgs": [], "bit": [], "bs": [], "mgit": [], "mgs": []}
    bl = {r["volume"]: r for r in tsv("baseline_volume.tsv") if r["setup"] == setup and r["mass"] == "0.001"
          and r["method"] == "bicg"}
    bl["2448"] = [r for r in tsv("baseline_mass_2448.tsv") if r["setup"] == setup and r["mass"] == "0.001"
                  and r["method"] == "bicg"][0]
    for v in ("12", "16", "24", "2448"):
        cg, mg = vol_sel(setup, v, "cgm"), vol_sel(setup, v, "mg")
        out["cgit"].append(rng([float(r["iterations"]) for r in cg]))
        out["cgs"].append(rng([float(r["solve_s"]) for r in cg], 1))
        out["bit"].append(bl[v]["iterations"])
        out["bs"].append(hu(float(bl[v]["solve_s"]), 1))
        out["mgit"].append(rng([float(r["iterations"].strip("!")) for r in mg]))
        out["mgs"].append(rng([float(r["solve_s"]) for r in mg], 1) + f" (+{hu(med([float(r['setup_s']) for r in mg]))})")
    return out


def vol_check(setup, key, row):
    t = table_rows_of("volume", 0 if setup == "S" else 1)[row][3:]
    c = vol_cells(setup)[key]
    return [f"{setup} {key} col {j}: tex {a} vs {b}" for j, (a, b) in enumerate(zip(t, c)) if norm(a) != norm(b)]


for s in "SB":
    for k, row in (("cgit", 0), ("cgs", 1), ("bit", 2), ("bs", 3), ("mgit", 4), ("mgs", 5)):
        CHECKS[f"volume.{s}.{k}"] = (lambda s=s, k=k, row=row: vol_check(s, k, row))


@check("volume.logs")
def _():
    bad = []
    for r in vol_rows():
        if r["mass"] != "0.001":
            continue
        c = cfgs(r["volume"])[int(r["config"]) - 1]
        if r["method"] == "mg":
            p = newlog(f"{AR}/rerunT/T_vol_{r['setup']}_{r['volume']}__{c}.log")
        else:
            kind = "mixed" if r["method"] == "cgm" else "double"
            p = f"{AR}/final/C_{r['volume']}_{r['setup']}_0.001_{kind}__{r['config']}.log"
        s = solves(p)[0]
        if (s["it"], hu(s["s"], 1)) != (int(r["iterations"].strip("!")), hu(float(r["solve_s"]), 1)):
            bad.append(f"{hide(p)}: log {s['it']} {s['s']} tsv {r['iterations']} {r['solve_s']}")
    return bad


@check("text.volume.growth")
def _():
    """Growth 12^4 -> 24^3x48 per configuration (configuration i of one volume against i of the other)."""
    bad = []
    for s, w_mg in (("S", "0.95-1.83"), ("B", "1.31-1.38")):
        mg = [float(b["iterations"].strip("!")) / float(a["iterations"].strip("!"))
              for a, b in zip(vol_sel(s, "12", "mg"), vol_sel(s, "2448", "mg"))]
        if rng(mg, 2) != w_mg:
            bad.append(f"{s} MG growth {rng(mg, 2)} (text {w_mg})")
    cg = [float(b["iterations"]) / float(a["iterations"]) for s in "SB"
          for a, b in zip(vol_sel(s, "12", "cgm"), vol_sel(s, "2448", "cgm"))]
    if rng(cg) != "7-25":
        bad.append(f"CGNE growth {rng(cg)} (text 7-25)")
    return bad


@check("text.volume.order")
def _():
    out = []
    for s in "SB":
        for v in ("12", "16", "24", "2448"):
            cg = [float(r["solve_s"]) for r in vol_sel(s, v, "cgm")]
            mg = [float(r["solve_s"]) for r in vol_sel(s, v, "mg")]
            out.append(f"{s} {v}: CGNE {min(cg)}-{max(cg)} s, MG {min(mg)}-{max(mg)} s")
    return out


# ---- baselines without the multigrid
@check("text.nomg")
def _():
    out = []
    bl = tsv("baseline_mass_2448.tsv")
    for s in "SB":
        r = []
        slower = []
        for m in MASSES:
            b = [x for x in bl if x["setup"] == s and x["mass"] == m and x["method"] == "bicg"][0]
            ch = [x for x in bl if x["setup"] == s and x["mass"] == m and x["method"] == "cheb"][0]
            d = [x for x in ms_sel(s, "CGNE", "0.6", m) if x["config"] == "1"][0]
            mx = [x for x in ms_sel(s, "CGNE_mixed", "0.6", m) if x["config"] == "1"][0]
            r.append(int(b["iterations"]) / int(d["iterations"]))
            slower.append(float(b["solve_s"]) > float(mx["solve_s"]))
            if not (int(ch["iterations"]) < int(b["iterations"]) and float(ch["solve_s"]) > float(b["solve_s"])):
                out.append(f"{s} m={m}: GCR(2)-Chebyshev {ch['iterations']} it {ch['solve_s']} s vs BiCGStab {b['iterations']} {b['solve_s']}")
        want = "0.53-0.99" if s == "S" else "0.40-0.50"
        if rng(r, 2) != want:
            out.append(f"{s} BiCGStab/CGNE-double iterations {rng(r, 2)} (tex {want})")
        if not all(slower):
            out.append(f"{s}: BiCGStab not slower than mixed CGNE at every mass")
    return out


# ---- sensitivity, costs
def sens(setup, change):
    return [r for r in tsv("sensitivity_12_configs.tsv") if r["setup"] == setup and r["change"] == change]


@check("sens.logs")
def _():
    bad = []
    for r in tsv("sensitivity_12_configs.tsv"):
        c = cfgs("12")[int(r["config"]) - 1]
        p = newlog(f"{AR}/rerunT/T_sens_{r['change']}__{c}.log")
        s = solves(p)[0]
        it = f"{s['it']}{'' if s['ok'] else '!'}"
        if (it, setup_s(p), hu(s["s"], 1)) != (r["iterations"], int(r["setup_s"]), hu(float(r["solve_s"]), 1)):
            bad.append(f"{hide(p)}: log {it} {setup_s(p)} {s['s']} vs tsv {r['iterations']} {r['setup_s']} {r['solve_s']}")
    return bad


@check("sens.rounds")
def _():
    out = []
    for s, pre, want in (("S", "stout", 2), ("B", "m18", 3)):
        n = [len(rounds(newlog(f"{AR}/rerunT/T_sens_{pre}_base__{c}.log"))) for c in cfgs("12")]
        if set(n) != {want}:
            out.append(f"{s}: rounds {n}")
    return out


@check("sens.cap")
def _():
    v = set()
    for p in glob.glob(f"{AR}/rerunT/T_sens_*.yaml"):
        m = re.search(r"maximum_number_of_iteration\s*:\s*(\d+)", open(p).read())
        v.add(m.group(1))
    return [f"outer iteration limit in the T_sens yamls: {sorted(v)} (caption and figures.py use 1000)"]


SENS_ROWS = [("base", None)] + [("block", v) for v in ("2", "3", "6")] + \
    [("vectors", v) for v in ("8", "16", "24", "48")] + [("steps", v) for v in ("4", "6", "8", "12", "16")] + \
    [("ratio", v) for v in ("5", "10", "30", "100")] + [("coarse", v) for v in ("1.0e-1", "1.0e-4", "1.0e-8")] + \
    [("bootstrap", v) for v in ("0", "1", "3")]
SENS_BASE = {"S": {"steps": "8", "ratio": "10"}, "B": {"steps": "12", "ratio": "30"}}


def sens_cells(setup, key, v):
    """The six cells of one action in Table sensitivity: the iterations on configurations 1-4
    (st. = stall at 8 rounds, n.c. = 1000 iterations), the median setup seconds over the four
    and the median solve seconds over the converged ones."""
    pre = "stout" if setup == "S" else "m18"
    ch = f"{pre}_base" if key == "base" else f"{pre}_{key}_{v}"
    rows = sorted(sens(setup, ch), key=lambda r: int(r["config"]))
    if not rows and SENS_BASE[setup].get(key) == v:
        return ["\\multicolumn{6}{c}{(base)}"]
    if len(rows) != 4:
        return ["?"]
    it = ["n.c." if r["iterations"] == "1000!" else ("st." if "!" in r["iterations"] else r["iterations"])
          for r in rows]
    good = [float(r["solve_s"]) for r in rows if "!" not in r["iterations"]]
    return it + [hu(med([float(r["setup_s"]) for r in rows])), hu(med(good), 1) if good else "--"]


@check("sens.table")
def _():
    bad = []
    got = [c for blk in table_blocks("sensitivity") for _, c in blk]
    if len(got) != len(SENS_ROWS):
        return [f"rows: tex {len(got)} vs {len(SENS_ROWS)}"]
    for t, (key, v) in zip(got, SENS_ROWS):
        want = sens_cells("S", key, v) + sens_cells("B", key, v)
        if [norm(x) for x in t[2:]] != [norm(x) for x in want]:
            bad.append(f"{key} {v}: tex {t[2:]} vs sensitivity tsv {want}")
    return bad


@check("costs.tsv")
def _():
    bad = []
    for r in tsv("costs_12.tsv"):
        rows = sens(r["setup"], ("stout_" if r["setup"] == "S" else "m18_") + r["change"].replace("block", "block_")
                    .replace("vectors", "vectors_").replace("steps", "steps_").replace("bootstrap", "bootstrap_"))
        if not rows:
            continue
        m = med([float(x["setup_s"]) for x in rows])
        if hu(m) != hu(float(r["setup_s"])):
            bad.append(f"{r['setup']} {r['change']}: costs setup {r['setup_s']} vs median {m}")
    return bad


@check("text.blocks6")
def _():
    th = rounds(newlog(f"{AR}/rerunT/T_sens_stout_block_6__502.log"))
    g2, g3 = th[0] / th[1], th[1] / th[2]
    return [] if (hu(g2, 1), hu(g3, -1)) == ("3.2", "310") else [f"gains {g2:.2f} {g3:.0f}"]


# ---- probe pairs (two.sh reran the jobs that ended after one round; old logs in old1/)
P_END = re.compile(r"bootstrap round (\d+) not needed: its cycle lowers ([\d.e+-]+) to ([\d.e+-]+)")


def pairs():
    out = []
    for l in open(f"{AR}/two_jobs.txt"):
        g, t = l.strip().split("/")
        e = P_END.findall(log(f"{AR}/{g}/old1/{t}.log"))
        if not e or e[0][0] != "2":
            continue
        th1, pr = float(e[0][1]), float(e[0][2])
        th2 = rounds(f"{AR}/{g}/{t}.log")[1]
        out.append((g, t, (th1 / th2) / (th1 / pr)))
    return out


@check("text.probe")
def _():
    rr = [x for g, t, x in pairs() if g == "rerunT"]
    msr = [x for g, t, x in pairs() if t.startswith("T_ms")]
    allp = [x for g, t, x in pairs()]
    out = [f"rerunT pairs {len(rr)}, median {med(rr):.3f}; mass scan {rng(msr, 2)}; all groups {len(allp)} "
           f"pairs, median {med(allp):.3f}; all > 1: {all(x > 1 for x in allp)}"]
    return out


@check("text.autorounds")
def _():
    out = []
    for s in "SB":
        for m in MASSES:
            n = [len(rounds(newlog(f"{AR}/rerunT/T_ms_{s}_m{m}_a0.6__{c}.log"))) for c in cfgs("2448")]
            fm = float(m)
            if fm >= 0.02 and set(n) != {2} or fm <= 0.002 and set(n) != {3}:
                out.append(f"{s} m={m}: rounds {n}")
    its = {s: [solves(newlog(f"{AR}/rerunT/T_ms_{s}_m0.001_a0.6__{c}.log"))[0]["it"] for c in cfgs("2448")] for s in "SB"}
    if (rng(its["S"]), rng(its["B"])) != ("18-22", "16-17"):
        out.append(f"m=0.001 iterations {its}")
    return out


@check("text.theta")
def _():
    out = []
    ff = re.compile(r"filter on the device: Ritz values of \S+ ([\d.e+-]+) \.\.")
    for s in "SB":
        th0 = [float(ff.search(log(p)).group(1)) for p in glob.glob(newlog(f"{AR}/rerunT/T_ms_{s}_") + "*_a0.6__*.log")]
        out.append(f"{s}: theta_0 {min(th0):.1e}..{max(th0):.1e}")
    for m in ("0.1", "0.001"):
        last = [rounds(newlog(f"{AR}/rerunT/T_ms_S_m{m}_a0.6__{c}.log"))[-1] for c in cfgs("2448")]
        out.append(f"S m={m}: last theta {min(last):.1e}..{max(last):.1e}")
    return out


# ---- GCR(k)
@check("gcrk.table")
def _():
    rows = tsv("gcrk12_configs.tsv")
    bad = []
    spec = [(188, "S_L_1.0e-2"), (189, "S_R_1.0e-2"), (190, "B_L_1.0e-2"), (191, "B_R_1.0e-2"), (192, "S_L_1.0e-8")]
    for line, case in spec:
        t = cells("results_tables.tex", line)
        for j, k in zip(range(2, 7), (2, 8, 16, 32, 64)):
            v = [int(r["iterations"]) for r in rows if r["case"] == f"{case}_k{k}"]
            c = hu(med(v)) if v else ""
            if norm(t[j]) != c:
                bad.append(f"{case} k={k}: tex '{t[j]}' vs median {c}")
            for r in rows:
                if r["case"] == f"{case}_k{k}":
                    p = newlog(f"{AR}/rerunT/T_gcrk12_{case}_k{k}__{cfgs('12')[int(r['config'])-1]}.log")
                    if solves(p)[0]["it"] != int(r["iterations"]):
                        bad.append(f"{hide(p)} {solves(p)[0]['it']} vs tsv {r['iterations']}")
    return bad


# ---- test vectors
TV = {"S": "T72", "B": "T74"}


@check("tvscan.table")
def _():
    bad = []
    for i, (s, nv) in enumerate([("S", 16), ("S", 24), ("S", 32), ("S", 48), ("B", 16), ("B", 24), ("B", 32), ("B", 48)]):
        t = cells("results_tables.tex", 210 + i)
        for j, vol in ((2, "24"), (3, "2448")):
            if nv == 32:
                ps = ([newlog(f"{AR}/rerunT/T_vol_{s}_24__{c}.log") for c in cfgs("24")] if vol == "24" else
                      [newlog(f"{AR}/rerunT/T_ms_{s}_m0.001_a0.6__{c}.log") for c in cfgs("2448")])
            else:
                ps = [f"{AR}/ls16paper/{TV[s]}_tv{vol}_{s}_nv{nv}__{c}.log" for c in cfgs(vol)]
            ps = [p for p in ps if has(p)]
            if not ps:
                c = "not run"
            else:
                sv = [solves(p)[0] for p in ps]
                nc = sum(not x["ok"] for x in sv)
                good = [x["it"] for x in sv if x["ok"]]
                c = (rng(good) if good else "") + (f", nc ({nc})" if nc and good else f"nc ({nc})" if nc else "")
            if norm(t[j]) != norm(c):
                bad.append(f"{s} {nv} {vol}: tex {t[j]} vs logs {c}")
    return bad



# The numbers of the removed tables gcrk, tvscan, fov, spectrum and pseudo now stand in the text;
# these checks recompute them and compare with the printed values.
@check("text.gcrk")
def _():
    rows = tsv("gcrk12_configs.tsv")
    m = lambda case, k: hu(med([int(r["iterations"]) for r in rows if r["case"] == f"{case}_k{k}"]))
    got = {c: (m(c + "_1.0e-2", 2), m(c + "_1.0e-2", 32)) for c in ("S_L", "S_R", "B_L", "B_R")}
    want = {"S_L": ("13", "11"), "S_R": ("13", "12"), "B_L": ("13", "12"), "B_R": ("15", "14")}
    bad = [f"{c} GCR(2) vs GCR(32): {got[c]} (text {want[c]})" for c in want if got[c] != want[c]]
    tight = (m("S_L_1.0e-8", 2), m("S_L_1.0e-8", 8), m("S_L_1.0e-8", 16), m("S_L_1.0e-8", 32), m("S_L_1.0e-8", 64))
    if tight != ("19", "16", "15", "15", "15"):
        bad.append(f"S_L 1e-8, GCR(2, 8, 16, 32, 64): {tight} (text 19, 16, 15 for k>=16)")
    return bad


def tv_cell(s, nv, vol):
    if nv == 32:
        ps = ([newlog(f"{AR}/rerunT/T_vol_{s}_24__{c}.log") for c in cfgs("24")] if vol == "24" else
              [newlog(f"{AR}/rerunT/T_ms_{s}_m0.001_a0.6__{c}.log") for c in cfgs("2448")])
    else:
        ps = [f"{AR}/ls16paper/{TV[s]}_tv{vol}_{s}_nv{nv}__{c}.log" for c in cfgs(vol)]
    sv = [solves(p)[0] for p in ps if has(p)]
    return [x["it"] for x in sv if x["ok"]], sum(not x["ok"] for x in sv), len(sv)


@check("text.tv")
def _():
    out = []
    for s in "SB":
        for nv in (16, 24, 32, 48):
            for vol in ("24", "2448"):
                ok, nc, n = tv_cell(s, nv, vol)
                out.append(f"{s} n_v={nv} {vol}: " + (f"{rng(ok)}" if ok else "-") + (f", {nc} of {n} not converged" if nc else "") + ("" if n else " not run"))
    b32 = tv_cell("B", 32, "24")[0] + tv_cell("B", 32, "2448")[0]
    s32 = tv_cell("S", 32, "24")[0] + tv_cell("S", 32, "2448")[0]
    bad = []
    if rng(b32) != "15-17":
        bad.append(f"B n_v=32 on 24^4 and 24^3x48: {rng(b32)} (text 15-17)")
    if rng(s32) != "14-22":
        bad.append(f"S n_v=32 on 24^4 and 24^3x48: {rng(s32)} (text 14-22)")
    want = {("S", 24): "26-96", ("B", 24): "23-33", ("B", 16): "51-70"}
    for (s, nv), w in want.items():
        v = tv_cell(s, nv, "24")[0] + tv_cell(s, nv, "2448")[0]
        if rng(v) != w:
            bad.append(f"{s} n_v={nv}: {rng(v)} (text {w})")
    nc16 = tv_cell("S", 16, "24")[1] + tv_cell("S", 16, "2448")[1]
    if nc16 != 5:
        bad.append(f"S n_v=16: {nc16} of 8 not converged (text five)")
    v48 = tv_cell("S", 48, "24")[0] + tv_cell("B", 48, "24")[0]
    if rng(v48) != "10-11":
        bad.append(f"n_v=48 on 24^4: {rng(v48)} (text 10-11)")
    pk = max(float(x) for c in cfgs("24") for t in "SB"
             for x in re.findall(r"device [0-9.]+ GB, peak ([0-9.]+) GB", log(f"{AR}/ls16paper/{TV[t]}_tv24_{t}_nv48__{c}.log")))
    if f"{pk:.1f}" != "15.6":
        bad.append(f"n_v=48 on 24^4 device peak {pk:.1f} GB (text 15.6)")
    return bad + ["INFO: " + x for x in out]


@check("text.fov")
def _():
    bad = []
    want = {"parts12_S": ("2.2-3.1e3", "6.8-10.4", "-2.85 to -1.73"), "parts12_B": ("1.7-2.0e3", "3.7-4.2", "-0.86 to -0.63"),
            "parts12_S0": (None, None, "0.23 to 0.33")}
    for pre, (e_w, m_w, w_w) in want.items():
        P = [parts(f"{pre}__{c}") for c in ("v2", "502", "602", "702")]
        e = [p["E"][2] for p in P]
        got = (f"{hu(min(e)/1e3,1)}-{hu(max(e)/1e3,1)}e3", rng([p["M"][2] for p in P], 1),
               f"{hu(min(p['M'][0] for p in P), 2)} to {hu(max(p['M'][0] for p in P), 2)}")
        for name, g, w in zip(("||I-AE||", "||I-AM||", "min Re W(AM)"), got, (e_w, m_w, w_w)):
            if w is not None and g != w:
                bad.append(f"{pre} {name}: logs {g} (text {w})")
    return bad


@check("text.spectrum")
def _():
    bad = []
    for tag, w in (("far12_S_R__v2", "0.869"), ("far12_B_R__v2", "0.837"), ("far12_S_L__v2", "0.862"), ("far12_B_L__v2", "0.834")):
        arn, fr = far(tag)
        g = hu(min(float(a) for a, b, k in arn), 3)
        if g != w:
            bad.append(f"{tag} min Re {g} (text {w})")
    for s, w in (("S", "0.728-0.806"), ("B", "0.752-0.804")):
        mins = [min(float(a) for a, b, k in far(f"far16_{s}__{c}")[0]) for c in ("v2", "502", "602", "702")]
        if rng(mins, 3) != w:
            bad.append(f"16^4 {s} min Re {rng(mins, 3)} (text {w})")
    return bad


@check("text.pseudo")
def _():
    bad = []
    pz = re.compile(r"pseudo z = ([+-][\d.]+) ([+-][\d.]+)i: sigma_min\(z - A~ M\) = (\S+)")
    for s, c, r, n, w in (("S", 1.0, 0.6, 160, ("0.0180", "0.0062")), ("B", 1.4, 0.93, 96, ("0.1144", "0.0840"))):
        pts = [(float(a), float(b), float(x)) for a, b, x in pz.findall(log(f"{AR}/pseudoT/ps12_{s}__v2.log"))]
        circ = [x for a, b, x in pts if abs(math.hypot(a - c, b) - r) < 2e-3]
        mn = min(circ)
        g = (f"{mn:.4f}", f"{mn - math.pi * r / n:.4f}")
        if len(circ) != n or g != w:
            bad.append(f"{s}: {len(circ)} points (text {n}), min sigma, eps {g} (text {w})")
    return bad

# ---- basis lifts
@check("basis.table")
def _():
    rows = tsv("basis_configs.tsv")
    bad = []
    for i, (lift, y) in enumerate([("st", "16"), ("sds", "16"), ("s", "16"), ("s", "32")]):
        t = table_rows_of("basischoice")[i]
        comp = []
        for lat in ("12", "16"):
            for s in "SB":
                it = [r["iterations"] for r in rows if r["lattice"] == lat and r["setup"] == s and r["lifts"] == lift
                      and r["y_vectors"] == y]
                nc = sum("!" in x for x in it)
                good = [int(x) for x in it if "!" not in x]
                if nc == 2:
                    c = rng(good) + " [2]"
                else:
                    c = hu(med([int(x) if "!" not in x else 10 ** 9 for x in it])) + (f" [{nc}]" if nc else "")
                comp.append(c)
        for s in "SB":
            r = [r for r in rows if r["lattice"] == "2448" and r["setup"] == s and r["lifts"] == lift and r["y_vectors"] == y][0]
            comp.append(r["iterations"])
        su = [r["setup_s"] for s in "SB" for r in rows if r["lattice"] == "2448" and r["setup"] == s
              and r["lifts"] == lift and r["y_vectors"] == y]
        comp.extend(su)
        for j, c in zip(range(3, 11), comp):
            if norm(t[j]) != norm(c):
                bad.append(f"{lift} {y} col {j}: tex {t[j]} vs tsv {c}")
    for r in rows:
        p = re.search(r"(multiconf/\S+\.log)", r["source"])
        if p:
            p = MC + "/" + p.group(1)[len("multiconf/"):]
            s = solves(p)[0]
            if f"{s['it']}{'' if s['ok'] else '!'}" != r["iterations"]:
                bad.append(f"{hide(p)} {s['it']} vs tsv {r['iterations']}")
    return bad


@check("text.basis.setup")
def _():
    rows = tsv("basis_configs.tsv")
    v = []
    for s in "SB":
        a = [int(r["setup_s"]) for r in rows if r["lattice"] == "2448" and r["setup"] == s and r["lifts"] == "s" and r["y_vectors"] == "32"][0]
        b = [int(r["setup_s"]) for r in rows if r["lattice"] == "2448" and r["setup"] == s and r["lifts"] == "st"][0]
        v.append(a / b)
    return [] if rng(v, 1) == "1.2-1.7" else [f"setup ratio {rng(v, 1)}"]


# ---- Tikhonov
TK_ROWS = [("1", "NS12_S__v2", None), ("1a", None, "tk_v2_s2"), ("1b", None, "tk_v2_s5"), ("1c", None, "tk_v2_s6"),
           ("2", "NS12_S__000502", None), ("2a", None, "tk_502_s10"), ("3", "NS12_S__000602", None),
           ("3a", None, "tk_602_s3"), ("3b", None, "tk_602_s10"), ("4", "NS12_S__000702", "tk_702_s21")]
TAUS = ["1e-4", "3e-4", "1e-3", "3e-3", "1e-2", "3e-2"]


def it_str(p):
    s = solves(p)[0]
    return str(s["it"]) if s["ok"] else "st."


@check("tikhonov.table")
def _():
    bad = []
    for i, (row, ns, tk) in enumerate(TK_ROWS):
        t = table_rows_of("tikhonov", 0)[i]
        comp = [it_str(tklog(f"{AR}/noshift16/{ns}.log")) if ns else it_str(tklog(f"{AR}/tikhonov/{tk}_none.log"))]
        for tau in TAUS:
            if ns and tk is None:
                p = f"{AR}/tikhonov2/{ns}_{tau}.log"
            else:
                pre = "" if tau in ("1e-3", "1e-2", "3e-2") else "e"
                p = f"{AR}/tikhonov/{tk}_{pre}{tau}.log"
            comp.append(it_str(tklog(p)))
        for j, c in zip(range(1, 8), comp):
            if norm(t[j]) != c:
                bad.append(f"row {row} col {j}: tex {t[j]} vs log {c}")
    for i, (sm, pre) in enumerate([("16", "NS16_S"), ("12none", "NS12_S0")]):
        for k, c in enumerate(cfgs("12")):
            t = table_rows_of("tikhonov", 1 if sm == "16" else 2)[k]
            comp = [it_str(tklog(f"{AR}/noshift16/{pre}__{c}.log"))] + [it_str(tklog(f"{AR}/tikhonov2/{pre}__{c}_{tau}.log")) for tau in TAUS]
            for j, cc in zip(range(1, 8), comp):
                if norm(t[j]) != cc:
                    bad.append(f"{sm} config {k+1} col {j}: tex {t[j]} vs log {cc}")
    return bad


@check("text.tikhonov.seeds")
def _():
    v = [int(r["iterations"]) for r in tsv("tikhonov_seeds_12.tsv") if r["setup"] == "S"]
    return [] if (len(v), min(v), max(v)) == (40, 10, 29) else [f"{len(v)} seeds, {min(v)}-{max(v)}"]


@check("text.tikhonov.tau")
def _():
    v = []
    for b in range(3):
        for t in table_rows_of("tikhonov", b):
            v += t[2:8]
    n = [int(x) for x in v]
    return [] if (min(n), max(n)) == (11, 29) else [f"tau columns {min(n)}-{max(n)}"]


# ---- singular values
def pvsv_cells(line):
    """Table pvsv row `line` as "coarse / fine" per configuration (the table has the two in separate columns)."""
    t = table_rows_of("pvsv")[line][2:]
    return [f"{t[2 * j]} / {t[2 * j + 1]}" for j in range(len(t) // 2)]


@check("pvsv.table")
def _():
    bad = []
    sv = re.compile(r"P\^dag D_PV P: singular vector 0: sigma = ([\d.e+-]+)")
    lam = re.compile(r"^\s+0\s+\+([\d.e+-]+)", re.M)
    for line, coarse, fine in ((0, "pvsvD12_sm1", "fs_sm1_m1.0"), (1, "pvsvD12_sm0", "fs_sm0_m1.0"),
                               (2, "pvsvD16_sm1", "fs16_sm1_m1.0")):
        t = pvsv_cells(line)
        for j, c in enumerate(["v2", "502", "602", "702"]):
            cc = "v2" if c == "v2" else "000" + c
            a = float(sv.search(log(f"{AR}/pvsvD/{coarse}__{cc}.log")).group(1))
            b = math.sqrt(float(lam.search(log(f"{MC}/finesigmaA1/{fine}__{c}.log")).group(1)))
            ta = norm(t[j]).split(" / ")
            nd = [len(x.split(".")[1]) if "." in x else 0 for x in ta]
            if (hu(a, nd[0]), hu(b, nd[1])) != (ta[0], ta[1]):
                bad.append(f"line {line} config {j+1}: tex {t[j]} vs logs {a:.4g} / {b:.4g}")
    return bad


@check("text.pvsv.ratio")
def _():
    r = []
    for line in (0, 1, 2):
        for c in pvsv_cells(line):
            a, b = [float(x) for x in norm(c).split(" / ")]
            r.append((line, b / a))
    st = [x for l, x in r if l != 1]
    no = [x for l, x in r if l == 1]
    return [] if rng(st) == "9-106" else [f"stout ratio {rng(st)}, no smearing {rng(no, 1)}"]


# ---- field of values, spectrum, pseudospectra
P_PART = re.compile(r"parts A~ (S|E|M): Re W in \[([-+\d.e]+), ([-+\d.e]+)\], \|I - A~ \w\|_2 = ([\d.e+-]+)")
P_FOVA = re.compile(r"^A~   : Re of the field of values in \[([-+\d.e]+),", re.M)


def parts(tag):
    t = log(f"{AR}/fovT2/{tag}.log")
    d = {k: (float(a), float(b), float(n)) for k, a, b, n in P_PART.findall(t)}
    d["A"] = float(P_FOVA.search(t).group(1))
    return d


def sci(x):
    e = math.floor(math.log10(abs(x)))
    return f"{hu(x / 10 ** e, 1)}e{e}" if e >= 3 else (hu(x) if x >= 10 else hu(x, 2) if x < 10 else hu(x, 1))


@check("fov.table")
def _():
    bad = []
    for line, pre in ((124, "parts12_S"), (125, "parts12_S0"), (126, "parts12_B")):
        P = [parts(f"{pre}__{c}") for c in ("v2", "502", "602", "702")]
        t = cells("results_tables.tex", line)
        comp = [">=" + hu(min(p["A"] for p in P), 3),
                rng([p["S"][2] for p in P], 2),
                None,
                f"{hu(min(p['M'][0] for p in P), 2)} to {hu(max(p['M'][0] for p in P), 2)}",
                rng([p["M"][2] for p in P], 1)]
        e = [p["E"][2] for p in P]
        comp[2] = (f"{hu(min(e)/1e3,1)}e3-{hu(max(e)/1e3,1)}e3" if min(e) > 1e3 else rng(e))
        for j, c in zip(range(1, 6), comp):
            if norm(t[j]).replace(" ", "") != norm(c).replace(" ", ""):
                bad.append(f"{pre} col {j}: tex {t[j]} vs logs {c}")
    for r in tsv("fov_12_configs.tsv"):
        pre = {"S": "parts12_S", "S0": "parts12_S0", "B": "parts12_B"}.get(r["setup"])
        if pre:
            c = {"1": "v2", "2": "502", "3": "602", "4": "702"}[r["config"]]
            if abs(parts(f"{pre}__{c}")["M"][0] - float(r["re_W_AM_min"])) > 1e-6:
                bad.append(f"fov_12_configs {r['setup']} {r['config']} differs from the log")
    return bad


@check("text.fov.regulator")
def _():
    rg = re.compile(r"regulator: coarse solves to (1e-20|1e-2):  x: Re x\^dag A~ E x \S+, \|\(I - A~ E\) x\| ([\d.e+-]+), "
                    r"Re x\^dag A~ M x ([-+\d.e]+)")
    out = []
    pos = tot = 0
    fac = []
    for p in sorted(glob.glob(f"{AR}/fovT2/parts12_*.log")):
        d = {k: (float(a), float(b)) for k, a, b in rg.findall(log(p))}
        if "1e-2" in d and "1e-20" in d:
            fac.append(d["1e-20"][0] / d["1e-2"][0])
            tot += 1
            pos += d["1e-2"][1] > 0
    out.append(f"{tot} setups: |(I-AE)x| exact/1e-2 = {min(fac):.1f}..{max(fac):.1f}; Re x^dag A M x > 0 with 1e-2 in {pos} of {tot}")
    return out


@check("text.adjoint")
def _():
    v = []
    for p in glob.glob(f"{AR}/fovT2/*.log") + glob.glob(f"{AR}/pseudoT/*.log"):
        m = re.search(r"relative difference ([\d.e+-]+)", log(p))
        if m:
            v.append(float(m.group(1)))
    return [f"adjoint check, relative difference {min(v):.1e}..{max(v):.1e} ({len(v)} runs)"]


P_ARN = re.compile(r"lambda_\d+ = ([-+\d.e]+) ([-+\d.e]+)i .*?kappa = 1/\|y\^dag x\| = ([\d.e+-]+)")
P_FAR = re.compile(r"largest \|lambda - \(\+1\.000 \+0\.000i\)\| = ([\d.e+-]+): lambda = ([-+\d.e]+) ([-+\d.e]+)i .*?kappa = 1/\|y\^dag x\| = ([\d.e+-]+)")


def far(tag):
    t = log(f"{AR}/fovT2/{tag}.log")
    return P_ARN.findall(t), P_FAR.findall(t)


@check("spectrum.table")
def _():
    out = []
    for line, tag in ((146, "far12_S_R__v2"), (147, "far12_S_L__v2"), (148, "far12_B_R__v2"), (149, "far12_B_L__v2")):
        arn, fr = far(tag)
        t = cells("results_tables.tex", line)
        mn = hu(min(float(a) for a, b, k in arn), 3)
        ks = [float(k) for a, b, k in arn]
        out.append(f"{tag}: tex {t[1]} | {t[2]} | {t[3]} | {t[4]} ;; logs min Re {mn}, kappa {rng(ks,1)} ({len(ks)}), "
                   f"far {[(round(float(d),3), a, b, k) for d, a, b, k in fr[:3]]}")
    for s in "SB":
        mins = []
        for c in ("v2", "502", "602", "702"):
            arn, fr = far(f"far16_{s}__{c}")
            if arn:
                mins.append(min(float(a) for a, b, k in arn))
        out.append(f"16^4 {s}: min Re {rng(mins,3)} ({len(mins)} configurations)")
    return out


@check("spectrum.tsv")
def _():
    bad = []
    for s, tag in (("S12", "far12_S_R__v2"), ("B12", "far12_B_R__v2")):
        arn, fr = far(tag)
        rows = [r for r in tsv(f"spectrum_{s}.tsv") if r["kind"] == "smallest_re"]
        if [float(r["re"]) for r in rows] != [float(a) for a, b, k in arn]:
            bad.append(f"spectrum_{s}.tsv smallest_re differ from {tag}")
    return bad


@check("pseudo.table")
def _():
    out = []
    pz = re.compile(r"pseudo z = ([+-][\d.]+) ([+-][\d.]+)i: sigma_min\(z - A~ M\) = (\S+)")
    for s, c, r, n, line in (("S", 1.0, 0.6, 160, 171), ("B", 1.4, 0.93, 96, 172)):
        pts = [(float(a), float(b), float(x)) for a, b, x in pz.findall(log(f"{AR}/pseudoT/ps12_{s}__v2.log"))]
        circ = [x for a, b, x in pts if abs(math.hypot(a - c, b) - r) < 2e-3]
        h = 2 * math.pi * r / n
        mn = min(circ)
        t = cells("results_tables.tex", line)
        out.append(f"{s}: {len(circ)} points on the circle, min sigma {mn:.4f}, eps >= {mn - h/2:.4f}; tex {t[3]}")
    return out


@check("pseudo.tsv")
def _():
    bad = []
    pz = re.compile(r"pseudo z = ([+-][\d.]+) ([+-][\d.]+)i: sigma_min\(z - A~ M\) = (\S+)")
    for s in ("S", "B"):
        pts = pz.findall(log(f"{AR}/pseudoT/ps12_{s}__v2.log"))
        rows = tsv(f"pseudo_{s}12.tsv")
        if len(rows) != len(pts) or any(abs(float(r["sigma_min"]) - float(p[2])) > 1e-9 for r, p in zip(rows, pts)):
            bad.append(f"pseudo_{s}12.tsv differs from the log ({len(rows)} rows, {len(pts)} points)")
    return bad


# ---- history
@check("history.tsv")
def _():
    bad = []
    st = re.compile(r"seed 91 GCR step\s+\d+: \|r\|\^2/\|b\|\^2 (\S+)")
    tag = {"S": "stout", "B": "m18"}
    for r in tsv("gcr_steps_24_configs.tsv"):
        c = cfgs("2448")[int(r["config"]) - 1]
        p = f"{AR}/rerunT/T_hist_mg_{tag[r['setup']]}_m{r['mass']}_a{r['alpha']}__{c}.log"
        h = st.findall(log(p))
        if [float(x) for x in h] != [float(x) for x in r["r2_over_b2"].split()]:
            bad.append(f"{hide(p)}: {len(h)} steps vs tsv {len(r['r2_over_b2'].split())}")
    return bad


@check("text.history.factor")
def _():
    r = [x for x in tsv("gcr_steps_24.tsv") if x["setup"] == "S" and x["mass"] == "0.001" and x["alpha"] == "1.0"][0]
    v = [float(x) for x in r["r2_over_b2"].split()]
    f = [math.sqrt(v[i + 1] / v[i]) for i in range(len(v) - 1)]
    return [] if hu(med(f), 2) == "0.42" else [f"median factor per step of |r|: {med(f):.3f}"]


# ---- D-dagger
P_DT = re.compile(r"^(random b|sweep residual r)\s+(D by GCR\(2\) with M_D|GCR\((\d)\) on D† with Γ5 M_D Γ5, (\d) inner|"
                  r"dual cycle on Ã†, GCR\((\d)\)):\s+(\d+) its( \(not converged\))?", re.M)


def dagT(tag):
    d = {}
    for m in P_DT.finditer(log(f"{AR}/daggerT/{tag}.log")):
        rhs = "rand" if m.group(1) == "random b" else "res"
        if m.group(2).startswith("D by"):
            key = "D"
        elif m.group(2).startswith("GCR"):
            key = f"g{m.group(3)}_{m.group(4)}"
        else:
            key = f"dual{m.group(5)}"
        d[(key, rhs)] = (int(m.group(6)), m.group(7) is None)
    return d


def stall_cell(v, stall_at=3, halves=False):
    ok = [i for i, c in v if c]
    nc = len(v) - len(ok)
    if nc >= stall_at:
        return "stall"
    if nc == 3:  # Table b5: the median is a solve that does not converge
        return "stall [3]"
    if nc == 2:
        return rng(ok) + " [2]"
    x = med([i if c else 10 ** 9 for i, c in v])
    s = hu(x, 1) if halves and x != int(x) else hu(x)  # Table b5 prints the halves, Table c4 rounds them up
    return s + (f" [{nc}]" if nc else "")


@check("c4.table")
def _():
    bad = []
    keys = [("D", 50), ("g2_1", 51), ("g8_1", 52), ("g2_2", 53), ("g8_2", 54)]
    for key, line in keys:
        t = cells("results_tables.tex", line)
        j = 1
        for lat in ("16", "12"):
            for s in "SB":
                for rhs in ("rand", "res"):
                    v = [dagT(f"T_dag{lat}_{s}__{c}")[(key, rhs)] for c in ("v2", "502", "602", "702")]
                    c = stall_cell(v)
                    if norm(t[j]) != c:
                        bad.append(f"{key} {lat} {s} {rhs}: tex {t[j]} vs logs {c}")
                    j += 1
    return bad


@check("text.dual")
def _():
    out = []
    for lat in ("16", "12"):
        for s in "SB":
            v = [dagT(f"T_dag{lat}_{s}__{c}")[("dual2", "res")] for c in ("v2", "502", "602", "702")]
            out.append(f"{lat} {s} dual GCR(2) res: {v}")
    return out


P_B5 = re.compile(r"(random b|sweep residual r): (D  by GCR\(2\) with M|D† by GCR\(2\) with Γ5 M Γ5|D† by D, Γ5 B5 D⁻¹ B5⁻¹ Γ5):\s+"
                  r"(\d+) its( \(not converged\))?  \S+ \S+ \S+ \S+\s+([\d.]+) s")


def b5(tag):
    d = {}
    for m in P_B5.finditer(log(f"{AR}/daggerT76/T76_{tag}.log")):
        rhs = "rand" if m.group(1) == "random b" else "res"
        key = "D" if m.group(2).startswith("D  by") else ("G" if "Γ5 M Γ5" in m.group(2) else "B5")
        d[(key, rhs)] = (int(m.group(3)), m.group(4) is None, float(m.group(5)))
    return d


@check("b5.table")
def _():
    bad = []
    rows = iter(table_rows_of("b5"))
    for lat in ("12", "16", "24", "2448"):
        for s in "SB":
            t = next(rows)
            j = 2
            for key in ("D", "G", "B5"):
                for rhs in ("rand", "res"):
                    v = [b5(f"B5_{lat}_{s}__{c}")[(key, rhs)][:2] for c in cfgs(lat)]
                    c = stall_cell(v, stall_at=4, halves=True)
                    if norm(t[j]) != c:
                        bad.append(f"{lat} {s} {key} {rhs}: tex {t[j]} vs logs {c}")
                    j += 1
    return bad


@check("text.b5")
def _():
    out = []
    diff, faster, s12 = [], True, []
    for lat in ("12", "16", "24", "2448"):
        for s in "SB":
            for c in cfgs(lat):
                d = b5(f"B5_{lat}_{s}__{c}")
                for rhs in ("rand", "res"):
                    diff.append(d[("B5", rhs)][0] - d[("D", rhs)][0])
                    if not d[("B5", rhs)][2] <= d[("G", rhs)][2]:
                        faster = False
                if lat == "12" and s == "S":
                    s12.append(d[("B5", "res")][0])
    out.append(f"through D minus D: {min(diff)}..{max(diff)}; through D faster than Gamma5 M Gamma5 in every run: {faster}; "
               f"12^4 S res through D: {rng(s12)}")
    return out


@check("text.gcr8")
def _():
    """12^4 action S: GCR(8) with Gamma5 M Gamma5 on the right-hand sides of Table b5 (T77)."""
    pat = re.compile(r"(random b|sweep residual r): D† by GCR\(8\) with Γ5 M Γ5:\s+(\d+) its( \(not converged\))?")
    ok = {"random b": 0, "sweep residual r": 0}
    for c in cfgs("12"):
        for m in pat.finditer(log(f"{AR}/daggerT77/T77_B5_12_S__{c}.log")):
            ok[m.group(1)] += m.group(3) is None
    bad = [] if (ok["random b"], ok["sweep residual r"]) == (2, 1) else [f"converged {ok}"]
    stop = [float(x) for c in cfgs("12") for x in re.findall(
        r"D† by GCR\(8\) with Γ5 M Γ5:\s+\d+ its \(not converged\)\s+\S+ \S+ \S+ ([0-9.e+-]+)",
        log(f"{AR}/daggerT77/T77_B5_12_S__{c}.log"))]
    if (len(stop), f"{min(stop):.0e}", f"{max(stop):.0e}", sum(v < 1e-10 for v in stop)) != (5, "1e-15", "2e-03", 4):
        bad.append(f"GCR(8) stop residuals {stop}")
    # GCR(2) with Gamma5 M Gamma5 converges on every run of 16^4, 24^4, 24^3x48 and 12^4 B (T76)
    for lat in ("16", "24", "2448", "12"):
        for s in ("SB" if lat != "12" else "B"):
            for x in cfgs(lat):
                d = b5(f"B5_{lat}_{s}__{x}")
                if not (d[("G", "rand")][1] and d[("G", "res")][1]):
                    bad.append(f"G5MG5 not converged {lat} {s} {x}")
    return bad


@check("text.hmc24")
def _():
    v = []
    for c in cfgs("24"):
        m = re.search(r"Action_F_1: 5 solves, (\d+) iterations", log(f"{AR}/hmcT/hmc24_{c}.log"))
        v.append(int(m.group(1)))
    per = [x / 5 for x in v]
    return [] if (rng(v), rng(per)) == ("217-247", "43-49") else [f"{v}"]


@check("text.dagger.tworounds")
def _():
    out = []
    pat = re.compile(r"D x0 = w0 (\d+) its \(converged (\w+)\)")
    for lat in ("24", "2448"):
        r = []
        for c in cfgs(lat):
            c = c if c == "v2" else "000" + c[-3:]
            got = []
            for p in sorted(glob.glob(f"{MC}/daggerA/A{lat}_S__{c}*.log")):
                m = pat.search(log(p))
                if m:
                    got.append(f"{os.path.basename(p)} {m.group(1)} {m.group(2)}")
            r.append("; ".join(got) or "no D x0 line")
        out.append(f"{lat} S two rounds: " + " | ".join(r))
    return out


@check("text.g5check")
def _():
    t = log(f"{MC}/g5check/g5check_12_S.log")
    return [l for l in t.split("\n") if l.startswith("b ")]


# ---- configurations
@check("configs.cfg1")
def _():
    bad = []
    for i, (lat, f) in enumerate((("12", "q12"), ("16", "q16"), ("24", "q24"), ("2448", "q2448"))):
        t = table_rows_of("configs")[4 * i]
        m = re.search(r"_v2\.bin\s+([\d.]+)\s+([\d.]+)\s+[\d.]+\s+([-+\d.]+)\s+([-+\d.]+)", log(f"{G}/topo/{f}.log"))
        comp = [hu(float(m.group(1)), 6), hu(float(m.group(2)), 2), "%+.2f" % float(m.group(3)), "%+.2f" % float(m.group(4))]
        for j, c in zip((2, 3, 4, 5), comp):
            if norm(t[j]) != c:
                bad.append(f"{lat} config 1 col {j}: tex {t[j]} vs topo log {c}")
    return bad


@check("configs.plaq")
def _():
    """The plaquettes of configurations 2-4 against the plaquette printed by the run logs."""
    bad = []
    pl = re.compile(r"plaquette ([\d.]+) →")
    line = {"12": 0, "16": 4, "24": 8, "2448": 12}
    for lat, tag in (("12", "T_vol_S_12"), ("16", "T_vol_S_16"), ("24", "T_vol_S_24"), ("2448", "T_ms_S_m0.001_a0.6")):
        for k, c in enumerate(cfgs(lat)):
            t = table_rows_of("configs")[line[lat] + k]
            v = float(pl.search(log(f"{AR}/rerunT/{tag}__{c}.log")).group(1))
            if norm(t[2]) != hu(v, 6):
                bad.append(f"{lat} config {k+1}: tex {t[2]} vs log {v}")
    return bad


@check("configs.q2to4")
def _():
    t = open(sorted(glob.glob("/home/chen/red_gpu/*/gauge_field/ENSEMBLES.md"))[0]).read()
    return [f"t0 and Q of configurations 2-4: only in gauge_field/ENSEMBLES.md ({len(re.findall('more/conf_quench', t))} rows); no flow log on this host"]


@check("text.configs.Qdiff")
def _():
    d = []
    for t in table_rows_of("configs"):
        d.append(abs(float(t[5]) - float(t[4])))
    return [f"largest |Q_imp - Q_clover| in Table configs: {max(d):.2f} (text: 'up to 1')"]


# ---- CG forms
@check("cgform.claims")
def _():
    rows = tsv("cgne_form.tsv")
    it = {(r["volume"], r["setup"], r["b"], r["c"], r["alpha"], r["operator"]): int(r["iterations"]) for r in rows}
    out = []
    sham = [it[k] / it[k[:5] + ("S_dag_S",)] for k in it if k[2:5] == ("1.0", "0.0", "1.0") and k[5] == "K_dag_K"]
    out.append(f"Shamir (b,c)=(1,0) alpha 1: K^dag K / S^dag S iterations {rng(sham, 2)} ({len(sham)} cases)")
    for a in ("1.0", "0.6"):
        for s in "SB":
            r = sorted((float(k[3]), k[0], it[k] / it[k[:5] + ("S_dag_S",)]) for k in it
                       if k[1] == s and k[4] == a and k[5] == "K_dag_K" and k[2:4] != ("1.0", "0.0"))
            out.append(f"alpha {a} {s} (b,c) scan, K/S: " + " ".join(f"c={c:g}/{v}:{x:.2f}" for c, v, x in r))
    return out


MS_T72 = {"S": "T72_ms_sharedS", "B": "T74_ms_sharedB"}


@check("params.setups")
def _():
    bad = []
    for s in "SB":
        y = open(f"{AR}/ls16paper/{MS_T72[s]}_m0.001_a0.6__v2.yaml").read()
        want = {"domain_wall_height": "1.0" if s == "S" else "1.8", "number_of_steps": "8" if s == "S" else "12",
                "interval_ratio": "10" if s == "S" else "30", "coefficient_b": "1.5", "coefficient_c": "0.5",
                "extent_of_5th_dimension": "8", "quark_mass_PauliVillars": "1.0", "neff_alpha": "0.6",
                "block_size": "[4, 4, 4, 4]", "number_of_test_vectors": "32",
                "filter_number_of_vectors": "16",
                "filter_number_of_rounds": "2", "bootstrap_number_of_steps": "4", "bootstrap_number_of_rounds": "auto",
                "tikhonov_epsilon": "1.0e-3", "number_of_kept_directions": "2", "seed": "21",
                "boundary_condition": "[1, 1, 1, -1]"}
        for k, v in want.items():
            m = re.search(rf"^\s*{k}\s*:\s*(.+?)\s*(#.*)?$", y, re.M)
            if not m or m.group(1) != v:
                bad.append(f"{s} {k}: yaml {m.group(1) if m else None} vs {v}")
        if ("Stout" in y) != (s == "S"):
            bad.append(f"{s}: smearing")
    seeds = set()
    for p in glob.glob(f"{AR}/rerunT/*.yaml") + glob.glob(f"{AR}/*/[A-Z]*.yaml"):
        m = re.search(r"^\s*seed\s*:\s*(\d+)", open(p).read(), re.M)
        seeds.add(m.group(1) if m else "none")
    bad.append(f"setup seeds in the autoR yamls: {sorted(seeds)}")
    return bad


@check("text.borici")
def _():
    out = []
    for f in sorted(glob.glob(f"{G}/therm16/regcheck_20261106/borici/bor24_*.log")):
        s = solves(f)
        out.append(f"{os.path.basename(f)}: {s[0]['it']}{'' if s[0]['ok'] else '!'} ({len(rounds(f))} rounds)")
    return out


# ---- Sec. V.G (Table ls16comp, wrong-wall ghosts, ablation, volume dependence)
LS16_DIRS = ("ls16paper", "ls16", "lsweep2448")
P_SEED91 = re.compile(r"seed 91: GCR (\d+)(!?) iterations")
P_MRV = re.compile(r"^mr v\d+: sigma (\S+) \|D_c v\| \S+ r ([\d.e+]+)", re.M)
P_GHOST_W = re.compile(r"^ghost w\d+: theta (\S+) eta (\S+) r \S+ <s3> \S+ \|\(H_c-theta\)w\| \S+ \| s3 w: in V \S+ "
                       r"eta \S+ ratio (\S+) nearest w\d+ \((\S+)\)", re.M)
P_GHOST_Y = re.compile(r"^ghost y\d+: eta (\S+)", re.M)


def ls16(name):
    for d in LS16_DIRS:
        p = f"{AR}/{d}/{name}"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def it91(name):
    m = P_SEED91.search(log(ls16(name)))
    return (int(m.group(1)), m.group(2) != "!") if m else None


def mrv(name):
    """(sigma_i, r_i) of the 16 measured low directions of a run with RUTTICE_MR_K."""
    return [(float(a), float(b)) for a, b in P_MRV.findall(log(ls16(name)))]


def ghost_w(name):
    """(theta, eta, rho, overlap with the nearest w) of every Ritz vector of a RUTTICE_GHOST_DIAG run."""
    return [tuple(float(x) for x in g) for g in P_GHOST_W.findall(log(ls16(name)))]


def ghost_y(name):
    return sorted(float(x) for x in P_GHOST_Y.findall(log(ls16(name))))


def r_fmt(x):
    """As the table prints r: one decimal below 100, whole numbers above, rounded half up."""
    return hu(x, 1) if x < 100 else hu(x, 0)


def span(v, fmt):
    a, b = fmt(min(v)), fmt(max(v))
    return a if a == b else f"{a}-{b}"


def ls16_sources(field):
    return [(m.group(1), m.group(2)) for m in re.finditer(r"([^;\[]+)\[c(\d)", field)]


@check("tab.ls16comp")
def _():
    """Every cell of Table ls16comp from the logs named in data/ls16comp.tsv."""
    out, table = [], {}
    lat_of = {"12^4": "12", "16^4": "16", "24^4": "24", "24^3times48": "2448"}
    lat = ls = None
    for _, c in [x for blk in table_blocks("ls8comp") for x in blk]:
        # lattice, action, basis, rounds, GCR(2), xi_med, xi_max, configurations of xi
        if c[0].strip():
            lat = lat_of[c[0].strip()]
        table[(lat, "8", c[1].strip(), c[2].strip())] = [c[4], c[5], c[6]]
    for _, c in [x for blk in table_blocks("ls16comp") for x in blk]:
        # lattice, L_s, action, basis, blocks, configurations, GCR(2), xi_med, xi_max (configurations)
        if c[0].strip():
            lat = lat_of[c[0].strip()]
        if c[1].strip():
            ls = c[1].strip()
        table[(lat, ls, c[2].strip(), c[3].strip().split(",")[0])] = [
            c[6], c[7], re.sub(r"\s*\([\d, -]+\)$", "", c[8].strip())]
    for r in tsv("ls16comp.tsv"):
        key = (r["lattice"], r["L_s"], r["setup"], r["basis"].split(" ")[0].split(",")[0])
        cell = table.get(key)
        if cell is None:
            out.append(f"{key}: no table row"); continue
        src = ls16_sources(r["sources"])
        if r["column"] == "it":
            if not src:
                continue
            its = [it91(n) for n, _ in src]
            ok = [i for i, c in its if c]
            if r["basis"].startswith("shared (4^3x2)"):
                byc = sorted(zip([int(k) for _, k in src], its))
                got = ", ".join(str(i) if ok_ else "stall" for _, (i, ok_) in byc)
            elif not ok:
                got = "stall"
            else:
                got = span(ok, str) if len(ok) == len(its) else f"{span(ok, str)} + {len(its) - len(ok)} stall"
            want = cell[0].replace("^a", "").strip()
        else:
            meds = [med([x for _, x in mrv(n)]) for n, _ in src]
            maxs = [max(x for _, x in mrv(n)) for n, _ in src]
            fx = (lambda x: f"{x:.1e}".replace("e+0", "e")) if "e" in cell[2] else r_fmt
            got = f"{span(meds, r_fmt)} / {span(maxs, fx)}"
            want = f"{cell[1].replace('^a', '').strip()} / {cell[2].replace('^a', '').strip()}"
        if got != want:
            out.append(f"{'/'.join(key)} {r['column']}: logs {got}, table {want}")
    return out


@check("text.ls16.ghosts")
def _():
    """Wrong-wall ghosts on 16^4 configuration 4 (T54/T55, RUTTICE_GHOST_DIAG)."""
    out = []
    S = {8: "T55_S_L8", 10: "T55_S_L10", 12: "T54_S_L12", 14: "T55_S_L14", 16: "T55_S_L16", 20: "T55_S_L20"}
    B = {8: "T55_B_L8", 12: "T55_B_L12", 16: "T54_B_L16", 20: "T55_B_L20"}
    for name, runs, want in (("S", S, dict(count={8: 3, 10: 3, 12: 3, 14: 3, 16: 2, 20: 3}, rho="24-214",
                                               eta="0.005-0.045", geta="1.06-1.12", gth="4.4e-04-1.7e-02")),
                             ("B", B, dict(count={8: 4, 12: 4, 16: 4, 20: 4}, rho="13-63", eta="0.024-0.12",
                                           geta="1.50-1.53", gth="8.1e-03-6.1e-02"))):
        true, gh, cnt, net = [], [], {}, {}
        for ls, f in runs.items():
            w = ghost_w(f + ".log")
            t = [x for x in w if x[2] > 10]
            true += t; gh += [x for x in w if x[2] < 0.2]
            cnt[ls] = len(t); net[ls] = sum(1 if x[0] > 0 else -1 for x in t)
        if cnt != want["count"]:
            out.append(f"{name}: true modes per L_s {cnt}, text {want['count']}")
        if net != want["count"]:
            out.append(f"{name}: #(theta>0)-#(theta<0) {net}, text = count")
        for lab, v, fmt in (("rho", [x[2] for x in true], lambda x: f"{x:.0f}"),
                            ("eta", [x[1] for x in true], lambda x: f"{x:.3f}" if x < 0.1 else f"{x:.2f}"),
                            ("geta", [x[1] for x in gh], lambda x: f"{x:.2f}"),
                            ("gth", [abs(x[0]) for x in gh], lambda x: f"{x:.1e}")):
            if span(v, fmt) != want[lab]:
                out.append(f"{name} {lab}: logs {span(v, fmt)}, text {want[lab]}")
    w8 = ghost_w("T55_S_L8.log")
    if [f"{x[3]:.2f}" for x in w8[:2]] != ["0.98", "0.91"]:
        out.append(f"L_s=8 overlaps {[x[3] for x in w8[:2]]}, text 0.98 0.91")
    if not any(f"{x[0]:.1e}" == "-4.4e-04" and x[2] < 0.2 for x in ghost_w("T54_S_L12.log")):
        out.append("L_s=12: no ghost at theta -4.4e-4")
    if it91("T54_S_L12.log")[1]:
        out.append("L_s=12 S converged; text: stalls")
    for f in ("T55_S24L16__v2", "T55_S24L16__000502", "T55_S24L16__000602", "T55_S24L16__000702",
              "T55_B24L16__v2", "T55_B24L16__000702"):
        n = sum(x[2] > 10 for x in ghost_w(f + ".log"))
        if n > 1:
            out.append(f"{f}: {n} Ritz vectors with rho > 10, text at most one")
    return out


@check("text.ls16.ablation")
def _():
    out = []
    want = {"T52_qt_S_L12.log": (16, True), "T52_qt_S_L16.log": (22, True), "T52_qt_B_L16.log": (300, False),
            "T54_B_L16.log": (20, True), "T43_split_B24L16_k0__v2.log": (28, True),
            "T43_plain_B24L16_k0__v2.log": (300, False)}
    for f, w in want.items():
        if it91(f) != w:
            out.append(f"{f}: GCR {it91(f)}, text {w}")
    for f, w in (("T43_plain_B24L16_k16__v2.log", "264 / 704"), ("T45_split_B24L16_r150__v2.log", "123 / 316")):
        r = [x for _, x in mrv(f)]
        if f"{med(r):.0f} / {max(r):.0f}" != w:
            out.append(f"{f}: r_med/r_max {med(r):.0f} / {max(r):.0f}, text {w}")
    return out


@check("text.ls16.volume")
def _():
    out = []
    S = ["T50_plain_S_2448_L8__v2", "T50b_plain_S_2448_L8__000802", "T50b_plain_S_2448_L8__000902",
         "T50_plain_S_2448_L8__000702"]
    B = ["T45_split_B2448_r150__v2", "T50b_split_B_2448_L8__000802", "T50b_split_B_2448_L8__000902",
         "T50_split_B_2448_L8__000702"]
    for lab, runs, w in (("shared S", S, "25.3-35.5"), ("split B", B, "30.2-39.6")):
        v = [mrv(f + ".log") for f in runs]
        if span([med([x for _, x in m]) for m in v], r_fmt) != w:
            out.append(f"{lab} r_med {span([med([x for _, x in m]) for m in v], r_fmt)}, text {w}")
        if max(x for m in v for _, x in m) >= 100 or sum(len(m) for m in v) != 64:
            out.append(f"{lab}: not all 64 measured r below 100")
    em = [med([s * x for s, x in mrv(f + ".log")]) for f in B]
    if span(em, lambda x: f"{x:.3f}") != "0.211-0.224":
        out.append(f"split B eta_med {span(em, lambda x: f'{x:.3f}')}, text 0.211-0.224")
    y = lambda f: ghost_y(f + ".log")[0]
    checks = (("S 16^4", [y("T55_S_L16")], "0.0021", lambda x: f"{x:.4f}"),
              ("S 24^4", [y(f"T55_S24L16__{c}") for c in ("v2", "000502", "000602", "000702")], "0.010-0.048",
               lambda x: f"{x:.3f}"),
              ("B 16^4", [y("T54_B_L16")], "0.017", lambda x: f"{x:.3f}"),
              ("B 24^4", [y(f"T55_B24L16__{c}") for c in ("v2", "000702")], "0.11-0.21", lambda x: f"{x:.2f}"),
              ("B 3 rounds, lowest three", [e for c in ("v2", "000702") for e in ghost_y(f"T55_B24L16__{c}.log")[:3]],
               "0.11-0.30", lambda x: f"{x:.2f}"),
              ("B 5 rounds, lowest three", [e for c in ("v2", "000702") for e in ghost_y(f"T56_B24L16_b5__{c}.log")[:3]],
               "0.006-0.039", lambda x: f"{x:.3f}"))
    for lab, v, w, fmt in checks:
        if span(v, fmt) != w:
            out.append(f"eta-tilde {lab}: logs {span(v, fmt)}, text {w}")
    for c in ("v2", "000702"):
        if any(x[2] < 0.2 for x in ghost_w(f"T55_B24L16__{c}.log")):
            out.append(f"split B 24^4 {c}: a Ritz vector with rho < 0.2")
    return out


@check("text.ls16comp.rounds")
def _():
    out = []
    want = {"T56_B24L16_b5__v2.log": False, "T56_B24L16_b5__000702.log": False,
            "T59_split_B_24L16_r6probe__000702.log": False, "T57_shared_S_24L16_auto__000502.log": False,
            "T57_split_B_24L16_auto__000602.log": False}
    for f, w in want.items():
        if it91(f)[1] != w:
            out.append(f"{f}: converged {it91(f)[1]}, text {w}")
    for f, n in (("T57_shared_S_24L16_auto__000502.log", 2), ("T57_split_B_24L16_auto__000602.log", 4)):
        if len(rounds(ls16(f))) != n:
            out.append(f"{f}: {len(rounds(ls16(f)))} rounds, text {n}")
    for v in ("shared_S", "split_B"):
        bad = [c for c in ("v2", "000502", "000602", "000702") if not it91(f"T60_{v}_24L16_r3__{c}.log")[1]]
        if bad:
            out.append(f"three rounds {v}: stalls on {bad}")
    return out


@check("text.abs.ls16")
def _():
    """Abstract and Summary: 18-29 (shared S), 23-29 (split B), shared B stalls on two of three configurations."""
    out = []
    for v, w in (("shared_S", "18-29"), ("split_B", "23-29")):
        it = [it91(f"T60_{v}_24L16_r3__{c}.log")[0] for c in ("v2", "000502", "000602", "000702")]
        if span(it, str) != w:
            out.append(f"{v}: {span(it, str)}, text {w}")
    sh = [it91(f)[1] for f in ("K_24_B_L16_b4442_r3__v2.log", "A_24_B_L16_b4442_r3__000502_it50.log",
                               "Q_24_B_L16_b4442_r3__000602.log")]
    if sh.count(False) != 2:
        out.append(f"shared B 4^3x2, configurations 1-3 converged {sh}; text: two of three stall")
    return out


CHECKS["text.summary.ls16"] = CHECKS["text.abs.ls16"]
CHECKS["tab.ls16comp.24L16.fixed3"] = CHECKS["text.abs.ls16"]


def main():
    rows = list(csv.DictReader(open(os.path.join(DATA, "manifest.tsv")), delimiter="\t"))
    count = {}
    for r in rows:
        status, notes = "NOCHECK", []
        if r["action"] == "removed":
            count["REMOVED"] = count.get("REMOVED", 0) + 1
            continue
        # the printed value still at file:line
        try:
            f, lo, hi = locate(r["file:line"])
        except (KeyError, ValueError) as e:
            print(f"{'TEX-CHANGED':11s} {r['id']:24s} {r['file:line']:28s} {r['quantity']}\n            {e}")
            count["TEX-CHANGED"] = count.get("TEX-CHANGED", 0) + 1
            continue
        text = norm(" ".join(tex_lines(f)[lo - 1:hi]))
        miss = [tok for tok in re.findall(r"[-+]?\d+(?:\.\d+)?", norm(r["value(s)"])) if tok.lstrip("+-") not in text]
        tex_ok = not miss
        fn = CHECKS.get(r["id"])
        if fn is not None and MC is not None:
            try:
                res = fn()
            except Exception as e:  # a missing log is a finding, not a crash
                res = [f"ERROR {type(e).__name__}: {hide(e)}"]
            mism = [x for x in res if not x.startswith("INFO:")]
            if r["id"] in INFO_ONLY:
                status, notes = "INFO", res
            else:
                status, notes = ("MISMATCH", res) if mism else ("OK", res)
        if not tex_ok:
            status = "TEX-CHANGED" if status in ("OK", "NOCHECK") else status
            notes = [f"value tokens not found at {r['file:line']}: {miss}"] + notes
        count[status] = count.get(status, 0) + 1
        if status != "OK" or VERBOSE:
            print(f"{status:11s} {r['id']:24s} {r['file:line']:28s} {r['quantity']}")
            for n in notes:
                print(f"{'':12s}{hide(n)}")
    print("\n" + ", ".join(f"{k} {v}" for k, v in sorted(count.items())) + f" ({len(rows)} rows)")


# Checks that print what the logs give instead of an automatic comparison (claims, loose numbers).
INFO_ONLY = {"text.bandwidth", "ps.correlator", "text.volume.order", "sens.cap", "text.probe",
             "text.theta", "text.fov.regulator", "text.adjoint", "spectrum.table", "pseudo.table", "text.dual",
             "text.b5", "text.dagger.tworounds", "text.g5check", "configs.q2to4", "text.configs.Qdiff", "cgform.claims",
             "params.setups", "text.borici"}

if __name__ == "__main__":
    main()
