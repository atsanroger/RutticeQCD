#!/usr/bin/env python3
"""Collect the coarse singular directions of SPURIOUS_COARSE_MODES.tex into data/spurious_16.tsv.

Each run (RUTTICE_DUMP_QUARK=DIR, branch exp/ls16-diag) printed, for the right singular vectors c
of the quark coarse operator D_c (DIR/c.bin, smallest singular value first),
    dump c<i>: |c| .. |Pc| .. |D_c c| .. |P†D_f Pc| .. |D_f Pc| .. ratio ..
and, in the later runs, the share of |D_f P c|^2 on each s. The coarse chirality c^dag sigma3 c is
computed here from DIR/c.bin and DIR/sigma3.bin.

    python3 -I collect_spurious.py RUN_DIR
"""
import os
import re
import sys

import numpy as np

run = sys.argv[1]
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "spurious_16.tsv")

# case: (method, setup, L_s, M5, smearing, configuration, log, dump directory)
CASES = [
    ("split", "S", 8, 1.0, "stout", "000702", "T31_split_S16L8", "dumpT31_split_S16L8"),
    ("split", "S", 16, 1.0, "stout", "000702", "T31_split_S16L16", "dumpT31_split_S16L16"),
    ("split", "S", 16, 1.0, "none", "000702", "T30_split_S16L16_nosmear__000702", "dumpT30_split_S16L16_nosmear__000702"),
    ("split", "S", 16, 1.8, "stout", "000702", "T31_split_S16L16M18", "dumpT31_split_S16L16M18"),
    ("split", "B", 16, 1.8, "none", "v2", "T29_dump_split_B16L16__v2", "dump_split_B"),
    ("plain", "S", 16, 1.0, "stout", "000702", "T29_dump_plain_S16L16__000702", "dump_plain_S"),
    ("plain", "B", 8, 1.8, "none", "v2", "T31_plain_B16L8", "dumpT31_plain_B16L8"),
    ("plain", "B", 16, 1.8, "none", "v2", "T31_plain_B16L16", "dumpT31_plain_B16L16"),
]
line = re.compile(r"^dump c(\d+): .*\|D_c c\| (\S+) .*\|D_f Pc\| (\S+) ratio (\S+)")
prof = re.compile(r"^dump c(\d+) profile D_f Pc: \[([^\]]*)\]")
gcr = re.compile(r"GCR (\d+!?) iterations")


def chirality(d):
    sigma = np.fromfile(os.path.join(d, "sigma3.bin"), dtype="<f4").astype(np.float64)
    raw = np.fromfile(os.path.join(d, "c.bin"), dtype=np.uint8)
    k = int(np.frombuffer(raw[:8].tobytes(), dtype="<u8")[0])
    c = np.frombuffer(raw[8:].tobytes(), dtype="<c16").reshape(k, sigma.size)
    return [float(np.real(np.vdot(v, sigma * v)) / np.vdot(v, v).real) for v in c]


with open(out_path, "w") as out:
    out.write("method\tsetup\tLs\tM5\tsmearing\tconfig\tgcr\ti\tsigma\tfine_norm\tratio\tchirality\tbulk_share\n")
    for method, setup, ls, m5, smear, conf, log, dump in CASES:
        text = open(os.path.join(run, log + ".log"), errors="replace").read().splitlines()
        it = next(m.group(1) for t in text for m in [gcr.search(t)] if m)
        chi = chirality(os.path.join(run, dump))
        bulk = {}
        for t in text:
            m = prof.match(t)
            if m:
                share = [float(x) for x in m.group(2).split()]
                # the share of |D_f P c|^2 more than two slices away from both walls
                bulk[int(m.group(1))] = sum(share[3 : ls - 3])
        for t in text:
            m = line.match(t)
            if m:
                i = int(m.group(1))
                b = f"{bulk[i]:.3f}" if i in bulk else "n.a."
                out.write(f"{method}\t{setup}\t{ls}\t{m5}\t{smear}\t{conf}\t{it}\t{i}\t{m.group(2)}\t{m.group(3)}\t{m.group(4)}\t{chi[i]:+.3f}\t{b}\n")
print(open(out_path).read())

# The table of the note: the four smallest directions of each case.
LABEL = {
    ("split", "S", 8, 1.0, "stout"): "split, S",
    ("split", "S", 16, 1.0, "stout"): "split, S",
    ("split", "S", 16, 1.0, "none"): "split, S unsmeared",
    ("split", "S", 16, 1.8, "stout"): "split, S at $M_5=1.8$",
    ("split", "B", 16, 1.8, "none"): "split, B",
    ("plain", "S", 16, 1.0, "stout"): "plain, S",
    ("plain", "B", 8, 1.8, "none"): "plain, B",
    ("plain", "B", 16, 1.8, "none"): "plain, B",
}
CONF = {"000702": "4", "v2": "1"}


def sig(x):
    m, e = f"{float(x):.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def rat(x):
    x = float(x)
    return f"${x:.0f}$" if x >= 100 else f"${x:.1f}$"


rows = [l.rstrip("\n").split("\t") for l in open(out_path)][1:]
with open(os.path.join(os.path.dirname(out_path), "..", "spurious_table.tex"), "w") as t:
    t.write("% written by collect_spurious.py from data/spurious_16.tsv\n")
    last = None
    for method, setup, ls, m5, smear, conf, it, i, s, fine, r, chi, bulk in rows:
        if int(i) >= 4:
            continue
        key = (method, setup, int(ls), float(m5), smear)
        if key != last:
            if last is not None:
                t.write("\\addlinespace\n")
            head = f"{LABEL[key]} & {CONF[conf]} & {ls} & {it.replace('!', '{!}')}"
            last = key
        else:
            head = " & & &"
        b = "--" if bulk == "n.a." else f"${float(bulk):.2f}$"
        t.write(f"{head} & {int(i) + 1} & {sig(s)} & {rat(r)} & ${float(chi):+.2f}$ & {b}\\\\\n")
print(open(os.path.join(os.path.dirname(out_path), "..", "spurious_table.tex")).read())
