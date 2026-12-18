#!/usr/bin/env python3
"""Registers, stack frame and spills of every kernel, as ptxas reports them.

    ptxas_table.py [--arch 80] [--out table.tsv] [--against base.tsv]

Compiles each source of CMakeLists.txt with the flags of the release build (-O3, -rdc) and
writes one line per kernel: source, kernel (demangled), registers, stack bytes, spill stores,
spill loads. With --against, prints only the kernels whose numbers differ from a table made
before, and the kernels added or gone; the exit status is 1 if any differ.

Run it before and after a change that should not alter the generated code (a rename, a
comment, a struct for arguments): a spill or a register more shows at once, without a run.
"""
import argparse, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def sources():
    text = open(os.path.join(ROOT, "CMakeLists.txt")).read()
    block = re.search(r"set\(BRIDGE_CUDA_SOURCES(.*?)\)", text, re.S).group(1)
    return block.split()


def table(arch):
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for src in sources():
            cmd = ["nvcc", "-std=c++17", "-O3", "-DNDEBUG", "-rdc=true", f"-arch=sm_{arch}",
                   "-I", os.path.join(ROOT, "include"), "-Xptxas", "-v", "-c",
                   os.path.join(ROOT, src), "-o", os.path.join(tmp, "x.o")]
            err = subprocess.run(cmd, capture_output=True, text=True).stderr
            kernel = None
            stack = (0, 0, 0)
            for line in err.splitlines():
                m = re.search(r"Compiling entry function '(\S+)'", line)
                if m:
                    kernel = m.group(1)
                m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
                if m:
                    stack = tuple(int(x) for x in m.groups())
                m = re.search(r"Used (\d+) registers", line)
                if m and kernel:
                    rows[(src, kernel)] = (int(m.group(1)),) + stack
                    kernel = None
            if not any(k[0] == src for k in rows):
                sys.exit(f"no kernel read from {src}:\n{err[-2000:]}")
    names = subprocess.run(["c++filt"], input="\n".join(k for _, k in rows), capture_output=True,
                           text=True).stdout.splitlines()
    # Compare by name and template arguments, without the parameter list: a change of the
    # arguments (a struct for scalars) keeps the kernel the same kernel.
    out = {}
    for (src, _), name, v in zip(rows, names, rows.values()):
        key, n = (src, strip_parameters(name)), 2
        while key in out:
            key, n = (src, f"{strip_parameters(name)} #{n}"), n + 1
        out[key] = v
    return out


def strip_parameters(name):
    """The demangled name up to its parameter list (the last top-level parentheses)."""
    depth = 0
    for i in range(len(name) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(name[i], 0)
        if depth == 0 and name[i] == "(":
            return name[:i]
    return name


def write(rows, path):
    with open(path, "w") as f:
        f.write("source\tkernel\tregisters\tstack\tspill_stores\tspill_loads\n")
        for (src, k), v in sorted(rows.items()):
            f.write("\t".join([src, k] + [str(x) for x in v]) + "\n")


def read(path):
    rows = {}
    for line in open(path).read().splitlines()[1:]:
        src, k, *v = line.split("\t")
        rows[(src, k)] = tuple(int(x) for x in v)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="80")
    p.add_argument("--out")
    p.add_argument("--against")
    a = p.parse_args()
    rows = table(a.arch)
    if a.out:
        write(rows, a.out)
    print(f"{len(rows)} kernels")
    if a.against:
        base = read(a.against)
        differ = 0
        for key in sorted(set(rows) | set(base)):
            old, new = base.get(key), rows.get(key)
            if old != new:
                differ += 1
                print(f"{key[0]}  {key[1][:110]}\n    before {old}\n    after  {new}")
        print(f"{differ} differ (registers, stack, spill stores, spill loads)")
        sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
