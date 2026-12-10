"""The paper's table from the four csvs: one row per machine and optimising arm,
PROCESS's own run beside them.

    $PY paper_tests/architectures/table.py [--scheme minimal] [--paper]

Writes `out/table.tex` (a booktabs `tabular` for `\\input`) and prints it. Columns:

    arm | n, equalities, inequalities, block nodes | VMCON it, SLSQP it, objective
        | eval, jac, VMCON warm, its model time, SLSQP warm, its model time (all ms)

under one row per machine naming it, with the iterations (the objective among them)
and the times each under a spanning head.

`eval` and `jac` are in-program (`serial_us`, `serial_jacobian_us`: no dispatch in
them). PROCESS's row per machine: its idempotence loop under `eval` (what it pays per
optimiser call), its finite-difference gradient under `jac`, its iterations and its
full run, its objective; its equality/inequality split is the MDF arm's, the same
problem. A mark precedes each iteration count: a tick for a solve that returned
converged, a cross otherwise. Times carry two significant figures, the objective four,
none in exponent notation. The `MDA` rows and the cold solve (mostly compilation) are
not printed.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

SHORT = {"stellarator_helias": "helias", "helias_5b": "helias-5b", "large_tokamak_nof": "tokamak",
         "large_tokamak_eval": "tokamak (eval)", "low_aspect_ratio_DEMO": "LAR demo",
         "spherical_tokamak_eval": "ST (eval)", "st_regression": "ST"}
"""Short names for the side tables (scaling, OpenMDAO) that the paper does not print."""


def machine_row(name, columns):
    """The machine's own name -- the configuration's, as the paper's figures print it --
    in the first column, over its arms: that column is as wide as the longest name, and
    the rules between the groups run through the row unbroken."""
    cell = rf"\rule{{0pt}}{{2.4ex}}\texttt{{{name.replace('_', chr(92) + '_')}}}"
    return cell + " &" * (columns - 1) + r" \\"


PAPER = Path(os.environ.get("GRAPH_PAPER", Path.home() / "graph_paper")) / "listings" / "process_cases"
"""Where `--paper` puts the two tabulars the paper `\\input`s."""
PAPER_NAMES = {"table.tex": "architectures_table.tex", "table_batched.tex": "architectures_batched.tex",
               "table_openmdao.tex": "architectures_openmdao.tex"}

IDF_IS_SAND = {"helias_5b", "large_tokamak_nof", "low_aspect_ratio_DEMO", "st_regression"}
"""Machines whose IDF and SAND assemble to the same problem (same unknowns, nodes and
schedule; checked 2026-09-23 on cottax 078fb9f): no implicit model on the optimiser's
cycle (`helias_5b`'s coil root find lies upstream of it, solved once), so IDF has no
discipline solve to keep local. The tables print one row, the IDF arm's, named IDF: no
implicit model is in the optimiser. The SAND arm's rows agree with it in everything but
timing noise (`../architecture_variants/structure.py` checks the graphs are equal)."""

EVALUATIONS = False
"""Whether the architecture table prints the evaluation scenarios (the root finds) below
the optimisations. Off, their block is still written, every line commented out (`% `):
set this to bring it back."""


def shown(name, arm):
    return arm != "MDA" and not (arm == "SAND" and name in IDF_IS_SAND)


def by(rows, *keys):
    return {tuple(r[k] for k in keys): r for r in rows}


def num(v, digits=3):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "--"
    if x != x:
        return "--"
    return f"{x:.{digits}g}"


def iterations(row):
    if row is None or row["status"] == "evaluated":
        return "--"
    it = row["iterations"]
    return it if row["status"] == "converged" else f"{it} ({row['status']})"


def fixed(v, digits=2):
    """`v` to `digits` significant figures, as a plain decimal: `1230 -> 1200`,
    `0.0702 -> 0.070`; `--` for a missing value."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "--"
    if x != x:
        return "--"
    if x == 0:
        return "0"
    x = float(f"{x:.{digits}g}")
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(x))))
    return f"{x:.{decimals}f}"


def ms(seconds):
    """A time in seconds, printed in ms beside the eval and jac columns."""
    return fixed(1e3 * float(seconds))


def marked(row):
    """The iteration count behind a tick (converged) or a cross (anything else)."""
    if row is None or row["status"] == "evaluated":
        return "--"
    mark = r"\checkmark" if row["status"] == "converged" else r"$\times$"
    return f"{mark}\\ {row['iterations']}"


def main():
    args = bench.arguments(__doc__, optimiser=False, paper=True)
    structure = by(bench.read(f"structure_{args.scheme}"), "configuration", "arm")
    iteration = by(bench.read(f"iteration_{args.scheme}"), "configuration", "arm")
    solves = {opt: by(bench.read(f"solve_{args.scheme}_{opt}"), "configuration", "arm") for opt in bench.OPTIMISERS}
    native = by(bench.read("native"), "configuration")

    # Three groups, ruled apart: the problem (sizes), the iterations each driver took
    # with the answer they reached, the times. `booktabs` rules and `|` do not meet
    # cleanly, so the separator is a hairline with its own padding, and the rules lose
    # their gaps.
    bar = r"@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}"
    # The first rule, between the names and the numbers, heavier than the two
    # between the number groups.
    first = r"@{\hspace{6pt}\vrule width 0.8pt\hspace{6pt}}"
    # The times group: the model's cost per call (eval, jac, in-program), then each
    # driver's warm solve beside the **model time** inside it -- the seconds in the model
    # calls it made (`solve.py`'s `model_s`, `native.py`'s for PROCESS). The rest of the
    # solve is the optimiser's: its loop, VMCON's QP, the preparation of the start.
    # `spans` puts the row naming the iteration (with `f^*`) and time groups above the
    # heads (the first block's only; the root finds' heads stand under it).
    def header(kind, drivers, spans=False):
        a, b = drivers
        heads = (rf"{kind} scenario & $n$ & $m_\mathrm{{eq}}$ & $m_\mathrm{{ineq}}$ & nodes"
                 rf" & {a} & {b} & $f^*$ & eval & jac & {a} & model & {b} & model \\[0.3ex]")
        if not spans:
            return [r"\rule{0pt}{2.4ex}" + heads]
        return [r"\rule{0pt}{2.4ex} & & & & & \multicolumn{3}{c" + bar + r"}{iterations}"
                r" & \multicolumn{6}{c}{wall time (ms)} \\", heads]

    def model(row):
        """The seconds a solve spent inside its model calls, in ms; `--` where they were
        not counted."""
        if not row or row.get("model_s") in (None, ""):
            return "--"
        return ms(row["model_s"])

    def root_find(name):
        return structure[(name, "MDF")].get("problem") == "root-find"

    columns = 14
    lines = [
        r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
        r"\begin{tabular}{l" + first + "rrrr" + bar + "rrr" + bar + "rrrrrr}",
        r"\toprule",
        *header("Optimisation", ("VMCON", "SLSQP"), spans=True),
    ]
    for name in [n for n in bench.NAMES if (n, "MDF") in structure and not root_find(n)]:
        lines += [r"\midrule", machine_row(name, columns)]
        for arm in [a for a in bench.ARMS if shown(name, a) and (name, a) in structure]:
            st, it = structure[(name, arm)], iteration[(name, arm)]
            v, s = solves["vmcon"].get((name, arm)), solves["slsqp"].get((name, arm))
            lines.append(" & ".join([
                f"PROCESSAX {arm}",
                st["unknowns"], st["equalities"], st["inequalities"], it["block_nodes"],
                marked(v), marked(s),
                fixed((v or s or {}).get("objf"), 4),
                fixed(1e-3 * float(it["serial_us"])),
                fixed(1e-3 * float(it.get("serial_jacobian_us", "nan"))),
                ms(v["warm_s"]) if v else "--", model(v),
                ms(s["warm_s"]) if s else "--", model(s),
            ]) + r" \\")
        p = native.get((name,))
        if p is not None:
            mdf = structure[(name, "MDF")]
            lines.append(" & ".join([
                "PROCESS",
                p["design"], mdf["equalities"], mdf["inequalities"], "--",
                f"\\checkmark\\ {p['iterations']}", "--",
                fixed(p["objf"], 4),
                fixed(p["loop_ms"]), fixed(p["gradient_ms"]),
                ms(p["solve_s"]), model(p), "--", "--",
            ]) + r" \\")

    # The root finds (`i_process_run_mode = -2`) under their own header: neither side
    # runs an optimiser. The port's MDF states the root find in the graph and a Newton
    # (optimistix) answers it, whichever optimiser the study holds; PROCESS hands it
    # to `fsolve`, MINPACK's hybrid Powell. Its column stands under "iterations" like
    # the others, but what it holds is function evaluations -- its difference Jacobian's
    # columns included -- since MINPACK reports no iterations: the caption has to say so.
    # The Newton runs inside the compiled schedule, with no host-side model calls to
    # count: no model time there. A root find has no objective: `--` under `f^*`.
    # The block is written whole either way and commented out unless `EVALUATIONS`.
    roots = [n for n in bench.NAMES if (n, "MDF") in structure and root_find(n)]
    evaluation = []
    if roots:
        evaluation += [r"\midrule\midrule", *header("Evaluation", ("Newton", "Powell"))]
    for name in roots:
        evaluation += [r"\midrule", machine_row(name, columns)]
        st, it = structure[(name, "MDF")], iteration[(name, "MDF")]
        v = solves["vmcon"].get((name, "MDF"))
        evaluation.append(" & ".join([
            "PROCESSAX MDF",
            st["unknowns"], st["equalities"], st["inequalities"], it["block_nodes"],
            marked(v), "--", "--",
            fixed(1e-3 * float(it["serial_us"])),
            fixed(1e-3 * float(it.get("serial_jacobian_us", "nan"))),
            ms(v["warm_s"]) if v else "--", "--", "--", "--",
        ]) + r" \\")
        p = native.get((name,))
        if p is not None:
            evaluations = p.get("fsolve_evaluations")
            solved = evaluations and float(p["max_eq"]) < 1e-6
            evaluation.append(" & ".join([
                "PROCESS",
                p["design"], st["equalities"], st["inequalities"], "--",
                "--", f"\\checkmark\\ {evaluations}" if solved else (evaluations or "--"), "--",
                fixed(p["loop_ms"]), fixed(p["gradient_ms"]),
                "--", "--", ms(p["solve_s"]), model(p),
            ]) + r" \\")
    lines += evaluation if EVALUATIONS else [f"% {line}" for line in evaluation]
    lines += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    write_table("table.tex", text, args)
    print(text)
    batched(args)
    scaling(args)
    openmdao(args)


def scaling(args):
    """`out/table_scaling.tex`: wall time of one evaluation and one Jacobian of the
    MDF block over a batch of N designs, in ms, CPU and GPU, per machine -- the
    scaling study. `--` where the run refused (memory) or did not run."""
    rows = {"cpu": bench.read(f"batched_{args.scheme}_cpu"), "gpu": bench.read(f"batched_{args.scheme}_gpu")}
    ns = sorted({int(r["N"]) for rs in rows.values() for r in rs})
    if not ns:
        return
    lines = [
        r"\begin{tabular}{ll" + "r" * len(ns) + "}",
        "machine & & " + " & ".join(f"$N={n}$" for n in ns) + r" \\ \hline",
    ]
    for name in bench.NAMES:
        for platform in ("cpu", "gpu"):
            mine = {int(r["N"]): r for r in rows[platform] if r["configuration"] == name and r["arm"] == "MDF"}
            if not mine:
                continue
            for what, key in (("eval", "evaluate_ms"), ("jac", "jacobian_ms")):
                lines.append(" & ".join([
                    SHORT.get(name, name) if (platform, what) == ("cpu", "eval") or (platform == "gpu" and what == "eval" and not any(r["configuration"] == name for r in rows["cpu"])) else "",
                    f"{platform.upper()} {what}",
                    *[num(mine[n][key]) if n in mine else "--" for n in ns],
                ]) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    text = "\n".join(lines) + "\n"
    (bench.OUT / "table_scaling.tex").write_text(bench.provenance("table.py").replace("#", "%") + "\n" + text)
    print(text)


def openmdao(args):
    """`out/table_openmdao.tex`: one evaluation and one Jacobian of each optimisation's
    MDF, warm, in three codes -- the port (in-program, `iteration.py`), OpenMDAO (cottax's
    export, the same bodies as one component per model: a warm MDA and
    `compute_totals`) and PROCESS (its evaluation loop and its finite-difference
    gradient). Single runs, not batched: the batching figure has the port alone."""
    om = by(bench.read("openmdao_mdf"), "configuration")
    if not om:
        return
    it = by(bench.read(f"iteration_{args.scheme}"), "configuration", "arm")
    native = by(bench.read("native"), "configuration")
    bar = r"@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}"
    first = r"@{\hspace{6pt}\vrule width 0.8pt\hspace{6pt}}"
    lines = [
        r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
        r"\begin{tabular}{l" + first + "r" + bar + "rrr" + bar + "rrr}",
        r"\toprule",
        r"\rule{0pt}{2.4ex} & & \multicolumn{3}{c}{evaluation (ms)} & \multicolumn{3}{c}{Jacobian (ms)} \\",
        r"machine & models & cottax & OpenMDAO & PROCESS & cottax & OpenMDAO & PROCESS \\[0.3ex]",
        r"\midrule",
    ]
    for name in bench.NAMES:
        o, m, p = om.get((name,)), it.get((name, "MDF")), native.get((name,))
        if o is None or m is None or p is None:
            continue
        lines.append(" & ".join([
            (r"\rule{0pt}{2.4ex}" if lines[-1] == r"\midrule" else "")
            + rf"\texttt{{{name.replace('_', chr(92) + '_')}}}", o["components"],
            fixed(1e-3 * float(m["serial_us"])), fixed(o["model_ms"]), fixed(p["loop_ms"]),
            fixed(1e-3 * float(m["serial_jacobian_us"])), fixed(o["totals_ms"]), fixed(p["gradient_ms"]),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    write_table("table_openmdao.tex", text, args)
    print(text)


BATCHED_N = {"cpu": (1, 256, 4096, 16384), "gpu": (1, 256, 4096, 16384, 65536, 262144)}
"""The batches the batched table prints, per platform, as their actual N: wall time of
one call over the whole batch, so a flat row is designs for free and a row growing
with N is a saturated device."""


def batched(args):
    """`out/table_batched.tex`: wall time (ms) of one evaluation and one Jacobian of the
    arm's block over N designs at once, CPU and GPU, at the batches `BATCHED_N` names --
    one row per quantity, so the eye reads the scaling along the row."""
    rows = {p: bench.read(f"batched_{args.scheme}_{p}") for p in ("cpu", "gpu")}
    structure = by(bench.read(f"structure_{args.scheme}"), "configuration", "arm")
    if not rows["cpu"] and not rows["gpu"]:
        return

    def at(platform, name, arm, n):
        return next((r for r in rows[platform]
                     if r["configuration"] == name and r["arm"] == arm and int(r["N"]) == n), None)

    columns = [(p, n) for p in ("cpu", "gpu") for n in BATCHED_N[p]]
    k_cpu, k_gpu = len(BATCHED_N["cpu"]), len(BATCHED_N["gpu"])
    lines = [
        r"\begin{tabular}{ll" + "r" * len(columns) + "}",
        r"\toprule",
        rf" & & \multicolumn{{{k_cpu}}}{{c}}{{CPU, $N$}} & \multicolumn{{{k_gpu}}}{{c}}{{GPU, $N$}} \\",
        rf"\cmidrule(lr){{3-{2 + k_cpu}}} \cmidrule(lr){{{3 + k_cpu}-{2 + k_cpu + k_gpu}}}",
        r"arm & & " + " & ".join(str(n) for _, n in columns) + r" \\",
    ]
    for name in bench.NAMES:
        arms = [a for a in ("MDF", "IDF", "SAND") if shown(name, a) and (name, a) in structure]
        if not arms:
            continue
        lines += [r"\midrule", machine_row(name, 2 + len(columns))]
        for arm in arms:
            for j, (label, key) in enumerate((("eval", "evaluate_ms"), ("jac", "jacobian_ms"))):
                cells = []
                for platform, n in columns:
                    r = at(platform, name, arm, n)
                    cells.append(fixed(r[key]) if r else "--")
                lines.append(" & ".join([arm if j == 0 else "", label, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    write_table("table_batched.tex", text, args)
    print(text)


def write_table(filename, text, args):
    """`out/<filename>`, and with `--paper` the paper's copy (`PAPER`, which main.tex
    `\\input`s), each under the provenance of the rows it was made from."""
    stamped = bench.provenance("table.py").replace("#", "%") + "\n" + text
    (bench.OUT / filename).write_text(stamped)
    if getattr(args, "paper", False):
        (PAPER / PAPER_NAMES[filename]).write_text(stamped)


if __name__ == "__main__":
    main()
