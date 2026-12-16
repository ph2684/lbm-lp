"""Turn results/sweep.md (on main, from scripts/sweep.py) into paper/sweep_table.tex.

    uv run --no-project python paper/scripts/sweep_table.py results/sweep.md paper/sweep_table.tex results/replicas.md

Numbers are copied as printed in sweep.md (3 significant figures, s.e. 2);
only the layout changes.  With the third argument the round-to-nearest rows are
taken instead from the independent replicas of results/replicas.md (table
``sweep``: sub-ulp stochastic rounding of the initial state, fit over the whole
run), and a row that lost replicas to non-finite amplitudes carries k/n.
"""

import math
import re
import sys

SETUPS = ["shear N=32 omega=1.9", "tgv N=32 omega=1.9", "shear N=16 omega=1.99"]
FMT = {"fp32": r"\fpthirtytwo", "fp16": r"\fpsixteen", "bf16": r"\bfsixteen"}


def parse(path):
    rows, setup = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"### (\S+ N=\d+ omega=[\d.]+)", line)
        if m:
            setup = m.group(1)
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if setup is None or len(cells) != 9 or cells[0] in ("precision", "---"):
            continue
        prec, rnd, shift, relax, weights, meas, se, pred, _closed = cells
        rows[(setup, prec, rnd, shift, relax, weights)] = (meas, se, pred)
    return rows


def parse_replicas(path):
    """RNE rows of results/replicas.md, table 'sweep', keyed like parse()."""
    rows = {}
    for line in open(path, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 14 or cells[0] != "sweep":
            continue
        case, n, omega, run, kf, bias, se = cells[1], cells[2], cells[3], cells[6], cells[7], cells[8], cells[9]
        prec, shift, relax, weights, rnd = run.replace("shift=", "").split()
        setup = f"{case} N={n} omega={omega}"
        k, fin = re.match(r"(\d+) \((\d+)\)", kf).groups()
        rows[(setup, prec, rnd, shift, relax, weights)] = (bias.replace("+nan", "nan"), se, int(fin), int(k))
    return rows


def sci(s):
    """'-4.17e-03' -> ('-4.17', -3), digits exactly as printed.

    Exponents -1 and +1 are written out as plain decimals ('-6.74e-01' ->
    ('-0.674', 0)) by moving the decimal point in the string."""
    mant, exp = s.split("e")
    e = int(exp)
    sign, digits = mant[0], mant[1:].replace(".", "")
    return mant, e  # uniform notation: mantissa in [1, 10) times a power of ten (round 2, minor 12)


def times(e):
    return "" if e == 0 else rf"\times10^{{{e}}}"


def measured(meas, se):
    if meas == "nan":
        return "diverged"
    # Uniform format (round 2): the value with its three recorded significant figures and the standard
    # error with one significant figure, both scaled by the power of ten of the value.
    m, s = float(meas), float(se)
    e = math.floor(math.log10(abs(m))) if m != 0 else math.floor(math.log10(s))
    v, sv = m / 10**e, s / 10**e
    mant = f"{v:+.2f}"
    se_txt = f"{float(f'{sv:.1g}'):g}"
    if e == 0:
        return rf"${mant}\pm{se_txt}$"
    return rf"$({mant}\pm{se_txt}){times(e)}$"


def predicted(pred):
    mant, e = sci(pred)
    return rf"${mant}{times(e)}$"


def main(src, dst, replicas=None):
    rows = parse(src)
    iid = parse_replicas(replicas) if replicas else {}
    out = []
    groups = [("on", p, r) for p in ("fp32", "fp16", "bf16") for r in ("rne", "sr")]
    groups += [("off", p, r) for p in ("fp16", "bf16") for r in ("rne", "sr")]
    last_shift = "on"
    first = True
    for shift, prec, rnd in groups:
        if shift != last_shift:
            out.append(r"\hline")
            out.append(r"\multicolumn{9}{l}{\emph{Without DDF shifting (reference)}} \\")
            last_shift = shift
        elif shift == "on" and not first:
            out.append(r"\hline")
        first = False
        for relax in ("omega", "sigma"):
            for weights in ("rounded", "int36"):
                cells = []
                for s in SETUPS:
                    key = (s, prec, rnd, shift, relax, weights)
                    if key in rows:
                        meas, se, pred = rows[key]
                        lost = ""
                        if key in iid:
                            meas, se, fin, k = iid[key]
                            if fin < k:
                                lost = rf"${{}}^{{{fin}/{k}}}$"
                        pr = predicted(pred)
                        if rnd == "rne" and weights == "int36":  # omits the dominant state rounding
                            pr = pr[:-1] + r"{}^\dagger$"
                        cells += [measured(meas, se) + lost, pr]
                    else:
                        cells += ["", ""]
                if not any(cells):
                    continue
                label = [FMT[prec] + "~" + rnd.upper(), rf"$\{relax}$", r"$\tilde w_i$" if weights == "rounded" else r"$\times36$"]
                out.append(" & ".join(label + cells) + r" \\")
    out.append(r"\hline\hline")  # must be in this file: \hline cannot follow \input
    with open(dst, "w", encoding="utf-8") as f:
        f.write("% Generated by paper/scripts/sweep_table.py from results/sweep.md"
                + (" and results/replicas.md" if replicas else "") + ". Do not edit.\n")
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
