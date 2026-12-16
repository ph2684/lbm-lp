"""Convert the Markdown tables in results/*.md into LaTeX longtables for the run-record Appendices of
paper/main.tex (paper/app_records.tex).

Usage: python record_tables.py <results dir> <output dir>

For every results/<name>.md listed in FILES, writes <output dir>/rec_<name>.tex.  File names, script
names and paths in headings, prose and column headers are removed (no unpublished files are cited).
Each Markdown heading becomes a table caption; columns whose value is the same in
every row are moved into the caption ("fixed: ...") to keep the tables narrow.
Numbers are copied digit for digit; only their typesetting changes.
"""

import re
import sys
from pathlib import Path

FILES = ["storage", "followup", "hardware", "stats"]
ONLY = {"stats": ("Summary",), "followup": ("B.",)}  # tables kept per file (by heading); the rest stays in the repository


def _col(head, name):
    names = [h.strip() for h in head]
    return names.index(name) if name in names else None


def keep_storage(head, row):
    """Storage baseline: only the standard representation (shift on, sigma, integer weights), which the text cites."""
    js, jr, jw = _col(head, "shift"), _col(head, "relax"), _col(head, "weights")
    return all(j is None or row[j].strip() == v for j, v in ((js, "on"), (jr, "sigma"), (jw, "int36")))


def keep_hardware(head, row):
    """Arithmetic-model variants: only exact stochastic rounding (with or without FP32 accumulation), which the text cites."""
    j = _col(head, "SR bits")
    return j is None or row[j].strip() in ("exact", "-", "--")


ROWS = {"storage": keep_storage, "hardware": keep_hardware}  # row filters per file

NUM = re.compile(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?")
SCI = re.compile(r"^([+-]?)(\d+(?:\.\d+)?)e([+-]?)0*(\d+)$")

TOKENS = {
    "fp64": "FP64", "fp32": "FP32", "fp16": "FP16", "bf16": "BF16",
    "rne": "RNE", "sr": "SR", "RNE": "RNE", "SR": "SR",
    "int36": r"$\times36$", "rounded": r"$\tilde w_i$",
    "omega": r"$\omega$", "sigma": r"$\sigma$", "chi": r"$\chi$",
    "lambda": r"$\lambda$", "lin": "lin.", "shift=on": "", "shift=off": "no shift",
    "tgv": "TGV", "shear": "shear",
}

HEADER = {
    "+-": r"$\pm$", "+- (1 s.e.)": r"$\pm$", "s.e.": "s.e.",
    "u/lambda": r"$\uro/\lambda$", "chi": r"$\chi$", "chi^2": r"$\chi^2$",
    "omega": r"$\omega$", "sigma": r"$\sigma$", "k": "$k$", "s": "$k$",
    "p": "$p$", "z": "$z$", "N": "$N$", "H": "$H$", "U": "$U$",
    "q": "$q$", "uc": r"$u_c$", "nu": r"$\nu$", "pred uc": r"pred.\ $u_c$",
    "max abs z": r"max $|z|$", "nu_fit / nu - 1": r"$\nu_{\rm fit}/\nu-1$",
    "max abs profile error / u_max": r"max $|\delta u|/u_{\max}$",
    "slip / U": "slip$/U$",
}


FILEREF = re.compile(r"\s*\([^()]*(?:\.md|\.json|\.jsonl|\.py|results/|scripts/|notes/)[^()]*\)"
                     r"|\s*(?:of\s+|from\s+|in\s+)?\S+\.(?:md|json|jsonl|py)\b")


def strip_files(text):
    """Remove parenthetical file references and bare file names from captions and headers."""
    return FILEREF.sub("", text)


def fmt_num(tok):
    m = SCI.match(tok)
    if not m:
        return f"${tok}$" if NUM.fullmatch(tok) else tok
    sign, mant, esign, exp = m.groups()
    if exp == "0":
        return f"${sign}{mant}$"
    # compact e-notation keeps the wide tables within the page: -4.13e-5 means -4.13 x 10^-5
    return f"${sign}{mant}\\mathrm{{e}}{'{-}' if esign == '-' else ''}{exp}$"


def esc(s):
    return s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_").replace("^", r"\^{}")


def fmt_cell(cell):
    cell = cell.strip()
    if cell in ("nan", "+nan", "-nan", "-", ""):
        return "--"
    if cell.startswith("[") and cell.endswith("]"):
        a, b = cell[1:-1].split(",")
        return "[" + fmt_num(a.strip()) + ", " + fmt_num(b.strip()) + "]"
    out = []
    for w in cell.split():
        if w in TOKENS:
            out.append(TOKENS[w])
        elif w == "+-":
            out.append(r"$\pm$")
        elif "=" in w:
            k, v = w.split("=", 1)
            out.append(f"${HEADER.get(k, k).strip('$')}={v}$" if NUM.fullmatch(v) else esc(w))
        elif NUM.fullmatch(w):
            out.append(fmt_num(w))
        else:
            out.append(esc(w))
    return " ".join(x for x in out if x)


def fmt_head(h):
    h = h.strip()
    if h in HEADER:
        return HEADER[h]
    return " ".join(TOKENS.get(w, esc(w)) if w in ("omega", "sigma", "chi") else esc(w) for w in h.split())


def fmt_word(w):
    m = re.match(r"^([(\[]*)(.*?)([)\],:;.]*)$", w)
    pre, core, post = m.groups()
    core = fmt_cell(core) if ("=" in core or core in TOKENS) else esc(core)
    return pre + core + post


def fmt_title(t):
    t = strip_files(t.lstrip("#").strip())
    return " ".join(fmt_word(w) for w in t.split())


def parse(md):
    """Yield (title, prose lines, header, rows) blocks."""
    title, prose, table = None, [], []
    for line in md.splitlines() + [""]:
        if line.startswith("|"):
            line = line.replace("log|err|", "log abs(err)").replace("|err|", "abs(err)")  # literal |err| is no column break
            table.append([c for c in line.strip().strip("|").split("|")])
            continue
        if table:
            yield title, prose, table[0], [r for r in table[2:]]
            table, prose = [], []
        if line.startswith("#"):
            title = line
            prose = []
        elif line.strip():
            prose.append(line.strip())


def emit(title, prose, head, rows):
    keep = [j for j in range(len(head)) if len(rows) < 2 or len({r[j].strip() for r in rows}) > 1]
    if "run" in [h.strip() for h in head]:  # the run label already ends with the rounding mode
        keep = [j for j in keep if head[j].strip() != "rounding"]
    fixed = [f"{fmt_head(head[j])} {fmt_cell(rows[0][j])}" for j in range(len(head)) if j not in keep and rows]
    cap = fmt_title(title) if title else ""
    if fixed:
        cap += r". Same in every row: " + "; ".join(fixed)
    if prose:
        cap += ". " + esc(strip_files(" ".join(prose)))
    width = sum(max([len(head[j])] + [len(r[j].strip()) for r in rows]) for j in keep)
    size = r"\scriptsize"

    def spec(j):
        wide = max(len(r[j].strip()) for r in rows) if rows else 0
        return "l"

    lines = [r"{" + size, r"\setlength{\tabcolsep}{3pt}",
             r"\begin{longtable}{@{}" + "".join(spec(j) for j in keep) + "@{}}",
             r"\caption{" + cap + r"}\\", r"\hline\hline"]
    hdr = " & ".join(fmt_head(strip_files(head[j])) for j in keep) + r" \\ \hline"
    lines += [hdr, r"\endfirsthead", r"\hline", hdr, r"\endhead", r"\hline\endfoot"]
    for r in rows:
        row = " & ".join(fmt_cell(r[j]) for j in keep)
        lines.append(("{}" if row.startswith("[") else "") + row + r" \\")  # {}: no optional argument of \\
    lines += [r"\hline\hline", r"\end{longtable}}", ""]
    return "\n".join(lines)


def main(src, dst):
    src, dst = Path(src), Path(dst)
    for name in FILES:
        md = (src / f"{name}.md").read_text(encoding="utf-8")
        body = [f"% generated by paper/scripts/record_tables.py from results/{name}.md; do not edit"]
        for title, prose, head, rows in parse(md):
            if name in ONLY and not (title and title.lstrip("#").strip().startswith(ONLY[name])):
                continue
            if name in ROWS:
                rows = [r for r in rows if ROWS[name](head, r)]
            if rows:
                body.append(emit(title, prose, head, rows))
        text = "\n".join(body)
        if name == "stats":  # source-table labels of the statistics table
            text = text.replace("replicas sweep:", "Table II, RNE:").replace("sweep:", "Table II, SR:")
        (dst / f"rec_{name}.tex").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
