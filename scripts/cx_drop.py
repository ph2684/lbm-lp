"""Drop the rows of one scheme from a counterexamples raw jsonl (keeps a copy as .bak); used once for the FTCS w
deviation (c0 rounding), so that `run` repeats those points with the fixed kernel."""
import json
import shutil
import sys

path, scheme = sys.argv[1], sys.argv[2]
shutil.copy(path, path + ".bak")
lines = open(path, encoding="utf-8").readlines()
keep = [ln for ln in lines if ln.strip() and json.loads(ln)["scheme"] != scheme]
with open(path, "w", encoding="utf-8") as fh:
    fh.writelines(keep)
print(len(lines), "->", len(keep))
