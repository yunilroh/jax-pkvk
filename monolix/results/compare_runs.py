import os
import pandas as pd

path = os.path.dirname(os.path.abspath(__file__))
models = ["M1", "M2", "M3", "M4", "M5", "M6"]
struct = {
    "M1": "shared denominator [current]",
    "M2": "Loewe, shared Emax",
    "M3": "Bliss, shared Emax",
    "M4": "Bliss-Hill, shared Emax",
    "M5": "independent Emax",
    "M6": "independent Emax-Hill",
}


def read_ll(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        parts = [p.strip() for p in line.replace("\t", ",").split(",") if p.strip()]
        if len(parts) < 2:
            continue
        key = parts[0].upper().replace("-", "").replace("_", "").replace(" ", "")
        try:
            val = float(parts[1])
        except ValueError:
            continue
        if key in ("2LL", "OFV", "2XLOGLIKELIHOOD"):
            out["OFV"] = val
        elif key == "AIC":
            out["AIC"] = val
        elif key == "BIC":
            out["BIC"] = val
        elif key == "BICC":
            out["BICc"] = val
    return out

rows = []
for m in models:
    ll = read_ll(os.path.join(path, f"{m}", "LogLikelihood", "logLikelihood.txt"))
    rows.append(dict(model=m, **ll))

df = pd.DataFrame(rows)

print("=" * 84)
print("LIKELIHOOD CRITERIA  (lower = better)")
print("=" * 84)

lik = df.copy()
lik["structure"] = lik.model.map(struct)
for c in ("OFV", "AIC", "BIC", "BICc"):
    if c in lik and lik[c].notna().any():
        lik["d" + c] = lik[c] - lik[c].min()
print(lik.sort_values("BICc" if "BICc" in lik else "model")
        .to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

