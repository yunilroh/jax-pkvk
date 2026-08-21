"""
Monte Carlo error of the virtual trial 
(percentile bootstrap interval over the simulated cohort)
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n_boot = 500
landmarks = {"24 weeks": 168.0, "48 weeks": 336.0}

df = pd.read_csv("df_sim.csv")
n = len(df) // 4
blocks = {("Sensitive", "Ctrl"): df.iloc[0:n],
          ("Resistant", "Ctrl"): df.iloc[n:2 * n],
          ("Sensitive", "Opt"): df.iloc[2 * n:3 * n],
          ("Resistant", "Opt"): df.iloc[3 * n:4 * n]}
print("censored (no rebound by day 1000):",
      {f"{g}/{s}": int((b.Event == 0).sum()) for (g, s), b in blocks.items()}, "\n")


def km(t, e, grid):
    order = np.argsort(t)
    t, e = np.asarray(t)[order], np.asarray(e)[order]
    surv, at_risk, out, i = 1.0, len(t), [], 0
    for x in grid:
        while i < len(t) and t[i] <= x:
            if e[i] == 1:
                surv *= 1 - 1 / at_risk
            at_risk -= 1
            i += 1
        out.append(surv)
    return np.array(out)


def rmst(t, e, tau):
    grid = np.linspace(0, tau, 2001)
    return np.trapz(km(t, e, grid), grid)


def stats(bc, bo):
    out = {}
    out["median_ctrl"] = np.median(bc.Rebound)
    out["median_opt"] = np.median(bo.Rebound)
    tau = 365.0
    out["rmst_ctrl"] = rmst(bc.Rebound, bc.Event, tau)
    out["rmst_opt"] = rmst(bo.Rebound, bo.Event, tau)
    out["rmst_diff"] = out["rmst_opt"] - out["rmst_ctrl"]

    for lab, x in landmarks.items():
        out[f"supp_ctrl_{lab}"] = 100 * np.mean(bc.Rebound.values > x)
        out[f"supp_opt_{lab}"] = 100 * np.mean(bo.Rebound.values > x)
    
    return out


labels = [
    ("median time to rebound, control (d)", "median_ctrl", 0),
    ("median time to rebound, optimized (d)", "median_opt", 0),
    ("RMST to 365 d, control (d)", "rmst_ctrl", 1),
    ("RMST to 365 d, optimized (d)", "rmst_opt", 1),
    ("RMST difference (d)", "rmst_diff", 1),
    ("suppressed at 24 weeks, control (%)", "supp_ctrl_24 weeks", 0),
    ("suppressed at 24 weeks, optimized (%)", "supp_opt_24 weeks", 0),
    ("suppressed at 48 weeks, control (%)", "supp_ctrl_48 weeks", 0),
    ("suppressed at 48 weeks, optimized (%)", "supp_opt_48 weeks", 0),
]

for group in ("Sensitive", "Resistant"):
    bc, bo = blocks[(group, "Ctrl")], blocks[(group, "Opt")]
    point = stats(bc, bo)

    boot = {k: [] for k, _, _ in [(v, 0, 0) for _, v, _ in labels]}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)                     
        r = stats(bc.iloc[idx], bo.iloc[idx])
        for _, key, _ in labels:
            boot[key].append(r[key])

    print("=" * 84)
    print(f"{group.upper()}  (n = {n} paired virtual patients)")
    print("=" * 84)
    for lab, key, d in labels:
        lo, hi = np.percentile(boot[key], [2.5, 97.5])
        print(f"  {lab:40s} {point[key]:9.{d}f}   [{lo:.{d}f}, {hi:.{d}f}]")

    # paired within-patient contrast
    diff = bo.Rebound.values - bc.Rebound.values
    print(f"  {'paired within-patient gain, median (d)':40s} {np.median(diff):9.1f}"
          f"   [{np.percentile(diff, 25):.1f}, {np.percentile(diff, 75):.1f}] IQR")
    print(f"  {'  fraction of patients improved':40s} {100*np.mean(diff > 0):9.1f} %")
    print()
