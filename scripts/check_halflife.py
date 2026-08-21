"""
Terminal and distribution half-lives for both bNAbs, per participant.
"""
import numpy as np
import pandas as pd

indiv = {
      # id      k12       k21       c1        k34       k43       c2       group
      9241: (0.181390, 0.067787, 0.193185, 0.089882, 0.091541, 0.052912, "sensitive"),
      9242: (0.107527, 0.069545, 0.222613, 0.051442, 0.095081, 0.069762, "sensitive"),
      9243: (0.194508, 0.064164, 0.185244, 0.086650, 0.089615, 0.057029, "sensitive"),
      9244: (0.075294, 0.081721, 0.226851, 0.048311, 0.098873, 0.076579, "sensitive"),
      9246: (0.150577, 0.070566, 0.214078, 0.072924, 0.090693, 0.061479, "sensitive"),
      9247: (0.104173, 0.073707, 0.216357, 0.063553, 0.092416, 0.067066, "sensitive"),
      9252: (0.110722, 0.070084, 0.201527, 0.058687, 0.093132, 0.061109, "sensitive"),
      9245: (0.157549, 0.070138, 0.206874, 0.076010, 0.089197, 0.059581, "resistant"),
      9248: (0.134537, 0.073591, 0.188292, 0.086771, 0.090582, 0.058748, "resistant"),
      9249: (0.130914, 0.074900, 0.230070, 0.047156, 0.096470, 0.060575, "resistant"),
      9250: (0.327778, 0.066210, 0.182458, 0.118635, 0.086392, 0.049067, "resistant"),
      9251: (0.073960, 0.078667, 0.218545, 0.057974, 0.094702, 0.065894, "resistant"),
      9253: (0.137991, 0.077499, 0.226086, 0.048472, 0.096084, 0.061582, "resistant"),
}
pop = dict(k12=0.12, k21=0.072, c1=0.21, k34=0.065, k43=0.09295771, c2=0.065)


def halflives(kin, kout, cl):
    M = np.array([[-kout, kin], [kout, -(kin + cl)]])
    ev = np.linalg.eigvals(M)
    return np.log(2) / min(abs(ev)), np.log(2) / max(abs(ev))


rows = []
for pid, (k12, k21, c1, k34, k43, c2, grp) in indiv.items():
    t1, d1 = halflives(k12, k21, c1)
    t2, d2 = halflives(k34, k43, c2)
    rows.append(dict(id=pid, group=grp,
                     t_term_3BNC=t1, t_dist_3BNC=d1,
                     t_term_1074=t2, t_dist_1074=d2))
df = pd.DataFrame(rows)

print("Per-participant half-lives (days)")
print("=" * 84)
print(df.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

print()
print("=" * 84)
print("SUMMARY  (mean +/- SD over the 13 participants)")
print("=" * 84)
for lab, term, dist in (("3BNC117", "t_term_3BNC", "t_dist_3BNC"),
                               ("10-1074", "t_term_1074", "t_dist_1074")):
    print(f"  {lab}")
    print(f"    terminal half-life      : {df[term].mean():5.1f} +/- {df[term].std(ddof=1):.1f} d"
          f"   [range {df[term].min():.1f}-{df[term].max():.1f}]")
    print(f"    distribution half-life  : {df[dist].mean():5.2f} +/- {df[dist].std(ddof=1):.2f} d")

pk = halflives(pop["k12"], pop["k21"], pop["c1"])
pl = halflives(pop["k34"], pop["k43"], pop["c2"])
print()
print("  population values")
print(f"    3BNC117 : terminal {pk[0]:.1f} d, distribution {pk[1]:.2f} d")
print(f"    10-1074 : terminal {pl[0]:.1f} d, distribution {pl[1]:.2f} d")

print()
print("  comparisons")
print("    Mendoza et al. 2018: ~15 d / ~23 d")
print("     Caskey et al. 2015: ~17 d / ~24 d")
