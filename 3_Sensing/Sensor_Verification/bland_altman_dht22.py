"""
bland_altman_dht22.py
Bland-Altman limits-of-agreement analysis for two DHT22 sensors logged together
(temp1_c/humidity1_pct = sensor 1, temp2_c/humidity2_pct = sensor 2).

Usage: python bland_altman_dht22.py <input.csv> [output_folder] [name of sensor 1] [name of sensor 2]
Needs: pandas, numpy, scipy, matplotlib
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "."
NAME1 = sys.argv[3] if len(sys.argv) > 3 else "sensor 1"
NAME2 = sys.argv[4] if len(sys.argv) > 4 else "sensor 2"
os.makedirs(out, exist_ok=True)
d = pd.read_csv(src)
d["t_min"] = (d["elapsed_ms"] - d["elapsed_ms"].iloc[0]) / 60000.0

# DHT22 datasheet accuracy (AM2302): +/-0.5 C, +/-2 %RH (typical).
# Difference of two independent sensors -> sqrt(2) x single-sensor accuracy.
SPEC = {"T": 0.5, "RH": 2.0}
PAIRS = {"T": ("temp1_c", "temp2_c", "Temperature", "°C"),
         "RH": ("humidity1_pct", "humidity2_pct", "Relative humidity", "%RH")}


def lag1_autocorr(x):
    x = np.asarray(x) - np.mean(x)
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x * x))


def ba(a, b, label):
    m = (a + b) / 2.0
    diff = a - b
    n = len(diff)
    bias = diff.mean()
    sd = diff.std(ddof=1)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    # naive CIs (Bland & Altman 1986/1999), assuming independent samples
    t = stats.t.ppf(0.975, n - 1)
    se_bias = sd / np.sqrt(n)
    se_loa = sd * np.sqrt(3.0 / n)
    # effective sample size for autocorrelated time series (AR(1) approximation)
    r1 = lag1_autocorr(diff)
    n_eff = max(2.0, n * (1 - r1) / (1 + r1))
    t_e = stats.t.ppf(0.975, n_eff - 1)
    se_bias_e = sd / np.sqrt(n_eff)
    se_loa_e = sd * np.sqrt(3.0 / n_eff)
    # proportional bias: regress difference on mean
    reg = stats.linregress(m, diff)
    # normality of differences
    shapiro_p = float(stats.shapiro(diff.sample(min(n, 5000), random_state=0))[1]) if n >= 3 else np.nan
    # non-parametric LoA (2.5th / 97.5th percentile)
    p_lo, p_hi = np.percentile(diff, [2.5, 97.5])
    spec_pair = 1.96 * np.sqrt(2) * SPEC[label] / 1.96   # = sqrt(2)*spec, spec taken as ~95 % bound
    within = float(np.mean((diff >= lo) & (diff <= hi)) * 100)
    return dict(
        n=n, mean_of_means=round(m.mean(), 3), bias=round(bias, 3), sd_diff=round(sd, 3),
        loa_lower=round(lo, 3), loa_upper=round(hi, 3), loa_width=round(hi - lo, 3),
        pct_points_within_loa=round(within, 1),
        bias_ci95_naive=[float(round(bias - t * se_bias, 3)), float(round(bias + t * se_bias, 3))],
        loa_lower_ci95_naive=[round(lo - t * se_loa, 3), round(lo + t * se_loa, 3)],
        loa_upper_ci95_naive=[round(hi - t * se_loa, 3), round(hi + t * se_loa, 3)],
        lag1_autocorrelation=round(r1, 3), n_effective=round(n_eff, 1),
        bias_ci95_autocorr_adjusted=[round(bias - t_e * se_bias_e, 3), round(bias + t_e * se_bias_e, 3)],
        loa_lower_ci95_autocorr_adjusted=[round(lo - t_e * se_loa_e, 3), round(lo + t_e * se_loa_e, 3)],
        loa_upper_ci95_autocorr_adjusted=[round(hi - t_e * se_loa_e, 3), round(hi + t_e * se_loa_e, 3)],
        proportional_bias_slope=round(reg.slope, 4), proportional_bias_p=float(f"{reg.pvalue:.3g}"),
        proportional_bias_r2=round(reg.rvalue ** 2, 3),
        shapiro_wilk_p=float(f"{shapiro_p:.3g}"),
        nonparametric_loa_2_5_97_5=[round(p_lo, 3), round(p_hi, 3)],
        datasheet_pair_tolerance=round(spec_pair, 3),
        range_of_means=[round(m.min(), 2), round(m.max(), 2)],
        distinct_difference_values=int(diff.round(3).nunique()),
        pct_zero_difference=round(float((diff.round(3) == 0).mean() * 100), 1),
    ), m, diff, reg


def _plain(o):
    if isinstance(o, dict): return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_plain(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o


results, plotdata = {}, {}
cleaning = {"rows_in_file": len(d)}
for key, (c1, c2, name, unit) in PAIRS.items():
    sub = d[["t_min", c1, c2]].apply(pd.to_numeric, errors="coerce").dropna()
    cleaning[f"{key}_paired_rows"] = len(sub)
    r, m, diff, reg = ba(sub[c1], sub[c2], key)
    # 1-minute block means: reduces autocorrelation, second view of the same data
    blk = sub.assign(b=(sub["t_min"] // 1).astype(int)).groupby("b")[[c1, c2]].mean()
    r1m, *_ = ba(blk[c1], blk[c2], key)
    results[key] = _plain({"all_samples": r, "one_minute_means": r1m})
    plotdata[key] = (m, diff, reg, r, name, unit, sub)

with open(os.path.join(out, "bland_altman_results.json"), "w") as fh:
    json.dump({"source": os.path.basename(src), "cleaning": cleaning, "results": results}, fh, indent=2)

rows = []
for key, v in results.items():
    for basis, r in v.items():
        rows.append({"variable": key, "basis": basis, "n": r["n"], "bias": r["bias"], "sd": r["sd_diff"],
                     "loa_lower": r["loa_lower"], "loa_upper": r["loa_upper"],
                     "loa_lower_ci95_adj": r["loa_lower_ci95_autocorr_adjusted"],
                     "loa_upper_ci95_adj": r["loa_upper_ci95_autocorr_adjusted"],
                     "prop_bias_slope": r["proportional_bias_slope"], "prop_bias_p": r["proportional_bias_p"],
                     "lag1_r": r["lag1_autocorrelation"], "n_eff": r["n_effective"],
                     "datasheet_pair_tolerance": r["datasheet_pair_tolerance"]})
pd.DataFrame(rows).to_csv(os.path.join(out, "bland_altman_summary.csv"), index=False)

# ---------------- figure ----------------
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
for i, key in enumerate(["T", "RH"]):
    m, diff, reg, r, name, unit, sub = plotdata[key]
    a = ax[i, 0]
    a.scatter(m, diff, s=10, alpha=.45, color="#1F3864", edgecolor="none", label="paired readings")
    a.axhline(r["bias"], color="#1B7F79", lw=2, label=f"bias {r['bias']:+.2f} {unit}")
    for v, lab in ((r["loa_upper"], "upper"), (r["loa_lower"], "lower")):
        a.axhline(v, color="#E8A33D", lw=1.6, ls="--")
        a.text(m.max(), v, f" {lab} LoA {v:+.2f}", va="bottom", ha="right", fontsize=9, color="#9C6A14")
    lo_ci, hi_ci = r["loa_lower_ci95_autocorr_adjusted"], r["loa_upper_ci95_autocorr_adjusted"]
    a.axhspan(*lo_ci, color="#E8A33D", alpha=.12); a.axhspan(*hi_ci, color="#E8A33D", alpha=.12)
    tol = r["datasheet_pair_tolerance"]
    a.axhline(tol, color="#9C3B2E", lw=1, ls=":"); a.axhline(-tol, color="#9C3B2E", lw=1, ls=":",
              label=f"datasheet pair tolerance ±{tol:.2f}")
    xs = np.linspace(m.min(), m.max(), 10)
    a.plot(xs, reg.intercept + reg.slope * xs, color="grey", lw=1,
           label=f"trend slope {reg.slope:+.3f} (p={reg.pvalue:.2g})")
    a.set_xlabel(f"Mean of {NAME1} and {NAME2} ({unit})")
    a.set_ylabel(f"{NAME1} − {NAME2} ({unit})")
    a.set_title(f"Bland–Altman: {name}  (n = {r['n']})")
    a.legend(fontsize=8, loc="best"); a.grid(alpha=.3)
    b = ax[i, 1]
    b.plot(sub["t_min"], sub.iloc[:, 1] - sub.iloc[:, 2], color="#1F3864", lw=.8)
    b.axhline(r["bias"], color="#1B7F79", lw=1.5)
    b.axhline(r["loa_upper"], color="#E8A33D", ls="--"); b.axhline(r["loa_lower"], color="#E8A33D", ls="--")
    b.set_xlabel("Elapsed time (min)"); b.set_ylabel(f"{NAME1} − {NAME2} ({unit})")
    b.set_title(f"{name} difference over time (lag-1 r = {r['lag1_autocorrelation']:.2f})")
    b.grid(alpha=.3)
fig.suptitle(f"DHT22 agreement – {os.path.basename(src)}\n"
             "shaded bands = 95 % CI of each limit (adjusted for autocorrelation)", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(out, "bland_altman_dht22.png"), dpi=150)
print(json.dumps(results, indent=1))
