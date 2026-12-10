"""
make_live_cycle_figure.py
Figure 9: the live validation cycle of 9 December, logged by laptop_logger.

Run from this folder:  python make_live_cycle_figure.py
Reads:   live_cycle_09Dec.csv in this folder
Writes:  Fig9_live_cycle.jpg and Fig9_values.csv in this folder

"Actual remaining" is counted back from the moment the firmware's completion
rule fired (ml_status = "Dry (cycle complete)"). Readings before WET_START
(the first logged reading with the wet cloth in place) are left out.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "live_cycle_09Dec.csv"
WET_START = "2026-12-09 13:50:00"

d = pd.read_csv(SRC, parse_dates=["laptop_time"])
d = d[d.laptop_time >= WET_START].copy()
done = d[d.ml_status.str.contains("complete", na=False)].laptop_time.min()
d["min"] = (d.laptop_time - d.laptop_time.iloc[0]).dt.total_seconds() / 60
t_done = (done - d.laptop_time.iloc[0]).total_seconds() / 60
run = d[d.laptop_time < done].copy()
run["actual"] = (done - run.laptop_time).dt.total_seconds() / 60
run["error"] = run.ml_remaining_min - run.actual

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
ax[0].plot(d["min"], d.dd, color="tab:blue", lw=1)
ax[0].axhline(2, color="tab:red", ls="--", lw=0.8, label="2 %RH threshold")
ax[0].axvline(t_done, color="tab:green", ls=":", lw=1, label=f"marked complete ({t_done:.0f} min)")
ax[0].set_ylabel("Humidity gap DD (%RH)"); ax[0].set_title("Live cycle, 9 December"); ax[0].legend(fontsize=6, loc="center right")
ax[1].plot(run["min"], run.actual, color="tab:blue", lw=1.2, label="Actual, to completion")
ax[1].plot(run["min"], run.ml_remaining_min, color="tab:orange", lw=1.2, ls="--", label="Predicted on the device")
ax[1].axvline(t_done, color="tab:green", ls=":", lw=1)
ax[1].set_ylabel("Remaining time (min)"); ax[1].set_xlabel("Minutes since the wet cloth was logged"); ax[1].legend(fontsize=6, loc="upper right")
for a in ax: a.grid(True, alpha=0.3, lw=0.5)
fig.tight_layout()
fig.savefig(HERE / "Fig9_live_cycle.jpg", dpi=400, pil_kwargs={"quality": 95})

summary = pd.DataFrame([{
    "readings": len(run), "minutes_to_completion": round(t_done, 1),
    "first_prediction_min": round(run.ml_remaining_min.iloc[0], 1),
    "first_prediction_error_min": round(run.error.iloc[0], 1),
    "MAE_min": round(run.error.abs().mean(), 1), "mean_error_min": round(run.error.mean(), 1),
    "peak_DD_pctRH": round(d.dd.max(), 1), "DD_at_completion_pctRH": round(d[d.laptop_time >= done].dd.iloc[0], 1)}])
summary.to_csv(HERE / "Fig9_values.csv", index=False)
print(summary.T.to_string(header=False))
