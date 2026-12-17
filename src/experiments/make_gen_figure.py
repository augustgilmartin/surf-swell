"""Generator slide figure: learned arrival shift per period band, and sampled whole-swell forecasts."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
z = np.load("results/specda_gen/pred_gen_shift.npz")
tau_h = z["tau"] * 3.0                     # steps -> hours; positive = NOAA's swell moved later
BANDS = ["8-10", "10-12", "12-14", "14-17", "17-21", "21-25"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
a1.bar(range(6), tau_h.mean(0), yerr=tau_h.std(0), color="#1f77b4", capsize=4)
a1.set_xticks(range(6), BANDS); a1.set_xlabel("Swell period (s)"); a1.set_ylabel("Learned delay (hours)")
a1.set_title("Learned shift: about 1.5 h at every period\n(most likely smoothing, see writeup)")
# sampled events: biggest 2017 Hawaii event, day-2+ leads, 21-25 s and 17-21 s bands
s = z["samples"].astype(np.float32); obs = z["obs"]; sid = z["sid"]
cand = np.where(sid == 0)[0]
i = cand[np.nanargmax(np.nanmax(obs[cand, :, 4], 1))]
lead = np.arange(57) * 3 / 24
for k in range(8):
    a2.plot(lead, s[i, k, :, 4], color="#1f77b4", alpha=0.35, lw=1.2, label="Generated futures (17-21 s)" if k == 0 else None)
a2.plot(lead, obs[i, :, 4], color="k", lw=2.2, label="Buoy measured")
a2.plot(lead, z["fc"][i, :, :, 4].mean(0), color="#d62728", lw=1.8, label="NOAA")
a2.set_xlabel("Days ahead"); a2.set_ylabel("Swell height (m)")
a2.set_title(f"One forecast, 8 sampled futures (Hawaii, issued {str(z['issue'][i])[:10]})")
a2.legend(frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig("figures/v4_generator.png", dpi=200)
print(np.round(tau_h.mean(0), 2))
