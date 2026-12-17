"""Experiment-setup graphic: North Pacific map with buoys and swell paths, data flow, and year split."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
import cartopy.crs as ccrs
import cartopy.feature as cf

plt.rcParams.update({"font.size": 13})
fig = plt.figure(figsize=(14, 6.2))
pc = ccrs.PlateCarree()
ax = fig.add_axes([0.01, 0.03, 0.56, 0.92], projection=ccrs.PlateCarree(central_longitude=180))
ax.set_extent([165, 245, 12, 60], crs=pc)
ax.add_feature(cf.OCEAN, facecolor="#e8f1f8"); ax.add_feature(cf.LAND, facecolor="#d9d9d9")
ax.add_feature(cf.COASTLINE, linewidth=0.6, edgecolor="#777")
# storm track and swell paths
ax.text(176, 50.5, "North Pacific\nstorm track", transform=pc, ha="center", fontsize=13, color="#444", style="italic")
for (x0, y0), (x1, y1) in [((180, 47.5), (197.0, 25.8)), ((185, 47.5), (230.0, 39.5))]:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords=pc._as_mpl_transform(ax), textcoords=pc._as_mpl_transform(ax),
                arrowprops=dict(arrowstyle="-|>", lw=3, color="#5b8db8", alpha=0.8, connectionstyle="arc3,rad=-0.15", mutation_scale=22))
ax.text(205, 41, "swell", transform=pc, color="#5b8db8", fontsize=13, fontweight="bold")
B = [("NW Hawaii", 197.94, 24.32, "#1f77b4", (1.2, 0.6, "left")),
     ("San Francisco", 237.16, 37.76, "#1f77b4", (-1.2, 1.0, "right")),
     ("Monterey", 237.60, 36.79, "#1f77b4", (-1.2, -2.2, "right")),
     ("Hawaii offshore", 197.72, 23.44, "#999999", (1.2, -2.0, "left")),
     ("Offshore N. California", 222.62, 40.78, "#999999", (0, 1.4, "center"))]
for name, lon, lat, c, (dx, dy, ha) in B:
    ax.scatter(lon, lat, s=130, color=c, edgecolor="k", zorder=5, transform=pc)
    ax.text(lon + dx, lat + dy, name, transform=pc, ha=ha, fontsize=12, zorder=6)
ax.set_title("Buoys (blue = scored, grey = extra inputs)", fontsize=14)

# flow row
fa = fig.add_axes([0.59, 0.52, 0.40, 0.40]); fa.axis("off"); fa.set_xlim(0, 10); fa.set_ylim(0, 4)
boxes = [(0.0, 2.3, "NOAA physics\nforecast, 7 days"), (0.0, 0.3, "Live buoy: past\n24 h of spectra"),
         (3.6, 1.3, "SpecDA\nnetwork"), (6.9, 1.3, "Swell spectrum +\nchance of good surf")]
for x, y, t in boxes:
    hl = "SpecDA" in t
    fa.add_patch(FancyBboxPatch((x, y), 2.9 if x > 6 else 2.6, 1.4, boxstyle="round,pad=0.05",
                                fc="#1f77b4" if hl else ("#dbe9f5" if x > 6 else "#f2f2f2"), ec="#888"))
    fa.text(x + (1.45 if x > 6 else 1.3), y + 0.7, t, ha="center", va="center", fontsize=12, color="white" if hl else "#111",
            fontweight="bold" if hl else None)
for (x0, y0), (x1, y1) in [((2.65, 3.0), (3.55, 2.3)), ((2.65, 1.0), (3.55, 1.7)), ((6.25, 2.0), (6.85, 2.0))]:
    fa.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, color="#888", lw=2))
fa.set_title("What goes in and what comes out", fontsize=14)

# slim year strip
ya = fig.add_axes([0.60, 0.08, 0.38, 0.30]); ya.axis("off"); ya.set_xlim(0, 8); ya.set_ylim(-1.2, 1.4)
col = {2017: "#d62728", 2016: "#ff9f1c"}
for i, y in enumerate(range(2012, 2020)):
    ya.add_patch(Rectangle((i, 0.2), 0.92, 0.6, color=col.get(y, "#1f77b4")))
    ya.text(i + 0.46, 0.5, str(y), ha="center", va="center", color="white", fontsize=12, fontweight="bold")
for x, lab, c in [(0.0, "Train", "#1f77b4"), (1.6, "Model choices", "#ff9f1c"), (4.3, "Held-out test", "#d62728")]:
    ya.add_patch(Rectangle((x, -0.55), 0.3, 0.3, color=c)); ya.text(x + 0.42, -0.4, lab, va="center", fontsize=12)
ya.set_title("Years: split by time", fontsize=14)
fig.savefig("figures/setup_buoys_years.png", dpi=200)
