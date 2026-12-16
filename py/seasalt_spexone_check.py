"""One-page SPEXone check for the sea-salt boxes: AOD and AE against sun photometers, POLDER, VIIRS and ships.

Input: figure/seasalt_constraint/{val_matches.parquet,ss_final_chain.csv,val_viirs_boxes.csv,ss_ship_burden.csv}
and the 1 deg SPEXone files (box season only, one month at a time).
Out: figure/seasalt_constraint/SC12_spexone_check.png, spexone_check_*.csv
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ae_pair as ap
import figure_book as fb
import ppe_io
import regions as reg

ROOT = ppe_io.Path(__file__).resolve().parents[1]
O = ap.OUT
BOX = {"SAO_SOND": "South\nAtlantic\nSep-Dec", "SPO_DJF": "S Pacific\nfar south\nDec-Feb", "SIO_DJF": "South\nIndian\nDec-Feb",
       "SSPO_AMJ": "S Pacific\nmid-lat\nApr-Jun", "STPO_W_AMJ": "Central trop.\nPacific\nApr-Jun", "STPO_AMJ": "East trop.\nPacific\nApr-Jun"}
C = {"SPEXone": fb.OBS_COLOR["SPEXone"], "POLDER": fb.OBS_COLOR["POLDER"], "VIIRS": "#1b9e77", "Ships": "k"}
MONTHS = [(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 8)]


def cells() -> pd.DataFrame:
    out, lam = [], ap.second("SPEXone")       # 440 nm; 865 nm is not measured by SPEXone  [2026-12-16]
    two = f"aod_{lam}nm"
    for y, m in MONTHS:
        d = pd.read_parquet(ppe_io.spexone_file(y, m), columns=["lon_bin", "lat_bin", "n", "aod_550nm", two])
        lon, lat = d.lon_bin.to_numpy(float) % 360, d.lat_bin.to_numpy(float)
        for b in BOX:
            if m in reg.REGIONS[b]["season_months"]:
                k = reg.points_in_region(lon, lat, b) & (d.aod_550nm > .01).to_numpy()
                out.append(d.loc[k, ["n", "aod_550nm", two]].assign(region=b))
    d = pd.concat(out, ignore_index=True)
    d["ae"] = np.log(d.aod_550nm / d[two]) / np.log(lam / 550)
    return d


m = pd.read_parquet(O / "val_matches.parquet")
v = pd.read_csv(O / "val_viirs_boxes.csv").query("season").groupby("region")[["AOD", "AE"]].mean()
ch = pd.read_csv(O / "ss_final_chain.csv")
ship = pd.read_csv(O / "ss_ship_burden.csv").set_index("region")
raw = ch.loc[ch.obs_aod == "as given"]
src = {"SPEXone": raw.loc[raw.set == "pd2024"].set_index("region"), "POLDER": raw.loc[raw.set == "AeroCom"].set_index("region"), "VIIRS": v, "Ships": ship}

fig, ax = plt.subplots(2, 3, figsize=(19, 11.5))
sea = m.loc[(m.sat == "SPEXone") & (m.surface != "land")]
x = ax[0, 0]
for s, mk, c, lab in (("AERONET", "o", C["SPEXone"], "AERONET, coasts and islands"), (None, "^", "k", "ships")):
    g = sea.loc[sea.src == s] if s else sea.loc[sea.src != "AERONET"]
    x.scatter(g.aod, g.aod_sat, s=14 if s else 60, marker=mk, color=c, alpha=.45 if s else .9, lw=0, label=f"{lab} (n = {len(g)})")
x.plot([.01, 2], [.01, 2], "k", lw=1)
x.set(xscale="log", yscale="log", xlim=(.01, 2), ylim=(.01, 2), xlabel="Sun photometer AOD, 550 nm", ylabel="SPEXone AOD, 550 nm")
x.legend(fontsize=9, loc="lower right")
x.set_title("(a) SPEXone ocean retrieval, same day", loc="left", fontweight="bold")

x, edge = ax[0, 1], [0, .05, .1, .15, .2, .3, 3]
lab, rows = ["< 0.05", "0.05-0.1", "0.1-0.15", "0.15-0.2", "0.2-0.3", "> 0.3"], []
for (sat, land), st in {("SPEXone", False): dict(color=C["SPEXone"], marker="s", ls="-"), ("SPEXone", True): dict(color=C["SPEXone"], marker="s", ls=":", mfc="white"), ("POLDER", False): dict(color=C["POLDER"], marker="o", ls="-")}.items():
    q = m.loc[(m.sat == sat) & ((m.surface == "land") == land)]
    g = (q.aod_sat - q.aod).groupby(pd.cut(q.aod, edge, labels=lab), observed=True).agg(["mean", "sem", "size"])
    name = f"{sat}, {'land' if land else 'ocean'}"
    x.errorbar(range(len(g)), g["mean"], 1.96 * g["sem"], capsize=3, ms=8, label=name, **st)
    rows.append(g.assign(sample=name))
pd.concat(rows).round(4).to_csv(O / "spexone_check_bias_by_aod.csv")
x.axhline(0, color="k", lw=1)
x.set_xticks(range(len(lab)), lab)
x.set(xlabel="Sun photometer AOD, 550 nm", ylabel="Satellite minus sun photometer AOD")
x.legend(fontsize=9)
x.set_title("(b) Offset at low AOD is largest for SPEXone over ocean", loc="left", fontweight="bold")

x, g = ax[0, 2], sea.loc[(sea.aod > .1) & sea.ae.notna() & sea.ae_sat.notna()]
x.scatter(g.ae, g.ae_sat, s=14, color=C["SPEXone"], alpha=.5, lw=0)
x.plot([-.5, 2.5], [-.5, 2.5], "k", lw=1)
x.set(xlim=(-.5, 2.5), ylim=(-.5, 2.5), xlabel="Sun photometer AE", ylabel=f"SPEXone AE, {ap.PAIR} nm")
x.text(.04, .93, f"median difference {(g.ae_sat - g.ae).median():+.2f}\nn = {len(g)}, r = {g.ae_sat.corr(g.ae):.2f}", transform=x.transAxes, va="top", fontsize=10)
x.set_title("(c) SPEXone AE against sun photometers (ocean, AOD > 0.1)", loc="left", fontweight="bold")

for x, q, t in ((ax[1, 0], "AOD", "(d) AOD in the sea-salt boxes, no bias correction"), (ax[1, 1], "AE", "(e) AE in the same boxes")):
    for i, (s, d) in enumerate(src.items()):
        x.scatter(np.arange(6) + (i - 1.5) * .16, d.loc[list(BOX), q], s=110, marker={"SPEXone": "s", "POLDER": "o", "VIIRS": "D", "Ships": "^"}[s], color=C[s], label={"SPEXone": "SPEXone 2024-25", "POLDER": "POLDER 2010", "VIIRS": "VIIRS 2024-25", "Ships": "ships 2004-26"}[s])
    x.set_xticks(range(6), BOX.values(), fontsize=8)
    x.set_ylabel(q + (" at 550 nm" if q == "AOD" else ""))
    x.set_ylim(0, None)
    x.set_title(t, loc="left", fontweight="bold")
    x.grid(axis="y", color=".93")
    x.set_axisbelow(True)
ax[1, 0].legend(fontsize=9, loc="lower center", ncol=2)

x, d = ax[1, 2], cells()
lab = ["1-5", "6-15", "16-40", "41-100", "> 100"]
d["bin"] = pd.cut(d.n, [0, 5, 15, 40, 100, 1e6], labels=lab)
rows = []
for b, nm in BOX.items():
    g = d.loc[d.region == b].groupby("bin", observed=False).agg(aod=("aod_550nm", "mean"), ae=("ae", "median"), cells=("n", "size"))
    k = d.loc[(d.region == b) & (d.n > 40)]
    x.plot(lab, g.aod.where(g.cells >= 10), marker="s", label=nm.replace("\n", " "))
    rows.append(g.assign(region=b, mean_all=d.loc[d.region == b].aod_550nm.mean(), mean_dense=k.aod_550nm.mean(), ae_all=d.loc[d.region == b].ae.median(), ae_dense=k.ae.median()))
t = pd.concat(rows).round(3)
t.to_csv(O / "spexone_check_pixels_per_cell.csv")
x.set(xlabel="SPEXone pixels in the 1° cell and overpass", ylabel="SPEXone AOD, 550 nm")
x.set_ylim(0, None)
x.legend(fontsize=8.5)
x.set_title("(f) SPEXone AOD by number of pixels", loc="left", fontweight="bold")
for x in ax.flat:
    x.spines[["top", "right"]].set_visible(False)
fig.suptitle("SC12  SPEXone over the ocean: check for the sea-salt boxes", fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, .98), h_pad=2.5)
fig.savefig(O / "SC12_spexone_check.png", dpi=140)
print(t.to_string()); print(pd.read_csv(O / "spexone_check_bias_by_aod.csv").to_string())
