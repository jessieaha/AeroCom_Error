# %% [markdown]
# # ATom vertical profiles: extinction, sea salt, sulfate and cloud condensation nuclei
#
# 2026-12-18.
#
# **Questions.** How are the ATom profiles made? What do they show for extinction, coarse and fine sea salt, and sulfate? Which of them matters for clouds?
#
# **Answer in short** (ocean, 62 to 8°S, 95 profiles)
#
# 1. **Sea salt is a surface story.** 79 % of its coarse mass lies below 1 km and 98 % below 2 km. It supplies 64 % of the column extinction.
# 2. **Sulfate reaches high.** Only 32 % of its mass lies below 1 km and half below 2 km. Its column mass is 6 times smaller than that of sea salt.
# 3. **Water is more than half of the extinction** (56 %), most of it on sea salt near the surface.
# 4. **For clouds it is the other way round.** Below 1 km sea salt is 87 % of the mass of sea salt, sulfate and organics, but only 10 % of the particles above 0.14 µm, the size that matters for clouds at low supersaturation.
#    CCN follow sulfate from day to day (r = 0.9), sea salt much less (r = 0.5 to 0.6).
#
# **Sources**
#
# * Extinction, composition and CCN: Brock et al. (2021), ACP 21, 15023, https://acp.copernicus.org/articles/21/15023/2021/
# * Size distributions: Brock et al. (2019), AMT 12, 3081, https://amt.copernicus.org/articles/12/3081/2019/
# * Sea salt: Murphy et al. (2019), ACP 19, 4093, https://acp.copernicus.org/articles/19/4093/2019/
# * Data: ATom Comprehensive Aerosol Properties V2, https://doi.org/10.3334/ORNLDAAC/2111
#
# **Code.** `py/atom_vertical.py`; this notebook only plots. Figures: `figure/seasalt_constraint/NB6_*.png`.
# Build with `python notebooks/py_to_ipynb.py notebooks/ATOM_PROFILES.py --execute --image-width 1800`.

# %% [markdown]
# ## 0. Setup

# %%
import sys
import warnings
from pathlib import Path

try:
    get_ipython()
    IN_IPYTHON = True
except NameError:
    IN_IPYTHON = False

try:
    project_root = Path(__file__).resolve().parent.parent
except NameError:
    project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
for p in (project_root, project_root / "notebooks", project_root / "py"):
    sys.path.insert(0, str(p))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

import atom_vertical as av               # profiles, CCN, numbers by particle type
import ppe_plots as pp

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 100)
if IN_IPYTHON:
    get_ipython().run_line_magic("matplotlib", "inline")

RERUN = False                            # True: recompute atomv_*.csv (about 1 minute, 1 CPU)
OUT = av.am.OUT                          # figure/seasalt_constraint
save_fig = pp.FigureSaver(OUT, dpi=200)
if RERUN:
    av.main()
L, C, R = (pd.read_csv(OUT / f"atomv_{n}.csv") for n in ("layers", "ccn", "drivers"))
COL = {"sea salt, coarse": "#1f5fa8", "sea salt, fine": "#6baed6", "sulfate": "#d62728", "sea salt": "#1f5fa8", "sulfate and organics": "#e8743b", "biomass burning": "#8c564b", "dust": "#c9a227", "other": "0.7"}
P = lambda kind, name, belt="62-8°S": L.query("kind == @kind and name == @name and belt == @belt").sort_values("z")

# %% [markdown]
# ## 1. How a profile is made
#
# The aircraft (NASA DC-8) climbed and descended between about 0.2 and 12 km all day long. Nothing is seen from a distance: the instruments sample the air along the way.
#
# | Step | What is done | Who |
# |---|---|---|
# | 1. Count and size | Optical and condensation counters give the number of dry particles by size, 3 nm to about 5 µm. A probe under the wing adds the larger ones | ATom team |
# | 2. Identify | A laser mass spectrometer (PALMS) looks at single particles and says what type each is. Its fractions by size are multiplied with the counted sizes. This gives sea salt, sulfate/organic, smoke and dust. Below about 0.14 µm the bulk composition comes from another mass spectrometer (AMS) | ATom team |
# | 3. Mass | Volume of each type times its density. Fine is below 1 µm dry diameter, coarse above | ATom team |
# | 4. Add water | Each type grows with the measured humidity according to its hygroscopicity (κ) | ATom team |
# | 5. Extinction | Mie theory gives the light extinction of the wet particles at ten wavelengths. **So extinction by type is calculated, not measured.** The total was checked against a direct optical measurement | ATom team |
# | 6. Profile | Cloud-free data are averaged over layers of 1 km. A profile must reach from below 1 km to at least 8 km | ATom team |
# | 7. Selection and column | Ocean, 62 to 8°S, lowest three layers complete: 95 of 640 profiles. Mass is converted from standard to real air density. Column = sum over layers × 1 km. Sea salt uses layers that have both mass and extinction | `atom_marine.py` |
#
# The figure shows one real profile. Dots are single minutes, lines are the layer means.

# %%
T, _ = av.samples()
x, lay, info = av.example(T)
fig, axes = plt.subplots(1, 4, figsize=(17, 5.5), sharey=True, constrained_layout=True)
for ax, obs, la, c, t, u in zip(axes, (x.ext, x.SS_coarse_calc * x.fac, x.SS_fine_calc * x.fac, x.sulfate_fine_calc * x.fac), ("ext", "ss_c", "ss_f", "so4"),
                                ("k", COL["sea salt, coarse"], COL["sea salt, fine"], COL["sulfate"]), ("Total extinction, 550 nm", "Sea salt, coarse", "Sea salt, fine", "Sulfate, fine"), ("Mm⁻¹", *["µg m⁻³"] * 3)):
    ax.scatter(obs.where(obs > 0), x.z, s=22, color=c, alpha=.45, label="one minute")
    ax.stairs(lay[la], np.arange(14), orientation="horizontal", baseline=None, color=c, lw=2.5, label="mean of 1 km layer")
    ax.set(xscale="log", xlabel=u, title=t, ylim=(0, 12))
    ax.grid(alpha=.25)
axes[0].set_ylabel("altitude [km]")
axes[0].legend(fontsize=9, loc="upper right")
fig.suptitle(f"One profile: {pd.Timestamp(info.time):%d %B %Y}, {abs(info.lat):.0f}°S, {360 - info.lon if info.lon > 180 else info.lon:.0f}°{'W' if info.lon > 180 else 'E'}", fontsize=12)
save_fig(fig, "NB6_01_one_profile.png")

# %% [markdown]
# ## 2. Extinction
#
# Mean of the 95 profiles at 550 nm and real humidity. 1 Mm⁻¹ over 1 km adds 0.001 to the AOD.

# %%
types = ["sea salt", "sulfate and organics", "biomass burning", "dust"]
z = P("extinction", "total").z.to_numpy()
tot = P("extinction", "total")["mean"].to_numpy()
parts = {k: P("extinction", k)["mean"].to_numpy() for k in types}
parts["other"] = np.clip(tot - sum(parts.values()), 0, None)
fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True, constrained_layout=True)
q = P("extinction", "total")
axes[0].fill_betweenx(z, q.lo, q.hi, color="0.75", label="5-95 %, flight days")
axes[0].plot(tot, z, "ko-", lw=2, label="total")
for k in ("sea salt", "sulfate and organics"):
    q = P("extinction", k)
    axes[0].plot(q["mean"], z, "o-", color=COL[k], lw=2, label=k)
q = P("extinction", "sulfate (by volume share)")
axes[0].plot(q["mean"], z, ":", color=COL["sulfate"], lw=2, label="sulfate alone (estimate)")
axes[0].set(xscale="log", xlim=(3e-3, 60), xlabel="extinction [Mm⁻¹]", ylabel="altitude [km]", title="Mean profile")
axes[0].legend(fontsize=9)
left = np.zeros(len(z))
for k, v in parts.items():
    axes[1].barh(z, 100 * v / tot, left=left, height=.9, color=COL[k], edgecolor="white", label=k)
    left += 100 * v / tot
axes[1].set(xlabel="share of extinction [%]", title="Which particles", xlim=(0, 100))
axes[1].legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3)
w = P("extinction", "water")["mean"].to_numpy()
axes[2].barh(z, 100 * w / tot, height=.9, color="#9ecae1", edgecolor="white", label="water in the particles")
axes[2].barh(z, 100 * (1 - w / tot), left=100 * w / tot, height=.9, color="0.55", edgecolor="white", label="dry matter")
axes[2].plot(P("humidity", "RH")["mean"], z, "k--", lw=2, label="relative humidity [%]")
axes[2].set(xlabel="share of extinction [%]", title="Water", xlim=(0, 100))
axes[2].legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3)
save_fig(fig, "NB6_02_extinction.png")
col = {k: v.sum() / 1e3 for k, v in {"total": tot, **parts, "water (in all types)": w}.items()}
display(pd.DataFrame(dict(AOD=col, share=pd.Series(col) / col["total"])).round(3))

# %% [markdown]
# * **Two thirds of the AOD lies below 1 km, 87 % below 2 km.** There sea salt dominates (78 % of the lowest layer).
# * **Above 2 km sulfate with organics, and smoke, take over.** The total extinction there is 20 to 100 times smaller than at the surface, so satellites hardly see it in the column.
# * The file gives sulfate and organics as **one** extinction, because PALMS finds them in the same particles. The dotted line splits it by dry volume. It is only an estimate.
#
# ## 3. Mass: coarse sea salt, fine sea salt, sulfate

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), constrained_layout=True)
for ax, b in zip(axes, ("62-8°S", "62-40°S", "40-8°S")):
    for k in ("sea salt, coarse", "sea salt, fine", "sulfate"):
        q = P("mass", k, b)
        ax.fill_betweenx(q.z, q.lo.clip(lower=1e-4), q.hi, color=COL[k], alpha=.18, lw=0)
        ax.plot(q["mean"], q.z, "o-", color=COL[k], lw=2, label=k)
    ax.set(xscale="log", xlim=(3e-4, 30), ylim=(0, 13), xlabel="mass [µg m⁻³]", title=f"{b} ({q.profiles.iloc[0]} profiles)")
    ax.grid(alpha=.25)
axes[0].set_ylabel("altitude [km]")
axes[0].legend(fontsize=9)
save_fig(fig, "NB6_03_mass.png")
m = L.query("kind == 'mass'").pivot_table(index=["belt", "name"], columns="z", values="mean")
display(pd.DataFrame({"column, mg m-2": m.sum(axis=1), "below 1 km": m[.5] / m.sum(axis=1), "below 2 km": (m[.5] + m[1.5]) / m.sum(axis=1)}).round(2))

# %% [markdown]
# * **Coarse sea salt falls by a factor of 75 from the first to the third layer.** The particles are heavy, dissolve easily and are washed out.
# * **Fine sea salt has nearly the same shape,** at 5 % of the mass. It comes from the same source and mixes with the same air.
# * **Sulfate falls by a factor of 4 only,** and then slowly, by another factor of 3 up to 11 km. It is made in the air from SO2 and DMS, also aloft, and its small particles live for days.
# * Above 8 km only a few nanograms of sea salt per m³ remain (Murphy et al. 2019 find the same). These values rest on very few particles.
#
# ## 4. Cloud condensation nuclei
#
# CCN are particles on which cloud droplets form. Their **number** counts, not their mass. The ATom team calculates CCN from size and composition. The right panels count the particles above a dry diameter, by type.

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True, constrained_layout=True)
for c, l, k in (("CCN_010", "0.1 %", "#084594"), ("CCN_020", "0.2 %", "#4292c6"), ("CCN_050", "0.5 %", "#9ecae1")):
    q = C.query("name == @c and belt == '62-8°S'").sort_values("z")
    axes[0].fill_betweenx(q.z, q.p25, q.p75, color=k, alpha=.2, lw=0)
    axes[0].plot(q["mean"], q.z, "o-", color=k, lw=2, label=f"supersaturation {l}")
axes[0].set(xlabel="CCN [cm⁻³, standard air]", ylabel="altitude [km]", title="CCN, 62-8°S (band: 25-75 % of flight days)", ylim=(0, 12), xlim=(0, 420))
axes[0].legend(fontsize=9)
for ax, b in zip(axes[1:], ("62-40°S", "40-8°S")):
    n = C.loc[C.belt == b].pivot(index="z", columns="name", values="mean")
    left = np.zeros(len(n))
    tp = {k: n[f"N {k} 0.1 %"] for k in ("sea salt", "sulfate and organics", "biomass burning")}
    tp["other"] = (n["N all 0.1 %"] - sum(tp.values())).clip(lower=0)
    for k, v in tp.items():
        ax.barh(n.index, v, left=left, height=.9, color=COL[k], edgecolor="white", label=k)
        left += v.to_numpy()
    ax.set(xlabel="particles above 0.14 µm [cm⁻³]", title=f"{b}: sea salt {100 * tp['sea salt'].iloc[0] / n['N all 0.1 %'].iloc[0]:.0f} % of the number below 1 km", xlim=(0, 115))
axes[1].legend(fontsize=9)
save_fig(fig, "NB6_04_ccn.png")

# %%
s = T.loc[T.lat.between(-62, -8) & (T.z < 1)]
s = s.loc[~av.ct.point_is_land(s.lon.values, s.lat.values)].groupby("day").mean()
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True, constrained_layout=True)
for ax, (c, k) in zip(axes, (("sulfate_fine_calc", "sulfate"), ("SS_fine_calc", "sea salt, fine"), ("SS_coarse_calc", "sea salt, coarse"))):
    south = s.lat < -40
    ax.scatter(s[c][south], s.CCN_020[south], s=45, color=COL[k], label="62-40°S")
    ax.scatter(s[c][~south], s.CCN_020[~south], s=45, facecolor="white", edgecolor=COL[k], linewidth=1.8, label="40-8°S")
    r = R.query("ccn == 'CCN_020' and mass == @k").iloc[0]
    ax.set(xscale="log", yscale="log", xlabel=f"{k} [µg m⁻³, standard air]", title=f"r = {r.r:.2f} ({r.days} flight days)")
    ax.legend(fontsize=9)
axes[0].set_ylabel("CCN at 0.2 % [cm⁻³]")
save_fig(fig, "NB6_05_ccn_drivers.png")
display(R.pivot(index="mass", columns="ccn", values="r").round(2))

# %% [markdown]
# * **Below 1 km sea salt is 15 % of the particles above 0.14 µm in the windy belt and 8 % further north.** Most of the rest is sulfate with organics, and aged smoke.
# * **CCN follow sulfate** (r = 0.85 to 0.94), not sea salt (0.5 to 0.6). Part of the sulfate link is built in, because CCN are calculated from the same size distributions.
# * **Limit.** Below 0.14 µm the particle type is not identified, so very small sea salt is counted as sulfate/organic. The sea-salt share is a lower bound at higher supersaturation.
#
# ## 5. What this means for a climate story
#
# | | Coarse sea salt | Fine sea salt | Sulfate |
# |---|---|---|---|
# | AOD over the ocean | large | small | small to moderate |
# | CCN number | almost none | some, most in the windy belt | most |
# | Forcing (present minus pre-industrial) | nearly none: natural in both periods | through the natural background | large: source changed, and DMS sets the background |
# | What ATom can constrain | mass, size, extinction | mass | mass by height, CCN |
#
# * **Sulfate and CCN carry the forcing uncertainty; coarse sea salt carries the AOD error.** In the ICON ensemble of Jia et al. (2026) SO2, DMS and particle size lead the forcing uncertainty.
# * **The two are connected.** AOD over the ocean is mostly sea salt. A model with too little sea salt can still reach the observed AOD with too much sulfate or water. Tuning to AOD then gives wrong CCN.
#   There is a first sign: in the windy boxes sulfate supplies 20 to 52 % of the AOD in the ensembles, while on ATom sulfate and organics together give 14 %.
#   Whether this changes CCN and forcing is a question for the ICON runs, not yet a result.
