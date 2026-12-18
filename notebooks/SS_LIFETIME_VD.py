# %% [markdown]
# # Sea-salt lifetime and deposition velocity
#
# 2026-12-18. Follows `AOD_SS_SO4_ERROR.ipynb`. That notebook showed that the sea-salt lifetime is uncertain by a factor of 1.8 and that the
# deposition velocity $v_d$ is the main reason.
#
# **Questions.** How well must $v_d$ be known to help? Can it be taken from measurements instead of from models? What happens to lifetime and emission?
#
# **Answer in short**
#
# 1. **Models disagree on $v_d$ by a factor of 20,** from 0.6 to 13 cm/s. Without IFS it is a factor of 6.
# 2. **Knowing $v_d$ within a factor of 1.3 is enough.** It lowers the lifetime error from 1.74 to about 1.4. Beyond a factor of 2 the measurement does not help.
# 3. **The particle sizes measured on ATom give $v_d$ = 0.5 to 0.9 cm/s,** up to 1.3 if the inlet lost most large particles. This is the low end of the models.
# 4. **The lifetime becomes 0.6 to 1.1 days, about twice the value used so far.** The emission needed for the same burden is about half.
# 5. **The main conclusion stays.** In the windy boxes the ensembles emit 3 to 7 times too little, where the earlier estimate was 6 to 17. Their burden deficit does not change.
# 6. **No satellite quantity can replace this.** AE follows $v_d$ between models, but mainly because of one model family.
#
# **Truth in the tests.** Only AeroCom models play the truth. Members of a perturbed ensemble are variants of one model, with parameters moved on purpose, so they are not used.
#
# $$\frac{1}{\tau} = \underbrace{\frac{v_d}{H}}_{\text{dry}} + k_{wet}, \qquad H = \frac{B}{C_0}, \qquad v_d = \frac{\sum_D v_d(D)\,C_0(D)}{\sum_D C_0(D)}$$
#
# **Code.** `py/seasalt_vd.py`; this notebook only plots. Figures are saved as `figure/seasalt_constraint/NB5_*.png`.
# Build with `python notebooks/py_to_ipynb.py notebooks/SS_LIFETIME_VD.py --execute --image-width 1800`.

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

import ppe_plots as pp
import seasalt_sensitivity as ss         # boxes and seasons
import seasalt_vd as sv                  # everything on deposition velocity

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 100)
if IN_IPYTHON:
    get_ipython().run_line_magic("matplotlib", "inline")   # the modules above select the Agg backend

RERUN = False                            # True: recompute vd_*.csv (about 1 minute, 1 CPU)
OUT = sv.OUT                             # figure/seasalt_constraint
save_fig = pp.FigureSaver(OUT, dpi=200)
if RERUN:
    sv.main()
V = {n: pd.read_csv(OUT / f"vd_{n}.csv") for n in ("models", "osse", "coverage", "predictors", "size", "atom", "cuts", "box", "lifetime", "gap")}
WINDY = list(ss.WINDY)
BOXES = WINDY + [r for r in sv.SIX if r not in WINDY]
TITLE = {"SAO_SOND": "South Atlantic", "SPO_DJF": "far South Pacific", "SIO_DJF": "South Indian Ocean", "SSPO_AMJ": "South Pacific", "STPO_W_AMJ": "western trop. S. Pacific", "STPO_AMJ": "tropical S. Pacific"}
COL = {"slinn": "#1b9e77", "zhang": "#7570b3", "emerson": "#d95f02"}
NAME = {"slinn": "Slinn & Slinn (1980)", "zhang": "Zhang et al. (2001)", "emerson": "Emerson et al. (2020)"}

# %% [markdown]
# ## 1. What the models use
#
# $v_d$ is the dry deposition flux divided by the concentration in the lowest layer. One value per model: median of the six boxes.

# %%
M = V["models"].dropna(subset=["vd_cms"])
m = M.groupby("model")[["vd_cms", "H", "k_dry", "k_wet", "tau"]].median().sort_values("vd_cms")
lab = [n.split("_AP3")[0].replace("-met2010", "").replace("2016-PD", "").replace("-CAMS-CTRL", "").replace("ECMWF-", "") + (" (2019)" if n.endswith("CTRL2019") and n.startswith("TM5") else "") for n in m.index]
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), width_ratios=[1.3, 1.3, 1], constrained_layout=True)
y = np.arange(len(m))
lo, hi = M.groupby("model").vd_cms.min().loc[m.index], M.groupby("model").vd_cms.max().loc[m.index]
axes[0].hlines(y, lo, hi, color="0.75", lw=5)
axes[0].plot(m.vd_cms, y, "o", color="#2c5f8a", ms=8)
axes[0].axvspan(V["atom"].query("quantity == 'vd' and tail == 1").value.min(), V["atom"].query("quantity == 'vd' and tail == 4").value.max(), color="#1b9e77", alpha=.2, label="ATom sizes (section 4)")
axes[0].set(xscale="log", xlabel="deposition velocity [cm s⁻¹]", title="Models differ more than boxes (grey: range over boxes)")
axes[0].set_yticks(y, lab, fontsize=9)
axes[0].set_xticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
axes[0].legend(fontsize=9, loc="lower right")
axes[1].barh(y, m.k_dry, color="#c98b2b", label="dry")
axes[1].barh(y, m.k_wet, left=m.k_dry, color="#3182bd", label="wet")
axes[1].set_yticks(y, [])
axes[1].set(xlabel="removal rate [per day]", title="Removal rate")
axes[1].legend(fontsize=9)
axes[2].scatter(m.vd_cms, m.tau, s=45, color="#2c5f8a")
axes[2].set(xscale="log", yscale="log", xlabel="deposition velocity [cm s⁻¹]", ylabel="lifetime [d]", title=f"Lifetime, r = {np.corrcoef(np.log(m.vd_cms), np.log(m.tau))[0, 1]:.2f} (log)")
axes[2].set_xticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
axes[2].set_yticks([.2, .5, 1], ["0.2", "0.5", "1"])
axes[2].minorticks_off()
save_fig(fig, "NB5_01_models.png")
display(m.round(2))

# %% [markdown]
# * Grey bars: range over the boxes. A model with a high $v_d$ has it nearly everywhere (CAM5-ATRAS varies most). So mainly **one number per model** has to be constrained, not a map.
# * IFS is the extreme: its particles reach 20 µm. Its sea salt is converted to dry mass here.
# * The wet rate differs by a factor of 4 between models, but without any link to $v_d$.
#
# ## 2. How well must the deposition velocity be known?
#
# **Simulated experiment (OSSE).** One AeroCom model plays the atmosphere. The others are what we know. We "measure" its $v_d$ with an error and estimate its lifetime.
# What is not measured is the mean of the other models. IFS and OsloCTM3 drop out because they have no rain field in the tables.

# %%
O = V["osse"]
e = np.exp(np.sqrt(O.groupby(["known", "err"]).ms.mean()))
fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
for k, c in (("v_d", "#c98b2b"), ("v_d and H", "#2c5f8a"), ("v_d, H and wet rate", "#1b9e77")):
    axes[0].plot(np.exp(e[k].index), e[k], "o-", color=c, label=k.replace("v_d", "$v_d$") + " known")
axes[0].axhline(e[("nothing", 0)], color="k", ls="--", label="nothing known")
axes[0].axhline(e[("rain and AE", 0)], color="0.5", ls=":", label="rain and AE (chain)")
axes[0].set(xlabel="error of the measured $v_d$, as a factor", ylabel="error of the lifetime, as a factor", title="Useful below a factor of 2", ylim=(.95, 2.1))
axes[0].legend(fontsize=9)
b = np.exp(np.sqrt(O.loc[O.err.isin([0, .3])].groupby(["region", "known", "err"]).ms.mean())).unstack([1, 2]).loc[BOXES]
pick = [("nothing", 0, "0.6", "nothing"), ("v_d", .3, "#c98b2b", "$v_d$ within 1.35×"), ("v_d and H", .3, "#2c5f8a", "$v_d$ within 1.35× and H")]
for i, (k, er, c, l) in enumerate(pick):
    axes[1].bar(np.arange(6) + (i - 1) * .27, b[(k, er)] - 1, .25, bottom=1, color=c, label=l)
axes[1].set_xticks(range(6), [TITLE[r] for r in BOXES], rotation=20, ha="right", fontsize=9)
axes[1].set(ylabel="error of the lifetime, as a factor", title="Per box")
axes[1].legend(fontsize=9)
save_fig(fig, "NB5_02_osse_accuracy.png")
display(e.unstack().round(2), V["coverage"].groupby("known")[["in68", "in90", "width68"]].mean().round(2))
print(O.model.nunique(), "AeroCom models as truth, one at a time")

# %% [markdown]
# * **$v_d$ alone, within a factor of 1.35, lowers the error from 1.74 to 1.42,** with H to 1.32. A perfect $v_d$ gives 1.34.
# * **Break-even is a factor of about 2.** A worse measurement adds more error than it removes.
# * After that the wet rate is the next limit.
# * The table shows how often the stated range holds the hidden lifetime. The target is 0.68 and 0.90.
#
# ## 3. Can something we already observe tell $v_d$?
#
# One value per model, with one model or one whole family left out. Error as a factor; the column `mean` is the error without any predictor.

# %%
P = V["predictors"]
fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
subs = ["all models", "without IFS", "without IFS and TM5"]
names = list(dict.fromkeys(P.predictor))
for i, (s, c) in enumerate(zip(subs, ("#9ecae1", "#4292c6", "#08519c"))):
    q = P.loc[P.models == s].set_index("predictor").reindex(names)
    ax.bar(np.arange(len(names)) + (i - 1) * .27, q["loo"] / q["mean"] - 1, .25, bottom=1, color=c, label=s)
ax.axhline(1, color="k", lw=1)
ax.set_xticks(range(len(names)), [f"{n}\n({k})" for n, k in zip(names, P.drop_duplicates("predictor").kind)], fontsize=9)
ax.set(ylabel="error with predictor / without", title="Below 1: the predictor helps")
ax.legend(fontsize=9)
save_fig(fig, "NB5_03_predictors.png")
display(P.round(2))

# %% [markdown]
# * **AE looks good only without IFS** (r = 0.82, error 2.0 → 1.5). Without the TM5 aerosol module, which three of the models share, nothing is left (1.53 against 1.55).
# * **The direction warns too.** A model with a higher $v_d$ has the *higher* AE. Fast deposition removes the large particles, so AE is a result of $v_d$, not a measure of it.
# * Surface concentration is in the definition of $v_d$, so its link is built in.
# * **Conclusion: $v_d$ has to come from particle size and physics, not from a correlation.**
#
# ## 4. Better: measured particle sizes
#
# $v_d$ depends on particle size and wind. ATom measured the size of sea salt every 60 s. Three published schemes turn size into $v_d$, with the particle swollen at the measured humidity.

# %%
Z = V["size"]
fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
for s, c in COL.items():
    axes[0].plot(Z.D, Z[s], color=c, lw=2, label=NAME[s])
axes[0].set(xscale="log", yscale="log", xlim=(.1, 25), ylim=(1e-3, 20), xlabel="dry diameter [µm]", ylabel="deposition velocity [cm s⁻¹]", title="Deposition velocity by size")
axes[0].legend(fontsize=9)
dl = np.gradient(np.log10(Z.D)); dl[52] = np.log10(1.122 / .975)
axes[1].plot(Z.D, Z.C0 / dl / Z.C0.sum(), color="k", lw=2, label="mass near the surface")
for s, c in COL.items():
    f = Z[s] * Z.C0
    axes[1].plot(Z.D, f / dl / f.sum(), color=c, lw=1.5, ls="--", label=f"dry deposition, {NAME[s].split(' (')[0]}")
axes[1].set(xscale="log", xlim=(.3, 25), xlabel="dry diameter [µm]", ylabel="share per log10(diameter)", title="Large particles carry the deposition")
axes[1].legend(fontsize=9)
save_fig(fig, "NB5_04_size.png")
t = V["atom"].pivot_table(index=["scheme", "tail"], columns="quantity", values=["value", "p05", "p95"]).round(2)
display(t, V["cuts"].pivot(index="cut", columns="scheme", values="vd").round(2), V["cuts"].groupby("cut")[["mass", "H"]].mean().round(2))

# %% [markdown]
# * **$v_d$ = 0.5 cm/s (Zhang, Emerson) to 0.9 cm/s (Slinn).** The flight days change it by only about 10 %; the scheme matters most.
# * **Half of the mass is below about 4 µm, but most of the deposition comes from above 5 µm.** There the aircraft inlet loses particles. `tail` multiplies the mass above 5 µm by
#   1, 2 or 4. With a factor of 4 $v_d$ is 0.8 to 1.3 cm/s.
# * **$v_d$ belongs to a size range.** Below 3 µm it is 0.05 to 0.15 cm/s, below 10 µm 0.4 to 0.7. Models that carry larger particles have a higher $v_d$ and emit more mass without changing the AOD much.
#   Part of the disagreement in section 1 is therefore a different definition of "sea salt".
#
# **Limits.** The scheme formulas were written down from memory and must be checked against the papers. All samples from 62 to 8°S are used, 25 flight days. The lowest flight level is about 150 m, where
# large particles are already fewer than at the surface.
#
# ## 5. What it does to lifetime and emission
#
# Dry rate from the ATom sizes and the wind of the box; wet rate from the models with their spread. Burden and its ATom extinction per gram stay the same, and both now refer to the same particles.

# %%
L = V["lifetime"]
L["row"] = [TITLE[r] + (" 2010" if o == "POLDER" else " 2024–25") for r, o in zip(L.region, L.obs)]
L = L.set_index("region").loc[BOXES].reset_index()
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), constrained_layout=True)
x = np.arange(len(L))
for ax, q, u in ((axes[0], "tau", "lifetime [d]"), (axes[1], "E", "emission [mg m⁻² d⁻¹]")):
    ax.bar(x - .2, L[q + "_chain"], .38, color="0.7", label="rain and AE (chain)")
    ax.bar(x + .2, L[q], .38, color="#1b9e77", label="ATom sizes")
    ax.errorbar(x + .2, L[q], yerr=[L[q] - L[q + "_lo"], L[q + "_hi"] - L[q]], fmt="none", color="k", lw=1.2, capsize=3)
    ax.set_xticks(x, L.row, rotation=40, ha="right", fontsize=8)
    ax.set(ylabel=u)
axes[1].plot(x, L.E_model, "D", color="#2c5f8a", ms=6, label="AeroCom median")
axes[0].legend(fontsize=9), axes[1].legend(fontsize=9)
axes[0].set_title("Lifetime about twice as long"), axes[1].set_title("Emission about half")
save_fig(fig, "NB5_05_lifetime_emission.png")
display(L[["row", "B", "k_dry", "k_wet", "wet_share", "tau_chain", "tau", "tau_lo", "tau_hi", "E_chain", "E", "E_lo", "E_hi", "E_model"]].round(2))

# %%
G = V["gap"]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True, constrained_layout=True)
sets = {"AeroCom": ("AeroCom", "#2c5f8a"), "pd2010": ("ECHAM 2010", "#e6ab02"), "pd2024": ("ECHAM 2024–25", "#d95f02"), "icon2025": ("ICON 2024–25", "#7570b3")}
for ax, c, tt in zip(axes, ("B_ratio", "E_chain", "E_size"), ("Burden", "Emission, lifetime from rain and AE", "Emission, lifetime from ATom sizes")):
    for i, (s, (n, col)) in enumerate(sets.items()):
        g = G.loc[G.ppe_id == s].set_index("region").loc[BOXES]
        ax.bar(np.arange(6) + (i - 1.5) * .2, g[c] - 1, .19, bottom=1, color=col, label=n)
    ax.axhline(1, color="k", lw=1)
    ax.set_yscale("log")
    ax.set_yticks([.05, .1, .2, .5, 1, 2], ["1/20", "1/10", "1/5", "1/2", "1", "2"])
    ax.set_xticks(range(6), [TITLE[r] for r in BOXES], rotation=25, ha="right", fontsize=8)
    ax.set_title(tt)
axes[0].set_ylabel("model median / constrained")
axes[2].legend(fontsize=9, loc="lower right")
save_fig(fig, "NB5_06_gap.png")
display(G.pivot(index="region", columns="ppe_id", values=["E_chain", "E_size", "tau_ratio_size"]).loc[BOXES].round(2))

# %% [markdown]
# * **Lifetime 0.6 to 0.7 days in the windy boxes** (range 0.4 to 0.9) and 0.7 to 1.1 elsewhere, against 0.3 to 0.55 before. Wet removal takes 60 % in the windy boxes.
# * **The emission target halves.** The AeroCom median then emits 1.3 to 2.3 times too much in the windy boxes. Part of this is mass in particles larger than ATom measured, so it is not simply an error.
# * **The ensembles still emit 3 to 7 times too little in the windy boxes,** because their burden is 3 to 8 times too low. Their lifetime is then about right (0.7 to 1.3 times).
# * The story becomes simpler: the ensemble error is in the source, not in the lifetime.
#
# **What this does not show.** The wet rate is still a model value. Its spread and the scheme make the range. No measured deposition flux has been used, so the result is an estimate from sizes, not a check of the schemes.
#
# ## 6. Better ways to constrain $v_d$
#
# | Way | What it needs | What it gives | Judgement |
# |---|---|---|---|
# | **Measured size and deposition physics** (this notebook) | ATom sizes, wind, a scheme | $v_d$ within about 1.5 | Use now. First check the formulas and the inlet loss |
# | **Same size range in all models** | Emission, burden and deposition below 10 µm dry, from each model | Removes the differences that are only definition | Cheapest real gain; ask the modelling groups |
# | **Response time of the AOD to wind** | Daily satellite AOD, 6-hourly wind, some model output per day | Total lifetime, without emission strength | Best independent test. ICON rerun with daily output; nothing sub-daily is on disk |
# | **Surface concentration and wet deposition at islands** | Ocean station records | Wet flux directly, dry flux as remainder | Good for the wet rate, the next limit |
# | **Flux towers and ship gradients** | Published eddy-covariance fluxes over sea | $v_d$ by size, mostly below 1 µm | Tests the scheme, but not the sizes that carry the mass |
# | **Perturb dry deposition in the next ensemble** | One extra parameter | Shows which observation reacts to $v_d$ | Do it with the ICON rerun |
#
# **Recommendation.** Fix the size range first, use the ATom estimate as the lifetime constraint, and test it with the response time in the ICON rerun.
