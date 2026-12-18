# %% [markdown]
# # Sea salt and sulfate together: emission constraint, error split with wind, and source functions
#
# 2026-12-17. Follows `AOD_SS_ERROR.ipynb`, which constrains sea salt alone.
#
# **Question.** AE cannot tell sulfate from other fine aerosol. Is the sum of sea salt and
# sulfate a better target than sea salt alone, and what does it say about **emission**, the quantity that is easiest to change in a model?
#
# **Answer in short**
#
# 1. The sum is slightly better: error 10 % smaller for AOD, 7 % for burden, 6 % for emission. The reason is that its share of the AOD is similar in most
#    models, not that AE predicts it. Lifetime limits the emission in both cases.
# 2. Both give nearly the same emission, because sulfate is only 1-3 % of the mass flux. The ensembles emit 6-17 times too little in the windy boxes.
# 3. Wind explains 8-15 % of the emission, the source function the rest.
# 4. Published source functions with CCMP wind and SST: Grythe et al. (2014) is inside the B/τ range in 12 of 12 cases, the ECHAM-HAM default in none.
# 5. The lifetime error is one factor per model (1.8), nearly the same in all boxes. No observable predicts it for sea salt; the deposition velocity would.
#
# $$AOD = \underbrace{E_{SS}\,\tau_{SS}\,MEC_{SS}}_{\text{sea salt}} + \underbrace{B_{SO4}\,MEC_{SO4}}_{\text{sulfate}} + AOD_{rest}, \qquad E = \frac{f(AE)\cdot AOD}{MEC\cdot\tau}$$
#
# **Code.** All functions come from `py/`; this notebook defines none. Figures are saved as `figure/seasalt_constraint/NB4_*.png`.
# Build with `python notebooks/py_to_ipynb.py notebooks/AOD_SS_SO4_ERROR.py --execute --image-width 1800`.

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

import ae_pair as ap                     # wavelength pair of AE
import figure_book as fb                 # species-book figures: density over scatter, planes, correlation screen
import joint_constraint as jc            # notebook-style stacked columns and colours
import ppe_plots as pp
import seasalt_constraint_run as sc      # the chain: train / apply / leave-one-out
import seasalt_sensitivity as ss         # monthly tables, observations, seasons
import seasalt_page_joint as pj          # names and groups of the parts, names of the source functions
import seasalt_so4_joint as sj           # sea salt and sulfate together, wind in the split, profile test
import seasalt_source_functions as sf    # published source functions with CCMP wind and ERA5 SST

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 100)
if IN_IPYTHON:
    get_ipython().run_line_magic("matplotlib", "inline")   # the modules above select the Agg backend

RERUN = False                            # True: recompute the stored tables joint4_*.csv and sf_*.csv (about 3 minutes, 1 CPU)
OUT = ap.OUT                             # figure/seasalt_constraint
save_fig = pp.FigureSaver(OUT, dpi=200)

BOXES = list(sc.REGIONS)
WINDY = list(ss.WINDY)                   # strongest wind, most sea salt
OTHER = [r for r in BOXES if r not in WINDY]
GROUPS = {"windy": WINDY, "other": OTHER}
SETS = list(fb.SOURCES)                  # pd2024, icon2025, pd2010, AeroCom
NAME = {p: pp.SHORT_LABEL.get(p, "AeroCom") for p in SETS}
NB = jc.NB                               # notebook colours: E green, tau pink, MEC orange, cross yellow
WIND, SULF, REST = "#3182bd", "#007a68", "#b4b4b4"   # wind, sulfate, other aerosol
OBSC = "#8e24aa"                            # observed or constrained
PCOL = dict(zip(pj.PARTS, (WIND, NB["E"], NB["tau"], NB["X"], SULF, REST)))
COL = {p: ("0.35" if p == "AeroCom" else fb._style(p)["color"]) for p in SETS}
ORDER = ["AeroCom", "pd2010", "pd2024", "icon2025"]
TITLE = {r: fb.region_title(r).split("(")[0].strip() for r in BOXES}
print("boxes:", BOXES, "\nfigures:", OUT.relative_to(project_root))

# %%
if RERUN:
    sj.main()
    sf.main()
T4 = {n: pd.read_csv(OUT / f"joint4_{n}.csv") for n in ("loo", "loo_summary", "profile", "profile_obs", "robust", "sst")}
SF = {n: pd.read_csv(OUT / f"sf_{n}.csv") for n in ("boxes", "inside", "global")}
S = sj.table()                                                          # season means; IFS as dry mass, HAM water shared by κ × volume
S["AE_440_550"] = S.AE
D = S.loc[S.region.isin(BOXES)].copy()
NUMBERS = pp.model_numbers(D.loc[D.ppe_id == "AeroCom", "model"])
print(D.groupby("ppe_id").model.nunique().to_dict())

# %% [markdown]
# ## 1. The relation: AE against the share of sea salt, sulfate and their sum
#
# Clouds are ensemble members (density over scatter), numbered diamonds are AeroCom models. Vertical lines: satellite AE, solid raw, dotted corrected.

# %%
P = sj.applied(S)                                                       # constrained values, satellites corrected
O1, _ = ss.obs_monthly()
O1 = O1.loc[[ss.in_season(r, m) for r, m in zip(O1.region, O1.month)]]
O = O1.groupby(["region", "obs"])[["AE_raw", "AEc"]].mean()
UNC = pd.read_parquet(fb.OBS_REGIONAL).set_index(["region", "ppe_id", "variable"]).obs_unc   # stated uncertainty
OBS = pd.DataFrame([dict(region=r, ppe_id=p, obs=s, variable="AE_440_550", raw_mean=O.AE_raw[(r, s)], homogenized=O.AEc[(r, s)], obs_unc=UNC.get((r, p, "AE_440_550"), np.nan))
                    for p, s in fb.PAIR.items() for r in BOXES])
fb.LABELS.update({"f_sum": "share (AOD$_{SS}$ + AOD$_{SO4}$) / AOD", "f_SO4": "share AOD$_{SO4}$ / AOD", "AE_440_550": "AE 440–550 nm"})
records = []
for y, nm in (("f_sum", "sea salt + sulfate"), ("f_SO4", "sulfate")):
    for tag, boxes in GROUPS.items():
        f = fb.density_figure(D, OBS, boxes, "AE_440_550", y, OUT / f"NB4_01_{y}_vs_AE_{tag}.png", f"Share of {nm} in AOD vs AE 440–550 nm", "AE 440–550 nm", NUMBERS, records, f"NB4 {y} {tag}")
        display(Image(str(f)))

# %% [markdown]
# **Reading it.** Across AeroCom, AE does **not** predict the sum in the windy boxes (r -0.25 to -0.41, not significant). The share is simply high and similar in most models.
# Two ensembles even show no link at all there, because sea salt and sulfate make up 95-99 % of their AOD. So the sum uses less information from the satellite than sea salt alone.
# AE does not predict sulfate well either.
# The share of sea salt alone against AE is in `AOD_SS_ERROR.ipynb`, section 4.2.

# %% [markdown]
# ## 2. Is the sum the better target?
#
# One AeroCom model is left out and plays the truth. The chain is trained on the others and has to find its AOD, burden and emission.
# The number is the root-mean-square error as a factor (1 = perfect).

# %%
L = T4["loo_summary"].set_index(["boxes", "route"])
ROUTES = {"sea salt alone": NB["X"], "sum as one aerosol": SULF, "sum minus sulfate": "#9ad0c2", "no observation (median model)": "0.7"}
fig, axes = plt.subplots(1, 2, figsize=(17, 5), sharey=True, constrained_layout=True)
for ax, w in zip(axes, ("windy", "other")):
    for k, (r, c) in enumerate(ROUTES.items()):
        v = L.loc[(w, r), ["AOD", "B", "E"]].astype(float)
        b = ax.bar(np.arange(3) + .2 * (k - 1.5), v - 1, .19, bottom=1, color=c, label=r)
        ax.bar_label(b, [f"{x:.2f}" for x in v], fontsize=9, padding=2)
    ax.set_xticks(range(3), ["AOD of the target", "burden", "emission"])
    ax.set(title=f"{w} boxes", ylabel="error factor", ylim=(1, 2.6))
axes[0].legend(fontsize=9, loc="upper left")
fig.suptitle("Leave-one-model-out, 17 AeroCom models: sea salt alone against sea salt + sulfate", fontsize=12)
save_fig(fig, "NB4_02_sum_vs_alone.png")
display(T4["robust"].loc[T4["robust"].check.str.startswith("error factor of the sum")].round(2))

# %% [markdown]
# * **The sum is better at every step.** All six boxes together: AOD 0.90 of the error (95 % range 0.86-0.95), burden 0.93 (0.91-0.96), emission 0.94 (0.90-0.98).
# * **The gain is small for emission.** Lifetime alone has an error of a factor of 1.8, and it is the same for both.
# * **Subtracting sulfate afterwards gives the gain away.** So the sum has to be compared with the sum.
# * **The median model is closer for emission (1.84 against 2.02).** This only holds when the truth looks like AeroCom. The ensembles do not.

# %% [markdown]
# ## 3. The emission the models should reach
#
# Purple: constrained emission from sea salt alone, with its 16-84 % range. Green diamonds: from the sum. The sum uses the MEC of ATom for sea salt and the
# AeroCom MEC for sulfate, mixed with the sulfate mass share that ATom measured (13 %).

# %%
C = pd.read_csv(OUT / "ss_final_chain.csv").query("obs_aod == @sj.KEY").set_index(["region", "set"])
fig, ax = plt.subplots(figsize=(17, 6), constrained_layout=True)
for k, r in enumerate(WINDY + OTHER):
    for s, dx, p in (("POLDER", -.34, "AeroCom"), ("SPEXone", -.2, "pd2024")):
        q = P.loc[(P.region == r) & (P.obs == s)].iloc[0]
        ax.plot([k + dx] * 2, [C.E_lo[(r, p)], C.E_hi[(r, p)]], color=OBSC, lw=3, alpha=.35)
        ax.plot(k + dx, q.E_SS, "o", color=OBSC, mfc=OBSC if s == "POLDER" else "w", ms=9, mew=2, label=f"{s}, sea salt alone (16-84 %)" if not k else None)
        ax.plot(k + dx + .05, q.E_sum, "D", color=SULF, mfc=SULF if s == "POLDER" else "w", ms=8, mew=2, label=f"{s}, sea salt + sulfate" if not k else None)
    for j, p in enumerate(ORDER):
        d = D.loc[(D.region == r) & (D.ppe_id == p), "E_SS"].dropna()
        x = k + .02 + .1 * j
        ax.plot([x] * 2, d.quantile([.16, .84]), color=COL[p], lw=6, alpha=.4)
        ax.plot(x, d.median(), "s", color=COL[p], ms=8, label=f"{NAME[p]}, median and 16-84 %" if not k else None)
ax.set_xticks(range(6), [TITLE[r] for r in WINDY + OTHER], fontsize=10)
ax.axvline(2.6, color="0.6", lw=1, ls=":")
ax.set(yscale="log", ylabel="emission [mg m⁻² d⁻¹]", title="Constrained and modelled sea-salt emission (windy boxes left of the dotted line)")
ax.set_yticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
ax.legend(ncols=2, fontsize=9, loc="lower right")
save_fig(fig, "NB4_03_emission_target.png")
t = P.set_index(["region", "obs"])[["f_SS", "f_sum", "B_SS", "B_sum", "tau_SS", "tau_sum", "E_SS", "E_sum"]]
t["E_sum / E_SS"] = t.E_sum / t.E_SS
display(t.round(2))
print("emission has to rise by this factor (sea salt alone)")
display((C.E / C.Em).unstack().reindex(WINDY + OTHER)[ORDER].rename(columns=NAME).round(1))

# %% [markdown]
# The two estimates agree within 15 % in 9 of 12 cases. The sum gives 1.3 to 1.5 times more for SPEXone in the Indian and far-south Pacific boxes, where AE is at the edge of the
# AeroCom range. The range is a factor of about 2 each way, because of the lifetime.

# %% [markdown]
# ## 4. Error split with the wind apart
#
# **4.1 Logarithms.** Emission error = wind + source function, so nothing is left over:
#
# $$\ln\frac{E_m}{E_c} = \underbrace{\ln\frac{\langle U^{3.41}\rangle_{ERA5,\,2°}}{\langle U^{3.41}\rangle_{CCMP}}}_{\text{wind}} + \underbrace{\text{remainder}}_{\text{source function}}$$
#
# ERA5 nudges the ensembles. It is also used for AeroCom, whose own winds are not in the files. The columns are means over the members.

# %%
A, G, _ = sj.split(S, P)
print("largest difference between the sum of the parts and the AOD error:", f"{A.closure.abs().max():.1e}")
G["ln_source"] = G.ln_level + G.ln_pattern
LN = {"wind": "wind", "ln_source": "source function", "dtau": "lifetime", "dMEC": "extinction per gram"}
fig, axes = plt.subplots(1, 4, figsize=(19, 5.5), sharey=True, constrained_layout=True)
for ax, p in zip(axes, ORDER):
    g = G.loc[G.ppe_id == p].set_index("region").reindex(WINDY + OTHER)[list(LN)].rename(columns=LN)
    g.plot.bar(stacked=True, ax=ax, color=[PCOL[c] for c in g], width=.8, edgecolor="white", legend=p == ORDER[0])
    ax.plot(range(6), g.sum(axis=1), "ko", ms=7)
    ax.axhline(0, color="k", lw=1)
    ax.set(title=f"{NAME[p]} vs {fb.PAIR[p]}", xlabel="", ylabel="mean ln(model / constrained)")
fig.suptitle("Error of sea-salt AOD, emission split into wind and source function (dot: sum)", fontsize=12)
save_fig(fig, "NB4_04_error_split_ln_wind.png")
w_ = G.assign(group=np.where(G.region.isin(WINDY), "windy", "other")).groupby(["group", "ppe_id"])[["wind", "ln_source", "dE"]].mean()
w_["wind, % of emission"] = 100 * (np.exp(w_.wind) - 1)
display(w_.rename(index=NAME).round(2))

# %% [markdown]
# **4.2 In units of AOD, with sulfate.** Same columns, weighted with the logarithmic mean of modelled and observed AOD. Parts above zero add AOD, parts below remove it.

# %%
g2 = G.assign(**{k: G[["a_" + c for c in v]].sum(axis=1) for k, v in pj.PARTS.items()})
fig, axes = plt.subplots(1, 4, figsize=(19, 5.5), sharey=True, constrained_layout=True)
for ax, p in zip(axes, ORDER):
    g = g2.loc[g2.ppe_id == p].set_index("region").reindex(WINDY + OTHER)[list(pj.PARTS)]
    g.plot.bar(stacked=True, ax=ax, color=list(PCOL.values()), width=.8, edgecolor="white", legend=p == ORDER[0])
    ax.plot(range(6), g.sum(axis=1), "ko", ms=7)
    ax.axhline(0, color="k", lw=1)
    ax.set(title=f"{NAME[p]} vs {fb.PAIR[p]}", xlabel="", ylabel="AOD error, model minus observed")
fig.suptitle("Error of total AOD, part by part (dot: total AOD error; AeroCom without GISS-OMA)", fontsize=12)
save_fig(fig, "NB4_05_error_split_aod.png")
g2["group"] = np.where(g2.region.isin(WINDY), "windy", "other")
display(g2.groupby(["group", "ppe_id"])[[*pj.PARTS, "dAOD"]].mean().rename(index=NAME).round(3))

# %% [markdown]
# * **Windy boxes.** +0.08 to +0.12 from too much extinction per gram hides -0.08 to -0.10 from the source function. Wind costs less than 0.01.
# * **Other boxes.** Lifetime is the largest part for ECHAM (+0.12 to +0.13).
# * **Sulfate** adds at most 0.02. Its reference uses AeroCom MEC and lifetime, so it is less certain than the sea-salt parts.
#
# **4.3 Level or pattern?** The source-function error of every member is its mean over the six boxes (level) plus the deviation in each box (pattern).
# The pattern is plotted against sea-surface temperature.

# %%
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), constrained_layout=True, width_ratios=(1, 1.6))
lev = [A.loc[(A.ppe_id == p) & (A.region == BOXES[0]), "ln_level"].dropna() for p in ORDER]
v = axes[0].violinplot(lev, showmedians=True, widths=.8)
for b, p in zip(v["bodies"], ORDER):
    b.set(facecolor=COL[p], alpha=.6)
axes[0].axhline(0, color="k", lw=1)
axes[0].set_xticks(range(1, 5), [NAME[p] for p in ORDER], fontsize=9)
axes[0].set(title="level: mean of six boxes", ylabel="ln(source function, model / constrained)")
for p in ORDER:
    q = A.loc[A.ppe_id == p].groupby("region").agg(sst=("sst", "mean"), m=("ln_pattern", "median"), lo=("ln_pattern", lambda v: v.quantile(.16)), hi=("ln_pattern", lambda v: v.quantile(.84))).sort_values("sst")
    axes[1].fill_between(q.sst, q.lo, q.hi, color=COL[p], alpha=.2)
    axes[1].plot(q.sst, q.m, "o-", color=COL[p], label=NAME[p])
axes[1].axhline(0, color="k", lw=1)
axes[1].set(title="pattern: deviation in each box, median and 16-84 %", xlabel="sea-surface temperature [°C]", ylabel="ln")
axes[1].legend()
save_fig(fig, "NB4_06_source_level_pattern.png")
display(T4["sst"].groupby("ppe_id")[["r_sst", "slope_per10C", "level"]].median().reindex(ORDER).rename(index=NAME).round(2))

# %% [markdown]
# The ensembles emit 4 to 5 times too little on average (ln -1.4 to -1.6). On top of that the error grows towards cold water (r 0.95-0.97 with temperature over six boxes).
# AeroCom has neither. Six boxes are few, and temperature, latitude and season change together, so this is a strong hint and not a proof.

# %% [markdown]
# ## 5. Independent check: published source functions with CCMP wind and SST
#
# Emission is calculated from observed wind and temperature only (`seasalt_source_functions.py`) and compared with the B/τ range of each box. No AOD and no model enters.
# Wind: full distribution of the 6-hourly CCMP wind in each 1° cell. SST: ERA5. Dry diameter up to 10 µm.

# %%
B = SF["boxes"].query("cut == 10")
inside = SF["inside"].query("cut == 10").set_index("function")
fo = list(pj.FUN)
cf = dict(zip(fo, plt.cm.tab20(np.linspace(0, 1, 20))[[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3]]))
fig, axes = plt.subplots(2, 3, figsize=(19, 12), sharey=True, constrained_layout=True)
for ax, r in zip(axes.flat, WINDY + OTHER):
    for j, s in enumerate(("POLDER", "SPEXone")):
        q = B.loc[(B.region == r) & (B.obs == s)].set_index("function").loc[fo]
        ax.axvspan(q.E_lo.iloc[0], q.E_hi.iloc[0], facecolor=OBSC if j == 0 else "none", edgecolor=OBSC, alpha=.13 if j == 0 else .8, ls="--" if j else "-", lw=1.8 * j, zorder=0, label=f"B/τ from {s}, 16-84 %")
        ax.scatter(q.E, np.arange(12) + (-.17 if j == 0 else .17), marker="o" if s == "POLDER" else "D", s=60, c=[cf[f] for f in fo], edgecolor=np.where(q.in68, "k", "none"), linewidth=1.5, label=s)
    for p in ORDER:
        ax.axvline(C.Em[(r, p)], color=COL[p], ls=":", lw=2, label=f"{NAME[p]}, median")
    ax.set(title=TITLE[r], xscale="log", xlabel="emission [mg m⁻² d⁻¹]")
    ax.set_yticks(range(12), [pj.FUN[f][0] for f in fo], fontsize=9)
axes[0, 0].invert_yaxis()
fig.legend(*axes[0, 0].get_legend_handles_labels(), ncols=8, fontsize=9, loc="outside lower center")
fig.suptitle("Source functions with CCMP wind and SST. Black edge: inside the range of its own satellite", fontsize=12)
save_fig(fig, "NB4_07_source_functions_boxes.png")
t = inside.loc[fo, ["in68", "in90", "bias_windy", "bias_other", "scatter", "rms"]].rename(index={k: v[0] for k, v in pj.FUN.items()})
display(t.round(2))

# %% [markdown]
# * **Grythe et al. 2014 is inside in all 12 cases** (mean ratio 0.98). It was fitted to surface concentrations, so it did not see our AOD.
# * **Inside in 8 to 10 cases:** Smith & Harrison, Andreas, Gong, Gong × Jaeglé, Sofiev at 25 °C. They are 27-42 % low on average.
# * **Never inside:** Long × Sofiev, the ECHAM-HAM default (5 % of the constrained emission in the windy boxes, 11 % elsewhere).
# * **Temperature.** The dependence of Jaeglé lowers the scatter between boxes (1.47 → 1.27), that of Sofiev raises it (1.92).
#
# **How far to trust it.** The range is wide (a factor of 2 each way). It also uses AeroCom lifetimes, and some of those models use the same source functions. And the ranking depends on the size limit:

# %%
I = SF["inside"].pivot(index="function", columns="cut", values=["in68", "bias"]).loc[fo].rename(index={k: v[0] for k, v in pj.FUN.items()})
fig, axes = plt.subplots(1, 2, figsize=(17, 6), constrained_layout=True)
for ax, (c, ttl, cm, rng) in zip(axes, (("in68", "cases inside the 16-84 % range (of 12)", "Greens", (0, 12)), ("bias", "mean ratio to the constrained emission", "RdBu_r", (-1.5, 1.5)))):
    z = I[c].to_numpy()
    ax.imshow(np.log(z) if c == "bias" else z, cmap=cm, vmin=rng[0], vmax=rng[1], aspect="auto")
    for (a, b), x in np.ndenumerate(z):
        ax.text(b, a, f"{x:.2f}" if c == "bias" else f"{x:.0f}", ha="center", va="center", color="w" if (c == "in68" and x > 8) or (c == "bias" and abs(np.log(x)) > 1.1) else "k")
    ax.set_xticks(range(3), [f"≤ {k:.0f} µm" for k in I[c].columns])
    ax.set_yticks(range(12), I.index)
    ax.set_title(ttl)
fig.suptitle("Sensitivity to the largest dry diameter", fontsize=12)
save_fig(fig, "NB4_08_source_functions_size.png")
display(SF["global"].set_index("function").loc[fo].round(2).rename(index={k: v[0] for k, v in pj.FUN.items()}))

# %% [markdown]
# **Two open points.** (1) Our global totals are 61-81 % of the published ones for most functions, 41 % for Andreas and 35 % for Salter. Not fully explained. If the published totals are right,
# all ratios rise by about 1.5; then Gong, Sofiev and Smith & Harrison are closest and Grythe is 1.5 times too high.
# (2) The third mode of Smith & Harrison and Grythe is printed with an amplitude of 6.8. With it the global totals are 4-5 times too high, so 6.8e-3 is used here. This looks like a misprint but was not checked in the original paper.

# %% [markdown]
# ## 6. What to change in the model
#
# Each ensemble keeps its present emission, multiplied by the ratio of a new source function to the ECHAM-HAM default (both with CCMP wind and SST). 1 is the constrained emission.

# %%
W = sj.swap()
W["group"] = np.where(W.region.isin(WINDY), "windy", "other")
f_ = ["L11T", "S93", "Sa15", "M86", "G03T", "G03", "A98", "SH98", "G14"]
z = np.exp(np.log(W.set_index(["group", "set", "function"]).after).groupby(level=[0, 1, 2]).mean()).unstack()[f_]
z["L11T"] = np.exp(np.log(W.set_index(["group", "set"]).before).groupby(level=[0, 1]).mean())
fig, axes = plt.subplots(1, 2, figsize=(17, 5), sharey=True, constrained_layout=True)
for ax, g in zip(axes, ("windy", "other")):
    for k, p in enumerate(ORDER[1:]):
        ax.bar(np.arange(len(f_)) + .27 * (k - 1), np.log(z.loc[(g, p)]), .25, color=COL[p], label=NAME[p])
    ax.axhline(0, color="k", lw=1.5)
    ax.axhspan(-np.log(2), np.log(2), color=OBSC, alpha=.1)
    ax.set_xticks(range(len(f_)), ["present"] + [pj.FUN[f][0] for f in f_[1:]], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(np.log([.1, .2, .5, 1, 2, 4]), ["0.1", "0.2", "0.5", "1", "2", "4"])
    ax.set(title=f"{g} boxes", ylabel="emission, model / constrained")
axes[0].legend(fontsize=9)
fig.suptitle("Emission of the ensembles after a change of source function, nothing else tuned (shaded: factor 2)", fontsize=12)
save_fig(fig, "NB4_09_scheme_swap.png")
display(z.rename(columns={k: v[0] for k, v in pj.FUN.items()}).round(2))

# %% [markdown]
# * **Without tuning,** Salter or Smith 1993 come closest to 1. Grythe would overshoot by 2-4 times.
# * **Why this differs from section 5:** the ensembles emit 2-3 times more than our calculation of the default scheme, so every replacement starts too high. Only ECHAM 2024-25 is confirmed to use this scheme.
# * **Advice:** choose the function by its dependence on wind and temperature (Gong × Jaeglé or Grythe), then set its global scale with the constrained burden.

# %% [markdown]
# ## 7. Can the layer depth constrain the lifetime?
#
# Layer depth H = burden / surface concentration. Salt that is mixed higher could stay longer. Vertical lines: H measured by ATom (62-8°S) with its 95 % range.

# %%
Ho = T4["profile_obs"].set_index("quantity")
a = D.loc[D.ppe_id == "AeroCom"]
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), constrained_layout=True)
for ax, (x, y, hx, ttl, yl) in zip(axes, (("H_SS", "tau", "H_SS", "sea salt: no relation", "sea-salt lifetime [d]"), ("H_SS", "tau_sum", "H_SS", "sum: no relation", "lifetime of sea salt + sulfate [d]"), ("H_SO4", "tau_SO4", "H_SO4", "sulfate: relation (partly built in)", "sulfate lifetime [d]"))):
    for r, m in zip(WINDY + OTHER, "osD^v<"):
        q = a.loc[a.region == r, [x, y]].dropna()
        ax.scatter(q[x], q[y], marker=m, s=45, color="#8e44ad" if r in WINDY else "#e08a00", alpha=.75, label=TITLE[r])
    ax.axvspan(Ho.lo[hx], Ho.hi[hx], color="0.8", zorder=0)
    ax.axvline(Ho.value[hx], color="k", ls="--", lw=1.2)
    rr = np.mean([g_["ln_" + x].corr(np.log(g_[y])) for _, g_ in a.dropna(subset=[x, y]).groupby("region")])
    ax.set(xscale="log", yscale="log", xlabel=f"layer depth of {'sulfate' if 'SO4' in x else 'sea salt'} [m]", ylabel=yl, title=f"{ttl}, mean r = {rr:.2f}")
axes[0].legend(fontsize=8)
fig.suptitle("AeroCom: lifetime against layer depth (dashed: ATom)", fontsize=12)
save_fig(fig, "NB4_10_profile_lifetime.png")
q = T4["profile"].set_index(["target", "predictor"])[["r", "models", "err_mean", "err", "gain"]]
display(q.loc[[(t, p) for t in ("sea-salt lifetime", "lifetime of the sum", "sulfate lifetime", "MEC of sea salt", "sulfate share of AOD") for p in ("depth of sea salt", "depth of sulfate", "depth ratio", "share above 2 km")]].round(2))
display(T4["robust"].loc[~T4["robust"].check.str.startswith("error factor of the sum")].round(2))

# %% [markdown]
# `err_mean`: error of the plain mean of the other models; `err`: with the predictor (ln units for lifetime and MEC, absolute for shares); `gain`: part of the error that disappears.
#
# * **NaCl lifetime: no.** No profile measure beats the mean. The same holds for NaCl + SO4, because the sum is mostly salt.
# * **SO4 lifetime: yes, with care.** Error 0.75 → 0.47. Depth and lifetime both contain the sulfate burden, so part of it is built in.
# * **MEC: not robust.** r = 0.76 falls to 0.43 without the IFS models, and the relation then predicts worse than the mean.
# * **Use as a test of mixing.** ATom: 1.2 km for sea salt, 3.1 km for sulfate. Models: 0.9-1.6 km and 3.5-7.6 km.
# * **Limit.** This test uses column and surface values. Section 8 repeats it with the 3-D fields of sea salt and sulfate.

# %% [markdown]
# ## 8. What constrains the lifetime?
#
# Each model with its **own** rain, cloud, humidity and 3-D sea salt and sulfate (met.no, 2010). Error: one model left out, predicted from the others.
#
# **Result.** The lifetime error is almost one number per model, the same factor in all six boxes. No observable predicts that number for sea salt. Observables do follow how the lifetime
# changes from box to box.

# %%
LF = {n: pd.read_csv(OUT / f"life_{n}.csv") for n in ("table", "screen", "robust", "perm", "pattern", "physical", "level", "one_box", "same10", "echam", "echam_points", "coverage", "obs", "anomalies", "profiles", "so4_atom")}
t = LF["table"]
fig, axes = plt.subplots(1, 2, figsize=(18, 6), width_ratios=[1.5, 1], constrained_layout=True)
ax = axes[0]
W = t.pivot(index="model", columns="region", values="tau")[WINDY + OTHER].dropna()
cm = plt.cm.viridis(np.linspace(0, .95, len(W)))
for c, (m, v) in zip(cm, W.loc[W.mean(axis=1).sort_values().index].iterrows()):
    ax.plot(range(6), v, "-o", color=c, lw=1.6, ms=5, alpha=.85)
ax.plot(range(6), np.exp(np.log(W).mean()), color="k", lw=3, label="mean of the models")
ax.set(yscale="log", ylabel="sea-salt lifetime [d]", title=f"{len(W)} AeroCom models: the lines are nearly parallel")
ax.set_xticks(range(6), [TITLE[r] for r in WINDY + OTHER], rotation=18, ha="right")
ax.set_yticks([.1, .2, .5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
ax.legend()
ax = axes[1]
q = LF["level"].set_index("quantity").loc[["sea-salt lifetime", "sulfate lifetime", "emission of sea salt", "burden of sea salt", "MEC", "dry rate", "wet rate", "deposition velocity"]]
y = np.arange(len(q))[::-1]
ax.barh(y + .19, q.factor_level - 1, .36, left=1, color=NB["tau"], label="level of the model (same in all boxes)")
ax.barh(y - .19, q.factor_pattern - 1, .36, left=1, color="0.65", label="pattern (box by box)")
ax.set_yticks(y, [f"{k} ({n})" for k, n in zip(q.index, q.models)])
ax.set(xlabel="spread between models, factor (1 standard deviation)", title="Level or pattern?", xlim=(1, None))
ax.legend(fontsize=9)
save_fig(fig, "NB4_11_lifetime_level.png")
display(q.round(2))

# %% [markdown]
# * **90 % of the variance of the sea-salt lifetime is the level** (factor 1.8). The pattern adds a factor of 1.2.
# * **The same holds for the emission:** factor 1.9 for the level, 1.3 for the pattern. So one correction factor per model removes most of the error.
# * The deposition velocity (dry flux / surface concentration) differs most: 0.6 to 4 cm s⁻¹, and 13 cm s⁻¹ in the two IFS forecast versions, which carry particles up to 20 µm.

# %%
fig, axes = plt.subplots(1, 2, figsize=(17, 5), width_ratios=[1.6, 1], constrained_layout=True)
p = LF["physical"].set_index("known").loc[["none", "H", "H and rain", "wet rate", "H and wet rate", "deposition velocity", "H and deposition velocity", "deposition velocity and wet rate"]]
lab = ["nothing", "H", "H + rain", "wet rate", "H + wet rate", "deposition velocity", "H + dep. velocity", "dep. velocity + wet rate"]
axes[0].bar(range(len(p)), p.err - 1, bottom=1, color=["0.6", "#9ecae1", "#9ecae1", "#9ecae1", "#9ecae1", NB["tau"], NB["tau"], NB["tau"]])
for i, v in enumerate(p.err):
    axes[0].text(i, v + .01, f"{v:.2f}×", ha="center", fontsize=10)
axes[0].set_xticks(range(len(p)), lab, rotation=20, ha="right")
axes[0].set(ylabel="error of the lifetime, factor", ylim=(1, 1.9), title=f"1/τ = v_d/H + k_wet: which term must be known? ({p.models.iloc[0]} models)")
o = LF["one_box"].query("quantity == 'sea-salt lifetime' and known != 'mean'").set_index("known").loc[WINDY + OTHER]
axes[1].bar(np.arange(6) - .2, o.err_unknown - 1, .38, bottom=1, color="0.6", label="not known anywhere")
axes[1].bar(np.arange(6) + .2, o.err_known - 1, .38, bottom=1, color=NB["tau"], label="known in this box only")
axes[1].set_xticks(range(6), [TITLE[r] for r in WINDY + OTHER], rotation=20, ha="right", fontsize=9)
axes[1].set(ylabel="error in the other five boxes, factor", ylim=(1, 2.1), title="One well-measured box serves the others")
axes[1].legend(fontsize=9)
save_fig(fig, "NB4_12_lifetime_terms.png")

# %% [markdown]
# * **Layer depth H alone does not help** (1.74 → 1.70). It becomes useful once the deposition velocity is known (1.35 → 1.23).
# * **The deposition velocity is the missing number** (1.74 → 1.35). No satellite measures it. These "known" values are taken from the left-out model itself, so this ranks what to measure. It is not a constraint we have.
# * **One region is enough.** A lifetime known in one box lowers the error in the other five from 1.85 to 1.32.

# %% [markdown]
# ### All predictors
#
# Colour: median correlation over the boxes. Bold frame: error at least 5 % smaller than the mean of the other models, also with the whole model family left out. Hatched: shares burden or flux
# with the target, so a high value is built in. Number: models.

# %%
q = LF["screen"].loc[lambda d: ~d.predictor.str.contains(r" \+ ")]
tg = ["lifetime, sea salt", "lifetime, sum", "lifetime, sulfate", "dry rate, sea salt", "wet rate, sea salt", "wet rate, sulfate", "deposition velocity, sea salt"]
rows = list(dict.fromkeys(q.predictor))
R, G = (q.pivot(index="predictor", columns="target", values=c).loc[rows, tg] for c in ("r", "models"))
F, C = q.assign(ok=(q.gain > .05) & (q.gain_family > .05)).pivot(index="predictor", columns="target", values="ok").loc[rows, tg], q.pivot(index="predictor", columns="target", values="cls").loc[rows, tg]
fig, ax = plt.subplots(figsize=(13, 10), constrained_layout=True)
im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
for i in range(len(rows)):
    for j in range(len(tg)):
        if np.isfinite(R.iloc[i, j]):
            ax.text(j, i, f"{R.iloc[i, j]:+.2f} ({G.iloc[i, j]:.0f})", ha="center", va="center", fontsize=9, color="w" if abs(R.iloc[i, j]) > .65 else "k")
            if C.iloc[i, j] == "B":
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", ec="0.45", lw=0))
            elif F.iloc[i, j]:
                ax.add_patch(plt.Rectangle((j - .47, i - .45), .94, .9, fill=False, ec="k", lw=2.4))
ax.set_xticks(range(len(tg)), tg, rotation=20, ha="right")
ax.set_yticks(range(len(rows)), rows)
fig.colorbar(im, ax=ax, shrink=.6, label="median correlation over the boxes")
ax.set_title("What goes with the lifetime? AeroCom models with their own meteorology", fontsize=12)
save_fig(fig, "NB4_13_predictor_heatmap.png")
display(LF["perm"].sort_values(["target", "gain"], ascending=[True, False]).groupby("target").head(2)[["target", "predictor", "gain", "p_single", "p_family_wise"]].round(3))

# %% [markdown]
# `p_family_wise` is corrected for the number of predictors tried.
#
# * **Sea salt and the sum: nothing passes.** The best is the stability of the lower troposphere (gain 9 %, p = 0.36).
# * **Sulfate: its layer depth passes** (error 1.89 → 1.56, p = 0.009). But depth and lifetime both contain the burden. The height of the profile alone, which does not, gives nothing
#   (next table). So this is consistent with a real link, not proof.
# * **Sea-salt H changes sign** when the IFS models are left out (−0.10 → +0.42).

# %%
display(LF["same10"].round(2))
display(LF["so4_atom"].assign(region=lambda d: d.region.map(TITLE)).round(2))

# %% [markdown]
# ### Profiles against ATom

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, constrained_layout=True)
for ax, s, n in zip(axes, ("ss", "so4"), ("sea salt", "sulfate")):
    g = LF["profiles"].query("species == @s")
    for m, v in g.groupby("model"):
        ax.plot(v.share * 100, v.z / 1000, color="0.6", lw=1.4)
    md = g.groupby("z").share.median()
    ax.plot(md * 100, md.index / 1000, color="k", lw=2.5, label=f"median of {g.model.nunique()} models")
    A = pd.read_csv(OUT / f"life_atom_profile_{s}.csv")
    k = A.value.sum() / 100
    ax.fill_betweenx(A.z / 1000, A.lo / k, A.hi / k, color=OBSC, alpha=.2)
    ax.plot(A.value / k, A.z / 1000, "-o", color=OBSC, lw=2.5, label="ATom, 95 % range")
    ax.set(xscale="log", xlim=(.05, 100), xlabel="share of the column in each kilometre [%]", title=n)
    ax.legend()
axes[0].set_ylabel("altitude [km]")
save_fig(fig, "NB4_14_profiles_atom.png")
display(LF["obs"].round(2))

# %% [markdown]
# Models hold more sea salt aloft than ATom (median share above 2 km 9 %, ATom 2 %). For sulfate they agree with ATom between 2 and 10 km; below 1 km they hold less (24 % of the column, ATom 33 %). Models: six boxes, 2010; ATom: 62-8°S, 2016-18, clear air.
#
# ### From box to box the observables do follow the lifetime

# %%
fig, axes = plt.subplots(1, 4, figsize=(21, 5), sharey=True, constrained_layout=True)
g0 = LF["pattern"].groupby("predictor")
for ax, (k, xl) in zip(axes, (("water vapour column", "ln water vapour"), ("cloud cover", "cloud cover"), ("H, sea salt", "ln H"), ("rain", "ln rain"))):
    g = LF["anomalies"].query("predictor == @k")
    for r in WINDY + OTHER:
        v = g.loc[g.region == r]
        ax.scatter(v.dx, v.dlntau, s=9, alpha=.45, color="#8e44ad" if r in WINDY else "#e08a00")
    w = g0.get_group(k)
    ax.axhline(0, color="0.7", lw=.8)
    ax.set(xlabel=f"{xl}, anomaly", title=f"{k}\nmedian r {w.r.median():.2f}, {len(w)} models", xlim=tuple(g.dx.quantile([.005, .995])), ylim=(-1.8, 1.8))
axes[0].set_ylabel("ln lifetime, anomaly from the model mean")
save_fig(fig, "NB4_15_lifetime_pattern.png")
display(g0.agg(models=("model", "nunique"), r=("r", "median"), r_boxes=("r_boxes", "median"), r_months=("r_months", "median")).round(2))

# %% [markdown]
# One point per model, box and month; purple: windy boxes, orange: others.
#
# * **Every model has the shorter lifetime where it is cloudy, dry and shallow.** Water vapour +0.93, cloud cover −0.93, H +0.88, with the same sign in all models.
# * **This is mostly the contrast between six boxes.** From month to month within a box the links are weak (|r| below 0.45). So it supports the pattern and rests on few independent points.
#
# ### Cloud, which is not nudged: ECHAM-HAM 2024-25

# %%
E = LF["echam_points"]
fig, axes = plt.subplots(1, 2, figsize=(16, 5), width_ratios=[1.4, 1], constrained_layout=True)
for r in WINDY + OTHER:
    g = E.loc[E.region == r]
    axes[0].scatter(g.lwp * 1000, g.ln_tau.map(np.exp), s=10, alpha=.5, label=TITLE[r])
axes[0].set(xscale="log", yscale="log", xlabel="liquid water path [g m⁻²]", ylabel="sea-salt lifetime [d]", title="250 members")
axes[0].legend(fontsize=8)
e = LF["echam"].query("predictor == 'liquid water path'").set_index("region").loc[WINDY + OTHER]
axes[1].bar(np.arange(6) - .2, np.exp(e.sd_lntau) - 1, .38, bottom=1, color="0.6", label="all parameters")
axes[1].bar(np.arange(6) + .2, np.exp((e.slope * e.spread).abs()) - 1, .38, bottom=1, color="#3182bd", label="through cloud water")
axes[1].axhline(LF["level"].set_index("quantity").factor_level["sea-salt lifetime"], color="k", ls="--", label="between AeroCom models")
axes[1].set_xticks(range(6), [TITLE[r] for r in WINDY + OTHER], rotation=20, ha="right", fontsize=9)
axes[1].set(ylabel="spread of the lifetime, factor", ylim=(1, 1.9), title="How much the lifetime moves")
axes[1].legend(fontsize=9)
save_fig(fig, "NB4_16_echam_cloud.png")
display(LF["echam"].groupby("predictor")[["r", "r_after_parameters", "R2_par_of_predictor", "R2_par_of_tau"]].median().round(2))

# %% [markdown]
# * **Cloud water varies a lot between members** (16-23 % within a box), and about 90 % of that comes from the perturbed aerosol parameters.
# * **Members with more cloud water keep their salt longer** (r = 0.44 to 0.53), but this moves the lifetime by only 3 to 7 %. The AeroCom models differ by a factor of 1.8.
# * **The sign is opposite to the box-to-box link** of AeroCom. So cloud is no constraint here. It does show that free cloud in ECHAM hardly changes the sea-salt lifetime.
#
# ### Does the range represent the variability?

# %%
display(LF["coverage"].round(2))

# %% [markdown]
# The target is 0.68 and 0.90. With rain + AE (the chain) the ranges hold the hidden truth in 69 and 90 % of the cases, so the stated factor of 1.8-1.9 is honest. `width68`: upper / lower end.

# %% [markdown]
# ## 9. Side results: VIIRS, model wind, and smoke with sea salt

# %%
V = {n: pd.read_csv(OUT / f"viirs_value_{n}.csv") for n in ("ranges", "hidden")}
c = V["ranges"].pivot(index="estimate", columns="region", values="width90")[WINDY + OTHER]
use = ["POLDER", "POLDER + VIIRS", "POLDER + SPEXone + ships", "all four"]
fig, ax = plt.subplots(figsize=(14, 4.6), constrained_layout=True)
for k, (u, col) in enumerate(zip(use, ("0.75", "#9ecae1", "0.45", "#3182bd"))):
    ax.bar(np.arange(6) + .2 * (k - 1.5), c.loc[u] - 1, .19, bottom=1, color=col, label=u)
ax.set_xticks(range(6), [TITLE[r] for r in WINDY + OTHER])
ax.set(ylabel="burden range, upper / lower 5-95 %", title="VIIRS hardly changes the range of the sea-salt burden")
ax.legend(ncols=4, fontsize=9)
save_fig(fig, "NB4_17_viirs_value.png")
display(V["hidden"].groupby("estimate", sort=False)[["err", "in68", "in90"]].mean().round(2))

# %% [markdown]
# VIIRS adds AOD only and starts after 2010, so it covers the SPEXone years. The range is set by the sea-salt share and by the MEC, not by the AOD. VIIRS narrows it by about 4 % (median of the boxes).
# It confirms the burden (22-29 mg m⁻²) and shows no new bias.

# %%
display(pd.read_csv(OUT / "model_wind_echam.csv").round(2))
display(pd.read_csv(OUT / "model_wind_aerocom.csv").pivot(index="model", columns="region", values="vs_mean_pct").round(0))

# %% [markdown]
# * **ECHAM members share the same wind:** emission from wind alone differs by 1-4 % between 25 members.
# * **ECHAM wind is not exactly ERA5:** −12 to +8 % in emission in the windy boxes and the southern subtropical Pacific, but +36 to +40 % in the two other Pacific boxes. This uses the monthly mean speed.
# * **Three AeroCom models** (CAM5-ATRAS, INCA, SPRINTARS) lie within −20 to +28 % of their mean. All of this is far below the factor of 6-17 in the emission.

# %%
X = {n: pd.read_csv(OUT / f"mixed_{n}.csv") for n in ("shares", "split_mean", "hidden", "burden")}
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), width_ratios=[1, 1.3], constrained_layout=True)
ax = axes[0]
for k, (f, n) in enumerate((("f_SS", "sea salt"), ("f_BB", "smoke"), ("f_SO4", "sulfate"), ("f_rest", "rest"))):
    for j, (o, mk) in enumerate((("POLDER", "o"), ("SPEXone", "s"))):
        v = X["shares"].query("obs == @o and share == @f").iloc[0]
        ax.plot([k + .18 * j] * 2, [v.p05, v.p95], color=OBSC, lw=1)
        ax.plot([k + .18 * j] * 2, [v.lo, v.hi], color=OBSC, lw=5, alpha=.45)
        ax.plot(k + .18 * j, v.mid, mk, color=OBSC, ms=9, label=o if k == 0 else None)
    ax.plot([k - .2] * 2, [v.model_lo, v.model_hi], color="0.4", lw=5, alpha=.5)
    ax.plot(k - .2, v.model_mid, "D", color="0.3", label="AeroCom, 16-84 %" if k == 0 else None)
ax.set_xticks(range(4), ["sea salt", "smoke (BC + OA)", "sulfate", "rest"])
ax.set(ylabel="share of the AOD at 550 nm", title="Joint range of the shares, from AE and 1 − SSA", ylim=(0, .8))
ax.legend()
P_ = {"sea-salt emission": NB["E"], "sea-salt lifetime": NB["tau"], "sea-salt MEC": NB["X"], "smoke burden": "#8c510a", "smoke MEC": "#dfc27d", "sulfate": SULF, "other aerosol": REST}
g = X["split_mean"].set_index("ppe_id").loc[ORDER]
up, dn = np.zeros(4), np.zeros(4)
for k, col in P_.items():
    v = g["a_" + k].to_numpy()
    b = np.where(v > 0, up, dn)
    axes[1].bar(range(4), v, .62, bottom=b, color=col, label=k, edgecolor="w")
    up, dn = up + np.clip(v, 0, None), dn + np.clip(v, None, 0)
axes[1].plot(range(4), g.dAOD, "kD", ms=9, label="error in total AOD")
axes[1].axhline(0, color="k", lw=1)
axes[1].set_xticks(range(4), [f"{NAME[p]}\nvs {o}" for p, o in zip(ORDER, g.obs)])
axes[1].set(ylabel="error in AOD", title="Error split, sea salt and smoke side by side")
axes[1].legend(fontsize=9, ncols=2)
fig.suptitle("Smoke and sea salt in one column: South-east Atlantic 15-25°S, August-October", fontsize=12)
save_fig(fig, "NB4_18_mixed_smoke_salt.png")
display(X["burden"].round(1), X["hidden"].round(2))

# %% [markdown]
# * **The method still gives an honest range:** it holds the hidden sea-salt and smoke shares in 67-72 % (target 68 %) and 89-94 % (target 90 %) of the cases.
# * **The range is wide.** Sea salt 16-38 % and smoke 36-63 % of the AOD for POLDER, only slightly narrower than the spread of the models.
# * **What it shows about the models:** AeroCom and the ensembles have less smoke AOD than POLDER (−0.04 to −0.06). For sea salt, low emission is again offset by high MEC.
# * Smoke is transported here, so its error is one of burden and import, not of local emission.

# %% [markdown]
# ## 10. Summary
#
# 1. **Emission.** 31-95 mg m⁻² d⁻¹, known within a factor of about 2. Ensembles in the windy boxes: 6-9 mg m⁻² d⁻¹, so 6-17 times too low.
# 2. **Lifetime.** Its error is one factor per model (1.8), nearly the same in all six boxes. No observable predicts this factor for sea salt. Cloud, humidity and layer depth follow the pattern.
# 3. **What would settle it.** The deposition velocity, or the lifetime in one well-measured region: 1.85 → 1.32 in all others.
# 4. **Target.** Sea salt + sulfate for AOD, sea salt alone for the burden, both for emission.
# 5. **Source functions.** Grythe et al. fits at 10 µm, Gong at 20 µm. The ECHAM-HAM default fails for every size limit.
# 6. **Model change.** Replace the function and its temperature dependence, then set one global factor with the burden.
# 7. **Small or supporting:** wind, VIIRS, cloud in ECHAM, the mixed smoke case.
#
# **To do**
#
# * **La Réunion.** SPEXone and all VIIRS read about twice the photometer AOD, POLDER 2010 did not. Check station height, cloud, volcanic plumes, and open water upwind on the same days.
# * **IFS CY42R1.** Probably dry already, because the humidity table seems to have come around cycle 45. The question is with Samuel Rémy. CAMEO Table 3 is a ratio of radius, and the mass is at 80 % humidity.
# * **Source-function totals.** Find the reason for the factor of 1.5 against the published values, and check the coefficient 6.8 in the original paper.
# * **Deposition velocity of sea salt.** Look for flux measurements over the ocean with a size range, to replace the model spread.

# %%
print(*sorted(p.name for p in OUT.glob("NB4_*.png")), sep="\n")
