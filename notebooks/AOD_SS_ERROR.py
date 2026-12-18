# %% [markdown]
# # Sea-salt AOD error: regions, correlations, lifetime, error split and OSSE
#
# Rebuilt 2026-12-16. The earlier version (boxes NAO and ANTAO, AeroCom only) is in
# `legacy/notebooks/AOD_SS_ERROR_2026-10.ipynb`.
#
# **Question.** Satellites measure total AOD. How much of the sea-salt error of a model sits in emission,
# how much in lifetime and how much in mass extinction efficiency (MEC)?
#
# $$AOD_{SS} = E \cdot \tau \cdot MEC, \qquad B = E\,\tau \;\;\text{(burden)}$$
#
# **Steps.** Each step rests on a correlation that is shown before it is used.
#
# | step | relation | section |
# |---|---|---|
# | 1 share of sea salt in AOD | $f_{SS} = a + b\,AE$ over AeroCom | 4 |
# | 2 burden | $B = f_{SS}\,AOD / MEC$, MEC measured by ATom | 4, 6 |
# | 3 lifetime | $1/\tau = A + \alpha\,Pr + \beta\,AE$ over AeroCom | 5 |
# | 4 emission | $E = B/\tau$ | 6 |
# | 5 error split | model minus constrained, per factor | 7 |
# | 6 test with a known truth | OSSE | 8 |
#
# **Data.** AeroCom AP3 2010, ECHAM-HAM 2024-25, ICON-HAM 2024-25 and ECHAM-HAM 2010 ensembles. SPEXone is paired with the
# 2024-25 ensembles, POLDER with 2010. AE is 440-550 nm (ICON: archived 440-670 nm).
#
# **Code.** All functions come from `py/` and `notebook_setup.py`; this notebook defines none. Every figure is saved as
# `figure/seasalt_constraint/NB_*.png`. The source is `AOD_SS_ERROR.py`; build with
# `python notebooks/py_to_ipynb.py notebooks/AOD_SS_ERROR.py --execute --image-width 1800`.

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
from scipy.stats import gaussian_kde

import aerocom_data
import ae_pair as ap                     # wavelength pair of AE
import figure_book as fb                 # species-book figures: density over scatter, planes, correlation screen
import fire_constraint_check as fcc      # monthly tables, composition bars
import ifs_dry                           # dry sea-salt mass for the IFS models
import joint_constraint as jc            # notebook-style stacked columns and colours
import notebook_setup as setup           # masks, regional aggregation, dry / wet table
import ppe_plots as pp
import ppe_precip_gpcp as ppg            # map with region boxes
import regions as reg
import seasalt_constraint_run as sc      # the chain: train / apply / leave-one-out
import seasalt_drywet as dw              # dry and wet removal
import seasalt_exact_osse as xo          # OSSE
import seasalt_lifetime_predictor as lp  # test of other lifetime predictors
import seasalt_osse_detail as xd         # OSSE error terms
import seasalt_sensitivity as ss         # monthly tables, observations, seasons

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 100)
if IN_IPYTHON:
    get_ipython().run_line_magic("matplotlib", "inline")   # the modules above select the Agg backend

RERUN_OSSE = False                       # True: recompute osse_runs.parquet (minutes; use a SLURM job)
OUT = ap.OUT                             # figure/seasalt_constraint
save_fig = pp.FigureSaver(OUT, dpi=200)

BOXES = list(sc.REGIONS)
WINDY = list(ss.WINDY)                   # strongest wind, most sea salt
OTHER = [r for r in BOXES if r not in WINDY]
GROUPS = {"windy": WINDY, "other": OTHER}
SETS = list(fb.SOURCES)                  # pd2024, icon2025, pd2010, AeroCom
NAME = {p: pp.SHORT_LABEL.get(p, "AeroCom") for p in SETS}
NB = jc.NB                               # notebook colours: E green, tau pink, MEC orange, cross yellow
SHARE, C_AOD = "#257de0", "#7f8c8d"         # share relation, satellite AOD
print("boxes:", BOXES, "\nfigures:", OUT.relative_to(project_root))

# %% [markdown]
# ## 1. Regions
#
# Six open-ocean boxes, each in the season in which sea salt matters most there. The three *windy* boxes lie in the southern
# westerlies. The four ATom corridor boxes are used only for the measured MEC.

# %%
marine = setup.ALL_REGIONS
display(pd.DataFrame({r: dict(season=fcc.season(r), lon=marine[r]["lon_range"], lat=marine[r]["lat_range"],
                              surface=marine[r]["surface_type"], group="windy" if r in WINDY else "other") for r in BOXES}).T)

# %% [markdown]
# ## 2. Regional aggregation
#
# **2.1 From the NetCDF files.** Box mask over ocean, area-weighted mean, season mean, for every AeroCom model. The lifetime is
# calculated *after* averaging: $\tau$ = mean burden / mean emission.

# %%
VARS = ["od550aer", "loadss", "emiss"]
raw = aerocom_data.load_monthly_data_from_netcdf(str(project_root / "Data" / "AP3_processed_monthly"), variables=VARS)
fields = {}
for model, d in raw.items():
    fields[model] = {}
    for v in VARS:
        if d.get(v) is None:
            continue
        ds = aerocom_data.normalize_dataset_time(d[v], var_hint=f"{model}/{v}", year=2010)
        if ds is not None:
            fields[model][v] = aerocom_data._get_dataarray(ds, v)

aggregated = {r: {} for r in BOXES}
for model, d in fields.items():                       # every model has its own grid, so its own masks
    if "od550aer" not in d:
        continue
    masks = setup.create_analysis_masks(d["od550aer"].isel(time=0), BOXES, region=marine)
    for r in BOXES:
        for v in VARS:
            aggregated[r].setdefault(v, {}).update(setup.aggregate_region({model: d}, v, r, masks, region=marine, skipna=True))
for r in BOXES:
    aggregated[r]["lifetime_ss"] = setup._lifetime_from_load_flux(aggregated[r]["loadss"], aggregated[r]["emiss"], "tau_ss", r)
from_files = setup.seasonal_dict_to_dataframe(aggregated)
reported = from_files.copy()                          # IFS sea salt still at 80 % humidity, for section 2.3
from_files = ifs_dry.to_dry(from_files)
from_files.groupby("region")[["od550aer", "loadss", "emiss", "lifetime_ss"]].median().reindex(BOXES)

# %% [markdown]
# **2.2 All models and ensembles.** The same aggregation is stored as monthly tables for all 900 simulations. They are read here and
# averaged over the season. `AOD_SS` of the HAM models includes the share of the aerosol water that belongs to sea salt.

# %%
sc.ADD = list(dict.fromkeys(sc.ADD + ["dryss", "wetss", "depss"]))     # deposition for section 5
M = ss.monthly()
S = ss.season_frame(M)                                                  # six boxes + four ATom corridors
S = S.replace([np.inf, -np.inf], np.nan)
S["AE_440_550"], S["precip_acc"], S["1-SSA"] = S["AE"], S["precip_x"], 1 - S["SSA"]   # names used by figure_book
D = S.loc[S.region.isin(BOXES)].copy()
NUMBERS = pp.model_numbers(D.loc[D.ppe_id == "AeroCom", "model"])
fb.LABELS.update({"f_SS": "share AOD$_{SS}$ / AOD", "MEC_SS": "MEC$_{SS}$ [m² g⁻¹]", "inv_tau": "1/τ$_{SS}$ [day⁻¹]", "AOD_SS": "AOD$_{SS}$",
                  "E_day": "E$_{SS}$ [mg m⁻² d⁻¹]", "burden": "sea-salt burden [mg m⁻²]", "AE_440_550": "AE 440–550 nm"})
D["E_day"], D["burden"] = D.E * 86400e6, D.loadss * 1e6
for c, v in (("log_AOD", D.od550aer), ("log_E", D.E_day), ("log_B", D.burden), ("log_tau", D.tau), ("log_MEC", D.MEC_SS)):
    D[c] = np.log10(v.where(v > 0))                                     # these quantities differ by factors between models
fb.LABELS.update(log_E="emission, log10 [mg m⁻² d⁻¹]", log_tau="lifetime, log10 [d]")
jc._ALL_AEROCOM[:] = sorted(D.loc[D.ppe_id == "AeroCom", "model"].unique())   # short names keep the year when two would be equal

cmp = from_files.merge(D.loc[D.ppe_id == "AeroCom", ["region", "model", "od550aer", "loadss", "emiss"]], on=["region", "model"], suffixes=("_files", "_table"))
for v in VARS:
    q = (cmp[v + "_files"] / cmp[v + "_table"]).replace([np.inf, -np.inf], np.nan).dropna()
    print(f"{v:9s} files / table: median {q.median():.3f}, 5-95 % {q.quantile(.05):.3f}-{q.quantile(.95):.3f}, n={len(q)}")

# %% [markdown]
# **2.3 IFS sea salt as dry mass.** IFS writes sea-salt emission and mass at 80 % humidity (Rémy et al. 2019); the other models write dry mass.
# `ifs_dry.to_dry` converts with the growth that IFS uses in its own optics: CAMEO D1.6 (Tokaya and Segers 2024), Table 3, after Tang et al. (1997).
# Sea salt is 0.503 below 40 % RH and 1 at 80 %. This is a ratio of **radius**, so the mass needs the cube and the two densities (80 %: 1183 kg m⁻³, Rémy et al. Table 1):
#
# $$\frac{m_{80\%}}{m_{dry}} = \frac{\rho_{80\%}}{\rho_{dry}}\,\frac{1}{0.503^3} = \frac{1183}{2165}\cdot\frac{1}{0.127} = 4.29$$
#
# Rémy et al. prescribe 4.3. All tables above are already corrected when they are read. Emission, burden and deposition get the same factor, so
# **lifetime and AOD do not change; MEC rises by 4.29**.
# IFS optics (same report): Mie look-up table for spheres; three sea-salt bins with radii 0.03-0.5, 0.5-5 and 5-20 µm at 80 % RH; OPAC refractive index; water mixed in by volume.

# %%
growth = pd.Series({"CAMEO Table 3, radius (used)": ifs_dry.ifs_mass_growth(), "Table 3 read as mass (not used)": 1 / ifs_dry.TABLE3["sea salt"][0], "NaCl, κ 1.28": ifs_dry.mass_growth(.8), "sea salt, κ 1.1": ifs_dry.mass_growth(.8, ifs_dry.KAPPA_SS, ifs_dry.RHO_SS), "Rémy et al. 2019": ifs_dry.FACTOR_REMY}, name="wet / dry mass at 80 %")
display(growth.to_frame().round(2))
mec_atom = float(pd.read_csv(OUT / "ss_final_chain.csv").MEC.iloc[0])
w = D.loc[(D.ppe_id == "AeroCom") & D.region.isin(WINDY)]
w = w.assign(ifs=w.model.str.contains("ECMWF-IFS")).groupby(["ifs", "model"])[["MEC_SS", "burden", "E_day"]].mean()
fig, axes = plt.subplots(1, 3, figsize=(19, 5), constrained_layout=True)
for ax, (c, lab, up) in zip(axes, (("MEC_SS", "MEC$_{SS}$ [m² g⁻¹]", False), ("burden", "burden [mg m⁻²]", True), ("E_day", "emission [mg m⁻² d⁻¹]", True))):
    v = w[c].dropna()
    rest = v[False]
    ax.axhspan(rest.quantile(.16), rest.quantile(.84), color="0.9", label="other models, 16-84 %")
    ax.axhline(rest.median(), color="k", lw=1, label="median")
    dry = v[True]
    raw_ = dry * ifs_dry.FACTOR if up else dry / ifs_dry.FACTOR
    x = np.arange(len(dry))
    ax.bar(x - .2, raw_, .38, color="#d5d8dc", edgecolor="0.4", label="IFS as reported (80 % RH)")
    ax.bar(x + .2, dry, .38, color=NB["X"] if c == "MEC_SS" else NB["E"], label="IFS dry")
    ax.set_xticks(x, ["IFS " + jc.short_model_name(m).split("-")[2] for m in dry.index], fontsize=10)
    ax.set(ylabel=lab, yscale="log")
    if c == "MEC_SS":
        ax.axhline(mec_atom, color="#8e24aa", ls="--", label="ATom")
        ax.legend(fontsize=8)
fig.suptitle("IFS sea salt before and after the conversion to dry mass (mean of the windy boxes)", fontsize=12)
save_fig(fig, "NB_22_ifs_dry_mass.png")

# %% [markdown]
# CY45R1 and CY46R1 move into the range of the other models: burden 0.7-0.85 times the median, MEC 4.4-4.8 against 3.5 m² g⁻¹. Their emission stays 2.1 times higher, which fits
# particles of up to 20 µm. **CY42R1 does not fit as well:** dry, its MEC is 10 m² g⁻¹ and its burden a third of the median; as reported it lies inside the range.
# Its file may already be dry. It is corrected here too; `IFS_SS_MODELS="CY4[56]R1"` leaves it out. The observed burden does not depend on this.

# %% [markdown]
# **Availability** (number of simulations per box and quantity). ECHAM 2010 has no precipitation.

# %%
display(D.groupby(["ppe_id", "region"])[["od550aer", "AE", "AOD_SS", "MEC_SS", "E", "tau", "precip_acc", "dryss", "wetss", "depss"]].count().loc[SETS])

# %%
field = fields["GFDL-AM4-met2010_AP3-CTRL"]["od550aer"].mean("time")
ppg.styled_map(field.lon, field.lat, field.values, {r: marine[r] for r in BOXES}, save_fig, "NB_01_regions.png",
               title="Sea-salt boxes on AOD 550 nm of GFDL-AM4, 2010", labels="AOD", zmin=0, zmax=0.4)

# %% [markdown]
# **2.3 What the AOD is made of.** In AeroCom sea salt is 65-85 % of the species AOD. The HAM models store species AOD without water,
# and water is 80-90 % of their AOD here. The table gives the share after the water is assigned to the species (`f_SS`): it ranges from
# about 0.5 to 0.9. A relation for this share is therefore the first step of the chain.

# %%
season = M.loc[[r in BOXES and ss.in_season(r, mo) for r, mo in zip(M.region, M.month)]]
comp = season.groupby(["ppe_id", "region", "model"]).mean(numeric_only=True).reset_index()
fcc.REGIONS = BOXES                                                     # fig_composition draws the regions of its module
fig = fcc.fig_composition(comp)
fig.set_size_inches(19, 12)
for ax in fig.axes:
    ax.tick_params(axis="x", rotation=25)
fig.suptitle("What makes up AOD, AAOD and burden in the sea-salt boxes", fontsize=12)
save_fig(fig, "NB_02_composition.png")
print("share of sea salt in AOD, water included (median)")
display(D.groupby(["region", "ppe_id"]).f_SS.median().unstack().reindex(BOXES)[SETS].rename(columns=NAME).round(2))

# %% [markdown]
# ## 3. Observations
#
# The satellite means are used in three stages: raw box mean → harmonized (sampling of the satellite removed) → corrected with
# sun photometers on ships and islands south of 5°S. SPEXone AOD is divided by 1.32, POLDER AOD by 1.02.
# In the figures below the solid line is the raw mean and the dotted line is the value the chain uses.

# %%
O1, T = ss.obs_monthly()
O1 = O1.loc[[ss.in_season(r, mo) for r, mo in zip(O1.region, O1.month)]]
O = O1.groupby(["region", "obs"])[["AOD_raw", "AOD", "AODc", "AE_raw", "AE", "AEc", "precip"]].mean().reset_index()
display(O.loc[O.region.isin(BOXES)].set_index(["obs", "region"]).round(3))
display(T[["n", "groups", "ratio", "ratio_lo", "ratio_hi", "ae_bias", "ae_bias_lo", "ae_bias_hi"]].round(2))

unc = pd.read_parquet(fb.OBS_REGIONAL).set_index(["region", "ppe_id", "variable"]).obs_unc   # stated uncertainty per variable
rows = []
for pid, sat in fb.PAIR.items():
    for r in BOXES:
        o = O.loc[(O.region == r) & (O.obs == sat)].iloc[0]
        for var, raw_, used, name in (("AOD", o.AOD_raw, o.AODc, sat), ("AE_440_550", o.AE_raw, o.AEc, sat), ("precip", o.precip, o.precip, "GPCP")):
            rows.append(dict(region=r, ppe_id=pid, obs=name, variable=var, raw_mean=raw_, homogenized=used, obs_unc=unc.get((r, pid, var), np.nan)))
    rows += [dict(region=r, ppe_id=pid, obs=sat, variable="log_AOD", raw_mean=np.log10(o.AOD_raw), homogenized=np.log10(o.AODc),
                  obs_unc=unc.get((r, pid, "AOD"), np.nan) / o.AOD_raw / np.log(10))
             for r in BOXES for o in [O.loc[(O.region == r) & (O.obs == sat)].iloc[0]]]
OBS = pd.DataFrame(rows)                                                # layout that figure_book expects
fb.OBS_VAR.update(log_AOD="log_AOD", log_MEC="log_MEC", log_B="log_B")

# %% [markdown]
# ## 4. Correlations behind the burden
#
# Clouds are ensemble members (density over scatter), numbered diamonds are AeroCom models.
#
# The solid vertical line is the raw satellite mean, the dotted line the corrected value that the chain uses. A star is what the source's
# *own* relation gives at that value; the chain itself uses only the AeroCom line.
#
# **4.1 AOD and emission.** Can AOD give the emission directly? Not across AeroCom: the correlation is close to zero. Within one ensemble
# it is clear, but every ensemble has its own line. Two steps are needed, burden first.

# %%
records = []
for tag, boxes in GROUPS.items():
    f = fb.density_figure(D, OBS, boxes, "log_AOD", "log_E", OUT / f"NB_03_emission_vs_AOD_{tag}.png", "Sea-salt emission vs total AOD",
                          "total AOD 550 nm, log10", NUMBERS, records, f"NB3 {tag}")
    display(Image(str(f)))

# %% [markdown]
# **4.2 Share of sea salt and AE.** Sea salt is coarse and lowers AE. This is the relation that separates sea salt from the rest
# of the AOD (step 1). It is the strongest relation of the chain: AeroCom r is -0.47 to -0.85, the ensembles -0.57 to -0.92, always with the same sign.
# Weak points: the corrected AE of SPEXone in the windy boxes (0.90-0.96) lies at or beyond the edge of the AeroCom models, so the line is extrapolated
# there, and the two SPRINTARS models (21, 25) have little salt at low AE.

# %%
for tag, boxes in GROUPS.items():
    f = fb.density_figure(D, OBS, boxes, "AE_440_550", "f_SS", OUT / f"NB_04_share_vs_AE_{tag}.png", "Share of sea salt in AOD vs AE 440–550 nm",
                          "AE 440–550 nm", NUMBERS, records, f"NB4 {tag}")
    display(Image(str(f)))

# %% [markdown]
# **4.3 MEC and AE.** The models do not agree on MEC. The chain therefore uses the MEC measured by ATom (2.13 m² g⁻¹) and not this fit.

# %%
for tag, boxes in GROUPS.items():
    f = fb.density_figure(D, OBS, boxes, "AE_440_550", "MEC_SS", OUT / f"NB_05_MEC_vs_AE_{tag}.png", "Sea-salt MEC vs AE 440–550 nm",
                          "AE 440–550 nm", NUMBERS, records, f"NB5 {tag}")
    display(Image(str(f)))

# %% [markdown]
# **4.4 All correlations in one view.** Numbers are Pearson r with p < 0.05. Only the share has an observable that works everywhere (AE).
# 1/τ has no such row: rain and AE are weak or change sign. It does follow MEC, which section 5.6 uses.

# %%
scr = fb.screen(D.assign(inv_tau_SS=D.inv_tau), BOXES, dict(mac="f_SS", mec="MEC_SS", lifetime="tau_SS", model_only=["MEC_SS", "E_day"]),
                {p: "AE_440_550" for p in SETS})
scr = scr.loc[(scr.target != "abs550aer") & ~((scr.target == "inv_tau_SS") & (scr.predictor == "E_day"))]
fb.PLAIN.update({"f_SS": "share f_SS", "MEC_SS": "MEC_SS", "inv_tau_SS": "1/τ_SS", "E_day": "E_SS"})
display(Image(str(fb.screen_figure(scr, OUT / "NB_06_correlation_screen.png", "Which observable carries which factor of sea-salt AOD", "NB6"))))

# %% [markdown]
# ## 5. Lifetime
#
# $\tau$ = burden / emission. It is needed only for the last step, from burden to emission.
#
# **5.1 Is burden / emission a real lifetime?** In a small box salt can also be blown in or out. If the box is in balance,
# burden / emission equals burden / deposition.

# %%
fb.add_fractions(D)                                                     # adds dep_ss: total deposition, else dry + wet
aer = D.loc[D.ppe_id == "AeroCom"].copy()
for c in ("dryss", "wetss", "dep_ss", "emiss"):
    aer["k_" + c] = aer[c].abs() / aer.loadss * 86400                   # removal (or supply) rate, per day
aer.loc[aer.k_dep_ss > 50, ["k_dryss", "k_wetss", "k_dep_ss"]] = np.nan   # EMEP deposition is in other units
aer["balance"] = aer.k_dep_ss / aer.k_emiss
aer["tau_dep"] = 1 / aer.k_dep_ss
display(aer.groupby("region").agg(n=("balance", "count"), tau_emission=("tau", "median"), tau_deposition=("tau_dep", "median"),
                                  deposition_over_emission=("balance", "median"), lowest=("balance", "min"), highest=("balance", "max")).reindex(BOXES).round(2))

# %% [markdown]
# **5.2 Dry and wet removal.** Stacked columns: removal rate per day. Their sum is 1/τ. Dry removal includes settling. Models that
# report both terms are shown.

# %%
split = setup.drywet_fraction_table(setup.seasonal_dataframe_to_dict(aer.loc[aer.k_dep_ss.notna(), ["region", "model", "dryss", "wetss"]]), BOXES, "dryss", "wetss", "sea salt")
print("dry share of removal, median and range over models")
display(split.groupby("region").dry_frac.agg(["count", "median", "min", "max"]).reindex(BOXES).round(2))
fig, axes = plt.subplots(2, 3, figsize=(19, 10), constrained_layout=True)
for ax, r in zip(axes.flat, WINDY + OTHER):
    g = aer.loc[aer.region == r].dropna(subset=["k_dryss", "k_wetss"]).sort_values("k_dep_ss")
    g.assign(model=g.model.map(jc.short_model_name)).set_index("model")[["k_dryss", "k_wetss"]].rename(
        columns={"k_dryss": "dry (with settling)", "k_wetss": "wet"}).plot.bar(stacked=True, ax=ax, color=["#c8a165", fb.OBS_COLOR["GPCP"]], width=.8, edgecolor="white", legend=r == WINDY[0])
    ax.plot(range(len(g)), g.k_emiss, "kD", mfc="white", ms=6)
    ax.set(title=fb.region_title(r), xlabel="", ylabel="removal rate [day⁻¹]")
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Sea-salt removal rate per AeroCom model (diamond: emission / burden, equal to the column if the box is in balance)", fontsize=12)
save_fig(fig, "NB_07_removal_dry_wet.png")

# %% [markdown]
# **5.3 Lifetime and rain, lifetime and AE.** More rain should shorten the lifetime; larger particles fall faster.

# %%
for x, col, lab in (("rain", "precip_acc", "precipitation [mm day⁻¹]"), ("AE", "AE_440_550", "AE 440–550 nm")):
    for tag, boxes in GROUPS.items():
        f = fb.density_figure(D, OBS, boxes, col, "inv_tau", OUT / f"NB_08_lifetime_vs_{x}_{tag}.png", f"Inverse sea-salt lifetime vs {x}", lab, NUMBERS, records, f"NB8 {x} {tag}")
        display(Image(str(f)))

# %% [markdown]
# **5.4 Both together** (Zhong et al. 2022): $1/\tau = A + \alpha\,Pr + \beta\,AE$.

# %%
planes = []
for tag, boxes in GROUPS.items():
    f = fb.plane_figure(D, OBS, boxes, {p: "AE_440_550" for p in SETS}, "inv_tau", OUT / f"NB_09_lifetime_plane_{tag}.png",
                        "1/τ from rain and AE against the model value", planes, f"NB9 {tag}")
    display(Image(str(f)))
planes = pd.DataFrame(planes)
display(planes.pivot(index="region", columns="source", values="r2").reindex(BOXES).round(2))

# %%
pp.lifetime_3d(D.assign(ppe_id=D.ppe_id), "tau", BOXES, save_fig, "NB_10_lifetime_3d.png", "Inverse sea-salt lifetime over rain and AE (ensembles)",
               labels={"precip_acc": "rain [mm d⁻¹]", "AE": "AE 440–550", "inv_tau": "1/τ [d⁻¹]"}, x_col="precip_acc", ppe_ids=["pd2024", "icon2025"])

# %% [markdown]
# **5.5 Does the plane predict a model it has not seen?** Leave one AeroCom model out, fit the others, predict it. The reference is the
# plain median of the other models.

# %%
L = sc.loo(D)
skill = L.groupby("region")[["tau", "prior_tau", "AOD_SS", "prior_AOD_SS"]].agg(ss.rms).reindex(BOXES)
skill.loc["all"] = L[["tau", "prior_tau", "AOD_SS", "prior_AOD_SS"]].agg(ss.rms)
print("typical error factor, exp(RMS ln error)")
display(np.exp(skill).rename(columns={"tau": "lifetime, plane", "prior_tau": "lifetime, median of models", "AOD_SS": "AOD_SS, share relation",
                                      "prior_AOD_SS": "AOD_SS, median of models"}).round(2))
for tag, boxes in GROUPS.items():
    sc.REGIONS = boxes                                                  # fig_loo draws the regions of its module
    save_fig(sc.fig_loo(L), f"NB_11_leave_one_out_{tag}.png")
sc.REGIONS = BOXES

# %% [markdown]
# **5.6 A better predictor? MEC.** Large particles extinguish less light per gram and fall out faster. So models with a low MEC should have
# a short lifetime. MEC is measured by ATom (grey line), so this could be used.

# %%
# three ECHAM6 runs report sea-salt AOD without water (MEC 0.3-0.4). The quality filter finds them only in some boxes; for this
# comparison they are left out in all boxes. They have no AE, so the chain does not use them.
dry = D.ppe_id.eq("AeroCom") & D.qc_flag.str.contains("AOD_SS").groupby(D.model).transform("any")
D_mec = D.loc[~dry]
print("left out here:", sorted(D.loc[dry, "model"].unique()))
atom = pd.read_csv(OUT / "atom_summary.csv").set_index("group").loc["SH ocean 62-8S"]
atom_rows = pd.DataFrame([dict(region=r, ppe_id="AeroCom", obs="ATom", variable="log_MEC", raw_mean=np.log10(atom.MEC_SS), homogenized=np.nan,
                               obs_unc=np.hypot(np.log(atom.MEC_SS_hi / atom.MEC_SS_lo) / 3.92, xo.S_TRANSFER[r]) / np.log(10)) for r in BOXES])
for tag, boxes in GROUPS.items():
    f = fb.density_figure(D_mec, pd.concat([OBS, atom_rows]), boxes, "log_MEC", "log_tau", OUT / f"NB_12_lifetime_vs_MEC_{tag}.png",
                          "Sea-salt lifetime vs MEC (grey line: ATom)", "MEC$_{SS}$, log10 [m² g⁻¹]", NUMBERS, records, f"NB12 {tag}")
    display(Image(str(f)))

# leave-one-out with the same models for every choice; joint_constraint.loo_resid takes "lnE" from column E, which holds MEC here
need = D.loc[D.ppe_id == "AeroCom"].dropna(subset=["E", "od550aer", "AOD_SS", "MEC_SS", "tau", "precip_x", "AE"])
choice = {"other models only": ((), jc.TF_LN), "rain + AE (chain)": (("Pr", "AE"), jc.TF_INV), "MEC": (("lnE",), jc.TF_LN),
          "AOD": (("lnAOD",), jc.TF_LN)}
resid = {n: pd.Series({r: jc.loo_resid(g.assign(E=g.MEC_SS), p, "tau", tf) for r, g in need.groupby("region")}) for n, (p, tf) in choice.items()}
table = pd.DataFrame({n: v.map(ss.rms) for n, v in resid.items()}).reindex(BOXES)
table.loc["all"] = {n: ss.rms(np.concatenate(v.to_list())) for n, v in resid.items()}
print("typical error factor of the predicted lifetime, AeroCom leave-one-out")
display(np.exp(table).round(2))
wide = D_mec.loc[D_mec.ppe_id == "AeroCom"].dropna(subset=["E", "MEC_SS", "tau"])      # also models without rain or AE
wide_err = {n: np.concatenate([jc.loo_resid(g.assign(E=g.MEC_SS), p, "tau", tf) for _, g in wide.groupby("region")]) for n, (p, tf) in choice.items() if n in ("other models only", "MEC")}
print("the same with all", wide.model.nunique(), "models:", {n: round(float(np.exp(ss.rms(v))), 2) for n, v in wide_err.items()})
tau_mec = {r: float(np.exp(np.polyval(np.polyfit(np.log(g.MEC_SS), np.log(g.tau), 1), np.log(atom.MEC_SS)))) for r, g in need.groupby("region")}
print("lifetime at the ATom MEC [d]:", {r: round(tau_mec[r], 2) for r in BOXES})

# %% [markdown]
# **5.7 Can MEC replace rain and AE in the chain?** Two checks (`seasalt_lifetime_predictor.py`).
#
# * *IFS.* IFS carries particles up to 20 µm, so its salt falls out fast. As reported (mass at 80 % humidity) its MEC is 4.3 times too low (arrows, section 2.3).
#   The lifetime does not change. Most of the correlation between MEC and lifetime came from this.
# * *OSSE.* Only the lifetime step is replaced; all other steps and the noise are the same.

# %%
if RERUN_OSSE:
    lp.main()
P = {n: pd.read_csv(OUT / f"lifetime_predictor_{n}.csv") for n in ("loo", "size", "osse", "applied")}
P["osse"] = P["osse"].loc[P["osse"]["set"] == "AeroCom"]                  # only AeroCom models play the truth
print("MEC as predictor, AeroCom leave-one-out: typical error factor, and correlation ln MEC - ln lifetime in the six boxes")
display(P["loo"].set_index("treatment").round(2))
print("particle size: correlation of ln lifetime with ln dry removal rate (partly by definition), ln wet rate, and ln MEC with ln dry rate")
display(P["size"].groupby("treatment")[["r_tau_dry", "r_tau_wet", "r_MEC_dry"]].median().round(2))
print("lifetime [d] each choice gives for the real observations")
display(P["applied"].set_index(["region", "obs"]).round(2))

fig, axes = plt.subplots(1, 3, figsize=(19, 6), constrained_layout=True)
g = D_mec.loc[(D_mec.ppe_id == "AeroCom") & D_mec.region.isin(WINDY)].dropna(subset=["MEC_SS", "tau"]).groupby("model")[["MEC_SS", "tau"]].mean()
new = g.index.str.contains("ECMWF-IFS")
axes[0].scatter(g.MEC_SS, g.tau, s=45, marker="D", facecolors="white", edgecolors="k")
axes[0].scatter(g.MEC_SS[new] / ifs_dry.FACTOR, g.tau[new], s=45, marker="D", color="0.6")      # as reported
for m, v in g.loc[new].iterrows():
    axes[0].annotate("", (v.MEC_SS, v.tau), (v.MEC_SS / ifs_dry.FACTOR, v.tau), arrowprops=dict(arrowstyle="->", color="0.4"))
    axes[0].text(v.MEC_SS * 1.08, v.tau * 1.02, jc.short_model_name(m), fontsize=8, va="bottom")
axes[0].axvline(atom.MEC_SS, color="grey", lw=1.2)
axes[0].set(xscale="log", yscale="log", xlabel="MEC$_{SS}$ [m² g⁻¹] (grey line: ATom)", ylabel="lifetime [d]", title="AeroCom, windy boxes. Arrow: IFS to dry mass", ylim=(.1, 1.1))
axes[0].set_yticks([.1, .2, .5, 1], ["0.1", "0.2", "0.5", "1"])
axes[0].set_yticks([], minor=True)
axes[0].set_xticks([.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
for ax, (b, t) in zip(axes[1:], (("windy", "windy boxes"), ("other", "other boxes"))):
    q = P["osse"].loc[P["osse"].boxes == b].pivot(index="set", columns="choice", values="emission")[["rain + AE (chain)", "model median", "MEC", "MEC at ATom profiles"]]
    # q.loc[["AeroCom", "pd2024", "icon2025"]]  # [2026-12-18, old: ensemble members as truth]
    q.loc[["AeroCom"]].rename(index=lambda p: NAME[p] + " truth").plot.bar(ax=ax, rot=0, width=.8, color=["#7f8c8d", "#d5d8dc", NB["X"], "#f9d99a"], edgecolor="white", legend=b == "windy")
    ax.axhline(1, color="k", lw=.8)
    ax.set(title=f"OSSE emission error, {t}", xlabel="", ylabel="typical error factor (1 = perfect)", ylim=(0, 2.6))
save_fig(fig, "NB_21_lifetime_predictor_test.png")

# %% [markdown]
# **5.8 Dry and wet removal with their own predictors** (`seasalt_drywet.py`). 1/τ = k_dry + k_wet, each a flux divided by the burden. Tested for dry: AE, humidity
# near the surface, surface concentration / burden, the share above the boundary layer, MEC. Tested for wet: rain. Error: one model left out. The grey columns are
# the error of the plain mean of the other models; a predictor is useful only below it.

# %%
if RERUN_OSSE:
    dw.main()
DW = {n: pd.read_csv(OUT / f"drywet_{n}.csv") for n in ("tests", "osse", "table", "ensembles")}
DW["osse"] = DW["osse"].loc[DW["osse"]["set"] == "AeroCom"]               # only AeroCom models play the truth
q = DW["tests"].loc[DW["tests"].target.isin(["dry rate", "dry flux", "wet rate", "wet flux"])]
fig, axes = plt.subplots(1, 2, figsize=(19, 6), sharey=True, constrained_layout=True)
for ax, (smp, g) in zip(axes, q.groupby("sample", sort=False)):
    g = g.loc[~g.predictor.str.contains(r"\+ surface|AE \+ burden|rain \+ burden")]
    x = np.arange(len(g))
    ax.bar(x - .2, g.err_mean - 1, .38, bottom=1, color="#d5d8dc", label="mean of the other models")
    ax.bar(x + .2, g.err.clip(upper=4) - 1, .38, bottom=1, color=np.where(g.target.str.startswith("dry"), "#c8a165", fb.OBS_COLOR["GPCP"]), label="with the predictor")
    for i, v in enumerate(g.itertuples()):
        ax.text(i, 1.03, f"r {v.r_med:+.2f}\nn {v.models}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{v.target}\n{v.predictor}" for v in g.itertuples()], rotation=60, ha="right", fontsize=8)
    ax.set(title={"all": "all AeroCom models"}.get(smp, smp), ylabel="typical error factor", ylim=(1, 4))
axes[0].legend()
fig.suptitle("Can dry and wet removal of sea salt be predicted? (AeroCom, one model left out; columns cut at 4)", fontsize=12)
save_fig(fig, "NB_23_dry_wet_predictors.png")
print("OSSE: typical error factor of the emission")
display(DW["osse"].pivot_table(index=["boxes", "choice"], columns="set", values="emission", sort=False).round(2))

kd = D.loc[D.region.isin(WINDY)].merge(DW["table"][["region", "model", "k_dry"]].assign(ppe_id="AeroCom"), on=["ppe_id", "region", "model"], how="left")
kd["log_kd"] = np.log10(kd.k_dry.fillna((kd.dryss.abs() / kd.loadss * 86400).where(kd.ppe_id == "icon2025")).where(lambda v: v.between(1e-3, 50)))
fb.LABELS["log_kd"] = "dry removal rate, log10 [day⁻¹]"
display(Image(str(fb.density_figure(kd, OBS, WINDY, "AE_440_550", "log_kd", OUT / "NB_24_dry_rate_AE.png", "Dry removal rate against AE, windy boxes", fb.LABELS["AE_440_550"], NUMBERS, [], "NB24"))))

# %% [markdown]
# * **AE follows the dry removal rate in AeroCom, but only without the two new IFS versions** (r 0.55-0.81, significant in 5 of 6 boxes, 13 models; error 1.78 against 2.11 for the mean).
#   With IFS r is 0.26-0.46 and the gain is gone: IFS removes salt fast at low AE, because of its particles of up to 20 µm. For the dry *flux* AE is weaker (r 0.39-0.62, error 1.80 against 1.84).
# * **The sign is a warning.** Larger particles should settle faster, so the dry rate should fall with AE. It rises. AE is then not a size signal of sea salt here; the models with a high AE differ in other ways. MEC carries the size signal (r -0.8 with the dry rate), but no satellite measures it.
# * **Humidity** near the surface has r -0.51 (8 models) and does not beat the mean. **Surface concentration / burden** works only with 6 models and is not stable.
# * **Across models wet removal does not follow rain** (r 0.20). The next figure shows why.
# * **OSSE.** The split lowers the emission error (1.8 to 1.6 in both groups). We do not use it: the link rests on three models with the TM5 aerosol module. Without them and IFS, AE does not
#   predict the deposition velocity (`SS_LIFETIME_VD.ipynb`, section 3).
#
# So the split is better physics but not yet a better constraint. **The burden is therefore also treated alone (section 9).**

# %%
WD = pd.read_csv(OUT / "comp_wet.csv")
v_, in_ = WD.loc[WD["view"] == "rate at 3 mm/day"], WD.loc[WD["view"] == "inside a model, months only"].set_index("group")
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), constrained_layout=True)
for k, q in enumerate(v_.sort_values("rate", ascending=False).itertuples()):
    x = np.linspace(q.rain_lo, q.rain_hi, 30)
    c = plt.cm.tab20(k)
    axes[0].plot(x, np.exp(q.intercept + q.slope * np.log(x)), color=c, lw=2, label=f"{jc.short_model_name(q.group)} ({q.rate:.2f})")
    axes[1].barh(k, in_.r[q.group], color=c)
axes[0].axvline(3, color="0.6", ls=":")
axes[0].set(yscale="log", xlabel="rain [mm d⁻¹]", ylabel="wet removal rate [d⁻¹]", title="one line per model: all months of the six boxes (rate at 3 mm d⁻¹)")
axes[0].legend(fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
axes[1].set_yticks(range(len(v_)), [jc.short_model_name(m) for m in v_.sort_values("rate", ascending=False).group], fontsize=8)
axes[1].set(xlabel="r of ln rate and ln rain, month to month", title="inside each model")
save_fig(fig, "NB_32_wet_rate_rain.png")

# %% [markdown]
# **What wet removal depends on.** Inside every model the rate follows rain (r 0.56-0.85, month to month). Between models the same 3 mm d⁻¹ removes 0.5 to 1.9 burdens per day, because the schemes differ:
#
# * *IFS* (Rémy et al. 2019): inside clouds = conversion of cloud water to rain × cloud fraction × 0.9 (fixed share of sea salt in droplets; 0.7 for sulfate); below clouds = rain flux × fixed efficiency.
# * *ECHAM-HAM* (Tegen et al. 2019): droplet activation and collisions that depend on wet particle size and cloud type (Croft et al. 2010), and size-dependent washout (Croft et al. 2009).
# * *Wave height* is in neither scheme. It can matter for emission (whitecaps), not for scavenging.
# * In ECHAM 2024-25 the two scavenging scalings explain 21 % and 15 % of the variance of lifetime; the two emission size scalings, which set particle size, explain 53 %.

# %% [markdown]
# ### What the lifetime section shows
#
# * Burden / emission is a real lifetime here: deposition is 94-100 % of emission in the median model of every box (single models 69-115 %).
# * AeroCom lifetimes are 0.3-0.4 d in the windy boxes and 0.6-0.8 d elsewhere, and differ between models by a factor of 3 to 5 (16-84 %).
# * Dry deposition and settling do 63-73 % of the removal in the median model. Rain acts on the smaller part, so rain can only be a weak predictor.
# * That is what we see: r(1/τ, rain) is 0.14-0.42 over AeroCom and not significant in any box. The plane with rain and AE has R² 0.02-0.35 and is not
#   significant either. ECHAM and ICON do not agree on it, and in SIO_DJF ECHAM has the opposite sign.
# * For an unseen model the plane is no better than the median of the other models (error factor 1.77 against 1.74).
# * Lifetime follows MEC only weakly once IFS is dry: r 0.15-0.46 over 18 models, not significant (0.75-0.81 with the IFS mass as reported), leave-one-out factor 1.84 against 1.86.
# * **The lifetime is known within a factor of about 1.8. The burden is the firm result of the chain; the emission carries this extra error.**
#
# * MEC is not a safe replacement. In the OSSE it is slightly worse in the windy boxes (1.8 to 1.9) and slightly better elsewhere (1.9 to 1.8).
# * AE does follow the dry removal rate, as expected, but only without IFS, and it does not hold inside the ensembles (section 5.8).
#
# **Decision: the chain below keeps the rain + AE plane.** In the windy boxes MEC would give 0.20-0.30 d instead of 0.26-0.34 d.

# %% [markdown]
# ## 6. The constraint
#
# The relations are trained on AeroCom and applied to the observations. MEC is the ATom value.

# %%
mec_atom = float(pd.read_csv(OUT / "ss_final_chain.csv").MEC.iloc[0])
OC = pd.DataFrame([dict(region=r, ppe_id=pid, obs=sat, **O.loc[(O.region == r) & (O.obs == sat), ["AODc", "AEc", "precip"]].iloc[0].rename({"AODc": "AOD", "AEc": "AE"}))
                   for pid, sat in fb.PAIR.items() for r in BOXES])
A = sc.attribution(D, OC, mec_obs=mec_atom)                             # train on AeroCom, apply, compare every model
K = A.groupby(["obs", "region"])[["AOD_obs", "AE_obs", "Pr_obs", "f_hat", "AOD_SS_hat", "tau_hat", "MEC_hat", "E_hat"]].first()
K["B_hat"] = K.AOD_SS_hat / K.MEC_hat * 1e3                             # mg m-2
K["E_hat"] *= 86400e6                                                   # mg m-2 d-1
for pid in SETS:
    sat = fb.PAIR[pid]
    K.loc[[(sat, r) for r in BOXES], "B " + NAME[pid]] = D.loc[D.ppe_id == pid].groupby("region").burden.median().reindex(BOXES).to_numpy()
C = pd.read_csv(OUT / "ss_final_chain.csv")                             # stored chain: the same estimate with its Monte Carlo range
C = C.loc[(C.obs_aod == "AOD and AE corrected") & C.set.isin(["AeroCom", "pd2024"])].set_index(["obs", "region"])
K[["B_16", "B_84", "E_16", "E_84"]] = C[["B_lo", "B_hi", "E_lo", "E_hi"]]
display(K.round(3))

# %% [markdown]
# **Constrained burden and the emission that belongs to it.** Vertical lines: burden from SPEXone and POLDER with the 16-84 % range. At a given burden the
# spread of the models in emission is their spread in lifetime (E = B/τ).

# %%
burden_rows = pd.DataFrame([dict(region=r, ppe_id=pid, obs=sat, variable="log_B", raw_mean=np.log10(K.B_hat[sat, r]), homogenized=np.nan,
                                 obs_unc=np.log10(K.B_84[sat, r] / K.B_16[sat, r]) / 2) for pid, sat in fb.PAIR.items() for r in BOXES])
for tag, boxes in GROUPS.items():
    f = fb.density_figure(D, burden_rows, boxes, "log_B", "log_E", OUT / f"NB_13_constrained_burden_{tag}.png",
                          "Sea-salt emission vs burden (vertical: constrained burden)", "sea-salt burden, log10 [mg m⁻²]", NUMBERS, records, f"NB13 {tag}")
    display(Image(str(f)))

# %% [markdown]
# ## 7. Error split
#
# **7.1 Per AeroCom model.** Because $AOD_{SS} = E\,\tau\,MEC$, the errors add up exactly in logarithms and no cross term is left:
#
# $$\ln\frac{AOD_{SS,m}}{AOD_{SS,c}} = \ln\frac{E_m}{E_c} + \ln\frac{\tau_m}{\tau_c} + \ln\frac{MEC_m}{MEC_c}$$
#
# with m the model and c the constrained value. A column of +0.7 means a factor 2 too high, -0.7 a factor 2 too low.

# %%
# columns as joint_constraint._nb_panel (notebook-style stacked columns) expects them; its cross term is zero by construction
R = A.replace([np.inf, -np.inf], np.nan).dropna(subset=["dE", "dtau", "dMEC"])
R = R.rename(columns={"dE": "ln_dE", "dtau": "ln_dT", "dMEC": "ln_dX", "dAOD_SS": "ln_total"}).assign(ln_cross=0.0, ln_pC=0.0)
size = R[["ln_dE", "ln_dT", "ln_dX"]].abs()
R[["ln_pE", "ln_pT", "ln_pX"]] = (100 * size.div(size.sum(axis=1), axis=0)).to_numpy()
print("largest difference between the sum of the parts and the AOD_SS error:", (R[["ln_dE", "ln_dT", "ln_dX"]].sum(axis=1) - R.ln_total).abs().max().round(12))
models = sorted(R.loc[R.ppe_id == "AeroCom", "model"].unique())
fig, axes = plt.subplots(2, 3, figsize=(30, 15), constrained_layout=True)
for ax, r in zip(axes.flat, WINDY + OTHER):
    jc._nb_panel(ax, R.loc[(R.ppe_id == "AeroCom") & (R.region == r)], "ln", "MEC", r, models, "AOD$_{SS}$ error (sum)")
    old = ax.get_legend()
    keep = [(h, t.get_text()) for h, t in zip(old.legend_handles, old.get_texts()) if not t.get_text().startswith("cross")]
    ax.legend(*zip(*keep), loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=10, title="Error components")
    ax.set_ylabel("ln(model / constrained)")
fig.suptitle("AeroCom sea-salt AOD error split into emission, lifetime and MEC (POLDER, ATom MEC)", fontsize=14)
save_fig(fig, "NB_14_error_split_aerocom.png")
display(R.loc[R.ppe_id == "AeroCom"].groupby("region")[["ln_pE", "ln_pT", "ln_pX"]].mean().reindex(BOXES).round(0))

# %% [markdown]
# **7.2 Compensation in the ensembles.** The same split, mean over the members. Columns far above and below zero with a small total mean that errors cancel.
# In the windy boxes the ensembles emit 6-17 times too little, and an MEC that is 4-9 times too high hides it. Their lifetime is 1.3-2.6 times longer than the
# constrained one there. For ICON that is inside the uncertainty of the lifetime (1.8), for ECHAM 2024-25 it is beyond it.

# %%
lnA = A.replace([np.inf, -np.inf], np.nan).dropna(subset=["dE", "dtau", "dMEC"])
ln = lnA.groupby(["ppe_id", "region"])[["dE", "dtau", "dMEC"]].mean()
fig, axes = plt.subplots(1, 4, figsize=(19, 5), sharey=True, constrained_layout=True)
for ax, pid in zip(axes, SETS):
    g = ln.loc[pid].reindex(WINDY + OTHER)
    g.rename(columns={"dE": "emission", "dtau": "lifetime", "dMEC": "MEC"}).plot.bar(stacked=True, ax=ax, color=[NB["E"], NB["tau"], NB["X"]], width=.8, edgecolor="white", legend=pid == SETS[0])
    ax.plot(range(len(g)), g.sum(axis=1), "ko", ms=7)
    ax.axhline(0, color="k", lw=1)
    ax.set(title=f"{NAME[pid]} vs {fb.PAIR[pid]}", xlabel="", ylabel="mean ln(model / constrained)")
fig.suptitle("Compensating errors: emission too low, MEC and lifetime too high (dot: AOD$_{SS}$ error)", fontsize=12)
save_fig(fig, "NB_15_error_split_ln.png")
print("factors, exp(mean ln error)")
display(np.exp(ln).unstack(0).reindex(WINDY + OTHER).round(2))

# %% [markdown]
# **7.3 Sea salt and the rest.** The total AOD error is the sum of the sea-salt error and the error of everything else.

# %%
fig, axes = plt.subplots(1, 4, figsize=(19, 5), sharey=True, constrained_layout=True)
tot = A.groupby(["ppe_id", "region"])[["dAOD_SSabs", "dAOD_rest"]].mean()
for ax, pid in zip(axes, SETS):
    g = tot.loc[pid].reindex(WINDY + OTHER)
    g.rename(columns={"dAOD_SSabs": "sea salt", "dAOD_rest": "rest"}).plot.bar(stacked=True, ax=ax, color=[fcc.SPEC_COL["SS"], fcc.SPEC_COL["SO4"]], width=.8, edgecolor="white", legend=pid == SETS[0])
    ax.plot(range(len(g)), g.sum(axis=1), "ko", ms=7)
    ax.axhline(0, color="k", lw=1)
    ax.set(title=f"{NAME[pid]} vs {fb.PAIR[pid]}", xlabel="", ylabel="mean AOD error")
fig.suptitle("Total AOD error: sea salt and the rest (dot: total)", fontsize=12)
save_fig(fig, "NB_16_error_split_total_aod.png")

# %% [markdown]
# **7.4 Are the errors linked?** Correlation of the ln errors between models, mean of the six boxes. A negative value between
# emission and lifetime means that models with high emission remove the salt faster.

# %%
pairs = {"E and τ": ("dE", "dtau"), "E and MEC": ("dE", "dMEC"), "τ and MEC": ("dtau", "dMEC")}
display(pd.DataFrame({NAME[p]: {k: np.mean([g[a].corr(g[b]) for _, g in lnA.loc[lnA.ppe_id == p].groupby("region")]) for k, (a, b) in pairs.items()} for p in SETS}).round(2))

# %% [markdown]
# ## 8. OSSE: the chain with a known truth
#
# In reality the true burden is unknown. In the observing-system simulation experiment (OSSE) one AeroCom model plays the atmosphere. Members of a perturbed ensemble are not used
# as truth: they are variants of one model, with parameters changed on purpose. We make
# from it the observations the instruments would have seen, hide the model, run the chain, and compare with its true burden.
#
# **8.1 One truth, step by step.** Truth: TM5 in the South Atlantic box.

# %%
REGION, TRUTH, SAT, N = "SAO_SOND", "TM5_AP3-CTRL2016", "POLDER", 4000
rng = np.random.default_rng(1)

# step 1: the truth, and the models that may be used to train the relations (the truth is left out)
box = D.loc[(D.region == REGION) & (D.ppe_id == "AeroCom")]
truth, others = box.loc[box.model == TRUTH].iloc[0], box.loc[box.model != TRUTH]
print(f"truth: AOD {truth.od550aer:.3f}, AE {truth.AE:.2f}, share {truth.f_SS:.2f}, MEC {truth.MEC_SS:.2f} m2/g, tau {truth.tau:.2f} d, "
      f"burden {truth.burden:.1f} mg/m2, emission {truth.E_day:.0f} mg/m2/d")

# %%
# step 2: synthetic observations = truth + the errors found against sun photometers (section 3); rain gets 10 %
s_aod = np.log(T.ratio_hi[SAT] / T.ratio_lo[SAT]) / 3.92
s_ae = (T.ae_bias_hi[SAT] - T.ae_bias_lo[SAT]) / 3.92
aod = truth.od550aer * np.exp(rng.normal(0, s_aod, N))
ae = truth.AE + rng.normal(0, s_ae, N)
rain = truth.precip_x * np.exp(rng.normal(0, .1, N))

# the synthetic aircraft: MEC of the truth only at the places and months of the ATom profiles, flight days resampled
days = xo.truth_mec(S)["AeroCom", TRUTH]                                # per flight day: sum of AOD_SS, sum of burden
pick = rng.integers(0, len(days), (N, len(days)))
mec = days[pick, 0].sum(1) / days[pick, 1].sum(1) / 1e3
print(f"AOD error {s_aod:.0%}, AE error {s_ae:.2f}, MEC at the profiles {np.median(mec):.2f} against {truth.MEC_SS:.2f} m2/g in the box")

# %%
# step 3: train the two relations on the other models
relations = sc.train(others)
print(f"share:    f = {relations['fss']['intercept']:.2f} {relations['fss']['slope']:+.2f} AE          r = {relations['fss']['r']:.2f}, n = {relations['fss']['n']}")
print(f"lifetime: 1/tau = {relations['tau']['A']:.2f} {relations['tau']['alpha']:+.2f} Pr {relations['tau']['beta']:+.2f} AE   R2 = {relations['tau']['r2']:.2f}, n = {relations['tau']['n']}")

# step 4: run the chain on the synthetic observations
share = ss.share(relations, ae)
burden = share * aod / mec                                              # g m-2
tau = ss.tau_of(relations, rain, ae)
emission = burden / tau

# step 5: compare with the truth. ln errors add up: burden = share + AOD - MEC, emission = burden - lifetime
err = pd.Series({"share": np.log(share / truth.f_SS).mean(), "AOD": np.log(aod / truth.od550aer).mean(), "MEC": -np.log(mec / truth.MEC_SS).mean(),
                 "lifetime": -np.log(tau / truth.tau).mean()})
print(f"burden   {np.median(burden) * 1e3:6.1f} mg/m2    true {truth.burden:6.1f}    factor {np.median(burden) * 1e3 / truth.burden:.2f}")
print(f"emission {np.median(emission) * 1e3:6.1f} mg/m2/d  true {truth.E_day:6.1f}    factor {np.median(emission) * 1e3 / truth.E_day:.2f}")
print("ln error per step:", err.round(2).to_dict(), "| sum", round(err.sum(), 2))

# %% [markdown]
# **8.2 All truths.** The same steps for every AeroCom model with the needed output, in all six
# boxes, 40 noise realisations each. `seasalt_exact_osse.osse` runs this; the stored result is read here. First a check that the steps
# above give the same error as the stored run.

# %%
if RERUN_OSSE:
    xo.osse(S, T, xo.tau_error(S))
V = pd.read_parquet(OUT / "osse_runs.parquet")
V = V.loc[V["set"] == "AeroCom"]                                           # [2026-12-18, old: ensemble members as truth] no selection
USED = "chain as used"
u = V.loc[V.case == USED]
one = u.loc[(u.region == REGION) & (u.model == TRUTH)]
print(f"ln error, steps above / stored run: burden {np.log(np.median(burden) * 1e3 / truth.burden):+.2f} / {one.eB.median():+.2f}, "
      f"emission {np.log(np.median(emission) * 1e3 / truth.E_day):+.2f} / {one.eE.median():+.2f}")
print("number of truths:", u.groupby("set").model.nunique().to_dict())

# %% [markdown]
# **Does the estimate follow the truth?** One point per truth (median over the noise). Axes are log10, so a slope of 1 and an intercept
# of 0 is a perfect chain. Burden: the estimate follows the truth. Lifetime: it does not (AeroCom r between -0.6 and +0.4). Emission: this is why the
# estimate hardly ranks the AeroCom models in the windy boxes (r near 0), although its size is right within a factor 1.8.

# %%
P = u.groupby(["region", "set", "model"])[["eB", "eE"]].median().reset_index().rename(columns={"set": "ppe_id"}).merge(D, on=["region", "ppe_id", "model"])
P["true_B"], P["est_B"] = np.log10(P.burden), np.log10(P.burden * np.exp(P.eB))
P["true_E"], P["est_E"] = np.log10(P.E_day), np.log10(P.E_day * np.exp(P.eE))
P["true_tau"], P["est_tau"] = np.log10(P.tau), np.log10(P.tau * np.exp(P.eB - P.eE))      # e_E = e_B - e_tau
fb.LABELS.update(est_B="estimated burden, log10 [mg m⁻²]", est_E="estimated emission, log10 [mg m⁻² d⁻¹]", est_tau="estimated lifetime, log10 [d]")
osse_fits = []
for q, lab in (("B", "burden, log10 [mg m⁻²]"), ("tau", "lifetime, log10 [d]"), ("E", "emission, log10 [mg m⁻² d⁻¹]")):
    for tag, boxes in GROUPS.items():
        f = fb.density_figure(P, OBS, boxes, "true_" + q, "est_" + q, OUT / f"NB_17_osse_{q}_{tag}.png", f"OSSE: estimated against true {lab.split(',')[0]}",
                              "true " + lab, NUMBERS, osse_fits, f"NB17 {q} {tag}")
        display(Image(str(f)))
osse_fits = pd.DataFrame(osse_fits)
display(osse_fits.pivot_table(index=["y", "region"], columns="source", values=["slope", "r"]).round(2))

# %% [markdown]
# **8.3 Error per truth model.** Stacked columns of the ln errors of each step, without noise (perfect-model test, every AeroCom model in
# turn). Burden error = share − MEC. Emission error = burden error − lifetime.

# %%
W = pd.read_csv(OUT / "ver_v1_perfect_model.csv")
W = W.loc[W.set == "AeroCom"].dropna(subset=["e_f", "e_mec", "e_tau", "e_E"])
fig, axes = plt.subplots(2, 3, figsize=(20, 11), sharey=True, constrained_layout=True)
for ax, r in zip(axes.flat, WINDY + OTHER):
    g = W.loc[W.region == r].sort_values("e_E")
    g = g.assign(name=g.model.map(jc.short_model_name), MEC=-g.e_mec, lifetime=-g.e_tau, share=g.e_f).set_index("name")
    g[["share", "MEC", "lifetime"]].plot.bar(stacked=True, ax=ax, color=[SHARE, NB["X"], NB["tau"]], width=.8, edgecolor="white", legend=r == WINDY[0])
    ax.plot(range(len(g)), g.e_E, "ko", ms=6)
    ax.plot(range(len(g)), g.e_B, "kD", mfc="white", ms=6)
    ax.axhline(0, color="k", lw=1)
    ax.set(title=fb.region_title(r), xlabel="", ylabel="ln(estimate / truth)")
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Each AeroCom model as the truth: error per step (dot: emission, open diamond: burden)", fontsize=12)
save_fig(fig, "NB_18_osse_per_model.png")

# %% [markdown]
# **8.4 Which step costs most, with the joint term.** Mean square of the ln error. The columns add up to the total. The joint term
# is twice the covariance: negative when the errors of two steps cancel. For the emission of AeroCom truths, lifetime is the largest term in both groups.

# %%
X = xd.cross(V)
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), constrained_layout=True)
X.index = [f"{NAME.get(s, s)}\n{b}" for s, b in zip(X["set"], X.boxes)]
for ax, cols, total, title in ((axes[0], ["share", "MEC", "AOD", "crossB"], "totalB", "burden"),
                               (axes[1], ["share", "MEC", "AOD", "crossB", "tau", "crossE"], "totalE", "emission")):
    X[cols].rename(columns={"crossB": "joint (share, MEC, AOD)", "tau": "lifetime", "crossE": "joint (burden, lifetime)", "AOD": "satellite AOD"}).plot.bar(
        stacked=True, ax=ax, rot=0, width=.7, edgecolor="white", color=[SHARE, NB["X"], C_AOD, NB["cross"], NB["tau"], "#b8a9c9"][:len(cols)])
    ax.plot(range(len(X)), X[total], "ko", ms=7)
    ax.axhline(0, color="k", lw=1)
    ax.set(title=title, ylabel="mean square ln error")
fig.suptitle("OSSE: contribution of each step to the squared error (dot: total)", fontsize=12)
save_fig(fig, "NB_19_osse_error_terms.png")
display(X.drop(columns=["set", "boxes"]).round(3))

# %% [markdown]
# **8.5 What would help most?** The run is repeated with one input replaced by the truth. Columns: typical error factor in the
# windy boxes (1 = perfect). For the burden: MEC measured in the box, then the share. For the emission: MEC and lifetime.

# %%
gain = np.exp(V.loc[V.region.isin(WINDY)].groupby(["case", "set"])[["eB", "eE"]].agg(ss.rms)).unstack("set").reindex(list(xo.CASES))
fig, axes = plt.subplots(1, 2, figsize=(17, 6), sharey=True, constrained_layout=True)
for ax, q, title in ((axes[0], "eB", "burden"), (axes[1], "eE", "emission")):
    # g = gain[q][["AeroCom", "pd2024", "icon2025"]].iloc[::-1]  # [2026-12-18, old: ensemble members as truth]
    g = gain[q][["AeroCom"]].iloc[::-1]
    (g - 1).rename(columns=NAME).plot.barh(ax=ax, left=1, width=.8, color=["#9aa0a6", fb._style("pd2024")["color"], fb._style("icon2025")["color"]], legend=q == "eB")
    ax.set(title=title, xlabel="typical error factor", ylabel="")
    if q == "eB":
        ax.legend(title=None)
    ax.axvline(1, color="k", lw=1)
fig.suptitle("OSSE: error when one input is perfect (windy boxes)", fontsize=12)
save_fig(fig, "NB_20_osse_perfect_input.png")
display(gain.round(2))

# %% [markdown]
# **8.6 Is the stated uncertainty honest?** Share of truths inside the stated 68 % and 90 % range. Yes: 71-75 % and 90-95 %. This holds
# if the real atmosphere lies within the spread of the AeroCom models; the error was also tuned on these models.

# %%
cov = u.assign(box=np.where(u.region.isin(WINDY), "windy", "other")).groupby(["set", "box"])[["in68B", "in90B", "in68E", "in90E"]].mean()
display(cov.round(2))

# %% [markdown]
# **8.7 Is the chain better than no observations?** The alternative is to take the median of the AeroCom models. Typical error factor,
# perfect-model test.

# %%
W = pd.read_csv(OUT / "ver_v1_perfect_model.csv").query("set == 'AeroCom'").assign(box=lambda d: np.where(d.region.isin(WINDY), "windy", "other"))
W = W.rename(columns={"e_B": "burden, chain", "e_prior": "burden, model median", "e_E": "emission, chain", "e_E_prior": "emission, model median"})
for q in ("burden", "emission"):                                        # same truths for both
    W.loc[W[q + ", chain"].isna(), q + ", model median"] = np.nan
better = np.exp(W.groupby(["set", "box"])[["burden, chain", "burden, model median", "emission, chain", "emission, model median"]].agg(ss.rms))
display(better.round(2))

# %% [markdown]
# ## 9. Burden alone
#
# The burden needs no lifetime: $B = f_{SS}(AE)\cdot AOD / MEC$. The estimates of POLDER, SPEXone, VIIRS and ships are combined per box (`seasalt_burden_only.py`). They share the
# relation f_SS ~ AE and the ATom MEC, so these two errors do not shrink by averaging. The model error splits exactly: ln B = ln AOD + ln share − ln MEC.

# %%
BO = {n: pd.read_csv(OUT / f"burden_{n}.csv") for n in ("combined", "budget", "members", "osse", "models", "ranges")}
BO["osse"] = BO["osse"].loc[BO["osse"]["set"] == "AeroCom"]               # only AeroCom models play the truth
C9 = BO["combined"].set_index("region").reindex(WINDY + OTHER)
display(C9.round(2))
fig, axes = plt.subplots(1, 2, figsize=(19, 6), constrained_layout=True, width_ratios=(1.2, 1))
ax, x, R9 = axes[0], np.arange(len(C9)), BO["ranges"].set_index(["region", "ppe_id"])
ax.bar(x - .36, C9.hi90 - C9.lo90, .16, bottom=C9.lo90, color="#8e24aa", alpha=.3)
ax.bar(x - .36, C9.hi68 - C9.lo68, .16, bottom=C9.lo68, color="#8e24aa", label="observed (16-84 %, light: 5-95 %)")
ax.plot(x - .36, C9.B, "w_", ms=10, mew=2)
for k, p in enumerate(("AeroCom", "pd2010", "pd2024", "icon2025")):
    g = R9.xs(p, level=1).reindex(C9.index)
    c = "0.35" if p == "AeroCom" else fb._style(p)["color"]
    ax.bar(x - .18 + .17 * k, g["0.95"] - g["0.05"], .13, bottom=g["0.05"], color=c, alpha=.3)
    ax.bar(x - .18 + .17 * k, g["0.84"] - g["0.16"], .13, bottom=g["0.16"], color=c, label=NAME[p])
ax.set(yscale="log", ylabel="sea-salt burden [mg m⁻²]", title="observed and modelled burden")
ax.set_xticks(x, [fb.region_title(r).split("(")[0].strip() for r in C9.index], fontsize=8)
ax.legend(ncols=3, fontsize=8)
b9 = BO["budget"].pivot(index="region", columns="term", values="share").reindex(C9.index)[BO["budget"].term.unique()]
b9.index = [fb.region_title(r).split("(")[0].strip() for r in b9.index]
b9.plot.bar(stacked=True, ax=axes[1], color=[C_AOD, SHARE, "#f9d99a", NB["X"]], edgecolor="white", rot=20, width=.75)
axes[1].set(ylabel="share of the variance of ln B", title="what limits the burden", xlabel="")
axes[1].legend(fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(.5, -.17))
save_fig(fig, "NB_25_burden_only.png")

m9 = BO["models"].dropna(subset=["dAOD", "df", "dMEC"])
m9 = m9.assign(box=np.where(m9.region.isin(WINDY), "windy", "other")).groupby(["box", "ppe_id", "region"])[["dAOD", "df", "dMEC", "dB"]].mean().groupby(["box", "ppe_id"]).mean()
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), sharey=True, constrained_layout=True)
for ax, b in zip(axes, ("windy", "other")):
    g = m9.loc[b].reindex(["AeroCom", "pd2010", "pd2024", "icon2025"]).rename(index=NAME)
    g[["dAOD", "df", "dMEC"]].rename(columns=dict(dAOD="total AOD", df="sea-salt share", dMEC="− MEC")).plot.bar(stacked=True, ax=ax, rot=0, width=.7, color=[C_AOD, SHARE, NB["X"]], edgecolor="white", legend=b == "windy")
    ax.plot(range(len(g)), g.dB, "ko", ms=8)
    ax.axhline(0, color="k", lw=1)
    ax.set(title=f"{b} boxes", ylabel="mean ln(model / observed)", xlabel="")
fig.suptitle("Burden error = AOD + share − MEC (dot: total)", fontsize=12)
save_fig(fig, "NB_26_burden_error_split.png")
print("share of the models inside the observed burden range")
display(BO["members"].set_index(["range", "set"]).round(2))
print("OSSE, burden: typical error factor and coverage of the stated range")
display(BO["osse"].set_index(["boxes", "set"]).round(2))

# %% [markdown]
# **Total AOD, the same split in AOD units.** The factors above are exact but not intuitive. Here each error is a step from the observed to the modelled AOD (`seasalt_composition.aod_split`):
#
# $$AOD_m - AOD_o = L\,(\ln\tfrac{E_m}{E_o} + \ln\tfrac{\tau_m}{\tau_o} + \ln\tfrac{MEC_m}{MEC_o}) + (AOD^{rest}_m - AOD^{rest}_o),\quad L = \frac{AOD^{SS}_m - AOD^{SS}_o}{\ln(AOD^{SS}_m/AOD^{SS}_o)}$$
#
# It is the same logarithmic split, weighted with the logarithmic mean, so it stays exact and has no cross term.

# %%
CM = {n: pd.read_csv(OUT / f"comp_{n}.csv") for n in ("models", "median", "aod_split", "joint", "joint_burden", "wet")}
STEP = {"MEC": ("extinction per gram", NB["X"]), "lifetime": ("lifetime", NB["tau"]), "emission": ("emission", NB["E"]), "other aerosol": ("other aerosol", "#b4b4b4")}
fig, axes = plt.subplots(2, 1, figsize=(17, 10), constrained_layout=True)
for ax, (lab, B_) in zip(axes, (("three windiest boxes", WINDY), ("other three boxes", OTHER))):
    q = CM["aod_split"].loc[CM["aod_split"].region.isin(B_)].groupby("ppe_id")[["AOD_obs", *STEP, "AOD_mod", "cancel"]].mean().loc[["AeroCom", "pd2010", "pd2024", "icon2025"]]
    for k, (p, v) in enumerate(q.iterrows()):
        ax.bar(7 * k, v.AOD_obs, .9, color="#8e24aa", label="observed" if not k else None)
        at = v.AOD_obs
        for n_, (c, (t, col)) in enumerate(STEP.items(), 1):
            ax.bar(7 * k + n_, v[c], .9, bottom=at, color=col, label=t if not k else None)
            ax.text(7 * k + n_, max(at, at + v[c]) + .003, f"{v[c]:+.3f}", ha="center", fontsize=8)
            ax.plot([7 * k + n_ - 1.45, 7 * k + n_ + .45], [at, at], color="0.3", lw=.8)
            at += v[c]
        ax.bar(7 * k + 5, v.AOD_mod, .9, color="0.35", label="model" if not k else None)
        ax.text(7 * k + 2.5, 0.004, f"{v.cancel:.0%} of the errors cancel", ha="center", fontsize=9)
    ax.set_xticks(7 * np.arange(4) + 2.5, [NAME[p] for p in q.index], fontsize=11)
    ax.set(title=lab, ylabel="AOD 550 nm", ylim=(0, ax.get_ylim()[1] * 1.12))
axes[0].legend(ncols=6, fontsize=9, loc="upper left")
fig.suptitle("From observed to modelled AOD: mean over members and boxes (AeroCom without GISS-OMA)", fontsize=12)
save_fig(fig, "NB_30_aod_error_steps.png")

# %% [markdown]
# **Reading it.** In the windy boxes the ensembles gain about 0.1 from too much extinction per gram and lose about 0.1 from too little emission. About 80 % of the single errors cancel.
# The net AOD error is small and says little about the sea salt.

# %% [markdown]
# ## 10. What AOD is made of, and sulfate
#
# Components of AOD at 550 nm for every AeroCom model and the ensemble medians. HAM water is shared by κ × volume. Hatched: AeroCom models that archive the components without water.

# %%
PC = {"SS": ("sea salt", "#f2a600"), "SO4": ("sulfate", "#00b894"), "OA": ("organic aerosol", "#f47230"), "BC": ("black carbon", "#257de0"), "DU": ("dust", "#ee7fac"), "other": ("water / other", "#b4b4b4")}
fig, axes = plt.subplots(3, 2, figsize=(22, 19), constrained_layout=True, sharey=True)
for ax, r_ in zip(axes.T.flat, WINDY + OTHER):
    a = CM["models"].query("region == @r_ and ppe_id == 'AeroCom'").fillna(0).sort_values("SS", ascending=False)
    m_ = CM["median"].query("region == @r_ and ppe_id != 'AeroCom'").set_index("ppe_id").loc[["pd2010", "pd2024", "icon2025"]]
    bars = [(jc.short_model_name(x.model), [getattr(x, k) for k in PC], x.water_apart) for x in a.itertuples()] + [None] + [(NAME[p], [v[k] * v.AOD for k in PC], False) for p, v in m_.iterrows()]
    for i_, b_ in enumerate(bars):
        if b_ is None:
            continue
        at = 0
        for (n_, col), v in zip(PC.values(), b_[1]):
            ax.bar(i_, v, .85, bottom=at, color=col, edgecolor="white", lw=.5, hatch="//" if b_[2] else None, label=n_ if not i_ else None)
            at += v
        ax.text(i_, min(at, .292) + .004, f"{b_[1][0] / at:.0%}\n{b_[1][1] / at:.0%}", ha="center", fontsize=7)
    for o_, ls in (("POLDER", "-"), ("SPEXone", "--")):
        ax.axhline(CM["aod_split"].query("region == @r_ and obs == @o_").AOD_obs.iloc[0], color="#8e24aa", ls=ls, label=f"{o_}, corrected")
    ax.set_xticks(range(len(bars)), [b_[0] if b_ else "" for b_ in bars], rotation=60, ha="right", fontsize=8)
    ax.set(title=fb.region_title(r_), ylabel="AOD 550 nm", ylim=(0, .32))
axes[0, 0].legend(ncols=4, fontsize=9)
fig.suptitle("AOD by component; numbers: share of sea salt (top) and sulfate (bottom)", fontsize=13)
save_fig(fig, "NB_31_aod_composition.png")
display(CM["median"].set_index(["region", "ppe_id"])[["AOD", "SS", "SO4", "OA", "BC", "DU", "other"]].round(3))

# %%
print("AeroCom, one model left out: error of the AOD share (rel_AE: error / mean share)")
display(CM["joint"].set_index(["target", "region"])[["mean", "sd", "r", "p", "rms_mean", "rms_AE", "rel_AE"]].round(3))
print("sea-salt share error and burden uncertainty (ln) if the sulfate share were known within so4_error")
display(CM["joint_burden"].assign(so4_error=lambda d: d.so4_error.fillna(-1)).pivot_table(index=["case", "so4_error"], columns="region", values=["rms", "sd_lnB"]).round(3))

# %% [markdown]
# * **Sea salt first, sulfate second.** AeroCom: sea salt 62-77 %, sulfate 14-19 %, together 78-92 %. In the ensembles sulfate is 22-52 % in the windy boxes.
# * **Constrain the two together for AOD.** AE gives their sum within 10-19 %, sea salt alone within 13-29 %, and sulfate alone not at all (55-90 %).
# * **An extra sulfate constraint hardly helps the burden.** Even exact knowledge lowers the windy-box uncertainty from a factor of 1.58 to 1.53; beyond ±30 % it does not help.
#
# **Sulfate in detail**
#
# SO4 scatters light but its mass and deposition are small (`seasalt_so4.py`). HAM water is shared by κ × volume. Three questions: how much SO4 is there, does it bias the share relation,
# and does it matter for dry deposition?

# %%
S4 = {n: pd.read_csv(OUT / f"so4_{n}.csv") for n in ("shares", "leak", "scale", "dry")}
fig, axes = plt.subplots(1, 3, figsize=(20, 5.5), constrained_layout=True)
for ax, (c4, cs, t) in zip(axes, (("f_SO4", "f_SS", "share of AOD"), ("b_SO4", None, "SO4 / (SO4 + sea salt), burden"), ("d_SO4", None, "SO4 / (SO4 + sea salt), deposition (AeroCom)"))):
    g = S4["shares"].loc[S4["shares"].region.isin(BOXES)].copy()
    g = g.pivot(index="region", columns="ppe_id", values=c4).reindex(WINDY + OTHER)[["AeroCom", "pd2010", "pd2024", "icon2025"]].dropna(axis=1, how="all")
    g.index = [fb.region_title(r).split("(")[0].strip() for r in g.index]
    g.rename(columns=NAME).plot.bar(ax=ax, rot=25, width=.8, color=["0.35"] + [fb._style(p)["color"] for p in g.columns[1:]], legend=c4 == "f_SO4")
    ax.set(title="SO4 " + t if cs else t, xlabel="", ylim=(0, .65))
save_fig(fig, "NB_27_so4_share.png")
print("residual of the share relation against the SO4 share (AeroCom, leave-one-out)")
display(S4["leak"].set_index("region").round(2))
print("retrieved sea-salt AOD when SO4 is halved or doubled and sea salt stays the same (1 = not disturbed; AE of SO4 1.7)")
display(S4["scale"].query("so4_ae == 1.7").pivot_table(index=["set", "factor"], columns="region", values="dAODss")[WINDY + OTHER].round(2))
print("dry fraction of removal, AeroCom models that report all four fluxes")
display(S4["shares"].query("ppe_id == 'AeroCom'").set_index("region")[["dry_SS", "dry_SO4", "dry_both"]].round(2))

# %% [markdown]
# * **AOD: SO4 matters.** 10-20 % in AeroCom, but 20-50 % in the ensembles over the windy boxes, up to half in ICON. Part of this is because they have too little salt.
# * **Deposition: it does not.** SO4 is about 1 % of the deposited mass, so "sulfate + sea salt" dry fraction is the sea-salt one (0.72 against 0.73). SO4 alone is removed by rain (dry 0.08).
# * **Share relation: robust for the mean, not for single models.** Doubling SO4 moves the retrieved sea-salt AOD by -5 to +2 % in AeroCom and by up to 10 % in the ensembles, because AE rises with it.
#   This depends on the AE of SO4 itself; for 1.3-2.1 the range is -13 to +7 % in AeroCom, and -38 to +24 % in ICON.
# * The models with more SO4 do lie below the relation (r -0.5 to -0.7). Part of that is arithmetic: a larger SO4 share leaves less for sea salt.

# %% [markdown]
# ## 11. Sea salt and smoke together
#
# Two boxes with about equal sea salt and smoke: South-east Atlantic 15-25°S (Aug-Oct) and South-west Atlantic 25-40°S (Aug-Sep). Idea: AE separates coarse from fine, 1−SSA
# separates smoke from the rest, so both together should split the AOD (`smoke_salt_split.py`).

# %%
SM = {n: pd.read_csv(OUT / f"smoke_{n}.csv") for n in ("points", "loo", "osse", "applied", "physical")}
pts = SM["points"].rename(columns=dict(oms="1-SSA", AE="AE_440_550"))
fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
for i, r in enumerate(("SMOKE_SEA", "SMOKE_SWA")):
    for ax, (c, y, lab) in zip(axes[i], (("AE_440_550", "f_SS", "sea-salt share of AOD"), ("1-SSA", "f_BB", "smoke (BC + OA) share of AOD"))):
        for p in ("pd2010", "pd2024", "icon2025"):
            g = pts.loc[(pts.region == r) & (pts.ppe_id == p), [c, y]].dropna()
            col = fb._style(p)["color"]                              # same density style as figure_book.density_figure
            X, Y = np.meshgrid(np.linspace(*g[c].quantile([0, 1]), 80), np.linspace(*g[y].quantile([0, 1]), 80))
            Z = gaussian_kde(g.T.to_numpy())(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
            lev = np.quantile(gaussian_kde(g.T.to_numpy())(g.T.to_numpy()), [.1, .5, .8]).tolist() + [Z.max() * 1.01]
            ax.contourf(X, Y, Z, levels=lev, colors=[matplotlib.colors.to_rgba(col, a) for a in (.12, .25, .4)])
            ax.contour(X, Y, Z, levels=lev, colors=col, linewidths=.9)
            ax.plot([], [], color=col, label=NAME[p])
        g = pts.loc[(pts.region == r) & (pts.ppe_id == "AeroCom"), [c, y]].dropna()
        st = fb.stats(g[c], g[y])
        ax.scatter(g[c], g[y], marker="D", s=40, facecolors="white", edgecolors="k", zorder=5, label="AeroCom")
        xx = np.array([g[c].min(), g[c].max()])
        ax.plot(xx, st["slope"] * xx + st["intercept"], "k")
        for o in SM["applied"].loc[(SM["applied"].region == r)].drop_duplicates("obs").itertuples():
            ax.axvline(o.AE if c.startswith("AE") else o.oms, color="#8e24aa", ls="-" if o.obs == "POLDER" else "--", label=o.obs)
        ax.set(title=f"{'SE' if r.endswith('SEA') else 'SW'} Atlantic: r = {st['r']:.2f}, p = {st['p']:.2f}, n = {len(g)}", xlabel=fb.LABELS.get(c, c), ylabel=lab, ylim=(0, 1))
axes[0, 0].legend(fontsize=8)
save_fig(fig, "NB_28_smoke_salt_split.png")
print("leave-one-out error of the share, AeroCom")
display(SM["loo"].pivot_table(index=["region", "target"], columns="predictor", values="rms", sort=False).round(3))
print("absorption closure f_BB = (1-SSA) / (1-SSA of smoke): error factor with the modelled and with a measured smoke absorption (20 % error)")
display(SM["physical"].set_index(["region", "set"])[["n", "oms_bb", "lo", "hi", "median BB", "known BB", "median SS", "known SS"]].round(2))

# %% [markdown]
# * **As a regression over AeroCom it does not work.** Adding 1−SSA to AE does not lower the error (0.127 against 0.124 for sea salt in the SE Atlantic; worse than the plain median in the SW).
# * **Why.** 1−SSA follows how strongly the smoke absorbs at least as much as how much smoke there is. 1−SSA of smoke is 0.09-0.28 in AeroCom and 0.2-0.6 in the ensembles.
# * **What would make it work.** A measured 1−SSA of smoke would fix the smoke AOD; its error then equals the error of that measurement. The sea-salt part stays uncertain by 1.5-2, because SO4 and the
#   rest also fill the remainder. This is the same idea as ATom MEC for sea salt, so smoke flights over this region are the place to look.

# %% [markdown]
# ## 12. VIIRS, satellite by satellite
#
# Level 2 ocean retrievals of SNPP, NOAA-20 and NOAA-21 on the same ship and island days as SPEXone (`get_viirs_l2.py`, `viirs_l2_check.py`).

# %%
VQ, VP = pd.read_csv(OUT / "viirs_l2_stats.csv"), pd.read_csv(OUT / "viirs_l2_pairs.csv")
display(VQ.set_index(["sat", "sample"])[["n", "groups", "ref", "bias", "ratio", "ratio_lo", "ratio_hi", "ratio_median", "r", "ae_bias", "ae_bias_lo", "ae_bias_hi"]].round(3))
display(VP.round(3))
g = VQ.loc[VQ["sample"].isin(["ships", "islands", "equal weight per site"]) & VQ.sat.str.startswith(("SNPP", "NOAA"))]
fig, axes = plt.subplots(1, 2, figsize=(17, 5), constrained_layout=True)
for ax, (v, lo, hi, ref, t) in zip(axes, (("ratio", "ratio_lo", "ratio_hi", 1, "AOD, VIIRS / photometer"), ("ae_bias", "ae_bias_lo", "ae_bias_hi", 0, "AE 550-865 nm, VIIRS − photometer"))):
    for k, (smp, h) in enumerate(g.groupby("sample", sort=False)):
        x = h.sat.map({s_: i for i, s_ in enumerate(sorted(g.sat.unique()))}) + .2 * (k - 1)
        ax.errorbar(x, h[v], [h[v] - h[lo], h[hi] - h[v]], fmt="o", capsize=3, ms=8, color=["#00796b", "#c8a165", "k"][k], label=smp)
    ax.axhline(ref, color="k", lw=.8)
    ax.set_xticks(range(g.sat.nunique()), sorted(g.sat.unique()))
    ax.set(title=t)
axes[0].legend()
save_fig(fig, "NB_29_viirs_per_satellite.png")

# %% [markdown]
# * **Each satellite has its own bias.** With equal weight per site SNPP reads 38 % high, NOAA-20 25 % and NOAA-21 22 %. On the same days NOAA-21 is 15 % below SNPP and 3 % below NOAA-20; its AE is 0.11 lower.
# * **Not a version effect.** NOAA-20 in versions 2.0 and 2.1 differs by less than 1 % in AOD (AE by 0.05).
# * **Corrected one by one they agree** within 4-8 % in the boxes (8-9 % before). The burden is 22-29 mg m⁻², above the other estimates in the windy boxes and inside their range elsewhere.
# * **La Réunion** reads twice too high on SPEXone and all VIIRS satellites, but not on POLDER 2010. Without it the SPEXone AOD ratio is 1.19 instead of 1.32 and its burden 11 % higher.
# * About 650 matches per satellite against 55 for SPEXone, so the bias is better known. The burden error hardly shrinks, because the share relation and the MEC dominate it.

# %% [markdown]
# ## 13. Summary
#
# 1. **Regions.** Aggregation from the NetCDF files and the stored tables agree within 1 % for AOD, burden and emission.
# 2. **Burden.** AE separates sea salt from the rest of the AOD (r -0.47 to -0.85 over AeroCom). With the ATom MEC this gives 14-26 mg m⁻² from POLDER and
#    17-27 mg m⁻² from SPEXone. The ensembles have 3-8 times less in the windy boxes.
# 3. **Lifetime.** Rain and AE do not predict it across models. It is known within a factor of about 1.8. Dry deposition and settling do most of the removal.
# 4. **Error split.** In the ensembles low emission is hidden by high MEC. In AeroCom MEC is the largest part in the windy boxes (40-43 %) and lifetime elsewhere
#    (41-42 %).
# 5. **OSSE.** With a known truth (AeroCom, windy boxes) the chain finds the burden within a factor 1.5 and the emission within 1.8. For the burden it is always better than
#    the model median. For the emission the model median is slightly closer (1.5 against 1.7), because of the lifetime.
# 6. **What would help.** Burden: MEC measured in the region, then a better share. Emission: a lifetime constraint. Better satellite AOD would not help.
#
# 7. **IFS.** Its sea salt is converted from 80 % humidity to dry mass (factor 4.29, CAMEO D1.6 Table 3 as radius growth; Rémy et al. give 4.3). Observed burden, lifetime and emission do not change; the AeroCom spread becomes smaller.
# 8. **AOD** (sections 7, 10). Sea salt is 62-77 % and sulfate 14-19 % of the AOD in AeroCom. In the ensembles about 80 % of the single AOD errors cancel in the windy boxes.
# 9. **Burden alone** (section 9) is the headline: it needs no lifetime. SO4 (section 10) does not disturb it much for AeroCom-like aerosol.
#
# **Tested, not used.** MEC as lifetime predictor (5.7); dry and wet removal with separate predictors (5.8); AE with 1−SSA to split sea salt and smoke (11).
#
# **Open.** Was the IFS CY42R1 file already dry? A question for the IFS aerosol team.

# %%
pd.DataFrame(records).to_csv(OUT / "nb_density_fits.csv", index=False)
print(*sorted(p.name for p in OUT.glob("NB_*.png")), sep="\n")
