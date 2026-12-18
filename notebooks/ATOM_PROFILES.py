# %% [markdown]
# # ATom vertical profiles, step by step from the downloaded files
#
# This notebook needs **only the two data files as downloaded**. Every number is calculated in a cell you can read.
#
# **To run it**
# 1. Download the two files from https://doi.org/10.3334/ORNLDAAC/2111 (version 2.2; a free NASA Earthdata login is needed).
# 2. Put them in the same folder as this notebook, or set `DATA` in the first cell to their folder.
# 3. `pip install numpy pandas xarray netCDF4 matplotlib jupyter`
# 4. Run all cells. It takes one to three minutes; 8 GB of memory is enough. No internet is needed. The figures are also saved in `figures_ATom`.
#
# | File | Content |
# |---|---|
# | `ATom_60s_aerosol_data.nc` (146 MB) | one value per minute of flight: particle sizes by type, mass, extinction, CCN |
# | `ATom_aerosol_profiles.nc` (8 MB) | the same data averaged over 1 km layers for each climb or descent; also extinction by type |
#
# **What is measured, what is calculated**
#
# | Quantity | Origin | Checked here |
# |---|---|---|
# | Particle number by size | measured (counters, optical sizes) | – |
# | Type of particle (sea salt, sulfate/organic, smoke, dust) | measured on single particles, multiplied with the sizes | step 2 |
# | Sea-salt mass | **calculated**: volume × 1.8 g cm⁻³ | step 3 |
# | Sulfate mass | measured composition (mass spectrometers) combined with the sizes | taken from the file |
# | Size of the wet particles | **calculated** from measured humidity and hygroscopicity | step 4 |
# | Extinction | **calculated** with Mie theory; the total was compared with an optical instrument by the ATom team | step 5 |
# | Layer means | average of the minutes in each kilometre | step 6 |
# | Column, AOD, extinction per gram | sum over the layers | steps 7 and 8 |
# | CCN | **calculated** from sizes and composition | step 10 |
#
# **Papers:** Brock et al. 2021 (https://acp.copernicus.org/articles/21/15023/2021/), Brock et al. 2019 (https://amt.copernicus.org/articles/12/3081/2019/),
# Murphy et al. 2019 (https://acp.copernicus.org/articles/19/4093/2019/).

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from IPython.display import display
from matplotlib.path import Path as Outline

pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 100)
np.seterr(all="ignore")
warnings.filterwarnings("ignore", message="All-NaN slice|Mean of empty slice")

DATA = None                                                          # folder with the two files; None = look in the usual places
FILES = ("ATom_60s_aerosol_data.nc", "ATom_aerosol_profiles.nc")
here = Path.cwd()
places = [Path(DATA)] if DATA else [here, here / "Data/ATom", here.parent / "Data/ATom"]
found = [p for p in places if all((p / f).exists() for f in FILES)]
if not found:
    raise FileNotFoundError(f"{FILES} not found in {[str(p) for p in places]}. Download them from https://doi.org/10.3334/ORNLDAAC/2111 and set DATA.")
FIG = here.parent / "figure/seasalt_constraint"                      # the project folder, if this runs inside the project
if not FIG.exists():
    FIG = here / "figures_ATom"
    FIG.mkdir(exist_ok=True)
minute = xr.open_dataset(found[0] / FILES[0], decode_times=False)
profile = xr.open_dataset(found[0] / FILES[1], decode_times=False)
print("60 s file:    ", dict(minute.sizes))
print("profiles file:", dict(profile.sizes))
display(pd.DataFrame([(v, minute[v].attrs.get("units"), minute[v].attrs.get("long_name")) for v in
                      ("dndlogd", "SS_dndlogd", "SS_dndlogd_ambRH", "SS_fine_calc", "SS_coarse_calc", "sulfate_fine_calc", "ext_ambRHPT", "RHw_DLH", "CCN_020", "kappa_ams")], columns=["variable", "unit", "name in the file"]))

COL = {"sea salt, coarse": "#1f5fa8", "sea salt, fine": "#6baed6", "sulfate": "#d62728", "sea salt": "#1f5fa8", "sulfate and organics": "#e8743b", "biomass burning": "#8c564b", "dust": "#c9a227", "other": "0.7"}

# %% [markdown]
# ## Step 1. Position, time and air density
#
# * Time is in seconds since 1 January 1904.
# * Number and mass are given for **standard air** (0 °C, 1013 hPa). Extinction is given for the **real air** around the aircraft. To combine them, mass is multiplied with
#
# $$\frac{\rho_{real}}{\rho_{standard}} = \frac{p}{1013.25}\cdot\frac{273.15}{T}$$

# %%
time = minute.DateTime_UTC.values                                   # s since 1904
lat, lon = minute.latitude.values, minute.longitude.values
z = minute.gps_altitude.values / 1000                                # km
RH = minute.RHw_DLH.values                                           # %
density = (minute.ambient_pressure / 1013.25 * 273.15 / minute.ambient_temperature).values
date = pd.Timestamp("1904-01-01") + pd.to_timedelta(time, unit="s")

fig, axes = plt.subplots(1, 2, figsize=(16, 4.5), width_ratios=[1, 1.4], constrained_layout=True)
axes[0].scatter((lon + 180) % 360 - 180, lat, s=1, c=z, cmap="viridis")
axes[0].axhspan(-62, -8, color="#8e24aa", alpha=.12)
axes[0].set(xlabel="longitude", ylabel="latitude", title="All flights (bright = high altitude); shaded: 62-8°S, used here", xlim=(-180, 180), ylim=(-90, 90))
one_day = date.normalize() == pd.Timestamp("2017-10-14")
axes[1].plot(date[one_day], z[one_day], "k.-", ms=3, lw=.8)
axes[1].set(xlabel="time (UTC)", ylabel="altitude [km]", title="One flight day, 14 October 2017: each climb and each descent is one profile")
axes[1].tick_params(axis="x", labelsize=8)
fig.savefig(FIG / "NB6_S1_flights.png", dpi=200)
plt.show()
print("density factor: surface %.2f, 5 km %.2f, 11 km %.2f" % tuple(np.nanmedian(density[(z > a) & (z < b)]) for a, b in ((0, .5), (4.5, 5.5), (10.5, 11.5))))

# %% [markdown]
# ## Step 2. Particle sizes by type
#
# `SS_dndlogd` is the number of sea-salt particles per cm³ and per unit of log10(diameter). Number in a size bin = value × bin width.
# The bins are 0.05 wide below 1 µm and 0.1 wide above. The sum over all types gives the total again.

# %%
D = minute.Diameter.values.astype(float)                             # dry diameter, um
width = np.gradient(np.log10(D))                                     # bin width in log10
width[D < 1] = .05                                                   # the last fine bin is complete; np.gradient halves it


def sizes(name):
    """dN/dlogD of one particle type, (minute, size); empty bins are zero."""
    return np.nan_to_num(minute[name].values.astype(float))


TYPES = {"sea salt": "SS", "sulfate and organics": "sulf_org", "biomass burning": "BB", "dust": "dust", "alkali salts": "alk", "meteoritic": "meteoritic", "elemental carbon": "EC", "combustion": "comb"}
dry = {k: sizes(v + "_dndlogd") for k, v in TYPES.items()}
total = sizes("dndlogd")
coarse_ok = np.isfinite(minute.SS_coarse_calc.values)               # minutes with a coarse-mode measurement
k = coarse_ok & (total.sum(1) > 0)
print("sum of all types / total number, median: %.4f" % np.median((sum(dry.values())[k] * width).sum(1) / (total[k] * width).sum(1)))

low = k & (z < 1) & (lat > -62) & (lat < -8)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
for name in ("sea salt", "sulfate and organics", "biomass burning"):
    n = dry[name][low].mean(0)
    axes[0].plot(D, n, color=COL[name], lw=2, label=name)
    axes[1].plot(D, n * np.pi / 6 * D**3, color=COL[name], lw=2, label=name)
axes[0].plot(D, total[low].mean(0), "k:", label="all particles")
axes[0].set(xscale="log", yscale="log", ylim=(1e-3, 1e3), xlim=(.01, 30), xlabel="dry diameter [µm]", ylabel="dN / dlog10 D [cm⁻³]", title="Number: small particles, sulfate and smoke")
axes[1].set(xscale="log", xlim=(.01, 30), xlabel="dry diameter [µm]", ylabel="dV / dlog10 D [µm³ cm⁻³]", title="Volume (= mass): large particles, sea salt")
for ax in axes:
    ax.axvline(1, color="0.5", lw=1, ls="--")
    ax.legend(fontsize=9)
fig.suptitle(f"Mean of {low.sum()} minutes below 1 km, 62-8°S (dashed: border between fine and coarse)", fontsize=12)
fig.savefig(FIG / "NB6_S2_sizes.png", dpi=200)
plt.show()

# %% [markdown]
# ## Step 3. Sea-salt mass, fine and coarse
#
# $$M = \rho \sum_i \frac{\pi}{6} D_i^3 \, N_i \qquad \text{fine: } D < 1\ \mu m, \quad \text{coarse: } D > 1\ \mu m$$
#
# We calculate the volume and divide the mass in the file by it. That shows which density the ATom team used.

# %%
volume = {"fine": (dry["sea salt"] * width * np.pi / 6 * D**3)[:, D < 1].sum(1), "coarse": (dry["sea salt"] * width * np.pi / 6 * D**3)[:, D > 1].sum(1)}   # um3 cm-3
in_file = {"fine": minute.SS_fine_calc.values, "coarse": minute.SS_coarse_calc.values}                                                                     # ug m-3
for q in ("fine", "coarse"):
    i = coarse_ok & (in_file[q] > .05)
    print(f"sea salt, {q:6s}: mass in the file / volume = %.2f g cm-3 (5-95 %%: %.2f-%.2f, {i.sum()} minutes)" % tuple(np.percentile(in_file[q][i] / volume[q][i], [50, 5, 95])))
RHO_FILE = 1.8

# %% [markdown]
# * **The sea-salt mass is the measured volume times 1.8 g cm⁻³.** This density is an assumption in the data. Pure dry NaCl has 2.17, and step 8 shows what that would change.
# * Sulfate cannot be repeated this way. Its particles also contain organics, and the split comes from the mass spectrometers. We take `sulfate_fine_calc` and `sulfate_coarse_calc` from the file.
#
# ## Step 4. Water: from dry to wet size
#
# The file has the sizes a second time, at the humidity of the air (`..._ambRH`). The volume ratio gives the growth and the hygroscopicity κ:
#
# $$g = \left(\frac{V_{wet}}{V_{dry}}\right)^{1/3}, \qquad \kappa = (g^3 - 1)\,\frac{1 - RH}{RH}$$

# %%
wet = {k: sizes(v + "_dndlogd_ambRH") for k, v in TYPES.items() if k != "combustion"}
V = lambda n: (n * D**3 * width).sum(1)                              # volume up to a constant
rows = []
for name in ("sea salt", "sulfate and organics"):
    for a, b in ((30, 50), (50, 70), (70, 80), (80, 90)):
        i = coarse_ok & (RH >= a) & (RH < b) & (V(dry[name]) > .02)
        g3, h = V(wet[name])[i] / V(dry[name])[i], RH[i] / 100
        rows.append({"type": name, "RH": f"{a}-{b} %", "growth of the diameter": np.median(g3 ** (1 / 3)), "kappa": np.median((g3 - 1) * (1 - h) / h), "minutes": i.sum()})
display(pd.DataFrame(rows).pivot(index="RH", columns="type", values=["growth of the diameter", "kappa"]).round(2))

# %% [markdown]
# At 70 to 80 % humidity a sea-salt particle is about 1.6 times wider than when dry, so three quarters of its volume is water. Sulfate with organics takes up less.
#
# ## Step 5. Extinction with Mie theory
#
# $$\sigma_{ext} = \sum_i Q_{ext}(D_i, m)\,\frac{\pi}{4} D_i^2\, N_i$$
#
# $Q_{ext}$ is the extinction efficiency of a sphere, $m$ its refractive index at 550 nm. We use 1.52 for dry matter and 1.333 for water and mix them by volume. The ATom team uses a value per
# substance and also treats absorption, so small differences are expected.

# %%
def q_ext(x, m):
    """Extinction efficiency of a sphere (Bohren and Huffman); x = pi D / wavelength."""
    nmax = int(x + 4 * x ** (1 / 3) + 2)
    nmx = int(max(nmax, abs(m * x)) + 15)
    d = np.zeros(nmx + 1, complex)
    for n in range(nmx, 0, -1):
        d[n - 1] = n / (m * x) - 1 / (d[n] + n / (m * x))
    p0, p1, c0, c1, q = np.cos(x), np.sin(x), -np.sin(x), np.cos(x), 0.0
    for n in range(1, nmax + 1):
        psi, chi = (2 * n - 1) / x * p1 - p0, (2 * n - 1) / x * c1 - c0
        xi, xi1 = complex(psi, -chi), complex(p1, -c1)
        a = ((d[n] / m + n / x) * psi - p1) / ((d[n] / m + n / x) * xi - xi1)
        b = ((m * d[n] + n / x) * psi - p1) / ((m * d[n] + n / x) * xi - xi1)
        q += (2 * n + 1) * (a + b).real
        p0, p1, c0, c1 = p1, psi, c1, chi
    return 2 / x**2 * q


L550 = int(np.argmin(abs(minute.Wavelength.values - .55)))           # 550 nm
WATER = np.linspace(0, .95, 20)                                      # volume share of water
Q = np.array([[q_ext(np.pi * d / .55, 1.333 * w + 1.52 * (1 - w)) for d in D] for w in WATER])


def extinction(n_dry, n_wet):
    """Extinction of the wet particles in real air [Mm-1]."""
    w = np.clip(1 - V(n_dry) / np.maximum(V(n_wet), 1e-30), 0, .95)
    j = np.clip((w / .05).astype(int), 0, 18)
    f = (w / .05 - j)[:, None]
    q = Q[j] * (1 - f) + Q[j + 1] * f                                # efficiency for this share of water
    return (q * np.pi / 4 * D**2 * n_wet * width).sum(1) * density   # cm-3 um2 = 1e-6 m-1 = Mm-1


ext_type = {k: extinction(dry[k], wet[k]) for k in wet}
ext_ours = sum(ext_type.values())
ext_file = minute.ext_ambRHPT.values[:, L550] * 1e6                  # m-1 to Mm-1
ok = coarse_ok & (ext_file > .3) & (ext_ours > 0)
salty = ok & (ext_type["sea salt"] > .6 * ext_ours)
for t, i in (("all minutes", ok), ("minutes dominated by sea salt", salty)):
    print(f"{t}: file / our Mie calculation, median %.3f (5-95 %%: %.2f-%.2f), n = {i.sum()}" % tuple(np.percentile(ext_file[i] / ext_ours[i], [50, 5, 95])))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
for w, c in ((0, "0.5"), (12, "#4292c6")):
    axes[0].plot(D, Q[w], color=c, lw=2, label=f"{100 * WATER[w]:.0f} % water")
axes[0].set(xscale="log", xlim=(.05, 30), xlabel="diameter [µm]", ylabel="$Q_{ext}$ at 550 nm", title="Extinction efficiency")
axes[0].legend(fontsize=9)
h = axes[1].hexbin(np.log10(ext_ours[ok]), np.log10(ext_file[ok]), gridsize=60, bins="log", cmap="Blues", mincnt=1)
axes[1].plot([-.5, 2.5], [-.5, 2.5], "k-", lw=1)
axes[1].set(xlabel="our calculation, log10 [Mm⁻¹]", ylabel="file, log10 [Mm⁻¹]", title="Total extinction, one minute each")
fig.colorbar(h, ax=axes[1], label="minutes")
fig.savefig(FIG / "NB6_S3_mie_check.png", dpi=200)
plt.show()

# %% [markdown]
# **Our calculation repeats the extinction in the file,** within 1 % where sea salt dominates and within 3 % overall (medians).
#
# ## Step 6. From minutes to a profile
#
# The profiles file gives start and end time of each climb or descent. We take the minutes in between, sort them into layers of 1 km and average. The aircraft climbs about 450 m per minute,
# so **a layer holds only about two minutes**.

# %%
start = np.minimum(profile.Start_Date_Time_UTC.values, profile.End_Date_Time_UTC.values)
end = np.maximum(profile.Start_Date_Time_UTC.values, profile.End_Date_Time_UTC.values)
NP, NL = len(start), profile.sizes["mid_altitude"]
ZMID = profile.mid_altitude.values / 1000


def layer_mean(x):
    """Mean of the minutes in each 1 km layer of each profile, (profile, layer)."""
    out = np.full((NP, NL), np.nan)
    for i in range(NP):
        m = (time >= start[i]) & (time <= end[i]) & np.isfinite(x)
        for j in range(NL):
            q = m & (z >= j) & (z < j + 1)
            if q.any():
                out[i, j] = x[q].mean()
    return out


ext_p = lambda name: profile[name].values[..., L550] * 1e6           # extinction at 550 nm, Mm-1
pairs = {"total extinction": (ext_file, ext_p("ext_ambRH")), "sea-salt extinction (our Mie)": (ext_type["sea salt"], ext_p("ext_sea_salt_ambRH")),
         "sea salt, coarse": (minute.SS_coarse_calc.values, profile.Sea_Salt_coarse.values), "sea salt, fine": (minute.SS_fine_calc.values, profile.Sea_Salt_fine.values),
         "sulfate, fine": (minute.sulfate_fine_calc.values, profile.Sulfate_fine.values)}
rows = []
for name, (x, y) in pairs.items():
    m = layer_mean(np.where(np.isfinite(x), x, np.nan))
    i = (m > 0) & (y > 0)
    rows.append([name, i.sum(), *np.percentile((m / y)[i], [50, 25, 75, 5, 95])])
display(pd.DataFrame(rows, columns=["quantity", "layers", "our mean / file, median", "25 %", "75 %", "5 %", "95 %"]).round(3))

# %% [markdown]
# **The layer means in the file are plain averages of the minutes** (median ratio 1.00 for all values taken from the 60 s file). The small spread comes from minutes at the edge of a layer.
# From here we use the layer values of the file, because only that file has the extinction by type.
#
# One real profile:

# %%
P = int(np.argmin(abs(profile.Mid_Date_Time_UTC.values - (pd.Timestamp("2017-10-14 13:29:45") - pd.Timestamp("1904-01-01")).total_seconds())))
inside = (time >= start[P]) & (time <= end[P])
dens_p = (profile.ambient_pressure / 1013.25 * 273.15 / profile.ambient_temperature).values
fig, axes = plt.subplots(1, 4, figsize=(17, 5.2), sharey=True, constrained_layout=True)
for ax, x, y, c, t, u in zip(axes, (ext_file, minute.SS_coarse_calc.values * density, minute.SS_fine_calc.values * density, minute.sulfate_fine_calc.values * density),
                             (ext_p("ext_ambRH")[P], (profile.Sea_Salt_coarse.values * dens_p)[P], (profile.Sea_Salt_fine.values * dens_p)[P], (profile.Sulfate_fine.values * dens_p)[P]),
                             ("k", COL["sea salt, coarse"], COL["sea salt, fine"], COL["sulfate"]), ("Total extinction, 550 nm", "Sea salt, coarse", "Sea salt, fine", "Sulfate, fine"), ("Mm⁻¹", *["µg m⁻³"] * 3)):
    i = inside & (x > 0)
    ax.scatter(x[i], z[i], s=22, color=c, alpha=.45, label="one minute")
    ax.stairs(y, np.arange(NL + 1), orientation="horizontal", baseline=None, color=c, lw=2.5, label="layer mean in the file")
    ax.set(xscale="log", xlabel=u, title=t, ylim=(0, 12))
    ax.grid(alpha=.25)
axes[0].set_ylabel("altitude [km]")
axes[0].legend(fontsize=9)
fig.suptitle(f"One profile: 14 October 2017, {abs(profile.mid_latitude.values[P]):.0f}°S", fontsize=12)
fig.savefig(FIG / "NB6_01_one_profile.png", dpi=200)
plt.show()

# %% [markdown]
# ## Step 7. Which profiles are used
#
# The first cell holds the coastlines between 63 and 7°S (Natural Earth, 1:110 million, public domain), so that nothing has to be downloaded. Numbers are longitude,latitude in tenths of a degree.

# %%
COAST = """
-664,-545 -650,-547 -655,-552 -664,-552 -670,-549 -673,-553 -681,-556 -692,-555 -700,-552 -710,-551 -723,-545 -733,-540 -747,-528 -738,-530 -724,-537 -711,-541 -706,-536 -703,-529 -693,-525
-686,-526 -686,-526 -682,-531 -677,-538 -664,-545 ; -577,-516 -580,-519 -594,-522 -599,-519 -607,-523 -612,-519 -600,-513 -591,-515 -586,-511 -577,-516 ; 687,-498 687,-492 689,-488 689,-486
696,-489 705,-491 706,-493 703,-497 687,-498 ; 1464,-411 1469,-410 1477,-408 1483,-409 1484,-421 1480,-424 1479,-432 1476,-429 1469,-436 1467,-436 1460,-435 1454,-427 1453,-420 1447,-412
1447,-407 1454,-408 1464,-411 ; 1732,-413 1740,-409 1742,-413 1742,-418 1739,-422 1732,-430 1727,-434 1731,-439 1723,-439 1715,-442 1712,-449 1706,-459 1698,-464 1693,-466 1684,-466
1678,-463 1667,-462 1665,-459 1670,-451 1683,-441 1689,-439 1697,-436 1705,-430 1711,-425 1716,-418 1719,-415 1721,-410 1728,-405 1730,-409 1732,-413 ; 1753,-372 1754,-365 1758,-368
1760,-376 1768,-379 1774,-380 1780,-376 1785,-377 1783,-386 1780,-392 1772,-391 1769,-394 1770,-399 1769,-401 1765,-406 1760,-413 1752,-417 1751,-414 1747,-413 1752,-405 1749,-399 1738,-395
1739,-391 1746,-388 1747,-380 1747,-374 1743,-367 1743,-365 1738,-361 1731,-352 1726,-345 1730,-345 1736,-350 1743,-353 1746,-362 1753,-372 ; 1667,-224 1662,-221 1655,-217 1648,-211
1642,-204 1640,-201 1645,-201 1650,-205 1655,-208 1658,-211 1666,-217 1671,-222 1667,-224 ; 1787,-176 1786,-182 1779,-183 1774,-182 1773,-177 1777,-174 1781,-175 1784,-173 1787,-176 ;
1787,-170 1786,-166 1791,-164 1794,-164 1800,-161 1800,-166 1794,-168 1787,-170 ; -1800,-166 -1800,-161 -1798,-160 -1799,-165 -1800,-166 ; 1675,-166 1672,-162 1672,-159 1678,-165 1675,-166 ;
1673,-157 1670,-156 1668,-157 1666,-154 1666,-146 1671,-149 1673,-157 ; 502,-148 505,-152 504,-157 502,-160 499,-154 497,-157 499,-165 498,-169 495,-171 494,-180 490,-191 485,-205 479,-224
475,-238 471,-249 463,-252 454,-256 448,-253 440,-250 438,-245 437,-236 433,-228 433,-221 434,-213 439,-212 439,-208 444,-201 445,-194 442,-190 440,-183 440,-174 443,-169 444,-162 449,-162
455,-160 459,-158 463,-158 469,-152 477,-146 480,-141 479,-137 483,-138 488,-131 489,-125 492,-120 495,-125 498,-129 501,-136 502,-148 ; 1439,-145 1446,-142 1449,-146 1454,-150 1453,-154
1455,-163 1456,-168 1459,-169 1462,-178 1461,-183 1464,-190 1475,-195 1482,-200 1488,-204 1487,-206 1493,-213 1497,-223 1501,-221 1505,-226 1507,-224 1509,-235 1516,-241 1521,-245 1529,-253
1531,-261 1532,-266 1531,-273 1536,-281 1535,-290 1533,-295 1531,-304 1531,-309 1529,-316 1525,-326 1517,-330 1513,-338 1510,-343 1507,-352 1503,-357 1501,-364 1499,-371 1500,-374 1494,-378
1483,-378 1474,-382 1469,-386 1463,-390 1455,-386 1449,-384 1450,-379 1445,-381 1436,-388 1427,-385 1422,-384 1416,-383 1406,-380 1400,-374 1398,-366 1396,-361 1391,-357 1381,-356 1384,-351
1382,-344 1377,-351 1368,-353 1374,-347 1375,-341 1379,-336 1378,-329 1370,-338 1364,-341 1360,-349 1352,-345 1352,-339 1346,-332 1341,-328 1343,-326 1330,-320 1323,-320 1313,-315 1295,-316
1282,-319 1271,-323 1261,-322 1251,-327 1242,-330 1240,-335 1237,-339 1228,-339 1222,-340 1213,-338 1206,-339 1199,-340 1193,-345 1190,-345 1185,-347 1180,-351 1173,-350 1166,-350 1156,-344
1150,-342 1150,-336 1155,-335 1157,-333 1157,-329 1158,-322 1157,-316 1152,-306 1150,-300 1150,-295 1146,-288 1146,-285 1142,-281 1140,-273 1135,-265 1133,-261 1138,-265 1134,-256 1139,-259
1142,-263 1142,-258 1137,-250 1136,-247 1134,-244 1135,-238 1137,-236 1138,-231 1137,-225 1141,-218 1142,-225 1146,-218 1155,-215 1159,-211 1167,-207 1172,-206 1174,-207 1182,-204 1188,-203
1190,-200 1193,-200 1198,-200 1209,-197 1214,-192 1217,-187 1222,-182 1223,-178 1223,-173 1230,-164 1234,-173 1239,-171 1235,-166 1238,-161 1243,-163 1244,-156 1249,-151 1252,-147 1257,-145
1257,-142 1261,-143 1261,-141 1266,-140 1271,-138 1278,-143 1284,-149 1290,-149 1296,-150 1294,-144 1299,-136 1303,-134 1302,-131 1306,-125 1312,-122 1317,-123 1326,-121 1326,-116 1318,-113
1324,-111 1330,-114 1336,-118 1344,-120 1347,-119 1353,-122 1359,-120 1363,-120 1365,-119 1370,-124 1367,-129 1363,-133 1360,-133 1361,-137 1358,-142 1354,-147 1355,-150 1363,-156 1371,-159
1376,-162 1383,-168 1386,-168 1391,-171 1393,-174 1402,-177 1409,-174 1411,-168 1413,-164 1414,-158 1417,-150 1416,-146 1416,-143 1415,-137 1417,-129 1418,-127 1417,-124 1419,-119 1421,-113
1421,-110 1425,-107 1428,-112 1429,-118 1431,-119 1432,-123 1435,-128 1436,-134 1436,-138 1439,-145 ; 1624,-108 1617,-108 1613,-102 1619,-104 1621,-105 1624,-108 ; 1203,-103 1190,-96
1199,-94 1204,-97 1208,-100 1207,-102 1203,-103 ; 1605,-99 1598,-98 1596,-96 1597,-92 1604,-94 1607,-96 1609,-99 1605,-99 ; 1615,-98 1608,-89 1606,-83 1609,-83 1613,-91 1617,-96 1615,-98 ;
1236,-104 1235,-102 1236,-99 1240,-93 1250,-89 1251,-87 1259,-84 1266,-84 1270,-83 1273,-84 1270,-87 1259,-91 1251,-94 1244,-101 1236,-104 ; 1183,-84 1189,-83 1191,-87 1180,-89 1173,-90
1167,-90 1171,-85 1176,-84 1179,-81 1183,-84 ; 1228,-86 1213,-89 1199,-88 1199,-84 1207,-82 1213,-85 1220,-85 1229,-81 1228,-86 ; 1599,-85 1591,-81 1586,-78 1582,-74 1584,-73 1588,-76
1596,-80 1599,-83 1599,-85 ; 1573,-74 1569,-72 1567,-70 1571,-70 1571,-70 1575,-73 1573,-74 ; 1130,-76 1145,-78 1157,-84 1146,-88 1135,-83 1126,-84 1115,-83 1106,-81 1094,-77 1087,-76
1083,-78 1065,-74 1063,-70 1126,-70 1130,-76 ; 1472,-74 1481,-80 1487,-91 1493,-91 1493,-95 1500,-97 1497,-99 1508,-103 1507,-106 1500,-107 1498,-104 1489,-103 1479,-101 1471,-95 1466,-89
1460,-81 1447,-76 1439,-79 1433,-82 1434,-90 1426,-93 1421,-92 1410,-91 1401,-83 1391,-81 1389,-84 1376,-84 1380,-76 1387,-73 1386,-70 1471,-70 1472,-74 ; -347,-73 -351,-90 -356,-96
-370,-110 -377,-122 -384,-130 -387,-131 -390,-138 -389,-157 -392,-172 -393,-179 -396,-183 -398,-196 -408,-209 -409,-219 -418,-224 -420,-230 -431,-230 -446,-234 -454,-238 -465,-241 -476,-249
-485,-259 -486,-266 -485,-272 -487,-282 -489,-287 -496,-292 -507,-310 -516,-318 -523,-322 -527,-332 -534,-338 -538,-344 -549,-350 -557,-348 -562,-349 -571,-344 -578,-345 -584,-339 -585,-344
-572,-353 -574,-360 -567,-364 -568,-369 -577,-382 -592,-387 -612,-389 -623,-388 -621,-394 -623,-402 -621,-407 -627,-410 -638,-412 -647,-408 -651,-411 -650,-421 -643,-424 -638,-420 -635,-426
-644,-429 -652,-435 -653,-445 -656,-450 -665,-450 -673,-456 -676,-463 -666,-470 -656,-472 -660,-481 -672,-487 -678,-499 -687,-503 -691,-507 -688,-518 -682,-523 -686,-523 -695,-523 -699,-525
-708,-529 -710,-538 -714,-539 -726,-535 -737,-528 -749,-523 -753,-516 -750,-510 -755,-504 -756,-487 -752,-477 -741,-469 -756,-466 -747,-458 -744,-441 -732,-445 -727,-424 -734,-421 -737,-434
-743,-432 -740,-418 -737,-399 -732,-393 -735,-383 -736,-372 -732,-371 -726,-355 -719,-339 -714,-324 -717,-309 -714,-301 -715,-289 -709,-276 -707,-257 -704,-236 -701,-214 -702,-198 -704,-183
-714,-178 -715,-174 -734,-164 -752,-153 -760,-146 -764,-138 -763,-135 -771,-122 -781,-104 -790,-84 -794,-79 -798,-72 -800,-70 -348,-70 -347,-73 ; 395,-71 392,-77 393,-80 392,-85 395,-91
399,-101 403,-103 405,-108 404,-118 406,-126 406,-142 408,-147 405,-154 401,-161 395,-167 385,-171 374,-176 363,-187 359,-188 352,-196 348,-198 347,-205 352,-213 354,-218 354,-221 356,-221
355,-231 354,-235 356,-237 355,-241 350,-245 342,-248 330,-254 326,-257 327,-261 329,-262 328,-267 326,-275 325,-283 322,-288 315,-293 313,-294 309,-299 306,-304 301,-311 289,-322 282,-328
275,-332 264,-336 259,-337 258,-339 252,-338 247,-340 236,-338 230,-339 226,-339 215,-343 207,-344 201,-348 196,-348 192,-345 189,-344 184,-340 184,-341 182,-339 183,-333 179,-326 182,-324
182,-317 176,-307 171,-299 171,-299 163,-286 156,-278 152,-271 150,-261 147,-254 144,-239 144,-227 143,-221 139,-217 134,-209 128,-197 126,-190 118,-181 117,-173 116,-167 118,-158 121,-149
122,-144 125,-135 127,-131 133,-125 136,-120 137,-113 137,-107 134,-104 131,-98 129,-92 129,-90 132,-86 129,-76 128,-70 395,-70 395,-71
"""
land = [Outline([[float(v) / 10 for v in point.split(",")] for point in ring.split()]) for ring in COAST.split(";")]


def over_land(longitude, latitude):
    """True where a point lies inside a coastline; valid between 63 and 7°S."""
    points = np.c_[(longitude + 180) % 360 - 180, latitude]
    return np.any([ring.contains_points(points) for ring in land], axis=0)


# %% [markdown]
# Selection: over the ocean, 62 to 8°S, sea salt present in the two lowest layers, total extinction present in the three lowest layers and in at least six layers.

# %%
plat = profile.mid_latitude.values
ocean = ~over_land(profile.mid_longitude.values, plat)

salt_f, salt_c = profile.Sea_Salt_fine.values * dens_p, profile.Sea_Salt_coarse.values * dens_p                   # ug m-3, real air
salt = salt_f + salt_c
sulfate = profile.Sulfate_fine.values * dens_p + np.nan_to_num(profile.Sulfate_coarse.values * dens_p)
organics = profile.OA_fine.values * dens_p + np.nan_to_num(profile.OA_coarse.values * dens_p)
E = {"total": ext_p("ext_ambRH"), "sea salt": ext_p("ext_sea_salt_ambRH"), "sulfate and organics": ext_p("ext_sulfate_organic_ambRH"),
     "biomass burning": ext_p("ext_biomass_burning_ambRH"), "dust": ext_p("ext_dust_ambRH"), "water": ext_p("ext_H2O_ambRH")}
both = np.isfinite(salt) & np.isfinite(E["sea salt"]) & np.isfinite(ext_p("ext_SS_dry_ambPT"))                     # layers with mass and extinction
seen = np.isfinite(E["total"])
belt = (plat > -62) & (plat < -8)
steps = {"all profiles": np.ones(NP, bool), "62-8°S": belt, "and over the ocean": belt & ocean,
         "and lowest layers complete": belt & ocean & both[:, :2].all(1) & seen[:, :3].all(1) & (seen.sum(1) >= 6)}
for t, q in steps.items():
    print(f"{t:28s}{q.sum():5d}")
use = steps["and lowest layers complete"]
day = np.floor(profile.Mid_Date_Time_UTC.values / 86400).astype(int)
print("flight days:", len(np.unique(day[use])))

# %% [markdown]
# ## Step 8. Column: AOD, burden and extinction per gram
#
# Each layer is 1 km thick, so
#
# $$AOD = \sum_{layers} \sigma_{ext}\cdot 1000\,m, \qquad B = \sum_{layers} M \cdot 1000\,m, \qquad MEC = \frac{AOD_{salt}}{B_{salt}}$$
#
# For sea salt only layers with both mass and extinction count. The range comes from drawing flight days at random (bootstrap), because profiles of one day are not independent.

# %%
col = lambda x, ok=None: np.nansum(np.where(ok, x, np.nan) if ok is not None else x, axis=1) * 1000
AOD, AOD_salt = col(E["total"]) * 1e-6, col(E["sea salt"], both) * 1e-6
B_salt = col(salt, both) * 1e-6                                       # g m-2
days = np.unique(day[use])
pick = np.random.default_rng(0).integers(0, len(days), (2000, len(days)))
per_day = lambda x: np.array([x[use & (day == d)].sum() for d in days])
mec = per_day(AOD_salt)[pick].sum(1) / per_day(B_salt)[pick].sum(1)
MEC = AOD_salt[use].sum() / B_salt[use].sum()
print(f"AOD {AOD[use].mean():.3f}, sea-salt AOD {AOD_salt[use].mean():.3f}, sea-salt burden {1e3 * B_salt[use].mean():.1f} mg m-2")
print(f"extinction per gram of sea salt: {MEC:.2f} m2 g-1 (95 %: {np.percentile(mec, 2.5):.2f}-{np.percentile(mec, 97.5):.2f})")
display(pd.DataFrame([[r, MEC * RHO_FILE / r, 100 * (r / RHO_FILE - 1)] for r in (1.8, 2.0, 2.17)], columns=["assumed dry density, g cm⁻³", "MEC, m² g⁻¹", "change of the burden from satellite AOD, %"]).round(2))

# %% [markdown]
# * **MEC = 2.13 m² g⁻¹ follows directly from the file.**
# * **It depends on the density of 1.8.** Extinction depends on the size of the particles, not on their mass. With the density of pure dry NaCl (2.17) the same particles weigh 20 % more, MEC falls to 1.77
#   and the burden from satellites rises by 20 %. Which value fits depends on what "dry" means in the data and in the models; this has to be settled before the burden is published.
#
# ## Step 9. Mean profiles
#
# Mean over the profiles in each layer; range 5 to 95 % from the bootstrap over flight days.

# %%
def mean_profile(x, sel=use, n=1000):
    d = np.unique(day[sel])
    s = np.array([np.nansum(x[sel & (day == u)], 0) for u in d])
    c = np.array([np.isfinite(x[sel & (day == u)]).sum(0) for u in d])
    i = np.random.default_rng(3).integers(0, len(d), (n, len(d)))
    b = s[i].sum(1) / c[i].sum(1)
    return s.sum(0) / c.sum(0), np.nanpercentile(b, 5, axis=0), np.nanpercentile(b, 95, axis=0)


mean = {k: mean_profile(x)[0] for k, x in E.items()}
parts = {k: mean[k] for k in ("sea salt", "sulfate and organics", "biomass burning", "dust")}
parts["other"] = np.clip(mean["total"] - sum(parts.values()), 0, None)
fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True, constrained_layout=True)
_, lo, hi = mean_profile(E["total"])
axes[0].fill_betweenx(ZMID, lo, hi, color="0.75", label="5-95 %, flight days")
axes[0].plot(mean["total"], ZMID, "ko-", lw=2, label="total")
for k in ("sea salt", "sulfate and organics"):
    axes[0].plot(mean[k], ZMID, "o-", color=COL[k], lw=2, label=k)
dry_so4, dry_oa = sulfate / 1.8, organics / 1.35                     # dry volumes, for the estimate of sulfate alone
axes[0].plot(mean_profile(E["sulfate and organics"] * dry_so4 / (dry_so4 + dry_oa))[0], ZMID, ":", color=COL["sulfate"], lw=2, label="sulfate alone (estimate)")
axes[0].set(xscale="log", xlim=(3e-3, 60), xlabel="extinction [Mm⁻¹]", ylabel="altitude [km]", title="Mean profile, 550 nm")
axes[0].legend(fontsize=9)
left = np.zeros(NL)
for k, v in parts.items():
    axes[1].barh(ZMID, 100 * v / mean["total"], left=left, height=.9, color=COL[k], edgecolor="white", label=k)
    left += 100 * v / mean["total"]
axes[1].set(xlabel="share of extinction [%]", title="Which particles (with their water)", xlim=(0, 100))
w = 100 * mean["water"] / mean["total"]
axes[2].barh(ZMID, w, height=.9, color="#9ecae1", edgecolor="white", label="water in the particles")
axes[2].barh(ZMID, 100 - w, left=w, height=.9, color="0.55", edgecolor="white", label="dry matter")
axes[2].plot(mean_profile(profile.RHw_DLH.values)[0], ZMID, "k--", lw=2, label="relative humidity [%]")
axes[2].set(xlabel="share of extinction [%]", title="Water", xlim=(0, 100))
for ax in axes[1:]:
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3)
fig.savefig(FIG / "NB6_02_extinction.png", dpi=200)
plt.show()
s = pd.Series({k: v.sum() / 1000 for k, v in {"total": mean["total"], **parts, "water (in all types)": mean["water"]}.items()})
display(pd.DataFrame({"AOD": s, "share": s / s["total"]}).round(3))

# %%
MASS = {"sea salt, coarse": salt_c, "sea salt, fine": salt_f, "sulfate": sulfate}
fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), constrained_layout=True)
rows = []
for ax, (b, sel) in zip(axes, {"62-8°S": use, "62-40°S": use & (plat < -40), "40-8°S": use & (plat >= -40)}.items()):
    for k, x in MASS.items():
        m, lo, hi = mean_profile(x, sel)
        ax.fill_betweenx(ZMID, np.clip(lo, 1e-4, None), hi, color=COL[k], alpha=.18, lw=0)
        ax.plot(m, ZMID, "o-", color=COL[k], lw=2, label=k)
        rows.append([b, k, np.nansum(m), m[0] / np.nansum(m), m[:2].sum() / np.nansum(m), m[0] / m[2]])
    ax.set(xscale="log", xlim=(3e-4, 30), ylim=(0, 13), xlabel="mass [µg m⁻³]", title=f"{b} ({sel.sum()} profiles)")
    ax.grid(alpha=.25)
axes[0].set_ylabel("altitude [km]")
axes[0].legend(fontsize=9)
fig.savefig(FIG / "NB6_03_mass.png", dpi=200)
plt.show()
display(pd.DataFrame(rows, columns=["belt", "mass", "column, mg m⁻²", "below 1 km", "below 2 km", "lowest layer / third layer"]).round(2))

# %% [markdown]
# * **Sea salt stays near the surface:** 79 % of the coarse mass is below 1 km, 98 % below 2 km. Fine sea salt has nearly the same shape.
# * **Sulfate reaches high:** 32 % is below 1 km. It also forms in the air from SO2 and DMS, and its small particles live longer.
# * **Extinction:** sea salt 64 % of the AOD, sulfate with organics 14 %, smoke 15 %. Water is 56 % of the total.
# * The file gives sulfate and organics as one extinction, because they sit in the same particles. The dotted line splits it by dry volume and is only an estimate.
#
# ## Step 10. Cloud condensation nuclei
#
# A particle forms a droplet at supersaturation $S$ if its dry diameter is larger than the critical diameter (κ-Köhler theory):
#
# $$D_c = \left(\frac{4A^3}{27\,\kappa\,\ln^2(1+S)}\right)^{1/3}, \qquad A = \frac{4\,\sigma_w M_w}{R\,T\,\rho_w}$$
#
# CCN = number of particles above $D_c$. We use κ from the file (`kappa_ams`), compare with the CCN in the file, and try two temperatures:
# 25 °C everywhere, as in a CCN instrument, and the real air temperature.

# %%
kappa, T = minute.kappa_ams.values, minute.ambient_temperature.values
rows = []
for label, sigma, temp in (("25 °C, surface tension 0.072 N/m", .072, 298.15), ("real air, 0.072 N/m", .072, T), ("real air, 0.068 N/m", .068, T)):
    A = 4 * sigma * .018015 / (8.314 * temp * 997) * 1e6              # um
    for S, name in ((.1, "CCN_010"), (.2, "CCN_020"), (.5, "CCN_050")):
        Dc = (4 * A**3 / (27 * kappa * np.log(1 + S / 100) ** 2)) ** (1 / 3)
        ours = (total * width * (D > Dc[:, None])).sum(1)             # whole bins above the critical diameter
        ratio = minute[name].values / ours
        i = (ours > 0) & (minute[name].values > 0)
        rows.append([label, f"{S} %", np.median(Dc[i & (z < 1)]), np.median(Dc[i & (z > 8)]), np.median(ratio[i & (z < 1)]), np.median(ratio[i & (z > 8)]), 100 * np.mean(abs(ratio[i] - 1) < .01)])
display(pd.DataFrame(rows, columns=["temperature and surface tension", "supersaturation", "Dc below 1 km, µm", "Dc above 8 km, µm", "file / ours below 1 km", "file / ours above 8 km", "minutes equal within 1 %"]).round(3))

# %% [markdown]
# * **With the real air temperature and a surface tension of 0.068 N/m we get the CCN of the file exactly for most minutes.** We found the value 0.068 by trying; it is not stated in the file.
# * The critical diameter is therefore larger in cold air. CCN high up are lower than an instrument at 25 °C would show. Near the surface the choice hardly matters.
# * The file uses one κ for all particles, from the mass spectrometer. That instrument hardly sees sea salt, so the CCN in the file do not treat sea salt separately.
#
# Now the part of sea salt. We count the particles above 0.14 µm, about the critical diameter at 0.1 %. Below that size the type of a single particle is not identified. Each flight day counts once.

# %%
region = (lat > -62) & (lat < -8) & ~over_land(lon, lat)
mday = np.floor(time / 86400).astype(int)


def day_mean(x, sel):
    return pd.Series(x[sel]).groupby(mday[sel]).mean().dropna()


big = D > .14
valid = np.where(np.isfinite(minute.dndlogd.values).any(1), 1, np.nan)
number = {k: (dry[k][:, big] * width[big]).sum(1) * valid for k in ("sea salt", "sulfate and organics", "biomass burning")}
number["all"] = (total[:, big] * width[big]).sum(1) * valid
fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True, constrained_layout=True)
zz = np.arange(12)
for name, l, c in (("CCN_010", "0.1 %", "#084594"), ("CCN_020", "0.2 %", "#4292c6"), ("CCN_050", "0.5 %", "#9ecae1")):
    q = [day_mean(minute[name].values, region & (z >= j) & (z < j + 1)) for j in zz]
    axes[0].fill_betweenx(zz + .5, [v.quantile(.25) for v in q], [v.quantile(.75) for v in q], color=c, alpha=.2, lw=0)
    axes[0].plot([v.mean() for v in q], zz + .5, "o-", color=c, lw=2, label=f"supersaturation {l}")
axes[0].set(xlabel="CCN [cm⁻³, standard air]", ylabel="altitude [km]", title="CCN in the file, 62-8°S (band: 25-75 % of days)", ylim=(0, 12), xlim=(0, 420))
axes[0].legend(fontsize=9)
for ax, (b, sel) in zip(axes[1:], {"62-40°S": region & (lat < -40), "40-8°S": region & (lat >= -40)}.items()):
    n = {k: np.array([day_mean(x, sel & (z >= j) & (z < j + 1)).mean() for j in zz]) for k, x in number.items()}
    n["other"] = np.clip(n["all"] - n["sea salt"] - n["sulfate and organics"] - n["biomass burning"], 0, None)
    left = np.zeros(12)
    for k in ("sea salt", "sulfate and organics", "biomass burning", "other"):
        ax.barh(zz + .5, n[k], left=left, height=.9, color=COL[k], edgecolor="white", label=k)
        left += n[k]
    ax.set(xlabel="particles above 0.14 µm [cm⁻³]", title=f"{b}: sea salt {100 * n['sea salt'][0] / n['all'][0]:.0f} % of the number below 1 km", xlim=(0, 115))
axes[1].legend(fontsize=9)
fig.savefig(FIG / "NB6_04_ccn.png", dpi=200)
plt.show()

# %%
sel = region & (z < 1)
ccn, south = day_mean(minute.CCN_020.values, sel), day_mean(lat, sel) < -40
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True, constrained_layout=True)
for ax, (v, k) in zip(axes, (("sulfate_fine_calc", "sulfate"), ("SS_fine_calc", "sea salt, fine"), ("SS_coarse_calc", "sea salt, coarse"))):
    q = pd.DataFrame(dict(x=day_mean(minute[v].values, sel), y=ccn, south=south)).dropna()
    q = q.loc[(q.x > 0) & (q.y > 0)]
    s = q.south.astype(bool)
    ax.scatter(q.x[s], q.y[s], s=45, color=COL[k], label="62-40°S")
    ax.scatter(q.x[~s], q.y[~s], s=45, facecolor="white", edgecolor=COL[k], linewidth=1.8, label="40-8°S")
    ax.set(xscale="log", yscale="log", xlabel=f"{k} [µg m⁻³, standard air]", title=f"r = {np.corrcoef(np.log(q.x), np.log(q.y))[0, 1]:.2f} ({len(q)} flight days)")
    ax.legend(fontsize=9)
axes[0].set_ylabel("CCN at 0.2 % [cm⁻³]")
fig.savefig(FIG / "NB6_05_ccn_drivers.png", dpi=200)
plt.show()

# %% [markdown]
# * **Sea salt is most of the mass and extinction near the surface, but a small part of the particles that form cloud droplets:** 15 % of the number above 0.14 µm in the windy belt, 8 % further north.
# * **CCN follow sulfate from day to day.** Part of this is built in, because CCN are calculated from the same size distributions and from the measured composition.
# * **Limits.** Very small sea salt (below 0.14 µm) is not identified. All data are from cloud-free air. Four campaigns, 2016 to 2018, with about two minutes per layer and profile.
