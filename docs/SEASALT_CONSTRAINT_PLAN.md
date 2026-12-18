# Sea-salt constraint: chain, first results, observation options

**Status: complete (2026-12-15). Final results are in section 8.**

2026-11-30; section 6 added 2026-12-07 (two-group split, cleaner boxes, MEC and lifetime beyond wind, ATom, CCMP).
- **Code:** `py/seasalt_constraint_run.py`; region screen `py/marine_region_screen.py`; CCMP `py/ccmp_wind_moments.py`.
- **Figures and CSVs:** `figure/seasalt_constraint/` (SC1–SC8).
- **Companion:** the fire chain in `docs/FIRE_CONSTRAINT_PLAN.md` (section 7). Sea-salt removal vs composition is in the figure book, section E (SS-E6 to SS-E11).

**Setup:**
- Boxes and seasons: SAO_SOND, SPO_DJF and STPO_AMJ (`py/regions.py`).
- Model sets: AeroCom AP3 (POLDER 2010), ECHAM 2010 (POLDER 2010), ECHAM 2024-25 and ICON 2024-25 (SPEXone, same months and years).

## 1. Chain

Sea salt does not absorb, so the AAOD route of the fire chain has no counterpart. The sea-salt-specific information in a column observation is its size: coarse sea salt lowers AE. The chain follows Zhong et al. (2022), per species:

$$\mathrm{AOD}_{SS}=E_{SS}\,\tau_{SS}\,\mathrm{MEC}_{SS},\qquad \tau_{SS}=\frac{B_{SS}}{E_{SS}},\qquad \mathrm{MEC}_{SS}=\frac{\mathrm{AOD}_{SS}}{B_{SS}} \tag{1}$$

$$\hat f=h_0+h_1\,\mathrm{AE}_0,\qquad \widehat{\mathrm{AOD}}_{SS}=\hat f\,\mathrm{AOD}_0,\qquad \widehat{\mathrm{AOD}}_{rest}=\mathrm{AOD}_0-\widehat{\mathrm{AOD}}_{SS} \tag{2}$$

$$\frac1{\hat\tau}=A+\alpha\,\mathrm{Pr}_0+\beta\,\mathrm{AE}_0,\qquad \widehat{\mathrm{MEC}}=c_0+c_1\,\mathrm{AE}_0,\qquad
\hat E=\frac{\widehat{\mathrm{AOD}}_{SS}}{\widehat{\mathrm{MEC}}\,\hat\tau}\quad\text{(route F)},\qquad
\hat E_{dir}=e^{\,a+b\ln\mathrm{AOD}_0}\quad\text{(route D)} \tag{3}$$

The regressions are fitted over AeroCom. Per model:

$$\ln\frac{\mathrm{AOD}_{SS,m}}{\widehat{\mathrm{AOD}}_{SS}}=\ln\frac{E_m}{\hat E}+\ln\frac{\tau_m}{\hat\tau}+\ln\frac{\mathrm{MEC}_m}{\widehat{\mathrm{MEC}}},\qquad
\mathrm{AOD}_m-\mathrm{AOD}_0=(\mathrm{AOD}_{SS,m}-\widehat{\mathrm{AOD}}_{SS})+(\mathrm{AOD}_{rest,m}-\widehat{\mathrm{AOD}}_{rest}) \tag{4}$$

**Water.** The HAM species AODs exclude water. Sea salt takes most of it (κ = 1.1), so the HAM sea-salt AOD is the dry component plus its κ × volume share of the water AOD. AeroCom species AODs include their water.

**AeroCom QC.** Values are set to NaN and flagged in `qc_flag`:
- AE outside −0.5 to 2.5: CAM5_CTRL2016, the ECHAM6-HAM2 runs, GEOS-Chem and IMPACT in some boxes;
- precipitation exactly 0;
- sea-salt AOD share < 0.1, which means species AODs without water: ECHAM6-HAM2 / SALSA CTRL2016 in some boxes;
- sea-salt lifetime outside 0.05–20 d.

## 2. First results

### Relations (r)

| | AOD vs E_SS | AOD vs AOD_SS | AOD_SS vs E_SS | f_SS vs AE | MEC_SS vs AE | 1/τ_SS vs Pr |
|---|---|---|---|---|---|---|
| ECHAM 24-25 | 0.71–0.85 | 0.94–0.99 | 0.85–0.89 | −0.68 to −0.90 | 0.08–0.81 | 0.09–0.55 |
| ICON 24-25 | 0.20–0.55 | 0.72–0.90 | 0.58–0.78 | −0.73 to −0.85 | 0.16–0.54 | 0.22–0.53 |
| ECHAM 2010 | 0.57–0.81 | 0.85–0.98 | 0.86–0.89 | −0.76 to −0.92 | −0.15 to 0.45 | – |
| AeroCom | −0.16 to −0.01 | 0.74–0.99 | −0.11 to 0.18 | weak | weak | 0.14–0.34 |

Across AeroCom the column AOD carries **no** information on the sea-salt emission. Emissions spread by about 10× (the two ECMWF-IFS models are at 4–7·10⁻⁹ kg m⁻² s⁻¹), and size-dependent removal and MEC compensate for it. This is the known AeroCom sea-salt diversity: Grythe et al. 2014 found 3–70 Pg yr⁻¹ across source functions.

### Leave-one-model-out (AeroCom, after QC)

Median |ln(estimate / truth)|, constrained / no constraint:

| | E (route F) | E (route D, from AOD) | τ | MEC | AOD_SS |
|---|---|---|---|---|---|
| SAO_SOND | 0.44 / 0.30 | 0.20 / 0.30 | 0.50 / 0.49 | 0.31 / 0.16 | **0.07 / 0.41** |
| SPO_DJF | 0.26 / 0.27 | 0.20 / 0.27 | 0.46 / 0.52 | 0.37 / 0.28 | **0.07 / 0.49** |
| STPO_AMJ | 0.44 / 0.45 | 0.47 / 0.45 | 0.41 / 0.66 | 0.17 / 0.19 | **0.06 / 0.79** |

- AE pins down the sea-salt **AOD** well.
- The split into E, τ and MEC is not constrained by AOD, AE and precipitation in AeroCom.
- Only τ gains in STPO_AMJ (0.41 vs 0.66).

### Against POLDER 2010 (AeroCom median log error)

| | AOD_SS | E | τ | MEC | AOD (abs.) |
|---|---|---|---|---|---|
| SAO_SOND | +0.40 | −0.53 | +0.16 | +0.58 | −0.003 |
| SPO_DJF | +0.60 | −0.49 | +0.19 | +0.76 | +0.011 |
| STPO_AMJ | +0.49 | −0.46 | +0.55 | +0.28 | +0.021 |

AeroCom gets the total AOD right, but with too much sea salt and too little of the rest: the observed AE (0.69–0.80) is higher than in most models. In eq. 4 that comes out as MEC too high and E too low. This split is the one the leave-one-out test says is *not* trustworthy.

### PPEs (AeroCom-trained relations)

- The emission error comes out at −1.9 to −3.0 in log, with MEC at +1 to +2.2.
- The HAM sea-salt MEC (with the κ water share) lies far outside the AeroCom range, so AeroCom-trained relations do not transfer to the HAM PPEs. A PPE-trained chain is needed for those.

### Observations

- SPEXone 2024-25 AOD in these boxes is 0.14, against 0.09 from POLDER 2010, with lower AE (0.48–0.62 vs 0.69–0.80).
- Instrument and year are mixed here; see section 3 for an AERONET-MAN cross-check.

## 3. Observation options from the literature

What could separate E, τ and MEC where AOD + AE cannot:

| Observable | What it constrains | Source / reference | Notes for this project |
|---|---|---|---|
| Coarse-mode AOD (instead of total AOD + AE) | AOD_SS directly, without the AE regression | POLDER-GRASP and SPEXone retrieve fine/coarse AOD. POLDER-GRASP validation: Chen et al. 2020 ESSD (fine/coarse correlate less tightly than total AOD). MODIS / MAN coarse-mode evaluation: Reid et al. 2022 Remote Sens. | Coarse mode over open ocean ≈ sea salt. A 2026 PACE preprint finds the SPEXone coarse mode over ocean about 8× higher than GISS ModelE and tracking modelled sea salt. Next step: add coarse AOD to the SPEXone / POLDER regridding. |
| Ship-based sun photometers (Maritime Aerosol Network, MAN) | AOD, fine/coarse AOD over remote ocean | AERONET-MAN (Smirnov et al. 2009); used by Bian et al. 2019 | Independent check of the SPEXone vs POLDER AOD difference (0.14 vs 0.09) |
| In-situ sea-salt mass, MBL to 12 km (ATom: SAGA, PALMS) | Burden and vertical distribution → τ; wet scavenging | Murphy et al. 2019 ACP (sea salt follows water vapour: wet scavenging dominates); Bian et al. 2019 ACP (GEOS: mass OK, AOD low because too little fine sea salt) | The Pacific / Atlantic / Southern Ocean transects overlap SPO / STPO / SAO. Gives B_SS, so E·τ splits into B and MEC. |
| Cruise and coastal Na⁺ / sea-salt concentrations | Surface concentration → source function (E) | Jaeglé et al. 2011 ACP (SST-dependent source, bias +64 % → +33 %); Grythe et al. 2014 ACP (21 source functions, best ∝ U10^3.5 with SST) | Emission constraint through wind and SST rather than AOD |
| Surface wind speed and SST (ASCAT / SSM/I, ERA5) | Emission driver, $E\propto U_{10}^{3.5}f(\mathrm{SST})$ | Grythe et al. 2014; Jaeglé et al. 2011 | Observable predictor of E: a third relation, like Pr and AE for τ |
| Na⁺ / Cl⁻ wet deposition (precipitation chemistry networks) | Deposition D → τ_D = B/D | Global assessment of precipitation chemistry incl. sea salt (Vet et al. 2014) | Fits the deposition-based lifetime; AeroCom has dep / wet fields |
| Lidar profiles (CALIOP, ATLID / EarthCARE) | Vertical extent → wet removal, MBL height | – | Second priority |

**Recommended order:**
1. Coarse-mode AOD from the retrievals already in use (SPEXone, POLDER-GRASP). It replaces the weakest step, the AE regression to f_SS.
2. Wind and SST as an observable emission predictor.
3. ATom sea-salt mass for burden and τ.

With coarse AOD, wind / SST and burden, eq. 1 is over-determined instead of under-determined.

**For the fire chain**, the same review points to:
- AERONET AAOD / SSA to cross-check the SPEXone vs POLDER SSA difference (0.05–0.07);
- ORACLES / CLARIFY / LASIC in-situ rBC and SSA over the SE Atlantic to test Brown's relation in the outflow;
- OMI UV AAOD as a brown-carbon check.

The rBC route is very sensitive to SSA: ΔrBC ≈ ΔSSA / 0.78.

### Sources

- Bian et al. 2019, ACP 19, 10773: https://acp.copernicus.org/articles/19/10773/2019/
- Murphy et al. 2019, ACP 19, 4093: https://acp.copernicus.org/articles/19/4093/2019/
- Jaeglé et al. 2011, ACP 11, 3137: https://acp.copernicus.org/articles/11/3137/2011/
- Grythe et al. 2014, ACP 14, 1277: https://acp.copernicus.org/articles/14/1277/2014/
- Chen et al. 2020, ESSD 12, 3573 (POLDER-GRASP validation): https://essd.copernicus.org/articles/12/3573/2020/
- Reid et al. 2022, Remote Sensing (fine/coarse AOD over ocean): https://espo.nasa.gov/hs3/node/86819
- EGUsphere 2026-5135 (GISS ModelE vs PACE SPEXone, preprint): https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5135/egusphere-2026-5135.pdf
- Smirnov et al. 2009 (MAN) and Vet et al. 2014 (precipitation chemistry) are cited from memory and not checked online.

## 4. AAOD gap, MAC and deposition in the sea-salt boxes (2026-12-01, `py/joint_constraint.py`, SC4–SC7)

### The gap

| set vs obs | ln(AOD model/obs) SAO / SPO / STPO | ln(AAOD model/obs) | model SSA | obs SSA |
|---|---|---|---|---|
| AeroCom vs POLDER 2010 | −0.01 / +0.11 / +0.23 | −1.3 / −2.7 / −2.1 | 0.987–0.997 | 0.941–0.961 |
| ECHAM 24-25 vs SPEXone | −0.21 / +0.09 / +0.45 | −0.1 / −1.9 / −2.8 | 0.976–0.997 | 0.936–0.976 |

- The AOD is about right; the AAOD is 3–25× too low. The AAOD gap is an **SSA gap**: the observed 1 − SSA (0.025–0.068) lies outside every model (SC6).
- In the ECHAM PPEs, 70–85 % of the small model AAOD in these boxes is BC, 5–23 % OA and 3–14 % dust.

### What the literature says about remote-ocean absorption

- **Clean marine aerosol:** SSA ≈ 0.98, refractive index 1.37 − 0.001i, from AERONET island sites (Smirnov et al. 2003).
- **Satellite skill:** AAOD has reasonable skill (r > 0.6 against AERONET), but SSA has much less, and SSA improves markedly only at higher AOD (Schutgens et al. 2021, ACP 21, 6895).
  - Two POLDER SSA products differ systematically by about 0.04.
  - "Almost no observations of absorbing aerosol over the oceans".
- **SPEXone:** validated against AERONET for AOD, AE and SSA (Fu et al. 2025, GRL). Hasekamp (ICAP 2026): low-AOD SSA still carries information, but the error spread grows.
- **Models over the remote ocean are, if anything, too absorbing:**
  - global-mean BC lifetime < 5.5 d, shorter than in many models (Lund et al. 2018);
  - one model overestimated remote biomass-burning aerosol mass by > 400 % for lack of in-cloud wet removal (Schill et al. 2020).
- **Brown carbon:** contributes 7–48 % of the clear-sky forcing of absorbing carbonaceous aerosol in the remote atmosphere (ATom; Zeng et al. 2020). That is a real missing absorber, but not a factor 3–25.

**Conclusion.** At AOD 0.09–0.14, the observed 1 − SSA of 0.04–0.06 is most likely retrieval-limited. The physical expectation is about 0.02. Constraining MAC_tot from satellite SSA in these boxes would extrapolate far outside the model range, so it is shown (SC4) but not trusted.

### What the joint chain does constrain

Total aerosol; AeroCom leave-one-model-out, median |ln err|:

| | SAO_SOND | SPO_DJF | STPO_AMJ |
|---|---|---|---|
| τ_tot, joint (1/τ ~ AE + ln AOD + ln AAOD) | 0.28 | 0.28 | 0.21 |
| τ_tot, no constraint | 0.43 | 0.33 | 0.52 |
| τ_tot, 1/τ ~ Pr + AE (Zhong) | 0.47 | 0.57 | 0.40 |
| E_tot, joint | 0.55 | 0.53 | 0.37 |
| E_tot, no constraint | 0.33 | 0.27 | 0.49 |
| AOD_SS from ln AOD + ln AAOD (the AE-share route, SC2, gives 0.06–0.07) | 0.20 | 0.14 | 0.06 |
| AOD_SS, no constraint | 0.49 | 0.63 | 0.51 |
| MAC_tot = k(1 − SSA) | 0.18 | 0.39 | 0.25 |
| MAC_tot, no constraint | 0.37 | 0.17 | 0.54 |

- **Lifetime.** Adding ln AOD and ln AAOD to the lifetime regression helps. The constrained total lifetime (AeroCom vs POLDER) is 0.47–0.63 d, consistent with the AeroCom sea-salt residence time of about 0.5 d (Textor et al. 2006).
- **Emission** stays unconstrained.
- **Error shares (AeroCom, AAOD).** MAC_tot 36–46 %, E 16–27 %, τ 15–26 %, cross 16–22 %. For AOD: E 29–44 %, τ 24–35 %, MEC_eff 17–23 %, cross 12–19 %.

### Deposition

- With AeroCom deposition (12 models with all five species), the deposition lifetime τ_D = B/D is no better than the ensemble median (0.25–0.34 vs 0.22–0.37).
- The deposition flux itself cannot be predicted from AOD / AAOD (log errors > 1.5). A deposition constraint needs deposition **observations**: Na⁺ wet deposition networks (an ACP 2016 study, 16, 9905, found modelled Na wet deposition generally too low) or ATom sea-salt profiles (Murphy et al. 2019: sea salt follows water vapour, so wet scavenging dominates).
- SC5 shows the split with τ_D for completeness.

### Relations from the literature worth adding as observable predictors

1. **Coarse marine AOD vs surface wind.** Linear above 4 m s⁻¹ with slope 0.009 ± 0.002 s m⁻¹ (Lehahn et al. 2010, MODIS + satellite wind). The models' dAOD_SS/dU10 against this slope constrains the emission scaling $E\propto U_{10}^{3.5}$ (Grythe et al. 2014), with an SST dependence (Jaeglé et al. 2011). Needs U10 (ERA5 / ASCAT) in the regional tables, and model U10.
2. **Fine sea-salt fraction** for MEC: GEOS underestimates AOD over ocean because it has too little fine sea salt (Bian et al. 2019). SPEXone / POLDER fine/coarse AOD would constrain MEC_SS better than AE.
3. **Remote absorption.** Use ATom absorption profiles (BC from SP2, brown carbon from filters) instead of satellite SSA to bound AAOD and MAC_tot in these boxes.

### Sources (verified online, 2026-12-01)

- Schutgens et al. 2021: https://acp.copernicus.org/articles/21/6895/2021/
- Lund et al. 2018: https://repository.library.noaa.gov/view/noaa/22249
- Zeng et al. 2020: https://pmc.ncbi.nlm.nih.gov/articles/PMC7380307
- Schill et al. 2020: https://espo.nasa.gov/aaoe/node/74932
- Textor et al. 2006: https://acp.copernicus.org/articles/6/1777/2006/
- Lehahn et al. 2010: https://acp.copernicus.org/articles/10/6711/2010/
- Fu et al. 2025 (SPEXone first results): https://www.giss.nasa.gov/pubs/abs/fu07200b.html
- Hasekamp, ICAP 2026: https://events.ecmwf.int/event/541/contributions/6196/attachments/3738/6418/Hasekamp_SPEXOne_ICAP_June2026_public.pdf
- Smirnov et al. 2003 (maritime aerosol model, SSA ≈ 0.98): https://ntrs.nasa.gov/api/citations/20020001034/downloads/20020001034.pdf
- ACP 16, 9905 (2016), Na wet deposition: https://acp.copernicus.org/articles/16/9905/2016/acp-16-9905-2016.pdf

## 5. Constraining sea-salt emission with satellite ocean surface wind (2026-12-01)

### Does it make sense?

Yes, with two caveats specific to this set-up.

1. **The ECHAM PPE is nudged.** Vorticity and divergence are nudged to ERA5; temperature nudging is off (namelist `NDGCTL`, Zhang et al. 2014). Its 10 m wind (`wind10`, `u10`, `v10` in the echam stream; `velo10m` in vphysc) therefore follows ERA5 closely and hardly differs between members. The member spread in sea-salt emission comes from the perturbed emission and size parameters, not from the wind. An observed wind cannot separate members directly. It does two things:
   - **(a) Checks the driver.** Emission scales roughly with $U_{10}^{3.4}$, so a 5 % wind bias is about a 17 % emission bias. A satellite wind product checks ERA5 (and so the model wind) over the sea-salt boxes; ERA5 is reported to underestimate strong near-surface winds over the ocean.
   - **(b) Turns emission into a driver relation.** Regress the model emission on its own $\langle U_{10}^{n}\rangle$ and apply the observed $\langle U_{10}^{n}\rangle$. That is the analogue of GPCP for lifetime. It constrains the *wind-driven* part of E; the source-function efficiency still has to come from AOD (Lehahn et al. 2010: coarse AOD ≈ 0.009 s m⁻¹ × U10 above 4 m s⁻¹).
2. **AeroCom models use different meteorology** (nudged to different reanalyses, or free-running). Their winds differ, so E_SS vs ⟨U⁽ⁿ⁾⟩ across models is meaningful there.
3. **Average the right quantity.** Emission depends on $U^{3.4}$, so the monthly mean of $U^{3.4}$, not $(\bar U)^{3.4}$, is needed. That requires sub-daily wind for both models and observations.

### Datasets ("GPCP-like")

| Product | What | Notes |
|---|---|---|
| **RSS CCMP v3.1** (recommended) | 0.25°, 6-hourly and monthly, 1993–present, near global (±80°) | Cross-calibrated radiometers (SSM/I, SSMIS, TMI, GMI, AMSR-E, AMSR2, WindSat) and scatterometers (QuikSCAT, ASCAT-A/B) in a variational analysis with **ERA5 as background**; ASCAT-C withheld for validation. Closest analogue to GPCP: multi-sensor and climate-calibrated. Mears et al. 2022, Remote Sens. 14. PO.DAAC (Earthdata login). |
| RSS merged 1° monthly wind speed (V7 radiometers) | satellite-only monthly wind speed | SSM/I, SSMIS, WindSat, AMSR2; independent of ERA5; speed only; GMI inclusion unclear |
| ASCAT scatterometer L3 (EUMETSAT OSI SAF / KNMI) | swath / daily | Independent of ERA5; saturates at very high winds |

**Recommendation.** Use CCMP v3.1 6-hourly for ⟨U⁽ⁿ⁾⟩ and the regression. Use the RSS satellite-only monthly product (or ASCAT) to test whether the CCMP / ERA5 difference matters in SAO / SPO / STPO. CCMP is anchored to ERA5 where satellite data are sparse.

### Steps

Show the scripts before any extraction job.

1. Extract `wind10` from the ECHAM PPE echam stream (and the ICON equivalent) into the regional tables: monthly ⟨U⟩ and ⟨U^3.41⟩ from the 6-hourly output.
2. Check AeroCom AP3 for a 10 m wind variable.
3. Download CCMP v3.1 6-hourly for 2010 and Aug 2024 – Aug 2025 over the three boxes and build the same regional means. This needs the user's Earthdata login.
4. Regress E_SS against ⟨U^n⟩ per set. Compare ERA5 / model wind with CCMP. Add ⟨U^n⟩_obs as a predictor of E in the joint chain (`py/joint_constraint.py` E_SETS).

### Status (2026-12-07)

- CCMP v3.1 is also served by RSS at https://data.remss.com/ccmp/v03.1/ **without a login**: same files as PO.DAAC.
- Monthly means (`w` = mean speed only, no higher moments) are downloaded to `Data/CCMP/monthly/` for 2010 and Aug 2024 – Aug 2025.
- Because the monthly files have no ⟨U^n⟩, `py/ccmp_wind_moments.py moments` streams the daily 6-hourly files and keeps only monthly ⟨U⟩, ⟨U²⟩, ⟨U³⟩, ⟨U^3.41⟩ and the satellite-observation fraction (`nobs > 0`) on a 1° grid in `Data/CCMP/moments/`. Raw files are deleted after use.
  - Four background workers; logs in `Data/logs/ccmp_moments_w*.log`.
  - RSS serves about 0.3 MB s⁻¹ per connection (33 MB per day). Finished: all 25 months are in `Data/CCMP/moments/`.

### Sources

- CCMP v3.1 monthly: https://podaac.jpl.nasa.gov/dataset/CCMP_WINDS_10MMONTHLY_L4_V3.1
- CCMP v3.1 6-hourly: https://www.earthdata.nasa.gov/data/catalog/pocloud-ccmp-winds-10m6hr-l4-v3.1-3.1
- RSS merged 1° monthly: https://remss.com/measurements/wind/wspd-1-deg-product/
- ERA5 strong-wind underestimation offshore: https://wes.copernicus.org/articles/9/1727/2024/

## 6. Marine AOD from a two-group split, cleaner boxes, and MEC / lifetime beyond wind (2026-12-07)

- **Code:** `py/marine_region_screen.py`.
- **Outputs:** `figure/seasalt_constraint/SC8_region_screen.png`, `region_screen.csv`, `region_screen_lever_rule.csv`.

### 6.1 The idea

Treat the column as two groups:
- **M**, the non-absorbing marine group: sea salt + sulfate + their water;
- **A**, the transported absorbing rest: BC + OA + dust.

With ω the column SSA:

$$\mathrm{AOD}=\mathrm{AOD}_M+\mathrm{AOD}_A,\qquad \mathrm{AAOD}=\mathrm{AOD}_M(1-\omega_M)+\mathrm{AOD}_A(1-\omega_A) \tag{5}$$

$$f_A=\frac{\mathrm{AOD}_A}{\mathrm{AOD}}=\frac{\omega_M-\omega}{\omega_M-\omega_A},\qquad \widehat{\mathrm{AOD}}_M=\mathrm{AOD}_0\,(1-\hat f_A) \tag{6}$$

Eq. 6 is a lever rule: the observed SSA sits between the marine and absorbing end members. The marine AOD then splits into SS and SO₄ by AE or by fine/coarse AOD (eq. 2), and the burden follows as B_SS = AOD_SS / MEC_SS.

**MAC "not through the origin".** The same two groups give an exact linear form. With ω_M ≈ 1 and fixed group MECs:

$$\frac{1}{\mathrm{MEC}_{tot}}=\frac{B}{\mathrm{AOD}}=\frac{1}{\mathrm{MEC}_M}+c\,(1-\omega),\qquad c=\frac{1/\mathrm{MEC}_A-1/\mathrm{MEC}_M}{1-\omega_A} \tag{7}$$

- The through-origin fit MAC = k(1 − SSA) assumes c = 0. That is why k came out at only 0.57–0.85 of the median MEC in the sea-salt boxes (figure book SS-A2).
- Regressing B/AOD on 1 − SSA gives the **marine MEC** as 1 / intercept.

Test (current boxes):

| set | 1/intercept = MEC_M (SAO / SPO / STPO) | species MEC_M = (AOD_SS + AOD_SO4)/(B_SS + B_SO4) | r(1/MEC, 1 − SSA) |
|---|---|---|---|
| AeroCom | 4.4 / 4.4 / 4.5 | 4.1 / 4.2 / 3.2 | −0.06 to 0.54 (n = 15) |
| ECHAM 24-25 | 11.5 / 17.5 / 6.1 | – (HAM species AODs exclude water) | 0.05–0.64 |
| ECHAM 2010 | 8.1 / 10.8 / 5.2 | – | 0.37–0.61 |
| ICON 24-25 | 9.6 / 14.1 / 6.1 | – | 0.31–0.49 |

- In AeroCom (species AODs include water) the intercept recovers the marine MEC within 10 % in SAO and SPO, and is 40 % high in STPO.
- The HAM marine MEC per **dry** mass is 1.5–4× the AeroCom value. That is the dry/ambient definition problem again, and an in-situ MEC (ATom, 6.5) can decide it.

### 6.2 Does the absorption route constrain the marine AOD?

f_A from eq. 6 with the observed SSA:
- ω_A is taken from AeroCom: 1 − (AAOD/AOD)/f_A, giving 0.89–0.94.
- Two marine end members: ω_M = 1 (strictly non-absorbing) and ω_M = 0.98, the clean-marine SSA from AERONET island sites (Smirnov et al. 2003).

| box | AeroCom f_A | SPEXone 1 − SSA | f_A (SPEXone, ω_M = 0.98 / 1) | POLDER 1 − SSA | f_A (POLDER, ω_M = 0.98 / 1) | Δf_A per 0.01 SSA |
|---|---|---|---|---|---|---|
| SAO_SOND (current) | 0.16 | 0.029 | 0.13 / 0.34 | 0.065 | 0.70 / 0.77 | 0.16 |
| SPO_DJF (current) | 0.045 | 0.024 | 0.09 / 0.36 | 0.057 | 0.78 / 0.85 | 0.21 |
| STPO_AMJ (current) | 0.078 | 0.064 | 0.97 / 0.98 | 0.042 | 0.49 / 0.65 | 0.22 |
| SSPO_AMJ (new) | 0.035 | 0.019 | −0.01 / 0.20 | 0.044 | 0.32 / 0.47 | 0.13 |
| SIO_DJF (new) | 0.055 | 0.025 | 0.09 / 0.35 | 0.080 | 1.20 / 1.14 | 0.20 |

**Findings:**
- **SPEXone with ω_M = 0.98** gives f_A = 0.0–0.14 in the Southern Ocean and SSPO boxes, consistent with AeroCom (0.035–0.16). In SAO_SOND it gives 0.13 against the AeroCom 0.16.
- **With ω_M = 1** the same data give 0.2–0.4. The answer hinges on the marine SSA floor, which is itself near the retrieval accuracy.
- **POLDER and SPEXone-STPO** imply f_A = 0.3–1.2, which is impossible or far outside every model. The retrieval-limited SSA of section 4 makes the absorption route unusable there.
- **The lever is long.** An SSA error of 0.01 moves f_A by 0.13–0.22, so a ±0.02 SSA uncertainty gives ±0.3–0.4 in f_A.

**Conclusion.**
- In a **clean** box, f_A is small (3–5 % in AeroCom, 90th percentile 17–21 %). So AOD_M ≈ AOD_0(1 − f_A,prior) is nearly assumption-free: the partition error (< 10–15 %) is below the AOD retrieval error. There, the SPEXone SSA is a consistency check (f_A ≈ 0 with ω_M = 0.98), not a constraint.
- In a **mixed** box such as SAO_SOND (f_A 16 %, 90th percentile 39 %), the partition needs the SSA route, which carries ±0.3 in f_A. Choosing clean boxes is therefore the decisive improvement, more than any regression.

### 6.3 Region choice (SC8)

**Screen.**
- **Data:** AeroCom AP3 2010 gridded monthly fields (`Data/AP3_processed_monthly`), regridded to 2.5°, Natural Earth ocean mask.
- **Shares:** taken of the species-AOD sum. Only the 20 models with all five species AODs including water enter (ocean-median ΣAOD_species / AOD ≥ 0.8).
- **Obs:** SPEXone (Aug 2024 – Jul 2025) and POLDER (2010) from the dashboard 1° caches.

| box | lon / lat / season | f_A median (p90) | f_SS | f_SO4 | sd ln AOD_SS | sd ln MEC_SS | sd ln τ_SS | SPEXone sampled | SPEXone AOD / AE₅₅₀₋₈₆₅ |
|---|---|---|---|---|---|---|---|---|---|
| SAO_SOND (current) | 40°W–10°E, 60–25°S, SOND | 0.16 (0.39) | 0.64 | 0.17 | 0.83 | 0.94 | 0.58 | 52 % | 0.14 / 0.61 |
| SPO_DJF (current) | 160–100°W, 62–42°S, DJF | 0.045 (0.21) | 0.73 | 0.20 | 0.82 | 0.91 | 0.55 | 42 % | 0.14 / 0.62 |
| STPO_AMJ (current) | 148–83°W, 23–1°S, AMJ | 0.078 (0.25) | 0.73 | 0.20 | 0.82 | 0.76 | 0.72 | 93 % | 0.15 / 0.48 |
| **SSPO_AMJ** | 180–95°W, 42–25°S, AMJ | **0.035 (0.18)** | 0.81 | 0.15 | 0.79 | 0.77 | 0.58 | 72 % | 0.12 / 0.19 |
| **STPO_W_AMJ** | 180–110°W, 30–8°S, AMJ | 0.045 (0.18) | 0.76 | 0.17 | 0.79 | 0.75 | 0.66 | 91 % | 0.15 / 0.36 |
| **SIO_DJF** | 40–110°E, 60–42°S, DJF | 0.055 (0.28) | 0.70 | 0.19 | 0.83 | 0.93 | 0.58 | 51 % | 0.14 / 0.56 |
| SAO-south SOND | 40°W–20°E, 60–42°S, SOND | 0.085 (0.31) | 0.71 | 0.16 | 0.88 | 0.98 | 0.59 | 33 % | 0.14 / 0.56 |

**Reading:**
- **SAO_SOND** carries South American / southern African smoke and Patagonian dust in SOND: the highest f_A, and the highest AAOD/AOD (0.014 vs 0.003–0.005 elsewhere). Cutting it to 42–60°S halves f_A but also halves the SPEXone sampling.
- **STPO_AMJ** touches the Peru / Ecuador coast (VOCALS region), and SPEXone sees 1 − SSA = 0.064 there, the highest of all boxes. Moving it west (STPO_W_AMJ) lowers f_A from 7.8 to 4.5 %.
- **SSPO_AMJ** is the cleanest box: f_A 3.5 %, SPEXone SSA consistent with clean marine, good sampling. This matches the model finding that unperturbed (pre-industrial-like) aerosol regions are almost all in the Southern Hemisphere, mostly over the ocean (Hamilton et al. 2014).
- **The model spread** of AOD_SS is similar everywhere (sd ln 0.79–0.89). So the clean boxes lose no constraining power.
- **The boxes differ in what is uncertain:** MEC spreads more at high latitudes (0.91–0.98), lifetime more in the subtropics (0.66–0.72). Using both kinds of box helps separate MEC from τ.

**Recommendation.**
- **Clean set for the marine constraint:** SPO_DJF (keep), SSPO_AMJ and STPO_W_AMJ (replacing STPO_AMJ), and SIO_DJF (third basin).
- **Mixed control:** keep SAO_SOND as the box where the two-group split matters, to test eq. 6–7 where f_A is large.
- **Composition contrast:** the SO₄ share differs between boxes (0.15 SSPO_AMJ vs 0.17–0.20 elsewhere) and between seasons (SSPO DJF 0.27). That contrast helps separate SS from SO₄.

**Done and still to do:**
- Polygon specs are written: `Data/cache/dashboard/polygons/{SSPO_AMJ,STPO_W_AMJ,SIO_DJF}.json`.
- Tables built 2026-12-07 (`dashboard/aggregate_box.sbatch`, jobs 30328447–49, about 4 min each, 32 billed CPUs): `Data/cache/dashboard/polygons/<box>_{monthly,seasonal,obs,sampled}.parquet`, with all four sets (pd2024 251, pd2010 221, ICON 392, AeroCom 27 rows) and SPEXone / POLDER.
- Registered in `Data/PPE_regional/extra_regions.csv` (backup `extra_regions.csv.bak-2026-12-07`).
- Check against the screen (seasonal medians):

  | box | f_A AeroCom / PPEs | SPEXone AOD / SSA / AE₅₅₀₋₈₆₅ | POLDER AOD / SSA / AE₅₅₀₋₈₇₀ |
  |---|---|---|---|
  | SSPO_AMJ | 0.032 / ≤ 0.013 | 0.121 / 0.980 / 0.20 | 0.068 / 0.957 / 0.62 |
  | STPO_W_AMJ | 0.039 / ≤ 0.008 | 0.149 / 0.949 / 0.36 | 0.079 / 0.962 / 0.69 |
  | SIO_DJF | 0.046 / ≤ 0.013 | 0.139 / 0.976 / 0.55 | 0.099 / 0.925 / 0.66 |

- These boxes are not yet in the pipeline tables (`ppe_regional_seasonal.parquet`, `aerocom_regional_seasonal.parquet`) that `figure_book.py` and `seasalt_constraint_run.py` read. They need either a regional rebuild or a loader that also reads the polygon tables.

### 6.4 Constraining MEC and lifetime besides wind

| Target | Observable | What the literature says | How to use it here |
|---|---|---|---|
| MEC_SS (ambient) | Sea-salt hygroscopicity | Inorganic sea salt is 8–15 % less hygroscopic than NaCl; recommended κ = 1.1 at 90 % RH; up to 15 % lower AOD in a GCM (Zieger et al. 2017, Nat. Commun.) | HAM already uses κ = 1.1 (section 1). Check the other sets; gives a physical bound on the water share of MEC_M. |
| MEC_SS, MEC_M | In-situ dry mass + ambient extinction per profile (ATom) | Sea salt and aerosol water dominate column extinction in most remote regions; profile AOD agrees with AERONET; AOD accuracy about 30 % (Brock et al. 2021, ACP; ORNL DAAC 2111) | Direct MEC_M = AOD / ∫(SS + SO₄) dz per profile, plus AE from the extinction spectrum: the test data for an offline MEC(AE) relation and for eq. 7 |
| MEC_SS size dependence | Mass vs AOD over ocean | GEOS matched ATom sea-salt mass but under-predicted AOD over the oceans: too little fine sea salt, so MEC too low (Bian et al. 2019, ACP) | Size, not mass, is the MEC lever: use fine/coarse AOD and two AE pairs |
| MEC (dry) | Ground mass scattering efficiencies | Review of about 60 studies 1990–2007 (Hand & Malm 2007, JGR); fine dry sea salt about 4.5 ± 0.9 m² g⁻¹ (value from an abstract mirror, **to check**) | Prior range for dry MEC |
| τ_SS (wet removal, vertical) | Sea-salt profiles to 12 km (ATom PALMS) | Sea salt follows water vapour, so wet scavenging dominates; upper-troposphere sea salt is usually < 10 ng m⁻³ (Murphy et al. 2019, ACP) | Fraction of the column above the MBL per model vs ATom is a lifetime diagnostic that needs no wind |
| τ (vertical extent) | CALIOP extinction-weighted height | AeroCom II models reproduce the ocean latitudinal variation of the mean extinction height better than over land (Koffi et al. 2016, JGR) | Mean extinction height per box as a second vertical check |
| τ_SO4 (accumulation mode) | Fukushima ¹³⁷Cs / ¹³³Xe | Observed e-folding lifetime 14.3 d (13.1–15.7); 19 models 4.8–26.7 d, median 9.4: removal too fast in most models (Kristiansen et al. 2016, ACP) | Prior: model sulfate lifetimes likely biased short |
| τ (dry deposition) | Size-resolved deposition velocity | Parameterisations overestimate accumulation-mode and underestimate coarse-mode dry deposition (Emerson et al. 2020, PNAS) | Sign prior: model SO₄ removed too fast, coarse SS too slowly |
| τ_D = B/D | Na⁺ wet deposition | Global WMO assessment; **all oceans are inadequately sampled** (Vet et al. 2014, Atmos. Environ.) | Only island sites: weak for open-ocean boxes |
| AOD, AE (obs check) | Ship sun photometers (MAN) | Island AERONET oceanic mean AOD₅₀₀ = 0.11, AE₄₄₀₋₈₇₀ = 0.6 (Smirnov et al. 2009, JGR) | Cross-check SPEXone (AE 0.19–0.62) vs POLDER (0.62–0.80) in the clean boxes |
| f_A, SS/SO₄ split | Fine-mode fraction | Marine, dust and smoke separated over the ocean by fine-mode fraction (Kaufman et al. 2005, JGR) | Fine/coarse AOD from SPEXone and POLDER-GRASP (section 3, item 1) |

### 6.5 ATom

**Product.** "ATom: Comprehensive Aerosol Properties, 2016–2018, V2" (Brock et al., ORNL DAAC 2111, openly shared):
- `ATom_aerosol_profiles.nc`: 1 km layers, 0–13 km, per profile, with integrated AOD;
- `ATom_60s_aerosol_data.nc`: composition-resolved mass (sea salt, sulfate, OA, BC, dust, nitrate), dry and ambient extinction and absorption, size distributions.

**Season match:** ATom-2 (Jan–Feb 2017) ↔ DJF boxes; ATom-3 (Sep–Oct 2017) ↔ SOND; ATom-4 (Apr–May 2018) ↔ AMJ. The Pacific and Southern Ocean transects should cross SPO, SSPO and STPO_W; check this with the ATom navigation data (ORNL DAAC 1613). No Indian Ocean coverage, so SIO_DJF has no ATom profiles.

**What it gives:**
- in-situ MEC_M (per dry and per ambient mass) and AE per profile;
- the SS and SO₄ shares of AOD;
- the BC absorption profile, for AAOD_A independent of satellite SSA;
- the fraction of sea salt above the MBL.

The years differ from the model runs (2010, 2024–25), so ATom constrains ratios (MEC, shares, vertical fractions), not the AOD of a given year.

**Access.** The files need NASA Earthdata Login (a test download returned 401; there is no `~/.netrc` on Snellius). After adding an Earthdata line to `~/.netrc`, run `bash jobs/download_atom.sh` to download to `Data/ATom/`.

### 6.6 Revised chain

1. **Box:** clean set (6.3).
2. **Marine AOD:** AOD_M = AOD₀(1 − f_A). f_A comes from the AeroCom/PPE prior; SPEXone SSA with ω_M = 0.98 is the check (eq. 6).
3. **SS vs SO₄:** fine/coarse AOD from SPEXone / POLDER-GRASP where available, otherwise AE (eq. 2). Two AE pairs (see the MEC–AE discussion in `figure/mec_ae_discussion/`).
4. **MEC:** marine MEC from eq. 7. Check it against ATom in-situ MEC and the hygroscopicity bound, then against an offline MEC(AE) relation (Mie, requested from Yone).
5. **Burden:** B_SS = AOD_SS / MEC_SS.
6. **Lifetime:** τ = B/E, with E from CCMP ⟨U^3.41⟩ (section 5). Check τ independently with the ATom and CALIOP vertical fraction, and for SO₄ the Kristiansen / Emerson priors.

**Next steps (status 2026-12-10):**
1. ~~Submit the three box aggregations~~ (done 2026-12-07).
2. **Done (2026-12-10): pipeline tables for the new boxes.** All three jobs COMPLETED; each new box has the same row counts as SPO_DJF, and the old boxes are unchanged (max |Δ| ≈ 1e-7, float32). Chain: It picks up the new boxes automatically (`regions.load_extra_regions`):
   - `rebuild_regional` (PPE + ICON, job 30482741);
   - then `aerocom_obs_regional` (AeroCom seasonal + SPEXone/POLDER, 30482742);
   - then `monthly_tables` (AeroCom + obs monthly, 30482743).
   Tables before the rebuild are in `Data/PPE_regional/pre_newboxes_2026-12-10/` and `Data/tables/pre_newboxes_2026-12-10/`.
3. **Done:** the boxes are in the chain. `MARINE_REGIONS` in `py/joint_constraint.py`, `REGIONS` in `py/seasalt_constraint_run.py`, and the sea-salt and fraction regions in `py/figure_book.py` are now SAO_SOND, SPO_DJF, STPO_AMJ, SSPO_AMJ, STPO_W_AMJ, SIO_DJF. Figure layouts scale with the number of boxes. Regenerated 2026-12-10: `figure/seasalt_constraint/SC1–SC7`, `figure/fire_constraint/FC12–FC16`, `figure/species_book/ss` (27 figures) and `figure_book.pdf`.
4. **Done (2026-12-14): ATom** downloaded and analysed, see section 7.
5. **Done, observation side:** CCMP moments are in the regional tables via `py/ccmp_regional.py`:
   - `Data/PPE_regional/ccmp_regional_{monthly,seasonal}.parquet`, for every ocean box;
   - periods 2010, 2024-25 (SPEXone, Aug–Jul) and 2024-25_icon (Sep–Aug).

   ⟨U^3.41⟩ / ⟨U⟩^3.41 = 1.26–1.89, so a monthly-mean wind would underestimate emission by 26–89 %. The satellite-observation fraction is 0.67–0.88.

   Seasonal box values (2024-25):

   | box | ⟨U⟩ m s⁻¹ | ⟨U^3.41⟩ |
   |---|---|---|
   | SIO_DJF | 10.3 | 4531 |
   | SPO_DJF | 9.1 | 3156 |
   | SAO_SOND | 8.8 | 3124 |
   | SSPO_AMJ | 8.2 | 2256 |
   | STPO_W_AMJ | 7.2 | 1306 |
   | STPO_AMJ | 7.3 | 1109 |

   **Parked (2026-12-14, user decision):** the models are nudged, so wind is not expected to constrain them. The echam stream is also monthly only, so it can give ⟨U⟩ but not ⟨U^3.41⟩; ICON and pd2010 have no wind. `py/echam_wind10_regional.py` is written, but its only run failed (a control-run folder without a member number). Earlier note: no model 10 m wind in the tables (ECHAM has only `stress_water`). Section 5, step 1 (extract `wind10` ⟨U^3.41⟩ from the 6-hourly echam stream) is needed before E_SS can be regressed on wind.

### 6.7 AeroCom AP3 variables beyond wind (server inventory, 2026-12-10)

- **Inventory:** of the 27 models in `legacy/root/extract_data_ap3.sh`, the 2010 files under `/metno/aerocom-users-database/AEROCOM-PHASE-III{,-2019}/<model>/renamed/` on aerocom-users.met.no (`metno` alias). Matrix: `Data/tables/ap3_candidate_variables.csv`.
- **10 m wind** (`uas`, `vas`, `ua10`): MIROC-SPRINTARS only (daily). AeroCom models are nudged, so wind would add little spread anyway.
- **Use of wind without model wind:** take E_SS / ⟨U^3.41⟩_CCMP per model and per PPE member. For nudged models this ratio is the **source-function efficiency**, which is the actual uncertain parameter (Grythe et al. 2014: 3–70 Pg yr⁻¹ across source functions). The wind then normalises the emission; it does not have to vary between models.

| Variable(s) | Models (of 27) | Constrains | Observation |
|---|---|---|---|
| `sconcss`, `sconcso4` (surface concentration) | 17 | H_eff = loadss / sconcss, an effective scale height; diagnoses vertical mixing and wet removal without wind | ATom MBL vs column; cruise / coastal Na (Jaeglé 2011, Grythe 2014) |
| `mmrss`, `mmrso4` (3-D mass mixing ratio) | 10 | vertical profile, fraction above the MBL → lifetime | ATom PALMS profiles (Murphy 2019, Bian 2019) |
| `od550lt1aer`, `od550lt1ss` (fine-mode AOD) | 19 / 8 | fine/coarse split, SS vs SO₄, MEC (size) | SPEXone / POLDER-GRASP fine AOD; replaces the AE regression |
| `od550aerh2o`, `mmraerh2o`, `ec550dryaer`, `od550dryaer` | 11 / 8 / 12 / 6 | water share of AOD → dry vs ambient MEC (the HAM 6–17 vs AeroCom about 4 m² g⁻¹ gap, 6.1) | ATom dry and ambient extinction (Brock 2021); κ_SS = 1.1 (Zieger 2017) |
| `loadlt1ss`, `loadlt25ss` (fine sea-salt mass) | 5 / 6 | fine sea-salt fraction → MEC | Bian 2019 (GEOS: too little fine sea salt) |
| `dryss`, `wetss` | 18 (already local) | dry vs wet removal share of τ | ATom vertical profiles; Emerson 2020 sign prior |
| `emidms`, `emiso4` | 19 / 14 | marine sulfate source, SO₄ share of the marine group | DMS climatology |
| `rh`, `hus`, `pr`, `clt` | 8 / 13 / 11 / 17 | hygroscopic growth and removal drivers | ERA5 / GPCP (precipitation is already used) |

**Priority:**
1. `sconcss` and `sconcso4`;
2. `od550lt1aer` and `od550lt1ss`;
3. `od550aerh2o` / `ec550dryaer`;
4. `mmrss`.

All are monthly, 2010, and use the existing script (set `VARIABLES`, `RENEW=FALSE`).

### Sources (verified online, 2026-12-07)

- Zieger et al. 2017, Nat. Commun. 8, 15883: https://pmc.ncbi.nlm.nih.gov/articles/PMC5500848
- Brock et al. 2021, ACP 21, 15023: https://acp.copernicus.org/articles/21/15023/2021/
- ATom Comprehensive Aerosol Properties V2 (ORNL DAAC 2111): https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=2111 ; guide: https://daac.ornl.gov/ATOM/guides/ATom_Aerosol_Properties.html
- ATom merged data V2 (ORNL DAAC 1925): https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=1925 ; flight tracks (1613): https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=1613
- Kristiansen et al. 2016, ACP 16, 3525: https://acp.copernicus.org/articles/16/3525/2016/
- Emerson et al. 2020, PNAS 117, 26076: https://pmc.ncbi.nlm.nih.gov/articles/PMC7585004
- Hamilton et al. 2014, PNAS 111, 18466: https://pmc.ncbi.nlm.nih.gov/articles/PMC4284559
- Koffi et al. 2016, JGR 121, 7254: https://www.osti.gov/biblio/1324897
- Kaufman et al. 2005, JGR 110, D10S12: https://webarchive.library.unt.edu/web/20130215022555/http://aerocenter.gsfc.nasa.gov/ae/pub/dust-jgr.pdf
- Hand & Malm 2007, JGR 112, doi:10.1029/2007JD008484: https://zendy.io/title/10.1029/2007jd008484
- Vet et al. 2014, Atmos. Environ. 93, 3: https://doi.org/10.1016/j.atmosenv.2013.10.060
- Smirnov et al. 2009, JGR 114, D06204: https://ntrs.nasa.gov/api/citations/20090006866/downloads/20090006866.pdf
- Murphy et al. 2019 and Bian et al. 2019: see section 3.
- CCMP v3.1 at RSS: https://data.remss.com/ccmp/v03.1/

## 7. Constraint without wind: ATom, fine mode, water, vertical share (2026-12-14)

- **Code:** `py/ap3_extra_vars.py`, `py/atom_marine.py`, `py/seasalt_extras_constraint.py`; run with `sbatch jobs/seasalt_extras.sbatch <script names>`. Inputs: `jobs/download_seasalt_inputs.sbatch`.
- **Figures:** `figure/seasalt_constraint/SC9_atom_check.png`, `SC10_constraint_without_wind.png`.
- **Tables:** `atom_summary.csv`, `models_at_atom.csv`, `ss_extras_loo.csv`, `ss_atom_burden.csv` (same folder); `Data/tables/aerocom_extra_regional_monthly.parquet`.

### 7.1 ATom values (ocean 62–8°S, 95 profiles, 24 flight days, all four campaigns)

Models are sampled at the profile positions and months. Ranges are 95 % from a bootstrap over flight days.

| Quantity | ATom | AeroCom at ATom | HAM PPEs at ATom |
|---|---|---|---|
| MEC_SS ambient (m² g⁻¹) | **2.13 (1.91–2.40)** | median 2.7, 16–84 %: 1.9–3.5 | – |
| MEC_SS dry | 0.74 (0.67–0.83) | – | pd2010 0.60, pd2024 0.57 (0.44–0.84) |
| Ambient / dry sea-salt extinction | 2.9 (2.7–3.1) | – | about 9–24 in the boxes (κ-share of the water AOD) |
| Water share of AOD | 0.56 (0.51–0.62) | median 0.73 (11 models) | – |
| Sea-salt column above 2 km | **0.017 (0.007–0.026)** | median 0.15, range 0.03–0.38 (9 models) | – |
| Sea-salt share of AOD | 0.64 (0.55–0.74) | median 0.65 | – |

**f_SS against AE₅₅₀₋₈₇₀** is the same in ATom and in the models:
- ATom profiles: f_SS = 0.849 − 0.531 AE, r = −0.91, n = 95, residual sd 0.10.
- AeroCom models: f_SS = 0.860 − 0.529 AE, r = −0.79, n = 18.

### 7.2 Which observable helps (leave one AeroCom model out, mean RMSE over the six boxes)

| Target | Others' median | First predictor | Second predictor | n |
|---|---|---|---|---|
| f_SS | 0.185 | AE **0.073** | fine-mode fraction 0.119 (both: 0.069) | 13 |
| ln MEC_SS | 0.52 | AE 0.56 | fine-mode fraction 0.61 | 13 |
| ln MEC_SS | 0.47 | AE 0.61 | fine share of AOD_SS 0.43 | 8 |
| ln MEC_SS | 0.35 | AE 0.23 | water share 0.30 | 10 |
| ln τ_SS | 0.59 | precipitation 0.59 | share above 2 km 0.50 | 8 |
| ln τ_SS | 0.69 | precipitation 0.67 | loadss / sconcss 0.72 | 11 |

- **AE stays the predictor of the sea-salt share.** Fine-mode fraction is weaker and adds almost nothing to AE.
- **MEC_SS cannot be predicted reliably from column observables.** The AE skill depends on which models are included (0.23 vs 0.35 for 10 models; none for 13). The direct ATom value is the better constraint.
- **The vertical share is the only new lifetime predictor with some skill**, from 8 models.
- POLDER-REMOTAP 2010 fine-mode fraction is 0.28–0.33 in the boxes; AeroCom medians are 0.38–0.54. Check that both define fine mode by the same size cut before using this.

### 7.3 Burden: B_SS = f_SS(AE) · AOD_obs / MEC_ATom

These numbers use the satellite AOD and AE as delivered. Section 8.2 replaces them.

- **AeroCom (POLDER 2010):** the median model is within about ±20 % of the constrained burden in SAO, SPO and SIO, and 35–55 % above it in STPO, SSPO and STPO_W. Its high-latitude AOD_SS excess is mainly MEC (ln +0.4 to +0.5), its subtropical excess mainly burden (ln +0.3 to +0.4).
- **HAM PPEs:** in SAO, SPO and SIO the burden is 4–11 times too low and the ambient MEC 4–9 times too high. The errors compensate, so AOD_SS looks right. The dry MEC agrees with ATom, so the excess is in the water.
- **The observed AOD is now the largest uncertainty.** SPEXone (0.12–0.15) gives about twice the burden of POLDER (0.07–0.10); the two also cover different years.

### 7.4 Caveats

- **ATom file labels.** In V2.2 `tau_sea_salt` (ambient) equals `tau_dust`, and the ambient sea-salt AOD appears under `tau_biomass_burning`. All optical depths are integrated from the layer extinctions instead.
- **ATom mass is at STP**, extinction at ambient density (Mie test: slope 1.06, where 1 = STP). Converted.
- **Clear-air sampling.** Profiles avoid cloud; mass-weighted RH is about 74 %. Monthly model means include more humid conditions, which raises ambient MEC and water share. The dry MEC and the share above 2 km are less affected.
- **HAM water.** The ambient HAM MEC depends on sharing the water AOD by κ × volume (section 1). Test it with per-species wet extinction if the PPE owners have it.
- **ATom AOD is low** (0.04 over 62–8°S, against satellite box means of 0.07–0.15). Layers below about 160 m and the coarsest particles are under-sampled, and years and months differ. Only ratios are used.
- **The two f_SS–AE relations share physics** (Mie, two size modes), so their agreement supports the slope but is not proof of the absolute AOD_SS.
- **Boxes:** 10 / 11 / 6 profiles in SAO / SSPO / STPO_W in any season, none in SPO, STPO and SIO. The 62–8°S value is applied to all boxes.
- AeroCom models include related versions (ECHAM, TM5, CAM / NorESM, IFS), so the effective n is smaller than listed.
- Excluded: GEOS-Chem surface concentrations (kg kg⁻¹, no air density) and its AE (−1.6); `ec550dryaer` (layer extinction, not a column).

### 7.5 Next

1. **HAM water:** ask the PPE owners for wet extinction per species, or recompute the growth factor at the model RH.
2. **Observed AOD:** resolve SPEXone against POLDER with AERONET / MAN in the clean boxes.
3. Put the ATom MEC in the joint chain as the MEC term for sea salt, in place of the AE relation.
4. Lifetime: compare the sea-salt profiles above 2 km with wet and convective removal per model.

## 8. Final step: aligned boxes, photometer check, ATom MEC in the chain, wind (2026-12-15)

- **Code:** `py/obs_aod_check.py`, `py/seasalt_final.py`; run with `sbatch jobs/seasalt_final.sbatch [noboxes]`. Result page: `py/seasalt_page.py` with `docs/seasalt_page_template.html` (mini paper: introduction, method, results, limits, next steps; SC1, SC2, SC8 and SC9 redrawn).
- **Figure:** `figure/seasalt_constraint/SC11_final.png`.
- **Tables (same folder):** `atom_boxes.csv`, `obs_aod_summary.csv`, `ss_final_chain.csv`, `ss_ship_burden.csv`, `ss_attribution_atom.csv`, `ss_wind_models.csv`, `ss_member_check.csv`.
- **Updated by section 9:** burden ranges now include a 14 % error for using the ATom MEC outside the corridors, so 31 (not 28) of 864 members and 4 (not 3) AeroCom models match the three windiest boxes. "HAM" below means the three PPEs, not the AeroCom HAM run, which has enough sea salt.
- "Windiest boxes" = SAO_SOND, SPO_DJF, SIO_DJF (highest CCMP ⟨U^3.41⟩). "HAM" = ECHAM 2010, ECHAM 2024-25 and ICON 2024-25.

### 8.1 Model boxes on the ATom flight corridors (Feb, May, Aug, Oct)

| Box | Profiles | ATom MEC_SS ambient (95 %) | AeroCom median | ATom MEC_SS dry | HAM dry (ECHAM 2010 / 2024-25) |
|---|---|---|---|---|---|
| ATOM_PAC_S | 21 | 2.15 (1.78–3.19) | 2.98 | 0.74 | 0.79 / 0.74 |
| ATOM_PAC_N | 35 | 1.94 (1.71–2.21) | 2.39 | 0.69 | 0.53 / 0.52 |
| ATOM_ATL_S | 16 | 2.14 (1.74–2.56) | 2.33 | 0.78 | 0.64 / 0.64 |
| ATOM_ATL_N | 23 | 2.05 (1.82–2.28) | 2.37 | 0.71 | 0.59 / 0.57 |

ATom is the same in all four corridors within its uncertainty. This supports one value (2.13) for all constraint boxes. ICON is not aggregated here.

### 8.2 Satellites against sun photometers, and the burden

Same-day matches south of 5°S with ships (MAN) and islands (AERONET), level 2.0. Ranges are 95 %, bootstrap over cruise / site months.

| | n | AOD ratio | AE bias (median) |
|---|---|---|---|
| POLDER 2010 | 199 | 1.02 (0.91–1.12) | +0.14 (0.04–0.28) |
| SPEXone 2024– | 55 | **1.32 (1.18–1.52)** | −0.22 (−0.26 to −0.12) |

Both biases are removed. The SPEXone / POLDER burden ratio falls from 2.05 to 1.10 (geometric mean; by box 0.85–1.48). Ships-only uses MAN AOD and AE in the box and season, all years.

| Burden (mg m⁻², 16–84 %) | POLDER | SPEXone | Ships only | AeroCom | ECHAM 2010 | ECHAM 24-25 | ICON 24-25 |
|---|---|---|---|---|---|---|---|
| SAO_SOND | 20.6 (17–24) | 20.9 (17–25) | 20.5 (17–24) | 18.6 | 4.9 | 6.3 | 4.3 |
| SPO_DJF | 23.3 (20–27) | 19.9 (16–24) | 14.4 (7–18) | 24.7 | 5.3 | 4.3 | 3.1 |
| SIO_DJF | 26.8 (23–31) | 23.0 (19–27) | 16.2 (13–20) | 20.4 | 3.0 | 4.2 | 3.4 |
| SSPO_AMJ | 20.0 (17–23) | 29.5 (26–34) | 18.9 (11–23) | 25.0 | 22.7 | 16.3 | 8.3 |
| STPO_AMJ | 21.7 (18–25) | 24.5 (20–29) | 21.1 (18–24) | 28.8 | 40.8 | 30.2 | 9.5 |
| STPO_W_AMJ | 21.5 (18–25) | 30.6 (26–35) | 17.5 (14–21) | 24.4 | 40.4 | 28.2 | 9.8 |

- **AeroCom:** the median is inside the observed range in all six boxes, but only 3 of 23 models are inside in all three windiest boxes.
- **HAM:** the median burden in the windiest boxes is 3–9 times too low (3–5.5 times against ships only). 28 of 864 members are inside the range in all three: 23 ECHAM 2024-25, 5 ICON, 0 ECHAM 2010.

### 8.3 Error split: median model / constrained (geometric mean over the boxes)

| Windiest boxes | MEC | Burden | Lifetime | Emission | AOD_SS |
|---|---|---|---|---|---|
| AeroCom | 1.6 | 0.90 | 1.1 | 0.68 | 1.4 |
| ECHAM 2010 | 5.4 | 0.18 | 2.0 | 0.09 | 0.89 |
| ECHAM 24-25 | 7.1 | 0.23 | 2.4 | 0.09 | 1.6 |
| ICON 24-25 | 6.6 | 0.17 | 1.6 | 0.10 | 1.1 |

Burden and MEC errors cancel in HAM, so AOD_SS alone does not reveal them. The MEC column depends on the κ × volume split of the water; the burden column does not.

### 8.4 Wind

- **Wind does not separate members.** Ocean wind stress differs by 0.4–1.0 % between ECHAM 2024-25 members, sea-salt emission by 69–76 %. ECHAM 2010 and ICON have no wind output.
- **Month to month, all models follow CCMP ⟨U^3.41⟩ within a box:** median r 0.95 (AeroCom), 0.76 (ECHAM), 0.89 (ICON).
- **Across boxes HAM does not.** Emission per ⟨U^3.41⟩ (µg m⁻² d⁻¹ per (m s⁻¹)^3.41) is 1.7–2.8 in the windiest boxes and 6–16 in the others. Constrained: 21–29 and 27–47; AeroCom 15–18 and 19–24.
- The windiest boxes also reach the coldest water. Too steep a temperature dependence of the HAM source would give this pattern. Tested in 9.4.

### 8.5 Caveats

- **Clean-sky AOD:** ships give 0.05–0.07 in the boxes, below the corrected satellites (0.07–0.11). One mean ratio over matches with AOD ≈ 0.10 may under-correct.
- **Few matches:** SPEXone 55, 38 of them at islands. Ships-only has 7 days in SPO_DJF and SSPO_AMJ.
- **AE wavelengths:** photometer AE is 440–870 nm, satellites and models 550–865/870 nm.
- **ATom MEC:** the largest particles are missed (true burden higher); clear-air RH of about 74 % (burden lower if the boxes are moister).
- **Lifetime** is only known within a factor of 1.7, so emission is too. Emission also depends on each model's largest emitted size.
- **The AE correction was added after the AOD-only result.** Both biases come from the same matches; the AOD-only chain is kept in `ss_final_chain.csv` (`obs_aod`).
- **MAN data policy:** co-authorship must be offered to the cruise PIs before publication.

### 8.6 After this plan

1. Wet extinction per species from the PPE owners, to test the HAM water.
2. HAM sea-salt emission per wind against SST.
3. Parameters shared by the 28 matching members.

## 9. Storyline, sensitivity, verification, wind check (2026-12-15)

- **Code:** `py/seasalt_sensitivity.py`, `py/seasalt_appendix.py` (`jobs/seasalt_sensitivity.sbatch`); `py/era5_wind_check.py` (`jobs/era5_wind.sbatch`). Order: `seasalt_final` → `seasalt_page` (writes `ss_member_check.csv`) → `seasalt_sensitivity` → `seasalt_page`.
- **Tables:** `sens_*.csv`, `ver_v*.csv`, `app_*.csv`, `era5_wind_*.csv` in `figure/seasalt_constraint/`; ERA5 moments in `Data/ERA5/moments/`.

### 9.1 Storyline

1. Models with AOD within 20 % of corrected POLDER differ 7-12 times in sea-salt burden (5-95 %).
2. In-situ extinction per gram (ATom) breaks this degeneracy.
3. The PPEs are 3-9 times too low over the windy, cold boxes. Tuning ECHAM 2024-25 cannot repair it: the source pattern is wrong.
4. The missing emission follows cold water, which points to the temperature dependence of the source.
5. For high impact: carry it to CCN and forcing with the pre-industrial runs. Not done.

### 9.2 Sensitivity

- **Burden variance:** MEC used in another region 42 %, share relation 38 %, MEC sampling 7 %, satellite AOD 7 %, satellite AE 6 %. **Emission variance:** lifetime 85 %.
- **Choices (mean over boxes):** SPEXone uncorrected 1.81x, share relation from the PPEs 1.42x, SPEXone corrected 1.10x, ships only 0.80x, modelled MEC 0.78x; the others within 12 %.
- **Parameters (pd2024):** wind exponent 50 % and coarse emission scale 37 % of the burden variance. Lifetime varies by only 10 % in the PPE.
- **Spread (5-95 %):** AeroCom burden range cut by 54-83 % (mean 72 %), emission by 40-78 % (mean 62 %). Against all models together the emission range grows, because the PPEs are narrow and biased low.

### 9.3 Verification

| Test | Result |
|---|---|
| V1 each AeroCom model as truth | median error 1.12x (1.44x without constraint); 97 % within a factor of 2; +17 % bias in the windiest boxes |
| V2 ATom measured mass, corridors | satellites + chain 1.3-2.2x above ATom; ECHAM 2.3-3.1x below ATom in PAC_S (ATom 95 % range 5-27), 1.3-2.5x above in the two low-latitude boxes |
| V3 months and year not used | POLDER 1.27x (constant per box 1.31x); SPEXone 1.41x (constant 1.28x): modest skill |
| V4 24 matching pd2024 members | 2.3-4.1x too much in the warmer boxes, AOD 2.3-4.6x too high; 0 of 200,000 emulated settings fit six boxes, 1 within a factor of 2 |
| V5 AeroCom ECHAM6.3-HAM2.3 vs pd2010 median | 5-7x the burden, 1.5-1.7x the AOD (windiest boxes) |

Still to do: a re-simulation with only the sea-salt source or its SST dependence changed (decisive), and surface sea salt at coastal Antarctic stations and on ships (closest to an outflow: no or little local source).

### 9.4 Temperature and wind

- Emission per U^3.41 from 6 to 26 C: PPEs x7-9, AeroCom x1.4, constrained x1.2 (POLDER) to x2.3 (SPEXone). Six boxes; SST, season and latitude are confounded.
- pd2024 uses `nseasalt = 7` (Long et al. 2011; with the Sofiev et al. 2011 SST dependence according to Tegen et al. 2019). The source of the AeroCom HAM run is not confirmed.
- ERA5 against CCMP: mean wind -4 to +0.5 %, emission -1 to -12 %. Against RSS radiometers (2010): emission +16 to +22 % in the windiest boxes, -6 to -10 % elsewhere. 2-degree averaging: -2 to -7 %. All small against the 8-17x emission gap.
- ECHAM stress is 0.96-1.21x the ERA5 bulk stress if the stored value is the mean stress magnitude; it does not fit a vector mean. To be confirmed.

### 9.5 Absorption and fine mode (page appendix)

- 1-SSA: satellites 2-21x the AeroCom median, and they disagree on the pattern. Not usable.
- POLDER-REMOTAP FMF 0.28-0.33 gives f_SS 0.76-0.83 (AE: 0.50-0.64), so a 29-53 % higher burden.

## 10. Validation, exact ATom regions, OSSE, attribution, meteorology (2026-12-16)

Answers the list of 2026-12-16. Where numbers differ from sections 8 and 9, this section holds: the chain now uses harmonized satellites and a wider MEC transfer error. Results are on the page (`py/seasalt_page.py`, `py/seasalt_page_extra.py`).

### 10.1 Decisions

| Change | Reason |
|---|---|
| Harmonized SPEXone and POLDER are the default in `seasalt_final.py` (raw values before) | The raw satellite mean is not sampled like the model mean. POLDER AE stays raw: pd2010 has no 870 nm output |
| MEC transfer error 0.34 (ln) in the three windiest boxes, 0.14 elsewhere (`S_TRANSFER`; 0.14 everywhere before) | OSSE: the old 68 % range held the truth in only 41 % of the windy-box cases; now 69 % |
| VIIRS is a check, not a fourth estimate | Largest ocean bias, least comparable AE, no 2010 data |
| ICON-HAM re-run is the first next step, before ECHAM | Same cold-water deficit, easier to run |

### 10.2 Results

- **Burden, POLDER / SPEXone, mg m⁻²:** SAO 14.7 / 19.5, SPO 20.6 / 19.8, SIO 27.8 / 21.5, SSPO 19.1 / 28.5, STPO 22.5 / 24.8, STPO_W 21.0 / 29.4. PPEs 3-9x too low in the windiest boxes; AeroCom median inside the range in all six.
- **Members matching the three windiest boxes:** 60 of 864 (36 pd2024, 24 icon2025, 0 pd2010). No setting of 200,000 emulated fits all six boxes; 3 come within a factor of 2.
- **AERONET and ships:** SPEXone ratio 0.97 over land, 1.20 at coasts and islands, 1.12 against ships (23 matches); +0.042 where AOD < 0.1. POLDER 1.02, 1.11, 0.99. VIIRS 1.24-1.30 over ocean.
- **VIIRS burden, windiest boxes:** 23-31 mg m⁻². Does not rescue the PPEs.
- **Exact ATom boxes and months:** constrained 19-27 (error 15-20 %), AeroCom 21-24, ATom mass 11-16. ATom saw AOD 0.04-0.05 where the satellites average 0.07-0.12; scaled to the satellite AOD it gives 22-34.
- **OSSE, RMS factor in the windiest boxes:** burden 1.48 as used, 1.81 without ATom, 1.28 with MEC measured in the box, 1.34 with the share known, 1.47 with perfect AOD. Emission 1.91; 1.48 with lifetime known. With a pd2024 member as truth the 68 % range holds it in only 39 % (windiest) and 3 % (other) of cases.
- **Attribution, windiest boxes:** emission about 0.1x, lifetime 1.6-2.4x, MEC 5-7x; they cancel in AOD_SS.
- **Wind:** only MIROC-SPRINTARS archived it: 3-20 % more emission than ERA5 wind. ERA5 against CCMP -1 to -12 %.
- **Humidity:** not nudged (only vorticity and divergence). pd2024 is +3 to +4 points against ERA5 in SAO and SPO, about equal in SIO, -4 to -5 in the tropical Pacific. MEC changes 1.5 % per point, so below 10 %.
- **Mixing height:** ERA5 0.8-1.0 km; CAM5-ATRAS 0.36-0.60, SPRINTARS 0.7-1.0, INCA 1.2-1.5. Most models keep 9-30x more sea salt than ATom at 2-3 km; SPRINTARS and GEOS do not.
- **Vertical profiles:** ten runs of nine models archived sea-salt profiles (page, Appendix E).

### 10.3 Caveats

- Harmonized POLDER uses the spatial pattern of pd2010, which is under test. It matters in SAO: 0.063 harmonized, 0.088 raw, 0.069 ships.
- The transfer error was tuned on the AeroCom truths, so its coverage there is not independent evidence.
- The aircraft mass verifies the burden only within a factor of about 2.4.

### 10.4 Code

- **New:** `obs_harmonized.py`, `obs_validation.py`, `get_viirs_aeronet.py`, `seasalt_exact_osse.py`, `era5_met_check.py`, `atom_figures.py`, `atom_dashboard_table.py`, `icon_polygons.py`, `seasalt_page_extra.py` (all in `py/`), `dashboard/atom.py`, `dashboard/static/atom.html`.
- **Bug fixed:** the dashboard read the ICON box tables one month late, because the time stamp is the end of the mean. Tables repaired; originals in `Data/cache/dashboard/polygons/_before_icon_fix/`. The sea-salt chain was not affected.
- **Data:** on jzhang2 `Data` links to `/projects/prjs2432/AeroCom_Error/Data`; ICON PPE files in `/projects/prjs2432/ICON-HAM-PPE_24_25/PD`.

### 10.5 Next

1. ICON-HAM, three one-year runs: present source, no temperature dependence, second source function. Output AOD and water per mode, sea-salt profiles, RH, 10 m wind. Needs the present source scheme from the ICON team.
2. Extinction per gram in the windy boxes (other Southern Ocean flights, ship nephelometers).
3. Surface sea salt at coastal Antarctic stations and on ships.

## 11. Cross term, OSSE detail and AE 440-550 nm (2026-12-16)

*The covariance numbers in 11.1 and the open problems in 11.4 are superseded by section 12.*

**11.1 Cross term.** AOD_SS = E tau MEC is a product, so ln errors add exactly (residual < 1e-14) and there is no cross term. The fire
analysis uses a linear split and needs one. For factor-10 errors the linear cross term would be -4.3 to -5.8 times the constrained AOD_SS
in the windy boxes (`error_correlations.csv`). Errors can still be correlated: the OSSE gives the covariance terms of the mean-square ln B
error (`osse_cross_terms.csv`, `py/seasalt_osse_detail.py`): AeroCom truth, windy +8 %; ECHAM 2024-25 -56 %, ICON -126 % (share and MEC
errors cancel); in the other boxes +30 % for both. The stated uncertainty treats inputs as independent, which holds only for AeroCom truths.

**11.2 OSSE on the page.** Section 4 now has the five steps, the assumed errors and the burden error per box; Appendix F (cross term) and
G (per truth model, emission, perfect inputs for three kinds of truth, joint terms) are new. No new simulation was run.

**11.3 AE 440-550 nm.** SPEXone measures about 385-770 nm, so 865 nm is extrapolated. `py/seasalt_share_ae440.py` -> SC13 and page figure.
ATom: f = 0.92 - 0.48 AE, r -0.91. AeroCom: f = 0.86 - 0.51 AE, r -0.70, leave-one-out error 0.13 (0.10 with 550-870 nm).

**11.4 Open problems.** (a) The photometer AE is 440-870 nm but the satellite AE is 550-865 nm, so the AE correction (SPEXone -0.22,
POLDER +0.14) mixes wavelength pairs; SPEXone burdens are provisional. (b) SPEXone files hold no AOD below 0.05 (checked 2024-12, 2025-05).
(c) To do, if agreed: validation and chain with AE 440-550 (ICON 440-670), old results kept beside the new ones.

## 12. Chain repeated with AE 440-550 nm (2026-12-16, SLURM job 30652251)

**12.1 What changed.** `py/ae_pair.py` holds the wavelength pair for the whole chain (default 440-550; `AE_PAIR=550-865` gives the old chain,
`SS_OUT` another folder). With the old pair the new code reproduces every earlier CSV and parquet value (difference 0). Old results:
`figure/seasalt_constraint_ae550-865/`. Run: `jobs/seasalt_ae_rerun.sbatch`.
- Share relation: f = 0.86 - 0.51 AE over AeroCom; leave-one-out error 0.13 (0.10 at 550-865; the 0.07 used before came from 13 of 19 models).
- Photometer AE: 440-870 nm converted with the ATom fit AE(440-550) = 1.064 AE(440-870) + 0.106. The direct value scatters by 0.6-0.8 on ships.
- Model check: a model whose AE leaves -0.5..2.5 in a third of the boxes loses its AE (CAM5_CTRL2016). Four models have no usable 440 nm AE.
- POLDER AE is now harmonized too (pd2010 has 440 nm).
- SPEXone's 0.05 AOD cut-off is kept as it is (decided 2026-12-16).

**12.2 Results.** Burden, mg m-2, POLDER / SPEXone / ships:

| Box | POLDER | SPEXone | Ships |
|---|---|---|---|
| SAO_SOND | 14.2 | 19.8 | 18.2 |
| SPO_DJF | 16.5 | 16.2 | 11.3 |
| SIO_DJF | 25.2 | 17.5 | 13.5 |
| SSPO_AMJ | 16.0 | 26.7 | 16.1 |
| STPO_W_AMJ | 17.7 | 25.5 | 15.2 |
| STPO_AMJ | 19.9 | 21.8 | 18.5 |

- SPEXone / POLDER burden: 2.27 uncorrected, 1.16 corrected (0.69 to 1.66 per box).
- Windy boxes: ensembles 3 to 8 times too low (2 to 5 against ships), emission 6 to 17 times; 113 of 864 members match all three.
- The share relation is now the largest burden term (59 % of the variance), then ATom MEC used elsewhere (31 %).
- OSSE, AeroCom truth, windy: burden error 1.53x; share known 1.31x; MEC in the box 1.33x; both 1.05x. Joint term +16 % (AeroCom), +14 % (ECHAM), -10 % (ICON).
- Weaker than before: predicting unseen months is no better than a constant per box (POLDER 1.33x both; SPEXone 1.48x against 1.39x).

**12.3 SPEXone AE.** The low bias stays at 440-550 nm: -0.16 (-0.28 to -0.03) south of 5S; -0.16 coasts, -0.24 ships, -0.26 land.
So the extrapolated 865 nm value is not its cause.

**12.4 Page and figures.** The page is the full workflow document: no abstract, summary in section 7, wind section, box sheets (Appendix H),
satellites against photometers (I), choice of the pair (J). Every page figure and table is saved as `figure/seasalt_constraint/PG_*.png`
with `py/export_page_figures.js` (needs Playwright).

**12.5 Open.** (a) POLDER compresses AE, so one constant shift is right only near the AE of the matches. (b) The share relation: test FMF and AE
together, or weight the AeroCom models. (c) Water per size mode, ICON-HAM rerun: as in section 10.

## 13. Notebook rebuilt, lifetime added (2026-12-16)

**13.1 Files.** `notebooks/AOD_SS_ERROR.py` is the source and `notebooks/AOD_SS_ERROR.ipynb` the executed notebook. The old one is
`legacy/notebooks/AOD_SS_ERROR_2026-10.ipynb`. The notebook calls existing functions only. Its figures are `figure/seasalt_constraint/NB_*.png`.
On the page, lifetime has its own results section and Appendix K (`py/seasalt_page_lifetime.py`).

**13.2 Method unchanged.** The error split is still the logarithmic one, emission + lifetime + MEC, which is exact and has no cross term.
Only the look follows the notebooks: density for ensembles, stacked columns, same colours for the three terms.

**13.3 Lifetime.**
- AeroCom: 0.28 to 0.38 d in the windy boxes, 0.60 to 0.82 d elsewhere; models differ by a factor 3 to 5. Dry removal is 63 to 73 %.
- Rain and AE hardly predict it: r(1/lifetime, rain) 0.14 to 0.42, |r| with AE at most 0.17, none significant.
  Leave-one-out error 1.77x, against 1.74x for the plain model median.
- It follows MEC better (r 0.72 to 0.77 in all boxes, leave-one-out 1.56x). This is a check only, not part of the chain.
- OSSE, windy boxes: for an AeroCom-like truth the emission error is 1.73x, against 1.47x for the model median. The burden is 1.45x against 1.79x.
  For ensemble-like truths the chain is much better (ICON 2.21x against 8.71x, ECHAM 3.08x against 8.86x).

So the burden is the firm result, and the emission is only as good as the lifetime.

**13.4 MEC or particle size as lifetime predictor: tested, not adopted.** Script `py/seasalt_lifetime_predictor.py`, tables `lifetime_predictor_*.csv`,
notebook section 5.7, page Table K2. OSSE, emission error (RMS over all noise realisations, so slightly larger than in 13.3):

| Lifetime from | Windy AeroCom | Windy ECHAM | Windy ICON | Other AeroCom | Other ECHAM | Other ICON |
|---|---|---|---|---|---|---|
| Rain + AE (chain) | 1.82 | 4.52 | 2.85 | 1.91 | 1.66 | 2.07 |
| Model median | 1.72 | 4.93 | 3.02 | 1.82 | 1.74 | 2.94 |
| MEC | 1.75 | 3.06 | 2.14 | 1.59 | 1.95 | 6.74 |
| MEC at ATom profiles | 1.59 | 3.92 | 2.47 | 1.85 | 1.71 | 3.10 |

- Dry removal rate (stand-in for size) follows lifetime, r -0.81 to -0.88, but it is part of 1/lifetime and cannot be observed here.
- For the real observations in the windy boxes MEC would give 0.22 to 0.31 d instead of 0.26 to 0.34 d.

**13.5 IFS.** Particles up to 20 um (user; Remy et al. 2019: bins to 20 um radius at 80 % RH) explain the lifetime of 3 to 6 h.
IFS expresses sea-salt mass at 80 % RH, 4.3 times the dry mass. If CY45R1/CY46R1 were not converted for AeroCom, MEC is 4.3 times too low and
burden and emission 4.3 times too high. Then r(MEC, lifetime) falls from 0.75-0.81 to 0.23-0.45. Not confirmed; ask the IFS group.
These two models have no rain in the files, so they are not in the lifetime plane.

**13.6 Colours.** The page uses the notebook colours for the ensembles; observations changed from blue to purple because ECHAM 2010 is blue.

## 14. IFS as dry mass, dry/wet removal, sulfate, smoke, burden alone, VIIRS (2026-12-16)

**14.1 IFS.** `py/ifs_dry.py` divides IFS sea-salt mass, emission and deposition by 4.29 when tables are read (updated 2026-12-17).
Source: CAMEO D1.6, Table 3 (https://www.cameo-project.eu/sites/default/files/2024-08/CAMEO-D1-6-V1.0.pdf). Its 0.503 at 80 % RH is taken as dry/wet radius: 1183/2165/0.503^3 = 4.29, the same as 4.3 in Remy et al. 2019. Read as a mass ratio it would be 1.99.
Stored files are not changed; the dashboard has one sentence about it. Outputs as reported: `figure/seasalt_constraint/before_ifs_dry/`; with the first factor, 3.36 (kappa 1.28): `figure/seasalt_constraint/ifs_factor_3.36/`.
- Observed burden, lifetime and emission are the same as before.
- Windy boxes, CY45R1/CY46R1: MEC 1.11/1.03 -> 4.76/4.41 (other models 3.52); burden 3.6/3.0 -> 0.85/0.70 times the median; emission 9.1 -> 2.1 times.
- CY42R1 becomes too low (burden 1.38 -> 0.32 times the median, MEC 10), so its file may already be dry. Treated like the others; ask Samuel Remy.
- Supersedes 13.4 and 13.5: r(MEC, lifetime) falls from 0.75-0.81 to 0.15-0.46, not significant in any box.

**14.2 Dry and wet removal apart** (`py/seasalt_drywet.py`). Not adopted.
- AE predicts the dry rate only without CY45R1/CY46R1 (r 0.55 to 0.81, error 1.78x against 2.11x). With them there is no gain (2.38x against 2.35x).
- The rate rises with AE. Size would give the opposite sign, so AE is not a size signal here.
- Humidity (r -0.51, 8 models) and the surface fraction (6 to 8 models) do not beat the mean. Wet removal hardly follows rain (r 0.20). ERA5 rain was not tested apart.
- Inside each model the wet rate follows rain (monthly r 0.56 to 0.85). Across models the same 3 mm/day removes 0.5 to 1.9 burdens per day: the scavenging schemes differ.
- IFS: rain formation x cloud fraction x fixed 0.9 (sulfate 0.7), fixed washout efficiency. HAM: depends on particle size and cloud type. Wave height is in neither.

**14.3 Sulfate** (`py/seasalt_so4.py`; composition in 14.8). Median share 10 to 18 % of AOD in AeroCom, 20 to 52 % in the ensembles (windy boxes); 1 % of AeroCom deposition.
Doubling it changes the retrieved sea-salt AOD by -5 to +2 % (AeroCom), up to 10 % (ensembles). With AE of SO4 at 1.3 to 2.1: -13 to +7 %, ICON -38 to +24 %.

**14.4 Smoke and sea salt** (`py/smoke_salt_screen.py`, `py/smoke_salt_split.py`). AE with 1-SSA does not lower the error in the SE or SW Atlantic,
because 1-SSA of the smoke itself differs by a factor of 3 between models. It needs measured smoke absorption.

**14.5 VIIRS, satellite by satellite** (`py/get_viirs_l2.py`, `py/viirs_l2_check.py`). 649 to 673 matches each, against 55 for SPEXone.

| Equal weight per site | AOD ratio | AE bias (550-865) | AOD ratio without La Reunion (all matches) |
|---|---|---|---|
| SNPP v2.0 | 1.38 (1.29-1.49) | -0.20 | 1.21 |
| NOAA-20 v2.1 | 1.25 (1.18-1.33) | -0.17 | 1.12 |
| NOAA-21 v2.1 | 1.22 (1.14-1.31) | -0.29 | 1.08 |

- Same days: NOAA-21/SNPP 0.85 (0.83-0.88), NOAA-21/NOAA-20 0.97 (0.95-1.00), NOAA-20/SNPP 0.96 (0.93-0.99). NOAA-20 v2.1/v2.0 0.99.
- Corrected one by one, the satellites agree within 4 to 8 % in the boxes (8 to 9 % before).
- La Reunion reads about 2x high on SPEXone and all VIIRS, not on POLDER 2010. Without it SPEXone is 1.19 instead of 1.32, burden +11 %. Chain unchanged.
- Two Amsterdam Island days with photometer AOD above 1 are left out (3.3 and 1.1; VIIRS sees 0.11 to 0.18).
- SNPP has no daily v2.1 files, so its v2.0 correction is applied to v2.1 monthly means.

**14.6 Burden alone** (`py/seasalt_burden_only.py`). POLDER, SPEXone, VIIRS and ships combined: 18.2 to 22.0 mg m-2 in all boxes, sd of ln 0.28 to 0.30, windy 0.46.
- Windy boxes, members below the 5-95 % range: ECHAM 2010 86-100 %, ECHAM 2024-25 66-85 %, ICON 83-94 %, AeroCom 8-16 %.
- All six boxes inside: AeroCom 40 %, ICON 3 %, ECHAM 0 %.
- It narrows the AeroCom spread by 48 to 58 % outside the windy boxes, hardly inside them (-2 to +12 %).
- OSSE error, chain against model median: windy AeroCom 1.53/1.70, ICON 2.21/5.90, ECHAM 2.42/4.26; other 1.23/2.18, 2.09/3.67, 1.41/2.04.

**14.7 Open.** CY42R1 already dry? Smoke absorption from aircraft. Cause of the La Reunion bias.


**14.8 AOD composition and AOD error split** (`py/seasalt_composition.py`, 2026-12-17).
- AeroCom, mean share of AOD: sea salt 62 to 77 %, sulfate 14 to 19 %, together 78 to 92 %. Ensembles: sulfate 22 to 52 % in the windy boxes. Satellites through AE: sea salt 35 to 64 %.
- AE does not predict sulfate (error 55 to 90 % of its value). Sum of sea salt and sulfate: 10 to 19 %; sea salt alone: 13 to 29 %.
- Perfectly known sulfate lowers the windy burden uncertainty only from 1.58 to 1.53. Use the sum for AOD, keep sea-salt burden as the headline, no separate sulfate constraint.
- AOD split, windy boxes, ensembles: +0.08 to +0.12 from MEC, -0.09 to -0.11 from emission, net +0.01 to +0.05. About 80 % of the single errors cancel (AeroCom 65 %).

## 15. Sea salt with sulfate, wind in the error split, source functions, vertical profiles (2026-12-17)

Code: `py/seasalt_so4_joint.py`, `py/seasalt_source_functions.py`, page data `py/seasalt_page_joint.py`, notebook `notebooks/AOD_SS_SO4_ERROR.ipynb` (figures `NB4_*.png`).

**15.1 Sum of sea salt and sulfate.** Leave-one-out error, sum / sea salt alone: AOD 0.90 (0.86-0.95), burden 0.93 (0.91-0.96), emission 0.94 (0.90-0.98).
- The gain is not from AE: in the windy boxes r(AE, share of the sum) is -0.25 to -0.41, not significant. The share is high and similar in most models.
- Use the sum for AOD, sea salt alone for the burden, both for emission. The emissions agree within 15 % in 9 of 12 cases; the sum is up to 1.5 times higher for SPEXone (SPO, SIO).
- The split of mass into salt and sulfate comes from ATom (13 % sulfate). Lifetime limits the emission (factor 1.8). The median model is closer (1.84 against 2.02) when the truth is AeroCom-like.

**15.2 Wind.** Emission error = wind (ERA5 on 2 degrees / CCMP, U^3.41) + source function. Wind: -8 to -10 % windy, -13 to -15 % other; below 0.02 in AOD. Source function: 7 to 8 times too low in the windy boxes. ERA5 stands in for the wind of every model.

**15.3 Source functions with CCMP wind and SST against B / tau** (dry diameter up to 10 um, 12 cases inside the 16-84 % range).
- Grythe 2014 12; Smith & Harrison 10; Andreas, Gong x Jaegle 9; Gong, Sofiev at 25 C 8; Monahan 5; Sofiev 1; Salter, Smith 1993, Long, Long x Sofiev (ECHAM-HAM default) 0.
- Depends on the size limit: at 20 um Gong and Gong x Jaegle 12, Smith 1993 11, Grythe 5. The ECHAM-HAM default is 0 everywhere.
- Open: our global totals are 61 to 81 % of the published ones (Andreas 41 %, Salter 35 %). Third-mode amplitude 6.8 (Smith & Harrison, Grythe) taken as 6.8e-3, probably a misprint, not checked in the original.
- Replacing the source without tuning gives 0.8 to 1.1 of the constrained emission with Smith 1993 or Salter, 2.7 to 3.3 with Grythe. Choose the function by its wind and temperature dependence, then scale to the burden.

**15.4 Vertical profiles.** Layer depth and share above 2 km do not predict the lifetime of sea salt or of the sum. Sulfate lifetime follows its depth (ln error 0.75 -> 0.47), partly because both contain the burden. The link with MEC disappears without IFS. [2026-12-17: the 3-D sulfate fields do exist on the met.no server; tested in section 16.]

**15.5 To do**
- [ ] La Reunion: SPEXone and VIIRS read about 2x the photometer, POLDER 2010 not. Check station height, cloud, volcanic plumes, open water upwind.
- [ ] IFS CY42R1 already dry? The user recalls that the humidity table came around cycle 45 and is asking Samuel Remy. Confirmed by the user: Table 3 is a radius ratio, the mass is at 80 % RH.
- [ ] Source-function totals and the coefficient 6.8.
- [x] Wind part with the models' own 10 m wind (16.5).

## 16. What could constrain the lifetime (2026-12-17)

Code: `py/ap3_lifetime_vars.py`, `py/echam_lwp_regional.py`, `py/seasalt_lifetime_screen.py`, `py/seasalt_viirs_value.py`, `py/seasalt_model_wind.py`, `py/smoke_salt_mixed.py`. Notebook sections 8 to 10 (NB4_11 to NB4_18). Download list `jobs/ap3_lifetime_files.txt`, 111 files.

**16.1 Level and pattern: the main result.** The lifetime differs between models mostly by one factor that is the same in all boxes.

| Quantity (models) | Level, factor | Pattern, factor |
|---|---|---|
| sea-salt lifetime (23) | 1.77 (90 % of the variance) | 1.21 |
| sea-salt emission (23) | 1.88 | 1.28 |
| sea-salt burden (25) | 1.75 | 1.32 |
| deposition velocity (14) | 2.79 | 1.24 |

- Lifetime known in one box: error in the other five 1.85 -> 1.32.
- 1/tau = v_d/H + k_wet, 11 models: nothing known 1.74, H 1.70, H + rain 1.67, wet rate 1.62, v_d 1.34, v_d + H 1.23. This ranks what to measure; it is no constraint, and part of the v_d gain is built in.

**16.2 Predictors with the models' own meteorology.**
- Sea salt and the sum: none of 14 passes. Best is stability (gain 9 %, family-wise p 0.36). H of sea salt changes sign without IFS (-0.10 -> +0.42).
- Sulfate: H passes (21 models, r 0.74, error 1.89 -> 1.56, p 0.009), but the mean height of the profile, which does not contain the burden, gives nothing (10 models). Supporting only.
- Inside each model the lifetime follows water vapour (+0.93), cloud cover (-0.93) and H (+0.88). This is mostly the contrast between six boxes.
- ECHAM 2024-25, 250 members: cloud water moves the lifetime by 3 to 8 %, with the opposite sign to the box contrast. No constraint.
- The range of rain + AE holds the hidden lifetime in 69 / 90 % of the cases, so the chain keeps it.

**16.3 ATom.** Share above 2 km: salt 1.7 %, models about 9 % in the boxes. Sulfate profiles agree between 2 and 10 km; below 1 km 24 % in the models, 33 % in ATom.

**16.4 VIIRS.** Narrows the burden range by about 4 % (median), in 4 of 6 boxes; no new bias. Appendix.

**16.5 Wind of the models.** 25 ECHAM members differ by 1 to 4 % in emission. ECHAM against ERA5: -12 to +8 % in the windy boxes, 0 in the mid-latitude South Pacific, +36 and +40 % in the tropical Pacific boxes. Appendix.

**16.6 Smoke with sea salt**, South-east Atlantic, Aug-Oct. POLDER shares: salt 24 % (16-38), smoke 52 % (36-63). Coverage 67 / 89 % and 72 / 94 %. Wide but honest. Appendix.

**16.7 Data problems found.** Left out: GISS sea-salt profile (column 1.17 times its burden), GFDL `ta` (upside down), TM5 and EC-Earth temperature and humidity (levels misplaced), rain of IFS CY42R1 and SALSA2.0 (units unknown). ECHAM `xlvi_echam.nc` is about 300 times too small; `xlvi_hifreq.nc` is used.

**16.8 Page (replaced by section 17).** Section 3 follows: same AOD, MEC, burden, lifetime, emission target, AOD error split, cold water. Everything else from the old section 3 is in Appendix R; nothing was deleted.

**16.9 To do**
- [ ] Deposition velocity of sea salt over the ocean: flux measurements with a size range.
- [ ] Open points of 15.5.

## 17. Two documents (2026-12-17)

User decision: the existing document carries the **burden** as its main story; the lifetime gets its own document, built on three questions.

| Document | Template | Link | Figures |
|---|---|---|---|
| Burden | `docs/seasalt_page_template.html` | https://claude.ai/artifact/BnaboZ4tbEKBr56DwtgbBA | `PG_*.png` |
| Lifetime | `docs/lifetime_page_template.html` | https://claude.ai/artifact/TM8wWXzaMUvF4WdnEyVRDP | `LT_*.png` |

- `py/seasalt_page.py` builds both (`page/index.html`, `page/lifetime.html`) from the same data. Style and script live only in the burden template.
- Burden, section 3: same AOD, MEC, satellite bias, burden per estimate, four estimates combined (with target table), burden error split, known-truth test. Emission is Appendix N, supporting results Appendix P. Letters K to P changed.
- Lifetime questions: (1) can dry and wet removal be predicted separately, (2) what does wet removal depend on, (3) can the vertical profile constrain it. Common answer: one number per model.
- The single document before the split is kept in `legacy/seasalt_page_template_2026-12-17_one_doc.html`.
- Known-truth test: for ensemble-like truths the 68 % burden range holds the truth in only 24 to 46 % of the cases; now stated in the text.

## 18. Deposition velocity, AeroCom-only truth, journal (2026-12-18)

**18.1 Truth in the OSSE (user decision).** Only AeroCom models play the truth. Members of a perturbed ensemble are variants of one model. Removed from both documents and from `AOD_SS_ERROR`; the code still writes the old cases. Old templates: `legacy/*_2026-12-18_ensemble_truth.html`.
- Consequence: the dry/wet split now lowers the emission error (1.82 -> 1.63 windy, 1.91 -> 1.60 other). Not adopted: it rests on the three models with the TM5 module (AE -> v_d without them and IFS: 1.53 against 1.55).
- Consequence: with AeroCom truths the test hardly shows a value of ATom for the burden (1.59 without, 1.53 with).

**18.2 Deposition velocity** (`py/seasalt_vd.py`, `notebooks/SS_LIFETIME_VD.ipynb`, figures `NB5_*`, lifetime document Section 6).
- Models 0.6 to 4 cm/s, IFS CY45/46 13. Break-even accuracy is a factor of 2; within 1.35 the lifetime error falls from 1.74 to 1.42 (with H 1.32). Coverage 69-70 / 92 %.
- ATom sizes (25 flight days, 62-8 S) with three schemes: 0.50 (Emerson), 0.54 (Zhang), 0.87 (Slinn) cm/s; 0.8 to 1.3 with four times the mass above 5 um.
- Lifetime 0.58-0.68 d windy, 0.74-1.07 d other (chain 0.26-0.55). Emission targets halve. Ensembles 3-7 times too low in the windy boxes instead of 6-17. Burden unchanged.
- The chain keeps rain + AE until the points below are done; both values are shown.

**18.3 To do**
- [ ] Check the three scheme formulas against the papers (written from memory).
- [ ] ATom inlet cut and the gradient between the lowest flight level and the surface.
- [ ] Emission, burden and deposition below 10 um dry from the modelling groups.
- [ ] ICON rerun: new source, daily output, dry deposition perturbed, pre-industrial pair for the forcing.

**18.4 Journal.** Target npj Climate and Atmospheric Science once the rerun and a forcing number exist; ACP with the present content.

## 19. ICON and TM5 runs (proposal, 2026-12-18)

- ICON-HAM set-up as Jia et al. 2026 (ACP 26, 16067): R2B4, winds nudged to ERA5, Aug 2024 to Jul 2025 after 3 months of spin-up, PD and PI. Forcing only from ICON.
- Jia et al.: sea salt is not a leading term of the forcing uncertainty (SO2, DMS and emitted size about 25 % each). Bhatti et al. 2026: sea salt 6 % of the ERF uncertainty, large for AOD. Read through summaries, check the tables.
- Source function against the two emission targets (mean of 12 cases, function / target, chain lifetime and ATom lifetime, 10 um cut): Gong 2003 with SST (Jaegle) 0.58 and 1.19; Grythe 2014 0.98 and 2.00; ECHAM default (Long 2011 with Sofiev SST) 0.07 and 0.15, the same without SST 0.19 and 0.38. Gong with SST lies between both targets; Grythe is the upper case. This replaces "Grythe only" as the choice.
- TM5: high v_d (3 to 4 cm/s); test v_d and size range there. No forcing.
- Gate after the first ICON pairs: does burden improve with AOD still right, and does the forcing change by more than its noise?

## 20. ATom profiles and CCN (2026-12-18)

`py/atom_vertical.py`, `notebooks/ATOM_PROFILES.ipynb`, figures `NB6_*`. Ocean 62-8 S, 95 profiles.
- AOD 0.043: sea salt 64 %, sulfate and organics 14 %, smoke 15 %; water 56 %. Below 1 km: 79 % of the coarse salt mass, 32 % of the sulfate.
- Particles above 0.14 um below 1 km: sea salt 15 % (62-40 S) and 8 % (40-8 S) of the number. CCN at 0.2 % against sulfate r 0.90, fine salt 0.52, coarse 0.61 (29 flight days; CCN are calculated from the same size distributions).
- Hypothesis for the paper: models with too little salt reach the AOD with sulfate and water, so tuning to AOD gives wrong CCN and forcing. Test with the ICON pairs; save CCN and cloud droplet number.
- Notebook rewritten on the two downloaded files only (no `py/` import, no internet, coastline included); the version with `py/atom_vertical.py` is in `legacy/ATOM_PROFILES_2026-12-18_with_py_modules.*`.
- Found while repeating the derivation: the file's sea-salt mass is dry volume x 1.8 g cm-3 (fine and coarse, exact). MEC 2.13 m2 g-1 rests on it; with 2.17 (dry NaCl) MEC is 1.77 and the burden from AOD is 20 % higher. **Open decision:** ask the ATom team what 1.8 stands for, and check the dry density each model uses. Chain not changed.
- The file's CCN use the real air temperature; kappa-Koehler with 0.068 N/m (found by trying) repeats 94 to 95 % of the minutes within 1 %.
