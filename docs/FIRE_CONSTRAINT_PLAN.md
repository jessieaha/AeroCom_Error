# Fire-aerosol constraint exercise: equations, assumption checks, plan

2026-11-30. Numbers come from `py/fire_constraint_check.py`, and the figures and CSVs are in `figure/fire_constraint/`. Regions and seasons follow `py/regions.py`: africa JJAS, amazon JASO, outflow_af JJAS. All ratios are ratios of regional season means.

References in `literature/`:
- Zhong et al. 2022, Nat. Commun. 13:5914 (AOD = E·τ·MEC)
- Zhong et al. 2023, Sci. Adv. 9:eadi3568 (AAOD = E·τ·MAC, Fig. 1 flowchart)
- Brown et al. 2021, Nat. Commun. 12:277 (SSA vs BC:TC)

## 1. Equations

### 1.1 Definitions (region, season mean)

$$E = E_{BC}+E_{OA},\qquad B = B_{BC}+B_{OA},\qquad \tau_E=\frac{B}{E},\qquad \tau_D=\frac{B}{D_{dry}+D_{wet}}$$

$$\mathrm{MAC}_Z=\frac{\mathrm{AAOD}}{B},\qquad
\mathrm{MAC}_{BB}=\frac{\mathrm{AAOD}_{BC}+\mathrm{AAOD}_{OA}}{B},\qquad
\mathrm{MEC}_{BB}=\frac{\mathrm{AOD}_{BC}+\mathrm{AOD}_{OA}}{B}$$

$$\mathrm{MAC}_{tot}=\frac{\mathrm{AAOD}}{B_{tot}},\qquad \mathrm{MEC}_{tot}=\frac{\mathrm{AOD}}{B_{tot}},\qquad
B_{tot}=B_{BC}+B_{OA}+B_{SO_4}+B_{SS}+B_{DU}$$

The shares:

$$f_{AOD}=\frac{\mathrm{AOD}_{BC}+\mathrm{AOD}_{OA}}{\mathrm{AOD}},\quad
f_{AAOD}=\frac{\mathrm{AAOD}_{BC}+\mathrm{AAOD}_{OA}}{\mathrm{AAOD}},\quad
f_B=\frac{B}{B_{tot}},\quad f_E=\frac{E}{E_{tot}},\quad r_{BC}=\frac{B_{BC}}{B}$$

- $\mathrm{MAC}_Z$ is the Zhong et al. (2023) MAC and the pipeline column `MAC_BC_OA`. It uses the **total** AAOD.
- $\mathrm{MAC}_{BB}$ uses the species absorption. Only the ECHAM PPEs have it.

### 1.2 Exact identities

$$\mathrm{AAOD}=E\,\tau_E\,\mathrm{MAC}_Z \tag{1}$$

$$\mathrm{AOD}=\frac{E\,\tau_E\,\mathrm{MEC}_{BB}}{f_{AOD}} \tag{2}$$

$$\mathrm{MAC}_Z=\frac{\mathrm{MAC}_{BB}}{f_{AAOD}},\qquad \mathrm{MAC}_{tot}=f_B\,\mathrm{MAC}_Z \tag{3}$$

$$1-\omega=\frac{\mathrm{AAOD}}{\mathrm{AOD}}=\frac{\mathrm{MAC}_{tot}}{\mathrm{MEC}_{tot}}=f_{AOD}\,\frac{\mathrm{MAC}_Z}{\mathrm{MEC}_{BB}} \tag{4}$$

$$1-\omega_{BB}=\frac{\mathrm{MAC}_{BB}}{\mathrm{MEC}_{BB}}=(1-\omega)\,\frac{f_{AAOD}}{f_{AOD}} \tag{5}$$

Eq. 5 matters for the SSA step. With $f_{AAOD}\approx0.98$ and $f_{AOD}\approx0.5$, the BB-only $1-\omega$ is about twice the column $1-\omega$ that SPEXone measures.

### 1.3 Total-aerosol form (Zhong et al. 2022)

$$\mathrm{AOD}=E_{tot}\,\tau_{tot}\,\mathrm{MEC}_{tot},\qquad
\mathrm{AAOD}=E_{tot}\,\tau_{tot}\,\mathrm{MAC}_{tot},\qquad
\mathrm{MAC}_{tot}=\mathrm{MEC}_{tot}\,(1-\omega),\qquad E=f_E\,E_{tot} \tag{6}$$

### 1.4 rBC branch (Brown et al. 2021; Zhong 2023 F3)

$$\mathrm{MAC}_{BB}=r_{BC}\,\mathrm{MAC}_{BC}+(1-r_{BC})\,\mathrm{MAC}_{OA} \tag{7}$$

$$\omega_{BB}=a-b\,x_C,\qquad x_C=\frac{BC}{BC+OC}=\frac{r_{BC}}{r_{BC}+(1-r_{BC})/k},\qquad k=\frac{OA}{OC},\quad a=0.969,\ b=0.779 \tag{8}$$

Eq. 8 is the in-situ fit for aerosol with at least 85 % BC+OA mass (Brown SM Table 9). It is on a **carbon** basis, so it needs $k$:
- 1.4 in HAM
- 1.4–2.6 across the AeroCom models (Zhong 2023 SM Table S1)

### 1.5 Proposed constraint chain (subscript 0 = observed, hat = constrained)

$$\hat B=\frac{f_{AOD}^{\,m}\,\mathrm{AOD}_0}{\widehat{\mathrm{MEC}}_{BB}},\qquad \widehat{\mathrm{MEC}}_{BB}=G(\mathrm{AE}_0) \tag{9}$$

$$\widehat{\mathrm{MAC}}_Z=F_1(1-\omega_0)\quad\text{(model regression)}\qquad\text{or}\qquad
\widehat{\mathrm{MAC}}_Z=\widehat{\mathrm{MEC}}_{BB}\,\frac{1-\omega_0}{f_{AOD}^{\,m}}\quad\text{(closure, eq. 4)} \tag{10}$$

$$\frac{1}{\hat\tau}=F_2(\mathrm{Pr}_0,\mathrm{AE}_0)\ \ (\tau_E\ \text{or}\ \tau_D\ \text{as target}),\qquad \hat E=\frac{\hat B}{\hat\tau} \tag{11}$$

In Zhong 2023, E is instead the residual of the AAOD:

$$\hat E_Z=\frac{\mathrm{AAOD}_0}{\hat\tau\,F_1(1-\omega_0)} \tag{12}$$

Both routes use the same $\hat\tau$, so their ratio does not depend on lifetime. That makes the ratio a test of the optical regressions alone:

$$\frac{\hat E}{\hat E_Z}=\frac{f_{AOD}^{\,m}\,F_1(1-\omega_0)}{G(\mathrm{AE}_0)\,(1-\omega_0)} \tag{13}$$

### 1.6 Error attribution, in log form (exact, no cross term)

$$\ln\frac{\mathrm{AAOD}_m}{\mathrm{AAOD}_0}=\ln\frac{E_m}{\hat E}+\ln\frac{\tau_m}{\hat\tau}+\ln\frac{\mathrm{MAC}_{Z,m}}{\widehat{\mathrm{MAC}}_Z}+\ln\frac{\hat E\,\hat\tau\,\widehat{\mathrm{MAC}}_Z}{\mathrm{AAOD}_0} \tag{14}$$

- The last term is the closure residual. It is zero for the Zhong route (eq. 12).
- Zhong 2023 Eq. 4 is the additive form, which needs a cross term C. In the log form the shares are unambiguous.

Model spread, as used in FC5:

$$\mathrm{share}_X=\frac{\mathrm{cov}(\ln X,\ln Y)}{\mathrm{var}(\ln Y)},\qquad \sum_X\mathrm{share}_X=1$$

## 2. What the numbers say

### 2.1 Is AAOD all BC+OA? Yes (FC1b, FC2)

| | africa | amazon | outflow_af |
|---|---|---|---|
| $f_{AAOD}$ ECHAM 24-25, median (5th pct) | 0.98 (0.94) | 0.97 (0.94) | 0.97 (0.92) |
| $f_{AAOD}$ ECHAM 2010 | 0.99 (0.93) | 0.97 (0.82) | 0.98 (0.85) |
| dust share of AAOD | 0.7–1.5 % | 1.0–2.8 % | 1.6–2.1 % |

- This matches the 4 % that Zhong 2023 found in AeroCom.
- The species MAC agrees with the Zhong MAC: $\mathrm{MAC}_{BB}/\mathrm{MAC}_Z = 0.97$–$0.99$ with r ≥ 0.98 (FC4a).
- Within AAOD, OA is 20–25 % of the absorption in ECHAM 24-25 ($\mathrm{MAC}_{OA}$ ≈ 0.28 m² g⁻¹) but 8–10 % in ECHAM 2010 (0.09 m² g⁻¹). The 2024 PPE has BrC-like OA absorption.
- ICON and the AeroCom tables have total AAOD only, so this check is ECHAM-only.

### 2.2 Is AOD mostly BC+OA? No (FC1a, FC2)

$f_{AOD}$ is the median, given as lower / central / upper:
- **lower:** all water given to the other species
- **central:** water shared by κ × dry volume
- **upper:** water shared like the dry AOD

| set | africa | amazon | outflow_af | members ≥ 0.85 |
|---|---|---|---|---|
| ECHAM 24-25 | 0.34 / 0.47 / 0.67 | 0.46 / 0.55 / 0.72 | 0.28 / 0.37 / 0.62 | 0 % |
| ICON 24-25 | 0.36 / 0.54 / 0.69 | 0.44 / 0.59 / 0.75 | 0.28 / 0.39 / 0.64 | 0 % |
| ECHAM 2010 | 0.49 / 0.66 / 0.82 | 0.41 / 0.49 / 0.67 | 0.47 / 0.58 / 0.74 | 0 % |
| AeroCom | 0.75 / 0.75 / 0.84 | 0.76 / 0.76 / 0.85 | 0.61 / 0.61 / 0.66 | 7 % / 26 % |

**Water in HAM.** The HAM species AODs (`TAU_COMP_*`) exclude aerosol water. Water is its own component (`TAU_COMP_WAT`) and is 36–56 % of AOD in these boxes; it is not extracted yet. The rest of the AOD is sulfate (8–12 %), dust (1–7 %) and sea salt (1–5 %).

**Emissions.** $f_E$ = 0.90–0.93 in both source regions for every set. BB dominates what is *emitted*, but not what is in the AOD.

**Two AeroCom outliers.** OsloCTM3 ($f_{AOD}$ = 0.20) and GISS-OMA (0.34) look like dry-only species AODs, which breaks the AeroCom convention that species AODs include their water.

### 2.3 Which month? Aug–Sep, both regions (FC3, shares_monthly.csv)

Central $f_{AOD}$ by month:

| | Jun | Jul | Aug | Sep | Oct |
|---|---|---|---|---|---|
| africa ECHAM 24-25 | 0.26 | 0.31 | **0.62** | 0.50 | 0.34 |
| africa ICON 24-25 | 0.25 | 0.44 | 0.57 | **0.64** | 0.58 |
| africa ECHAM 2010 | 0.64 | **0.75** | 0.66 | 0.53 | 0.51 |
| amazon ECHAM 24-25 | 0.18 | 0.26 | 0.60 | **0.63** | 0.47 |
| amazon ICON 24-25 | 0.25 | 0.26 | 0.33 | 0.61 | **0.68** |
| amazon ECHAM 2010 | 0.19 | 0.24 | **0.58** | 0.56 | 0.35 |

- **Current windows.** JJAS (Africa) and JASO (Amazon) include June/July, when the PPE share is only 0.2–0.3. Aug–Sep raises $f_{AOD}$ by about 0.1–0.2, and AOD is highest then: SPEXone Aug 2024 is 0.66 (africa) and 0.84 (amazon, Sep).
- **No month reaches 0.85** in the PPEs. AeroCom stays at 0.74–0.81 from June to October.
- **Different years.** The ECHAM 24-25 run covers Aug 2024–Jul 2025 and ICON covers Sep 2024–Aug 2025. "JJAS" is therefore Jun–Jul 2025 + Aug–Sep 2024 for ECHAM, but Jun–Aug 2025 + Sep 2024 for ICON. The two PPEs do not sample the same fire season, although each is paired with SPEXone for the same calendar months.

### 2.4 Is MAC of BC+OA representative of MAC_total? No (FC4)

| set | region | $\mathrm{MAC}_{tot}/\mathrm{MAC}_Z$ (= $f_B$) | r(MAC_Z, MAC_tot) | r(1−ω, MAC_Z) | r(1−ω, MAC_tot) |
|---|---|---|---|---|---|
| ECHAM 24-25 | africa / amazon / outflow | 0.49 / 0.56 / 0.39 | 0.74 / 0.79 / 0.61 | 0.69 / 0.80 / 0.55 | 0.91 / 0.96 / 0.86 |
| ICON 24-25 | | 0.46 / 0.58 / 0.40 | 0.59 / 0.72 / 0.51 | 0.67 / 0.78 / 0.51 | 0.83 / 0.88 / 0.86 |
| ECHAM 2010 | | 0.73 / 0.47 / 0.59 | 0.83 / 0.76 / 0.68 | 0.77 / 0.80 / 0.77 | 0.94 / 0.93 / 0.91 |
| AeroCom | | 0.80 / 0.81 / 0.58 | 0.95 / 0.90 / 0.82 | 0.77 / 0.65 / 0.76 | 0.87 / 0.87 / 0.91 |

- **Why 1 − SSA tracks MAC_total better.** By eq. 4, $\mathrm{MAC}_{tot}=\mathrm{MEC}_{tot}(1-\omega)$ holds exactly, and $\mathrm{MEC}_{tot}$ varies little across members. $\mathrm{MAC}_Z$ divides by $f_B$, which is model-only and has a coefficient of variation of 0.14–0.36 across members. Through the origin, $R^2$(1−ω → MAC_Z) is only 0.13–0.64.
- **rBC tracks MAC_Z better than SSA does.** r(rBC, MAC_Z) is 0.85–0.89 in ECHAM 24-25 / ICON and 0.71–0.78 in AeroCom. But rBC is not observed.
- **ECHAM 2010 cannot inform an rBC relation.** It has almost no rBC spread (≈ 0.09–0.10, r ≈ 0.1–0.3).

### 2.5 Does AOD constrain E? Only in the PPEs, and partly by design (FC5)

Each entry is the share of var(ln Y) for E / τ / MEC or MAC:

| | ln AOD_BC+OA | ln AOD (BB budget) | ln AAOD (eq. 1) | ln AAOD (total, eq. 6) |
|---|---|---|---|---|
| ECHAM 24-25 | 0.87–0.89 / ≤0.04 / 0.07–0.10 | 1.21 / 0.07 / 0.12–0.15, −f: −0.4 | 0.45–0.51 / 0.03 / 0.45–0.52 | 0.39–0.46 / −0.15 / 0.69–0.72 |
| ICON 24-25 | 0.71–0.77 / 0.11–0.14 / 0.12–0.15 | 0.78 / 0.21–0.24 / 0.19–0.20 | 0.43–0.51 / 0.13 / 0.35–0.43 | 0.38–0.47 / ≈0 / 0.56–0.58 |
| ECHAM 2010 | 0.87–0.90 / ±0.07 / 0.08–0.17 | 1.24–1.28 / ±0.07 / 0.11–0.22 | 0.73–0.75 / ≈0 / 0.20–0.33 | 0.72–0.73 / −0.2 to −0.4 / 0.44–0.66 |
| AeroCom | 0.60 / −0.1 / 0.46–0.51 | 0.61–0.78 / ≈0 / 0.21–0.35 | 0.25–0.27 / −0.04–0.15 / 0.60–0.77 | 0.24–0.33 / ≈0 / 0.67–0.79 |

Correlation of ln E with ln Y:
- ln AOD: 0.68–0.96 in the PPEs, 0.59–0.70 in AeroCom (0.75–0.86 for the total budget).
- ln AAOD: 0.41–0.88.

What this means:
- AOD is the better emission predictor in every set.
- Lifetime carries little of the spread in the source boxes.
- In AeroCom, MEC carries about half of the BC+OA AOD spread.

## 3. Sparring: where the proposed chain can break

1. **AOD constrains the burden, not the emission.**
   - Eq. 9 gives $\hat B=\hat E\hat\tau$. Getting E still needs τ.
   - What AOD *does* remove is the need for τ in AAOD: $\mathrm{AAOD}=B\,\mathrm{MAC}$.
   - In the PPEs, AOD looks like an emission proxy because E is the perturbed parameter: σ(ln E) is 0.45–0.6, against 0.06–0.15 for σ(ln τ) and about 0.1 for σ(ln MEC). Across AeroCom, MEC carries half the spread.
   - So transferring the relation to the real world needs $\mathrm{MEC}_{BB}$ constrained, through G(AE) as in Zhong 2022.

2. **$f_{AOD}$ is about 0.5 in our PPEs, not about 1.**
   - In eq. 9, $\hat B$ scales with the model's own $f_{AOD}$. The "constrained" emission therefore inherits each model's sulfate, dust and water AOD.
   - On top of that, the water attribution alone moves $f_{AOD}$ by ±0.15.
   - Moving to Aug–Sep helps, but no PPE member reaches 0.85.

3. **With the closure MAC, the SSA drops out of E.**
   - If $\widehat{\mathrm{MAC}}=\widehat{\mathrm{MEC}}(1-\omega_0)/f_{AOD}$ and the retrieval defines $\mathrm{AAOD}_0=\mathrm{AOD}_0(1-\omega_0)$, then eq. 12 equals eq. 9 + 11 exactly.
   - In that case SPEXone SSA only decides how the AAOD error is split between MAC and E·τ.
   - The two routes differ only through the empirical $F_1$. Their ratio (eq. 13) is therefore a free closure test.
   - The retrieved AOD, SSA and AAOD errors are correlated, so the Monte Carlo has to draw them jointly.

4. **The budgets must stay consistent.**
   - SSA constrains $\mathrm{MAC}_{tot}$ well (r 0.83–0.96) but $\mathrm{MAC}_Z$ only moderately (0.51–0.80).
   - Putting $\mathrm{MAC}_{tot}$ into eq. 1 breaks the identity. Either use E, τ, MAC_Z (BB budget, eq. 1) or E_tot, τ_tot, MAC_tot (total budget, eq. 6).
   - The total budget swaps the poor $f_{AOD}$ ≈ 1 assumption for the much better $f_E$ = 0.90–0.93 (emitted mass).
   - Its catch: E_tot and τ_tot are anti-correlated (negative τ shares in FC5), because more BB emission shifts the mixture towards shorter-lived particles.

5. **Lifetime.**
   - $\tau_E$ is meaningless in outflow_af (270–1070 d) and includes net export in the source boxes.
   - $\tau_D$ needs wet deposition. The ECHAM PPEs have dry deposition only for BC/OA, ICON dry only, so only AeroCom has $\tau_D$.
   - AeroCom $\tau_D$ is 5–42 d against $\tau_E$ ≈ 3 d (ECHAM6-HAM2: 42 vs 3.6 d). That needs a unit and sign audit before use.
   - Deposition is not observed either, so $\tau_D$ still goes through $F_2(\mathrm{Pr},\mathrm{AE})$. It changes the target, not the information.

6. **rBC (Brown).**
   - **Carbon basis.** Eq. 8 is on a carbon basis, so k = 1.4–2.6 changes $r_{BC}$ by up to ×1.8.
   - **Validity range.** It holds for ≥ 85 % BC+OA mass, but $f_B$ is 0.39–0.81 here and 0–22 % of members/models qualify. The column SSA is not the BB SSA: compare eq. 5, and see Zhong SM Fig. S20A for the grid-cell check.
   - **The two instruments disagree.**
     - SPEXone 2024 implies $r_{BC}$ = 0.025–0.05, against a model 0.08–0.11: the models are about 2× too BC-rich.
     - POLDER 2010 implies 0.034–0.11; for Africa (0.11) that matches the model.
     - The difference comes from the SSA itself: 0.92 (SPEXone) vs 0.855–0.87 (POLDER) over Africa, in different years.
   - **Model SSA against Brown.** Model column SSA minus the Brown SSA at the model's BC:TC is −0.06 to +0.04. Only ECHAM 24-25 Amazon (−0.06) shows the "too absorbing" signal.
   - **MAC_BC comes back in.** Eq. 7 brings back $\mathrm{MAC}_{BC}$ (8.3–9.2 m² g⁻¹ in ECHAM; RI 0.44–0.79i across AeroCom). This is the optics we wanted to constrain.

7. **Data gaps.**
   - ICON and the AeroCom tables have no species AAOD.
   - The AeroCom species-AOD conventions differ between models.
   - HAM water is not extracted.
   - SPEXone sampling: a narrow swath, cloud screening over the outflow stratocumulus, and an unreliable SSA at low AOD. Zhong's uncertainty was dominated by retrieval error (AAOD 27 %, SSA 0.022, AE 0.23).

## 4. Plan: checks in order

| # | Check | How | Pass / decide | Cost |
|---|---|---|---|---|
| P0 | Shares, MAC consistency, variance split, rBC | `py/fire_constraint_check.py` (FC1–FC6) | done 2026-11-30 | – |
| P1 | Pick one budget | BB (eq. 1) vs total (eq. 6); run both through P4 | lower perfect-model error in ln E and ln MAC | decision |
| P2 | Season | Rebuild season means from the monthly tables for Aug–Sep (africa) and Aug–Sep or Aug–Oct (amazon). Use the same calendar months *and years* for ECHAM and ICON where they overlap (Sep 2024–Jul 2025). | $f_{AOD}$ up; SPEXone n ≥ 300 per month; F₁, F₂ r unchanged or better | table work, no sbatch |
| P3 | Water attribution | Extract `TAU_COMP_WAT_550nm` (and ICON's equivalent) into the regional tables; replace the κ estimate | uncertainty of $f_{AOD}$ < ±0.05 | extract job (sbatch shown first) |
| P4 | Perfect-model test | Each member/model is truth in turn: synthetic AOD, SSA, AE, Pr → $\hat E,\hat\tau,\widehat{\mathrm{MAC}}$ by (a) Zhong 2023 eq. 12, (b) AOD route eqs. 9–11, (c) total budget eq. 6. Train on AeroCom and test on the PPEs, and the reverse (structural transfer). | median abs error in ln E < 0.2; the route with the lower error wins | minutes, login/compute node |
| P5 | Closure with real obs | Eq. 13 per region and obs set; AAOD prediction for outflow_af from the source-box constraint (Zhong's meta-model test) | $\hat E/\hat E_Z$ within 1 ± 0.2 | small |
| P6 | Grid-cell BB check | Gridded share of BB mass; SSA of cells with ≥ 85 % BC+OA vs regional SSA (Zhong SM Fig. S20A) on the PPE fields | Δω < 0.02, else eq. 8 is not applicable | compute job |
| P7 | rBC route | Eq. 8 with k = 1.4–2.6, SPEXone vs POLDER vs AERONET SSA; eq. 7 with the ECHAM 24-25 / ICON rBC spread | use for the BC/OA split; MAC route only if P4 shows lower error | small |
| P8 | Lifetime target | Audit AeroCom dep units ($\tau_D/\tau_E$); $\tau_E$ for source boxes, $\tau_D$ for outflow (AeroCom only) | $\tau_D/\tau_E$ explained by export | small |
| P9 | Uncertainty | Monte Carlo with jointly drawn AOD and SSA errors, regression errors, k, water share, $f_{AOD}$ or $f_E$ | spread of $\hat E,\widehat{\mathrm{MAC}}$ | small |

## 5. Decisions open

1. **Budget:** BB (eq. 1, MAC_Z) or total (eq. 6, MAC_tot plus $f_E$). My recommendation is the total budget for the constraint step, because AOD, SSA and AE are column-total observables, and the BB budget only for attributing the error per model. P4 decides.
2. **MAC route:** SSA → MAC (F₁, or the closure eq. 10) or SSA → rBC → MAC (eqs. 7–8). My recommendation is SSA → MAC as the primary route and rBC for the BC/OA split, as in Zhong 2023 Fig. 1.
3. **Season:** keep JJAS / JASO for comparison with Zhong, or move to Aug–Sep.
4. **SSA source per model set:** the SPEXone–POLDER SSA difference (0.05–0.07 over Africa) is as large as the model spread around Brown.

## 6. First run of the constraint (2026-11-30, `py/fire_constraint_run.py`, FC7–FC9)

Choices:
- **Emission from the column AOD.** AOD is not split into a BB share.
- **MAC from 1 − SSA.** MAC is AAOD / (BC+OA) burden, as in the AAOD notebook. MAC_total is also reported.
- **SSA splits the AAOD error into MAC and E·τ.** That gives route U:

$$\hat E=e^{\,a+b\ln \mathrm{AOD}_0},\qquad \widehat{\mathrm{MAC}}=k\,(1-\omega_0),\qquad
\hat\tau=\frac{\mathrm{AAOD}_0}{\widehat{\mathrm{MAC}}\,\hat E} \tag{15}$$

- **Lifetime from the source regions only.** The outflow AAOD comes from the African source values through the notebook meta-model.
- **Seasons without June (africa) and July (amazon):** JAS / ASO, next to JJAS / JASO.
- **Observations in the same months and years as each model set.** These are raw regional means, because the sampling homogenisation only exists for the pipeline seasons.

### Relations (r; R² in brackets), AeroCom, JAS / ASO

| | africa | amazon |
|---|---|---|
| AOD_total vs E_BC+OA (linear) | 0.49 (0.24) | 0.53 (0.29) |
| ln AOD vs ln E | 0.62 | 0.73 |
| AOD_total vs AOD_BC+OA | 0.58 (0.34) | 0.47 (0.22) |
| MAC vs 1 − SSA (origin) | 0.78 (0.57) | 0.67 (0.40) |
| MAC_total vs 1 − SSA (origin) | 0.88 | 0.88 |
| 1/τ vs Pr + AE, R² | 0.39 | 0.53 |

- The ECHAM and ICON PPEs give AOD vs E = 0.70–0.96.
- Dropping June / July moves r by +0.02 to +0.06 in the PPEs and changes almost nothing in AeroCom.
- **Exclusion:** CAM5_CTRL2016 drops out of every emission fit. Its BC+OA lifetime (about 60 d) is outside 0.3–50 d, and it has near-zero BB emission next to a normal AOD.

### Leave-one-model-out (AeroCom)

Median |ln(estimate / truth)|; "none" = the median of the other models.

| | E route U | E route Z | E none | τ U | τ Z | τ none | MAC | MAC none |
|---|---|---|---|---|---|---|---|---|
| africa JAS | 0.30 | 0.23 | 0.24 | 0.19 | 0.13 | 0.16 | 0.16 | 0.44 |
| amazon ASO | 0.28 | 0.29 | 0.30 | 0.18 | 0.23 | 0.18 | 0.32 | 0.48 |

- The SSA → MAC step works: it halves the MAC error.
- Neither the AOD → E step nor the Pr/AE → τ step beats the ensemble median clearly in AeroCom.
- **Transfer to the PPEs:** AeroCom-trained relations applied to PPE members recover E within 0.13–0.24 (ECHAM, africa) but 0.8–1.1 in the Amazon. MAC transfers everywhere (0.13–0.30).

### Real observations (AeroCom, POLDER 2010, JAS / ASO)

**Constrained values:**

| | Ê | τ̂ (route U) | τ̂ (route Z) | MAĈ |
|---|---|---|---|---|
| africa | 2.5·10⁻¹⁰ kg m⁻² s⁻¹ | 4.1 d | 3.2 d | 0.95 m² g⁻¹ |
| amazon | 3.0·10⁻¹⁰ kg m⁻² s⁻¹ | 3.9 d | 3.2 d | 0.50 m² g⁻¹ |

**Median signed log error of AeroCom:**

| | ln AAOD error | from E | from τ | from MAC |
|---|---|---|---|---|
| africa | −0.83 | −0.38 | −0.23 | −0.03 |
| amazon | −0.27 | −0.28 | −0.13 | +0.43 |

This is the same picture as Zhong 2023: an emission (and lifetime) deficit in Africa, and too high a MAC in the Amazon.

**Outflow check.** The meta-model has R² = 0.92 over 18 models. Driven by the constrained African E, τ and MAC, it predicts an outflow AAOD of 0.082, against 0.073 from POLDER; the AeroCom median is 0.031.

### Marine lifetime (sea-salt book, section E: SS-E6 to SS-E11)

**AeroCom approximation.** AeroCom 1/τ_total and 1/τ_marine use an SO₂-only sulfate source; AeroCom has no DMS or primary SO₄ emission. In the PPEs sulfate is 4–10 % of the marine source in these boxes, so the approximation shifts 1/τ by about that much. A sulfate-only lifetime is not approximated: DMS is 93–100 % of the ocean sulfate source.

**PPEs.** 1/τ_total follows SS/total burden at a median r of 0.89 (16 of 20 cells significant), and 0.93 for the plain mass sum. 1/τ_marine follows SS/(SS+SO₄) at a median r of 0.86. This is mostly the mass-weighting identity: $1/\tau_{tot}=\sum_i (B_i/B_{tot})\,(1/\tau_i)$, with sea salt removed fastest.

**AeroCom.** No fraction tracks 1/τ consistently in the three sea-salt boxes. The strong AeroCom relations are in outflow_sahara only, with the dust and sea-salt deposition shares (|r| ≈ 0.87). The spread between AeroCom models is in the sea-salt removal itself, not in the composition.

## 7. Combined AAOD + AOD chain with the rBC route (2026-11-30, FC10–FC11)

The user's choice is to keep the rBC route and to use AAOD and AOD together.
- **AAOD** gives the emission, through MAC (from SSA) and the source-region lifetime (from Pr, AE).
- **Brown's rBC** splits that emission into BC and OA.
- **The constrained emission** predicts AOD_BC+OA. The rest of the observed AOD is AOD_rest, so each model's AOD error splits into a BC+OA part and a rest part.

### Chain

$$\widehat{\mathrm{MAC}}=k\,(1-\omega_0),\qquad \frac1{\hat\tau}=A+\alpha\,\mathrm{Pr}_0+\beta\,\mathrm{AE}_0,\qquad
\hat E=\frac{\mathrm{AAOD}_0}{\widehat{\mathrm{MAC}}\,\hat\tau} \tag{16}$$

$$\hat x_C=\frac{0.969-\omega_0}{0.779},\qquad \hat r_{a}=\frac{\hat x_C}{\hat x_C+(1-\hat x_C)\,k_{OA/OC}},\qquad
\hat r_{e}=c_0+c_1\,\hat r_{a},\qquad \hat E_{BC}=\hat r_e\,\hat E,\quad \hat E_{OA}=(1-\hat r_e)\,\hat E \tag{17}$$

$k_{OA/OC}$ is 1.7, with 1.5–1.9 as sensitivity (fresh BB, Zhong 2023). $\hat r_e$ is the emitted rBC, from an AeroCom regression on the ambient rBC (Zhong SM Fig. S20B).

$$\widehat{\mathrm{AOD}}_{BC+OA}=g_0+g_1\hat E\ \ \text{(linear)}\quad\text{or}\quad
\widehat{\mathrm{MEC}}_{BB}(\mathrm{AE}_0)\,\hat E\,\hat\tau\ \ \text{(physical)},\qquad
\widehat{\mathrm{AOD}}_{rest}=\mathrm{AOD}_0-\widehat{\mathrm{AOD}}_{BC+OA} \tag{18}$$

Per model:

$$\ln\frac{\mathrm{AAOD}_m}{\mathrm{AAOD}_0}=\ln\frac{E_m}{\hat E}+\ln\frac{\tau_m}{\hat\tau}+\ln\frac{\mathrm{MAC}_m}{\widehat{\mathrm{MAC}}},\qquad
\mathrm{AOD}_m-\mathrm{AOD}_0=(\mathrm{AOD}_{BB,m}-\widehat{\mathrm{AOD}}_{BB})+(\mathrm{AOD}_{rest,m}-\widehat{\mathrm{AOD}}_{rest}) \tag{19}$$

The AAOD split in eq. 19 is exact.

### Leave-one-model-out (AeroCom, JAS / ASO)

Median |ln(estimate / truth)|, with the ensemble median ("none") for comparison:

| | E | τ | MAC (SSA) | MAC (rBC) | E_BC (model rBC) | E_BC (Brown) | E_OA | AOD_BC+OA (linear) | AOD_BC+OA (MEC·E·τ) |
|---|---|---|---|---|---|---|---|---|---|
| africa | 0.23 / 0.24 | 0.13 / 0.16 | 0.16 / 0.44 | 0.31 | 0.23 / 0.03 | 0.32 | 0.24 / 0.24 | 0.20 / 0.24 | 0.13 / 0.24 |
| amazon | 0.29 / 0.30 | 0.23 / 0.18 | 0.32 / 0.48 | 0.31 | 0.18 / 0.12 | 0.39 | 0.29 / 0.31 | 0.19 / 0.20 | 0.16 / 0.20 |

- **MAC from SSA** clearly beats no constraint in both regions. MAC via rBC (0.31) only matches it in the Amazon.
- **AOD_BC+OA** is predicted best by the physical form $\widehat{\mathrm{MEC}}(\mathrm{AE})\,\hat E\hat\tau$.
- **E itself** gains little within AeroCom.
- **E_BC** cannot gain at all: the AeroCom BC emissions are nearly identical (shared inventories), so the ensemble median error is only 0.03 in Africa.

### Real observations (AeroCom vs POLDER 2010)

| | Ê [kg m⁻² s⁻¹] | τ̂ | MAĈ | rBC ambient → emitted (Brown) | Ê_BC | Ê_OA | AOD₀ = AÔD_BC+OA + AÔD_rest |
|---|---|---|---|---|---|---|---|
| africa JAS | 3.3·10⁻¹⁰ | 3.2 d | 0.95 | 0.082 → 0.086 | 2.8·10⁻¹¹ | 3.0·10⁻¹⁰ | 0.64 = 0.42 + 0.22 |
| amazon ASO | 3.6·10⁻¹⁰ | 3.2 d | 0.50 | 0.033 → 0.038 | 1.4·10⁻¹¹ | 3.5·10⁻¹⁰ | 0.67 = 0.47 + 0.20 |

**Median AeroCom errors:**

| | ln AAOD | E | τ | MAC | E_BC | E_OA | AOD (abs.) | AOD_BC+OA | AOD_rest |
|---|---|---|---|---|---|---|---|---|---|
| africa | −0.83 | −0.65 | +0.04 | −0.04 | −1.08 | −0.64 | −0.28 | −0.17 | −0.14 |
| amazon | −0.27 | −0.48 | +0.07 | +0.43 | −0.32 | −0.51 | −0.27 | −0.16 | −0.13 |

- **Africa:** the AAOD deficit is emission (BC about 3× too low by Brown's rBC).
- **Amazon:** the emission deficit is offset by too high a MAC. The model rBC is 0.052 against 0.033 implied by the observed SSA.
- **AOD:** about half of the AOD deficit falls in AOD_rest. That part is a residual, so it carries the about 0.2 log error of $\widehat{\mathrm{AOD}}_{BC+OA}$.

### Caveats

- **SPEXone SSA in the Amazon.** SPEXone (2024) ASO SSA is 0.966, at Brown's intercept, so the implied rBC is about 0 and the rBC route fails for the 2024 sets there.
- **AeroCom species AOD.** Species-AOD conventions differ between models: OsloCTM3 and GISS-OMA look dry-only, and HadGEM3 has no species AOD. These models distort AOD_rest.
- **Interannual variability.** The pairing is by year: AeroCom AP3 with POLDER 2010, and the 2024-25 PPEs with SPEXone. When the next AeroCom phase for 2024 arrives, it enters as its own model set paired with SPEXone (`OBS_FOR` in `py/fire_constraint_run.py`).

## 8. Joint AAOD + AOD constraint, v2 (2026-12-01, `py/joint_constraint.py`, FC12–FC16)

### Why this form: what the screens so far say

**Figure book section C** (median r over model sets and regions):
- MAC_total vs 1 − SSA: 0.91. MAC_BC+OA vs 1 − SSA: 0.76.
- MEC vs AE: 0.24.
- 1/τ_BC+OA vs Pr: 0.55. 1/τ_BC+OA vs AAOD: −0.37; vs AOD: −0.32.

**Section D:** AOD_BC+OA vs E_BC+OA: 0.65–0.70 in AeroCom, 0.91–0.98 in the PPEs (FC7).

So:
- MAC comes from 1 − SSA through the origin; AE is not used for MEC.
- AOD and AAOD enter the lifetime and emission regressions.
- The constrained emission predicts AOD_BC+OA.

### Equations

$$\mathrm{MEC}_{eff}=\frac{\mathrm{AOD}}{B}=\frac{\mathrm{MAC}}{1-\omega},\qquad
\mathrm{MAC}_C=k\,(1-\omega_0)\ \Rightarrow\ \mathrm{MEC}_{eff,C}=k \tag{20}$$

$$B_C=\frac{\mathrm{AAOD}_0}{\mathrm{MAC}_C}=\frac{\mathrm{AOD}_0}{k} \tag{21}$$

AAOD and AOD give the same burden. The SSA then only decides how the error splits between MAC (in AAOD) and MEC_eff (in AOD).

$$\frac1{\hat\tau}=A+\alpha\,\mathrm{Pr}_0+\beta\,\mathrm{AE}_0+\gamma\ln\mathrm{AOD}_0+\delta\ln\mathrm{AAOD}_0,\qquad
\ln\hat E=a+b\ln\mathrm{AOD}_0+c\ln\mathrm{AAOD}_0 \tag{22}$$

Each regression is a subset of these predictors, chosen by leave-one-model-out error.

$$r=\ln B_C-\ln\hat E-\ln\hat\tau,\qquad \ln E_C=\ln\hat E+w\,r,\qquad \ln\tau_C=\ln\hat\tau+(1-w)\,r,\qquad
w=\frac{\sigma_E^2}{\sigma_E^2+\sigma_\tau^2} \tag{23}$$

- The σ are the cross-validated log errors of the two regressions.
- $w=0$ is the Zhong form ($E_C=B_C/\hat\tau$); $w=1$ takes the emission from AOD/AAOD.

The error split is the notebook's (Zhong 2023 Eq. 4), for X = MAC in AAOD and X = MEC_eff in AOD:

$$\Delta Y=\Delta E\,\tau_C X_C+E_C\,\Delta\tau\,X_C+E_C\tau_C\,\Delta X+\mathrm{cross},\qquad
Y_C=E_C\tau_C X_C=Y_0 \tag{24}$$

$$\widehat{\mathrm{AOD}}_{BC+OA}=f(E_C),\qquad \widehat{\mathrm{AOD}}_{rest}=\mathrm{AOD}_0-\widehat{\mathrm{AOD}}_{BC+OA} \tag{25}$$

### Leave-one-model-out (AeroCom)

Median |ln(estimate / truth)|.

**Single regressions:**

| | africa | amazon | no constraint |
|---|---|---|---|
| MAC = k(1 − SSA) | 0.16–0.17 | 0.18–0.19 | 0.30–0.42 |
| 1/τ ~ Pr + AE (Zhong) | 0.13 | 0.21–0.23 | 0.12–0.18 |
| 1/τ ~ Pr + ln AOD + ln AAOD | **0.08–0.09** | 0.19–0.23 | |
| ln E ~ ln AOD (+ ln AAOD) | 0.26–0.31 | 0.25–0.28 | 0.26–0.28 |
| deposition flux, τ_D | no skill (D errors > 1) | | |

**Chain (joint):**
- E: 0.18–0.24, against 0.23–0.33 unconstrained.
- τ: 0.12–0.23, against 0.14–0.20.
- B = MAC error: 0.16–0.32.
- AOD_BC+OA from E_C: 0.20–0.25, against 0.20–0.24.
- E_BC and E_OA: 0.17–0.25.

### Against the published numbers (`joint_fire_vs_published.csv`, FC13)

**AAOD error shares E / τ / MAC / cross (%)**, mean ± sd over models:

| | Zhong 2023 Fig. 3 | notebook (deposition τ) | JJAS/JASO, homogenised POLDER, 1/τ ~ Pr+AE | JAS/ASO, raw POLDER, joint |
|---|---|---|---|---|
| africa | 40 / 15 / 31 / 14 | 27 / 21 / 11 / 41 | **40 / 17 / 29 / 14** | 38 / 16 / 31 / 15 |
| amazon | 19 / 20 / 47 / 14 | 41 / 8 / 9 / 42 | **25 / 22 / 42 / 11** | 19 / 28 / 41 / 13 |

**AOD error shares E / τ / MEC / cross (%):**
- Zhong 2022 (5 regions): 38 / 22 / 27 / 13.
- This work: africa 45–47 / 15–18 / 26 / 11–12; amazon 28–33 / 30–35 / 26–27 / 10–11.

**Constrained values:**

| | published | this (JJAS/JASO homog.) | this (JAS/ASO joint) |
|---|---|---|---|
| MAC africa / amazon [m² g⁻¹] | 0.95 / 0.50 (Z23 Fig. 2) | 0.91 / 0.54 | 0.95 / 0.50 |
| E_BC africa / amazon [10⁻¹² kg m⁻² s⁻¹] | 27.5 / 6.0 (Z23 Fig. 4) | 24.7 / 7.9 | 24.4 / 10.4 |
| E_OA africa / amazon [10⁻¹¹] | 25.4 / 18.8 (Z23 Fig. 4) | 28.0 / 18.1 | 25.9 / 26.1 |
| τ africa / amazon [d] | 4.0 / 4.3 (Z22, total aerosol) | 3.0 / 3.1 | 3.7 / 4.2 |
| MEC africa / amazon [m² g⁻¹] | 5.9 / 5.9 (Z22, total) | MEC_eff (BC+OA) 7.1 / 6.9; total-burden slope 5.4 / 5.6 (FC4) | |

- **Agreement.** With the paper's choices (fire season, homogenised POLDER, emission lifetime, 1/τ ~ Pr + AE), this reproduces Zhong 2023 within the model spread.
- **Why the notebook differs.** It used the *deposition* lifetime (τ_C 8.7 / 10.1 d). That moves 40 % of the error into the cross term and is the main reason its shares departed from the paper.
- **Values read from figures.** Fig. 2 MAC and Fig. 4 emissions were read off the plots, to about ±5 %.

### PPEs (own-trained chain, matched observations)

AAOD shares E / τ / MAC / cross (%):

| | africa | amazon |
|---|---|---|
| ECHAM 24-25 vs SPEXone | 35 / 5 / 40 / 20 | 9 / 2 / 62 / 28 |
| ICON vs SPEXone | 36 / 14 / 31 / 20 | 11 / 2 / 56 / 31 |
| ECHAM 2010 vs POLDER | 46 / 10 / 33 / 11 | 43 / 5 / 31 / 21 |

The Amazon MAC share in the 2024-25 sets comes from SPEXone's SSA of 0.966 against a model column SSA of about 0.85 (FC15).

### rBC over the Amazon (FC15)

**What the observations imply:**
- POLDER 2010 ASO: SSA 0.926 → BC:TC 0.055 → rBC 0.033. This matches Zhong 2023's emitted rBC (6.0·10⁻¹² / 19.4·10⁻¹¹ ≈ 0.031).
- SPEXone 2024 ASO: SSA 0.966, at Brown's intercept (0.969) → rBC ≈ 0.003. With ±0.022 retrieval uncertainty that is 0–0.02.

**Monthly picture.** SPEXone's Amazon SSA is ≥ 0.92 in every month (lowest 0.926 in July) and 0.96–0.97 from September. That is above POLDER 2010 (0.90–0.91) and above every model median.

**BB-only correction.** Brown's relation holds for BB-dominated aerosol. Correcting the column SSA with each model set's f_AOD and f_AAOD (eq. 5) raises the implied rBC, but SPEXone Amazon stays at 0.01–0.03, below all model rBC (0.05–0.09).

**Before using the rBC route with SPEXone:**
- check SPEXone Amazon SSA against AERONET for Aug–Oct 2024 (Fu et al. 2025 GRL validates SPEXone SSA globally);
- treat the 2024 season as possibly less absorbing smoke.

The route is usable with POLDER, and for Africa with both instruments.

## 9. Comparison with Zhong 2022 (AOD), outflow validation, PPEs, notebook (2026-12-01)

The figures (FC12–FC20), tables and critical notes are collected in `figure/fire_constraint/AEROCOM_PPE_BB.pdf` (`py/joint_constraint_report.py`).

### Notebook

`notebooks/AAOD_error_attribution.ipynb` now uses `USE_DEPOSITION_FOR_LIFETIME = False`. Three changes were needed beyond the switch:
- **Cache cell.** In cache mode the cell takes `lifetime_BC_OA_emission` from the parquet, with the 0.3–50 d window. The cache had stored the deposition lifetime, so the switch alone did nothing.
- **rBC cell and Figure 3 cell.** These fall back to the cached regional values when `data_derived` is not loaded; before, they failed in cache mode.

Results:
- The notebook runs end-to-end in place (16 figures, no errors).
- Shares: africa 39 / 16 / 31 / 14, amazon 24 / 23 / 41 / 12 (paper 40 / 15 / 31 / 14 and 19 / 20 / 47 / 14).
- τ_C 3.1 / 3.3 d.
- Outflow AAOD predicted from the constrained African values (MFC): 0.068, against 0.076 from POLDER.

Backups are in `Data/archive/AAOD_error_attribution_2026-12-01_*.ipynb`.

### AOD split against Zhong 2022 (FC20)

**Shares** E / τ / MEC / cross:
- africa 45–47 / 15–18 / 26 / 11–12;
- amazon 28–33 / 30–35 / 26–27 / 10–11;
- paper (5 regions) 38 / 22 / 27 / 13.

**Sign pattern.** Africa matches the paper: the AOD error is negative in all models, with the emission component negative in most.

**The main difference is MEC.** The paper finds negative MEC errors in most models: constrained MEC 5.9 against models 5.0–5.2, i.e. particles too small. Our effective MEC is fixed at the ensemble slope k by the through-origin MAC–(1 − SSA) relation, so a bias common to all models cannot appear in our split; it goes into E and τ.

### Outflow validation (FC17)

Meta-model with African source E, τ and X:

| | Default median | EC (emission only) | MFC (constrained) | POLDER |
|---|---|---|---|---|
| AAOD, JJAS homog. | 0.028 | 0.072 | **0.071** | 0.069 |
| AAOD, JAS raw | 0.031 | 0.083 | 0.082 | 0.073 |
| AOD, JJAS homog. | 0.31 | 0.56 | **0.50** | 0.52 |
| AOD, JAS raw | 0.34 | 0.62 | 0.57 | 0.51 |
| Zhong 2022 Fig. 5 (AOD, read from figure) | 0.33 | 0.58 | 0.48 | 0.43 |

- In AOD, the emission-only correction overshoots and the constrained case does not, as in the paper.
- In AAOD both reach POLDER.
- Meta-model R² is 0.90–0.92 for AAOD and 0.55–0.61 for AOD.

### Lifetime (FC19)

**Within one region the 1/τ ~ Pr + AE regression is weak:**
- AeroCom R² 0.39 / 0.53;
- ECHAM 24-25 0.02–0.05;
- ICON 0.41–0.54.

**Pooling africa + amazon:**
- does not help AeroCom (0.28);
- inflates ECHAM 24-25 to 0.49 and ICON to 0.57. That is the between-region contrast, which is also part of Zhong 2022's pooled R = 0.78.

**What can be gained.** The lifetime spread is small (median 14–20 % in AeroCom). So the τ constraint can only gain a little, and τ is 15–28 % of the AAOD error. Adding ln AOD and ln AAOD helps in Africa (LOO error 0.08 vs 0.13).

**Options:**
1. Constrain removal where it is observed: wet deposition, or the outflow decay between the source and outflow boxes (the meta-model already encodes it).
2. Use model precipitation matched to GPCP (precipitation-weighted removal) instead of the box mean.
3. Pool regions only with region dummies, and report the within-region part.
4. Accept τ as weakly constrained and carry its error into the attribution.

### PPEs (FC18, `joint_fire_ppe_application.csv`)

Own-trained chain against matched observations, JAS / ASO.

| | MAC share of AAOD error | constrained MAC [m² g⁻¹] | member MAC [m² g⁻¹] |
|---|---|---|---|
| ECHAM 24-25 amazon | 62 % | 0.20 | ≈ 1.0 |
| ICON amazon | 56 % | 0.24 | ≈ 1.1 |
| ECHAM 24-25 africa | 40 % | 0.68 | 1.12 |
| ECHAM 2010 africa | 33 % | 0.86 | 0.91 |

Members within the leave-one-out error for E, τ and MAC together:
- ECHAM 2010 africa: 13 % (29 members);
- ECHAM 24-25 africa: 2 %;
- all others: about 0 %.

MAC (that is, SPEXone's high SSA) is what excludes them.
