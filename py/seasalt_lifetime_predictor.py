"""Test: can MEC or particle size predict the sea-salt lifetime better than rain + AE?  [2026-12-16]

The chain is not changed. Three checks:
1. loo()    leave one AeroCom model out and predict its lifetime, for several treatments of the IFS models.
            IFS CY45R1/CY46R1 carry particles up to 20 um radius and, by Remy et al. (2019, GMD 12, 4627), IFS expresses
            sea-salt mass at 80 % relative humidity: 4.3 times the dry mass. If the AeroCom files were not converted, their MEC is
            4.3 times too low. Emission / burden, so the lifetime, does not depend on this.
2. size()   dry removal rate (deposition + settling per burden) as a stand-in for particle size.
3. osse()   the OSSE of seasalt_exact_osse ("chain as used", same errors) with the lifetime step replaced. Every choice sees
            the same noise, so the differences come from the lifetime step only.
Out: figure/seasalt_constraint/lifetime_predictor_{loo,size,osse,applied}.csv
Run: PYTHONPATH=py:. python py/seasalt_lifetime_predictor.py   (about a minute, one core)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import figure_book as fb
import ifs_dry
import joint_constraint as jc
import seasalt_constraint_run as sc
import seasalt_exact_osse as xo
import seasalt_sensitivity as ss

OUT, SIX, WINDY = ss.OUT, ss.SIX, ss.WINDY
RH80 = 4.3                                          # wet / dry sea-salt mass at 80 % RH (Remy et al. 2019)
N = 400                                             # noise realisations per truth
NEW_IFS = "CY4[56]R1"
# TREAT = {"as reported": lambda g: g, "IFS CY45/46 left out": lambda g: g.loc[~g.model.str.contains(NEW_IFS)],
#          "IFS CY45/46 mass / 4.3": lambda g: g.assign(MEC_SS=g.MEC_SS * np.where(g.model.str.contains(NEW_IFS), RH80, 1)),
#          "all IFS mass / 4.3": lambda g: g.assign(MEC_SS=g.MEC_SS * np.where(g.model.str.contains("ECMWF-IFS"), RH80, 1)),
#          "IFS CY45/46 and GISS-OMA left out": lambda g: g.loc[~g.model.str.contains(NEW_IFS + "|GISS")]}
# [2026-12-17] the tables now hold dry IFS mass (ifs_dry.py), so the treatments start from there
IFS = lambda g, k, who="ECMWF-IFS": g.assign(MEC_SS=g.MEC_SS * np.where(g.model.str.contains(who), k, 1))      # noqa: E731
# USED = "IFS dry, kappa NaCl (used)"        # [2026-12-17, old]
USED = "IFS dry, CAMEO Table 3 (used)"
TREAT = {USED: lambda g: g, "IFS as reported": lambda g: IFS(g, 1 / ifs_dry.FACTOR), "IFS dry, kappa sea salt 1.1": lambda g: IFS(g, ifs_dry.mass_growth(.8, ifs_dry.KAPPA_SS, ifs_dry.RHO_SS) / ifs_dry.FACTOR),
         "IFS dry, kappa NaCl 1.28": lambda g: IFS(g, ifs_dry.mass_growth(.8) / ifs_dry.FACTOR), "IFS CY42R1 as reported, others dry": lambda g: IFS(g, 1 / ifs_dry.FACTOR, "CY42R1"),
         "IFS CY45/46 left out": lambda g: g.loc[~g.model.str.contains(NEW_IFS)], "IFS CY45/46 and GISS-OMA left out": lambda g: g.loc[~g.model.str.contains(NEW_IFS + "|GISS")]}


def data() -> pd.DataFrame:
    """Season table; sea-salt optics of the three ECHAM6 runs without aerosol water removed in all boxes."""
    sc.ADD = list(dict.fromkeys(sc.ADD + ["dryss", "wetss", "depss"]))
    S = ss.clean(ss.season_frame(ss.monthly()))
    fb.add_fractions(S)
    dry = S.ppe_id.eq("AeroCom") & S.qc_flag.str.contains("AOD_SS").groupby(S.model).transform("any")
    S["lnMEC"], S["lntau"] = np.log(S.MEC_SS.mask(dry)), np.log(S.tau.where(S.tau > 0))
    S["kd"] = (S.dryss.abs() / S.loadss * 86400).where(lambda v: v < 50)          # EMEP is in other units
    S["kw"] = (S.wetss.abs() / S.loadss * 86400).where(lambda v: v < 50)
    return S


def loo(S) -> pd.DataFrame:
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)].dropna(subset=["lnMEC", "lntau", "E"])
    rows = []
    for lab, f in TREAT.items():
        d = f(a)
        g = [x for _, x in d.groupby("region")]
        e = {k: ss.rms(np.concatenate([jc.loo_resid(x.assign(E=x.MEC_SS), p, "tau", jc.TF_LN) for x in g])) for k, p in (("mean", ()), ("MEC", ("lnE",)))}
        fits = [fb.stats(np.log(x.MEC_SS), x.lntau) for x in g]
        rows.append(dict(treatment=lab, models=d.model.nunique(), err_mean=np.exp(e["mean"]), err_MEC=np.exp(e["MEC"]),
                         r_min=min(v["r"] for v in fits), r_max=max(v["r"] for v in fits), n_signif=sum(v["p"] < .05 for v in fits),
                         slope=np.median([v["slope"] for v in fits])))
    return pd.DataFrame(rows)


def size(S) -> pd.DataFrame:
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    rows = []
    # for lab in ("as reported", "IFS CY45/46 left out", "IFS CY45/46 mass / 4.3"):  # [2026-12-17, old]
    for lab in (USED, "IFS as reported", "IFS CY45/46 left out"):
        for r, g in TREAT[lab](a).dropna(subset=["kd", "kw", "lntau"]).groupby("region"):
            m = np.log(g.MEC_SS.where(g.lnMEC.notna()))
            rows.append(dict(treatment=lab, region=r, n=len(g), r_tau_dry=g.lntau.corr(np.log(g.kd)), r_tau_wet=g.lntau.corr(np.log(g.kw)),
                             r_MEC_dry=m.corr(np.log(g.kd))))
    return pd.DataFrame(rows)


def predict(tr: pd.DataFrame, choice: str, pr, ae, mec, mecs=None) -> np.ndarray:
    """Lifetime [d] from the training models ``tr`` for observed rain, AE and MEC [m2 g-1]."""
    if choice == "rain + AE (chain)":
        return ss.tau_of(sc.train(tr), pr, ae)
    if choice == "model median":
        return np.full_like(mec, tr.loc[tr.lntau.notna(), "tau"].median())
    # d = TREAT["as reported" if "all IFS" in choice else "IFS CY45/46 left out"](tr)  # [2026-12-17, old]
    d = TREAT["IFS as reported" if "all IFS" in choice else USED](tr)
    x = np.log(d.model.map(mecs).astype(float)) if "at ATom" in choice else np.log(d.MEC_SS).where(d.lnMEC.notna())
    ok = x.notna() & d.lntau.notna()
    slope, b = np.polyfit(x[ok], d.lntau[ok], 1)
    return np.exp(b + slope * np.log(mec))


CHOICES = ["rain + AE (chain)", "model median", "MEC", "MEC (all IFS as reported)", "MEC at ATom profiles"]


def osse(S, T, choices=None, predict=predict) -> pd.DataFrame:
    """[2026-12-17] choices / predict: other ways to get the lifetime (seasalt_drywet.py)."""
    rng, mecs, rows = np.random.default_rng(21), xo.truth_mec(S), []
    at = {m: x[:, 0].sum() / x[:, 1].sum() / 1e3 for (p, m), x in mecs.items() if p == "AeroCom"}
    for r in SIX:
        g = S.loc[S.region == r]
        a = g.loc[g.ppe_id == "AeroCom"]
        for t in g.dropna(subset=["od550aer", "AE", "AOD_SS", "loadss", "E", "tau", "precip_x", "MEC_SS", "f_SS"]).itertuples():
            if (t.ppe_id, t.model) not in mecs or (t.ppe_id != "AeroCom" and not (t.model.isdigit() and int(t.model) % 5 == 0)):
                continue
            oth = a.loc[a.model != t.model] if t.ppe_id == "AeroCom" else a
            tr, sat = sc.train(oth), "POLDER" if t.ppe_id in ("AeroCom", "pd2010") else "SPEXone"
            s_a = np.log(T.ratio_hi[sat] / T.ratio_lo[sat]) / 3.92
            s_ae = (T.ae_bias_hi[sat] - T.ae_bias_lo[sat]) / 3.92
            x = mecs[t.ppe_id, t.model]
            ae = t.AE + rng.normal(0, s_ae, N)
            k = rng.integers(0, len(x), (N, len(x)))
            mec = x[k, 0].sum(1) / x[k, 1].sum(1) / 1e3
            pr = t.precip_x * np.exp(rng.normal(0, .1, N))
            eB = np.log(ss.share(tr, ae) * t.od550aer * np.exp(rng.normal(0, s_a, N)) / (mec * 1e3)) - np.log(t.loadss)
            for c in choices or CHOICES:
                et = np.log(predict(oth, c, pr, ae, mec, at)) - np.log(t.tau)
                rows.append(pd.DataFrame(dict(region=r, set=t.ppe_id, model=t.model, choice=c, eB=eB, etau=et, eE=eB - et)))
    return pd.concat(rows, ignore_index=True).dropna()


def summary(V) -> pd.DataFrame:
    V = V.assign(boxes=np.where(V.region.isin(WINDY), "windy", "other"))
    return V.groupby(["boxes", "set", "choice"], sort=False).agg(truths=("model", "nunique"), burden=("eB", ss.rms), lifetime=("etau", ss.rms), emission=("eE", ss.rms),
                                                                 bias_E=("eE", "median"), r_B_tau=("eB", lambda v: v.corr(V.loc[v.index, "etau"]))).assign(
        **{c: lambda d, c=c: np.exp(d[c]) for c in ("burden", "lifetime", "emission")}).reset_index()


def applied(S, O) -> pd.DataFrame:
    """Lifetime each choice gives for the real observations (ATom MEC, satellite AE and rain)."""
    mec = pd.read_csv(OUT / "atom_summary.csv").set_index("group").MEC_SS["SH ocean 62-8S"]
    at = {m: x[:, 0].sum() / x[:, 1].sum() / 1e3 for (p, m), x in xo.truth_mec(S).items() if p == "AeroCom"}
    rows = []
    for r in SIX:
        a = S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]
        for o in O.loc[O.region == r].itertuples():
            rows.append(dict(region=r, obs=o.obs, **{c: float(predict(a, c, np.array([o.precip]), np.array([o.AEc]), np.array([mec]), at)[0]) for c in CHOICES}))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40)
    S = data()
    O1, T = ss.obs_monthly()
    O = O1.loc[[ss.in_season(r, m) for r, m in zip(O1.region, O1.month)]].groupby(["region", "obs"])[["AODc", "AEc", "precip"]].mean().reset_index()
    for n, d in (("loo", loo(S)), ("size", size(S)), ("osse", summary(osse(S, T))), ("applied", applied(S, O))):
        d.to_csv(OUT / f"lifetime_predictor_{n}.csv", index=False)
        print(f"\n{n}\n", d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
