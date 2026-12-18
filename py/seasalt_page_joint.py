"""Page data for sea salt with sulfate, the wind part of the error split, the published source functions and the profile test.  [2026-12-17]

Reads the CSVs of seasalt_so4_joint and seasalt_source_functions; no calculation beyond means and ratios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ae_pair as ap
from seasalt_page_extra import KEY, SETS, WINDY, short

O = ap.OUT
PARTS = {"wind": ["wind"], "source function": ["source level", "source pattern"], "lifetime": ["lifetime"], "extinction per gram": ["MEC"],
         "sulfate": ["sulfate burden", "sulfate MEC"], "other aerosol": ["other aerosol"]}
# code: (name, reference number on the page, uses SST)
FUN = {"G14": ("Grythe 2014", 2, 1), "SH98": ("Smith & Harrison 1998", 25, 0), "A98": ("Andreas 1998", 26, 0), "G03": ("Gong 2003", 22, 0), "S11": ("Sofiev 2011, at 25 °C", 9, 0),
       "G03T": ("Gong 2003 × Jaeglé 2011", 23, 1), "M86": ("Monahan 1986", 21, 0), "Sa15": ("Salter 2015", 27, 1), "S93": ("Smith 1993", 24, 0), "S11T": ("Sofiev 2011", 9, 1),
       "L11": ("Long 2011", 8, 0), "L11T": ("Long 2011 × Sofiev 2011", 8, 1)}


def fall() -> list:
    """Total AOD error per set, mean over the boxes: [set, parts, error, observed AOD], windy and other."""
    m = pd.read_csv(O / "joint4_split_mean.csv")
    out = []
    for w in (True, False):
        g = m.loc[m.region.isin(WINDY) == w].groupby("ppe_id").mean(numeric_only=True)
        rows = [[SETS[p], [float(g.loc[p, ["a_" + k for k in v]].sum()) for v in PARTS.values()], float(g.dAOD[p]), float(g.AOD_obs[p])] for p in SETS]
        assert all(abs(sum(r[1]) - r[2]) < 1e-9 for r in rows)
        out.append(rows)
    return out


def functions(boxes) -> dict:
    b, i, g = (pd.read_csv(O / f"sf_{n}.csv") for n in ("boxes", "inside", "global"))
    b, i, g = b.assign(ratio=np.exp(b.ln_ratio)), i.set_index(["cut", "function"]), g.set_index("function")
    rows = []
    for k, (n, ref, sst) in FUN.items():
        q, s = b.loc[(b.function == k) & (b.cut == 10)], i.loc[(10., k)]
        rows.append(dict(name=n, ref=ref, sst=sst, pts=[[boxes[r.region], r.obs, r.ratio, int(r.in68), int(r.region in WINDY), r.E] for r in q.itertuples()], n68=int(s.in68), n90=int(s.in90), all=s.bias, windy=s.bias_windy,
                         other=s.bias_other, rms=s.rms, n5=int(i.in68[(5., k)]), n20=int(i.in68[(20., k)]), pg=g.loc[k, "10.0"], pub=None if pd.isna(g.published[k]) else float(g.published[k])))
    C = pd.read_csv(O / "ss_final_chain.csv").query("obs_aod == @KEY")
    sets = [[SETS[p], [[boxes[r.region], r.obs, r.Em / r.E, int(r.E_lo <= r.Em <= r.E_hi), int(r.region in WINDY), r.Em] for r in C.loc[C.set == p].itertuples()]] for p in SETS]
    return dict(rows=rows, sets=sets, band=float(np.exp(b.drop_duplicates(["region", "obs"]).sd.mean())))


def target(boxes) -> list:
    """Per box: emission from sea salt alone and from the sum (POLDER, SPEXone), its 16-84 % range, and the emission of the sets."""
    a = pd.read_csv(O / "joint4_applied.csv").set_index(["region", "obs"])
    C = pd.read_csv(O / "ss_final_chain.csv").query("obs_aod == @KEY").set_index(["region", "set"])
    out = []
    for r, n in boxes.items():
        o = [[a.E_SS[(r, s)], a.E_sum[(r, s)], C.E_lo[(r, p)], C.E_hi[(r, p)]] for s, p in (("POLDER", "AeroCom"), ("SPEXone", "pd2024"))]
        out.append([n, int(r in WINDY), o, [float(C.Em[(r, p)]) for p in SETS]])
    return out


def velocity(boxes) -> dict:
    """Deposition velocity of the models and from the ATom sizes, lifetime and emission that follow (CSVs of seasalt_vd)."""
    m, a, l, g = (pd.read_csv(O / f"vd_{n}.csv") for n in ("models", "atom", "lifetime", "gap"))
    q = m.dropna(subset=["vd_cms"]).groupby("model").vd_cms.agg(["median", "min", "max"]).sort_values("median")
    a = a.loc[a.quantity == "vd"].pivot(index="scheme", columns="tail", values="value")
    w = g.loc[g.ppe_id != "AeroCom"].groupby("region")[["E_chain", "E_size"]].agg(["min", "max"])
    print("VD", a.round(2).to_dict("index"), w.round(2).to_string(), sep="\n")
    names = {"slinn": "Slinn and Slinn", "zhang": "Zhang et al.", "emerson": "Emerson et al."}
    return dict(atom=[[names[s], *a.loc[s, [1, 4]]] for s in names], mod=[[short(k), *v] for k, v in zip(q.index, q.to_numpy().tolist())],
                rows=[[boxes[r], o, *l.loc[(l.region == r) & (l.obs == o), ["tau_chain", "tau", "tau_lo", "tau_hi", "E_chain", "E", "E_lo", "E_hi", "E_model"]].iloc[0].tolist()] for r in boxes for o in ("POLDER", "SPEXone")])


def lifetime(boxes) -> dict:
    """Level and pattern of the lifetime, predictor screen, profiles, cloud and coverage (CSVs of seasalt_lifetime_screen)."""
    L = {n: pd.read_csv(O / f"life_{n}.csv") for n in ("table", "level", "physical", "one_box", "screen", "perm", "pattern", "anomalies", "profiles", "echam", "echam_points", "coverage", "so4_atom")}
    six = list(boxes)
    W = L["table"].pivot(index="model", columns="region", values="tau")[six].dropna()
    q = L["level"].set_index("quantity")
    lev = [[k, int(q.models[k]), q.factor_level[k], q.factor_pattern[k]] for k in ("sea-salt lifetime", "sulfate lifetime", "emission of sea salt", "burden of sea salt", "MEC", "dry rate", "wet rate", "deposition velocity")]
    ph = L["physical"].set_index("known").err
    o = L["one_box"].query("quantity == 'sea-salt lifetime'").set_index("known")
    S = L["screen"].loc[lambda d: ~d.predictor.str.contains(r" \+ ")]
    tg = ["lifetime, sea salt", "lifetime, sum", "lifetime, sulfate", "dry rate, sea salt", "wet rate, sea salt", "wet rate, sulfate"]
    S = S.loc[S.target.isin(tg)].set_index(["predictor", "target"])
    heat = [[k, [[float(v.r), int(v.models), str(v.cls), int(v.gain > .05 and v.gain_family > .05)] if (k, t) in S.index and np.isfinite((v := S.loc[(k, t)]).r) else None for t in tg]] for k in dict.fromkeys(S.index.get_level_values(0))]
    P = L["perm"].set_index(["target", "predictor"])
    rng, pat = np.random.default_rng(1), []
    for k in ("water vapour column", "cloud cover", "H, sea salt", "rain"):
        g = L["anomalies"].query("predictor == @k")
        g = g.iloc[rng.permutation(len(g))[:420]]
        w = L["pattern"].query("predictor == @k")
        pat.append([k, int(w.model.nunique()), w.r.median(), w.r_months.median(), [[g.dx[m].round(3).tolist(), g.dlntau[m].round(3).tolist()] for m in (g.region.isin(WINDY), ~g.region.isin(WINDY))]])
    prof = {}
    for s in ("ss", "so4"):
        g, a = L["profiles"].query("species == @s"), pd.read_csv(O / f"life_atom_profile_{s}.csv")
        k = a.value.sum() / 100
        prof[s] = dict(z=(a.z / 1000).tolist(), mod=[[m.split("_")[0], (v.share * 100).round(4).tolist()] for m, v in g.groupby("model")], med=(g.groupby("z").share.median() * 100).round(4).tolist(), atom=[(a[c] / k).round(4).tolist() for c in ("value", "lo", "hi")])
    e, E = L["echam"].query("predictor == 'liquid water path'").set_index("region"), L["echam_points"]
    cloud = [[boxes[r], int(r in WINDY), (g.lwp * 1000).round(1).tolist(), np.exp(g.ln_tau).round(3).tolist(), float(e.r[r]), float(np.exp(e.sd_lntau[r])), float(np.exp(abs(e.slope[r] * e.spread[r])))] for r, g in ((r, E.loc[E.region == r].iloc[:250]) for r in six)]
    return dict(box=[boxes[r] for r in six], lines=[[m.split("_")[0], v.tolist()] for m, v in W.iterrows()], mean=np.exp(np.log(W).mean()).tolist(), level=lev, terms=[[k, float(ph[k])] for k in ("none", "H", "H and rain", "wet rate", "H and wet rate", "deposition velocity", "H and deposition velocity", "deposition velocity and wet rate")],
                one=[[boxes[r], float(o.err_unknown[r]), float(o.err_known[r])] for r in six], tg=tg, heat=heat, best=[[t, *[[k, float(v.gain), float(v.p_family_wise)] for k, v in P.loc[t].sort_values("gain", ascending=False).head(1).iterrows()][0]] for t in tg[:3]],
                pat=pat, prof=prof, cloud=cloud, cover=L["coverage"][["target", "predictor", "models", "in68", "in90", "width68", "err"]].values.tolist(), so4=[[boxes[r.region], r.tau, r.tau_Hlo, r.tau_Hhi, r.median_model, r.factor] for r in L["so4_atom"].itertuples()])


def side(boxes) -> dict:
    """What VIIRS adds, the models' own wind, and the column that holds both smoke and sea salt."""
    v, h = pd.read_csv(O / "viirs_value_ranges.csv").set_index(["region", "estimate"]), pd.read_csv(O / "viirs_value_hidden.csv").groupby("estimate")[["err", "in68", "in90"]].mean()
    use = ["POLDER", "POLDER + VIIRS", "POLDER + SPEXone + ships", "all four"]
    w, a = pd.read_csv(O / "model_wind_echam.csv").set_index("region"), pd.read_csv(O / "model_wind_aerocom.csv").set_index(["model", "region"]).vs_mean_pct
    mods = list(dict.fromkeys(a.index.get_level_values(0)))
    m = {n: pd.read_csv(O / f"mixed_{n}.csv") for n in ("shares", "split_mean", "hidden", "burden")}
    parts = ["sea-salt emission", "sea-salt lifetime", "sea-salt MEC", "smoke burden", "smoke MEC", "sulfate", "other aerosol"]
    g = m["split_mean"].set_index("ppe_id")
    sh = m["shares"].set_index(["share", "obs"])
    bu = m["burden"].set_index(["quantity", "obs"])
    return dict(viirs=[[n, [[float(v.B[(r, u)]), float(v.width90[(r, u)])] for u in use]] for r, n in boxes.items()], vhid=[[k, float(q.err), float(q.in68), float(q.in90)] for k, q in h.iterrows()],
                wind=dict(models=[x.split("_")[0] for x in mods], rows=[[n, float(w.E_spread_pct[r]), float(w.E_vs_ERA5_pct[r]), *[float(a[(k, r)]) for k in mods]] for r, n in boxes.items()]),
                mix=dict(parts=parts, split=[[SETS[p], [float(g.loc[p, "a_" + k]) for k in parts], float(g.dAOD[p])] for p in SETS],
                         shares=[[n, *[sh.loc[(f, o), ["mid", "lo", "hi", "p05", "p95"]].astype(float).tolist() for o in ("POLDER", "SPEXone")], sh.loc[(f, "POLDER"), ["model_mid", "model_lo", "model_hi"]].astype(float).tolist(), m["hidden"].set_index("share").loc[f, ["in68", "in90"]].astype(float).tolist() if f in set(m["hidden"].share) else None] for f, n in (("f_SS", "Sea salt"), ("f_BB", "Smoke"), ("f_SO4", "Sulfate"), ("f_rest", "Rest"))],
                         burden=[[n, *[bu.loc[(k, o), ["mid", "lo", "hi"]].astype(float).tolist() for o in ("POLDER", "SPEXone")], bu.loc[(k, "POLDER"), ["model_mid", "model_lo", "model_hi"]].astype(float).tolist()] for k, n in (("burden SS", "Sea salt"), ("burden BB", "Smoke"), ("burden SO4", "Sulfate"))]))


def build(boxes: dict) -> dict:
    s = pd.read_csv(O / "joint4_loo_summary.csv").set_index(["boxes", "route"])
    routes = {"sea salt alone": "Sea salt alone (used so far)", "sum as one aerosol": "Sea salt + sulfate as one aerosol", "sum minus sulfate": "Sum, minus the median sulfate", "no observation (median model)": "Median model, no observation"}
    loo = [[t, *[[float(v) if np.isfinite(v := s.loc[(w, k), c]) else None for c in ("AOD", "B", "E")] for w in ("windy", "other")]] for k, t in routes.items()]
    p = pd.read_csv(O / "joint4_profile.csv").set_index(["target", "predictor"])
    ft = lambda t: "share" if "share" in t else "ln"                                                     # noqa: E731
    prof = [[t, ft(t), *[[float(v) if ft(t) == "share" else float(np.exp(v)) for v in (p.err_mean[(t, q)], p.err[(t, q)])] + [float(p.r[(t, q)]), int(p.models[(t, q)])] for q in ("depth of sea salt", "depth of sulfate", "depth ratio", "share above 2 km")]]
            for t in ("sea-salt lifetime", "lifetime of the sum", "sulfate lifetime", "MEC of sea salt", "sea-salt share of AOD", "sulfate share of AOD")]
    # return dict(names=list(PARTS), fall=fall(), fun=functions(boxes), target=target(boxes), loo=loo, prof=prof)  # [2026-12-17, old: without lifetime and side results]
    # return dict(names=list(PARTS), fall=fall(), fun=functions(boxes), target=target(boxes), loo=loo, prof=prof, lf=lifetime(boxes), side=side(boxes))  # [2026-12-18, old: without v_d]
    return dict(names=list(PARTS), fall=fall(), fun=functions(boxes), target=target(boxes), loo=loo, prof=prof, lf=lifetime(boxes), side=side(boxes), vd=velocity(boxes))
