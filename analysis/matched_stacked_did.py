"""
Matched, stacked cohort difference-in-differences / event study:
    Rural hospital closure -> deaths of despair (drug, alcohol, suicide) per 100k.

Design
  1. For each closure cohort g = 2014..2024, treated = counties with treat_year == g
     (main sample: nonmetro). Candidate controls = counties with no 2014-2024 closure
     and no 2005-2013 closure (pre2014_closure == False), same rurality sample.
  2. Each treated county is matched to its k = 5 nearest candidate controls on
     PRE-treatment (g-4..g-1) means of: log_pop, age/race/sex shares, log_pcpi and
     the pre-period death-of-despair rate. Distance = Mahalanobis (covariance of the
     cohort's candidate pool). Exact match on census region x RUCC group
     (4-5, 6-7, 8-9) when that cell has >= k unused controls, falling back to
     region only, then RUCC group only, then the whole pool. Matching is without
     replacement within a cohort and with replacement across cohorts.
  3. Stack: each cohort's treated + matched controls over g-4..g+5 (cut at 2024).
  4. Population-weighted (pre-period mean pop) OLS event study with
     stack x county and stack x year FE; SEs clustered by county (fips).

Run from the project folder:   python analysis/matched_stacked_did.py
Outputs go to analysis/output/.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "panel_county_year_2010_2024.csv"
OUT = ROOT / "analysis" / "output"
OUT.mkdir(parents=True, exist_ok=True)

K = 5
PRE, POST = 4, 5                 # event window g-4 .. g+5
LAST_YEAR = 2024
COHORTS = range(2014, 2025)      # 2025 cohort has no post period -> excluded
EVENT_TIMES = [e for e in range(-PRE, POST + 1) if e != -1]

COVS = ["log_pop", "sh_age25_64", "sh_age65plus", "sh_black", "sh_other_race",
        "sh_male", "log_pcpi"]
OUTCOME_PRE = "pre_dod_rate"

REGION = {}
for s in ["09", "23", "25", "33", "44", "50", "34", "36", "42"]:
    REGION[s] = "Northeast"
for s in ["17", "18", "26", "39", "55", "19", "20", "27", "29", "31", "38", "46"]:
    REGION[s] = "Midwest"
for s in ["10", "11", "12", "13", "24", "37", "45", "51", "54", "01", "21", "28",
          "47", "05", "22", "40", "48"]:
    REGION[s] = "South"
for s in ["04", "08", "16", "30", "32", "35", "49", "56", "02", "06", "15", "41", "53"]:
    REGION[s] = "West"


def rucc_group(r):
    if r <= 3:
        return "metro_1-3"
    if r <= 5:
        return "4-5"
    if r <= 7:
        return "6-7"
    return "8-9"


# --------------------------------------------------------------------------- data
def load():
    d = pd.read_csv(PANEL, dtype={"fips": str, "st": str})
    d["region"] = d["st"].map(REGION)
    assert d["region"].notna().all()
    d["rucc_grp"] = d["rucc2023"].apply(rucc_group)
    for v in ["lo", "hi", "mid"]:
        d[f"dod_rate_{v}"] = d[f"deaths_{v}"] / d["seer_pop"] * 1e5
    d["log_seer_pop"] = np.log(d["seer_pop"])
    return d


def pre_means(d, g):
    """County-level pre-period (g-4..g-1) means used for matching."""
    p = d[(d.year >= g - PRE) & (d.year <= g - 1)]
    m = p.groupby("fips")[COVS + ["seer_pop"]].mean()
    agg = p.groupby("fips")[["deaths", "seer_pop"]].sum()
    m[OUTCOME_PRE] = agg["deaths"] / agg["seer_pop"] * 1e5   # pooled pre rate
    m = m.rename(columns={"seer_pop": "pre_pop"})
    info = d.drop_duplicates("fips").set_index("fips")[["region", "rucc_grp", "st"]]
    return m.join(info)


# --------------------------------------------------------------------------- matching
def match_cohort(d, g, treated_ids, control_ids, match_vars, k=K):
    pm = pre_means(d, g)
    T = pm.loc[treated_ids]
    C = pm.loc[control_ids]
    X_c = C[match_vars].to_numpy(float)
    VI = np.linalg.pinv(np.cov(X_c, rowvar=False))

    def mdist(x, Y):
        diff = Y - x
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, VI, diff))

    # hardest-to-match first: treated whose exact cell has the fewest controls
    cell_n = {fid: ((C.region == T.at[fid, "region"]) & (C.rucc_grp == T.at[fid, "rucc_grp"])).sum()
              for fid in T.index}
    order = sorted(T.index, key=lambda f: cell_n[f])
    used, rows = set(), []
    for fid in order:
        t = T.loc[fid]
        avail = C[~C.index.isin(used)]
        levels = [("region x rucc_grp", (avail.region == t.region) & (avail.rucc_grp == t.rucc_grp)),
                  ("region", avail.region == t.region),
                  ("rucc_grp", avail.rucc_grp == t.rucc_grp),
                  ("none", pd.Series(True, index=avail.index))]
        for lvl, mask in levels:
            if mask.sum() >= k:
                pool = avail[mask]
                break
        dist = mdist(t[match_vars].to_numpy(float), pool[match_vars].to_numpy(float))
        best = np.argsort(dist)[:k]
        for r, j in enumerate(best, 1):
            cid = pool.index[j]
            used.add(cid)
            rows.append(dict(cohort=g, treated_fips=fid, control_fips=cid, rank=r,
                             mahalanobis=dist[j], exact_level=lvl))
    return pd.DataFrame(rows), pm


def build_stack(d, treated_filter=None, nonmetro_only=True, match_vars=None, k=K):
    """Return (stacked panel, matched pairs, balance table)."""
    match_vars = match_vars or COVS + [OUTCOME_PRE]
    base = d[d.nonmetro] if nonmetro_only else d
    first = base.drop_duplicates("fips").set_index("fips")
    controls_all = first.index[first.treat_year.isna() & ~first.pre2014_closure]
    stacks, pairs, bal_rows = [], [], []
    for g in COHORTS:
        tr = first[first.treat_year == g]
        if treated_filter is not None:
            tr = tr[treated_filter(tr)]
        if len(tr) == 0:
            continue
        mp, pm = match_cohort(base, g, list(tr.index), list(controls_all), match_vars, k)
        pairs.append(mp)
        ctrl = mp.control_fips.unique()
        # balance inputs: treated, full candidate pool, matched controls (pre-period means)
        bal_rows.append(pm.loc[tr.index].assign(group="treated", cohort=g))
        bal_rows.append(pm.loc[controls_all].assign(group="pool", cohort=g))
        bal_rows.append(pm.loc[ctrl].assign(group="matched", cohort=g))
        win = base[(base.year >= g - PRE) & (base.year <= min(g + POST, LAST_YEAR))]
        s = win[win.fips.isin(set(tr.index) | set(ctrl))].copy()
        s["stack"] = g
        s["treated"] = s.fips.isin(tr.index).astype(int)
        s["rel"] = s.year - g
        s = s.merge(pm[["pre_pop"]], left_on="fips", right_index=True)
        stacks.append(s)
    st = pd.concat(stacks, ignore_index=True)
    st["stack_fips"] = st["stack"].astype(str) + "_" + st.fips
    st["stack_year"] = st["stack"].astype(str) + "_" + st.year.astype(str)
    st["treat_post"] = st.treated * (st.rel >= 0)
    for e in EVENT_TIMES:
        st[ev_name(e)] = st.treated * (st.rel == e)
    return st, pd.concat(pairs, ignore_index=True), pd.concat(bal_rows)


def ev_name(e):
    return f"ev_m{-e}" if e < 0 else f"ev_p{e}"


# --------------------------------------------------------------------------- balance
def balance_table(b):
    vars_ = COVS + [OUTCOME_PRE]
    rows = []
    T, P, M = (b[b.group == x] for x in ["treated", "pool", "matched"])
    for v in vars_:
        sd = np.sqrt((T[v].var() + P[v].var()) / 2)   # same pre-match denominator
        rows.append(dict(variable=v, mean_treated=T[v].mean(),
                         mean_pool=P[v].mean(), mean_matched=M[v].mean(),
                         smd_before=(T[v].mean() - P[v].mean()) / sd,
                         smd_after=(T[v].mean() - M[v].mean()) / sd,
                         var_ratio_before=T[v].var() / P[v].var(),
                         var_ratio_after=T[v].var() / M[v].var()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- estimation
VC = {"CRV1": "fips"}
FE = "stack_fips + stack_year"


def att_ols(st, y="dod_rate"):
    f = pf.feols(f"{y} ~ treat_post | {FE}", data=st, weights="pre_pop", vcov=VC)
    return f.coef()["treat_post"], f.se()["treat_post"], f.pvalue()["treat_post"], f._N


def event_study(st, y="dod_rate"):
    rhs = " + ".join(ev_name(e) for e in EVENT_TIMES)
    f = pf.feols(f"{y} ~ {rhs} | {FE}", data=st, weights="pre_pop", vcov=VC)
    b, se = f.coef(), f.se()
    rows = [dict(event_time=e, coef=b[ev_name(e)], se=se[ev_name(e)]) for e in EVENT_TIMES]
    rows.append(dict(event_time=-1, coef=0.0, se=0.0))
    es = pd.DataFrame(rows).sort_values("event_time").reset_index(drop=True)
    es["ci_lo"] = es.coef - 1.96 * es.se
    es["ci_hi"] = es.coef + 1.96 * es.se
    es["pvalue"] = np.where(es.se > 0, 2 * stats.norm.sf(np.abs(es.coef / es.se.replace(0, np.nan))), np.nan)
    n_tr = st[st.treated == 1].groupby("rel").fips.nunique()
    es["n_treated_counties"] = es.event_time.map(n_tr)
    # joint pre-trend Wald test (leads -4..-2)
    names = list(f.coef().index)
    lead = [names.index(ev_name(e)) for e in EVENT_TIMES if e < -1]
    bl = f.coef().to_numpy()[lead]
    V = np.asarray(f._vcov)[np.ix_(lead, lead)]
    W = float(bl @ np.linalg.solve(V, bl))
    G = st.fips.nunique()
    Fstat = W / len(lead)
    p_pre = stats.f.sf(Fstat, len(lead), G - 1)
    return es, Fstat, p_pre


def att_poisson(st, y="deaths"):
    f = pf.fepois(f"{y} ~ treat_post | {FE}", data=st, offset="log_seer_pop", vcov=VC)
    return f.coef()["treat_post"], f.se()["treat_post"], f.pvalue()["treat_post"], f._N


def main():
    d = load()

    # ---- main sample
    st, pairs, bal = build_stack(d)
    pairs.to_csv(OUT / "matched_pairs.csv", index=False)
    bt = balance_table(bal)
    bt.to_csv(OUT / "balance_table.csv", index=False)

    print(f"Main stack: {st[st.treated==1].fips.nunique()} treated counties, "
          f"{st[st.treated==0].fips.nunique()} distinct controls, {len(st)} rows, "
          f"{st["stack"].nunique()} stacks")
    print("Exact-match level used:\n", pairs.drop_duplicates(["cohort", "treated_fips"])
          .exact_level.value_counts().to_string())
    print("\nBalance (pre-period means, pooled over cohorts):")
    print(bt.round(3).to_string(index=False))

    es, Fpre, p_pre = event_study(st)
    es.to_csv(OUT / "event_study_coefs.csv", index=False)
    print("\nEvent study (dod_rate per 100k, pop-weighted):")
    print(es.round(3).to_string(index=False))
    print(f"Joint pre-trend test (t=-4..-2): F = {Fpre:.3f}, p = {p_pre:.3f}")

    # ---- ATT table
    rows = []
    wmean = lambda s: np.average(s[(s.treated == 1) & (s.rel < 0)].dod_rate,
                                 weights=s[(s.treated == 1) & (s.rel < 0)].pre_pop)

    def add(spec, est, s, model="OLS, pop-weighted", y="dod_rate"):
        b, se, p, n = est
        rows.append(dict(spec=spec, model=model, outcome=y, att=b, se=se,
                         ci_lo=b - 1.96 * se, ci_hi=b + 1.96 * se, pvalue=p,
                         n_obs=n, n_treated=s[s.treated == 1].fips.nunique(),
                         n_controls=s[s.treated == 0].fips.nunique(),
                         treated_pre_mean=wmean(s)))

    add("Main: matched stacked DiD (nonmetro)", att_ols(st), st)
    b, se, p, n = att_poisson(st)
    add("(a) Poisson, deaths w/ log-pop offset [coef = log pts]", (b, se, p, n), st,
        model="Poisson, unweighted", y="deaths")
    add("(b) Lower bound: suppressed = 1", att_ols(st, "dod_rate_lo"), st, y="dod_rate_lo")
    add("(b) Upper bound: suppressed = 9", att_ols(st, "dod_rate_hi"), st, y="dod_rate_hi")
    s_c = st[~st.year.isin([2020, 2021])]
    add("(c) Exclude calendar years 2020-2021", att_ols(s_c), s_c)
    s_d, _, _ = build_stack(d, treated_filter=lambda t: t.closure_converted == 0)
    add("(d) Complete closures only (re-matched)", att_ols(s_d), s_d)
    s_e, _, bal_e = build_stack(d, match_vars=COVS)
    add("(e) No matching on pre-period outcome", att_ols(s_e), s_e)
    s_f, _, bal_f = build_stack(d, nonmetro_only=False)
    add("(f) Incl. metro closures, metro-inclusive controls", att_ols(s_f), s_f)

    att = pd.DataFrame(rows)
    pois = att.model.str.startswith("Poisson")
    att["pct_effect"] = np.where(pois, np.exp(att.att) - 1, att.att / att.treated_pre_mean) * 100
    att.to_csv(OUT / "att_robustness.csv", index=False)
    print("\nATT / robustness:")
    print(att.drop(columns=["model"]).round(3).to_string(index=False))

    # extra balance diagnostics for (e) and (f)
    for nm, bb in [("e_no_outcome_match", bal_e), ("f_metro_inclusive", bal_f)]:
        balance_table(bb).to_csv(OUT / f"balance_table_{nm}.csv", index=False)

    # ---- event-study plot
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    ink, accent, grid = "#1f2328", "#2a5db0", "#d0d4da"
    ax.axhline(0, color=ink, lw=1)
    ax.axvline(-0.5, color=grid, lw=1, ls="--")
    ax.fill_between(es.event_time, es.ci_lo, es.ci_hi, color=accent, alpha=0.15, lw=0,
                    label="95% CI (clustered by county)")
    ax.vlines(es.event_time, es.ci_lo, es.ci_hi, color=accent, lw=2)
    ax.plot(es.event_time, es.coef, color=accent, lw=2, marker="o", ms=6, label="Estimate")
    ax.set_xticks(es.event_time)
    ax.set_xlabel("Years relative to closure (t = -1 omitted)")
    ax.set_ylabel("Deaths of despair per 100k")
    ax.set_title("Hospital closure and deaths of despair: matched stacked event study\n"
                 f"Nonmetro, k={K} Mahalanobis matches, pop-weighted; pooled ATT = "
                 f"{att.att.iloc[0]:.2f} (SE {att.se.iloc[0]:.2f})", fontsize=10, color=ink)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=grid, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for _, r in es.iterrows():
        ax.annotate(f"n={int(r.n_treated_counties)}", (r.event_time, ax.get_ylim()[0]),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=6.5, color="#6b7280")
    fig.tight_layout()
    fig.savefig(OUT / "event_study_plot.png")
    print(f"\nWrote outputs to {OUT}")


if __name__ == "__main__":
    main()
