"""
Simple difference-in-differences: rural hospital closures and deaths of despair
==============================================================================

Design (one closure window, matched comparison counties)
  * TREATED:  nonmetro counties whose first rural hospital closure happened in
              calendar year 2015 or 2016.
  * CONTROLS: nonmetro counties that never had a rural hospital closure (2005-2026).
              For each treated county we pick the 3 most similar control counties in
              the same census region.
  * BEFORE:   2010-2014  (no treated county had closed yet)
  * AFTER:    2017-2019  (every treated county had closed; ends before COVID)
    2015-2016 are left out because some treated hospitals had closed and some had not.

  Effect = (change in treated counties) - (change in matched control counties)

Outputs (analysis/output_simple/):
  1_balance_table.csv       treated vs matched vs all controls, before matching and after
  2_trends_plot.png         yearly average death rate, treated vs matched controls
  3_did_2x2_table.csv       the 2x2 table of means
  4_regression_results.csv  main regression + robustness checks
  matched_counties.csv      which control counties were matched to which treated county

Run from the project folder:   python analysis/simple_did.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "output_simple"
OUT.mkdir(parents=True, exist_ok=True)

CLOSURE_YEARS = [2015, 2016]
BEFORE = list(range(2010, 2015))      # 2010-2014
AFTER = list(range(2017, 2020))       # 2017-2019
N_MATCHES = 3
MATCH_VARS = {                         # variable -> label used in tables
    "pre_rate": "Deaths of despair per 100k (2010-14)",
    "log_pop": "Log population",
    "sh_age65plus": "Share aged 65+",
    "log_pcpi": "Log per-capita income",
}

# Census regions by state FIPS code
REGION = {}
for s in "09 23 25 33 44 50 34 36 42".split():
    REGION[s] = "Northeast"
for s in "17 18 26 39 55 19 20 27 29 31 38 46".split():
    REGION[s] = "Midwest"
for s in "10 11 12 13 24 37 45 51 54 01 21 28 47 05 22 40 48".split():
    REGION[s] = "South"
for s in "04 08 16 30 32 35 49 56 02 06 15 41 53".split():
    REGION[s] = "West"


# ----------------------------------------------------------------------------
# Step 1. Load the panel and keep nonmetro counties
# ----------------------------------------------------------------------------
panel = pd.read_csv(ROOT / "data" / "panel_county_year_2010_2024.csv",
                    dtype={"fips": str, "st": str})
panel = panel[panel.nonmetro].copy()
panel["region"] = panel.st.map(REGION)

county = panel.drop_duplicates("fips").set_index("fips")

# ----------------------------------------------------------------------------
# Step 2. Define treated and candidate control counties
# ----------------------------------------------------------------------------
is_treated = (county.closure_year.isin(CLOSURE_YEARS)
              & ~county.pre2014_closure)            # no earlier closure
is_control = (~county.ever_closure_2014_2024
              & ~county.pre2014_closure
              & ~county.post2024_closure)           # never any closure 2005-2026
treated_ids = county.index[is_treated]
control_ids = county.index[is_control]
print(f"Treated counties (first closure in 2015-2016): {len(treated_ids)}")
print(f"Candidate control counties (never a closure):  {len(control_ids)}")

# ----------------------------------------------------------------------------
# Step 3. Pre-period (2010-2014) characteristics used for matching
# ----------------------------------------------------------------------------
pre = panel[panel.year.isin(BEFORE)]
chars = pre.groupby("fips")[["log_pop", "sh_age65plus", "log_pcpi"]].mean()
totals = pre.groupby("fips")[["deaths", "seer_pop"]].sum()
chars["pre_rate"] = totals.deaths / totals.seer_pop * 1e5     # 5-year pooled rate
chars["region"] = county.region
chars["state"] = county.st
chars["county_name"] = county.county_name

# ----------------------------------------------------------------------------
# Step 4. Nearest-neighbour matching
#   Standardize each variable (subtract the mean, divide by the SD of the control
#   pool) so they are on the same scale, then measure the distance between
#   counties. Each treated county gets its 3 closest controls in the same region.
#   Each control is used at most once.
# ----------------------------------------------------------------------------
vars_ = list(MATCH_VARS)
pool = chars.loc[control_ids]
z = (chars[vars_] - pool[vars_].mean()) / pool[vars_].std()

used, rows = set(), []
for t in treated_ids:
    cands = [c for c in control_ids if chars.at[c, "region"] == chars.at[t, "region"] and c not in used]
    dist = np.sqrt(((z.loc[cands] - z.loc[t]) ** 2).sum(axis=1)).sort_values()
    for rank, (c, d) in enumerate(dist.head(N_MATCHES).items(), start=1):
        used.add(c)
        rows.append(dict(treated_fips=t, treated_county=chars.at[t, "county_name"],
                         match_rank=rank, control_fips=c,
                         control_county=chars.at[c, "county_name"], distance=round(d, 3)))
matches = pd.DataFrame(rows)
matches.to_csv(OUT / "matched_counties.csv", index=False)
matched_ids = matches.control_fips.unique()
print(f"Matched control counties: {len(matched_ids)}")

# ----------------------------------------------------------------------------
# Step 5. Balance table: are the matched controls similar to the treated counties?
#   "Std. difference" = (treated mean - comparison mean) / SD.
#   Rule of thumb: below 0.1 in absolute value is well balanced, below 0.25 acceptable.
# ----------------------------------------------------------------------------
bal = []
for v, label in MATCH_VARS.items():
    tr, mc, al = chars.loc[treated_ids, v], chars.loc[matched_ids, v], chars.loc[control_ids, v]
    sd = np.sqrt((tr.var() + al.var()) / 2)
    bal.append({"Variable": label,
                "Treated mean": tr.mean(), "Matched controls mean": mc.mean(),
                "All controls mean": al.mean(),
                "Std. diff BEFORE matching": (tr.mean() - al.mean()) / sd,
                "Std. diff AFTER matching": (tr.mean() - mc.mean()) / sd})
bal = pd.DataFrame(bal).round(3)
bal.to_csv(OUT / "1_balance_table.csv", index=False)
print("\nBalance table\n", bal.to_string(index=False))

# ----------------------------------------------------------------------------
# Step 6. Analysis sample: treated + matched controls, all years
# ----------------------------------------------------------------------------
sample = panel[panel.fips.isin(set(treated_ids) | set(matched_ids))].copy()
sample["treated"] = sample.fips.isin(treated_ids).astype(int)
sample["complete_closure"] = sample.fips.map(county.closure_converted).eq(0)

# ----------------------------------------------------------------------------
# Step 7. Trends plot (2010-2024): average county death rate by group
# ----------------------------------------------------------------------------
trend = sample.groupby(["year", "treated"]).dod_rate.mean().unstack()
fig, ax = plt.subplots(figsize=(9, 5))
ax.axvspan(2014.5, 2016.5, color="0.85", label="Closure window (2015-16)")
ax.axvspan(2019.5, 2021.5, facecolor="0.95", hatch="//", edgecolor="0.8", label="COVID years")
ax.plot(trend.index, trend[1], "o-", color="#c0392b", lw=2,
        label=f"Counties with a closure (n={len(treated_ids)})")
ax.plot(trend.index, trend[0], "s--", color="#2c6fbb", lw=2,
        label=f"Matched comparison counties (n={len(matched_ids)})")
ax.set_xlabel("Year")
ax.set_ylabel("Deaths of despair per 100,000 (county average)")
ax.set_title("Deaths of despair before and after rural hospital closures")
ax.set_xticks(range(2010, 2025, 2))
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "2_trends_plot.png", dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------------
# Step 8. The 2x2 table of means
# ----------------------------------------------------------------------------
def period(year, after_years=AFTER, before_years=BEFORE):
    return np.where(np.isin(year, before_years), "Before",
                    np.where(np.isin(year, after_years), "After", None))

did = sample.assign(period=period(sample.year)).dropna(subset=["period"])
did["post"] = (did.period == "After").astype(int)

means = did.groupby(["treated", "period"]).dod_rate.mean().unstack()[["Before", "After"]]
means["Change"] = means.After - means.Before
means.index = means.index.map({1: "Closure counties", 0: "Matched comparison counties"})
means = means.loc[["Closure counties", "Matched comparison counties"]]
dd = means.loc["Closure counties", "Change"] - means.loc["Matched comparison counties", "Change"]
means.loc["Difference-in-differences"] = [np.nan, np.nan, dd]
means = means.round(2)
means.to_csv(OUT / "3_did_2x2_table.csv")
print("\n2x2 table (deaths of despair per 100k)\n", means.to_string())


# ----------------------------------------------------------------------------
# Step 9. Regressions
#   dod_rate = b0 + b1*Treated + b2*After + b3*(Treated x After) + error
#   b3 is the difference-in-differences effect (same number as the 2x2 table).
#   Standard errors are clustered by county (each county's years are related).
# ----------------------------------------------------------------------------
def run(data, label, y="dod_rate", formula=None, weights=None):
    formula = formula or f"{y} ~ treated + post + treated:post"
    if weights is None:
        m = smf.ols(formula, data=data)
    else:
        m = smf.wls(formula, data=data, weights=data[weights])
    groups = pd.factorize(data.fips)[0]
    r = m.fit(cov_type="cluster", cov_kwds={"groups": groups})
    b, se = r.params["treated:post"], r.bse["treated:post"]
    ci = r.conf_int().loc["treated:post"]
    return dict(specification=label, effect_per_100k=b, std_error=se,
                ci_low=ci[0], ci_high=ci[1], p_value=r.pvalues["treated:post"],
                treated_counties=data[data.treated == 1].fips.nunique(),
                control_counties=data[data.treated == 0].fips.nunique(),
                observations=int(r.nobs)), r


results = []
main_row, main_fit = run(did, "Main: 2015-16 closures, before 2010-14 vs after 2017-19")
results.append(main_row)
print("\nMain regression\n", main_fit.summary().tables[1])

# Same model with county and year fixed effects (gives the same effect with balanced data)
results.append(run(did, "County + year fixed effects",
                   formula="dod_rate ~ treated:post + C(fips) + C(year)")[0])

# Robustness 1: weight counties by population (big counties count more, less noise)
did["pop_2014"] = did.fips.map(panel[panel.year == 2014].set_index("fips").seer_pop)
results.append(run(did, "Population-weighted", weights="pop_2014")[0])

# Robustness 2: complete closures only (drop hospitals converted to other services)
comp_ids = set(treated_ids[county.loc[treated_ids, "closure_converted"].eq(0)])
comp_ctrl = set(matches[matches.treated_fips.isin(comp_ids)].control_fips)
results.append(run(did[did.fips.isin(comp_ids | comp_ctrl)], "Complete closures only")[0])

# Robustness 3: longer after-period, 2017-2024 (includes COVID years)
long = sample.assign(period=period(sample.year, after_years=range(2017, 2025))).dropna(subset=["period"])
long["post"] = (long.period == "After").astype(int)
results.append(run(long, "After-period extended to 2017-2024")[0])

# Robustness 4: 2016 closures only, before 2011-15 vs after 2017-19
ids16 = set(treated_ids[county.loc[treated_ids, "closure_year"].eq(2016)])
ctrl16 = set(matches[matches.treated_fips.isin(ids16)].control_fips)
s16 = sample[sample.fips.isin(ids16 | ctrl16)]
s16 = s16.assign(period=period(s16.year, before_years=range(2011, 2016))).dropna(subset=["period"])
s16["post"] = (s16.period == "After").astype(int)
results.append(run(s16, "2016 closures only (before 2011-15)")[0])

# Robustness 5: CDC-hidden counts (1-9 deaths) set to 1 or to 9 instead of estimated
for v, lab in [("lo", "Hidden counts set to 1"), ("hi", "Hidden counts set to 9")]:
    did[f"rate_{v}"] = did[f"deaths_{v}"] / did.seer_pop * 1e5
    results.append(run(did, lab, y=f"rate_{v}")[0])

res = pd.DataFrame(results).round(3)
res.to_csv(OUT / "4_regression_results.csv", index=False)
print("\nRegression results (effect = Treated x After, deaths per 100k)\n",
      res.drop(columns="observations").to_string(index=False))
print(f"\nOutputs written to {OUT}")
