"""
Build the county-year analysis panel (2010-2024) for:
    Rural hospital closures -> deaths of despair

Output: data/panel_county_year_2010_2024.csv  (one row per county-year)

Sample decisions
  * Dropped: Alaska (all), Connecticut (CDC switches to planning regions in 2022),
    Bedford city VA (51515) and Clifton Forge VA (51560).
  * Outcome 2010-2017: CDC WONDER 1999-2020 (bridged race) county file.
    Outcome 2018-2024: CDC WONDER 2018-2024 (single race) county file.
    The two databases agree exactly for 2018 (checked), so they are spliced at 2018.
  * Suppressed county-years (1-9 deaths) are filled by spreading the state-year
    "leftover" (state total - reported county deaths) across that state's
    suppressed counties in proportion to population, with each value kept in [1, 9].
    Leftovers are computed BEFORE dropping counties, because the state totals include them.

Run:  python build_panel.py
"""
from pathlib import Path
import io
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

F_CTY_1017 = ROOT / "New Death Data" / "Underlying Cause of Death, 1999-2020.xls"
F_CTY_1824 = ROOT / "Death Data With Suppressions" / "Underlying Cause of Death, 2018-2024, Single Race.xls"
F_ST_1017 = ROOT / "Death Data With Suppressions" / "Underlying Cause of Death, 1999-2020.xls"
F_ST_1824 = ROOT / "New Death Data" / "Underlying Cause of Death, 2018-2024, Single Race.xls"
F_SEER = ROOT / "us.1969_2024.20ages.adjusted.txt"
F_BEA = ROOT / "CAINC1" / "CAINC1__ALL_AREAS_1969_2024.csv"
F_RUCC = ROOT / "Ruralurbancontinuumcodes2023.csv"
F_CLOSE = ROOT / "Closures-Database-for-Web.xlsx"

YEARS = range(2010, 2025)
DROP_FIPS = {"51515", "51560"}          # Bedford city, Clifton Forge (VA)
DROP_STATES = {"02", "09"}               # Alaska, Connecticut


# --------------------------------------------------------------------------- CDC
def read_wonder(path):
    """Read a CDC WONDER tab-delimited export, ignoring the notes footer."""
    text = path.read_text().split('\n"---"')[0]
    return pd.read_csv(io.StringIO(text), sep="\t", dtype=str)


def county_deaths():
    a = read_wonder(F_CTY_1017).dropna(subset=["County Code"])
    a = a[a["Year Code"].astype(int) <= 2017]
    b = read_wonder(F_CTY_1824).dropna(subset=["County Code"])
    d = pd.concat([a.assign(source="WONDER 1999-2020 bridged"),
                   b.assign(source="WONDER 2018-2024 single race")], ignore_index=True)
    d = d.rename(columns={"County Code": "fips", "County": "county_name"})
    d["year"] = d["Year Code"].astype(int)
    d = d[d.Deaths != "Missing"]          # county did not exist that year
    d["suppressed"] = d.Deaths == "Suppressed"
    d["deaths_reported"] = pd.to_numeric(d.Deaths, errors="coerce")
    d["cdc_pop"] = pd.to_numeric(d.Population, errors="coerce")
    d["st"] = d.fips.str[:2]
    return d[["fips", "county_name", "st", "year", "source", "deaths_reported",
              "suppressed", "cdc_pop"]]


def state_totals():
    s1 = read_wonder(F_ST_1017).dropna(subset=["Year Code"])
    s1 = s1[s1["Year Code"].astype(int) <= 2017]
    s2 = read_wonder(F_ST_1824).dropna(subset=["Year Code"])
    s = pd.concat([s1, s2])
    return pd.DataFrame({"st": s["State Code"], "year": s["Year Code"].astype(int),
                         "state_total": s.Deaths.astype(float)})


def allocate(leftover, weights, lo=1.0, hi=9.0):
    """Split `leftover` proportional to `weights`, each value kept in [lo, hi]."""
    w = np.asarray(weights, float)
    x = np.full(len(w), np.nan)
    free = np.ones(len(w), bool)
    rem = float(leftover)
    for _ in range(len(w) + 1):
        x[free] = rem * w[free] / w[free].sum()
        over, under = free & (x > hi), free & (x < lo)
        if not over.any() and not under.any():
            break
        x[over], x[under] = hi, lo
        free &= ~(over | under)
        rem = leftover - x[~free].sum()
        if not free.any():
            break
    return x


def impute_suppressed(d):
    st = state_totals()
    g = (d.groupby(["st", "year"])
          .agg(reported=("deaths_reported", "sum"), n_supp=("suppressed", "sum"))
          .reset_index().merge(st, on=["st", "year"], how="left"))
    g["leftover"] = g.state_total - g.reported
    bad = g[(g.n_supp > 0) & ((g.leftover < g.n_supp) | (g.leftover > 9 * g.n_supp))]
    assert bad.empty, f"leftover outside [1,9]*n_supp:\n{bad}"

    d = d.merge(g[["st", "year", "leftover", "n_supp"]], on=["st", "year"], how="left")
    d["deaths_imputed"] = np.nan
    for (_, _), idx in d[d.suppressed].groupby(["st", "year"]).groups.items():
        sub = d.loc[idx]
        d.loc[idx, "deaths_imputed"] = allocate(sub.leftover.iloc[0], sub.cdc_pop)
    d["deaths"] = d.deaths_reported.fillna(d.deaths_imputed)
    # bounds for robustness checks
    d["deaths_lo"] = np.where(d.suppressed, 1, d.deaths_reported)
    d["deaths_hi"] = np.where(d.suppressed, 9, d.deaths_reported)
    d["deaths_mid"] = np.where(d.suppressed, 5, d.deaths_reported)
    return d.drop(columns=["leftover", "n_supp"]), g


# -------------------------------------------------------------------------- SEER
def seer_controls():
    """County-year demographics from SEER (White/Black/Other, 20 age groups).
    Age codes: 00=<1, 01=1-4, 02=5-9, ..., 18=85-89, 19=90+.  Code k>=2 covers 5(k-1)..5(k-1)+4."""
    rows = []
    with open(F_SEER) as f:
        for line in f:
            if line[:4] >= "2010":
                rows.append((int(line[:4]), line[6:11], int(line[13]), int(line[15]),
                             int(line[16:18]), int(line[18:26])))
    s = pd.DataFrame(rows, columns=["year", "fips", "race", "sex", "age", "pop"])
    s["p2564"] = s["pop"] * s.age.between(6, 13)
    s["p65"] = s["pop"] * (s.age >= 14)
    s["pblack"] = s["pop"] * (s.race == 2)
    s["pother"] = s["pop"] * (s.race == 3)
    s["pmale"] = s["pop"] * (s.sex == 1)
    g = s.groupby(["fips", "year"])[["pop", "p2564", "p65", "pblack", "pother", "pmale"]].sum()
    out = pd.DataFrame({
        "seer_pop": g["pop"],
        "sh_age25_64": g.p2564 / g["pop"],
        "sh_age65plus": g.p65 / g["pop"],
        "sh_black": g.pblack / g["pop"],
        "sh_other_race": g.pother / g["pop"],
        "sh_male": g.pmale / g["pop"],
    }).reset_index()
    # SEER code -> CDC code
    out["fips"] = out.fips.replace({"51917": "51019"})   # Bedford County (incl. Bedford city)
    return out


# --------------------------------------------------------------------------- BEA
def bea_income(cdc_names):
    b = pd.read_csv(F_BEA, dtype=str, encoding="latin1", skipfooter=4, engine="python")
    b["GeoFIPS"] = b.GeoFIPS.str.strip().str.strip('" ')
    b = b[(b.LineCode.str.strip() == "3") & ~b.GeoFIPS.str.endswith("000")]
    yrs = [str(y) for y in YEARS]
    long = b.melt(id_vars=["GeoFIPS", "GeoName"], value_vars=yrs, var_name="year", value_name="pcpi")
    long["year"] = long.year.astype(int)
    long["pcpi"] = pd.to_numeric(long.pcpi, errors="coerce")

    # Expand Virginia combination areas (519xx, e.g. "Albemarle + Charlottesville, VA*")
    va = cdc_names[cdc_names.fips.str.startswith("51")].copy()
    va["key"] = va.county_name.str.replace(", VA", "", regex=False).str.lower()
    lut = dict(zip(va.key, va.fips))
    xw = []
    for code, name in b[b.GeoFIPS.str.startswith("519")][["GeoFIPS", "GeoName"]].drop_duplicates().values:
        parts = re.split(r"\s*\+\s*|,\s*", name.replace(", VA*", "").strip())
        for i, p in enumerate(parts):
            p = p.strip()
            cand = ([f"{p} county"] if i == 0 else []) + [f"{p.replace(' City', '')} city", f"{p} city", f"{p} county"]
            hit = next((lut[c.lower()] for c in cand if c.lower() in lut), None)
            if hit:
                xw.append((code, hit))
            else:
                print(f"  [BEA VA] could not match component '{p}' of '{name}'")
    xw += [("15901", "15005"), ("15901", "15009")]      # Maui + Kalawao, HI
    xw = pd.DataFrame(xw, columns=["GeoFIPS", "fips"])
    combo = long.merge(xw, on="GeoFIPS")
    plain = long[~long.GeoFIPS.isin(xw.GeoFIPS)].rename(columns={"GeoFIPS": "fips"})
    plain["fips"] = plain.fips.replace({"46102": "46113"})  # Oglala Lakota -> CDC code
    inc = pd.concat([plain[["fips", "year", "pcpi"]], combo[["fips", "year", "pcpi"]]])
    inc["bea_combined_area"] = inc.fips.isin(xw.fips)
    return inc.drop_duplicates(["fips", "year"])


# -------------------------------------------------------------------------- RUCC
def rucc():
    r = pd.read_csv(F_RUCC, dtype=str, encoding="latin1")
    r = r[r.Attribute == "RUCC_2023"][["FIPS", "Value"]]
    r.columns = ["fips", "rucc2023"]
    r["rucc2023"] = r.rucc2023.astype(int)
    r["fips"] = r.fips.replace({"46102": "46113"})
    return r


# ---------------------------------------------------------------------- closures
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                      "august", "september", "october", "november", "december"], 1)}


def closures(cdc_names):
    c = pd.read_excel(F_CLOSE).iloc[:, :13]
    c.columns = ["hospital", "address", "city", "state", "zip", "county", "ruca", "cbsa",
                 "medicare", "beds", "month", "year", "converted"]
    c = c.dropna(subset=["hospital", "year"]).copy()
    c["year"] = c.year.astype(int)
    c["month_num"] = c.month.str.strip().str.lower().map(MONTHS)

    def norm(s):
        s = str(s).lower().strip().replace("'", "").replace("saint ", "st. ")
        s = re.sub(r"\bst\s", "st. ", s)
        s = re.sub(r"\s+(county|parish|city|borough|census area)$", "", s)
        return re.sub(r"[^a-z.]", "", s)

    n = cdc_names.assign(st=cdc_names.county_name.str[-2:],
                         nm=cdc_names.county_name.str.rsplit(",", n=1).str[0])
    n["is_city"] = n.nm.str.endswith(" city")
    n["nm"] = n.nm.map(norm)
    n = n.sort_values("is_city")      # prefer the county over an independent city of the same name
    lut = n.drop_duplicates(["st", "nm"]).set_index(["st", "nm"]).fips.to_dict()
    c["fips"] = [lut.get((s.strip(), norm(k))) for s, k in zip(c.state, c.county)]
    miss = c[c.fips.isna() & c.year.between(2014, 2024)]
    if len(miss):
        print("  [closures] unmatched in window:\n", miss[["hospital", "state", "county"]])

    # window flags for each county
    flags = c.groupby("fips").agg(
        pre2014_closure=("year", lambda y: (y < 2014).any()),
        post2024_closure=("year", lambda y: (y > 2024).any()))

    w = c[c.year.between(2014, 2024)].sort_values(["fips", "year", "month_num"])
    # Treatment timing: closures in Jan-Jun count from that year; Jul-Dec count from the next year.
    w["treat_year"] = np.where(w.month_num <= 6, w.year, w.year + 1)
    first = w.groupby("fips").agg(
        closure_year=("year", "first"), closure_month=("month_num", "first"),
        treat_year=("treat_year", "first"), closure_converted=("converted", "first"),
        closure_beds=("beds", "first"), closure_medicare_type=("medicare", lambda s: s.iloc[0].strip()),
        closure_hospital=("hospital", "first"), n_closures_2014_2024=("hospital", "size"),
        total_beds_closed=("beds", "sum"))
    out = flags.join(first, how="outer").reset_index()
    out[["pre2014_closure", "post2024_closure"]] = out[["pre2014_closure", "post2024_closure"]].fillna(False)
    return out, w


# ------------------------------------------------------------------------- build
def main():
    print("Loading CDC county deaths ...")
    d = county_deaths()
    print("Imputing suppressed counts from state leftovers ...")
    d, st_check = impute_suppressed(d)
    names = d.drop_duplicates("fips")[["fips", "county_name"]]

    d = d[~d.st.isin(DROP_STATES) & ~d.fips.isin(DROP_FIPS)]

    print("Building SEER demographics (2010-2024) ...")
    seer = seer_controls()
    print("Loading BEA income ...")
    inc = bea_income(names)
    print("Loading RUCC and closures ...")
    ru = rucc()
    cl, cl_events = closures(names)

    p = (d.merge(seer, on=["fips", "year"], how="left")
          .merge(inc, on=["fips", "year"], how="left")
          .merge(ru, on="fips", how="left")
          .merge(cl, on="fips", how="left"))

    p["nonmetro"] = p.rucc2023 >= 4
    p["ever_closure_2014_2024"] = p.treat_year.notna()
    for col in ["pre2014_closure", "post2024_closure", "bea_combined_area"]:
        p[col] = p[col].fillna(False).astype(bool)
    p["post"] = (p.year >= p.treat_year).astype(int)
    p["event_time"] = p.year - p.treat_year
    p["first_treat"] = p.treat_year.fillna(0).astype(int)   # Callaway-Sant'Anna convention (0 = never)
    p["dod_rate"] = p.deaths / p.seer_pop * 1e5
    p["log_pop"] = np.log(p.seer_pop)
    p["log_pcpi"] = np.log(p.pcpi)
    base = p[p.year == 2013].set_index("fips").log_pcpi.rename("log_pcpi_2013")
    p = p.merge(base, on="fips", how="left")

    cols = ["fips", "county_name", "st", "year", "source",
            "deaths", "deaths_reported", "suppressed", "deaths_imputed", "deaths_lo", "deaths_mid", "deaths_hi",
            "dod_rate", "seer_pop", "cdc_pop", "log_pop",
            "sh_age25_64", "sh_age65plus", "sh_black", "sh_other_race", "sh_male",
            "pcpi", "log_pcpi", "log_pcpi_2013", "bea_combined_area",
            "rucc2023", "nonmetro",
            "ever_closure_2014_2024", "treat_year", "first_treat", "post", "event_time",
            "closure_year", "closure_month", "closure_converted", "closure_beds", "closure_medicare_type",
            "closure_hospital", "n_closures_2014_2024", "total_beds_closed",
            "pre2014_closure", "post2024_closure"]
    p = p[cols].sort_values(["fips", "year"])
    p.to_csv(OUT / "panel_county_year_2010_2024.csv", index=False)
    cl_events.to_csv(OUT / "closures_2014_2024_matched.csv", index=False)
    st_check.to_csv(OUT / "state_leftover_check.csv", index=False)

    # ------------------------------------------------------------ diagnostics
    print("\n=== Panel diagnostics ===")
    print(f"rows {len(p):,}  counties {p.fips.nunique():,}  years {p.year.min()}-{p.year.max()}")
    print("county-years per year:", p.groupby("year").size().unique())
    print("missing values by column (non-zero only):")
    na = p.isna().sum(); na = na[na > 0]
    na = na.drop([c for c in na.index if c.startswith(("closure_", "treat_", "event_", "deaths_reported",
                                                       "deaths_imputed", "n_closures", "total_beds"))])
    print(na.to_string() if len(na) else "  none")
    print(f"suppressed share: {p.suppressed.mean():.3f}  "
          f"(nonmetro {p[p.nonmetro].suppressed.mean():.3f})")
    print("imputed deaths range:", p.deaths_imputed.min().round(2), "-", p.deaths_imputed.max().round(2))
    chk = (p.assign(st=p.fips.str[:2]).groupby(["st", "year"]).deaths.sum()
             .reset_index().merge(state_totals(), on=["st", "year"]))
    print("state-years where county sum == state total (excl. dropped states/counties):",
          f"{np.isclose(chk.deaths, chk.state_total).mean():.3f}")
    tc = p[p.ever_closure_2014_2024].drop_duplicates("fips")
    print(f"treated counties {len(tc)}  (nonmetro {tc.nonmetro.sum()})  "
          f"by treat_year: {tc.treat_year.astype(int).value_counts().sort_index().to_dict()}")
    ctrl = p[~p.ever_closure_2014_2024 & p.nonmetro & ~p.pre2014_closure].fips.nunique()
    print(f"clean nonmetro controls (no closure 2005-2024): {ctrl}")
    print(f"\nWrote {OUT / 'panel_county_year_2010_2024.csv'}")


if __name__ == "__main__":
    main()
