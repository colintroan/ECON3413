## =============================================================================
## Callaway & Sant'Anna (2021) staggered DiD:
##   Rural hospital closure -> deaths of despair (drug, alcohol, suicide) per 100k
##
## Implementation: R package `did` (att_gt -> aggte), doubly robust (DRDID).
## Run from the project folder:
##   "C:/Program Files/R/R-4.4.1/bin/Rscript.exe" analysis/callaway_santanna.R
## Outputs: analysis/output_cs/
##
## Sample rules
##   * first_treat == 2025 (no post period inside 2010-2024)  -> recoded to 0
##   * pre2014_closure == TRUE and not 2014-2024 treated       -> dropped
##   * Main sample: nonmetro counties
##   * Covariates: 2013 (baseline) values, time-invariant
## =============================================================================

suppressPackageStartupMessages({
  library(did)
  library(data.table)
  library(ggplot2)
})

set.seed(20210101)
BITERS <- 1000
MIN_E <- -4
MAX_E <- 5

OUT <- file.path("analysis", "output_cs")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

## ---------------------------------------------------------------- data -------
raw <- fread(file.path("data", "panel_county_year_2010_2024.csv"),
             colClasses = list(character = c("fips", "st")))
stopifnot(nrow(raw) == 3105 * 15)

d <- copy(raw)
d[, nonmetro := as.logical(nonmetro)]
d[, pre2014_closure := as.logical(pre2014_closure)]
d[, first_treat := as.integer(first_treat)]
n_recode_2025 <- uniqueN(d[first_treat == 2025, fips])
d[first_treat == 2025, first_treat := 0L]

# baseline (2013) covariates and population weight, time invariant
base_vars <- c("log_pop", "sh_age25_64", "sh_age65plus", "sh_black",
               "sh_other_race", "sh_male", "log_pcpi_2013")
b13 <- d[year == 2013, c("fips", base_vars, "seer_pop"), with = FALSE]
setnames(b13, c("fips", paste0(base_vars, "_b"), "w_pop13"))
d <- merge(d, b13, by = "fips")
COVS <- paste0(base_vars, "_b")
XF <- as.formula(paste("~", paste(COVS, collapse = " + ")))

# alternative outcomes (rates per 100k) for suppression bounds
d[, rate_lo := deaths_lo / seer_pop * 1e5]
d[, rate_hi := deaths_hi / seer_pop * 1e5]

# RUCC groups for the all-county spec
d[, rucc_grp := factor(fifelse(rucc2023 <= 3, "metro",
                        fifelse(rucc2023 %in% c(4, 6, 8), "nonmetro_adj",
                                "nonmetro_nonadj")))]

d[, id := as.integer(factor(fips))]
# did's faster_mode recodes never-treated g=0 to Inf, so g and t must be double
d[, first_treat := as.numeric(first_treat)]
d[, year := as.numeric(year)]
d[, treated := first_treat > 0]

# drop pre-2014 closure counties that are not 2014-2024 treated
drop_ids <- unique(d[pre2014_closure == TRUE & first_treat == 0,
                     .(fips, nonmetro)])
d <- d[!(pre2014_closure == TRUE & first_treat == 0)]
cat(sprintf("Recoded first_treat 2025 -> 0: %d counties\n", n_recode_2025))
cat(sprintf("Dropped pre-2014-closure counties: %d total (%d nonmetro, %d metro)\n",
            nrow(drop_ids), sum(drop_ids$nonmetro), sum(!drop_ids$nonmetro)))

dn <- d[nonmetro == TRUE]

## ------------------------------------------------------- cohort table -------
cohort_tab <- function(dd, label) {
  u <- unique(dd[, .(fips, first_treat, closure_converted)])
  t <- u[, .(n_counties = .N,
             n_complete = sum(first_treat > 0 & closure_converted == 0, na.rm = TRUE),
             n_converted = sum(first_treat > 0 & closure_converted == 1, na.rm = TRUE)),
         by = first_treat][order(first_treat)]
  t[, post_periods_in_panel := fifelse(first_treat == 0, NA_integer_,
                                       as.integer(2024 - first_treat + 1))]
  t[, cohort := fifelse(first_treat == 0, "never-treated", as.character(first_treat))]
  t[, sample := label]
  t[, .(sample, cohort, n_counties, n_complete, n_converted, post_periods_in_panel)]
}
coh <- rbind(cohort_tab(dn, "nonmetro (main)"), cohort_tab(d, "all counties"))
coh <- rbind(coh, data.table(sample = c("nonmetro (main)", "all counties"),
                             cohort = "dropped_pre2014_closure",
                             n_counties = c(sum(drop_ids$nonmetro), nrow(drop_ids)),
                             n_complete = NA, n_converted = NA,
                             post_periods_in_panel = NA))
fwrite(coh, file.path(OUT, "cohort_sizes.csv"))
print(coh)

## ------------------------------------------------------------ helpers -------
run_cs <- function(dd, yname = "dod_rate", xformla = XF, control = "nevertreated",
                   weights = NULL, base = "varying", tname = "year") {
  att_gt(yname = yname, tname = tname, idname = "id", gname = "first_treat",
         xformla = xformla, data = as.data.frame(dd), panel = TRUE,
         control_group = control, weightsname = weights,
         est_method = "dr", base_period = base,
         bstrap = TRUE, cband = TRUE, biters = BITERS, clustervars = "id",
         alp = 0.05)
}

overall_row <- function(agg, spec, weighting, aggtype, mp, dd) {
  z <- qnorm(0.975)
  ntr <- uniqueN(dd[first_treat > 0, id]); nco <- uniqueN(dd[first_treat == 0, id])
  data.table(spec = spec, weighting = weighting, aggregation = aggtype,
             att = agg$overall.att, se = agg$overall.se,
             ci_lo = agg$overall.att - z * agg$overall.se,
             ci_hi = agg$overall.att + z * agg$overall.se,
             p_value = 2 * pnorm(-abs(agg$overall.att / agg$overall.se)),
             attgt_pretest_p = if (is.null(mp$Wpval)) NA_real_ else as.numeric(mp$Wpval)[1],
             n_treated = ntr, n_never_treated = nco)
}

summarise_spec <- function(mp, spec, weighting, dd) {
  s <- aggte(mp, type = "simple", na.rm = TRUE)
  g <- aggte(mp, type = "group", na.rm = TRUE)
  rbind(overall_row(s, spec, weighting, "simple", mp, dd),
        overall_row(g, spec, weighting, "group", mp, dd))
}

# Joint Wald test that all event-study pre-period coefficients are zero
# (varying base: e = -4..-1 are all placebo ATTs; universal base: e = -4..-2,
# e = -1 is the normalised reference with NA se), using aggte influence functions.
es_pretest <- function(es) {
  keep <- which(es$egt < 0 & !is.na(es$se.egt) & es$se.egt > 0)
  if (length(keep) == 0) return(c(W = NA, df = 0, p = NA))
  IF <- es$inf.function$dynamic.inf.func.e[, keep, drop = FALSE]
  n <- nrow(IF); V <- crossprod(IF) / n^2
  b <- es$att.egt[keep]
  W <- tryCatch(as.numeric(t(b) %*% solve(V, b)), error = function(e) NA_real_)
  c(W = W, df = length(keep), p = pchisq(W, length(keep), lower.tail = FALSE))
}

es_table <- function(es, label) {
  z <- qnorm(0.975)
  pt <- es_pretest(es)
  data.table(spec = label, e = es$egt, att = es$att.egt, se = es$se.egt,
             ci_lo_pointwise = es$att.egt - z * es$se.egt,
             ci_hi_pointwise = es$att.egt + z * es$se.egt,
             crit_val_uniform = es$crit.val.egt,
             ci_lo_uniform = es$att.egt - es$crit.val.egt * es$se.egt,
             ci_hi_uniform = es$att.egt + es$crit.val.egt * es$se.egt,
             overall_post_att = es$overall.att, overall_post_se = es$overall.se,
             pre_wald_stat = pt[["W"]], pre_wald_df = pt[["df"]], pre_wald_p = pt[["p"]])
}

gt_table <- function(mp, label) {
  data.table(spec = label, group = mp$group, time = mp$t, e = mp$t - mp$group,
             att = mp$att, se = mp$se,
             ci_lo_uniform = mp$att - mp$c * mp$se,
             ci_hi_uniform = mp$att + mp$c * mp$se,
             crit_val_uniform = mp$c)
}

safe <- function(expr, label) {
  tryCatch(expr, error = function(e) {
    message(sprintf("SPEC FAILED [%s]: %s", label, conditionMessage(e))); NULL
  })
}

results <- list(); es_all <- list(); gt_all <- list(); cal_all <- list()

## --------------------------------------------------------------- main -------
for (w in c("unweighted", "pop-weighted")) {
  wn <- if (w == "unweighted") NULL else "w_pop13"
  lab <- paste0("main (DR, never-treated, 2013 covariates) | ", w)
  cat("\n==== ", lab, " ====\n")
  mp <- run_cs(dn, weights = wn)
  print(summary(mp))
  results[[length(results) + 1]] <- summarise_spec(mp, "main", w, dn)
  gt_all[[length(gt_all) + 1]] <- gt_table(mp, paste("main varying base |", w))

  es <- aggte(mp, type = "dynamic", min_e = MIN_E, max_e = MAX_E, na.rm = TRUE)
  es_all[[length(es_all) + 1]] <- es_table(es, paste("main varying base |", w))
  cal <- aggte(mp, type = "calendar", na.rm = TRUE)
  cal_all[[length(cal_all) + 1]] <- data.table(
    spec = paste("main |", w), year = cal$egt, att = cal$att.egt, se = cal$se.egt,
    ci_lo_uniform = cal$att.egt - cal$crit.val.egt * cal$se.egt,
    ci_hi_uniform = cal$att.egt + cal$crit.val.egt * cal$se.egt,
    overall_att = cal$overall.att, overall_se = cal$overall.se)

  # balanced-in-event-time event study (cohorts observed e = -4..+3) as a check
  esb <- safe(aggte(mp, type = "dynamic", balance_e = 3, min_e = MIN_E, max_e = 3,
                    na.rm = TRUE), "balance_e")
  if (!is.null(esb)) es_all[[length(es_all) + 1]] <-
    es_table(esb, paste("main varying base, balance_e=3 |", w))

  # universal base period event study
  mpu <- run_cs(dn, weights = wn, base = "universal")
  gt_all[[length(gt_all) + 1]] <- gt_table(mpu, paste("main universal base |", w))
  esu <- aggte(mpu, type = "dynamic", min_e = MIN_E, max_e = MAX_E, na.rm = TRUE)
  es_all[[length(es_all) + 1]] <- es_table(esu, paste("main universal base |", w))
}

## --------------------------------------------------------- robustness -------
rob_specs <- list(
  list(key = "a_notyettreated", dd = function() dn, args = list(control = "notyettreated")),
  list(key = "b_unconditional", dd = function() dn, args = list(xformla = ~1)),
  list(key = "c_lo_hidden_cells_eq_1", dd = function() dn, args = list(yname = "rate_lo")),
  list(key = "c_hi_hidden_cells_eq_9", dd = function() dn, args = list(yname = "rate_hi")),
  list(key = "d_complete_closures_only",
       dd = function() dn[first_treat == 0 | closure_converted == 0], args = list()),
  list(key = "e_all_counties_rucc_cov", dd = function() d,
       args = list(xformla = update(XF, ~ . + rucc_grp)))
)

# (f) drop 2020-2021. att_gt requires consecutive period indices for the
# varying base period, so years are re-indexed (2019 -> 10, 2022 -> 11, ...);
# cohorts 2020/2021 (treated inside the excluded window) are dropped.
yrs_f <- setdiff(2010:2024, 2020:2021)
make_f <- function() {
  x <- dn[year %in% yrs_f & !(first_treat %in% c(2020, 2021))]
  x[, t_idx := as.numeric(match(year, yrs_f))]
  x[, first_treat := fifelse(first_treat == 0, 0, as.numeric(match(first_treat, yrs_f)))]
  x
}
rob_specs[[length(rob_specs) + 1]] <-
  list(key = "f_excl_2020_2021", dd = make_f, args = list(tname = "t_idx"))

for (sp in rob_specs) {
  for (w in c("unweighted", "pop-weighted")) {
    lab <- paste(sp$key, "|", w)
    cat("\n==== ", lab, " ====\n")
    dd <- sp$dd()
    args <- c(list(dd = dd, weights = if (w == "unweighted") NULL else "w_pop13"), sp$args)
    mp <- safe(do.call(run_cs, args), lab)
    if (is.null(mp)) {
      results[[length(results) + 1]] <- data.table(spec = sp$key, weighting = w,
                                                   aggregation = "FAILED")
      next
    }
    r <- safe(summarise_spec(mp, sp$key, w, dd), lab)
    if (!is.null(r)) results[[length(results) + 1]] <- r
    es <- safe(aggte(mp, type = "dynamic", min_e = MIN_E, max_e = MAX_E, na.rm = TRUE), lab)
    if (!is.null(es)) es_all[[length(es_all) + 1]] <- es_table(es, lab)
  }
}

## ------------------------------------------------------------ outputs -------
res <- rbindlist(results, fill = TRUE)
fwrite(res, file.path(OUT, "overall_att_robustness.csv"))
esd <- rbindlist(es_all, fill = TRUE)
fwrite(esd, file.path(OUT, "event_study.csv"))
fwrite(rbindlist(gt_all), file.path(OUT, "group_time_att.csv"))
fwrite(rbindlist(cal_all), file.path(OUT, "calendar_att.csv"))

options(width = 200)
print(res)

## --------------------------------------------------------------- plot -------
pd <- esd[spec %in% c("main varying base | unweighted", "main universal base | unweighted",
                      "main varying base | pop-weighted", "main universal base | pop-weighted")]
pd[, base := fifelse(grepl("universal", spec), "Universal base period (e = -1)",
                     "Varying base period (default)")]
pd[, wt := fifelse(grepl("pop-weighted", spec), "Population-weighted (2013 pop)",
                   "Unweighted")]
pd[, period := fifelse(e < 0, "pre", "post")]
p <- ggplot(pd, aes(x = e, y = att)) +
  geom_hline(yintercept = 0, linewidth = 0.4) +
  geom_vline(xintercept = -1, linetype = "dashed", colour = "grey50", linewidth = 0.4) +
  geom_linerange(aes(ymin = ci_lo_uniform, ymax = ci_hi_uniform, colour = period),
                 linewidth = 3, alpha = 0.25) +
  geom_errorbar(aes(ymin = ci_lo_pointwise, ymax = ci_hi_pointwise, colour = period),
                width = 0.15, linewidth = 0.6) +
  geom_point(aes(colour = period), size = 2) +
  scale_colour_manual(values = c(pre = "#4C6EA8", post = "#C0504D"), guide = "none") +
  scale_x_continuous(breaks = MIN_E:MAX_E) +
  facet_grid(wt ~ base, scales = "free_y") +
  labs(x = "Years relative to closure (e)",
       y = "ATT: deaths of despair per 100k",
       title = "Callaway & Sant'Anna event study: rural hospital closure and deaths of despair",
       subtitle = paste0("Nonmetro counties, never-treated controls, DR with 2013 covariates. ",
                         "Thin bars: 95% pointwise CI; shaded: 95% uniform band. ",
                         "Dashed line: e = -1.")) +
  theme_bw(base_size = 10) + theme(panel.grid.minor = element_blank())
ggsave(file.path(OUT, "event_study_plot.png"), p, width = 10, height = 7, dpi = 200)
cat("\nDone. Outputs in", OUT, "\n")
