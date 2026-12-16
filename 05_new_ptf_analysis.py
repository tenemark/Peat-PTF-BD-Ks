# -*- coding: utf-8 -*-
"""
Context-specific log-log pedotransfer functions (PTFs): Ks vs bulk density in peat.

Model (all PTFs):  log10(Ks) = a + b * log10(BD)      fitted by ordinary least squares
Data:              only samples with BD < 0.2 g/cm3 (setting BD_MAX)
Evaluation:        leave-one-site-out (LOSO) cross-validation; RMSE (log10 m/s) is
                   computed from the pooled out-of-site residuals of all iterations

Three reference PTFs are used to judge each context-specific PTF:
  1) Full-database generic PTF: trained on all samples.
  2) Same-data generic PTF: trained on exactly the samples that the context
     variable is known for (e.g. all forest + open samples for tree cover).
     The only difference from the context PTFs is the stratification itself.
     This is the main reference.
  3) Size-matched comparison: every PTF (context and same-data generic) is
     trained on the same number of sites and samples, drawn at random many
     times, so differences cannot come from training-set size.

In all comparisons, the context PTF and the reference PTF predict exactly the
same held-out samples, and the held-out site is never in either training set.

Outputs (a suffix is added for restricted sensitivity runs)
  Figure5_context_PTFs.png
  Table2_PTF_parameters.csv               main table
  TableS_size_matched.csv                 training-size-matched comparison
  TableS_context_composition.csv          how subgroups differ in other properties
  TableS_adjusted_context_effects.csv     context effects with/without Ks method & depth
  Confounding_cramersV.csv                overlap between context variables
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from pathlib import Path

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUTPUT_DIR = Path('output')
INPUT_FILE = OUTPUT_DIR / "peat_hydraulic_database.csv"
FIG_DIR = Path('Figures')

SITE, BD, KS = "Site", "Bulk density (g/cm3)", "Ks (m/s)"
DEPTH, METHOD = "Depth (m)", "Ks method"

# Context categories and the subgroups to analyse. Matching is case-insensitive
# and substring-based, so "Sphagnum peat" -> "sphagnum", "Woody peat" -> "woody".
CONTEXTS = {
    "Peatland type":  ["fen", "bog"],
    "Disturbance":    ["pristine", "drained"],
    "Peat substrate": ["sphagnum", "sedge", "woody"],
    "Tree cover":     ["open", "forest"],
    "Climate zone":   ["northern", "tropical", "permafrost"],
}

BD_MAX = 0.2          # PTFs are fitted only on samples with BD < BD_MAX (g/cm3)
MIN_SAMPLES = 10      # minimum samples to fit a context PTF
MIN_SITES = 3         # minimum sites (LOSO needs several sites)
ALPHA = 0.05          # significance level for the site-paired Wilcoxon test
GAIN_AS_PERCENT = True   # panel (f): gain in % of generic RMSE (False: log10 m/s)
N_REPEAT = 200        # random repetitions in the size-matched comparison
SEED = 42             # makes the random draws reproducible

# subgroup palette
SUBGROUP_PALETTE = [
    "#3F9B7A",  # [0]  Fen         — wet meadow / mineral-rich wetland green
    "#6B4226",  # [1]  Bog         — dark peat / acidic brown

    "#2D6A3F",  # [2]  Pristine    — natural forest green
    "#D17A22",  # [3]  Drained     — dry soil / disturbance amber

    "#79A83B",  # [4]  Sphagnum    — vivid moss green
    "#D9B45B",  # [5]  Sedge       — straw / golden grass
    "#70452A",  # [6]  Woody       — bark / woody brown

    "#164D36",  # [7]  Forest      — deep dense canopy green
    "#6FAFE0",  # [8]  Open        — open sky blue

    "#6256A4",  # [9]  Northern    — cool violet / boreal twilight
    "#E4775E",  # [10] Tropic      — warm tropical coral
    "#C5B8E8",  # [11] Permafrost  — icy lavender / frozen ground

    "#888888",  # [12] Generic     — neutral grey
]
P = SUBGROUP_PALETTE
SUBGROUP_COLOR = {"fen": P[0], "bog": P[1], "pristine": P[2], "drained": P[3],
                  "sphagnum": P[4], "sedge": P[5], "woody": P[6],
                  "forest": P[7], "open": P[8],
                  "northern": P[9], "tropical": P[10], "permafrost": P[11]}
GENERIC_COLOR = P[12]
MARKERS = ["o", "s", "^"]          # by position within a category

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    'svg.fonttype': 'none'
})
SUFFIX = ""           # set by run() for sensitivity runs


def out(name):
    return name.replace(".", SUFFIX + ".", 1)


# ----------------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------------
def match_context(value, options):
    """Return the first context label contained in the (lower-case) value, else NaN."""
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    for opt in options:
        if opt in v:
            return opt
    return np.nan


def prepare(df, restrict=None):
    d = df.dropna(subset=[BD, KS]).copy()
    d = d[(d[BD] > 0) & (d[BD] < BD_MAX) & (d[KS] > 0)].copy()  # BD threshold; log10 needs > 0
    d["x"] = np.log10(d[BD])
    d["y"] = np.log10(d[KS])
    for cat, options in CONTEXTS.items():
        d[cat + "_ctx"] = d[cat].apply(match_context, options=options)
    # Optional sensitivity run, e.g. restrict={"Climate zone": "northern"}
    for col, val in (restrict or {}).items():
        d = d[d[col + "_ctx"] == val] if col in CONTEXTS else d[d[col] == val]
    return d


# ----------------------------------------------------------------------------
# Fitting and leave-one-site-out evaluation
# ----------------------------------------------------------------------------
def fit(data):
    """OLS fit of y = a + b*x. Returns intercept, slope, R², SEs."""
    r = stats.linregress(data["x"], data["y"])
    return dict(a=r.intercept, b=r.slope, r2=r.rvalue ** 2,
                se_a=r.intercept_stderr, se_b=r.stderr)


def loso(test_pool, train_pool):
    """
    Leave-one-site-out (LOSO) cross-validation with pooled RMSE.

    In each iteration, all observations from one site are excluded from model
    fitting and used exclusively for validation; the remaining sites are used to
    fit the PTF. One PTF is therefore fitted per site, i.e. as many fitted PTFs as
    there are sites. The out-of-site residuals from all iterations are pooled, and
    a single RMSE is computed from them:

        LOSO-RMSE = sqrt( mean over all samples of (observed - predicted)^2 )

    Returns the pooled RMSE and the per-site RMSE (the latter is used only for
    the paired significance test, not for the reported RMSE).
    """
    residuals, site_rmse = [], {}
    for s in test_pool[SITE].unique():
        train = train_pool[train_pool[SITE] != s]     # fit without site s
        test = test_pool[test_pool[SITE] == s]        # validate on site s only
        p = fit(train)
        r = test["y"] - (p["a"] + p["b"] * test["x"])
        residuals.append(r)
        site_rmse[s] = np.sqrt(np.mean(r ** 2))
    pooled = pd.concat(residuals)
    assert len(pooled) == len(test_pool)              # every sample predicted once
    return np.sqrt(np.mean(pooled ** 2)), pd.Series(site_rmse)


def compare(site_rmse_ref, site_rmse_ctx):
    """Site-paired Wilcoxon signed-rank test on per-site RMSE (reference vs context)."""
    common = site_rmse_ref.index.intersection(site_rmse_ctx.index)
    diff = site_rmse_ref[common] - site_rmse_ctx[common]
    if len(common) < 6 or np.allclose(diff, 0):
        return np.nan                       # too few sites for a meaningful test
    return stats.wilcoxon(site_rmse_ref[common], site_rmse_ctx[common]).pvalue


def describe(delta, rmse_ref, p):
    """Text for the comparison column. delta > 0 means the context PTF is better."""
    if np.isnan(p):
        verdict = "too few sites to test"
    elif p < ALPHA:
        verdict = "better" if delta > 0 else "worse"
    else:
        verdict = "no significant difference"
    ptxt = "" if np.isnan(p) else f", p={p:.3f}"
    return f"ΔRMSE {delta:+.3f} ({100 * delta / rmse_ref:+.1f}%){ptxt}; {verdict}"


def valid(sub):
    return len(sub) >= MIN_SAMPLES and sub[SITE].nunique() >= MIN_SITES


# ----------------------------------------------------------------------------
# Main table (Table 2)
# ----------------------------------------------------------------------------
def table_row(cat, ctx, data, p, rmse, comp, comp_full=""):
    return {
        "Category": cat, "Context": ctx,
        "samples (sites)": f"{len(data)} ({data[SITE].nunique()})",
        "Intercept (a)": f"{p['a']:.2f} ± {p['se_a']:.2f}",
        "Slope (b)": f"{p['b']:.2f} ± {p['se_b']:.2f}",
        "R²": round(p["r2"], 2), "LOSO-RMSE": round(rmse, 3),
        "Comparison vs Generic": comp,
        "Comparison vs full-database generic": comp_full,
    }


def build_table(d):
    rows, fits, gains = [], {}, []

    g = fit(d)
    rmse_g, _ = loso(d, d)
    fits["generic"] = g
    rows.append(table_row("Generic", "All samples", d, g, rmse_g, "reference"))

    for cat in CONTEXTS:
        pool = d[d[cat + "_ctx"].notna()]   # same-data generic: all samples of this category
        if not valid(pool):
            gains += [{"Category": cat, "Context": c} for c in CONTEXTS[cat]]
            continue
        gp = fit(pool)
        rmse_p, _ = loso(pool, pool)
        rows.append(table_row(cat, "Generic (same data)", pool, gp, rmse_p,
                              "reference for this category"))

        for ctx in CONTEXTS[cat]:
            sub = d[d[cat + "_ctx"] == ctx]
            if not valid(sub):
                rows.append({"Category": cat, "Context": ctx,
                             "samples (sites)": f"{len(sub)} ({sub[SITE].nunique()})",
                             "Comparison vs Generic": "insufficient data"})
                gains.append({"Category": cat, "Context": ctx})
                continue
            p = fit(sub)
            fits[(cat, ctx)] = p
            rmse_c, site_c = loso(sub, sub)    # context PTF
            rmse_s, site_s = loso(sub, pool)   # same-data generic, same test samples
            rmse_f, site_f = loso(sub, d)      # full-database generic, same test samples
            d_s, d_f = rmse_s - rmse_c, rmse_f - rmse_c
            rows.append(table_row(
                cat, ctx, sub, p, rmse_c,
                describe(d_s, rmse_s, compare(site_s, site_c)),
                describe(d_f, rmse_f, compare(site_f, site_c))))
            gains.append({"Category": cat, "Context": ctx,
                          "same": d_s, "full": d_f,
                          "same_pct": 100 * d_s / rmse_s, "full_pct": 100 * d_f / rmse_f})
    gains = pd.DataFrame(gains).reindex(
        columns=["Category", "Context", "same", "full", "same_pct", "full_pct"])
    return pd.DataFrame(rows), fits, gains

# ----------------------------------------------------------------------------
# Size-matched comparison (reviewer point 1b)
# ----------------------------------------------------------------------------
def as_arrays(df):
    s = df[SITE].values
    return {"x": df["x"].values, "y": df["y"].values,
            "idx": {site: np.flatnonzero(s == site) for site in pd.unique(s)}}


def matched_loso_rmse(test, train, k, n, rng):
    """
    One LOSO run in which each training set has k randomly drawn sites and at
    most n randomly drawn samples from those sites. Returns pooled RMSE.
    """
    sq = []
    for s, ti in test["idx"].items():
        sites = [t for t in train["idx"] if t != s]
        pick = rng.choice(len(sites), size=min(k, len(sites)), replace=False)
        idx = np.concatenate([train["idx"][sites[i]] for i in pick])
        if len(idx) > n:
            idx = rng.choice(idx, size=n, replace=False)
        x, y = train["x"][idx], train["y"][idx]
        if np.ptp(x) == 0:                           # degenerate draw: use all sites
            idx = np.concatenate([train["idx"][t] for t in sites])
            x, y = train["x"][idx], train["y"][idx]
        b, a = np.polyfit(x, y, 1)
        sq.append((test["y"][ti] - (a + b * test["x"][ti])) ** 2)
    return np.sqrt(np.mean(np.concatenate(sq)))


def build_matched_table(d):
    """
    Within each category, every training set gets the same number of sites (k)
    and samples (n) as the smallest subgroup has in its LOSO folds:
      k = sites in smallest subgroup - 1
      n = median LOSO training-set size of the smallest subgroup
    Both the context PTF (drawn from the subgroup) and the same-data generic PTF
    (drawn from all samples of the category) are trained under these limits,
    N_REPEAT times, and predict the same held-out sites.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for cat in CONTEXTS:
        pool = d[d[cat + "_ctx"].notna()]
        subs = {c: pool[pool[cat + "_ctx"] == c] for c in CONTEXTS[cat]}
        subs = {c: s for c, s in subs.items() if valid(s)}
        if len(subs) < 2:
            continue
        smallest = min(subs.values(), key=lambda s: (s[SITE].nunique(), len(s)))
        k = smallest[SITE].nunique() - 1
        n = int(np.median([len(smallest) - c for c in smallest[SITE].value_counts()]))
        pool_a = as_arrays(pool)
        for ctx, sub in subs.items():
            sub_a = as_arrays(sub)
            r_ctx = np.array([matched_loso_rmse(sub_a, sub_a, k, n, rng)
                              for _ in range(N_REPEAT)])
            r_gen = np.array([matched_loso_rmse(sub_a, pool_a, k, n, rng)
                              for _ in range(N_REPEAT)])
            delta = r_gen - r_ctx
            q = lambda v: f"{v.mean():.3f} [{np.percentile(v, 2.5):.3f}–{np.percentile(v, 97.5):.3f}]"
            rows.append({
                "Category": cat, "Context": ctx,
                "samples (sites)": f"{len(sub)} ({sub[SITE].nunique()})",
                "Training sites (k)": k, "Training samples (n, max)": n,
                "LOSO-RMSE context, mean [95% range]": q(r_ctx),
                "LOSO-RMSE same-data generic, mean [95% range]": q(r_gen),
                "ΔRMSE (generic − context), mean [95% range]": q(delta),
                "Repetitions with context better (%)": round(100 * np.mean(delta > 0), 1),
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Confounding diagnostics (reviewer point 1a)
# ----------------------------------------------------------------------------
def context_composition(d):
    """For each subgroup: how its sites/samples are distributed over all other
    context variables and Ks method, plus depth and BD distribution."""
    rows = []
    for cat in CONTEXTS:
        for ctx in CONTEXTS[cat]:
            sub = d[d[cat + "_ctx"] == ctx]
            if sub.empty:
                continue
            for var in [c for c in CONTEXTS if c != cat] + [METHOD]:
                col = var + "_ctx" if var in CONTEXTS else var
                for level, g in sub.groupby(sub[col].fillna("unknown")):
                    rows.append([cat, ctx, var, level, g[SITE].nunique(), len(g)])
            for label, col in [("Depth (m), median [IQR]", DEPTH),
                               ("BD (g/cm3), median [IQR]", BD)]:
                v = sub[col].dropna()
                if len(v):
                    q1, q2, q3 = v.quantile([.25, .5, .75])
                    rows.append([cat, ctx, label, f"{q2:.2f} [{q1:.2f}–{q3:.2f}]",
                                 sub.loc[v.index, SITE].nunique(), len(v)])
    return pd.DataFrame(rows, columns=["Category", "Context", "Variable", "Level",
                                       "sites", "samples"])


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    return np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))


def context_overlap(d):
    """Cramér's V between context variables at site level (0 = independent, 1 = identical)."""
    cats = list(CONTEXTS)
    site_df = d.groupby(SITE)[[c + "_ctx" for c in cats]].first()
    cv = pd.DataFrame(index=cats, columns=cats, dtype=float)
    for a in cats:
        for b in cats:
            cv.loc[a, b] = cramers_v(site_df[a + "_ctx"], site_df[b + "_ctx"])
    return cv.round(2)


def adjusted_effects(d):
    """
    For each category: the shift in log10(Ks) between subgroups at the same BD,
    (A) unadjusted and (B) adjusted for Ks method and depth. Both models use the
    same samples and site-clustered standard errors. If the effect shrinks
    towards zero in (B), method/depth explain part of the context effect.
    """
    rows = []
    for cat in CONTEXTS:
        m = d[d[cat + "_ctx"].notna()].rename(
            columns={cat + "_ctx": "ctx", METHOD: "method", DEPTH: "depth"})
        covs = [c for c in ["method", "depth"] if c in m and m[c].notna().mean() > 0.5]
        m = m.dropna(subset=covs)
        covs = [c for c in covs if m[c].nunique() > 1]
        if m["ctx"].nunique() < 2 or m[SITE].nunique() < 6:
            continue
        cl = {"groups": pd.factorize(m[SITE])[0]}
        terms = ["C(ctx)"] + ["C(method)" if c == "method" else "depth" for c in covs]
        fa = smf.ols("y ~ x + C(ctx)", m).fit(cov_type="cluster", cov_kwds=cl)
        fb = smf.ols("y ~ x + " + " + ".join(terms), m).fit(cov_type="cluster", cov_kwds=cl)
        ref = sorted(m["ctx"].unique())[0]
        for name in fa.params.index:
            if name.startswith("C(ctx)"):
                lvl = name.split("T.")[1].rstrip("]")
                eff = lambda f: (f"{f.params[name]:+.2f} ± {f.bse[name]:.2f} "
                                 f"(p={f.pvalues[name]:.3f})")
                rows.append({"Category": cat, "Contrast": f"{lvl} vs {ref}",
                             "samples (sites)": f"{len(m)} ({m[SITE].nunique()})",
                             "Effect on log10 Ks, unadjusted": eff(fa),
                             "Effect on log10 Ks, adjusted": eff(fb),
                             "Adjusted for": ", ".join(covs) or "none available"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figure 5
# ----------------------------------------------------------------------------
def make_figure(d, fits, gains, name="Figure5_context_PTFs"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 2, figsize=(7, 7))
    for ax in axes.flat[1:5]:                  # panels a-e share x and y axes
        ax.sharex(axes.flat[0])
        ax.sharey(axes.flat[0])
    letters = "abcdef"
    g = fits["generic"]
    xg = np.linspace(d["x"].min(), d["x"].max(), 100)
    legend_handles = []

    for i, cat in enumerate(CONTEXTS):
        ax = axes.flat[i]
        column = []
        for j, ctx in enumerate(CONTEXTS[cat]):
            col, mk = SUBGROUP_COLOR[ctx], MARKERS[j]
            sub = d[d[cat + "_ctx"] == ctx]
            if not sub.empty:
                ax.scatter(sub[BD], sub["y"], s=7, alpha=0.55, color=col,
                           marker=mk, edgecolor="none", rasterized=True)
            if (cat, ctx) in fits:
                p = fits[(cat, ctx)]
                xs = np.linspace(sub["x"].min(), sub["x"].max(), 50)  # no extrapolation
                ax.plot(10 ** xs, p["a"] + p["b"] * xs, color=col, lw=1.4)
            column.append(Line2D([], [], color=col, marker=mk, markersize=4,
                                 lw=1.4, label=ctx.capitalize()))
        ax.plot(10 ** xg, g["a"] + g["b"] * xg, ls="--", color=GENERIC_COLOR, lw=1.2)
        if i == 4:                             # e: bottom-left panel carries the label
            ax.set_xlabel("Bulk density (g/cm³)")
        elif i == 3:                           # d sits above f: keep tick values only
            pass
        else:
            ax.tick_params(labelbottom=False)
        if i % 2 == 0:                         # left column
            ax.set_ylabel("log$_{10}$ Ks (m/s)")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"({letters[i]}) {cat}", loc="left", fontweight="bold")
        # pad each category to 3 rows so every legend column is one category
        column += [Line2D([], [], color="none", label=" ")] * (3 - len(column))
        legend_handles += column

    # (f) LOSO-RMSE gain vs same-data generic (solid) and full-database generic (hatched)
    ax = axes.flat[5]
    t = gains.iloc[::-1].reset_index(drop=True)
    pos = np.arange(len(t))
    cols = [SUBGROUP_COLOR[c] for c in t["Context"]]
    same, full = ("same_pct", "full_pct") if GAIN_AS_PERCENT else ("same", "full")
    ax.barh(pos + 0.2, t[same].fillna(0), height=0.4, color=cols, lw=0)
    ax.barh(pos - 0.2, t[full].fillna(0), height=0.4, color=cols, alpha=0.4,
            hatch="////", edgecolor="white", lw=0)
    for y in pos[t[same].isna().values]:
        ax.annotate("Not enough data", xy=(0, y), xytext=(3, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=6, fontstyle="italic", color=GENERIC_COLOR)
    ax.set_yticks(pos, [c.capitalize() for c in t["Context"]])
    ax.tick_params(axis="y", labelsize=6, length=2)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.axvline(0, color=GENERIC_COLOR, ls="--", lw=1.2)
    ax.set_xlabel("LOSO-RMSE gain (%)\n> 0: context PTF better" if GAIN_AS_PERCENT
                  else "LOSO-RMSE gain (log$_{10}$ m/s)\n> 0: context PTF better")
    ax.set_title("(f) Gain vs generic", loc="left", fontweight="bold")

    # shared legend: one column per category, plus a reference column
    legend_handles += [
        Line2D([], [], color=GENERIC_COLOR, ls="--", lw=1.2, label="Generic PTF"),
        Patch(facecolor=GENERIC_COLOR, label="Gain vs same-data generic"),
        Patch(facecolor=GENERIC_COLOR, alpha=0.4, hatch="////", edgecolor="white",
              label="Gain vs full generic"),
    ]
    axes.flat[0].xaxis.set_major_locator(plt.MultipleLocator(0.05))  # BD ticks
    fig.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.17,
                        hspace=0.32, wspace=0.28)
    fig.legend(handles=legend_handles, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, 0.0), frameon=False,
               handlelength=1.8, columnspacing=0.9, handletextpad=0.4)
    fig.savefig(FIG_DIR / out(name + ".png"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------
def run(df, restrict=None, tag=""):
    """
    restrict: optional sensitivity filter, e.g. {"Climate zone": "northern"} or
              {"Ks method": "laboratory"}; outputs get the suffix `tag`.
    """
    global SUFFIX
    SUFFIX = tag
    d = prepare(df, restrict)
    n_valid = df.dropna(subset=[BD, KS]).shape[0]
    print(f"Samples with BD and Ks: {n_valid}; used (BD < {BD_MAX} g/cm3"
          f"{', ' + str(restrict) if restrict else ''}): {len(d)} "
          f"from {d[SITE].nunique()} sites\n")

    table, fits, gains = build_table(d)
    table.to_csv(out("Table2_PTF_parameters.csv"), index=False)
    make_figure(d, fits, gains)

    matched = build_matched_table(d)
    matched.to_csv(OUTPUT_DIR / out("TableS_size_matched.csv"), index=False)
    comp = context_composition(d)
    comp.to_csv(OUTPUT_DIR / out("TableS_context_composition.csv"), index=False)
    adj = adjusted_effects(d)
    adj.to_csv(OUTPUT_DIR / out("TableS_adjusted_context_effects.csv"), index=False)
    cv = context_overlap(d)
    cv.to_csv(OUTPUT_DIR / out("Confounding_cramersV.csv"))

    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print("Table 2. Parameters and performance of pedotransfer functions (PTFs) "
          "generated based on the peat samples database\n")
    print(table.to_string(index=False))
    print("\nSize-matched comparison\n")
    print(matched.to_string(index=False))
    print("\nContext effects, unadjusted vs adjusted\n")
    print(adj.to_string(index=False))
    print("\nOverlap between context variables (Cramér's V, site level)\n")
    print(cv.to_string())
    return table


ks_methods = ['3_mod_cube', '6_Ksat_instrument', '5_permeameter']
wetland_trans = {'moderate fen': 'fen', 'raised bog': 'bog', 'blanket': 'bog', 'poor fen': 'fen', 'rich fen': 'fen'}
disturbance_trans = {'marginal drainage': 'disturbed', 'natural': 'pristine',
                    'burnt': 'disturbed', 'drained': 'disturbed',
                    'water treatment': 'disturbed', 'unspecified': np.nan,
                    'natural ': 'pristine', 'rewetted': 'disturbed'}
disturbance_trans = {'marginal drainage': np.nan, 'natural': 'pristine',
                    'burnt': np.nan, 'drained': 'drained',
                    'water treatment': np.nan, 'unspecified': np.nan,
                    'natural ': 'pristine', 'rewetted': 'drained'}

if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)
    df.dropna(subset=['Site', 'Ks (m/s)', 'Bulk density (g/cm3)', 'Source'], axis=0, inplace=True)
    df = df.loc[df['Ks method'].isin(ks_methods)]
    df.loc[df['Source'].str.contains('Firdaus'), 'Site'] = 'S99'  # treat as one site because coordinates are uncertain 

    df['Peatland type'] = df['Peatland type'].replace(wetland_trans)
    df['Disturbance'] = df['Disturbance'].replace(disturbance_trans)
    df['Peat substrate'] = df['Peat substrate'].str.lower()
    run(df)
    # Sensitivity runs for reviewer point 1a (edit labels to match your data):
    # run(df, restrict={"Climate zone": "northern"}, tag="_northern")
    # run(df, restrict={"Peatland type": "bog"}, tag="_bog")
    # run(df, restrict={"Ks method": '2_piezo'}, tag="_piezo")
    



