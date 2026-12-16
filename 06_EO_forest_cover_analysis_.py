"""
Can Earth-observation (EO) tree cover replace locally recorded tree cover in the
tree-cover pedotransfer functions (PTFs)?

For every EO product (and threshold) the script
  1. classifies each sample as forest / open from the EO data,
  2. compares that class with the tree cover recorded in the literature
     (confusion-matrix metrics),
  3. predicts log10(Ks) with the tree-cover PTFs of Table 2 using (a) the literature
     class and (b) the EO class, and compares both with the generic PTF.

PTFs are read from Table2_PTF_parameters.txt (written by peat_ptf_analysis.py):
    log10(Ks) = a + b * log10(BD)

Evaluation sets
  paired  : samples that have BOTH a literature and an EO class. Literature class,
            EO class and generic PTF are scored on identical samples, so the
            comparison is direct.
  eo_only : samples that have an EO class but NO literature class. These were not
            used to fit the tree-cover PTFs, so they show how the EO-based PTFs
            behave on samples outside the PTF training data.
  all_eo  : paired + eo_only, i.e. every sample that has an EO class (what you would
            have available when applying the PTFs with EO data only).
A predictor is scored on a set only if it covers every sample of that set (e.g. the
literature class is not scored on eo_only or all_eo), so each PTF is always compared
with the generic PTF on identical samples.

Note: on the paired set the PTFs were fitted on (most of) the same samples, so the
absolute RMSE and R² are optimistic. What matters is the difference between generic,
literature-class and EO-class predictions on the same samples. The data filters below
must match the ones used when the PTFs were fitted.

Outputs
  TableS_EO_classification.csv        agreement between EO and literature tree cover
  TableS_EO_ptf_performance.csv       RMSE, R² and gain vs generic for each EO product
  6_TreeCover_PTF_EO_eval.png   figure for the selected EO product:
                                      a) tree-cover PTFs, literature class (paired)
                                      b) tree-cover PTFs, EO class (all_eo)
                                      c) generic PTF, paired samples
                                      d) generic PTF, all_eo samples
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
    f1_score, precision_score, r2_score, recall_score,
)

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
INPUT_FILE = "output/peat_hydraulic_database_gee.csv"
PTF_FILE = "Table2_PTF_parameters.txt"
FIG_DIR = Path("figures")

SITE, BD, KS, METHOD = "Site", "Bulk density (g/cm3)", "Ks (m/s)", "Ks method"
Y = "log10 Ks (m/s)"

# Data filters (same as used to fit the PTFs)
KS_METHODS = ["3_mod_cube", "6_Ksat_instrument", "5_permeameter"]
BD_MAX = 0.2                                   # g/cm3, BD < BD_MAX

# EO products and thresholds to evaluate: (source, threshold)
EO_PRODUCTS = [
    ("jrc", None),
    ("palsar", None),
    ("forestclass", None),
    ("hansen", 30),           # % tree cover
    ("hansen", 20),
    ("dynamicworld", 0.5),    # tree probability
    ("agb", 50),              # Mg/ha
]
EO_SOURCE, EO_THRESHOLD = "hansen", 20         # product shown in the figure

# Generic PTF used as reference. Alternative: ("Tree cover", "Generic (same data)")
GENERIC_PTF = ("Generic", "All samples")

# Figure
LIMS = (-8, -1)
SIZE, ALPHA = 5, 0.7
COLORS = {"Open": "#6FAFE0", "Forest": "#164D36", "Generic": "#888888"}  # subgroup palette
MARKERS = {"Open": "o", "Forest": "s", "Generic": "o"}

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
    "svg.fonttype": "none",
})


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def clean_tree_cover(series):
    """Literature tree cover -> 'open' / 'forest' / NaN (same matching as peat_ptf_analysis.py)."""
    def match(v):
        if pd.isna(v):
            return np.nan
        v = str(v).strip().lower()
        for option in ("open", "forest"):
            if option in v:
                return option
        return np.nan
    return series.apply(match)


def load_data():
    df = pd.read_csv(INPUT_FILE)
    df = df.dropna(subset=[KS, BD, METHOD])
    df = df[df[METHOD].isin(KS_METHODS)]
    df = df[(df[BD] > 0) & (df[BD] < BD_MAX) & (df[KS] > 0)].copy()
    df[Y] = np.log10(df[KS])
    df["TreeCover_lit"] = clean_tree_cover(df["Tree cover"])
    return df


def load_ptfs():
    """Read Table 2 -> {(Category, Context): (a, b)} for subgroups that have a PTF."""
    t = pd.read_csv(PTF_FILE, sep="\t", encoding="utf-8-sig")
    # "-8.64 ± 0.27" -> -8.64; the "–" of 'insufficient data' rows becomes NaN
    for src, dst in [("Intercept (a)", "a"), ("Slope (b)", "b")]:
        t[dst] = pd.to_numeric(t[src].str.split("±").str[0].str.strip(), errors="coerce")
    t = t.dropna(subset=["a", "b"])
    ptfs = {(r.Category.strip(), r.Context.strip()): (r.a, r.b) for r in t.itertuples()}
    for key in [GENERIC_PTF, ("Tree cover", "Open"), ("Tree cover", "Forest")]:
        if key not in ptfs:
            raise KeyError(f"PTF {key} not found in {PTF_FILE}")
    return ptfs


# ----------------------------------------------------------------------------
# EO tree-cover classification
# ----------------------------------------------------------------------------
# Continuous products: source -> (value column, validity test)
CONTINUOUS = {
    "hansen":       ("hansen_treecover2000", lambda d: d["hansen_datamask"] == 1),  # %
    "dynamicworld": ("dw_trees",             lambda d: d["dw_valid"] > 0),          # 0-1
    "agb":          ("agb_mg_ha",            lambda d: d["agb_valid"] == 1),        # Mg/ha
}


def classify_eo(df, source, threshold=None):
    """Return a Series with 'forest' / 'open' / NaN (no data) for one EO product."""
    source = {"dw": "dynamicworld"}.get(source.lower(), source.lower())
    forest = open_ = pd.Series(False, index=df.index)

    if source == "jrc":                      # JRC GFC2020: 1 = forest, 0 = non-forest
        forest = (df["jrc_valid"] == 1) & (df["jrc_forest"] == 1)
        open_ = df["jrc_forest"] == 0        # valid flag not required (as in original script)

    elif source == "palsar":                 # 1,2 = forest; 3 = non-forest, 4 = water
        valid = df["palsar_valid"] == 1
        forest = valid & df["palsar_fnf"].isin([1, 2])
        open_ = valid & df["palsar_fnf"].isin([3, 4])   # water counted as open

    elif source == "forestclass":            # 1,2,3 = forest types; no non-forest class,
        forest = (df["forestclass_valid"] == 1) & df["forestclass"].isin([1, 2, 3])
        # so only forest samples can be evaluated for this product

    elif source in CONTINUOUS:
        if threshold is None:
            raise ValueError(f"A threshold is required for '{source}'.")
        column, is_valid = CONTINUOUS[source]
        valid = is_valid(df)
        forest = valid & (df[column] >= threshold)
        open_ = valid & (df[column] < threshold)

    else:
        raise ValueError(f"Unknown source '{source}'. Choose from: jrc, palsar, "
                         f"forestclass, {', '.join(CONTINUOUS)}.")

    eo = pd.Series(np.nan, index=df.index, dtype=object)
    eo[forest] = "forest"
    eo[open_] = "open"
    return eo


def classification_performance(df):
    """
    Agreement between EO class and literature class on samples that have both.
    Confusion matrix: rows = literature, columns = EO; forest = positive class.
    TN: open/open, FP: literature open but EO forest, FN: literature forest but EO open,
    TP: forest/forest.
    """
    both = df.dropna(subset=["TreeCover_lit", "TreeCover_EO"])
    out = {"N literature": int(df["TreeCover_lit"].notna().sum()),
           "N EO": int(df["TreeCover_EO"].notna().sum()),
           "N evaluated": len(both)}
    if both.empty:
        return out

    y_true, y_pred = both["TreeCover_lit"], both["TreeCover_EO"]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=["open", "forest"]).ravel()
    out.update({
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label="forest", zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label="forest", zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "F1": f1_score(y_true, y_pred, pos_label="forest", zero_division=0),
        "Cohen kappa": cohen_kappa_score(y_true, y_pred),
    })
    return out


# ----------------------------------------------------------------------------
# PTF predictions and scores
# ----------------------------------------------------------------------------
def predict(bd, a, b):
    return a + b * np.log10(bd)


def tree_cover_prediction(df, class_col, ptfs):
    """Apply the open / forest PTF according to the class in `class_col`."""
    pred = pd.Series(np.nan, index=df.index)
    for klass in ("open", "forest"):
        a, b = ptfs[("Tree cover", klass.capitalize())]
        m = df[class_col] == klass
        pred.loc[m] = predict(df.loc[m, BD], a, b)
    return pred


def add_predictions(df, ptfs):
    df["pred_generic"] = predict(df[BD], *ptfs[GENERIC_PTF])
    df["pred_lit"] = tree_cover_prediction(df, "TreeCover_lit", ptfs)
    df["pred_eo"] = tree_cover_prediction(df, "TreeCover_EO", ptfs)


def score(y, pred):
    """R² and RMSE (log10 m/s) on the samples where a prediction exists."""
    ok = pred.notna()
    if ok.sum() < 2:
        return {"R2": np.nan, "RMSE": np.nan}
    return {"R2": r2_score(y[ok], pred[ok]),
            "RMSE": float(np.sqrt(np.mean((y[ok] - pred[ok]) ** 2)))}


def evaluation_sets(df):
    has_lit, has_eo = df["TreeCover_lit"].notna(), df["TreeCover_EO"].notna()
    return {"paired": df[has_lit & has_eo],
            "eo_only": df[~has_lit & has_eo],
            "all_eo": df[has_eo]}


def ptf_performance(df, product):
    """One table row per evaluation set for the current EO product."""
    rows = []
    for set_name, sub in evaluation_sets(df).items():
        nan = {"R2": np.nan, "RMSE": np.nan}
        s = {k: score(sub[Y], sub["pred_" + k]) if sub["pred_" + k].notna().all() else nan
             for k in ("generic", "lit", "eo")}
        gain = lambda k: 100 * (s["generic"]["RMSE"] - s[k]["RMSE"]) / s["generic"]["RMSE"]
        rows.append({
            "EO product": product, "Evaluation set": set_name,
            "samples (sites)": f"{len(sub)} ({sub[SITE].nunique()})",
            "RMSE generic": s["generic"]["RMSE"],
            "RMSE literature": s["lit"]["RMSE"], "RMSE EO": s["eo"]["RMSE"],
            "R² generic": s["generic"]["R2"],
            "R² literature": s["lit"]["R2"], "R² EO": s["eo"]["R2"],
            "Gain literature vs generic (%)": gain("lit"),
            "Gain EO vs generic (%)": gain("eo"),
        })
    return rows


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def make_figure(paired, all_eo, product, name="6_TreeCover_PTF_EO_eval"):
    """
    Predicted vs observed log10 Ks.
      a) tree-cover PTFs, literature class   (paired samples)
      b) tree-cover PTFs, EO class           (all samples with an EO class)
      c) generic PTF                         (paired samples)
      d) generic PTF                         (all samples with an EO class)
    """
    panels = [("Literature class", paired, "pred_lit", "TreeCover_lit"),
              ("EO class", all_eo, "pred_eo", "TreeCover_EO"),
              ("Generic PTF", paired, "pred_generic", None),
              ("Generic PTF", all_eo, "pred_generic", None)]
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(5, 5))
    fig.supxlabel("Observed log$_{10}$ Ks (m/s)", fontsize=8)
    fig.supylabel("Predicted log$_{10}$ Ks (m/s)", fontsize=8)

    for ax, letter, (title, data, pred_col, class_col) in zip(axes.ravel(), "abcd", panels):
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="0.92", linewidth=0.5)
        if class_col is None:
            groups = [("Generic", pd.Series(True, index=data.index))]
        else:
            groups = [(k.capitalize(), data[class_col] == k) for k in ("open", "forest")]
        for klass, m in groups:
            ax.scatter(data.loc[m, Y], data.loc[m, pred_col], s=SIZE, alpha=ALPHA,
                       color=COLORS[klass], marker=MARKERS[klass], linewidths=0, zorder=3)
        ax.plot(LIMS, LIMS, color="k", lw=0.8, alpha=0.6, zorder=2)   # 1:1 line
        sc = score(data[Y], data[pred_col])
        ax.text(0.03, 0.97,
                f"$R^2$ = {sc['R2']:.2f}\nRMSE = {sc['RMSE']:.2f}\nn = {len(data)}",
                transform=ax.transAxes, va="top")
        ax.set(xlim=LIMS, ylim=LIMS, aspect="equal")
        ax.set_title(f"{letter}) {title}", loc="left", fontweight="bold")

    handles = [Line2D([], [], color=COLORS[k], marker=MARKERS[k], ls="", markersize=4,
                      label=k) for k in ("Open", "Forest", "Generic")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
def run():
    FIG_DIR.mkdir(exist_ok=True)
    ptfs = load_ptfs()
    df = load_data()
    print(f"Samples used (BD < {BD_MAX} g/cm3, Ks methods {KS_METHODS}): {len(df)} "
          f"from {df[SITE].nunique()} sites; with literature tree cover: "
          f"{df['TreeCover_lit'].notna().sum()}\n")

    class_rows, ptf_rows, figure_done = [], [], False
    for source, threshold in EO_PRODUCTS:
        product = source if threshold is None else f"{source} ≥ {threshold}"
        try:
            df["TreeCover_EO"] = classify_eo(df, source, threshold)
        except KeyError as e:
            print(f"Skipping {product}: column {e} not found in {INPUT_FILE}")
            continue
        add_predictions(df, ptfs)

        class_rows.append({"EO product": product, **classification_performance(df)})
        ptf_rows += ptf_performance(df, product)

        if (source, threshold) == (EO_SOURCE, EO_THRESHOLD):
            sets = evaluation_sets(df)
            make_figure(sets["paired"], sets["all_eo"], product)
            figure_done = True
    if not figure_done:
        print(f"Figure not made: ({EO_SOURCE}, {EO_THRESHOLD}) is not in EO_PRODUCTS "
              f"or its columns are missing.")

    classification = pd.DataFrame(class_rows).round(3)
    performance = pd.DataFrame(ptf_rows).round(3)
    classification.to_csv("TableS_EO_classification.csv", index=False, encoding="utf-8-sig")
    performance.to_csv("TableS_EO_ptf_performance.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("Agreement between EO and literature tree cover\n")
    print(classification.to_string(index=False))
    print("\nPTF performance (RMSE in log10 m/s; gain > 0: better than the generic PTF)\n")
    print(performance.to_string(index=False))
    return classification, performance


if __name__ == "__main__":
    run()