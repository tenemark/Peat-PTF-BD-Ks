# KS relations.csv

A compilation of published pedotransfer functions (PTFs) that predict saturated hydraulic
conductivity (Ks) from bulk density (BD), plus metadata about each relation and its reported fit
statistics. Each row is one published equation.

Columns are filled in one of two ways, shown in the **Filled by** column below:

- **Manual**: entered by hand from the source paper.
- **Script**: computed by `00_prepare_lit_PTF.py'. These
  columns should not be edited by hand; fix the manual input columns and re-run the scripts.

## Standard form

All standardized equations are written for **log10 of Ks in m/s**:

| Quantity | Standard unit |
|---|---|
| Ks | m/s (as `Log10 Ks [m/s]`) |
| BD | g/cm³ |
| depth | m |


## Columns

### Identification and source

| Column | Description | Filled by |
|---|---|---|
| Source | Reference of the paper or report the equation comes from. | Manual |
| Shortname | Short label for the source (for example author and year) used to refer to the relation. | Manual |

### Domain of validity

| Column | Description | Filled by |
|---|---|---|
| Range of BD | BD range (g/cm³) of the data the PTF was fitted on, i.e. where it is valid to apply. | Manual |
| Range source | Where the BD range comes from (for example stated in the paper, read from a figure or table, or estimated). | Manual |

### Equation as published

| Column | Description | Filled by |
|---|---|---|
| PTF as reported | The equation exactly as written in the source, including the units given there (for example `Ks [cm/d] = 0.0036*BD [g/cm3]^-2.83`). This is the input for the equation scripts. | Manual |
| Relation | Classification of the relation or its functional form either log-log, log-linear or other | Manual |
| Notes | Free-text remarks, such as typos corrected in the equation, unit doubts, or conditions on its use. | Manual |

### Reported fit statistics (inputs for script)

| Column | Description | Filled by |
|---|---|---|
| Reported statistic | The fit statistic as the paper gives it, such as `R2 = 0.53`, `r = -0.64` or `R2 = 0.52, p = 0.0079`. | Manual |
| Number of samples (n) | Number of samples the PTF was fitted on. Blank if not reported. | Manual |
| n source | Where number of samples comes from (for example reported in the paper, or taken from another source). | Manual |
| Number of parameters (k) | Number of predictors in the model, **not counting the intercept** (BD only = 1). Used for adjusted R² and for the p-value calculations. | Manual |

### Study and sample context

| Column | Description | Filled by |
|---|---|---|
| Method | How Ks was measured or derived in the study (for example laboratory or field method). | Manual |
| Disturbance | Whether the samples or site were disturbed, for example pristine or drained peat. | Manual |
| Peat type | Type of peat the PTF was developed for (for example sphagnum or sedge). | Manual |
| Wetland | Wetland setting of the study site (for example bog or fen) | Manual |
| Reported application case | The application the authors say the PTF is intended for. | Manual |
| Context | Application case harmonized into 12 categorize based on peatland type, disturbance, tree cover, climate zone or peat substrate | Manual |
| Study scale | Scale of the study (for example either local, regional or metastudy). | Manual |
| Geographic extent | Region or country covered by the data. | Manual |

### Standardized equation

Input: `PTF as reported`.

| Column | Description | Filled by |
|---|---|---|
| PTF in standard units | The equation rewritten as `Log10 Ks [m/s] = ...` with BD in g/cm³ and depth in m, for example `Log10 Ks [m/s] = -2.83*log10(BD) - 9.3802112`. Linear-Ks equations are log-transformed, `Ln` equations are divided by ln(10), and unit conversions are folded into the intercept. | Script |
| PTF for python | The right-hand side of the standardized equation as a string for `eval()`, using `np.log10`, `BD` and `depth`. Conditional equations become `np.where(...)` and return NaN where no branch applies. | Script |

Usage:

```python
import numpy as np
BD = np.array([0.9, 1.2, 1.5])   # g/cm3
depth = 0.5                      # m, only needed by equations that use it
log10_ks = np.array(eval(row["PTF for python"]), dtype=float)   # log10 Ks [m/s]
```

### Standardized statistics

Inputs: `Reported statistic`, `Number of samples (n)`, `Number of parameters (k)`.

| Column | Description | Filled by |
|---|---|---|
| R2 (standardized) | R² from the reported R², from r (R² = r²), or, if only an exact p-value is given, back-calculated from p, n and k. Empty if none of these is possible. | Script |
| R2 source | How the R² was obtained: `reported`, `from r` or `from p, n, k`. Filter on this to exclude derived values. | Script |
| adjusted R2 | 1 − (1 − R²)(n − 1)/(n − k − 1). Allows comparison across models with different n and k. Needs n and k. | Script |
| p reported | The p-value as reported (the number only). | Script |
| p censored | `True` if the reported p was an inequality such as `p<0.001`, so the value is only a bound. | Script |
| p (from R2, n, k) | p-value of the overall F-test recomputed from R², n and k. It gives one consistent p across rows and can reveal inconsistencies with the reported p. | Script |
| R2 basis (inferred) | Scale on which R² was probably computed, inferred from the form of the reported PTF: `log(Ks)`, `Ks (linear)` or `ambiguous`. | Script |
| R2 basis confidence | `high` or `low` confidence in the inferred basis. | Script |
| R2 basis note | Short explanation of why the basis was inferred, and what to check when it is ambiguous. | Script |

## Assumptions and caveats

- **Bare `Log`:** an equation written as `Log Ks` without a base is read as log10. Set
  `BARE_LOG_IS_BASE10 = False` in script to read it as natural log, or rewrite the
  entry as `Log10` or `Ln` in `PTF as reported`.
- **BD in `mg/cm3`:** converted literally (BD × 1000). If the unit label is a mistake in the source,
  correct it in `PTF as reported` before running the script.
- **Linear Ks equations:** `Ks = a + b*BD` is log-transformed to `log10(a + b*BD)`, which is
  undefined where the expression is negative (the result is NaN there).
- **Conditional equations:** conditions such as `(BD < 0.2)` are kept and their thresholds are
  converted to g/cm³.
- **Statistics:** k excludes the intercept, n is the number of samples, and the model is assumed to
  be ordinary least squares. A reported p is taken to be the p of the overall F-test. A censored p
  (`p<0.001`) only bounds R², so R² is not back-calculated from it.
- **R² is only comparable within the same basis.** R² from a regression of log Ks and R² from a
  regression of Ks itself must not be compared. R² does not depend on the unit of Ks or BD or on
  the log base. The inferred basis is a guess from the form of the equation. Pure power laws
  (`Ks = a*BD^b`) are flagged `ambiguous` because they can be fitted either way, so check the
  paper's methods for those rows.
- **Different data, different R².** An R² only describes the dataset the authors used. To compare
  PTFs directly, evaluate the `PTF for python` column on a common set of BD values and compare the
  predictions.
