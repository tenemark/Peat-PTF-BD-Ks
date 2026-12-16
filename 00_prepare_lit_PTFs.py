"""
How PTF standardization work
------------
Standard form of every output equation:
    Log10 Ks [m/s] = f(BD, depth)      with  BD in g/cm3  and  depth in m
Units are not written on the right-hand side of the output equation.

* The left-hand side tells us the transform of Ks (none / log10 / ln) and its unit.
  Linear Ks is multiplied by the unit factor and then log10 is taken (power laws
  c*BD**p become log10(c) + p*log10(BD)); ln(Ks) equations are divided by ln(10);
  log10(Ks) equations get log10(factor) added.
* Every `BD [unit]` / `depth [unit]` in the right-hand side is replaced by the
  equivalent expression in standard units, e.g. BD [kg/m3] -> (BD*1000).
* The result is expanded and simplified with sympy so constants are folded together.

The "PTF for python" column holds the right-hand side only, written with `np.log10`,
`BD` and `depth`, so it can be evaluated like this (BD/depth may be scalars or arrays):

    import numpy as np
    BD = np.array([0.9, 1.2, 1.5]); depth = 0.5
    log10_ks = np.array(eval(row["PTF for python"]), dtype=float)   # log10 Ks [m/s]

Equations with conditions become np.where(...) and give NaN where no branch applies.


How making reported PTF fit statistics comparable works
------------
Reported statistics come in different forms (R2, r, only a p-value, ...) and the models have
different numbers of samples (n) and parameters (k, excluding the intercept). This module
converts everything to a common set of columns:

    R2 (standardized)    coefficient of determination
    R2 source            'reported' | 'from r' | 'from p, n, k' | NaN if it cannot be obtained
    adjusted R2          1 - (1 - R2) * (n - 1) / (n - k - 1)          needs n and k
    p reported           p-value as reported (NaN if none); 'p censored' marks '<' values
    p (from R2, n, k)    p-value of the overall F-test recomputed from R2, n, k
                         -> one consistent p for all rows, and a check on the reported p

Assumptions
-----------
* k = number of predictors (BD = 1), n = number of samples, ordinary least squares.
* r is converted with R2 = r**2 (valid for a one-predictor model; for k > 1 only R2 is meaningful).
* A p-value is taken to be the p of the overall F-test (for k = 1 this equals the slope's t-test).
* A censored p ("p<0.001") only bounds R2, so R2 is not back-calculated from it.
* The R2 is whatever the authors computed. If it was computed on log(Ks) in one paper and on Ks
  in another, they are NOT comparable. `infer_r2_basis` guesses the scale from the form of the
  reported PTF (see below) but it is only an inference, so check the sources where it is flagged.

R2 basis inference
------------------
R2 does not change with the unit of Ks or BD, or with the base of the logarithm; it only depends
on the *scale of the response* the regression was fitted on. From the reported PTF:
    Log / Log10 / Ln Ks = ...        -> "log(Ks)"        (confidence high)
    Ks = a + b*BD (additive, linear) -> "Ks (linear)"    (confidence high)
    Ks = a*BD^b (pure power law)     -> "ambiguous"      (confidence low): fitted by log-log
                                         regression (R2 on log Ks) or nonlinear least squares
                                         (R2 on Ks), and the form alone cannot tell which.

"""

import math
import re
import warnings

import pandas as pd
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations
from sympy.printing.str import StrPrinter
from scipy import stats


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
STD_KS_UNIT = "m/s"
STD_BD_UNIT = "g/cm3"
STD_DEPTH_UNIT = "m"

# "Log Ks" without a base is ambiguous. In soil physics it almost always means
# log10. Set to False to treat bare "Log" as the natural logarithm.
BARE_LOG_IS_BASE10 = True

# ----------------------------------------------------------------------------
# Unit tables
# ----------------------------------------------------------------------------
_LEN_CM = {"mm": 0.1, "cm": 1.0, "dm": 10.0, "m": 100.0, "km": 1e5}
_TIME_D = {"s": 1 / 86400, "sec": 1 / 86400, "min": 1 / 1440,
           "h": 1 / 24, "hr": 1 / 24, "d": 1.0, "day": 1.0}
_MASS_G = {"mg": 1e-3, "g": 1.0, "kg": 1e3, "Mg": 1e6, "t": 1e6}   # case-sensitive!
_VOL_CM3 = {"mm3": 1e-3, "cm3": 1.0, "dm3": 1e3, "l": 1e3, "m3": 1e6}

# ----------------------------------------------------------------------------
# Stat compilers
# ----------------------------------------------------------------------------
_R2 = re.compile(r"(?<![A-Za-z])[rR]\s*[2²]\s*=\s*(\d*\.?\d+)")
_R = re.compile(r"(?<![A-Za-z])[rR]\s*=\s*(-?\d*\.?\d+)")
_P = re.compile(r"(?<![A-Za-z])[pP]\s*([<=>])\s*(\d*\.?\d+)")


def _clean_unit(unit: str) -> str:
    unit = unit.replace("³", "3").replace("·", "")
    return re.sub(r"[\s^]", "", unit)


def _split_unit(unit: str) -> tuple[str, str]:
    parts = _clean_unit(unit).split("/")
    if len(parts) != 2:
        raise ValueError(f"Cannot parse unit '{unit}'")
    return parts[0], parts[1]


def _lookup(table: dict, key: str, unit: str):
    for k in (key, key.lower()):
        if k in table:
            return table[k]
    raise ValueError(f"Unknown unit '{key}' in '{unit}'")


def ks_factor(unit: str) -> float:
    """Multiply a Ks given in `unit` by this to get cm/d."""
    length, time = _split_unit(unit)
    return _lookup(_LEN_CM, length, unit) / _lookup(_TIME_D, time, unit)


def bd_factor(unit: str) -> float:
    """Multiply a BD given in `unit` by this to get g/cm3."""
    mass, vol = _split_unit(unit)
    return _lookup(_MASS_G, mass, unit) / _lookup(_VOL_CM3, vol, unit)


def depth_factor(unit: str) -> float:
    """Multiply a depth given in `unit` by this to get cm."""
    return _lookup(_LEN_CM, _clean_unit(unit), unit)


_VARIABLES = {"BD": (bd_factor, STD_BD_UNIT), "depth": (depth_factor, STD_DEPTH_UNIT)}


def _to_std_factor(var: str, unit: str) -> float:
    """Factor that converts a value in `unit` into the standard unit for `var`."""
    fn, std = _VARIABLES[var]
    return fn(unit) / fn(std)


# ----------------------------------------------------------------------------
# Regexes
# ----------------------------------------------------------------------------
_STRAY_BRACKET = re.compile(r"\[\s*(?=(?:BD|depth)\b)", re.I)          # "log10([BD [g/cm3])"
_SPLIT_EQS = re.compile(r",\s*(?=(?:log10|log|ln)?\s*\(?\s*Ks?\s*\[)", re.I)
_LHS = re.compile(r"\s*(log10|log|ln)?\s*\(?\s*(Ks|K)\s*\[\s*([^\[\]]+?)\s*\]\s*\)?\s*", re.I)
_VAR = re.compile(r"\b(BD|depth)\b(\s*\*\s*10\s*\^\s*(\d+))?\s*\[\s*([^\[\]]+?)\s*\]", re.I)
_COND = re.compile(r"\(\s*(BD|depth)\s*\[\s*([^\[\]]+?)\s*\]\s*(<=|>=|<|>)\s*([-+\d.eE]+)\s*\)", re.I)

_LOG10 = sp.Function("log10")
_LN = sp.Function("ln")
_LOCALS = {
    "BD": sp.Symbol("BD"),
    "depth": sp.Symbol("depth"),
    "log10": _LOG10,
    "ln": _LN,
    "log": _LOG10 if BARE_LOG_IS_BASE10 else _LN,
}


class _Printer(StrPrinter):
    def _print_Float(self, e):
        return f"{float(e):.8g}"


def _canonical(name: str) -> str:
    return "BD" if name.lower() == "bd" else "depth"


# ----------------------------------------------------------------------------
# Core conversion
# ----------------------------------------------------------------------------
def _fold_log_constants(expr: sp.Expr) -> sp.Expr:
    """log10(c*x) -> log10(x) + log10(c), so constants merge with the intercept."""
    for func, log_fn in ((_LOG10, math.log10), (_LN, math.log)):
        def rewrite(arg, func=func, log_fn=log_fn):
            coeff, rest = arg.as_coeff_Mul()
            if coeff.is_positive and coeff != 1 and rest != 1:
                return func(rest) + sp.Float(log_fn(float(coeff)))
            return func(arg)
        expr = expr.replace(func, rewrite)
    return sp.expand(expr)


def _log10_of(expr: sp.Expr) -> sp.Expr:
    """log10 of a linear-Ks expression; power laws are split into a sum."""
    coeff, rest = expr.as_coeff_Mul()
    powers = rest.as_powers_dict()
    if coeff.is_positive and all(
        b.is_Symbol and e.is_number for b, e in powers.items()
    ):
        out = sp.Float(math.log10(float(coeff)))
        for base, exponent in powers.items():
            if base != 1:
                out += exponent * _LOG10(base)
        return out
    return _LOG10(expr)


def _sub_variable(m: re.Match) -> str:
    """Rewrite 'BD [kg/m3]' as an expression in standard BD."""
    name = _canonical(m.group(1))
    unit = m.group(4)
    f = _to_std_factor(name, unit)
    suffix = ""
    if m.group(2):
        # e.g. 'BD*10^6 [g/m3]': the *product* carries the unit, so BD's own
        # unit is the stated one divided by 10^6.
        exp = int(m.group(3))
        f *= 10 ** exp
        suffix = f"*10**{exp}"
    scale = float(f"{1 / f:.12g}")            # BD_reported = BD_standard * scale
    core = name if scale == 1 else f"({name}*{scale:.12g})"
    return f"({core}{suffix})" if suffix else core


def _convert_single(eq: str) -> tuple[str, list[str]]:
    """Return (right-hand side of Log10 Ks [m/s] equation, list of conditions)."""
    lhs, rhs = eq.split("=", 1)
    m = _LHS.fullmatch(lhs)
    if not m:
        raise ValueError(f"Cannot parse left-hand side '{lhs.strip()}'")
    transform, ks_unit = (m.group(1) or "").lower(), m.group(3)

    # Conditions such as "(BD [g/cm3] < 0.2)": convert the threshold, set aside.
    conditions: list[str] = []

    def _cond(c: re.Match) -> str:
        name = _canonical(c.group(1))
        f = _to_std_factor(name, c.group(2))
        conditions.append(f"{name} {c.group(3)} {float(c.group(4)) * f:.8g}")
        return ""

    rhs = _COND.sub(_cond, rhs)
    rhs = _VAR.sub(_sub_variable, rhs).replace("^", "**")
    if "[" in rhs or "]" in rhs:
        raise ValueError(f"Unrecognised bracketed unit in '{rhs.strip()}'")

    expr = parse_expr(rhs.strip(), local_dict=_LOCALS, transformations=standard_transformations)

    factor = ks_factor(ks_unit) / ks_factor(STD_KS_UNIT)   # reported Ks -> m/s
    if transform == "":
        expr = _log10_of(sp.expand(expr * factor))
    elif transform == "ln" or (transform == "log" and not BARE_LOG_IS_BASE10):
        ln10 = math.log(10)
        expr = expr.replace(_LN, lambda a: sp.Float(ln10) * _LOG10(a))
        expr = (expr + math.log(factor)) / ln10
    else:
        expr = expr + math.log10(factor)

    expr = _fold_log_constants(sp.expand(expr))
    return _Printer().doprint(expr), conditions


def _parse_pieces(equation: str) -> list[tuple[str, list[str]]]:
    s = str(equation).replace("–", "-").replace("—", "-").replace("−", "-")
    s = _STRAY_BRACKET.sub("", s)
    return [_convert_single(part) for part in _SPLIT_EQS.split(s)]


def _format_standard(pieces) -> str:
    lhs = f"Log10 Ks [{STD_KS_UNIT}]"
    out = []
    for rhs, conds in pieces:
        out.append(f"{lhs} = {rhs}" + (f" ({', '.join(conds)})" if conds else ""))
    return ", ".join(out)


def _format_python(pieces) -> str:
    """Expression for eval(): uses np, BD and depth (scalars or numpy arrays)."""
    def to_np(rhs: str) -> str:
        return re.sub(r"\blog10\(", "np.log10(", rhs)

    if len(pieces) == 1 and not pieces[0][1]:
        return to_np(pieces[0][0])
    result = "np.nan"                      # value where no branch applies
    for rhs, conds in reversed(pieces):    # build np.where(c1, e1, np.where(c2, e2, nan))
        if conds:
            cond = " & ".join(f"({c})" for c in conds)
            result = f"np.where({cond}, {to_np(rhs)}, {result})"
        else:
            result = f"({to_np(rhs)})"
    return result


def convert_ptf(equation: str) -> str:
    """Convert one reported PTF string (possibly several comma-separated equations)."""
    return _format_standard(_parse_pieces(equation))


def convert_ptf_python(equation: str) -> str:
    """Right-hand side of the standardized equation as a string for eval()."""
    return _format_python(_parse_pieces(equation))


# ----------------------------------------------------------------------------
# DataFrame helper
# ----------------------------------------------------------------------------
def add_standard_ptf(df: pd.DataFrame,
                     source: str = "PTF as reported",
                     target: str = "PTF in standard units",
                     python_target: str = "PTF for python") -> pd.DataFrame:
    """Return a copy of df with two new columns:
        `target`         the standardized equation as readable text
        `python_target`  the right-hand side as an eval()-able string (needs np, BD, depth)
    Rows that cannot be parsed get NA in both and trigger a warning."""
    def _safe(eq):
        if pd.isna(eq):
            return pd.NA, pd.NA
        try:
            pieces = _parse_pieces(eq)
            return _format_standard(pieces), _format_python(pieces)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not convert '{eq}': {exc}")
            return pd.NA, pd.NA

    out = df.copy()
    results = out[source].map(_safe)
    out[target] = results.map(lambda r: r[0])
    out[python_target] = results.map(lambda r: r[1])
    return out


def format_ptf_table(df, filename="PTF_table.txt"):

    df_out = df.copy()

    def format_equation(eq):
        if pd.isna(eq):
            return eq

        eq = str(eq)

        # Remove quotation marks
        eq = eq.strip('"').strip("'")

        # Replace Log10 with log₁₀
        eq = eq.replace("Log10 Ks [m/s]", "log₁₀(Ks)")
        eq = eq.replace("log10", "log₁₀")
        # Replace **2 with ^(2), etc.
        eq = re.sub(r'\*\*(\d+)', r'^(\1)', eq)

        # Round all numerical values to two decimal places
        def round_number(match):
            return f"{float(match.group()):.2f}"

        eq = re.sub(r'-?\d+\.\d+', round_number, eq)

        return eq

    # Format equation column
    df_out["PTF in standard units"] = (
        df_out["PTF in standard units"].apply(format_equation)
    )

    # Save as tab-delimited text
    df_out.to_csv(
        filename,
        sep="\t",
        index=None,
        encoding="utf-8"
    )

    print(f"Table saved as {filename}")

# ----------------------------------------------------------------------------
# Stats helpers
# ----------------------------------------------------------------------------
def parse_statistic(text) -> dict:
    """Pull r2 / r / p out of a free-text statistic string."""
    out = {"r2": np.nan, "r": np.nan, "p": np.nan, "p_censored": False}
    if pd.isna(text):
        return out
    s = str(text).replace(",", ", ")
    if m := _R2.search(s):
        out["r2"] = float(m.group(1))
    if m := _R.search(s):
        out["r"] = float(m.group(1))
    if m := _P.search(s):
        out["p"] = float(m.group(2))
        out["p_censored"] = m.group(1) != "="
    return out


def r2_from_p(p: float, n: float, k: float) -> float:
    """R2 of an OLS model whose overall F-test has p-value p (n samples, k predictors)."""
    dfd = n - k - 1
    if not (0 < p < 1) or dfd <= 0:
        return np.nan
    f = stats.f.isf(p, k, dfd)
    return f * k / (f * k + dfd)


def p_from_r2(r2: float, n: float, k: float) -> float:
    dfd = n - k - 1
    if not (0 <= r2 < 1) or dfd <= 0:
        return np.nan
    f = (r2 / k) / ((1 - r2) / dfd)
    return float(stats.f.sf(f, k, dfd))


def adjusted_r2(r2: float, n: float, k: float) -> float:
    if n - k - 1 <= 0:
        return np.nan
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)


_POWER_IN_BD = re.compile(r"BD\s*(\[[^\]]*\])?\s*(\^|\*\*)")


def infer_r2_basis(ptf) -> tuple:
    """Return (basis, confidence, note) for the response scale R2 most likely refers to."""
    if pd.isna(ptf) or "=" not in str(ptf):
        return (np.nan, np.nan, np.nan)
    lhs, rhs = str(ptf).split("=", 1)
    if re.search(r"\b(log10|log|ln)\b", lhs, re.I):
        return ("log(Ks)", "high", "equation is written for log or ln of Ks")
    if _POWER_IN_BD.search(rhs):
        return ("ambiguous", "low",
                "power law in Ks: R2 is on log(Ks) if fitted by log-log regression, "
                "on Ks if fitted by nonlinear least squares; check the paper")
    return ("Ks (linear)", "high", "Ks is a linear function of BD")


def add_standard_stats(df: pd.DataFrame,
                       stat_col: str = "Reported statistic",
                       n_col: str = "Number of samples (n)",
                       k_col: str = "Number of parameters (k)",
                       ptf_col: str | None = "PTF as reported") -> pd.DataFrame:
    """Adds the standardized statistic columns. If `ptf_col` exists in df, also adds
    'R2 basis (inferred)', 'R2 basis confidence' and 'R2 basis note'."""
    out = df.copy()
    n = pd.to_numeric(out[n_col], errors="coerce")      # blanks / '?' -> NaN
    k = pd.to_numeric(out[k_col], errors="coerce")

    rows = []
    for text, n_i, k_i in zip(out[stat_col], n, k):
        s = parse_statistic(text)
        r2, source = np.nan, np.nan
        if not np.isnan(s["r2"]):
            r2, source = s["r2"], "reported"
        elif not np.isnan(s["r"]):
            r2, source = s["r"] ** 2, "from r"
        elif not np.isnan(s["p"]) and not s["p_censored"] and not (np.isnan(n_i) or np.isnan(k_i)):
            r2, source = r2_from_p(s["p"], n_i, k_i), "from p, n, k"
            if np.isnan(r2):
                source = np.nan
        have_nk = not (np.isnan(n_i) or np.isnan(k_i))
        rows.append({
            "R2 (standardized)": r2,
            "R2 source": source,
            "adjusted R2": adjusted_r2(r2, n_i, k_i) if have_nk and not np.isnan(r2) else np.nan,
            "p reported": s["p"],
            "p censored": s["p_censored"] if not np.isnan(s["p"]) else pd.NA,
            "p (from R2, n, k)": p_from_r2(r2, n_i, k_i) if have_nk and not np.isnan(r2) else np.nan,
        })
    out = pd.concat([out, pd.DataFrame(rows, index=out.index)], axis=1)
    if ptf_col is not None and ptf_col in out.columns:
        basis = out[ptf_col].map(infer_r2_basis)
        out["R2 basis (inferred)"] = basis.map(lambda t: t[0])
        out["R2 basis confidence"] = basis.map(lambda t: t[1])
        out["R2 basis note"] = basis.map(lambda t: t[2])
    return out


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    df = pd.read_excel('./input/peat_ptfs.xlsx')
    result = add_standard_ptf(df)
    result = add_standard_stats(result).round(4)
    result.to_csv('./output/lit_peat_bd_ks_ptfs.csv', sep=';')
    
    # create table 1 for pasting into manuscript
    table1 = result[['Shortname', 'Source', 'Range of BD', 'Context', 'PTF in standard units', 'Reported statistic']]
    format_ptf_table(table1, filename='./output/table1.txt')

# %% TESTER
"""
Tests for the standardzation fo the PTFS

Strategy: every reported equation is paired with an independent, hand-written
reference function that returns log10(Ks [m/s]) for BD in g/cm3 and depth in m.
The unit conversions in the reference are written out by hand (NOT via the
module's unit tables), so the test does not simply mirror the implementation.
The standardized string is then evaluated numerically and compared with the
reference at several BD values.
"""
import pytest


LN10 = math.log(10)
log10 = math.log10

# Hand-derived offsets: log10(Ks[m/s]) = log10(Ks[old unit]) + OFFSET
CM_S = log10(1 / 100)                  # 1 cm/s  = 0.01 m/s
CM_H = log10(1 / 100 / 3600)           # 1 cm/h  = 1/360000 m/s
CM_D = log10(1 / 100 / 86400)          # 1 cm/d  = 1/8.64e6 m/s
CM_MIN = log10(1 / 100 / 60)           # 1 cm/min = 1/6000 m/s

BD_GRID = [0.1, 0.15, 0.5, 0.9, 1.3, 1.6]   # g/cm3
BD_SMALL = [0.05, 0.1, 0.15]                # for linear equations that go negative
DEPTH = 0.5                                 # m (used only by equations with depth)

# (reported equation, reference log10 Ks[m/s] as f(BD, depth), BD values to test)
CASES = [
    ("Log Ks [cm/s] = -29.45 *BD [g/cm3] - 0.14",
     lambda bd, d: -29.45 * bd - 0.14 + CM_S, BD_GRID),
    ("Log Ks [cm/s] = -1.589-16.068*BD [g/cm3]",
     lambda bd, d: -1.589 - 16.068 * bd + CM_S, BD_GRID),
    ("Ks [cm/d] = 0.0036*BD  [g/cm3] ^-2.83",
     lambda bd, d: log10(0.0036 * bd ** -2.83) + CM_D, BD_GRID),
    ("Ks [cm/d] = 0.00266*BD  [g/cm3] ^-3.626",
     lambda bd, d: log10(0.00266 * bd ** -3.626) + CM_D, BD_GRID),
    ("Log Ks [m/s] =-9.325-5.104 * log(BD*10^6 [g/m3])",
     lambda bd, d: -9.325 - 5.104 * log10(bd * 1e6), BD_GRID),
    ("Ln(K [m/s]) = -21.1*BD  [g/cm3] -7.68",
     lambda bd, d: (-21.1 * bd - 7.68) / LN10, BD_GRID),
    ("Ln(K [m/s]) = -4.63*BD  [g/cm3] -8.28",
     lambda bd, d: (-4.63 * bd - 8.28) / LN10, BD_GRID),
    ("Log10 Ks [cm/h] =  -2.42*log10(BD [g/cm3])-2.12",
     lambda bd, d: -2.42 * log10(bd) - 2.12 + CM_H, BD_GRID),
    ("Log10 Ks [cm/h] = -26.45*BD [g/cm3] +3.53",
     lambda bd, d: -26.45 * bd + 3.53 + CM_H, BD_GRID),
    ("Log10 Ks [cm/h]  = 1.935 - 15.802 * BD [g/cm3] + 19.552*BD [g/cm3]**2",
     lambda bd, d: 1.935 - 15.802 * bd + 19.552 * bd ** 2 + CM_H, BD_GRID),
    ("Log10 Ks [cm/h] =  1.561–9.432 * BD [g/cm3]",            # en-dash
     lambda bd, d: 1.561 - 9.432 * bd + CM_H, BD_GRID),
    ("Log10 Ks [cm/h] = 3.362–55.113 * BD [g/cm3] + 172.728 * BD [g/cm3]^2",
     lambda bd, d: 3.362 - 55.113 * bd + 172.728 * bd ** 2 + CM_H, BD_GRID),
    ("Log10 Ks [cm/h] = 3.538–26.542 * BD [g/cm3]",
     lambda bd, d: 3.538 - 26.542 * bd + CM_H, BD_GRID),
    # BD reported in mg/cm3 is converted literally: BD_reported = 1000 * BD[g/cm3]
    ("Log Ks [m/s] = (-3.608 - 3.824) +(- 10.319 +10.808)* BD [mg/cm3]",
     lambda bd, d: (-3.608 - 3.824) + (-10.319 + 10.808) * (1000 * bd), BD_GRID),
    ("Log Ks [m/s] = (-3.608 - 3.130) +(-10.319+8.772)*BD [mg/cm3]",
     lambda bd, d: (-3.608 - 3.130) + (-10.319 + 8.772) * (1000 * bd), BD_GRID),
    ("Log Ks [m/s] = -3.608 - 10.319 * BD [mg/cm3]",
     lambda bd, d: -3.608 - 10.319 * (1000 * bd), BD_GRID),
    ("Log Ks [m/s] = (-3.608 + 0.786) +(-10.319 -10.683)* BD [mg/cm3]",
     lambda bd, d: (-3.608 + 0.786) + (-10.319 - 10.683) * (1000 * bd), BD_GRID),
    ("Log10 Ks [m/s] = -7.21- 1.087 *log10(depth [m]) - 2.252 *log10([BD [g/cm3])",  # stray '['
     lambda bd, d: -7.21 - 1.087 * log10(d) - 2.252 * log10(bd), BD_GRID),
    ("Ks [m/s] = 3e-7 * BD [g/cm3]^(-2.855)",
     lambda bd, d: log10(3e-7 * bd ** -2.855), BD_GRID),
    ("Log Ks [cm/s] = -2.026 – 15.224*BD [g/cm3]",
     lambda bd, d: -2.026 - 15.224 * bd + CM_S, BD_GRID),
    ("Log Ks [cm/s] = -2.232 – 8.690*BD [g/cm3]",
     lambda bd, d: -2.232 - 8.690 * bd + CM_S, BD_GRID),
    ("Log10 Ks [m/s] = -9.410 – 4.030*log10(BD [g/cm3])",
     lambda bd, d: -9.410 - 4.030 * log10(bd), BD_GRID),
    ("Log10 Ks [m/s] = -6.98 – 2.220*log10(BD [g/cm3])",
     lambda bd, d: -6.98 - 2.220 * log10(bd), BD_GRID),
    ("Log10 Ks [m/s] = -6.430- 2.511*log10(BD [g/cm3])",
     lambda bd, d: -6.430 - 2.511 * log10(bd), BD_GRID),
    ("Log10 Ks [m/s] = -6.503- 2.868*log10(BD [g/cm3])",
     lambda bd, d: -6.503 - 2.868 * log10(bd), BD_GRID),
    # Linear Ks: only defined while the expression is positive (BD < ~0.16)
    ("Ks [cm/s] = -0.0201*BD [g/cm3] +0.0033",
     lambda bd, d: log10(-0.0201 * bd + 0.0033) + CM_S, BD_SMALL),
    ("Ks [cm/s] = -0.0146*BD [g/cm3] +0.0024",
     lambda bd, d: log10(-0.0146 * bd + 0.0024) + CM_S, BD_SMALL),
    ("Log Ks [cm/h] = 3.567-27.176*BD [Mg/m3]",                 # Mg/m3 == g/cm3
     lambda bd, d: 3.567 - 27.176 * bd + CM_H, BD_GRID),
    ("Log Ks [cm/min] = 2.14 - 0.043*BD [kg/m3]",               # BD_reported = 1000*BD
     lambda bd, d: 2.14 - 0.043 * (1000 * bd) + CM_MIN, BD_GRID),
]


def evaluate(standardized: str, bd: float, depth: float = DEPTH) -> float:
    """Evaluate the right-hand side of a standardized 'Log10 Ks [m/s] = ...' equation."""
    rhs = standardized.split("=", 1)[1]
    rhs = re.sub(r"\(\s*BD\s*[<>]=?\s*[-\d.eE]+\s*\)\s*$", "", rhs)   # drop trailing condition
    return eval(rhs, {"__builtins__": {}}, {"BD": bd, "depth": depth, "log10": math.log10})


# ---------------------------------------------------------------------------
# 1. Numerical correctness for every example
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reported, reference, bd_values", CASES,
                         ids=[c[0][:60] for c in CASES])
def test_standardized_matches_reference(reported, reference, bd_values):
    out = convert_ptf(reported)
    for bd in bd_values:
        assert evaluate(out, bd) == pytest.approx(reference(bd, DEPTH), rel=1e-6, abs=1e-6), \
            f"{reported!r} -> {out!r} disagrees at BD={bd}"


# ---------------------------------------------------------------------------
# 2. Format of the output
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reported", [c[0] for c in CASES])
def test_output_format(reported):
    out = convert_ptf(reported)
    lhs, rhs = out.split("=", 1)
    assert lhs.strip() == "Log10 Ks [m/s]"
    assert "[" not in rhs and "]" not in rhs, "units must not appear on the right-hand side"
    assert "^" not in out, "powers should be written with **"


# ---------------------------------------------------------------------------
# 3. Conditional (two-branch) equation
# ---------------------------------------------------------------------------
def test_conditional_equation():
    reported = ("Log10 Ks [cm/h] = 17.01* BD [g/cm3] + 2.19 (BD [g/cm3] < 0.2), "
                "Log10 Ks [cm/h] = -1.21 (BD [g/cm3] < 0.2)")
    out = convert_ptf(reported)
    first, second = out.split(", ")
    assert evaluate(first, 0.1) == pytest.approx(17.01 * 0.1 + 2.19 + CM_H)
    assert evaluate(second, 0.1) == pytest.approx(-1.21 + CM_H)
    assert first.endswith("(BD < 0.2)") and second.endswith("(BD < 0.2)")


def test_condition_threshold_is_converted_with_bd_units():
    out = convert_ptf("Log Ks [m/s] = 1 + 2*BD [kg/m3] (BD [kg/m3] < 200)")
    assert out.endswith("(BD < 0.2)")           # 200 kg/m3 = 0.2 g/cm3


# ---------------------------------------------------------------------------
# 4. Natural-log equations and identity conversions
# ---------------------------------------------------------------------------
def test_ln_equation_coefficients():
    out = convert_ptf("Ln(K [m/s]) = -21.1*BD [g/cm3] -7.68")
    assert evaluate(out, 0.0) == pytest.approx(-7.68 / LN10)
    assert evaluate(out, 1.0) - evaluate(out, 0.0) == pytest.approx(-21.1 / LN10)


def test_already_standard_equation_is_unchanged_numerically():
    out = convert_ptf("Log10 Ks [m/s] = -6.98 - 2.220*log10(BD [g/cm3])")
    for bd in BD_GRID:
        assert evaluate(out, bd) == pytest.approx(-6.98 - 2.220 * log10(bd))


# ---------------------------------------------------------------------------
# 5. DataFrame wrapper
# ---------------------------------------------------------------------------
def test_dataframe_column_added_and_original_untouched():
    df = pd.DataFrame({"PTF as reported": [c[0] for c in CASES]})
    out = add_standard_ptf(df)
    assert "PTF in standard units" in out.columns
    assert list(out["PTF as reported"]) == list(df["PTF as reported"])
    assert "PTF in standard units" not in df.columns          # input not modified
    assert out["PTF in standard units"].notna().all()


def test_unparseable_rows_give_na_and_warning():
    df = pd.DataFrame({"PTF as reported": ["Log Ks [furlong/fortnight] = 1 - BD [g/cm3]",
                                           None,
                                           "Log Ks [m/s] = -1 - BD [g/cm3]"]})
    with pytest.warns(UserWarning):
        out = add_standard_ptf(df)
    res = out["PTF in standard units"]
    assert pd.isna(res[0]) and pd.isna(res[1])
    assert res[2] == "Log10 Ks [m/s] = -BD - 1"


# ---------------------------------------------------------------------------
# 6. "PTF for python" column: usable with eval() on numpy arrays
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402


@pytest.mark.parametrize("reported, reference, bd_values", CASES,
                         ids=[c[0][:60] for c in CASES])
def test_python_column_eval_matches_reference(reported, reference, bd_values):
    row = add_standard_ptf(pd.DataFrame({"PTF as reported": [reported]})).iloc[0]
    BD = np.array(bd_values, dtype=float)       # noqa: N806  (names used by eval)
    depth = DEPTH                               # noqa: F841
    pred = np.array(eval(row["PTF for python"]), dtype=float)
    expected = np.array([reference(b, DEPTH) for b in bd_values])
    np.testing.assert_allclose(pred, expected, rtol=1e-6, atol=1e-6)


def test_python_column_conditional_gives_nan_outside_condition():
    reported = "Log10 Ks [cm/h] = 17.01* BD [g/cm3] + 2.19 (BD [g/cm3] < 0.2)"
    expr = convert_ptf_python(reported)
    BD = np.array([0.1, 0.5])                   # noqa: N806
    pred = np.array(eval(expr), dtype=float)
    assert pred[0] == pytest.approx(17.01 * 0.1 + 2.19 + CM_H)
    assert np.isnan(pred[1])


def test_python_column_works_with_scalar_bd():
    expr = convert_ptf_python("Log Ks [m/s] = -6.98 - 2.220*log10(BD [g/cm3])")
    BD = 1.2                                    # noqa: N806
    assert float(eval(expr)) == pytest.approx(-6.98 - 2.220 * log10(1.2))