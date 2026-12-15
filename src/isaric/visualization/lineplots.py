"""
Line plot visualization for the RAPID methodology.

This module provides functions to generate line plots (Step 6.1 of
the RAPID methodology). Line plots display data that changes
continuously over a specified range or time, illustrating trends.

Backends:
- plotly: Interactive figures for notebook display (default).
- matplotlib: Static figures for report export (PNG, PDF).

Techniques:
- time_series_plot: Line plot for trends over time.
- multi_line_plot: Multiple lines for comparison.
- line_with_ci: Line plot with confidence intervals.
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import plotly.graph_objs as go
import matplotlib.pyplot as plt


def time_series_plot(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "Time Series Plot",
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    color: str = '#2a9d8f',
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a time series line plot.

    Shows the trend of a single metric over time.

    Args:
        data: Input DataFrame.
        x_col: Column for time (x-axis).
        y_col: Column for values (y-axis).
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        color: Line color.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required columns are not found or backend invalid.
    """
    for col in [x_col, y_col]:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    if backend == "plotly":
        return _time_series_plotly(
            data=data,
            x_col=x_col,
            y_col=y_col,
            title=title,
            xaxis_title=xaxis_title or x_col,
            yaxis_title=yaxis_title or y_col,
            color=color,
            height=height,
            width=width
        )
    elif backend == "matplotlib":
        return _time_series_matplotlib(
            data=data,
            x_col=x_col,
            y_col=y_col,
            title=title,
            xaxis_title=xaxis_title or x_col,
            yaxis_title=yaxis_title or y_col,
            color=color,
            height=height,
            width=width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def multi_line_plot(
    data: pd.DataFrame,
    x_col: str,
    y_cols: List[str],
    title: str = "Multi-Line Plot",
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    colors: Optional[List[str]] = None,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a line plot with multiple lines for comparison.

    Plots multiple y columns against the same x column.

    Args:
        data: Input DataFrame.
        x_col: Column for x-axis (shared).
        y_cols: List of columns for y-axis (multiple lines).
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        colors: List of line colors (optional).
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required columns are not found or backend invalid.
    """
    if x_col not in data.columns:
        raise ValueError(f"Column '{x_col}' not found in DataFrame.")

    for col in y_cols:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    if colors is None:
        colors = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261']

    if backend == "plotly":
        return _multi_line_plotly(
            data=data,
            x_col=x_col,
            y_cols=y_cols,
            title=title,
            xaxis_title=xaxis_title or x_col,
            yaxis_title=yaxis_title or 'Value',
            colors=colors,
            height=height,
            width=width
        )
    elif backend == "matplotlib":
        return _multi_line_matplotlib(
            data=data,
            x_col=x_col,
            y_cols=y_cols,
            title=title,
            xaxis_title=xaxis_title or x_col,
            yaxis_title=yaxis_title or 'Value',
            colors=colors,
            height=height,
            width=width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def line_with_ci(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    ci_lower_col: str,
    ci_upper_col: str,
    title: str = "Line Plot with Confidence Intervals",
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    color: str = '#2a9d8f',
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a line plot with confidence intervals.

    Shows the trend of a metric with shaded confidence bands.

    Args:
        data: Input DataFrame.
        x_col: Column for x-axis.
        y_col: Column for values (y-axis).
        ci_lower_col: Column for lower CI bound.
        ci_upper_col: Column for upper CI bound.
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        color: Line color.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required columns are not found or backend invalid.
    """
    for col in [x_col, y_col, ci_lower_col, ci_upper_col]:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    if backend == "plotly":
        return _line_with_ci_plotly(
            data=data,
            x_col=x_col,
            y_col=y_col,
            ci_lower_col=ci_lower_col,
            ci_upper_col=ci_upper_col,
            title=title,
            xaxis_title=xaxis_title or x_col,
            yaxis_title=yaxis_title or y_col,
            color=color,
            height=height,
            width=width
        )
    elif backend == "matplotlib":
        return _line_with_ci_matplotlib(
            data=data,
            x_col=x_col,
            y_col=y_col,
            ci_lower_col=ci_lower_col,
            ci_upper_col=ci_upper_col,
            title=title,
            xaxis_title=xaxis_title or x_col,
            yaxis_title=yaxis_title or y_col,
            color=color,
            height=height,
            width=width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")

def binned_residuals_plot(
    bin_centers: np.ndarray,
    mean_residuals: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    n_per_bin: Optional[np.ndarray] = None,
    title: str = "Binned Residual Plot",
    xaxis_title: str = "Predicted Probability",
    yaxis_title: str = "Mean Residual",
    color: str = '#2a9d8f',
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a binned residual plot for binary classification models.

    Each point represents the mean residual in a bin of predicted
    probabilities. The error bars correspond to ±2 standard errors.
    If the model is well-calibrated, most points should fall within
    the bounds.

    Args:
        bin_centers: Mean predicted probability per bin.
        mean_residuals: Mean residual per bin.
        lower_bound: Lower confidence bound (±2 SE).
        upper_bound: Upper confidence bound (±2 SE).
        n_per_bin: Number of observations per bin (optional).
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        color: Marker color.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If backend invalid.
    """
    if backend == "plotly":
        return _binned_residuals_plotly(
            bin_centers, mean_residuals, lower_bound, upper_bound,
            n_per_bin, title, xaxis_title, yaxis_title, color, height, width
        )
    elif backend == "matplotlib":
        return _binned_residuals_matplotlib(
            bin_centers, mean_residuals, lower_bound, upper_bound,
            n_per_bin, title, xaxis_title, yaxis_title, color, height, width
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: {backend}"
        )

def information_criteria_plot(
    grid_results: pd.DataFrame,
    metrics: Optional[List[str]] = None,
    x_col: str = "n_clusters",
    title: str = "Information Criteria by Number of Clusters",
    xaxis_title: Optional[str] = None,
    yaxis_title: str = "Value",
    height: int = 500,
    width: int = 800,
    backend: str = "plotly"
):
    """
    Generate a multi-line plot of information criteria across models.

    Useful for class enumeration in LCA and cluster selection in KMeans,
    showing how AIC, BIC, CAIC, SABIC (and entropy) vary with the number
    of components/clusters.

    Args:
        grid_results: DataFrame with columns for each metric.
        metrics: List of metric column names to plot.
            Default: ["AIC", "BIC", "CAIC", "SABIC"].
        x_col: Column for x-axis (default: "n_clusters").
        title: Plot title.
        xaxis_title: X-axis label (defaults to x_col).
        yaxis_title: Y-axis label.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required columns are not found or backend invalid.
    """
    if x_col not in grid_results.columns:
        raise ValueError(
            f"Column '{x_col}' not found in grid_results. "
            f"Available: {grid_results.columns.tolist()}"
        )

    if metrics is None:
        metrics = ["AIC", "BIC", "CAIC", "SABIC"]

    # Filtra só métricas que existem
    metrics = [m for m in metrics if m in grid_results.columns]
    if not metrics:
        raise ValueError(
            f"None of the specified metrics found in grid_results. "
            f"Available: {grid_results.columns.tolist()}"
        )

    if backend == "plotly":
        return _information_criteria_plotly(
            grid_results, metrics, x_col, title,
            xaxis_title or x_col, yaxis_title, height, width
        )
    elif backend == "matplotlib":
        return _information_criteria_matplotlib(
            grid_results, metrics, x_col, title,
            xaxis_title or x_col, yaxis_title, height, width
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: {backend}"
        )

def bootstrap_ci_plot(
    ci_df: pd.DataFrame,
    metric: str,
    x_col: str = "n_clusters",
    theta_col: str = "theta_hat",
    lower_col: str = "ci_low",
    upper_col: str = "ci_high",
    title: Optional[str] = None,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    color: str = '#2a9d8f',
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Plot a metric with its bootstrap confidence intervals.

    Args:
        ci_df: DataFrame with columns x_col, theta_col, lower_col, upper_col.
        metric: Metric name (for the title).
        x_col: Column for x-axis (default "n_clusters").
        theta_col: Column for point estimates.
        lower_col: Column for lower CI.
        upper_col: Column for upper CI.
        title: Plot title (default: f"{metric} with Bootstrap CI").
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        color: Line color.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    # Filtra o metric escolhido
    df = ci_df[ci_df['metric'] == metric].copy()
    if df.empty:
        raise ValueError(f"Metric '{metric}' not found in ci_df.")

    df = df.sort_values(x_col)
    meta = _resolve_ci_confidence_meta(df, metrics=[metric])
    m_meta = meta["per_metric"].get(metric, {
        "conf_label": meta["conf_label"],
        "quantile_range": meta["quantile_range"],
        "method_label": meta["method_label"],
    })
    quality_note = _format_ci_quality_note(df, metrics=[metric])
    is_ic = metric in {"AIC", "BIC", "CAIC", "SABIC"}

    if title is None:
        title = (
            f"{metric} — {m_meta['conf_label']} Parametric Bootstrap CI "
            f"({m_meta['method_label']})"
        )

    if backend == "plotly":
        return _bootstrap_ci_plotly(
            df, title, xaxis_title or x_col, yaxis_title or metric,
            color, height, width, theta_col, lower_col, upper_col, x_col,
            metric=metric,
            conf_label=m_meta["conf_label"],
            quantile_range=m_meta["quantile_range"],
            method_label=m_meta["method_label"],
            is_ic=is_ic,
            quality_note=quality_note,
        )
    elif backend == "matplotlib":
        return _bootstrap_ci_matplotlib(
            df, title, xaxis_title or x_col, yaxis_title or metric,
            color, height, width, theta_col, lower_col, upper_col, x_col,
            metric=metric,
            conf_label=m_meta["conf_label"],
            quantile_range=m_meta["quantile_range"],
            method_label=m_meta["method_label"],
            is_ic=is_ic,
            quality_note=quality_note,
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")

def selection_rate_plot(
    selection_rate_df: pd.DataFrame,
    x_col: str = "n_clusters",
    metrics: Optional[List[str]] = None,
    title: str = "Bootstrap Selection Rate",
    xaxis_title: Optional[str] = None,
    yaxis_title: str = "Selection Rate (%)",
    height: int = 500,
    width: int = 800,
    backend: str = "plotly"
):
    """
    Plot bootstrap selection rate per metric and k.

    Args:
        selection_rate_df: DataFrame from bootstrap_selection_rate.
        x_col: Column for x-axis (default "n_clusters").
        metrics: List of metric columns to plot.
            If None, uses all numeric columns except x_col.
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if x_col not in selection_rate_df.columns:
        raise ValueError(f"Column '{x_col}' not found in DataFrame.")

    if metrics is None:
        metrics = [
            c for c in selection_rate_df.columns
            if c != x_col and pd.api.types.is_numeric_dtype(selection_rate_df[c])
        ]

    if not metrics:
        raise ValueError("No metric columns to plot.")

    if backend == "plotly":
        return _selection_rate_plotly(
            selection_rate_df, metrics, x_col, title,
            xaxis_title or x_col, yaxis_title, height, width
        )
    elif backend == "matplotlib":
        return _selection_rate_plot_matplotlib(
            selection_rate_df, metrics, x_col, title,
            xaxis_title or x_col, yaxis_title, height, width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")



# ============================================================================
# BOOTSTRAP METRICS CI PLOT (LCA — consolidated view for all metrics)
# ============================================================================

def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a hex color string (e.g. '#2a9d8f') to an 'rgba(r, g, b, alpha)' string."""
    h = hex_color.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r}, {g}, {b}, {alpha})"
    return hex_color


def _format_pct_num(val: float) -> str:
    """Format a percentage number cleanly (e.g. 95 -> '95', 2.5 -> '2.5')."""
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:g}"


def _format_ordinal_pct(val: float) -> str:
    """Format a percentile rank as an ordinal string (e.g. 2.5 -> '2.5th', 5 -> '5th')."""
    num_str = _format_pct_num(val)
    if "." in num_str:
        return f"{num_str}th"
    n = int(num_str)
    if 10 <= (n % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _alpha_to_labels(alpha: float) -> dict:
    """Convert alpha in (0, 1) to confidence-level and percentile-range strings."""
    conf_pct = (1.0 - alpha) * 100.0
    lo_pct = (alpha / 2.0) * 100.0
    hi_pct = (1.0 - alpha / 2.0) * 100.0
    return {
        "alpha": float(alpha),
        "conf_label": f"{_format_pct_num(conf_pct)}%",
        "quantile_range": f"{_format_ordinal_pct(lo_pct)}–{_format_ordinal_pct(hi_pct)}",
    }


def _resolve_ci_confidence_meta(
    ci_df: pd.DataFrame,
    metrics: Optional[List[str]] = None,
) -> dict:
    """
    Derive confidence level and interval method metadata dynamically from ci_df.

    - Defaults to alpha=0.05 (95%, 2.5th–97.5th) when older DataFrames lack 'alpha'.
    - Raises ValueError if a single metric contains conflicting alpha values or
      invalid alpha values outside (0, 1).
    - Labels plots 'Mixed-Level' when distinct metrics carry different valid alphas
      so no metric is ever mislabeled.
    """
    sub = ci_df
    if metrics is not None and 'metric' in ci_df.columns:
        sub = ci_df[ci_df['metric'].isin(metrics)]

    method_label = "Percentile"
    if 'ci_method' in sub.columns:
        methods = [
            str(m).strip()
            for m in sub['ci_method'].dropna().unique().tolist()
            if str(m).strip()
        ]
        if len(methods) == 1:
            method_label = methods[0].replace("_", " ").title()

    has_alpha = 'alpha' in sub.columns
    per_metric = {}
    metric_list = (
        list(metrics)
        if metrics is not None
        else (sub['metric'].dropna().unique().tolist() if 'metric' in sub.columns else ["metric"])
    )

    distinct_alphas = set()
    for m in metric_list:
        m_sub = sub[sub['metric'] == m] if 'metric' in sub.columns else sub
        if has_alpha and not m_sub.empty:
            raw_a = pd.to_numeric(m_sub['alpha'], errors='coerce').dropna().to_numpy(dtype=float)
            if len(raw_a) == 0:
                a_val = 0.05
            else:
                if not np.all(np.isfinite(raw_a)) or np.any(raw_a <= 0.0) or np.any(raw_a >= 1.0):
                    raise ValueError(
                        f"Invalid alpha values for metric '{m}' in ci_df: {raw_a.tolist()}. "
                        f"Expected finite values strictly in (0, 1)."
                    )
                uniq_a = sorted({round(float(x), 9) for x in raw_a})
                if len(uniq_a) > 1:
                    raise ValueError(
                        f"Inconsistent alpha values within metric '{m}': {uniq_a}. "
                        f"Cannot render a single confidence band with mixed alpha levels."
                    )
                a_val = uniq_a[0]
        else:
            a_val = 0.05

        distinct_alphas.add(round(a_val, 9))
        m_info = _alpha_to_labels(a_val)
        m_info["method_label"] = method_label
        per_metric[m] = m_info

    if len(distinct_alphas) <= 1:
        a_common = next(iter(distinct_alphas), 0.05)
        common = _alpha_to_labels(a_common)
        return {
            "is_uniform": True,
            "alpha": common["alpha"],
            "conf_label": common["conf_label"],
            "quantile_range": common["quantile_range"],
            "method_label": method_label,
            "per_metric": per_metric,
        }

    return {
        "is_uniform": False,
        "alpha": None,
        "conf_label": "Mixed-Level",
        "quantile_range": "metric-specific",
        "method_label": method_label,
        "per_metric": per_metric,
    }


def _format_ci_quality_note(
    ci_df: pd.DataFrame,
    metrics: Optional[List[str]] = None,
) -> str:
    """Summarize low-B, selective-failure, or undefined CI quality flags concisely."""
    if 'ci_quality' not in ci_df.columns:
        return ""
    sub = ci_df
    if metrics is not None and 'metric' in ci_df.columns:
        sub = ci_df[ci_df['metric'].isin(metrics)]
    qualities = set(sub['ci_quality'].dropna().astype(str).tolist())
    flags = []
    if 'low_b_exploratory' in qualities or 'low_b_and_selective_failure' in qualities:
        flags.append("low-B exploratory replication")
    if 'caution_selective_failure' in qualities or 'low_b_and_selective_failure' in qualities:
        flags.append("selective-failure exclusions")
    if 'undefined' in qualities:
        flags.append("undefined interval(s)")
    if not flags:
        return ""
    return f" Quality caution: {'; '.join(flags)}."


def _format_bootstrap_ci_header(
    bootstrap_type_label: str,
    conf_label: str = "95%",
    is_uniform: bool = True,
) -> str:
    """Ensure 'Parametric Bootstrap', percentile method, and dynamic confidence level are explicit in titles."""
    lbl = (bootstrap_type_label or "Parametric Percentile").strip()
    lower = lbl.lower()
    if "parametric" not in lower:
        lbl = f"Parametric Bootstrap ({lbl})"
    elif "bootstrap" not in lower:
        if lower == "parametric":
            lbl = "Parametric Bootstrap (Percentile)"
        elif lower.startswith("parametric "):
            rest = lbl[len("parametric "):].strip()
            lbl = f"Parametric Bootstrap ({rest})"
        else:
            lbl = f"{lbl} Bootstrap"
    if "%" not in lower and "confidence interval" not in lower and "ci" not in lower and "mixed-level" not in lower:
        if is_uniform:
            lbl = f"{lbl}, {conf_label} Confidence Interval"
        else:
            lbl = f"{lbl}, Mixed-Level Confidence Intervals"
    return lbl


def _build_bootstrap_interpretation_note(
    meta: dict,
    is_ic: bool = False,
    is_entropy: bool = False,
    quality_note: str = "",
) -> str:
    """Build scientifically accurate Plotly subtitle text for LCA bootstrap CI plots."""
    conf = meta["conf_label"]
    qrange = meta["quantile_range"]
    method = meta["method_label"]
    if meta["is_uniform"]:
        band_desc = f"{conf} Parametric Bootstrap CI ({method}, {qrange} refit quantiles [ci_low, ci_high])"
    else:
        band_desc = f"Mixed-Level Parametric Bootstrap CIs ({method}, per-metric refit quantiles [ci_low, ci_high])"

    if is_ic:
        caveat = (
            "AIC/BIC/CAIC/SABIC are model-fit criteria (not ordinary model parameters); "
            "bands summarize the fitted-model refit distribution, may not enclose θ̂, "
            "and do not guarantee nominal frequentist coverage under model misspecification."
        )
    elif is_entropy:
        caveat = (
            "Bands summarize the fitted-model refit distribution, may not enclose θ̂, "
            "do not guarantee nominal coverage under misspecification, and relative_entropy is undefined at k=1."
        )
    else:
        caveat = (
            "Bands summarize the fitted-model refit distribution, may not enclose θ̂, "
            "and do not guarantee nominal frequentist coverage under model misspecification."
        )
    return (
        f"Solid line + marker = Observed sample point estimate (θ̂); "
        f"Shaded band + dashed bounds = {band_desc}. {caveat}{quality_note}"
    )


def _build_bootstrap_footnote(
    meta: dict,
    is_ic: bool = False,
    is_entropy: bool = False,
    quality_note: str = "",
) -> str:
    """Build scientifically accurate Matplotlib footnote text for LCA bootstrap CI plots."""
    conf = meta["conf_label"]
    qrange = meta["quantile_range"]
    method = meta["method_label"].lower()
    if meta["is_uniform"]:
        int_desc = f"{conf} parametric bootstrap {method} intervals ({qrange} refit quantiles)"
    else:
        int_desc = f"mixed-level parametric bootstrap {method} intervals (per-metric refit quantiles)"

    if is_ic:
        return (
            f"Note: AIC/BIC/CAIC/SABIC are model-fit criteria, not model parameters. "
            f"θ̂ is evaluated on the observed sample; {int_desc} summarize refit variability, "
            f"may not enclose θ̂, and do not guarantee nominal coverage under misspecification.{quality_note}"
        )
    if is_entropy:
        return (
            f"Note: θ̂ is evaluated on the observed sample; {int_desc} summarize fitted-model refit variability, "
            f"may not enclose θ̂, and do not guarantee nominal coverage under misspecification "
            f"(relative_entropy undefined at k=1).{quality_note}"
        )
    return (
        f"Note: θ̂ is evaluated on the observed sample; {int_desc} summarize fitted-model refit variability, "
        f"may not enclose θ̂, and do not guarantee nominal coverage under misspecification.{quality_note}"
    )


def _iter_finite_ci_segments(
    sub: pd.DataFrame,
    x_col: str,
    lower_col: str = "ci_low",
    upper_col: str = "ci_high",
):
    """
    Yield contiguous (x_seg, lo_seg, hi_seg) numpy arrays for rows where both
    CI bounds are finite, preventing misleading bands across undefined CIs.
    """
    x_arr = sub[x_col].to_numpy()
    lo_arr = pd.to_numeric(sub[lower_col], errors="coerce").to_numpy(dtype=float)
    hi_arr = pd.to_numeric(sub[upper_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(lo_arr) & np.isfinite(hi_arr)

    segments = []
    n = len(valid)
    idx = 0
    while idx < n:
        if not valid[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and valid[idx]:
            idx += 1
        segments.append((x_arr[start:idx], lo_arr[start:idx], hi_arr[start:idx]))
    return segments


def _format_ci_hover_strings(lo_arr: np.ndarray, hi_arr: np.ndarray) -> List[str]:
    """Format per-point CI bounds for Plotly hover tooltips without rendering NaN."""
    labels = []
    for lo, hi in zip(lo_arr, hi_arr):
        if np.isfinite(lo) and np.isfinite(hi):
            labels.append(f"[{lo:.3f}, {hi:.3f}]")
        else:
            labels.append("Undefined (insufficient valid replicates)")
    return labels


def bootstrap_metrics_ci_plot(
    ci_df: pd.DataFrame,
    x_col: str = "n_clusters",
    metrics: Optional[List[str]] = None,
    xaxis_title: str = "Number of Classes (k)",
    bootstrap_type_label: str = "Parametric Percentile",
    reorder: Optional[dict] = None,
    height: int = 600,
    width: int = 950,
    backend: str = "plotly",
):
    """
    Consolidated bootstrap CI plot for LCA metrics.

    Displays observed values with percentile bootstrap interval bands for all
    available metrics (AIC, BIC, CAIC, SABIC, entropy, relative_entropy) in a
    single figure. Uses distinct colors and shapes for colorblind / B&W
    accessibility. Interval method and confidence level are derived dynamically
    from ``ci_df['alpha']`` (default 0.05 -> 95%).

    Args:
        ci_df: DataFrame from bootstrap_ci_stepmix. Expected columns:
            n_clusters (or x_col), metric, theta_hat, ci_low, ci_high.
        x_col: Column for x-axis (default "n_clusters").
        metrics: Metrics to include. If None, uses all in ci_df.
        xaxis_title: X-axis label (default "Number of Classes (k)").
        bootstrap_type_label: CI type string for title annotation
            (default "Parametric Percentile").
        reorder: Optional dict {original_class_idx: new_position}.
            Applied to x-axis when x_col represents class indices.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if metrics is None:
        if 'metric' in ci_df.columns:
            metrics = ci_df['metric'].unique().tolist()
        else:
            raise ValueError(
                "ci_df must have a 'metric' column, or pass metrics= explicitly."
            )

    metrics = [m for m in metrics if m in ci_df['metric'].values]
    if not metrics:
        raise ValueError(
            f"None of the requested metrics found in ci_df. "
            f"Available: {ci_df['metric'].unique().tolist()}"
        )

    meta = _resolve_ci_confidence_meta(ci_df, metrics=metrics)
    quality_note = _format_ci_quality_note(ci_df, metrics=metrics)
    is_ic = set(metrics).issubset({"AIC", "BIC", "CAIC", "SABIC"})
    header_label = _format_bootstrap_ci_header(
        bootstrap_type_label,
        conf_label=meta["conf_label"],
        is_uniform=meta["is_uniform"],
    )
    title = f"Bootstrap CI ({header_label}) — All Metrics ({', '.join(metrics)})"

    if backend == "plotly":
        return _bootstrap_metrics_ci_plotly(
            ci_df, x_col, metrics, title, xaxis_title, height, width,
            meta=meta, is_ic=is_ic, quality_note=quality_note,
        )
    elif backend == "matplotlib":
        return _bootstrap_metrics_ci_matplotlib(
            ci_df, x_col, metrics, title, xaxis_title, height, width,
            meta=meta, is_ic=is_ic, quality_note=quality_note,
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: '{backend}'"
        )


def bootstrap_metrics_ic_plot(
    ci_df: pd.DataFrame,
    x_col: str = "n_clusters",
    metrics: Optional[List[str]] = None,
    xaxis_title: str = "Number of Classes (k)",
    yaxis_title: str = "Information Criterion Value (AIC, BIC, CAIC, SABIC)",
    bootstrap_type_label: str = "Parametric Percentile",
    reorder: Optional[dict] = None,
    height: int = 580,
    width: int = 920,
    backend: str = "plotly",
):
    """
    Bootstrap percentile interval plot for LCA Information Criteria (AIC, BIC, CAIC, SABIC).

    Displays observed sample point estimates (theta_hat) alongside parametric
    bootstrap percentile interval bands ([ci_low, ci_high]) derived dynamically
    from ``ci_df['alpha']`` (default 0.05 -> 95%, 2.5th–97.5th refit quantiles)
    exclusively for information criteria metrics on a compatible scale.

    Args:
        ci_df: DataFrame from bootstrap_ci_stepmix.
        x_col: Column for x-axis (default "n_clusters").
        metrics: IC metrics to include. Defaults to ["AIC", "BIC", "CAIC", "SABIC"].
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        bootstrap_type_label: CI type string for title annotation.
        reorder: Optional display reorder mapping.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    ic_allowed = ["AIC", "BIC", "CAIC", "SABIC"]
    if metrics is None:
        metrics = list(ic_allowed)
    else:
        metrics = [m for m in metrics if m in ic_allowed]

    if 'metric' not in ci_df.columns:
        raise ValueError("ci_df must have a 'metric' column.")

    metrics = [
        m for m in metrics
        if not ci_df[ci_df['metric'] == m]['theta_hat'].dropna().empty
    ]
    if not metrics:
        raise ValueError(
            f"None of the information criteria metrics {ic_allowed} found with valid data in ci_df."
        )

    meta = _resolve_ci_confidence_meta(ci_df, metrics=metrics)
    quality_note = _format_ci_quality_note(ci_df, metrics=metrics)
    header_label = _format_bootstrap_ci_header(
        bootstrap_type_label,
        conf_label=meta["conf_label"],
        is_uniform=meta["is_uniform"],
    )
    metrics_str = ", ".join(metrics)
    title = (
        f"Information Criteria ({metrics_str}) — {header_label}"
    )

    if backend == "plotly":
        return _bootstrap_metrics_ci_plotly(
            ci_df, x_col, metrics, title, xaxis_title, height, width,
            yaxis_title=yaxis_title,
            meta=meta,
            is_ic=True,
            quality_note=quality_note,
        )
    elif backend == "matplotlib":
        return _bootstrap_metrics_ci_matplotlib(
            ci_df, x_col, metrics, title, xaxis_title, height, width,
            yaxis_title=yaxis_title,
            meta=meta,
            is_ic=True,
            quality_note=quality_note,
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: '{backend}'"
        )


def bootstrap_metrics_entropy_plot(
    ci_df: pd.DataFrame,
    x_col: str = "n_clusters",
    metrics: Optional[List[str]] = None,
    xaxis_title: str = "Number of Classes (k)",
    bootstrap_type_label: str = "Parametric Percentile",
    reorder: Optional[dict] = None,
    height: int = 680,
    width: int = 920,
    backend: str = "plotly",
):
    """
    Two-panel bootstrap CI plot for LCA Entropy and Relative Entropy.

    Because absolute Shannon entropy (0 to N*ln(k)) and relative entropy
    (bounded in [0, 1]) have incompatible scales, this visualization uses
    two independent panels with separate, clearly labeled Y-axes without
    normalizing or distorting the statistical values. Confidence level is
    derived dynamically from ``ci_df['alpha']`` (default 0.05 -> 95%).

    Args:
        ci_df: DataFrame from bootstrap_ci_stepmix.
        x_col: Column for x-axis (default "n_clusters").
        metrics: Entropy metrics to include. Defaults to ["entropy", "relative_entropy"].
        xaxis_title: X-axis label.
        bootstrap_type_label: CI type string for title annotation.
        reorder: Optional display reorder mapping.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    entropy_allowed = ["entropy", "relative_entropy"]
    if metrics is None:
        metrics = list(entropy_allowed)
    else:
        metrics = [m for m in metrics if m in entropy_allowed]

    if 'metric' not in ci_df.columns:
        raise ValueError("ci_df must have a 'metric' column.")

    valid_metrics = [
        m for m in metrics
        if not ci_df[ci_df['metric'] == m]['theta_hat'].dropna().empty
    ]
    if not valid_metrics:
        raise ValueError(
            f"None of the entropy metrics {entropy_allowed} found with valid data in ci_df."
        )

    meta = _resolve_ci_confidence_meta(ci_df, metrics=valid_metrics)
    quality_note = _format_ci_quality_note(ci_df, metrics=valid_metrics)
    header_label = _format_bootstrap_ci_header(
        bootstrap_type_label,
        conf_label=meta["conf_label"],
        is_uniform=meta["is_uniform"],
    )
    title = (
        f"Entropy & Relative Entropy — {header_label}"
    )

    if backend == "plotly":
        return _bootstrap_metrics_entropy_plotly(
            ci_df, x_col, metrics, title, xaxis_title, height, width,
            meta=meta, quality_note=quality_note,
        )
    elif backend == "matplotlib":
        return _bootstrap_metrics_entropy_matplotlib(
            ci_df, x_col, metrics, title, xaxis_title, height, width,
            meta=meta, quality_note=quality_note,
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: '{backend}'"
        )




# ============================================================================
# CLASSIFICATION ROC PLOT
# ============================================================================

def classification_roc_plot(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    ci_lower: Optional[float] = None,
    ci_upper: Optional[float] = None,
    threshold: Optional[float] = None,
    title: str = "ROC Curve",
    height: int = 500,
    width: int = 550,
    backend: str = "plotly",
):
    """
    Generate a ROC curve for binary classification.

    Displays sensitivity (TPR) vs 1-specificity (FPR) with AUC
    annotation. Optionally shows bootstrap CI for AUC and marks
    the operating threshold point.

    Args:
        fpr: False positive rate array (from roc_curve).
        tpr: True positive rate array (from roc_curve).
        auc: Area Under the ROC Curve.
        ci_lower: AUC CI lower bound (optional, from bootstrap).
        ci_upper: AUC CI upper bound (optional, from bootstrap).
        threshold: Operating threshold (marks point on curve, optional).
        title: Plot title.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If backend is invalid.
    """
    if backend == "plotly":
        return _classification_roc_plotly(
            fpr, tpr, auc, ci_lower, ci_upper, threshold,
            title, height, width
        )
    elif backend == "matplotlib":
        return _classification_roc_matplotlib(
            fpr, tpr, auc, ci_lower, ci_upper, threshold,
            title, height, width
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: '{backend}'"
        )


def _classification_roc_plotly(
    fpr, tpr, auc, ci_lower, ci_upper, threshold,
    title, height, width
) -> go.Figure:
    """Build Plotly ROC curve."""
    if ci_lower is not None and ci_upper is not None:
        auc_label = f"AUC = {auc:.3f} ({ci_lower:.3f}–{ci_upper:.3f})"
    else:
        auc_label = f"AUC = {auc:.3f}"

    traces = []

    # ROC curve
    traces.append(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=auc_label,
        line=dict(color='#2a9d8f', width=2.5),
        hovertemplate=(
            '1-Specificity: %{x:.3f}<br>'
            'Sensitivity: %{y:.3f}<extra></extra>'
        ),
    ))

    # Reference diagonal
    traces.append(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Reference',
        line=dict(color='grey', width=1.2, dash='dash'),
        hoverinfo='skip',
        showlegend=False,
    ))

    # Operating threshold point
    if threshold is not None:
        from sklearn.metrics import roc_curve
        # Find the point on the curve closest to the threshold
        # (We don't recompute — just mark the closest fpr/tpr pair)
        # Approximate: find index where tpr is closest to sensitivity at threshold
        traces.append(go.Scatter(
            x=[None], y=[None],
            mode='markers',
            name=f'Threshold = {threshold:.3f}',
            marker=dict(color='#e76f51', size=10, symbol='circle'),
            hovertemplate=f'Threshold: {threshold:.3f}<extra></extra>',
        ))

    layout = go.Layout(
        title=title,
        xaxis=dict(
            title='1 - Specificity (FPR)',
            range=[-0.02, 1.02],
            tickformat='.1f',
        ),
        yaxis=dict(
            title='Sensitivity (TPR)',
            range=[-0.02, 1.02],
            tickformat='.1f',
        ),
        legend=dict(
            x=0.55, y=0.05,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='rgba(0,0,0,0.1)',
            borderwidth=1,
        ),
        height=height,
        width=width,
        template='plotly_white',
    )

    return go.Figure(data=traces, layout=layout)


def _classification_roc_matplotlib(
    fpr, tpr, auc, ci_lower, ci_upper, threshold,
    title, height, width
) -> plt.Figure:
    """Build Matplotlib ROC curve."""
    fig, ax = plt.subplots(figsize=(width / 100, height / 100))

    if ci_lower is not None and ci_upper is not None:
        auc_label = f"AUC = {auc:.3f} ({ci_lower:.3f}–{ci_upper:.3f})"
    else:
        auc_label = f"AUC = {auc:.3f}"

    ax.plot(fpr, tpr, color='#2a9d8f', lw=2.5, label=auc_label)
    ax.plot([0, 1], [0, 1], color='grey', lw=1.2, linestyle='--')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('1 - Specificity (FPR)')
    ax.set_ylabel('Sensitivity (TPR)')
    ax.set_title(title)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig


def cooks_distance_plot(residuals, distances, backend="plotly"):
    """Plot Cook's distance against standardized residuals."""
    title = "Cook's Distance vs. Standardized Residuals"
    if backend == "plotly":
        fig = go.Figure(go.Scatter(x=residuals, y=distances, mode="markers"))
        fig.update_layout(
            title=title,
            xaxis_title="Standardized residual",
            yaxis_title="Cook's distance",
            template="plotly_white",
        )
        return fig
    if backend == "matplotlib":
        fig, ax = plt.subplots()
        ax.scatter(residuals, distances, alpha=0.6)
        ax.set(title=title, xlabel="Standardized residual", ylabel="Cook's distance")
        fig.tight_layout()
        return fig
    raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


# ============================================================================
# CALIBRATION PLOT WITH CI
# ============================================================================

def calibration_plot_with_ci(
    calibration_data: dict,
    title: str = "Calibration Plot",
    height: int = 500,
    width: int = 550,
    backend: str = "plotly",
):
    """
    Generate a calibration plot with bootstrap confidence intervals.

    Displays observed event rate vs mean predicted probability per bin
    with CI bands. Perfect calibration follows the diagonal.

    Args:
        calibration_data: Dict from calibration_curve_with_ci() containing
            'mean_predicted', 'fraction_positive', 'ci_lower', 'ci_upper'.
        title: Plot title.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required keys are missing or backend invalid.
    """
    required = ['mean_predicted', 'fraction_positive', 'ci_lower', 'ci_upper']
    for key in required:
        if key not in calibration_data:
            raise ValueError(
                f"calibration_data missing key '{key}'. "
                f"Use calibration_curve_with_ci() to generate input."
            )

    if backend == "plotly":
        return _calibration_with_ci_plotly(calibration_data, title, height, width)
    elif backend == "matplotlib":
        return _calibration_with_ci_matplotlib(calibration_data, title, height, width)
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: '{backend}'"
        )

# ============================================================================
# PLOTLY BACKEND
# ============================================================================

def _time_series_plotly(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int
) -> go.Figure:
    """Build Plotly time series plot."""
    fig = go.Figure(data=go.Scatter(
        x=data[x_col],
        y=data[y_col],
        mode='lines+markers',
        line=dict(color=color, width=2),
        marker=dict(size=6),
        hovertemplate='%{x}<br>%{y}<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white'
    )

    return fig


def _multi_line_plotly(
    data: pd.DataFrame,
    x_col: str,
    y_cols: List[str],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    colors: List[str],
    height: int,
    width: int
) -> go.Figure:
    """Build Plotly multi-line plot."""
    fig = go.Figure()

    for i, col in enumerate(y_cols):
        fig.add_trace(go.Scatter(
            x=data[x_col],
            y=data[col],
            mode='lines+markers',
            name=col,
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=6),
            hovertemplate=f'{col}<br>%{{x}}<br>%{{y}}<extra></extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white',
        hovermode='x unified'
    )

    return fig


def _line_with_ci_plotly(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    ci_lower_col: str,
    ci_upper_col: str,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int
) -> go.Figure:
    """Build Plotly line with confidence intervals."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=list(data[x_col]) + list(data[x_col])[::-1],
        y=list(data[ci_upper_col]) + list(data[ci_lower_col])[::-1],
        fill='toself',
        fillcolor='rgba(42, 157, 143, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.add_trace(go.Scatter(
        x=data[x_col],
        y=data[y_col],
        mode='lines+markers',
        line=dict(color=color, width=2),
        marker=dict(size=6),
        hovertemplate='%{x}<br>%{y}<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white'
    )

    return fig


def _prepare_binned_residual_arrays(bin_centers, mean_residuals, lower_bound, upper_bound, n_per_bin):
    """Filter nonfinite entries and sort by bin_centers ascending without fabricating CIs."""
    x = np.asarray(bin_centers, dtype=float).ravel()
    y = np.asarray(mean_residuals, dtype=float).ravel()
    lo = np.asarray(lower_bound, dtype=float).ravel()
    hi = np.asarray(upper_bound, dtype=float).ravel()
    n_arr = (
        np.asarray(n_per_bin, dtype=int).ravel()
        if n_per_bin is not None
        else None
    )

    # Sort all entries with finite bin_centers ascending so polygons never self-cross
    finite_x = np.isfinite(x)
    order = np.argsort(x[finite_x], kind="mergesort")
    x = x[finite_x][order]
    y = y[finite_x][order]
    lo = lo[finite_x][order]
    hi = hi[finite_x][order]
    if n_arr is not None:
        n_arr = n_arr[finite_x][order]

    # Points mask (includes singleton bins with finite mean_residual even if SE is NaN)
    valid_pts = np.isfinite(y)
    # Confidence band mask (only finite lower/upper bounds; no fabricated/NaN vertices)
    valid_band = np.isfinite(lo) & np.isfinite(hi)

    return (
        x[valid_pts],
        y[valid_pts],
        n_arr[valid_pts] if n_arr is not None else None,
        x[valid_band],
        lo[valid_band],
        hi[valid_band],
    )


def _binned_residuals_plotly(
    bin_centers, mean_residuals, lower_bound, upper_bound,
    n_per_bin, title, xaxis_title, yaxis_title, color, height, width
) -> go.Figure:
    """Build Plotly binned residual plot."""
    import plotly.graph_objs as go

    pts_x, pts_y, pts_n, band_x, band_lo, band_hi = _prepare_binned_residual_arrays(
        bin_centers, mean_residuals, lower_bound, upper_bound, n_per_bin
    )

    fig = go.Figure()

    # Single contiguous ±2 SE band polygon across strictly finite, sorted bins
    if len(band_x) >= 2:
        fig.add_trace(go.Scatter(
            x=np.concatenate([band_x, band_x[::-1]]).tolist(),
            y=np.concatenate([band_hi, band_lo[::-1]]).tolist(),
            fill='toself',
            fillcolor='rgba(231, 111, 81, 0.15)',
            line=dict(color='rgba(0,0,0,0)'),
            hoverinfo='skip',
            showlegend=False,
            name='±2 SE'
        ))
    elif len(band_x) == 1:
        fig.add_trace(go.Scatter(
            x=[float(band_x[0]), float(band_x[0])],
            y=[float(band_lo[0]), float(band_hi[0])],
            mode='lines',
            line=dict(color='rgba(231, 111, 81, 0.6)', width=3),
            hoverinfo='skip',
            showlegend=False,
            name='±2 SE'
        ))

    # Linha zero
    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.6)

    # Pontos médios
    hovertext = None
    if pts_n is not None:
        hovertext = [f"n={int(n)}" for n in pts_n]

    fig.add_trace(go.Scatter(
        x=pts_x.tolist(),
        y=pts_y.tolist(),
        mode='markers',
        marker=dict(color=color, size=10),
        name='Bins',
        text=hovertext,
        hovertemplate=(
            'Predicted: %{x:.3f}<br>'
            'Mean Residual: %{y:.4f}<br>'
            '%{text}<extra></extra>'
        )
    ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white'
    )

    return fig

def _information_criteria_plotly(
    grid_results, metrics, x_col, title, xaxis_title, yaxis_title, height, width
) -> go.Figure:
    """Build Plotly information criteria plot."""
    fig = go.Figure()

    colors = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261']
    markers = ['circle', 'square', 'diamond', 'triangle-up', 'cross']

    for i, metric in enumerate(metrics):
        fig.add_trace(go.Scatter(
            x=grid_results[x_col],
            y=grid_results[metric],
            mode='lines+markers',
            name=metric,
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(
                size=10,
                symbol=markers[i % len(markers)]
            ),
            hovertemplate=(
                f'{metric}<br>'
                f'{x_col}: %{{x}}<br>'
                f'Value: %{{y:.2f}}<extra></extra>'
            )
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white',
        hovermode='x unified'
    )

    return fig

def _bootstrap_ci_plotly(
    df, title, xaxis_title, yaxis_title, color, height, width,
    theta_col, lower_col, upper_col, x_col,
    metric: Optional[str] = None,
    conf_label: str = "95%",
    quantile_range: str = "2.5th–97.5th",
    method_label: str = "Percentile",
    is_ic: bool = False,
    quality_note: str = "",
) -> go.Figure:
    """Build Plotly single-metric bootstrap percentile CI plot."""
    fig = go.Figure()
    metric_name = metric or yaxis_title

    lo_arr = pd.to_numeric(df[lower_col], errors="coerce").to_numpy(dtype=float)
    hi_arr = pd.to_numeric(df[upper_col], errors="coerce").to_numpy(dtype=float)
    hover_rows = []
    for lo, hi in zip(lo_arr, hi_arr):
        if np.isfinite(lo) and np.isfinite(hi):
            hover_rows.append([f"{lo:.4f}", f"{hi:.4f}", f"[{lo:.4f}, {hi:.4f}]"])
        else:
            hover_rows.append([
                "Undefined",
                "Undefined",
                "Undefined (insufficient valid replicates)",
            ])

    # Faixa de CI (somente segmentos com limites finitos)
    for x_seg, lo_seg, hi_seg in _iter_finite_ci_segments(df, x_col, lower_col, upper_col):
        x_list = x_seg.tolist()
        fig.add_trace(go.Scatter(
            x=x_list + x_list[::-1],
            y=hi_seg.tolist() + lo_seg.tolist()[::-1],
            fill='toself',
            fillcolor=_hex_to_rgba(color, 0.25),
            line=dict(color=_hex_to_rgba(color, 0.85), width=1.2, dash='dash'),
            showlegend=False,
            hoverinfo='skip'
        ))

    # Pontos observados
    fig.add_trace(go.Scatter(
        x=df[x_col],
        y=df[theta_col],
        mode='lines+markers',
        line=dict(color=color, width=2),
        marker=dict(size=10),
        name='Observed',
        customdata=hover_rows,
        hovertemplate=(
            f'<b>{metric_name}</b><br>{xaxis_title}: %{{x}}'
            '<br>Observed Estimate (θ̂): %{y:.4f}'
            f'<br>Confidence Level: {conf_label} ({quantile_range} quantiles)'
            f'<br>CI Method: {method_label}'
            '<br>Lower CI Bound: %{customdata[0]}'
            '<br>Upper CI Bound: %{customdata[1]}'
            '<br>Interval: %{customdata[2]}'
            '<extra></extra>'
        ),
    ))

    meta = {
        "is_uniform": True,
        "conf_label": conf_label,
        "quantile_range": quantile_range,
        "method_label": method_label,
    }
    subtitle = _build_bootstrap_interpretation_note(
        meta, is_ic=is_ic, is_entropy=(metric_name in {"entropy", "relative_entropy"}),
        quality_note=quality_note,
    )
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>{subtitle}</sup>"),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white'
    )
    return fig

def _selection_rate_plotly(
    df, metrics, x_col, title, xaxis_title, yaxis_title, height, width
) -> go.Figure:
    """Build Plotly selection rate plot."""
    fig = go.Figure()

    colors = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261', '#8a5a44']

    for i, metric in enumerate(metrics):
        fig.add_trace(go.Scatter(
            x=df[x_col],
            y=df[metric],
            mode='lines+markers',
            name=metric,
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=8),
            hovertemplate=f'{metric}<br>k: %{{x}}<br>Rate: %{{y:.1f}}%<extra></extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white',
        hovermode='x unified'
    )
    return fig


def _bootstrap_metrics_ci_plotly(
    ci_df, x_col, metrics, title, xaxis_title, height, width,
    yaxis_title: str = "Value",
    meta: Optional[dict] = None,
    is_ic: bool = False,
    quality_note: str = "",
) -> go.Figure:
    """Build Plotly consolidated bootstrap CI plot with high-contrast percentile bands and dynamic confidence-level labeling."""
    COLORS  = ['#2a9d8f', '#e76f51', '#264653', '#d97706', '#d95f02', '#8338ec']
    SYMBOLS = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'star']

    if meta is None:
        meta = _resolve_ci_confidence_meta(ci_df, metrics=metrics)

    fig = go.Figure()

    all_k = sorted(ci_df[x_col].dropna().unique().tolist()) if x_col in ci_df.columns else []

    for i, metric in enumerate(metrics):
        sub = ci_df[ci_df['metric'] == metric].dropna(subset=['theta_hat']).copy()
        if sub.empty:
            continue

        sub = sub.sort_values(x_col)
        color  = COLORS[i % len(COLORS)]
        symbol = SYMBOLS[i % len(SYMBOLS)]
        m_meta = meta["per_metric"].get(metric, {
            "conf_label": meta["conf_label"],
            "method_label": meta["method_label"],
        })
        m_conf = m_meta["conf_label"]
        m_method = m_meta["method_label"]

        x_vals = sub[x_col].tolist()
        lo_arr = pd.to_numeric(sub['ci_low'], errors='coerce').to_numpy(dtype=float)
        hi_arr = pd.to_numeric(sub['ci_high'], errors='coerce').to_numpy(dtype=float)
        ci_hover = _format_ci_hover_strings(lo_arr, hi_arr)

        # High-contrast Parametric Bootstrap Percentile CI band (finite segments only)
        for x_seg, lo_seg, hi_seg in _iter_finite_ci_segments(sub, x_col):
            x_seg_list = x_seg.tolist()
            fig.add_trace(go.Scatter(
                x=x_seg_list + x_seg_list[::-1],
                y=hi_seg.tolist() + lo_seg.tolist()[::-1],
                fill='toself',
                fillcolor=_hex_to_rgba(color, 0.30),
                line=dict(color=_hex_to_rgba(color, 0.85), width=1.5, dash='dash'),
                showlegend=False,
                hoverinfo='skip',
            ))

        # Observed sample point estimate line + markers
        trace_name = metric if meta["is_uniform"] else f"{metric} ({m_conf})"
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=sub['theta_hat'].tolist(),
            mode='lines+markers',
            name=trace_name,
            customdata=ci_hover,
            line=dict(color=color, width=2.4),
            marker=dict(color=color, size=9, symbol=symbol),
            hovertemplate=(
                f'<b>{metric}</b><br>{xaxis_title}: %{{x}}'
                '<br>Observed Point Estimate (θ̂): %{y:.3f}'
                f'<br>{m_conf} Parametric Bootstrap CI ({m_method}): %{{customdata}}'
                '<extra></extra>'
            ),
        ))

    subtitle = _build_bootstrap_interpretation_note(
        meta, is_ic=is_ic, is_entropy=False, quality_note=quality_note
    )
    legend_ci_desc = (
        f"{meta['conf_label']} Parametric Bootstrap CI ({meta['method_label']})"
        if meta["is_uniform"]
        else f"Mixed-Level Parametric Bootstrap CIs ({meta['method_label']})"
    )

    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>{subtitle}</sup>",
        ),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white',
        hovermode='x unified',
        legend=dict(
            title=(
                'Metric<br>'
                '<sup>Solid line/marker: Observed point estimate (θ̂)<br>'
                f'Shaded band + dashed border: {legend_ci_desc}</sup>'
            ),
            font=dict(size=10),
        ),
    )
    if all_k:
        fig.update_xaxes(tickmode='array', tickvals=all_k)

    return fig


def _bootstrap_metrics_entropy_plotly(
    ci_df, x_col, metrics, title, xaxis_title, height, width,
    meta: Optional[dict] = None,
    quality_note: str = "",
) -> go.Figure:
    """Build two-panel Plotly figure for entropy and relative_entropy with independent Y-axes."""
    from plotly.subplots import make_subplots

    if meta is None:
        meta = _resolve_ci_confidence_meta(ci_df, metrics=metrics)

    ent_conf = meta["per_metric"].get("entropy", meta)["conf_label"]
    rel_conf = meta["per_metric"].get("relative_entropy", meta)["conf_label"]
    method_lbl = meta["method_label"]

    PANEL_CONFIG = {
        "entropy": {
            "row": 1,
            "color": "#d95f02",
            "symbol": "cross",
            "ylabel": "Absolute Entropy (entropy)",
            "conf_label": ent_conf,
            "panel_title": (
                "Absolute Shannon Entropy (entropy) — "
                f"Observed Point Estimate (θ̂) vs. {ent_conf} Parametric Bootstrap CI ({method_lbl})"
            ),
        },
        "relative_entropy": {
            "row": 2,
            "color": "#8338ec",
            "symbol": "star",
            "ylabel": "Relative Entropy (relative_entropy) [0–1]",
            "conf_label": rel_conf,
            "panel_title": (
                "Relative Entropy (relative_entropy, scaled 0–1) — "
                f"Observed Point Estimate (θ̂) vs. {rel_conf} Parametric Bootstrap CI ({method_lbl})"
            ),
        },
    }

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.16,
        subplot_titles=(
            PANEL_CONFIG["entropy"]["panel_title"],
            PANEL_CONFIG["relative_entropy"]["panel_title"],
        ),
    )

    all_k = sorted(ci_df[x_col].dropna().unique().tolist()) if x_col in ci_df.columns else []

    for metric in metrics:
        if metric not in PANEL_CONFIG:
            continue
        cfg = PANEL_CONFIG[metric]
        sub = ci_df[ci_df['metric'] == metric].dropna(subset=['theta_hat']).copy()
        if sub.empty:
            continue

        sub = sub.sort_values(x_col)
        x_vals = sub[x_col].tolist()
        lo_arr = pd.to_numeric(sub['ci_low'], errors='coerce').to_numpy(dtype=float)
        hi_arr = pd.to_numeric(sub['ci_high'], errors='coerce').to_numpy(dtype=float)
        ci_hover = _format_ci_hover_strings(lo_arr, hi_arr)
        m_conf = cfg["conf_label"]

        # High-contrast Parametric Bootstrap Percentile CI band (finite segments only)
        for x_seg, lo_seg, hi_seg in _iter_finite_ci_segments(sub, x_col):
            x_seg_list = x_seg.tolist()
            fig.add_trace(
                go.Scatter(
                    x=x_seg_list + x_seg_list[::-1],
                    y=hi_seg.tolist() + lo_seg.tolist()[::-1],
                    fill='toself',
                    fillcolor=_hex_to_rgba(cfg["color"], 0.30),
                    line=dict(color=_hex_to_rgba(cfg["color"], 0.85), width=1.5, dash='dash'),
                    showlegend=False,
                    hoverinfo='skip',
                ),
                row=cfg["row"],
                col=1,
            )

        # Observed sample point estimate line + markers
        trace_name = metric if meta["is_uniform"] else f"{metric} ({m_conf})"
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=sub['theta_hat'].tolist(),
                mode='lines+markers',
                name=trace_name,
                customdata=ci_hover,
                line=dict(color=cfg["color"], width=2.4),
                marker=dict(color=cfg["color"], size=9, symbol=cfg["symbol"]),
                hovertemplate=(
                    f'<b>{metric}</b><br>{xaxis_title}: %{{x}}'
                    '<br>Observed Point Estimate (θ̂): %{y:.3f}'
                    f'<br>{m_conf} Parametric Bootstrap CI ({method_lbl}): %{{customdata}}'
                    '<extra></extra>'
                ),
            ),
            row=cfg["row"],
            col=1,
        )

    fig.update_yaxes(title_text=PANEL_CONFIG["entropy"]["ylabel"], row=1, col=1)
    fig.update_yaxes(title_text=PANEL_CONFIG["relative_entropy"]["ylabel"], row=2, col=1)
    fig.update_xaxes(title_text=xaxis_title, row=2, col=1)
    if all_k:
        fig.update_xaxes(tickmode='array', tickvals=all_k, row=1, col=1)
        fig.update_xaxes(tickmode='array', tickvals=all_k, row=2, col=1)

    subtitle = _build_bootstrap_interpretation_note(
        meta, is_ic=False, is_entropy=True, quality_note=quality_note
    )
    legend_ci_desc = (
        f"{meta['conf_label']} Parametric Bootstrap CI ({method_lbl})"
        if meta["is_uniform"]
        else f"Mixed-Level Parametric Bootstrap CIs ({method_lbl})"
    )

    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>{subtitle}</sup>",
        ),
        height=height,
        width=width,
        template='plotly_white',
        hovermode='x unified',
        legend=dict(
            title=(
                'Metric<br>'
                '<sup>Solid line/marker: Observed point estimate (θ̂)<br>'
                f'Shaded band + dashed border: {legend_ci_desc}</sup>'
            ),
            font=dict(size=10),
        ),
    )

    return fig

def _calibration_with_ci_plotly(
    cal, title, height, width
) -> go.Figure:
    """Build Plotly calibration plot with CI."""
    x = cal['mean_predicted']
    y = cal['fraction_positive']
    lo = cal['ci_lower']
    hi = cal['ci_upper']

    traces = []

    # CI band
    traces.append(go.Scatter(
        x=np.concatenate([x, x[::-1]]),
        y=np.concatenate([hi, lo[::-1]]),
        fill='toself',
        fillcolor='rgba(42, 157, 143, 0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        name='95% CI',
        hoverinfo='skip',
    ))

    # Observed points + line
    traces.append(go.Scatter(
        x=x, y=y,
        mode='lines+markers',
        name='Observed',
        line=dict(color='#2a9d8f', width=2),
        marker=dict(color='#2a9d8f', size=7, symbol='circle'),
        hovertemplate=(
            'Predicted: %{x:.3f}<br>'
            'Observed: %{y:.3f}<extra></extra>'
        ),
    ))

    # Perfect calibration diagonal
    traces.append(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Perfect calibration',
        line=dict(color='grey', width=1.2, dash='dash'),
        hoverinfo='skip',
    ))

    layout = go.Layout(
        title=title,
        xaxis=dict(
            title='Mean Predicted Probability',
            range=[0, 1],
            tickformat='.1f',
        ),
        yaxis=dict(
            title='Observed Event Rate',
            range=[0, 1],
            tickformat='.1f',
        ),
        legend=dict(
            x=0.02, y=0.95,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='rgba(0,0,0,0.1)',
            borderwidth=1,
        ),
        height=height,
        width=width,
        template='plotly_white',
    )

    return go.Figure(data=traces, layout=layout)

# ============================================================================
# MATPLOTLIB BACKEND
# ============================================================================

def _time_series_matplotlib(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int
) -> plt.Figure:
    """Build Matplotlib time series plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    
    ax.plot(data[x_col], data[y_col], color=color, linewidth=2, marker='o', markersize=6)
    
    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    return fig


def _multi_line_matplotlib(
    data: pd.DataFrame,
    x_col: str,
    y_cols: List[str],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    colors: List[str],
    height: int,
    width: int
) -> plt.Figure:
    """Build Matplotlib multi-line plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    
    for i, col in enumerate(y_cols):
        ax.plot(
            data[x_col],
            data[col],
            color=colors[i % len(colors)],
            linewidth=2,
            marker='o',
            markersize=6,
            label=col
        )
    
    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    return fig


def _line_with_ci_matplotlib(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    ci_lower_col: str,
    ci_upper_col: str,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int
) -> plt.Figure:
    """Build Matplotlib line with confidence intervals."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    
    # Confidence interval band
    ax.fill_between(
        data[x_col],
        data[ci_lower_col],
        data[ci_upper_col],
        alpha=0.2,
        color=color
    )
    
    # Main line
    ax.plot(
        data[x_col],
        data[y_col],
        color=color,
        linewidth=2,
        marker='o',
        markersize=6
    )
    
    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    return fig

def _binned_residuals_matplotlib(
    bin_centers, mean_residuals, lower_bound, upper_bound,
    n_per_bin, title, xaxis_title, yaxis_title, color, height, width
) -> plt.Figure:
    """Build Matplotlib binned residual plot."""
    pts_x, pts_y, _, band_x, band_lo, band_hi = _prepare_binned_residual_arrays(
        bin_centers, mean_residuals, lower_bound, upper_bound, n_per_bin
    )

    fig, ax = plt.subplots(figsize=(width/100, height/100))

    # Faixa de confiança (somente bins finitos ordenados)
    if len(band_x) >= 2:
        ax.fill_between(
            band_x,
            band_lo,
            band_hi,
            alpha=0.15,
            color='#e76f51',
            label='±2 SE'
        )
    elif len(band_x) == 1:
        ax.vlines(
            band_x[0],
            band_lo[0],
            band_hi[0],
            color='#e76f51',
            linewidth=3,
            alpha=0.6,
            label='±2 SE'
        )

    # Linha zero
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.6)

    # Pontos
    ax.scatter(
        pts_x, pts_y,
        color=color, s=60, zorder=5, label='Bins'
    )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig

def _information_criteria_matplotlib(
    grid_results, metrics, x_col, title, xaxis_title, yaxis_title, height, width
) -> plt.Figure:
    """Build Matplotlib information criteria plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))

    colors = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261']
    markers = ['o', 's', 'D', '^', 'x']

    for i, metric in enumerate(metrics):
        ax.plot(
            grid_results[x_col],
            grid_results[metric],
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            linewidth=2,
            markersize=8,
            label=metric
        )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig

def grid_search_metric_plot(
    grid_results: pd.DataFrame,
    metrics: List[str],
    x_col: str = "n_clusters",
    convergence_col: Optional[str] = "converged",
    title: str = "Metric vs. Number of Clusters",
    xaxis_title: Optional[str] = None,
    yaxis_title: str = "Value",
    height: int = 500,
    width: int = 800,
    backend: str = "plotly"
):
    """
    Plot metric(s) from a grid search across the number of clusters.

    Optionally marks points by convergence status (o = converged,
    x = failed).

    Args:
        grid_results: DataFrame with grid search results.
        metrics: List of metric column names to plot.
        x_col: Column for x-axis (default: "n_clusters").
        convergence_col: Column indicating convergence. If None, no markers.
        title: Plot title.
        xaxis_title: X-axis label (defaults to x_col).
        yaxis_title: Y-axis label.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required columns not found or backend invalid.
    """
    if x_col not in grid_results.columns:
        raise ValueError(
            f"Column '{x_col}' not found in grid_results. "
            f"Available: {grid_results.columns.tolist()}"
        )

    metrics = [m for m in metrics if m in grid_results.columns]
    if not metrics:
        raise ValueError(
            f"None of the specified metrics found in grid_results. "
            f"Available: {grid_results.columns.tolist()}"
        )

    if backend == "plotly":
        return _grid_search_metric_plotly(
            grid_results, metrics, x_col, convergence_col, title,
            xaxis_title or x_col, yaxis_title, height, width
        )
    elif backend == "matplotlib":
        return _grid_search_metric_plot_matplotlib(
            grid_results, metrics, x_col, convergence_col, title,
            xaxis_title or x_col, yaxis_title, height, width
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: {backend}"
        )


def _grid_search_metric_plotly(
    grid_results, metrics, x_col, convergence_col, title,
    xaxis_title, yaxis_title, height, width
) -> go.Figure:
    """
    Build Plotly grid search metric plot with convergence markers.

    Uses distinct colors AND shapes per metric for colorblind and
    black-and-white printing accessibility.
    Converged points: filled marker. Non-converged: open/x marker.
    """
    fig = go.Figure()

    # Distinct colors AND shapes per metric (colorblind + B&W safe)
    COLORS = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261', '#8338ec']
    SHAPES_CONV  = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'star']
    SHAPES_FAIL  = ['circle-open', 'square-open', 'diamond-open',
                    'triangle-up-open', 'x', 'star-open']

    for i, metric in enumerate(metrics):
        color       = COLORS[i % len(COLORS)]
        shape_conv  = SHAPES_CONV[i % len(SHAPES_CONV)]
        shape_fail  = SHAPES_FAIL[i % len(SHAPES_FAIL)]

        fig.add_trace(go.Scatter(
            x=grid_results[x_col],
            y=grid_results[metric],
            mode='lines',
            name=metric,
            line=dict(color=color, width=2),
            showlegend=True,
            hovertemplate=(
                f'{metric}<br>{x_col}: %{{x}}<br>Value: %{{y:.2f}}'
                '<extra></extra>'
            )
        ))

        if convergence_col and convergence_col in grid_results.columns:
            conv_series    = grid_results[convergence_col].astype(str).str.lower()
            conv_true_mask = conv_series.isin(['true', '1', 'yes'])
            conv_false_mask = ~conv_true_mask

            if conv_true_mask.any():
                fig.add_trace(go.Scatter(
                    x=grid_results.loc[conv_true_mask, x_col],
                    y=grid_results.loc[conv_true_mask, metric],
                    mode='markers',
                    marker=dict(color=color, size=10, symbol=shape_conv),
                    name=f'{metric} ✓',
                    showlegend=True,
                    hovertemplate=(
                        f'{metric} — converged<br>{x_col}: %{{x}}'
                        '<br>Value: %{{y:.2f}}<extra></extra>'
                    )
                ))

            if conv_false_mask.any():
                fig.add_trace(go.Scatter(
                    x=grid_results.loc[conv_false_mask, x_col],
                    y=grid_results.loc[conv_false_mask, metric],
                    mode='markers',
                    marker=dict(color=color, size=10, symbol=shape_fail),
                    name=f'{metric} ✗',
                    showlegend=True,
                    hovertemplate=(
                        f'{metric} — failed to converge<br>{x_col}: %{{x}}'
                        '<br>Value: %{{y:.2f}}<extra></extra>'
                    )
                ))
        else:
            fig.add_trace(go.Scatter(
                x=grid_results[x_col],
                y=grid_results[metric],
                mode='markers',
                marker=dict(color=color, size=8, symbol=shape_conv),
                showlegend=False,
                hoverinfo='skip'
            ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white',
        hovermode='x unified',
        legend=dict(
            title='Metric  ✓=converged  ✗=failed',
            font=dict(size=10),
        )
    )

    return fig


def _grid_search_metric_plot_matplotlib(
    grid_results, metrics, x_col, convergence_col, title,
    xaxis_title, yaxis_title, height, width
) -> plt.Figure:
    """Build Matplotlib grid search metric plot with convergence markers."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))

    COLORS  = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261', '#8338ec']
    MARKERS = ['o', 's', 'D', '^', 'P', '*']   # distinct shapes per metric

    for i, metric in enumerate(metrics):
        color  = COLORS[i % len(COLORS)]
        marker = MARKERS[i % len(MARKERS)]

        ax.plot(
            grid_results[x_col],
            grid_results[metric],
            color=color,
            linewidth=2,
            label=metric,
        )

        if convergence_col and convergence_col in grid_results.columns:
            conv_series     = grid_results[convergence_col].astype(str).str.lower()
            conv_true_mask  = conv_series.isin(['true', '1', 'yes'])
            conv_false_mask = ~conv_true_mask

            ax.scatter(
                grid_results.loc[conv_true_mask, x_col],
                grid_results.loc[conv_true_mask, metric],
                color=color, s=80, marker=marker, zorder=5,
                label=f'{metric} (converged)',
            )
            ax.scatter(
                grid_results.loc[conv_false_mask, x_col],
                grid_results.loc[conv_false_mask, metric],
                facecolors='none', edgecolors=color, s=80,
                marker=marker, zorder=5,
                label=f'{metric} (failed)',
            )
        else:
            ax.scatter(
                grid_results[x_col],
                grid_results[metric],
                color=color, s=50, marker=marker, zorder=5,
            )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig

def _bootstrap_ci_matplotlib(
    df, title, xaxis_title, yaxis_title, color, height, width,
    theta_col, lower_col, upper_col, x_col,
    metric: Optional[str] = None,
    conf_label: str = "95%",
    quantile_range: str = "2.5th–97.5th",
    method_label: str = "Percentile",
    is_ic: bool = False,
    quality_note: str = "",
) -> plt.Figure:
    """Build Matplotlib single-metric bootstrap percentile CI plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))

    ci_segments = _iter_finite_ci_segments(df, x_col, lower_col, upper_col)
    for seg_idx, (x_seg, lo_seg, hi_seg) in enumerate(ci_segments):
        lbl = f'{conf_label} {method_label} CI' if seg_idx == 0 else '_nolegend_'
        if len(x_seg) >= 2:
            ax.fill_between(
                x_seg, lo_seg, hi_seg,
                alpha=0.25, color=color, label=lbl
            )
        else:
            ax.vlines(
                x_seg[0], lo_seg[0], hi_seg[0],
                color=color, linewidth=3, alpha=0.5, label=lbl
            )
    ax.plot(
        df[x_col], df[theta_col],
        'o-', color=color, linewidth=2, markersize=8, label='Observed'
    )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    meta = {
        "is_uniform": True,
        "conf_label": conf_label,
        "quantile_range": quantile_range,
        "method_label": method_label,
    }
    footnote = _build_bootstrap_footnote(
        meta, is_ic=is_ic, is_entropy=(metric in {"entropy", "relative_entropy"}),
        quality_note=quality_note,
    )
    fig.text(
        0.5, 0.01, footnote,
        ha="center", va="bottom", fontsize=7.5, style="italic", color="#333333",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


def _selection_rate_plot_matplotlib(
    df, metrics, x_col, title, xaxis_title, yaxis_title, height, width
) -> plt.Figure:
    """Build Matplotlib selection rate plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))

    colors = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261', '#8a5a44']

    for i, metric in enumerate(metrics):
        ax.plot(
            df[x_col], df[metric],
            marker='o', color=colors[i % len(colors)],
            linewidth=2, markersize=8, label=metric
        )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig

def _bootstrap_metrics_ci_matplotlib(
    ci_df, x_col, metrics, title, xaxis_title, height, width,
    yaxis_title: str = "Value",
    meta: Optional[dict] = None,
    is_ic: bool = False,
    quality_note: str = "",
) -> plt.Figure:
    """Build Matplotlib consolidated bootstrap CI plot with high-contrast percentile bands and dynamic confidence-level labeling."""
    COLORS  = ['#2a9d8f', '#e76f51', '#264653', '#d97706', '#d95f02', '#8338ec']
    MARKERS = ['o', 's', 'D', '^', 'P', '*']

    if meta is None:
        meta = _resolve_ci_confidence_meta(ci_df, metrics=metrics)

    fig, ax = plt.subplots(figsize=(width / 100, height / 100))

    all_k = sorted(ci_df[x_col].dropna().unique().tolist()) if x_col in ci_df.columns else []

    for i, metric in enumerate(metrics):
        sub = ci_df[ci_df['metric'] == metric].dropna(subset=['theta_hat']).copy()
        if sub.empty:
            continue

        sub    = sub.sort_values(x_col)
        color  = COLORS[i % len(COLORS)]
        marker = MARKERS[i % len(MARKERS)]
        m_meta = meta["per_metric"].get(metric, {
            "conf_label": meta["conf_label"],
            "method_label": meta["method_label"],
        })
        m_conf = m_meta["conf_label"]
        m_method = m_meta["method_label"]

        # 1. Observed sample point estimate line + markers (plotted first so ax.get_lines() starts with theta_hat)
        line_label = metric if meta["is_uniform"] else f"{metric} ({m_conf})"
        ax.plot(
            sub[x_col], sub['theta_hat'],
            color=color, linewidth=2.2, marker=marker,
            markersize=7, zorder=4, label=line_label,
        )
        # 2. High-contrast Parametric Bootstrap Percentile CI shaded band + dashed boundaries (finite segments only)
        ci_segments = _iter_finite_ci_segments(sub, x_col)
        for seg_idx, (x_seg, lo_seg, hi_seg) in enumerate(ci_segments):
            band_label = (
                f"{metric} — {m_conf} Parametric Bootstrap CI ({m_method})"
                if seg_idx == 0 else "_nolegend_"
            )
            ax.fill_between(
                x_seg, lo_seg, hi_seg,
                alpha=0.30, facecolor=color, edgecolor=color,
                linewidth=1.3, linestyle='--', zorder=2,
                label=band_label,
            )
            if len(x_seg) >= 2:
                ax.plot(
                    x_seg, lo_seg,
                    color=color, linewidth=1.2, linestyle='--', alpha=0.85,
                    zorder=3, label=f"_{metric}_ci_low",
                )
                ax.plot(
                    x_seg, hi_seg,
                    color=color, linewidth=1.2, linestyle='--', alpha=0.85,
                    zorder=3, label=f"_{metric}_ci_high",
                )
            elif hi_seg[0] > lo_seg[0]:
                ax.vlines(
                    x_seg[0], lo_seg[0], hi_seg[0],
                    color=color, linewidth=1.5, linestyle='--', alpha=0.85,
                    zorder=3,
                )

    if all_k:
        ax.set_xticks(all_k)
    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ci_phrase = (
        f"{meta['conf_label']} Parametric Bootstrap CI, {meta['method_label']}"
        if meta["is_uniform"]
        else f"Mixed-Level Parametric Bootstrap CIs, {meta['method_label']}"
    )
    legend_ci_phrase = (
        f"{meta['conf_label']} Parametric Bootstrap CI ({meta['method_label']})"
        if meta["is_uniform"]
        else f"Mixed-Level Parametric Bootstrap CIs ({meta['method_label']})"
    )
    ax.set_title(
        f"{title}\n"
        f"(Solid line + marker = Observed sample point estimate θ̂; "
        f"Shaded band + dashed bounds = {ci_phrase})",
        fontsize=10.5,
    )
    ax.legend(
        title=f"Metric: Observed Point Estimate (θ̂) vs. {legend_ci_phrase}",
        title_fontsize=8.5,
        fontsize=8,
        loc="best",
    )
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    footnote = _build_bootstrap_footnote(
        meta, is_ic=is_ic, is_entropy=False, quality_note=quality_note
    )
    fig.text(
        0.5,
        0.01,
        footnote,
        ha="center",
        va="bottom",
        fontsize=7.5,
        style="italic",
        color="#333333",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


def _bootstrap_metrics_entropy_matplotlib(
    ci_df, x_col, metrics, title, xaxis_title, height, width,
    meta: Optional[dict] = None,
    quality_note: str = "",
) -> plt.Figure:
    """Build two-panel Matplotlib figure for entropy and relative_entropy with independent Y-axes."""
    if meta is None:
        meta = _resolve_ci_confidence_meta(ci_df, metrics=metrics)

    ent_conf = meta["per_metric"].get("entropy", meta)["conf_label"]
    rel_conf = meta["per_metric"].get("relative_entropy", meta)["conf_label"]
    method_lbl = meta["method_label"]

    PANEL_CONFIG = [
        (
            "entropy",
            "#d95f02",
            "P",
            "Absolute Entropy (entropy)",
            ent_conf,
            f"Absolute Shannon Entropy (entropy) — Observed Point Estimate (θ̂) vs. {ent_conf} Parametric Bootstrap CI ({method_lbl})",
        ),
        (
            "relative_entropy",
            "#8338ec",
            "*",
            "Relative Entropy (relative_entropy) [0–1]",
            rel_conf,
            f"Relative Entropy (relative_entropy, scaled 0–1) — Observed Point Estimate (θ̂) vs. {rel_conf} Parametric Bootstrap CI ({method_lbl})",
        ),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(width / 100, height / 100), sharex=True)
    all_k = sorted(ci_df[x_col].dropna().unique().tolist()) if x_col in ci_df.columns else []

    for ax, (metric, color, marker, ylabel, m_conf, panel_title) in zip(axes, PANEL_CONFIG):
        if metric in metrics:
            sub = ci_df[ci_df['metric'] == metric].dropna(subset=['theta_hat']).copy()
            if not sub.empty:
                sub = sub.sort_values(x_col)
                # 1. Observed sample point estimate line + markers (plotted first so ax.get_lines()[0] is theta_hat)
                ax.plot(
                    sub[x_col], sub['theta_hat'],
                    color=color, linewidth=2.2, marker=marker,
                    markersize=7, zorder=4, label=metric,
                )
                # 2. High-contrast Parametric Bootstrap Percentile CI shaded band + dashed boundaries (finite segments only)
                ci_segments = _iter_finite_ci_segments(sub, x_col)
                for seg_idx, (x_seg, lo_seg, hi_seg) in enumerate(ci_segments):
                    band_label = (
                        f"{metric} — {m_conf} Parametric Bootstrap CI ({method_lbl})"
                        if seg_idx == 0 else "_nolegend_"
                    )
                    ax.fill_between(
                        x_seg, lo_seg, hi_seg,
                        alpha=0.30, facecolor=color, edgecolor=color,
                        linewidth=1.3, linestyle='--', zorder=2,
                        label=band_label,
                    )
                    if len(x_seg) >= 2:
                        ax.plot(
                            x_seg, lo_seg,
                            color=color, linewidth=1.2, linestyle='--', alpha=0.85,
                            zorder=3, label=f"_{metric}_ci_low",
                        )
                        ax.plot(
                            x_seg, hi_seg,
                            color=color, linewidth=1.2, linestyle='--', alpha=0.85,
                            zorder=3, label=f"_{metric}_ci_high",
                        )
                    elif hi_seg[0] > lo_seg[0]:
                        ax.vlines(
                            x_seg[0], lo_seg[0], hi_seg[0],
                            color=color, linewidth=1.5, linestyle='--', alpha=0.85,
                            zorder=3,
                        )
                ax.legend(
                    title=f"Observed Point Estimate (θ̂) vs. {m_conf} Parametric Bootstrap CI ({method_lbl})",
                    title_fontsize=8,
                    loc='best',
                    fontsize=8,
                )

        ax.set_ylabel(ylabel)
        ax.set_title(panel_title, fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    if all_k:
        axes[-1].set_xticks(all_k)
        if len(all_k) > 1:
            pad = 0.25
            axes[-1].set_xlim(min(all_k) - pad, max(all_k) + pad)
    axes[-1].set_xlabel(xaxis_title)
    fig.suptitle(title, fontsize=11.5)
    footnote = _build_bootstrap_footnote(
        meta, is_ic=False, is_entropy=True, quality_note=quality_note
    )
    fig.text(
        0.5,
        0.01,
        footnote,
        ha="center",
        va="bottom",
        fontsize=7.5,
        style="italic",
        color="#333333",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    return fig

def _calibration_with_ci_matplotlib(
    cal, title, height, width
) -> plt.Figure:
    """Build Matplotlib calibration plot with CI."""
    x  = cal['mean_predicted']
    y  = cal['fraction_positive']
    lo = cal['ci_lower']
    hi = cal['ci_upper']

    fig, ax = plt.subplots(figsize=(width / 100, height / 100))

    ax.fill_between(x, lo, hi, alpha=0.15, color='#2a9d8f', label='95% CI')
    ax.plot(x, y, color='#2a9d8f', lw=2, marker='o', markersize=6,
            label='Observed')
    ax.plot([0, 1], [0, 1], color='grey', lw=1.2, linestyle='--',
            label='Perfect calibration')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Observed Event Rate')
    ax.set_title(title)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig