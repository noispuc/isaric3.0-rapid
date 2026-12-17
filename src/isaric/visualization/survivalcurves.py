"""
Survival curve visualization for the RAPID methodology.

This module provides functions to generate survival curves (Step 6.3
of the RAPID methodology). Survival curves display the probability of
surviving past a certain time using the Kaplan-Meier estimator.

Backends:
- plotly: Interactive figures for notebook display (default).
- matplotlib: Static figures for report export (PNG, PDF).

Techniques:
- kaplan_meier_curve: Plot survival curve from lifelines KMF.
- compare_survival_curves: Compare survival between groups.
- baseline_survival_curve: Plot baseline survival from Cox model.
- log_minus_log_plot: Visual PH diagnostic plotting -ln(-ln(S(t))) vs time.
- cox_snell_residuals_plot: Goodness-of-fit diagnostic via Nelson-Aalen on Cox-Snell residuals.
- dfbeta_plot: Per-covariate observation influence diagnostic (delta_beta).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from lifelines import KaplanMeierFitter, NelsonAalenFitter


def _hex_to_rgba(color: str, alpha: float = 0.15) -> str:
    """Convert hex color (e.g. '#2a9d8f') to rgba string with given alpha."""
    if isinstance(color, str) and color.startswith('#') and len(color) == 7:
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        return f"rgba({r}, {g}, {b}, {alpha})"
    return f"rgba(42, 157, 143, {alpha})"


def _step_post_xy(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expand right-continuous step coordinates (where='post' / shape='hv') into
    explicit axis-aligned vertices for filled confidence-band polygons.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    n = len(x_arr)
    if n <= 1:
        return x_arr, y_arr
    sx = np.empty(2 * n - 1, dtype=float)
    sy = np.empty(2 * n - 1, dtype=float)
    sx[0] = x_arr[0]
    sx[1::2] = x_arr[1:]
    sx[2::2] = x_arr[1:]
    sy[0::2] = y_arr
    sy[1::2] = y_arr[:-1]
    return sx, sy


def _default_risk_table_ticks(kmf_dict: Dict[str, KaplanMeierFitter]) -> List[float]:
    """Generate clean, deterministic time ticks shared across KM plots and risk tables."""
    max_times = [
        float(kmf.event_table.index.max())
        for kmf in kmf_dict.values()
        if hasattr(kmf, 'event_table') and not kmf.event_table.empty
    ]
    if not max_times:
        return [0.0]
    max_time = max(max_times)
    if max_time <= 0.0:
        return [0.0]

    locator = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
    raw_ticks = locator.tick_values(0.0, max_time)
    ticks = [float(t) for t in raw_ticks if 0.0 <= t <= max_time + 1e-12]
    if not ticks or ticks[0] > 1e-12:
        ticks.insert(0, 0.0)
    if len(ticks) < 2:
        ticks = [float(t) for t in np.linspace(0.0, max_time, 5)]
    return ticks


def _format_tick_label(val: float) -> str:
    """Format numeric time tick cleanly without trailing '.0' for integers."""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.1f}"


def _format_logrank_p(p_value: Optional[float]) -> Optional[str]:
    """Format log-rank p-value for plot title annotation."""
    if p_value is None:
        return None
    try:
        pval = float(p_value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(pval):
        return None
    return f"{pval:.2e}" if pval < 0.001 else f"{pval:.4f}"


def compute_at_risk_table(
    kmf_dict: Dict[str, KaplanMeierFitter],
    time_points: Optional[List[float]] = None,
    at_risk_count_from_start_of_period: bool = False,
) -> pd.DataFrame:
    """
    Compute Kaplan-Meier At risk, Censored, and Events counts from fitted
    KaplanMeierFitter.event_table without refitting or modifying models.

    Counting convention (default ``at_risk_count_from_start_of_period=False``,
    consistent with lifelines.plotting.add_at_risk_counts and KMunicate,
    Morris et al., BMJ Open 2019):
    - ``At risk``: subjects still at risk immediately *after* time t
      (``at_risk - removed`` at the last event time <= t, i.e. T_i > t).
    - ``Censored``: cumulative number censored at or before time t.
    - ``Events``: cumulative number of observed events at or before time t.
    Under this end-of-period convention, ``At risk + Censored + Events == N``
    holds at every time point t (including t = 0) for standard right-censored
    follow-up where all subjects enter at t = 0 (without delayed entry). For
    delayed-entry (left-truncated) data, the sum equals the cumulative number
    of subjects entered by time t, which may be less than the final sample size.

    When ``at_risk_count_from_start_of_period=True``, ``At risk`` reports the
    count entering the last event time <= t before removals at t.

    Args:
        kmf_dict: Mapping of group label -> fitted KaplanMeierFitter.
        time_points: Time ticks at which to evaluate counts. Auto-generated
            when None.
        at_risk_count_from_start_of_period: See convention above (default False).

    Returns:
        DataFrame with MultiIndex (Group, Metric) where Metric cycles over
        ['At risk', 'Censored', 'Events'] and columns equal to float time_points.
    """
    if time_points is None:
        ticks = _default_risk_table_ticks(kmf_dict)
    else:
        ticks = [float(t) for t in time_points]

    rows = []
    index_tuples = []

    for label, kmf in kmf_dict.items():
        et = kmf.event_table
        at_risk_vals = []
        censored_vals = []
        events_vals = []

        first_at_risk = int(et['at_risk'].iloc[0]) if not et.empty else 0
        min_et_time = float(et.index.min()) if not et.empty else 0.0

        for tick in ticks:
            sub = et.loc[:tick]
            if sub.empty:
                at_risk_vals.append(first_at_risk if tick < min_et_time else 0)
                censored_vals.append(0)
                events_vals.append(0)
            else:
                if at_risk_count_from_start_of_period:
                    ar = int(sub['at_risk'].iloc[-1])
                else:
                    ar = int(sub['at_risk'].iloc[-1] - sub['removed'].iloc[-1])
                at_risk_vals.append(ar)
                censored_vals.append(int(sub['censored'].sum()))
                events_vals.append(int(sub['observed'].sum()))

        index_tuples.extend([
            (str(label), 'At risk'),
            (str(label), 'Censored'),
            (str(label), 'Events'),
        ])
        rows.extend([at_risk_vals, censored_vals, events_vals])

    return pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_tuples(index_tuples, names=['Group', 'Metric']),
        columns=ticks,
        dtype=int,
    )


def kaplan_meier_curve(
    data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    title: str = "Kaplan-Meier Survival Curve",
    xaxis_title: str = "Time",
    yaxis_title: str = "Survival Probability",
    color: str = '#2a9d8f',
    height: int = 500,
    width: int = 700,
    backend: str = "plotly",
    kmf: Optional[KaplanMeierFitter] = None,
    show_risk_table: bool = True,
    risk_table_times: Optional[List[float]] = None,
    at_risk_count_from_start_of_period: bool = False,
):
    """
    Generate a Kaplan-Meier survival curve with step-function 95% confidence
    interval and optional KMunicate at-risk table.

    When kmf is provided (pre-fitted KaplanMeierFitter), it is used
    directly without refitting. When kmf is None, the model is fitted
    from data using duration_var and event_var.

    Args:
        data: Input DataFrame.
        duration_var: Time-to-event column.
        event_var: Event indicator column (1=event, 0=censored).
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        color: Line color (hex).
        height: Figure height in pixels (main survival panel).
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".
        kmf: Optional pre-fitted KaplanMeierFitter. When provided,
            data, duration_var and event_var are not used for fitting.
        show_risk_table: If True (default), display At risk / Censored / Events
            table aligned underneath the time axis.
        risk_table_times: Optional explicit time ticks for the risk table.
        at_risk_count_from_start_of_period: Counting convention passed to
            compute_at_risk_table (default False = KMunicate / lifelines end-of-period).

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required columns are not found or backend invalid.
    """
    if kmf is None:
        for col in [duration_var, event_var]:
            if col not in data.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")
        kmf = KaplanMeierFitter()
        kmf.fit(
            data[duration_var],
            event_observed=data[event_var]
        )

    risk_table = (
        compute_at_risk_table(
            {"Overall": kmf},
            time_points=risk_table_times,
            at_risk_count_from_start_of_period=at_risk_count_from_start_of_period,
        )
        if show_risk_table
        else None
    )

    if backend == "plotly":
        return _kaplan_meier_plotly(
            kmf=kmf,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            color=color,
            height=height,
            width=width,
            risk_table=risk_table,
        )
    elif backend == "matplotlib":
        return _kaplan_meier_matplotlib(
            kmf=kmf,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            color=color,
            height=height,
            width=width,
            risk_table=risk_table,
        )
    else:
        raise ValueError(
            f"backend must be 'plotly' or 'matplotlib'. Received: {backend}"
        )


def compare_survival_curves(
    data: pd.DataFrame,
    duration_var: str,
    event_var: str,
    group_col: str,
    group_values: Optional[List[str]] = None,
    title: str = "Survival Curves by Group",
    xaxis_title: str = "Time",
    yaxis_title: str = "Survival Probability",
    colors: Optional[List[str]] = None,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly",
    kmf_dict: Optional[dict] = None,
    show_ci: bool = True,
    show_risk_table: bool = True,
    risk_table_times: Optional[List[float]] = None,
    at_risk_count_from_start_of_period: bool = False,
    logrank_p_value: Optional[float] = None,
):
    """
    Compare survival curves between multiple groups with step-function 95% CIs,
    optional KMunicate at-risk table, and optional log-rank p-value annotation.

    Plots Kaplan-Meier step curves for each subgroup to compare survival.
    When kmf_dict is provided (mapping group label to pre-fitted
    KaplanMeierFitter), it is plotted directly without refitting.

    Args:
        data: Input DataFrame.
        duration_var: Time-to-event column.
        event_var: Event indicator column.
        group_col: Column defining groups to compare.
        group_values: List of group values to include (None = all).
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        colors: List of line colors.
        height: Figure height in pixels (main survival panel).
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".
        kmf_dict: Optional dict of {label: fitted KaplanMeierFitter}.
        show_ci: If True (default), render right-continuous step 95% CI bands
            from each fitted KaplanMeierFitter.confidence_interval_.
        show_risk_table: If True (default), display per-group At risk / Censored
            / Events table aligned underneath the time axis.
        risk_table_times: Optional explicit time ticks for the risk table.
        at_risk_count_from_start_of_period: Counting convention passed to
            compute_at_risk_table (default False = KMunicate / lifelines end-of-period).
        logrank_p_value: Optional pre-computed log-rank p-value to annotate.

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If required columns are not found or backend invalid.
    """
    if colors is None:
        colors = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261']

    if kmf_dict is None:
        for col in [duration_var, event_var, group_col]:
            if col not in data.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")

        if group_values is None:
            group_values = sorted(
                data[group_col].dropna().unique().tolist(),
                key=lambda x: str(x),
            )

        # Fit an independent KaplanMeierFitter instance per group
        kmf_dict = {}
        for group in group_values:
            group_data = data[data[group_col] == group]
            if len(group_data) > 0:
                kmf = KaplanMeierFitter()
                kmf.fit(
                    group_data[duration_var],
                    event_observed=group_data[event_var],
                    label=str(group)
                )
                kmf_dict[str(group)] = kmf

    p_str = _format_logrank_p(logrank_p_value)
    effective_title = (
        f"{title} (Log-rank p = {p_str})" if p_str is not None else title
    )

    risk_table = (
        compute_at_risk_table(
            kmf_dict,
            time_points=risk_table_times,
            at_risk_count_from_start_of_period=at_risk_count_from_start_of_period,
        )
        if show_risk_table and kmf_dict
        else None
    )

    if backend == "plotly":
        return _compare_survival_plotly(
            kmf_dict=kmf_dict,
            title=effective_title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            colors=colors,
            height=height,
            width=width,
            show_ci=show_ci,
            risk_table=risk_table,
        )
    elif backend == "matplotlib":
        return _compare_survival_matplotlib(
            kmf_dict=kmf_dict,
            title=effective_title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            colors=colors,
            height=height,
            width=width,
            show_ci=show_ci,
            risk_table=risk_table,
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def baseline_survival_curve(
    fitted_model,
    title: str = "Baseline Survival Curve (Cox Model)",
    xaxis_title: str = "Time",
    yaxis_title: str = "Survival Probability",
    color: str = '#2a9d8f',
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Plot the baseline survival function from a fitted Cox model.

    Args:
        fitted_model: Fitted lifelines CoxPHFitter.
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
        ValueError: If model does not have baseline_survival_ or backend invalid.
    """
    if not hasattr(fitted_model, 'baseline_survival_'):
        raise ValueError(
            "Fitted model does not have baseline_survival_ attribute."
        )

    survival_func = fitted_model.baseline_survival_

    if backend == "plotly":
        return _baseline_survival_plotly(
            survival_func=survival_func,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            color=color,
            height=height,
            width=width
        )
    elif backend == "matplotlib":
        return _baseline_survival_matplotlib(
            survival_func=survival_func,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            color=color,
            height=height,
            width=width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


# ============================================================================
# PLOTLY BACKEND
# ============================================================================

def _add_plotly_step_ci_trace(
    fig: go.Figure,
    kmf: KaplanMeierFitter,
    color: str,
    name: str,
    row: Optional[int] = None,
    col: Optional[int] = None,
    showlegend: bool = True,
) -> None:
    """Add right-continuous step-function 95% CI band from fitted kmf."""
    if not (hasattr(kmf, 'confidence_interval_') and kmf.confidence_interval_ is not None):
        return
    ci = kmf.confidence_interval_
    if ci.empty or ci.shape[1] < 2:
        return
    ci_t = ci.index.to_numpy(dtype=float)
    ci_lo = ci.iloc[:, 0].to_numpy(dtype=float)
    ci_hi = ci.iloc[:, 1].to_numpy(dtype=float)

    sx_hi, sy_hi = _step_post_xy(ci_t, ci_hi)
    sx_lo, sy_lo = _step_post_xy(ci_t, ci_lo)
    if len(sx_hi) == 0 or len(sx_lo) == 0:
        return

    trace = go.Scatter(
        x=np.concatenate([sx_hi, sx_lo[::-1]]),
        y=np.concatenate([sy_hi, sy_lo[::-1]]),
        fill='toself',
        fillcolor=_hex_to_rgba(color, alpha=0.15),
        line=dict(color='rgba(255,255,255,0)', width=0),
        name=name,
        showlegend=showlegend,
        hoverinfo='skip',
    )
    if row is not None and col is not None:
        fig.add_trace(trace, row=row, col=col)
    else:
        fig.add_trace(trace)


def _build_risk_table_layout_rows(
    risk_table: pd.DataFrame,
    include_group_headers: bool,
) -> Tuple[List[str], List[Optional[Tuple[str, str]]]]:
    """
    Build ordered display row labels and (group, metric) keys from top to bottom.
    """
    groups = list(dict.fromkeys(risk_table.index.get_level_values('Group')))
    row_labels: List[str] = []
    row_keys: List[Optional[Tuple[str, str]]] = []
    for g_idx, grp in enumerate(groups):
        if include_group_headers:
            if g_idx > 0:
                row_labels.append("")
                row_keys.append(None)
            row_labels.append(str(grp))
            row_keys.append(None)
        for metric in ('At risk', 'Censored', 'Events'):
            row_labels.append(f"  {metric}" if include_group_headers else metric)
            row_keys.append((grp, metric))
    return row_labels, row_keys


def _add_plotly_risk_table(
    fig: go.Figure,
    risk_table: pd.DataFrame,
    include_group_headers: bool,
    xaxis_title: str,
    max_time: float,
) -> Tuple[int, int]:
    """Populate row=2 of a 2-row Plotly figure with aligned at-risk counts."""
    ticks = [float(t) for t in risk_table.columns]
    tick_labels = [_format_tick_label(t) for t in ticks]
    row_labels, row_keys = _build_risk_table_layout_rows(
        risk_table, include_group_headers=include_group_headers
    )
    n_rows = len(row_labels)

    xs: List[float] = []
    ys: List[int] = []
    texts: List[str] = []
    for y_idx, key in enumerate(row_keys):
        if key is None:
            continue
        grp, metric = key
        for tick in ticks:
            xs.append(tick)
            ys.append(y_idx)
            texts.append(str(int(risk_table.loc[(grp, metric), tick])))

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            text=texts,
            mode='text',
            textposition='middle center',
            textfont=dict(size=11, color='#222222'),
            name='At-risk table',
            showlegend=False,
            hoverinfo='skip',
        ),
        row=2,
        col=1,
    )

    x_pad = max(max_time * 0.04, 0.5) if max_time > 0 else 0.5
    x_range = [-x_pad, max_time + x_pad]

    fig.update_xaxes(
        tickmode='array',
        tickvals=ticks,
        ticktext=tick_labels,
        range=x_range,
        showticklabels=True,
        title_text=xaxis_title,
        row=1,
        col=1,
    )
    fig.update_xaxes(
        tickmode='array',
        tickvals=ticks,
        range=x_range,
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        row=2,
        col=1,
    )
    display_y_labels = [
        f"<b>{lbl}</b>" if (lbl and key is None) else lbl
        for lbl, key in zip(row_labels, row_keys)
    ]
    fig.update_yaxes(
        tickmode='array',
        tickvals=list(range(n_rows)),
        ticktext=display_y_labels,
        range=[n_rows - 0.4, -0.6],
        showgrid=False,
        zeroline=False,
        row=2,
        col=1,
    )

    max_lbl_len = max((len(lbl) for lbl in row_labels), default=8)
    left_margin = max(95, min(220, max_lbl_len * 7 + 25))
    extra_height = 55 + n_rows * 24
    return left_margin, extra_height


def _kaplan_meier_plotly(
    kmf: KaplanMeierFitter,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int,
    risk_table: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Build Plotly Kaplan-Meier curve with step-function 95% CI and optional risk table."""
    sf = kmf.survival_function_
    times = sf.index.to_numpy(dtype=float)
    surv = sf.iloc[:, 0].to_numpy(dtype=float)
    max_time = float(times.max()) if len(times) > 0 else 0.0

    if risk_table is not None:
        row_labels, _ = _build_risk_table_layout_rows(risk_table, include_group_headers=False)
        table_px = 55 + len(row_labels) * 24
        total_height = height + table_px
        main_frac = height / total_height
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.14,
            row_heights=[main_frac, 1.0 - main_frac],
        )
        _add_plotly_step_ci_trace(
            fig, kmf, color=color, name='95% CI', row=1, col=1, showlegend=True
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=surv,
                mode='lines',
                line=dict(color=color, width=2, shape='hv'),
                name='Survival',
                hovertemplate='Time: %{x:.1f}<br>Survival: %{y:.3f}<extra></extra>',
            ),
            row=1,
            col=1,
        )
        left_margin, _ = _add_plotly_risk_table(
            fig,
            risk_table=risk_table,
            include_group_headers=False,
            xaxis_title=xaxis_title,
            max_time=max_time,
        )
        fig.update_yaxes(title_text=yaxis_title, range=[0, 1.02], row=1, col=1)
        fig.update_layout(
            title=title,
            height=total_height,
            width=width,
            margin=dict(l=left_margin, r=30, t=60, b=30),
            template='plotly_white',
        )
        return fig

    fig = go.Figure()
    _add_plotly_step_ci_trace(fig, kmf, color=color, name='95% CI', showlegend=True)
    fig.add_trace(go.Scatter(
        x=times,
        y=surv,
        mode='lines',
        line=dict(color=color, width=2, shape='hv'),
        name='Survival',
        hovertemplate='Time: %{x:.1f}<br>Survival: %{y:.3f}<extra></extra>',
    ))
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        yaxis=dict(range=[0, 1.02]),
        height=height,
        width=width,
        template='plotly_white',
    )
    return fig


def _compare_survival_plotly(
    kmf_dict: dict,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    colors: List[str],
    height: int,
    width: int,
    show_ci: bool = True,
    risk_table: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Build Plotly comparison survival curves with step-function CIs and optional risk table."""
    max_time = max(
        (float(kmf.survival_function_.index.max()) for kmf in kmf_dict.values()),
        default=0.0,
    )

    if risk_table is not None:
        row_labels, _ = _build_risk_table_layout_rows(risk_table, include_group_headers=True)
        table_px = 55 + len(row_labels) * 24
        total_height = height + table_px
        main_frac = height / total_height
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.14,
            row_heights=[main_frac, 1.0 - main_frac],
        )
        for i, (label, kmf) in enumerate(kmf_dict.items()):
            color = colors[i % len(colors)]
            if show_ci:
                _add_plotly_step_ci_trace(
                    fig,
                    kmf,
                    color=color,
                    name=f"{label} (95% CI)",
                    row=1,
                    col=1,
                    showlegend=False,
                )
            fig.add_trace(
                go.Scatter(
                    x=kmf.survival_function_.index.to_numpy(dtype=float),
                    y=kmf.survival_function_.iloc[:, 0].to_numpy(dtype=float),
                    mode='lines',
                    line=dict(color=color, width=2, shape='hv'),
                    name=str(label),
                    hovertemplate=(
                        f'Group: {label}<br>Time: %{{x:.1f}}'
                        f'<br>Survival: %{{y:.3f}}<extra></extra>'
                    ),
                ),
                row=1,
                col=1,
            )
        left_margin, _ = _add_plotly_risk_table(
            fig,
            risk_table=risk_table,
            include_group_headers=True,
            xaxis_title=xaxis_title,
            max_time=max_time,
        )
        fig.update_yaxes(title_text=yaxis_title, range=[0, 1.02], row=1, col=1)
        fig.update_layout(
            title=title,
            height=total_height,
            width=width,
            margin=dict(l=left_margin, r=30, t=60, b=30),
            template='plotly_white',
        )
        return fig

    fig = go.Figure()
    for i, (label, kmf) in enumerate(kmf_dict.items()):
        color = colors[i % len(colors)]
        if show_ci:
            _add_plotly_step_ci_trace(
                fig,
                kmf,
                color=color,
                name=f"{label} (95% CI)",
                showlegend=False,
            )
        fig.add_trace(go.Scatter(
            x=kmf.survival_function_.index.to_numpy(dtype=float),
            y=kmf.survival_function_.iloc[:, 0].to_numpy(dtype=float),
            mode='lines',
            line=dict(color=color, width=2, shape='hv'),
            name=str(label),
            hovertemplate=(
                f'Group: {label}<br>Time: %{{x:.1f}}'
                f'<br>Survival: %{{y:.3f}}<extra></extra>'
            ),
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        yaxis=dict(range=[0, 1.02]),
        height=height,
        width=width,
        template='plotly_white',
    )
    return fig


def _baseline_survival_plotly(
    survival_func: pd.DataFrame,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int
) -> go.Figure:
    """Build Plotly baseline survival curve."""
    fig = go.Figure(data=go.Scatter(
        x=survival_func.index,
        y=survival_func.iloc[:, 0].values,
        mode='lines',
        line=dict(color=color, width=2),
        hovertemplate='Time: %{x:.1f}<br>Survival: %{y:.3f}<extra></extra>',
        name='Baseline Survival'
    ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        yaxis=dict(range=[0, 1]),
        height=height,
        width=width,
        template='plotly_white'
    )

    return fig


# ============================================================================
# MATPLOTLIB BACKEND
# ============================================================================

def _draw_matplotlib_risk_table(
    ax_main: plt.Axes,
    ax_tbl: plt.Axes,
    risk_table: pd.DataFrame,
    include_group_headers: bool,
    max_time: float,
) -> float:
    """Render aligned KMunicate at-risk counts in a dedicated bottom Matplotlib axes."""
    ticks = [float(t) for t in risk_table.columns]
    tick_labels = [_format_tick_label(t) for t in ticks]
    row_labels, row_keys = _build_risk_table_layout_rows(
        risk_table, include_group_headers=include_group_headers
    )
    n_rows = len(row_labels)

    x_pad = max(max_time * 0.04, 0.5) if max_time > 0 else 0.5
    ax_main.set_xlim(-x_pad, max_time + x_pad)
    ax_main.set_xticks(ticks)
    ax_main.set_xticklabels(tick_labels)
    ax_main.tick_params(axis='x', labelbottom=True)

    ax_tbl.set_xlim(-x_pad, max_time + x_pad)
    ax_tbl.set_ylim(n_rows - 0.3, -0.7)
    ax_tbl.axis('off')

    for y_idx, (lbl, key) in enumerate(zip(row_labels, row_keys)):
        if lbl:
            is_header = key is None
            ax_tbl.text(
                -0.02,
                y_idx,
                lbl.strip() if is_header else lbl,
                transform=ax_tbl.get_yaxis_transform(),
                ha='right',
                va='center',
                fontsize=9,
                fontweight='bold' if is_header else 'normal',
                color='#222222',
            )
        if key is not None:
            grp, metric = key
            for tick in ticks:
                val = int(risk_table.loc[(grp, metric), tick])
                ax_tbl.text(
                    tick,
                    y_idx,
                    str(val),
                    ha='center',
                    va='center',
                    fontsize=9,
                    color='#222222',
                )

    max_lbl_len = max((len(lbl) for lbl in row_labels), default=8)
    return min(0.32, max(0.16, 0.08 + max_lbl_len * 0.011))


def _kaplan_meier_matplotlib(
    kmf: KaplanMeierFitter,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int,
    risk_table: Optional[pd.DataFrame] = None,
) -> plt.Figure:
    """Build Matplotlib Kaplan-Meier curve with step-function 95% CI and optional risk table."""
    sf = kmf.survival_function_
    times = sf.index.to_numpy(dtype=float)
    surv = sf.iloc[:, 0].to_numpy(dtype=float)
    max_time = float(times.max()) if len(times) > 0 else 0.0

    if risk_table is not None:
        row_labels, _ = _build_risk_table_layout_rows(risk_table, include_group_headers=False)
        main_h_in = max(height / 100.0, 4.0)
        table_h_in = 0.45 + len(row_labels) * 0.28
        fig, (ax, ax_tbl) = plt.subplots(
            2,
            1,
            figsize=(width / 100.0, main_h_in + table_h_in),
            gridspec_kw={'height_ratios': [main_h_in, table_h_in], 'hspace': 0.32},
            sharex=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0))
        ax_tbl = None

    # Right-continuous step-function 95% CI band
    if hasattr(kmf, 'confidence_interval_') and kmf.confidence_interval_ is not None:
        ci = kmf.confidence_interval_
        ax.fill_between(
            ci.index.to_numpy(dtype=float),
            ci.iloc[:, 0].to_numpy(dtype=float),
            ci.iloc[:, 1].to_numpy(dtype=float),
            step='post',
            alpha=0.15,
            color=color,
            label='95% CI',
        )

    ax.step(times, surv, where='post', color=color, linewidth=2, label='Survival')
    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if risk_table is not None and ax_tbl is not None:
        left_frac = _draw_matplotlib_risk_table(
            ax, ax_tbl, risk_table, include_group_headers=False, max_time=max_time
        )
        fig.subplots_adjust(left=left_frac, right=0.97, top=0.92, bottom=0.04)
    else:
        fig.tight_layout()
    return fig


def _compare_survival_matplotlib(
    kmf_dict: dict,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    colors: List[str],
    height: int,
    width: int,
    show_ci: bool = True,
    risk_table: Optional[pd.DataFrame] = None,
) -> plt.Figure:
    """Build Matplotlib comparison survival curves with step-function CIs and optional risk table."""
    max_time = max(
        (float(kmf.survival_function_.index.max()) for kmf in kmf_dict.values()),
        default=0.0,
    )

    if risk_table is not None:
        row_labels, _ = _build_risk_table_layout_rows(risk_table, include_group_headers=True)
        main_h_in = max(height / 100.0, 4.0)
        table_h_in = 0.45 + len(row_labels) * 0.27
        fig, (ax, ax_tbl) = plt.subplots(
            2,
            1,
            figsize=(width / 100.0, main_h_in + table_h_in),
            gridspec_kw={'height_ratios': [main_h_in, table_h_in], 'hspace': 0.32},
            sharex=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0))
        ax_tbl = None

    for i, (label, kmf) in enumerate(kmf_dict.items()):
        color = colors[i % len(colors)]
        if show_ci and hasattr(kmf, 'confidence_interval_') and kmf.confidence_interval_ is not None:
            ci = kmf.confidence_interval_
            ax.fill_between(
                ci.index.to_numpy(dtype=float),
                ci.iloc[:, 0].to_numpy(dtype=float),
                ci.iloc[:, 1].to_numpy(dtype=float),
                step='post',
                alpha=0.15,
                color=color,
            )
        ax.step(
            kmf.survival_function_.index.to_numpy(dtype=float),
            kmf.survival_function_.iloc[:, 0].to_numpy(dtype=float),
            where='post',
            color=color,
            linewidth=2,
            label=str(label),
        )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if risk_table is not None and ax_tbl is not None:
        left_frac = _draw_matplotlib_risk_table(
            ax, ax_tbl, risk_table, include_group_headers=True, max_time=max_time
        )
        fig.subplots_adjust(left=left_frac, right=0.97, top=0.92, bottom=0.04)
    else:
        fig.tight_layout()
    return fig


def _baseline_survival_matplotlib(
    survival_func: pd.DataFrame,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int
) -> plt.Figure:
    """Build Matplotlib baseline survival curve."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    
    ax.plot(
        survival_func.index,
        survival_func.iloc[:, 0].values,
        color=color,
        linewidth=2,
        label='Baseline Survival'
    )
    
    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    fig.tight_layout()
    return fig

# ============================================================================
# RESIDUAL PLOTS (COX MODEL DIAGNOSTICS)
# ============================================================================

def schoenfeld_residuals_plot(
    residuals: np.ndarray,
    times: np.ndarray,
    covariate_name: str,
    title: Optional[str] = None,
    xaxis_title: str = "Time",
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a Schoenfeld residuals plot for a single covariate.

    Schoenfeld residuals are used to test the Proportional Hazards
    assumption. If the assumption holds, residuals should show no
    pattern over time (random scatter around zero).

    Args:
        residuals: Schoenfeld residuals for the covariate.
        times: Event time points corresponding to residuals.
        covariate_name: Name of the covariate being tested.
        title: Plot title (default: auto-generated).
        xaxis_title: X-axis label (default: "Time").
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if title is None:
        title = f"Schoenfeld Residuals - {covariate_name}"

    if backend == "plotly":
        return _schoenfeld_residuals_plotly(
            residuals=residuals,
            times=times,
            covariate_name=covariate_name,
            title=title,
            xaxis_title=xaxis_title,
            height=height,
            width=width
        )
    elif backend == "matplotlib":
        return _schoenfeld_residuals_matplotlib(
            residuals=residuals,
            times=times,
            covariate_name=covariate_name,
            title=title,
            xaxis_title=xaxis_title,
            height=height,
            width=width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def martingale_residuals_plot(
    residuals: np.ndarray,
    covariate: np.ndarray,
    covariate_name: str,
    title: Optional[str] = None,
    add_smoother: bool = True,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a Martingale residuals plot for a single covariate.

    Martingale residuals are used to assess the functional form of a
    covariate. A smoothed line helps identify non-linear patterns.

    Args:
        residuals: Martingale residuals.
        covariate: Covariate values.
        covariate_name: Name of the covariate.
        title: Plot title (default: auto-generated).
        add_smoother: Add a smoothed trend line.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if title is None:
        title = f"Martingale Residuals - {covariate_name}"

    if backend == "plotly":
        return _martingale_residuals_plotly(
            residuals=residuals,
            covariate=covariate,
            covariate_name=covariate_name,
            title=title,
            add_smoother=add_smoother,
            height=height,
            width=width
        )
    elif backend == "matplotlib":
        return _martingale_residuals_matplotlib(
            residuals=residuals,
            covariate=covariate,
            covariate_name=covariate_name,
            title=title,
            add_smoother=add_smoother,
            height=height,
            width=width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def deviance_residuals_plot(
    residuals: np.ndarray,
    covariate: np.ndarray,
    covariate_name: str,
    title: Optional[str] = None,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a Deviance residuals plot for a single covariate.

    Deviance residuals are a transformation of Martingale residuals,
    more symmetric around zero. Used to identify outliers and
    influential observations.

    Args:
        residuals: Deviance residuals.
        covariate: Covariate values.
        covariate_name: Name of the covariate.
        title: Plot title (default: auto-generated).
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if title is None:
        title = f"Deviance Residuals - {covariate_name}"

    if backend == "plotly":
        return _deviance_residuals_plotly(
            residuals=residuals,
            covariate=covariate,
            covariate_name=covariate_name,
            title=title,
            height=height,
            width=width
        )
    elif backend == "matplotlib":
        return _deviance_residuals_matplotlib(
            residuals=residuals,
            covariate=covariate,
            covariate_name=covariate_name,
            title=title,
            height=height,
            width=width
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")

# ============================================================================
# TIME-DEPENDENT PLOTS (SURVIVAL)
# ============================================================================

def _format_brier_time(val: float) -> str:
    """Format a scalar time value cleanly for Brier Score plot titles and legends."""
    fval = float(val)
    if abs(fval - round(fval)) < 1e-9:
        return str(int(round(fval)))
    return f"{fval:.2f}".rstrip("0").rstrip(".")


def brier_score_plot(
    time_points: np.ndarray,
    brier_scores: np.ndarray,
    target_time: Optional[float] = None,
    title: Optional[str] = None,
    xaxis_title: Optional[str] = None,
    yaxis_title: str = "Brier Score (IPCW)",
    time_unit: Optional[str] = None,
    brier_at_target: Optional[float] = None,
    integrated_brier_score: Optional[float] = None,
    eval_range: Optional[Tuple[float, float]] = None,
    show_constant_ref: bool = True,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly",
):
    """
    Generate a time-dependent IPCW Brier Score plot.

    Args:
        time_points: Array of strictly increasing evaluation time points.
        brier_scores: Array of IPCW Brier Score values aligned with ``time_points``.
        target_time: Optional target time point for vertical reference line
            (drawn only when finite and within plotted ``time_points`` support).
        title: Optional custom plot title. When ``None``, automatically displays
            ``BS(target_time)``, ``IBS``, and the IBS evaluation interval.
        xaxis_title: Optional x-axis title (defaults to ``"Time (<time_unit>)"``
            when ``time_unit`` is provided, otherwise ``"Time"``).
        yaxis_title: Y-axis title (default ``"Brier Score (IPCW)"``).
        time_unit: Optional time unit label (e.g. ``"Days"``).
        brier_at_target: Optional scalar Brier Score evaluated at ``target_time``.
        integrated_brier_score: Optional Integrated Brier Score (IBS).
        eval_range: Optional ``(t_min, t_max)`` tuple for the IBS interval.
        show_constant_ref: If ``True`` (default), renders a reference line at
            0.25 labeled strictly as the constant 50% probability reference
            (not a universal threshold or maximum).
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: ``"plotly"`` or ``"matplotlib"``.

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    t_arr = np.asarray(time_points, dtype=float).ravel()
    bs_arr = np.asarray(brier_scores, dtype=float).ravel()
    if len(t_arr) != len(bs_arr):
        raise ValueError(
            f"time_points and brier_scores must have equal length. "
            f"Received {len(t_arr)} and {len(bs_arr)}."
        )

    unit_clean = (
        str(time_unit).strip()
        if time_unit is not None and str(time_unit).strip() and str(time_unit).strip().lower() != "time"
        else ""
    )
    unit_suffix = f" {unit_clean}" if unit_clean else ""
    effective_xaxis = (
        xaxis_title
        if xaxis_title is not None
        else (f"Time ({unit_clean})" if unit_clean else "Time")
    )

    finite_mask = np.isfinite(t_arr) & np.isfinite(bs_arr)
    t_valid = t_arr[finite_mask]
    bs_valid = bs_arr[finite_mask]

    target_supported = (
        target_time is not None
        and np.isfinite(float(target_time))
        and len(t_valid) > 0
        and float(t_valid.min()) - 1e-12 <= float(target_time) <= float(t_valid.max()) + 1e-12
    )
    effective_target = float(target_time) if target_supported else None

    if eval_range is not None:
        eff_range = (float(eval_range[0]), float(eval_range[1]))
    elif len(t_valid) >= 2:
        eff_range = (float(t_valid[0]), float(t_valid[-1]))
    else:
        eff_range = None

    summary_parts: List[str] = []
    if effective_target is not None:
        t_lbl = _format_brier_time(effective_target)
        if brier_at_target is not None and np.isfinite(float(brier_at_target)):
            summary_parts.append(
                f"BS(t={t_lbl}{unit_suffix}) = {float(brier_at_target):.4f}"
            )
        else:
            summary_parts.append(f"t = {t_lbl}{unit_suffix}")

    if integrated_brier_score is not None and np.isfinite(float(integrated_brier_score)):
        if eff_range is not None:
            r0 = _format_brier_time(eff_range[0])
            r1 = _format_brier_time(eff_range[1])
            summary_parts.append(
                f"IBS[{r0}, {r1}{unit_suffix}] = {float(integrated_brier_score):.4f}"
            )
        else:
            summary_parts.append(f"IBS = {float(integrated_brier_score):.4f}")

    if title is None:
        if summary_parts:
            title = f"Time-Dependent Brier Score (IPCW) — {' | '.join(summary_parts)}"
        else:
            title = "Time-Dependent Brier Score (IPCW)"

    if backend == "plotly":
        return _brier_score_plotly(
            time_points=t_valid,
            brier_scores=bs_valid,
            target_time=effective_target,
            brier_at_target=brier_at_target,
            title=title,
            xaxis_title=effective_xaxis,
            yaxis_title=yaxis_title,
            unit_suffix=unit_suffix,
            show_constant_ref=show_constant_ref,
            height=height,
            width=width,
        )
    elif backend == "matplotlib":
        return _brier_score_matplotlib(
            time_points=t_valid,
            brier_scores=bs_valid,
            target_time=effective_target,
            brier_at_target=brier_at_target,
            title=title,
            xaxis_title=effective_xaxis,
            yaxis_title=yaxis_title,
            unit_suffix=unit_suffix,
            show_constant_ref=show_constant_ref,
            height=height,
            width=width,
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def roc_time_dependent_plot(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    target_time: float,
    title: Optional[str] = None,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly"
):
    """
    Generate a time-dependent ROC curve plot.

    Args:
        fpr: False positive rate array.
        tpr: True positive rate array.
        auc: AUC value.
        target_time: Target time point.
        title: Plot title (default: auto-generated).
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: "plotly" or "matplotlib".

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if title is None:
        title = f"ROC at t={target_time} (AUC = {auc:.3f})"

    if backend == "plotly":
        return _roc_time_dependent_plotly(fpr, tpr, auc, target_time, title, height, width)
    elif backend == "matplotlib":
        return _roc_time_dependent_matplotlib(fpr, tpr, auc, target_time, title, height, width)
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def calibration_plot(
    predicted_survival: np.ndarray,
    observed_survival: np.ndarray,
    target_time: float,
    title: Optional[str] = None,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly",
    observed_ci_lower: Optional[np.ndarray] = None,
    observed_ci_upper: Optional[np.ndarray] = None,
    group_sizes: Optional[np.ndarray] = None,
    scale: str = "survival",
    evaluation_type: str = "apparent",
    n_groups_requested: Optional[int] = None,
    time_unit: Optional[str] = None,
):
    """
    Generate a horizon-specific grouped Kaplan-Meier calibration plot for survival models.

    Compares group mean predicted survival probabilities ``S(t* | X_i)`` (or
    event risks ``1 - S(t* | X_i)`` when ``scale="risk"``) against within-group
    observed Kaplan-Meier estimates at ``target_time`` alongside the 45-degree
    perfect-calibration reference line.

    Error bars are drawn only for groups with finite Kaplan-Meier confidence
    interval bounds; undefined intervals are never fabricated.

    Args:
        predicted_survival: 1D array of group mean predicted survival probabilities
            (or event risks when ``scale="risk"``).
        observed_survival: 1D array of within-group observed Kaplan-Meier survival
            probabilities (or event risks when ``scale="risk"``).
        target_time: Horizon time point ``t*``.
        title: Plot title (default: auto-generated with horizon, evaluation type,
            and number of estimated groups).
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: ``"plotly"`` or ``"matplotlib"``.
        observed_ci_lower: Optional 1D array of lower KM CI bounds on active scale.
        observed_ci_upper: Optional 1D array of upper KM CI bounds on active scale.
        group_sizes: Optional 1D array of effective group sample sizes.
        scale: ``"survival"`` (default) or ``"risk"``.
        evaluation_type: ``"apparent"`` (default) or ``"external"``.
        n_groups_requested: Optional requested group count for subtitle/context.
        time_unit: Optional time unit label (e.g. ``"days"``).

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if scale not in ("survival", "risk"):
        raise ValueError(f"scale must be 'survival' or 'risk'. Received: {scale!r}")
    if evaluation_type not in ("apparent", "external"):
        raise ValueError(
            f"evaluation_type must be 'apparent' or 'external'. Received: {evaluation_type!r}"
        )

    pred_arr = np.asarray(predicted_survival, dtype=float).ravel()
    obs_arr = np.asarray(observed_survival, dtype=float).ravel()
    if len(pred_arr) == 0 or len(pred_arr) != len(obs_arr):
        raise ValueError(
            "predicted_survival and observed_survival must be non-empty 1D arrays "
            "of equal length."
        )
    valid_mask = np.isfinite(pred_arr) & np.isfinite(obs_arr)
    if not np.any(valid_mask):
        raise ValueError(
            "No finite calibration points available to plot."
        )

    pred_arr = pred_arr[valid_mask]
    obs_arr = obs_arr[valid_mask]

    ci_lo_arr = (
        np.asarray(observed_ci_lower, dtype=float).ravel()[valid_mask]
        if observed_ci_lower is not None
        else None
    )
    ci_hi_arr = (
        np.asarray(observed_ci_upper, dtype=float).ravel()[valid_mask]
        if observed_ci_upper is not None
        else None
    )
    sizes_arr = (
        np.asarray(group_sizes, dtype=int).ravel()[valid_mask]
        if group_sizes is not None
        else None
    )

    # Sort points ascending along the horizontal axis for clean curve rendering
    order = np.argsort(pred_arr)
    pred_arr = pred_arr[order]
    obs_arr = obs_arr[order]
    if ci_lo_arr is not None:
        ci_lo_arr = ci_lo_arr[order]
    if ci_hi_arr is not None:
        ci_hi_arr = ci_hi_arr[order]
    if sizes_arr is not None:
        sizes_arr = sizes_arr[order]

    n_est = len(pred_arr)
    eval_label = "Apparent (Training)" if evaluation_type == "apparent" else "External Validation"
    unit_clean = (
        str(time_unit).strip()
        if time_unit is not None and str(time_unit).strip() and str(time_unit).strip().lower() != "time"
        else ""
    )
    unit_suffix = f" {unit_clean}" if unit_clean else ""
    t_lbl = _format_brier_time(target_time)
    if n_groups_requested is not None and int(n_groups_requested) != n_est:
        grp_lbl = f"{n_est}/{int(n_groups_requested)} Groups"
    else:
        grp_lbl = f"{n_est} Group{'s' if n_est != 1 else ''}"

    if title is None:
        scale_lbl = "Survival" if scale == "survival" else "Event Risk"
        title = (
            f"{scale_lbl} Calibration at t={t_lbl}{unit_suffix} "
            f"({eval_label}, {grp_lbl})"
        )

    if scale == "survival":
        xaxis_title = f"Mean Predicted Survival S(t={t_lbl}{unit_suffix})"
        yaxis_title = f"Observed Kaplan-Meier Survival S(t={t_lbl}{unit_suffix})"
    else:
        xaxis_title = f"Mean Predicted Event Risk 1 - S(t={t_lbl}{unit_suffix})"
        yaxis_title = f"Observed Kaplan-Meier Event Risk 1 - S(t={t_lbl}{unit_suffix})"

    if backend == "plotly":
        return _calibration_plotly(
            pred_arr,
            obs_arr,
            target_time,
            title,
            height,
            width,
            observed_ci_lower=ci_lo_arr,
            observed_ci_upper=ci_hi_arr,
            group_sizes=sizes_arr,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
        )
    elif backend == "matplotlib":
        return _calibration_matplotlib(
            pred_arr,
            obs_arr,
            target_time,
            title,
            height,
            width,
            observed_ci_lower=ci_lo_arr,
            observed_ci_upper=ci_hi_arr,
            group_sizes=sizes_arr,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")

# ============================================================================
# PLOTLY BACKEND - RESIDUAL PLOTS
# ============================================================================

def _schoenfeld_residuals_plotly(
    residuals: np.ndarray,
    times: np.ndarray,
    covariate_name: str,
    title: str,
    xaxis_title: str,
    height: int,
    width: int
) -> go.Figure:
    """Build Plotly Schoenfeld residuals plot."""
    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=times,
        y=residuals,
        mode='markers',
        marker=dict(color='#2a9d8f', size=8),
        name='Residuals',
        hovertemplate=f'{xaxis_title}: %{{x:.2f}}<br>Residual: %{{y:.3f}}<extra></extra>'
    ))

    # Reference line at 0
    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.7)

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=f"Schoenfeld Residual ({covariate_name})",
        height=height,
        width=width,
        template='plotly_white'
    )

    return fig


def _martingale_residuals_plotly(
    residuals: np.ndarray,
    covariate: np.ndarray,
    covariate_name: str,
    title: str,
    add_smoother: bool,
    height: int,
    width: int
) -> go.Figure:
    """Build Plotly Martingale residuals plot."""
    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=covariate,
        y=residuals,
        mode='markers',
        marker=dict(color='#2a9d8f', size=8, opacity=0.6),
        name='Residuals',
        hovertemplate=f'{covariate_name}: %{{x}}<br>Residual: %{{y:.3f}}<extra></extra>'
    ))

    # Smoother (LOWESS) - só se a covariável tem >= 3 valores únicos
    n_unique = len(np.unique(covariate))
    if add_smoother and len(covariate) > 10 and n_unique >= 3:
        try:
            import statsmodels.api as sm
            lowess = sm.nonparametric.lowess(residuals, covariate, frac=0.3)
            fig.add_trace(go.Scatter(
                x=lowess[:, 0],
                y=lowess[:, 1],
                mode='lines',
                line=dict(color='#e76f51', width=2),
                name='Smoother'
            ))
        except Exception:
            pass

    # Reference line at 0
    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.7)

    fig.update_layout(
        title=title,
        xaxis_title=covariate_name,
        yaxis_title="Martingale Residual",
        height=height,
        width=width,
        template='plotly_white'
    )

    return fig


def _deviance_residuals_plotly(
    residuals: np.ndarray,
    covariate: np.ndarray,
    covariate_name: str,
    title: str,
    height: int,
    width: int
) -> go.Figure:
    """Build Plotly Deviance residuals plot."""
    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=covariate,
        y=residuals,
        mode='markers',
        marker=dict(color='#2a9d8f', size=8, opacity=0.6),
        name='Residuals',
        hovertemplate=f'{covariate_name}: %{{x}}<br>Residual: %{{y:.3f}}<extra></extra>'
    ))

    # Reference line at 0
    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.7)

    fig.update_layout(
        title=title,
        xaxis_title=covariate_name,
        yaxis_title="Deviance Residual",
        height=height,
        width=width,
        template='plotly_white'
    )

    return fig

# ============================================================================
# PLOTLY BACKEND - TIME-DEPENDENT PLOTS
# ============================================================================

def _brier_score_plotly(
    time_points: np.ndarray,
    brier_scores: np.ndarray,
    target_time: Optional[float],
    brier_at_target: Optional[float],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    unit_suffix: str,
    show_constant_ref: bool,
    height: int,
    width: int,
) -> go.Figure:
    """Build Plotly IPCW Brier Score plot."""
    fig = go.Figure()
    mode = 'markers' if len(time_points) == 1 else 'lines'
    fig.add_trace(go.Scatter(
        x=time_points,
        y=brier_scores,
        mode=mode,
        line=dict(color='#2a9d8f', width=2),
        marker=dict(color='#2a9d8f', size=8),
        name='Brier Score (IPCW)',
        hovertemplate=(
            f'{xaxis_title}: %{{x:.2f}}<br>Brier Score: %{{y:.4f}}<extra></extra>'
        ),
    ))

    if show_constant_ref and len(time_points) > 0:
        x_lo = float(time_points[0])
        x_hi = float(time_points[-1]) if len(time_points) > 1 else x_lo + 1.0
        fig.add_trace(go.Scatter(
            x=[x_lo, x_hi],
            y=[0.25, 0.25],
            mode='lines',
            line=dict(color='#777777', width=1.2, dash='dot'),
            name='Constant 50% probability reference (0.25)',
            hoverinfo='skip',
        ))

    if target_time is not None:
        t_lbl = _format_brier_time(target_time)
        fig.add_vline(
            x=target_time,
            line_dash="dash",
            line_color="#e76f51",
            opacity=0.8,
        )
        if brier_at_target is not None and np.isfinite(float(brier_at_target)):
            fig.add_trace(go.Scatter(
                x=[target_time],
                y=[float(brier_at_target)],
                mode='markers',
                marker=dict(color='#e76f51', size=9, symbol='circle'),
                name=f'Target (t={t_lbl}{unit_suffix}): {float(brier_at_target):.4f}',
                hovertemplate=(
                    f'Target t={t_lbl}{unit_suffix}<br>'
                    f'Brier Score: {float(brier_at_target):.4f}<extra></extra>'
                ),
            ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        template='plotly_white',
    )
    return fig


def _roc_time_dependent_plotly(fpr, tpr, auc, target_time, title, height, width):
    """Build Plotly time-dependent ROC plot."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        line=dict(color='#2a9d8f', width=2),
        name=f'AUC = {auc:.3f}',
        hovertemplate='FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='gray', width=1, dash='dash'),
        name='Random',
        hoverinfo='skip'
    ))
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=height, width=width,
        template='plotly_white'
    )
    return fig


def _calibration_plotly(
    predicted_survival,
    observed_survival,
    target_time,
    title,
    height,
    width,
    observed_ci_lower=None,
    observed_ci_upper=None,
    group_sizes=None,
    xaxis_title="Mean Predicted Survival",
    yaxis_title="Observed Kaplan-Meier Survival",
):
    """Build Plotly grouped Kaplan-Meier calibration plot for survival."""
    fig = go.Figure()

    # Diagonal reference (only genuinely comparable grouped scales)
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='gray', width=1.2, dash='dash'),
        name='Perfect calibration (y = x)',
        hoverinfo='skip'
    ))

    error_y = None
    if observed_ci_lower is not None and observed_ci_upper is not None:
        err_plus = np.where(
            np.isfinite(observed_ci_upper),
            np.maximum(0.0, observed_ci_upper - observed_survival),
            np.nan,
        )
        err_minus = np.where(
            np.isfinite(observed_ci_lower),
            np.maximum(0.0, observed_survival - observed_ci_lower),
            np.nan,
        )
        if np.any(np.isfinite(err_plus) & np.isfinite(err_minus)):
            error_y = dict(
                type='data',
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color='#2a9d8f',
                thickness=1.5,
                width=5,
            )

    hover_texts = []
    for i in range(len(predicted_survival)):
        parts = [
            f"Group {i + 1}",
            f"Mean Predicted: {predicted_survival[i]:.3f}",
            f"Observed (KM): {observed_survival[i]:.3f}",
        ]
        if (
            observed_ci_lower is not None
            and observed_ci_upper is not None
            and np.isfinite(observed_ci_lower[i])
            and np.isfinite(observed_ci_upper[i])
        ):
            parts.append(
                f"KM CI: [{observed_ci_lower[i]:.3f}, {observed_ci_upper[i]:.3f}]"
            )
        if group_sizes is not None:
            parts.append(f"Group n: {int(group_sizes[i])}")
        hover_texts.append("<br>".join(parts))

    mode = 'lines+markers' if len(predicted_survival) >= 2 else 'markers'
    fig.add_trace(go.Scatter(
        x=predicted_survival,
        y=observed_survival,
        mode=mode,
        line=dict(color='#2a9d8f', width=2),
        marker=dict(color='#2a9d8f', size=9),
        error_y=error_y,
        name='Grouped KM Observed vs Predicted',
        text=hover_texts,
        hovertemplate='%{text}<extra></extra>',
    ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        xaxis_range=[-0.02, 1.02],
        yaxis_range=[-0.02, 1.02],
        height=height,
        width=width,
        template='plotly_white',
    )
    return fig


# ============================================================================
# MATPLOTLIB BACKEND - TIME-DEPENDENT PLOTS
# ============================================================================

def _brier_score_matplotlib(
    time_points: np.ndarray,
    brier_scores: np.ndarray,
    target_time: Optional[float],
    brier_at_target: Optional[float],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    unit_suffix: str,
    show_constant_ref: bool,
    height: int,
    width: int,
) -> plt.Figure:
    """Build Matplotlib IPCW Brier Score plot."""
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0))
    if len(time_points) == 1:
        ax.scatter(
            time_points,
            brier_scores,
            color='#2a9d8f',
            s=45,
            label='Brier Score (IPCW)',
            zorder=4,
        )
    else:
        ax.plot(
            time_points,
            brier_scores,
            color='#2a9d8f',
            linewidth=2,
            label='Brier Score (IPCW)',
        )

    if show_constant_ref and len(time_points) > 0:
        ax.axhline(
            y=0.25,
            color='#777777',
            linestyle=':',
            linewidth=1.2,
            label='Constant 50% probability reference (0.25)',
        )

    if target_time is not None:
        t_lbl = _format_brier_time(target_time)
        lbl = (
            f"Target (t={t_lbl}{unit_suffix}): {float(brier_at_target):.4f}"
            if brier_at_target is not None and np.isfinite(float(brier_at_target))
            else f"Target (t={t_lbl}{unit_suffix})"
        )
        ax.axvline(
            x=target_time,
            color='#e76f51',
            linestyle='--',
            linewidth=1.5,
            alpha=0.8,
            label=lbl,
        )
        if brier_at_target is not None and np.isfinite(float(brier_at_target)):
            ax.scatter(
                [target_time],
                [float(brier_at_target)],
                color='#e76f51',
                s=45,
                zorder=5,
            )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return fig


def _roc_time_dependent_matplotlib(fpr, tpr, auc, target_time, title, height, width):
    """Build Matplotlib time-dependent ROC plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    ax.plot(fpr, tpr, color='#2a9d8f', linewidth=2, label=f'AUC = {auc:.3f}')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, label='Random')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return fig


def _calibration_matplotlib(
    predicted_survival,
    observed_survival,
    target_time,
    title,
    height,
    width,
    observed_ci_lower=None,
    observed_ci_upper=None,
    group_sizes=None,
    xaxis_title="Mean Predicted Survival",
    yaxis_title="Observed Kaplan-Meier Survival",
):
    """Build Matplotlib grouped Kaplan-Meier calibration plot for survival."""
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0))
    ax.plot(
        [0, 1], [0, 1],
        color='gray', linestyle='--', linewidth=1.2,
        label='Perfect calibration (y = x)',
    )

    if len(predicted_survival) >= 2:
        ax.plot(
            predicted_survival,
            observed_survival,
            color='#2a9d8f',
            linewidth=2,
            marker='o',
            markersize=6,
            label='Grouped KM Observed vs Predicted',
        )
    else:
        ax.scatter(
            predicted_survival,
            observed_survival,
            color='#2a9d8f',
            s=45,
            label='Grouped KM Observed vs Predicted',
        )

    if observed_ci_lower is not None and observed_ci_upper is not None:
        finite_ci = np.isfinite(observed_ci_lower) & np.isfinite(observed_ci_upper)
        if np.any(finite_ci):
            err_lo = np.maximum(0.0, observed_survival[finite_ci] - observed_ci_lower[finite_ci])
            err_hi = np.maximum(0.0, observed_ci_upper[finite_ci] - observed_survival[finite_ci])
            ax.errorbar(
                predicted_survival[finite_ci],
                observed_survival[finite_ci],
                yerr=[err_lo, err_hi],
                fmt='none',
                ecolor='#2a9d8f',
                elinewidth=1.4,
                capsize=4,
            )

    if group_sizes is not None:
        for x_val, y_val, n_val in zip(predicted_survival, observed_survival, group_sizes):
            ax.annotate(
                f"n={int(n_val)}",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(6, -10),
                fontsize=7.5,
                color='#333333',
            )

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return fig

# ============================================================================
# MATPLOTLIB BACKEND - RESIDUAL PLOTS
# ============================================================================

def _schoenfeld_residuals_matplotlib(
    residuals: np.ndarray,
    times: np.ndarray,
    covariate_name: str,
    title: str,
    xaxis_title: str,
    height: int,
    width: int
) -> plt.Figure:
    """Build Matplotlib Schoenfeld residuals plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))

    ax.scatter(times, residuals, color='#2a9d8f', s=40, alpha=0.7)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(f"Schoenfeld Residual ({covariate_name})")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig


def _martingale_residuals_matplotlib(
    residuals: np.ndarray,
    covariate: np.ndarray,
    covariate_name: str,
    title: str,
    add_smoother: bool,
    height: int,
    width: int
) -> plt.Figure:
    """Build Matplotlib Martingale residuals plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))

    ax.scatter(covariate, residuals, color='#2a9d8f', s=40, alpha=0.6)

    # Smoother - só se a covariável tem >= 3 valores únicos
    n_unique = len(np.unique(covariate))
    if add_smoother and len(covariate) > 10 and n_unique >= 3:
        try:
            import statsmodels.api as sm
            lowess = sm.nonparametric.lowess(residuals, covariate, frac=0.3)
            ax.plot(lowess[:, 0], lowess[:, 1], color='#e76f51', linewidth=2,
                    label='Smoother')
            ax.legend()
        except Exception:
            pass

    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)

    ax.set_xlabel(covariate_name)
    ax.set_ylabel("Martingale Residual")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig


def _deviance_residuals_matplotlib(
    residuals: np.ndarray,
    covariate: np.ndarray,
    covariate_name: str,
    title: str,
    height: int,
    width: int
) -> plt.Figure:
    """Build Matplotlib Deviance residuals plot."""
    fig, ax = plt.subplots(figsize=(width/100, height/100))

    ax.scatter(covariate, residuals, color='#2a9d8f', s=40, alpha=0.6)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)

    ax.set_xlabel(covariate_name)
    ax.set_ylabel("Deviance Residual")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig


# ============================================================================
# ADDITIONAL SURVIVAL DIAGNOSTICS (LOG-MINUS-LOG, COX-SNELL, DFBETA)
# ============================================================================

_DIAGNOSTIC_COLORS = ['#2a9d8f', '#e76f51', '#264653', '#e9c46a', '#f4a261']

_LOG_MINUS_LOG_NOTE = (
    "Visual PH diagnostic only (parallel curves are consistent with proportional "
    "hazards); does not replace the formal Schoenfeld residual test."
)

_DFBETA_NOTE = (
    "Exploratory influence diagnostic (approximate change in log-hazard "
    "coefficient per observation); heuristic screening only, not a formal "
    "test of statistical significance."
)

_DFBETA_YAXIS_LABEL = "delta_beta (unstandardized Δβ)"

_COX_SNELL_ZERO_EVENTS_NOTE = (
    "No observed events; Cox-Snell cumulative hazard diagnostic is uninformative."
)

_COX_SNELL_SINGLE_POINT_NOTE = (
    "Degenerate Cox-Snell curve (single residual point); diagnostic is uninformative."
)


def compute_log_minus_log_survival(
    kmf_dict: Dict[str, KaplanMeierFitter],
) -> Dict[str, pd.DataFrame]:
    """
    Compute the log-minus-log survival transformation ``-ln(-ln(S(t)))`` over
    raw survival time from existing fitted Kaplan-Meier models without refitting.

    Points where ``S(t) <= 0``, ``S(t) >= 1``, or where time or survival values
    are nonfinite are safely excluded without emitting numerical warnings.
    Zero durations ``t = 0`` are retained whenever ``0 < S(0) < 1`` because raw
    survival time is used on the horizontal axis.

    Note:
        This transformation supports a visual proportional hazards (PH)
        diagnostic only and does not replace the formal Schoenfeld residual test.

    Args:
        kmf_dict: Mapping of group label -> fitted KaplanMeierFitter.

    Returns:
        Dictionary mapping each label to a DataFrame with columns
        ``['time', 'survival', 'log_minus_log']`` containing strictly finite rows.
    """
    transformed: Dict[str, pd.DataFrame] = {}
    for label, kmf in kmf_dict.items():
        sf = getattr(kmf, 'survival_function_', None)
        if sf is None or sf.empty:
            transformed[str(label)] = pd.DataFrame(
                columns=['time', 'survival', 'log_minus_log'], dtype=float
            )
            continue

        times = sf.index.to_numpy(dtype=float)
        surv = sf.iloc[:, 0].to_numpy(dtype=float)
        valid = (
            np.isfinite(times)
            & np.isfinite(surv)
            & (surv > 0.0)
            & (surv < 1.0)
        )
        t_valid = times[valid]
        s_valid = surv[valid]
        if len(s_valid) == 0:
            transformed[str(label)] = pd.DataFrame(
                columns=['time', 'survival', 'log_minus_log'], dtype=float
            )
            continue

        neg_log_s = -np.log(s_valid)
        pos_mask = np.isfinite(neg_log_s) & (neg_log_s > 0.0)
        t_valid = t_valid[pos_mask]
        s_valid = s_valid[pos_mask]
        neg_log_s = neg_log_s[pos_mask]

        lml = -np.log(neg_log_s)
        fin_mask = np.isfinite(lml)
        transformed[str(label)] = pd.DataFrame({
            'time': t_valid[fin_mask],
            'survival': s_valid[fin_mask],
            'log_minus_log': lml[fin_mask],
        })
    return transformed


def log_minus_log_plot(
    kmf_dict: Optional[Dict[str, KaplanMeierFitter]] = None,
    kmf: Optional[KaplanMeierFitter] = None,
    title: str = "Log-Minus-Log Survival Plot",
    xaxis_title: str = "Time",
    yaxis_title: str = "-ln(-ln(S(t)))",
    colors: Optional[List[str]] = None,
    height: int = 500,
    width: int = 700,
    backend: str = "plotly",
):
    """
    Plot ``-ln(-ln(S(t)))`` against raw survival time using pre-fitted
    Kaplan-Meier models without refitting.

    Under proportional hazards, transformed survival curves across groups are
    approximately vertically parallel. This plot is a visual PH diagnostic and
    does not replace the formal Schoenfeld residual test.

    Args:
        kmf_dict: Mapping of group label -> pre-fitted KaplanMeierFitter.
        kmf: Single pre-fitted KaplanMeierFitter (used when kmf_dict is None).
        title: Plot title.
        xaxis_title: X-axis label (raw survival time with unit).
        yaxis_title: Y-axis label (default ``"-ln(-ln(S(t)))"``).
        colors: Optional list of hex line colors.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: ``"plotly"`` or ``"matplotlib"``.

    Returns:
        Plotly Figure or Matplotlib Figure.

    Raises:
        ValueError: If neither kmf_dict nor kmf is provided, or backend invalid.
    """
    if kmf_dict is None:
        if kmf is None:
            raise ValueError(
                "Either kmf_dict or kmf (pre-fitted KaplanMeierFitter) must be provided."
            )
        kmf_dict = {"Overall": kmf}

    if colors is None:
        colors = list(_DIAGNOSTIC_COLORS)

    curves = compute_log_minus_log_survival(kmf_dict)

    if backend == "plotly":
        return _log_minus_log_plotly(
            curves=curves,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            colors=colors,
            height=height,
            width=width,
        )
    elif backend == "matplotlib":
        return _log_minus_log_matplotlib(
            curves=curves,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            colors=colors,
            height=height,
            width=width,
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def _log_minus_log_plotly(
    curves: Dict[str, pd.DataFrame],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    colors: List[str],
    height: int,
    width: int,
) -> go.Figure:
    """Build Plotly log-minus-log survival plot."""
    fig = go.Figure()
    has_points = False

    for i, (label, df_c) in enumerate(curves.items()):
        if df_c.empty:
            continue
        has_points = True
        color = colors[i % len(colors)]
        times = df_c['time'].to_numpy(dtype=float)
        vals = df_c['log_minus_log'].to_numpy(dtype=float)
        if len(times) == 1:
            fig.add_trace(go.Scatter(
                x=times,
                y=vals,
                mode='markers',
                marker=dict(color=color, size=8),
                name=str(label),
                hovertemplate=(
                    f'Group: {label}<br>{xaxis_title}: %{{x:.2f}}'
                    f'<br>-ln(-ln(S(t))): %{{y:.3f}}<extra></extra>'
                ),
            ))
        else:
            fig.add_trace(go.Scatter(
                x=times,
                y=vals,
                mode='lines',
                line=dict(color=color, width=2, shape='hv'),
                name=str(label),
                hovertemplate=(
                    f'Group: {label}<br>{xaxis_title}: %{{x:.2f}}'
                    f'<br>-ln(-ln(S(t))): %{{y:.3f}}<extra></extra>'
                ),
            ))

    annotations = [dict(
        text=_LOG_MINUS_LOG_NOTE,
        xref='paper',
        yref='paper',
        x=0.5,
        y=-0.18,
        showarrow=False,
        font=dict(size=10, color='#555555'),
        xanchor='center',
    )]
    if not has_points:
        annotations.append(dict(
            text="No finite -ln(-ln(S(t))) values available (requires 0 < S(t) < 1).",
            xref='paper',
            yref='paper',
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color='#555555'),
            xanchor='center',
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        width=width,
        margin=dict(b=85),
        annotations=annotations,
        template='plotly_white',
    )
    return fig


def _log_minus_log_matplotlib(
    curves: Dict[str, pd.DataFrame],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    colors: List[str],
    height: int,
    width: int,
) -> plt.Figure:
    """Build Matplotlib log-minus-log survival plot."""
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0))
    has_points = False

    for i, (label, df_c) in enumerate(curves.items()):
        if df_c.empty:
            continue
        has_points = True
        color = colors[i % len(colors)]
        times = df_c['time'].to_numpy(dtype=float)
        vals = df_c['log_minus_log'].to_numpy(dtype=float)
        if len(times) == 1:
            ax.scatter(times, vals, color=color, s=45, label=str(label))
        else:
            ax.step(times, vals, where='post', color=color, linewidth=2, label=str(label))

    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    if has_points:
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "No finite -ln(-ln(S(t))) values available (requires 0 < S(t) < 1).",
            transform=ax.transAxes,
            ha='center',
            va='center',
            fontsize=10,
            color='#555555',
        )
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.text(
        0.5,
        0.01,
        _LOG_MINUS_LOG_NOTE,
        ha='center',
        va='bottom',
        fontsize=8,
        color='#555555',
    )
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 1.0])
    return fig


def compute_cox_snell_nelson_aalen(
    residuals: np.ndarray,
    events: np.ndarray,
) -> Tuple[Optional[NelsonAalenFitter], pd.DataFrame]:
    """
    Fit a Nelson-Aalen cumulative hazard estimator to Cox-Snell residuals using
    the original event indicators.

    Under a well-fitting Cox proportional hazards model, Cox-Snell residuals
    behave approximately as a censored sample from an Exponential(1)
    distribution, so the Nelson-Aalen cumulative hazard curve should track the
    45-degree reference line ``H(r) = r``.

    Args:
        residuals: 1D array of Cox-Snell residuals.
        events: 1D array of binary event indicators (1=event, 0=censored).

    Returns:
        Tuple of ``(fitted_naf_or_None, curve_df)`` where ``curve_df`` has
        columns ``['cox_snell', 'cumulative_hazard']``.
    """
    r_arr = np.asarray(residuals, dtype=float).ravel()
    e_arr = np.asarray(events, dtype=float).ravel()
    if len(r_arr) != len(e_arr):
        raise ValueError(
            f"residuals and events must have equal length. "
            f"Received {len(r_arr)} and {len(e_arr)}."
        )

    valid = np.isfinite(r_arr) & np.isfinite(e_arr) & (r_arr >= 0.0)
    r_valid = r_arr[valid]
    e_valid = e_arr[valid]
    if len(r_valid) == 0:
        return None, pd.DataFrame(columns=['cox_snell', 'cumulative_hazard'], dtype=float)

    naf = NelsonAalenFitter()
    naf.fit(
        durations=r_valid,
        event_observed=e_valid,
        label="Nelson-Aalen Cumulative Hazard",
    )
    ch = naf.cumulative_hazard_
    x_vals = ch.index.to_numpy(dtype=float)
    y_vals = ch.iloc[:, 0].to_numpy(dtype=float)
    fin = np.isfinite(x_vals) & np.isfinite(y_vals)
    curve_df = pd.DataFrame({
        'cox_snell': x_vals[fin],
        'cumulative_hazard': y_vals[fin],
    })
    return naf, curve_df


def cox_snell_residuals_plot(
    residuals: np.ndarray,
    events: np.ndarray,
    title: str = "Cox-Snell Residual Diagnostic (Overall Model Fit)",
    xaxis_title: str = "Cox-Snell Residuals",
    yaxis_title: str = "Estimated Cumulative Hazard H(r)",
    color: str = '#2a9d8f',
    height: int = 500,
    width: int = 700,
    backend: str = "plotly",
    naf: Optional[NelsonAalenFitter] = None,
):
    """
    Plot Nelson-Aalen cumulative hazard of Cox-Snell residuals against the
    45-degree Exponential(1) reference line.

    Args:
        residuals: Subject-level Cox-Snell residuals ``H_0(T_i) * exp(X_i beta)``.
        events: Original binary event indicators (1=event, 0=censored).
        title: Plot title.
        xaxis_title: X-axis label.
        yaxis_title: Y-axis label.
        color: Line color for the Nelson-Aalen curve.
        height: Figure height in pixels.
        width: Figure width in pixels.
        backend: ``"plotly"`` or ``"matplotlib"``.
        naf: Optional pre-fitted NelsonAalenFitter.

    Returns:
        Plotly Figure or Matplotlib Figure.
    """
    if naf is not None:
        ch = naf.cumulative_hazard_
        x_vals = ch.index.to_numpy(dtype=float)
        y_vals = ch.iloc[:, 0].to_numpy(dtype=float)
        fin = np.isfinite(x_vals) & np.isfinite(y_vals)
        curve_df = pd.DataFrame({
            'cox_snell': x_vals[fin],
            'cumulative_hazard': y_vals[fin],
        })
        if hasattr(naf, 'event_table') and 'observed' in naf.event_table.columns:
            n_events: Optional[int] = int(naf.event_table['observed'].sum())
        elif events is not None:
            e_arr = np.asarray(events, dtype=float).ravel()
            n_events = int(np.sum(np.isfinite(e_arr) & (e_arr > 0.0)))
        else:
            n_events = None
    else:
        naf_fitted, curve_df = compute_cox_snell_nelson_aalen(residuals, events)
        if (
            naf_fitted is not None
            and hasattr(naf_fitted, 'event_table')
            and 'observed' in naf_fitted.event_table.columns
        ):
            n_events = int(naf_fitted.event_table['observed'].sum())
        else:
            n_events = 0

    if backend == "plotly":
        return _cox_snell_plotly(
            curve_df=curve_df,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            color=color,
            height=height,
            width=width,
            n_events=n_events,
        )
    elif backend == "matplotlib":
        return _cox_snell_matplotlib(
            curve_df=curve_df,
            title=title,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            color=color,
            height=height,
            width=width,
            n_events=n_events,
        )
    else:
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")


def _cox_snell_axis_bounds(curve_df: pd.DataFrame) -> Tuple[float, float]:
    """Compute reference-line upper endpoint and axis upper limit for Cox-Snell plots."""
    if curve_df.empty:
        return 1.0, 1.05
    max_x = float(np.nanmax(curve_df['cox_snell'].to_numpy(dtype=float)))
    max_y = float(np.nanmax(curve_df['cumulative_hazard'].to_numpy(dtype=float)))
    ref_max = max(max_x, max_y)
    if not np.isfinite(ref_max) or ref_max <= 0.0:
        ref_max = 1.0
    return ref_max, ref_max * 1.05


def _cox_snell_plotly(
    curve_df: pd.DataFrame,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int,
    n_events: Optional[int] = None,
) -> go.Figure:
    """Build Plotly Cox-Snell residual diagnostic plot."""
    ref_max, axis_max = _cox_snell_axis_bounds(curve_df)
    fig = go.Figure()

    if len(curve_df) == 1:
        fig.add_trace(go.Scatter(
            x=curve_df['cox_snell'].to_numpy(dtype=float),
            y=curve_df['cumulative_hazard'].to_numpy(dtype=float),
            mode='markers',
            marker=dict(color=color, size=9),
            name='Nelson-Aalen Cumulative Hazard',
            hovertemplate='Cox-Snell r: %{x:.3f}<br>H(r): %{y:.3f}<extra></extra>',
        ))
    elif len(curve_df) >= 2:
        fig.add_trace(go.Scatter(
            x=curve_df['cox_snell'].to_numpy(dtype=float),
            y=curve_df['cumulative_hazard'].to_numpy(dtype=float),
            mode='lines',
            line=dict(color=color, width=2, shape='hv'),
            name='Nelson-Aalen Cumulative Hazard',
            hovertemplate='Cox-Snell r: %{x:.3f}<br>H(r): %{y:.3f}<extra></extra>',
        ))

    fig.add_trace(go.Scatter(
        x=[0.0, ref_max],
        y=[0.0, ref_max],
        mode='lines',
        line=dict(color='#555555', width=1.5, dash='dash'),
        name='45° Reference (y = x)',
        hoverinfo='skip',
    ))

    annotations = []
    if curve_df.empty:
        annotations.append(dict(
            text="No valid finite Cox-Snell residuals available.",
            xref='paper',
            yref='paper',
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color='#555555'),
            xanchor='center',
        ))
    elif n_events == 0:
        annotations.append(dict(
            text=_COX_SNELL_ZERO_EVENTS_NOTE,
            xref='paper',
            yref='paper',
            x=0.5,
            y=0.88,
            showarrow=False,
            font=dict(size=11, color='#555555'),
            xanchor='center',
        ))
    elif len(curve_df) == 1:
        annotations.append(dict(
            text=_COX_SNELL_SINGLE_POINT_NOTE,
            xref='paper',
            yref='paper',
            x=0.5,
            y=0.88,
            showarrow=False,
            font=dict(size=11, color='#555555'),
            xanchor='center',
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        xaxis=dict(range=[0.0, axis_max]),
        yaxis=dict(range=[0.0, axis_max]),
        height=height,
        width=width,
        annotations=annotations,
        template='plotly_white',
    )
    return fig


def _cox_snell_matplotlib(
    curve_df: pd.DataFrame,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    color: str,
    height: int,
    width: int,
    n_events: Optional[int] = None,
) -> plt.Figure:
    """Build Matplotlib Cox-Snell residual diagnostic plot."""
    ref_max, axis_max = _cox_snell_axis_bounds(curve_df)
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0))

    if len(curve_df) == 1:
        ax.scatter(
            curve_df['cox_snell'].to_numpy(dtype=float),
            curve_df['cumulative_hazard'].to_numpy(dtype=float),
            color=color,
            s=45,
            zorder=4,
            label='Nelson-Aalen Cumulative Hazard',
        )
    elif len(curve_df) >= 2:
        ax.step(
            curve_df['cox_snell'].to_numpy(dtype=float),
            curve_df['cumulative_hazard'].to_numpy(dtype=float),
            where='post',
            color=color,
            linewidth=2,
            label='Nelson-Aalen Cumulative Hazard',
        )

    if curve_df.empty:
        ax.text(
            0.5,
            0.5,
            "No valid finite Cox-Snell residuals available.",
            transform=ax.transAxes,
            ha='center',
            va='center',
            fontsize=10,
            color='#555555',
        )
    elif n_events == 0:
        ax.text(
            0.5,
            0.88,
            _COX_SNELL_ZERO_EVENTS_NOTE,
            transform=ax.transAxes,
            ha='center',
            va='center',
            fontsize=9,
            color='#555555',
        )
    elif len(curve_df) == 1:
        ax.text(
            0.5,
            0.88,
            _COX_SNELL_SINGLE_POINT_NOTE,
            transform=ax.transAxes,
            ha='center',
            va='center',
            fontsize=9,
            color='#555555',
        )

    ax.plot(
        [0.0, ref_max],
        [0.0, ref_max],
        color='#555555',
        linestyle='--',
        linewidth=1.5,
        label='45° Reference (y = x)',
    )
    ax.set_xlim(0.0, axis_max)
    ax.set_ylim(0.0, axis_max)
    ax.set_xlabel(xaxis_title)
    ax.set_ylabel(yaxis_title)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig


def _resolve_dfbeta_x_axis(index: pd.Index) -> Tuple[np.ndarray, List[str], str]:
    """
    Resolve plotting x-coordinates, display observation labels, and x-axis title
    while preserving observation index identity for numeric and non-numeric indices.
    """
    labels = [str(idx) for idx in index]
    if (
        len(index) > 0
        and pd.api.types.is_numeric_dtype(index)
        and not pd.api.types.is_bool_dtype(index)
    ):
        x_num = np.asarray(index, dtype=float)
        if np.all(np.isfinite(x_num)):
            return x_num, labels, "Observation Index"
    return np.arange(len(index), dtype=float), labels, "Observation Order"


def _top_influence_positions(values: np.ndarray, top_n: int) -> np.ndarray:
    """Return indices of up to top_n largest non-zero |dfbeta| observations."""
    if top_n <= 0 or len(values) == 0:
        return np.array([], dtype=int)
    abs_vals = np.abs(values)
    nonzero = np.where(abs_vals > 0.0)[0]
    if len(nonzero) == 0:
        return np.array([], dtype=int)
    order = nonzero[np.argsort(-abs_vals[nonzero], kind='mergesort')]
    return order[:min(top_n, len(order))]


def dfbeta_plot(
    dfbeta_df: pd.DataFrame,
    title: str = "dfbeta Influence Diagnostic (Cox PH)",
    color: str = '#2a9d8f',
    highlight_color: str = '#e76f51',
    height: Optional[int] = None,
    width: Optional[int] = None,
    backend: str = "plotly",
    max_panels_per_fig: int = 6,
    annotate_top_n: int = 3,
) -> Union[go.Figure, plt.Figure, List[go.Figure], List[plt.Figure]]:
    """
    Plot per-covariate ``dfbeta`` (``delta_beta``) influence diagnostics for a
    fitted Cox PH model.

    Displays one panel per covariate in a clean faceted layout (paginating into
    multiple figures when the number of covariates exceeds ``max_panels_per_fig``)
    to avoid plot clutter. Highlighting of the largest ``|dfbeta|`` observations
    is strictly an exploratory visual aid and must not be interpreted as a formal
    test of statistical significance.

    Args:
        dfbeta_df: DataFrame of ``delta_beta`` residuals indexed by observation
            index with columns corresponding to fitted model covariates.
        title: Overall figure title.
        color: Marker color for observations.
        highlight_color: Marker color for top absolute influence annotations.
        height: Optional figure height in pixels (auto-sized by panel grid if None).
        width: Optional figure width in pixels (auto-sized by panel grid if None).
        backend: ``"plotly"`` or ``"matplotlib"``.
        max_panels_per_fig: Maximum covariate panels per figure before pagination
            (default 6).
        annotate_top_n: Number of largest ``|dfbeta|`` observations to label per
            covariate panel as an exploratory visual aid (default 3).

    Returns:
        Single Plotly/Matplotlib Figure when ``n_covariates <= max_panels_per_fig``,
        or a list of Figures when paginated across multiple figures.
    """
    if not isinstance(dfbeta_df, pd.DataFrame):
        raise ValueError("dfbeta_df must be a pandas DataFrame.")
    if backend not in ("plotly", "matplotlib"):
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'. Received: {backend}")
    if max_panels_per_fig < 1:
        raise ValueError("max_panels_per_fig must be >= 1.")

    raw_cols = list(dfbeta_df.columns)
    if len(raw_cols) == 0:
        pages: List[List] = [[]]
    else:
        pages = [
            raw_cols[i:i + max_panels_per_fig]
            for i in range(0, len(raw_cols), max_panels_per_fig)
        ]

    figs = []
    n_pages = len(pages)
    for page_idx, page_cols in enumerate(pages):
        page_title = (
            f"{title} ({page_idx + 1}/{n_pages})" if n_pages > 1 else title
        )
        page_df = dfbeta_df[page_cols] if page_cols else dfbeta_df
        if backend == "plotly":
            figs.append(_dfbeta_page_plotly(
                page_df=page_df,
                covariates=page_cols,
                title=page_title,
                color=color,
                highlight_color=highlight_color,
                height=height,
                width=width,
                annotate_top_n=annotate_top_n,
            ))
        else:
            figs.append(_dfbeta_page_matplotlib(
                page_df=page_df,
                covariates=page_cols,
                title=page_title,
                color=color,
                highlight_color=highlight_color,
                height=height,
                width=width,
                annotate_top_n=annotate_top_n,
            ))

    return figs[0] if len(figs) == 1 else figs


def _dfbeta_grid_shape(
    n_panels: int,
    height: Optional[int],
    width: Optional[int],
) -> Tuple[int, int, int, int]:
    """Compute (n_rows, n_cols, width_px, height_px) for a dfbeta figure page."""
    if n_panels <= 0:
        return 1, 1, width or 700, height or 420
    n_cols = 1 if n_panels <= 3 else 2
    n_rows = int(np.ceil(n_panels / n_cols))
    eff_width = width if width is not None else (750 if n_cols == 1 else 980)
    eff_height = height if height is not None else max(420, n_rows * 250 + 130)
    return n_rows, n_cols, eff_width, eff_height


def _dfbeta_page_plotly(
    page_df: pd.DataFrame,
    covariates: List[str],
    title: str,
    color: str,
    highlight_color: str,
    height: Optional[int],
    width: Optional[int],
    annotate_top_n: int,
) -> go.Figure:
    """Build one Plotly page of faceted dfbeta influence panels."""
    n_panels = len(covariates)
    n_rows, n_cols, eff_width, eff_height = _dfbeta_grid_shape(n_panels, height, width)

    if n_panels == 0:
        fig = go.Figure()
        fig.update_layout(
            title=title,
            height=eff_height,
            width=eff_width,
            annotations=[dict(
                text="No covariates available for dfbeta diagnostic.",
                xref='paper',
                yref='paper',
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=12, color='#555555'),
            )],
            template='plotly_white',
        )
        return fig

    x_all, obs_labels_all, xaxis_title = _resolve_dfbeta_x_axis(page_df.index)
    cov_titles = [str(col) for col in covariates]
    v_spacing = min(0.16, 0.45 / max(n_rows, 1)) if n_rows > 1 else 0.1
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=cov_titles,
        vertical_spacing=v_spacing,
        horizontal_spacing=0.10,
    )

    for idx, col in enumerate(covariates):
        col_label = str(col)
        r = idx // n_cols + 1
        c = idx % n_cols + 1
        y_raw = page_df[col].to_numpy(dtype=float)
        valid = np.isfinite(x_all) & np.isfinite(y_raw)
        x_v = x_all[valid]
        y_v = y_raw[valid]
        lbl_v = [obs_labels_all[i] for i in np.where(valid)[0]]

        fig.add_hline(
            y=0.0,
            line_dash="dash",
            line_color="#555555",
            opacity=0.7,
            row=r,
            col=c,
        )

        if len(y_v) == 0:
            fig.add_trace(
                go.Scatter(
                    x=[],
                    y=[],
                    mode='markers',
                    name=col_label,
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
            axis_suffix = "" if idx == 0 else str(idx + 1)
            fig.add_annotation(
                text="No finite dfbeta values.",
                xref=f"x{axis_suffix} domain",
                yref=f"y{axis_suffix} domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=10, color='#555555'),
                xanchor='center',
                yanchor='middle',
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x_v,
                    y=y_v,
                    mode='markers',
                    marker=dict(color=color, size=7, opacity=0.72),
                    customdata=lbl_v,
                    name=col_label,
                    showlegend=False,
                    hovertemplate=(
                        f'Covariate: {col_label}<br>Obs: %{{customdata}}'
                        f'<br>delta_beta (Δβ): %{{y:.5f}}<extra></extra>'
                    ),
                ),
                row=r,
                col=c,
            )
            top_pos = _top_influence_positions(y_v, annotate_top_n)
            if len(top_pos) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=x_v[top_pos],
                        y=y_v[top_pos],
                        mode='markers+text',
                        marker=dict(color=highlight_color, size=8, opacity=0.95),
                        text=[lbl_v[p] for p in top_pos],
                        textposition='top center',
                        textfont=dict(size=9, color='#333333'),
                        customdata=[lbl_v[p] for p in top_pos],
                        name=f"{col_label} (largest |delta_beta|)",
                        showlegend=False,
                        hovertemplate=(
                            f'Covariate: {col_label}<br>Obs: %{{customdata}}'
                            f'<br>delta_beta (Δβ): %{{y:.5f}}<extra></extra>'
                        ),
                    ),
                    row=r,
                    col=c,
                )

        if r == n_rows or idx + n_cols >= n_panels:
            fig.update_xaxes(title_text=xaxis_title, row=r, col=c)
        fig.update_yaxes(title_text=_DFBETA_YAXIS_LABEL, row=r, col=c)

    fig.add_annotation(
        text=_DFBETA_NOTE,
        xref='paper',
        yref='paper',
        x=0.5,
        y=-0.12 if n_rows > 1 else -0.18,
        showarrow=False,
        font=dict(size=10, color='#555555'),
        xanchor='center',
    )
    fig.update_layout(
        title=title,
        height=eff_height,
        width=eff_width,
        margin=dict(t=70, b=85),
        template='plotly_white',
    )
    return fig


def _dfbeta_page_matplotlib(
    page_df: pd.DataFrame,
    covariates: List[str],
    title: str,
    color: str,
    highlight_color: str,
    height: Optional[int],
    width: Optional[int],
    annotate_top_n: int,
) -> plt.Figure:
    """Build one Matplotlib page of faceted dfbeta influence panels."""
    n_panels = len(covariates)
    n_rows, n_cols, eff_width, eff_height = _dfbeta_grid_shape(n_panels, height, width)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(eff_width / 100.0, eff_height / 100.0),
        squeeze=False,
    )
    flat_axes = axes.ravel()

    if n_panels == 0:
        ax = flat_axes[0]
        ax.text(
            0.5,
            0.5,
            "No covariates available for dfbeta diagnostic.",
            transform=ax.transAxes,
            ha='center',
            va='center',
            fontsize=10,
            color='#555555',
        )
        ax.set_title(title)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        return fig

    x_all, obs_labels_all, xaxis_title = _resolve_dfbeta_x_axis(page_df.index)

    for idx, col in enumerate(covariates):
        ax = flat_axes[idx]
        y_raw = page_df[col].to_numpy(dtype=float)
        valid = np.isfinite(x_all) & np.isfinite(y_raw)
        x_v = x_all[valid]
        y_v = y_raw[valid]
        lbl_v = [obs_labels_all[i] for i in np.where(valid)[0]]

        ax.axhline(y=0.0, color='#555555', linestyle='--', linewidth=1.2, alpha=0.7)

        if len(y_v) == 0:
            ax.text(
                0.5,
                0.5,
                "No finite dfbeta values.",
                transform=ax.transAxes,
                ha='center',
                va='center',
                fontsize=9,
                color='#555555',
            )
        else:
            ax.scatter(x_v, y_v, color=color, s=28, alpha=0.72)
            top_pos = _top_influence_positions(y_v, annotate_top_n)
            if len(top_pos) > 0:
                ax.scatter(
                    x_v[top_pos],
                    y_v[top_pos],
                    color=highlight_color,
                    s=36,
                    alpha=0.95,
                    zorder=4,
                )
                for p in top_pos:
                    ax.annotate(
                        lbl_v[p],
                        (x_v[p], y_v[p]),
                        textcoords='offset points',
                        xytext=(0, 5),
                        ha='center',
                        fontsize=8,
                        color='#333333',
                    )

        ax.set_title(str(col), fontsize=10)
        ax.set_ylabel(_DFBETA_YAXIS_LABEL)
        if (idx // n_cols) == (n_rows - 1) or idx + n_cols >= n_panels:
            ax.set_xlabel(xaxis_title)
        ax.grid(alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Hide unused grid axes when n_panels < n_rows * n_cols
    for extra_ax in flat_axes[n_panels:]:
        extra_ax.set_visible(False)

    fig.suptitle(title, fontsize=12, y=0.98)
    fig.text(
        0.5,
        0.01,
        _DFBETA_NOTE,
        ha='center',
        va='bottom',
        fontsize=8,
        color='#555555',
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    return fig