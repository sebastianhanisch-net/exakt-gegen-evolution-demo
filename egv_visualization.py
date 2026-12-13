"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.
Fronten bis etwa 2000 Punkte werden direkt gezeichnet (kein Ausdünnen)."""

import numpy as np
import plotly.graph_objects as go

import egv_constants as C

X_TITLE, Y_TITLE = "Erlös (Summe)", "Pünktlichkeitsgewinn (Summe)"


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_front(F, found_frac, supported, n_runs: int):
    """Die exakte Front; Farbe = in wie vielen Läufen der Punkt im Archiv liegt (alle / ein Teil / kein Lauf); Raute = unterstützter Punkt (obere konvexe Hülle)."""
    F = np.asarray(F)
    fig = go.Figure()
    cats = ((found_frac >= 1.0 - 1e-12, C.COLOR_ALL, f"in allen {n_runs} Läufen gefunden"), ((found_frac > 0) & (found_frac < 1.0 - 1e-12), C.COLOR_SOME, "in einem Teil der Läufe gefunden"),
            (found_frac <= 0, C.COLOR_NONE, "in keinem Lauf gefunden"))
    for sel, color, label in cats:
        if not sel.any():
            continue
        for sup, symbol, suffix in ((True, "diamond", " (unterstützt)"), (False, "circle", "")):
            m = sel & (supported == sup)
            if not m.any():
                continue
            fig.add_trace(go.Scatter(x=F[m, 0], y=F[m, 1], mode="markers", marker=dict(color=color, size=9 if sup else 7, symbol=symbol, line=dict(width=0.5, color="white")),
                                     name=label + suffix, customdata=np.round(100 * found_frac[m], 0),
                                     hovertemplate="Erlös %{x}, Pünktlichkeit %{y}<br>gefunden in %{customdata:.0f} % der Läufe<extra></extra>"))
    fig.update_xaxes(title_text=X_TITLE)
    fig.update_yaxes(title_text=Y_TITLE)
    return _base(fig, 380)


def build_budget(series, ymin: float = 0.0):
    """series: [(Name, Farbe, [(Auswertungen, Anteil)])] -> Anteil gefundener Frontpunkte gegen Auswertungen (logarithmische Achse)."""
    fig = go.Figure()
    for name, color, rows in series:
        fig.add_trace(go.Scatter(x=[r[0] for r in rows], y=[r[1] for r in rows], mode="lines+markers", line=dict(color=color, width=3), name=name,
                                 hovertemplate="%{x:,.0f} Auswertungen: %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Auswertungen (Budget)", type="log")
    fig.update_yaxes(title_text="Anteil gefundener Frontpunkte", range=[ymin, 1.02])
    return _base(fig)


def build_bars(labels, values, errors=None, ytitle="", colors=None, height=320, yrange=None, fmt="%{y:.3f}"):
    fig = go.Figure(go.Bar(x=list(labels), y=list(values), marker_color=colors or C.COLOR_LINE, error_y=dict(type="data", array=list(errors), visible=True) if errors is not None else None,
                           hovertemplate="%{x}: " + fmt + "<extra></extra>"))
    fig.update_yaxes(title_text=ytitle, **({"range": yrange} if yrange else {}))
    return _base(fig, height)


def build_grouped(cats, series, ytitle="", yrange=None, height=330):
    """series: [(Name, Farbe, Werte)] je Kategorie nebeneinander."""
    fig = go.Figure()
    for name, color, vals in series:
        fig.add_trace(go.Bar(x=list(cats), y=list(vals), name=name, marker_color=color, hovertemplate="%{x}, " + name + ": %{y:.3f}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=ytitle, **({"range": yrange} if yrange else {}))
    return _base(fig, height)


def build_selection(F, idx, opt_idx=None, rule_label="Regel"):
    """Die Front (grau), die gewählten Punkte der Regel (Farbe) und optional die optimale Auswahl (Ring)."""
    F = np.asarray(F)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=F[:, 0], y=F[:, 1], mode="markers", marker=dict(color=C.COLOR_GREY, size=6), name="Front", hoverinfo="skip"))
    if opt_idx:
        fig.add_trace(go.Scatter(x=F[opt_idx, 0], y=F[opt_idx, 1], mode="markers", marker=dict(color="rgba(0,0,0,0)", size=15, line=dict(width=2, color=C.COLOR_B)), name=f"optimal ({len(opt_idx)} Punkte)"))
    if idx:
        fig.add_trace(go.Scatter(x=F[idx, 0], y=F[idx, 1], mode="markers", marker=dict(color=C.COLOR_LINE, size=9), name=f"{rule_label} ({len(idx)} Punkte)"))
    fig.update_xaxes(title_text=X_TITLE)
    fig.update_yaxes(title_text=Y_TITLE)
    return _base(fig, 360)

