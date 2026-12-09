"""Pestaña 3: Diagnóstico."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import dcc, html

from src.data_loader import ALL_COUNTRIES_LABEL, get_tab3_data
from src.theme import GRAPH_CONFIG, PALETTE, apply_clean_layout


def build_tab3_scatter_fig(data: dict) -> go.Figure:
    """Dispersión por cuadrantes con recta de regresión."""
    df = data["scatter_df"]
    ols_df = data["ols_df"]
    pollutant = data["pollutant"]
    focus_country = data["focus_country"]
    x_med = data["x_median"]
    y_med = data["y_median"]
    measure = data["measure"]
    metric = data["metric"]

    x_min = float(df[pollutant].min()) * 0.84
    x_max = float(df[pollutant].max()) * 1.10
    y_min = 0.0
    y_max = float(max(df["health_val"].max(), ols_df["y_upper"].max())) * 1.24

    fig = go.Figure()

    # Cuadrante de alto riesgo
    fig.add_shape(
        type="rect",
        x0=x_med,
        x1=x_max,
        y0=y_med,
        y1=y_max,
        fillcolor="rgba(224, 90, 90, 0.08)",
        line={"width": 0},
        layer="below",
    )

    # Intervalo de confianza del 95%
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([ols_df["x"].to_numpy(), ols_df["x"].to_numpy()[::-1]]),
            y=np.concatenate([ols_df["y_upper"].to_numpy(), ols_df["y_lower"].to_numpy()[::-1]]),
            fill="toself",
            fillcolor="rgba(42, 123, 118, 0.11)",
            line={"color": "rgba(0,0,0,0)"},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Recta de regresión
    fig.add_trace(
        go.Scatter(
            x=ols_df["x"],
            y=ols_df["y_hat"],
            mode="lines",
            line={"color": "#263432", "width": 2.1},
            name="Regresión OLS",
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Países (tamaño según AVISA)
    others = df[~df["is_focus"]].copy()
    avisa_min = float(df["total_avisa"].min())
    avisa_span = max(float(df["total_avisa"].max()) - avisa_min, 1.0)
    sizes_others = 9.0 + ((others["total_avisa"] - avisa_min) / avisa_span) * 15.0

    bubble_colors = [
        "rgba(232, 168, 56, 0.82)" if q == "Alto Riesgo (Crítico)" else "rgba(59, 110, 108, 0.72)"
        for q in others["quadrant"]
    ]

    unit = "por 100k" if metric == "Tasa" else measure.lower()
    y_fmt = "%{y:,.1f}" if metric == "Tasa" else "%{y:,.0f}"
    lo_fmt = "%{customdata[4]:,.1f}" if metric == "Tasa" else "%{customdata[4]:,.0f}"
    hi_fmt = "%{customdata[5]:,.1f}" if metric == "Tasa" else "%{customdata[5]:,.0f}"
    fig.add_trace(
        go.Scatter(
            x=others[pollutant],
            y=others["health_val"],
            mode="markers",
            marker={
                "size": sizes_others,
                "color": bubble_colors,
                "line": {"color": "#FFFFFF", "width": 1.1},
            },
            customdata=list(
                zip(
                    others["location_name"],
                    others["quadrant"],
                    others["total_avisa"],
                    others["iso3"],
                    others["health_lower"],
                    others["health_upper"],
                )
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[3]})<br>"
                f"{pollutant} (SEV): <b>%{{x:.1f}}</b> (0–100)<br>"
                f"{measure}: <b>{y_fmt}</b> {unit} (IC IHME: {lo_fmt}–{hi_fmt})<br>"
                "AVISAs (est. por 100k): <b>%{customdata[2]:,.0f}</b><br>"
                "Cuadrante: %{customdata[1]}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # País seleccionado
    focus_df = df[df["is_focus"]]
    if not focus_df.empty:
        f_row = focus_df.iloc[0]
        f_lo = f"{float(f_row['health_lower']):,.1f}" if metric == "Tasa" else f"{float(f_row['health_lower']):,.0f}"
        f_hi = f"{float(f_row['health_upper']):,.1f}" if metric == "Tasa" else f"{float(f_row['health_upper']):,.0f}"
        fig.add_trace(
            go.Scatter(
                x=[f_row[pollutant]],
                y=[f_row["health_val"]],
                mode="markers+text",
                text=[f"<b>{focus_country}</b>"],
                textposition="top center",
                textfont={"size": 11.5, "color": PALETTE["coral_deep"]},
                marker={
                    "size": 16,
                    "color": PALETTE["coral_deep"],
                    "line": {"color": "#FFFFFF", "width": 2.4},
                },
                hovertemplate=(
                    f"<b>{focus_country}</b> (Foco · {f_row['iso3']})<br>"
                    f"{pollutant} (SEV): <b>%{{x:.1f}}</b> (0–100)<br>"
                    f"{measure}: <b>{y_fmt}</b> {unit} (IC IHME: {f_lo}–{f_hi})<br>"
                    f"Cuadrante: <b>{f_row['quadrant']}</b><extra></extra>"
                ),
                showlegend=False,
            )
        )

    # Etiquetas de países de referencia
    ref_offsets = {
        "India": (-18, -14),
        "China": (6, -14),
        "Alemania": (0, 14),
        "Japón": (16, -12),
    }
    for ref_c, (xsh, ysh) in ref_offsets.items():
        if ref_c == focus_country:
            continue
        sub_r = df[df["location_name"] == ref_c]
        if sub_r.empty:
            continue
        r0 = sub_r.iloc[0]
        fig.add_annotation(
            x=float(r0[pollutant]),
            y=float(r0["health_val"]),
            text=ref_c,
            showarrow=False,
            xshift=xsh,
            yshift=ysh,
            font={"size": 9.8, "color": PALETTE["text_secondary"]},
        )

    # Medianas
    fig.add_hline(
        y=y_med,
        line_dash="dot",
        line_color="#73837E",
        line_width=1.2,
    )
    fig.add_vline(
        x=x_med,
        line_dash="dot",
        line_color="#73837E",
        line_width=1.2,
    )

    # Etiquetas de cuadrantes
    fig.add_annotation(
        x=x_max * 0.97,
        y=y_max * 0.96,
        text="<b>Alto Riesgo<br>(Crítico)</b>",
        xanchor="right",
        yanchor="top",
        showarrow=False,
        font={"size": 10.5, "color": PALETTE["coral_deep"]},
    )
    fig.add_annotation(
        x=x_min + (x_max - x_min) * 0.02,
        y=y_max * 0.96,
        text="<b>Baja Exposición /<br>Alta Mortalidad</b>",
        xanchor="left",
        yanchor="top",
        showarrow=False,
        font={"size": 10, "color": PALETTE["text_secondary"]},
    )
    fig.add_annotation(
        x=x_max * 0.97,
        y=y_max * 0.05,
        text="<b>Alta Exposición<br>(Resilientes)</b>",
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        font={"size": 10, "color": PALETTE["teal"]},
    )
    fig.add_annotation(
        x=x_min + (x_max - x_min) * 0.02,
        y=y_max * 0.05,
        text="<b>Bajo Riesgo</b>",
        xanchor="left",
        yanchor="bottom",
        showarrow=False,
        font={"size": 10, "color": PALETTE["teal_slate"]},
    )

    apply_clean_layout(fig, height=430, margin={"l": 48, "r": 14, "t": 12, "b": 42}, show_legend=False)
    fig.update_xaxes(
        title={"text": f"Exposición a {pollutant} (Índice SEV)", "font": {"size": 11}},
        range=[x_min, x_max],
        gridcolor=PALETTE["grid"],
        linecolor="#DCE3E0",
        tickfont={"size": 10.5, "color": PALETTE["text_secondary"]},
    )
    fig.update_yaxes(
        title={
            "text": f"{measure} (por 100k)" if metric == "Tasa" else f"{measure} (Número)",
            "font": {"size": 11},
        },
        range=[y_min, y_max],
        gridcolor=PALETTE["grid"],
        linecolor="#DCE3E0",
        tickfont={"size": 10.5, "color": PALETTE["text_secondary"]},
    )
    return fig


def build_tab3_joint_fig(data: dict) -> go.Figure:
    """Evolución conjunta salud vs contaminante (base 2014 = 100)."""
    joint_df = data["joint_df"]
    pollutant = data["pollutant"]
    measure = data["measure"]
    metric = data["metric"]
    unit = "por 100k" if metric == "Tasa" else measure.lower()
    raw_fmt = "%{customdata[0]:,.1f}" if metric == "Tasa" else "%{customdata[0]:,.0f}"
    lo_fmt = "%{customdata[1]:,.1f}" if metric == "Tasa" else "%{customdata[1]:,.0f}"
    hi_fmt = "%{customdata[2]:,.1f}" if metric == "Tasa" else "%{customdata[2]:,.0f}"

    fig = go.Figure()

    fig.add_hline(
        y=100,
        line_dash="dot",
        line_color="#C4CECA",
        line_width=1.1,
    )

    fig.add_trace(
        go.Scatter(
            x=joint_df["year"],
            y=joint_df["health_idx"],
            mode="lines+markers",
            name=f"{measure} ({'Tasa' if metric == 'Tasa' else 'Número'})",
            line={"color": PALETTE["teal"], "width": 2.8, "shape": "spline", "smoothing": 0.9},
            marker={"size": 5, "color": PALETTE["teal"]},
            customdata=list(zip(joint_df["health_raw"], joint_df["health_lower"], joint_df["health_upper"])),
            hovertemplate=(
                f"<b>%{{x}}</b><br>{measure} (Base 100): <b>%{{y:.1f}}</b><br>"
                f"Valor real: <b>{raw_fmt}</b> {unit}<br>"
                f"IC IHME 95%: {lo_fmt} – {hi_fmt} {unit}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=joint_df["year"],
            y=joint_df["pollutant_idx"],
            mode="lines+markers",
            name=f"Exposición a {pollutant}",
            line={"color": PALETTE["amber"], "width": 2.6, "shape": "spline", "smoothing": 0.9},
            marker={"size": 5, "color": PALETTE["amber"]},
            customdata=joint_df["pollutant_raw"],
            hovertemplate=(
                f"<b>%{{x}}</b><br>{pollutant} (Base 100): <b>%{{y:.1f}}</b><br>"
                "Exposición SEV: <b>%{customdata:.2f}</b> (0–100)<extra></extra>"
            ),
        )
    )

    apply_clean_layout(fig, height=320, margin={"l": 44, "r": 14, "t": 32, "b": 32})
    fig.update_xaxes(
        dtick=2,
        showgrid=False,
        linecolor="#DCE3E0",
        tickfont={"size": 10.5, "color": PALETTE["text_secondary"]},
    )
    fig.update_yaxes(
        title={"text": "Índice (2014 = 100)", "font": {"size": 10.5}},
        gridcolor=PALETTE["grid"],
        tickfont={"size": 10.5, "color": PALETTE["text_secondary"]},
    )
    return fig


def build_tab3_parcoords_fig(data: dict) -> go.Figure:
    """Coordenadas paralelas de los países con mayor mortalidad."""
    pdf = data["parcoords_df"]
    full_df = data["scatter_df"]

    # Eje de países ordenado por mortalidad
    order = pdf.sort_values("mort_rank")
    n = len(order)
    pos = {loc: n - i for i, loc in enumerate(order["location_name"])}
    country_labels = [f"{int(r)}. {loc}" for loc, r in zip(order["location_name"], order["mort_rank"])]

    dims = [
        {
            "label": "País",
            "values": pdf["location_name"].map(pos),
            "tickvals": [pos[loc] for loc in order["location_name"]],
            "ticktext": country_labels,
            "range": [0.5, n + 0.5],
        },
        {
            "label": "PM2.5 (SEV)",
            "values": pdf["PM2.5"],
            "range": [0, max(75.0, float(full_df["PM2.5"].max()) * 1.05)],
        },
        {
            "label": "NO2 (SEV)",
            "values": pdf["NO2"],
            "range": [0, max(50.0, float(full_df["NO2"].max()) * 1.05)],
        },
        {
            "label": "Ozono (SEV)",
            "values": pdf["Ozono"],
            "range": [0, max(48.0, float(full_df["Ozono"].max()) * 1.05)],
        },
        {
            "label": "Mort. Asma",
            "values": pdf["asma_mort"],
            "range": [0, max(16.0, float(full_df["asma_mort"].max()) * 1.08)],
        },
        {
            "label": "Mort. EPOC",
            "values": pdf["epoc_mort"],
            "range": [0, max(70.0, float(full_df["epoc_mort"].max()) * 1.08)],
        },
    ]

    fig = go.Figure(
        go.Parcoords(
            line={
                "color": pdf["highlight"],
                "colorscale": [
                    [0.0, "#B0BCB8"],
                    [0.49, "#B0BCB8"],
                    [0.51, "#D9383A"],
                    [1.0, "#D9383A"],
                ],
                "cmin": 0,
                "cmax": 1,
                "showscale": False,
            },
            unselected={"line": {"color": "#D4DDD9", "opacity": 0.35}},
            dimensions=dims,
            labelfont={"size": 10.8, "color": PALETTE["text_primary"]},
            tickfont={"size": 9.8, "color": PALETTE["text_secondary"]},
            rangefont={"size": 9.5, "color": PALETTE["text_muted"]},
        )
    )

    # Margen según el nombre más largo
    longest = max(len(t) for t in country_labels)
    apply_clean_layout(
        fig,
        height=405,
        margin={"l": min(24 + int(longest * 5.4), 210), "r": 40, "t": 48, "b": 22},
        show_legend=False,
    )
    return fig


def build_tab3_heatmap_fig(data: dict) -> go.Figure:
    """Mapa de calor de correlaciones."""
    cm = data["corr_matrix_df"]
    rho_df = data.get("corr_spearman_df", cm)
    z_vals = cm.to_numpy(dtype=float)
    rho_vals = rho_df.to_numpy(dtype=float)
    x_labels = cm.columns.tolist()
    y_labels = cm.index.tolist()

    fig = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            customdata=rho_vals,
            text=np.vectorize(lambda v: f"{v:.2f}")(z_vals),
            texttemplate="<b>%{text}</b>",
            textfont={"size": 11.5, "color": "#FFFFFF"},
            colorscale=[
                [0.0, "#1D524F"],
                [0.33, "#4A7874"],
                [0.67, "#C7A348"],
                [1.0, "#D97925"],
            ],
            zmin=-0.5,
            zmax=1.0,
            showscale=False,
            xgap=4,
            ygap=4,
            hovertemplate=(
                "<b>%{y}</b> vs <b>%{x}</b><br>"
                "Pearson (r): <b>%{z:.2f}</b><br>"
                "Spearman (ρ): <b>%{customdata:.2f}</b><extra></extra>"
            ),
        )
    )

    apply_clean_layout(
        fig,
        height=320,
        margin={"l": 56, "r": 10, "t": 8, "b": 34},
        show_legend=False,
    )
    fig.update_xaxes(
        side="bottom",
        showgrid=False,
        tickfont={"size": 11, "color": PALETTE["text_primary"]},
    )
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        tickfont={"size": 11, "color": PALETTE["text_primary"]},
    )
    return fig


def render_tab3(
    country: str = ALL_COUNTRIES_LABEL,
    disease: str = "Asma",
    measure: str = "Muertes",
    metric: str = "Tasa",
    year: int = 2023,
    pollutant: str = "PM2.5",
    top_n: str = "Top 10",
    sex: str = "Ambos sexos",
) -> html.Div:
    """Layout de la pestaña Diagnóstico."""
    data = get_tab3_data(
        country=country,
        disease=disease,
        measure=measure,
        metric=metric,
        year=year,
        pollutant=pollutant,
        top_n=top_n,
        sex=sex,
    )
    kpis = data["kpis"]
    focus_country = data["focus_country"]
    sex_note = f" · {data['sex']}" if data["sex"] != "Ambos sexos" else ""

    def _kpi_card(title: str, value: str, value_id: str) -> html.Div:
        return html.Div(
            className="dash-card kpi-card kpi-card-top tab3-kpi-card",
            children=[
                html.Span("↗", className="kpi-arrow"),
                html.Div(title, className="kpi-title"),
                html.Div(value, className="kpi-big-value tab3-kpi-value", id=value_id),
            ],
        )

    def _top_btn(label: str):
        cls = "mini-toggle-btn mini-toggle-btn-active" if top_n == label else "mini-toggle-btn"
        key = label.lower().replace(" ", "-")
        return html.Button(label, id=f"tab3-topn-{key}", n_clicks=0, className=cls)

    def _chart_card(title, subtitle, graph_id, figure, *, controls=None, legend=None) -> html.Div:
        header = [html.Div(title, className="section-card-title")]
        if subtitle is not None:
            header.append(subtitle)
        if legend is not None:
            header.append(legend)
        return html.Div(
            className="dash-card",
            children=[
                html.Div(
                    className="card-title-row",
                    children=[html.Div(header), controls] if controls is not None else html.Div(header),
                ),
                dcc.Graph(id=graph_id, figure=figure, config=GRAPH_CONFIG, className="dash-graph-clean"),
            ],
        )

    # KPIs
    kpi_row = dbc.Row(
        className="g-3 dash-row",
        children=[
            dbc.Col(
                _kpi_card(
                    "Correlación (Pearson r)",
                    f"{kpis['pearson_r']:.2f} ({kpis['r_strength']})",
                    "tab3-kpi-r-val",
                ),
                md=4,
                xs=12,
            ),
            dbc.Col(
                _kpi_card("Varianza Explicada (R²)", f"{kpis['r_squared']:.2f}", "tab3-kpi-r2-val"),
                md=4,
                xs=12,
            ),
            dbc.Col(
                _kpi_card("Contaminante Dominante", kpis["dominant_pollutant"], "tab3-kpi-dom-val"),
                md=4,
                xs=12,
            ),
        ],
    )

    scatter_card = _chart_card(
        f"DISPERSIÓN CON 4 CUADRANTES: {pollutant} VS MORTALIDAD",
        html.Div(
            f"Regresión OLS + banda 95% · Foco: {focus_country}{sex_note}",
            className="section-card-subtitle",
            id="tab3-scatter-subtitle",
        ),
        "tab3-scatter-graph",
        build_tab3_scatter_fig(data),
    )

    parcoords_card = _chart_card(
        f"PERFIL DE EXPOSICIÓN DE PAÍSES Y RIESGO RESPIRATORIO ({year})",
        None,
        "tab3-parcoords-graph",
        build_tab3_parcoords_fig(data),
        legend=html.Div(
            className="parcoords-highlight-pill mt-1",
            id="tab3-parcoords-legend",
            children=[
                html.Span(
                    [
                        html.Span(className="legend-dot", style={"backgroundColor": PALETTE["cat_high"]}),
                        html.Strong(f"{focus_country} (Resaltado)"),
                    ]
                ),
                html.Span(
                    [
                        html.Span(className="legend-dot", style={"backgroundColor": "#B0BCB8"}),
                        f"Referencia ({len(data['parcoords_df']) - 1} países)",
                    ]
                ),
                html.Span("N.° = posición mundial por tasa de mortalidad (Asma + EPOC)"),
            ],
        ),
        controls=html.Div(
            className="mini-toggle-group",
            children=[_top_btn("Top 5"), _top_btn("Top 10")],
        ),
    )

    joint_card = _chart_card(
        "EVOLUCIÓN CONJUNTA NORMALIZADA (Base 2014 = 100)",
        html.Div(
            f"Trayectoria comparada en {focus_country} (2014–2023){sex_note}",
            className="section-card-subtitle",
            id="tab3-joint-subtitle",
        ),
        "tab3-joint-graph",
        build_tab3_joint_fig(data),
    )

    heatmap_card = _chart_card("HEATMAP DE CORRELACIÓN", None, "tab3-heatmap-graph", build_tab3_heatmap_fig(data))

    return html.Div(
        children=[
            kpi_row,
            dbc.Row(
                className="g-3 dash-row align-items-stretch",
                children=[
                    dbc.Col(scatter_card, lg=5, xs=12),
                    dbc.Col(parcoords_card, lg=7, xs=12),
                ],
            ),
            dbc.Row(
                className="g-3 dash-row align-items-stretch",
                children=[
                    dbc.Col(joint_card, lg=7, xs=12),
                    dbc.Col(heatmap_card, lg=5, xs=12),
                ],
            ),
        ]
    )
