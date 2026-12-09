"""Pestaña 4: Proyecciones."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import dcc, html

from src.data_loader import ALL_COUNTRIES_LABEL, get_tab4_forecast
from src.theme import GRAPH_CONFIG, PALETTE, apply_clean_layout


def build_tab4_forecast_fig(data: dict) -> go.Figure:
    """Serie histórica y escenario simulado con intervalo del 95%."""
    df = data["series_df"]
    horizon = data["horizon"]
    pm_delta = data["pm25_delta_pct"]
    measure = data["measure"]
    metric = data["metric"]

    hist_df = df[df["year"] <= 2023]
    fc_df = df[df["year"] >= 2023]

    fig = go.Figure()

    # Intervalo de confianza del escenario simulado
    x_fc = fc_df["year"].to_numpy()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_fc, x_fc[::-1]]),
            y=np.concatenate([fc_df["sim_hi"].to_numpy(), fc_df["sim_lo"].to_numpy()[::-1]]),
            fill="toself",
            fillcolor="rgba(232, 168, 56, 0.20)",
            line={"color": "rgba(0,0,0,0)"},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    unit = "por 100k" if metric == "Tasa" else measure.lower()
    y_fmt = "%{y:,.1f}" if metric == "Tasa" else "%{y:,.0f}"
    lo_fmt = "%{customdata[0]:,.1f}" if metric == "Tasa" else "%{customdata[0]:,.0f}"
    hi_fmt = "%{customdata[1]:,.1f}" if metric == "Tasa" else "%{customdata[1]:,.0f}"

    # Serie histórica
    fig.add_trace(
        go.Scatter(
            x=hist_df["year"],
            y=hist_df["hist"],
            mode="lines",
            name="Histórico (2014–2023)",
            line={"color": PALETTE["teal"], "width": 3.0},
            customdata=list(zip(hist_df["hist_lo"], hist_df["hist_hi"])),
            hovertemplate=(
                f"<b>%{{x}}</b> (Histórico IHME)<br>{measure}: <b>{y_fmt}</b> {unit}<br>"
                f"IC IHME 95%: {lo_fmt} – {hi_fmt} {unit}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # Escenario simulado
    sim_label = f"Simulado ({pm_delta:+d}% PM2.5)"
    fig.add_trace(
        go.Scatter(
            x=fc_df["year"],
            y=fc_df["simulated"],
            mode="lines",
            name=sim_label,
            line={"color": PALETTE["amber_deep"], "width": 3.0},
            customdata=list(zip(fc_df["sim_lo"], fc_df["sim_hi"])),
            hovertemplate=(
                f"<b>%{{x}}</b> ({sim_label})<br>{measure}: <b>{y_fmt}</b> {unit}<br>"
                f"IC 95%: {lo_fmt} – {hi_fmt} {unit}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # Línea de inicio de la proyección
    fig.add_vline(
        x=2023,
        line_dash="dash",
        line_color="#B9C6C1",
        line_width=1.2,
    )
    fig.add_annotation(
        x=2023,
        y=1.0,
        yref="paper",
        text="Inicio proyección",
        showarrow=False,
        xanchor="left",
        xshift=6,
        yshift=-4,
        font={"size": 10, "color": PALETTE["text_muted"]},
    )

    v = float(fc_df.iloc[-1]["simulated"])
    fig.add_annotation(
        x=horizon,
        y=v,
        text=f"<b>{v:,.1f}</b>" if metric == "Tasa" else f"<b>{v:,.0f}</b>",
        showarrow=False,
        xanchor="left",
        xshift=6,
        font={"size": 10.5, "color": PALETTE["amber_deep"]},
    )

    apply_clean_layout(
        fig,
        height=286,
        margin={"l": 54, "r": 54, "t": 14, "b": 44},
        show_legend=False,
    )
    fig.update_xaxes(
        title={"text": "Año", "font": {"size": 11, "color": PALETTE["text_muted"]}, "standoff": 6},
        dtick=1 if horizon == 2028 else 2,
        range=[2013.8, horizon + 0.68],
        showgrid=False,
        linecolor="#DCE3E0",
        tickfont={"size": 11, "color": PALETTE["text_secondary"]},
    )
    fig.update_yaxes(
        title={
            "text": f"Tasa de {measure} por 100k" if metric == "Tasa" else f"{measure} (Número)",
            "font": {"size": 11.5},
        },
        rangemode="tozero",
        gridcolor=PALETTE["grid"],
        tickfont={"size": 11, "color": PALETTE["text_secondary"]},
    )
    return fig


def build_tab4_top10_fig(data: dict) -> go.Figure:
    """Top 10 países con mayor crecimiento proyectado."""
    tdf = data["top10_alert_df"]
    horizon = data["horizon"]

    n = len(tdf)
    gradient_colors = [
        f"rgb({int(232 + (217 - 232) * i / max(n - 1, 1))}, "
        f"{int(168 + (83 - 168) * i / max(n - 1, 1))}, "
        f"{int(56 + (79 - 56) * i / max(n - 1, 1))})"
        for i in range(n)
    ]

    metric = data["metric"]
    measure = data["measure"]
    unit = "por 100k" if metric == "Tasa" else measure.lower()
    v_fmt = "%{customdata[0]:,.1f}" if metric == "Tasa" else "%{customdata[0]:,.0f}"
    p_fmt = "%{customdata[1]:,.1f}" if metric == "Tasa" else "%{customdata[1]:,.0f}"

    fig = go.Figure(
        go.Bar(
            x=tdf["pct_growth"],
            y=tdf["location_name"],
            orientation="h",
            marker={
                "color": gradient_colors,
                "line": {"width": 0},
            },
            text=[f"({v:+.1f}%)" for v in tdf["pct_growth"]],
            textposition="outside",
            textfont={"size": 10.8, "color": PALETTE["text_primary"]},
            customdata=list(zip(tdf["val_2023"], tdf["proj_end"])),
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"Variación proyectada al {horizon}: <b>%{{x:+.1f}}%</b><br>"
                f"2023: {v_fmt} → {horizon}: <b>{p_fmt}</b> {unit}<extra></extra>"
            ),
        )
    )

    x_min = min(0.0, float(tdf["pct_growth"].min()) * 1.25) if not tdf.empty else 0.0
    x_max = max(float(tdf["pct_growth"].max()) * 1.32, 12.0) if not tdf.empty else 20.0
    apply_clean_layout(
        fig,
        height=275,
        margin={"l": 88, "r": 22, "t": 8, "b": 22},
        show_legend=False,
    )
    fig.update_xaxes(
        range=[x_min, x_max],
        visible=False,
    )
    fig.update_yaxes(
        showgrid=False,
        tickfont={"size": 11, "color": PALETTE["text_primary"]},
    )
    return fig


def build_tab4_waterfall_fig(data: dict) -> go.Figure:
    """Cascada de la proyección base al escenario simulado."""
    wdf = data["waterfall_df"]
    metric = data["metric"]
    measure = data["measure"]
    unit = "por 100k" if metric == "Tasa" else measure.lower()

    texts = []
    for _, row in wdf.iterrows():
        v = float(row["value"])
        if row["measure"] == "relative":
            if metric == "Tasa":
                texts.append(f"{v:+.2f}" if 0 < abs(v) < 1.0 else f"{v:+.1f}")
            else:
                texts.append(f"{v:+,.0f}")
        else:
            texts.append(f"{v:.1f}" if metric == "Tasa" else f"{v:,.0f}")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=wdf["measure"].tolist(),
            x=wdf["label"].tolist(),
            y=wdf["value"].tolist(),
            text=texts,
            textposition="outside",
            cliponaxis=False,
            textfont={"size": 11, "color": PALETTE["text_primary"]},
            connector={"line": {"color": "#C5D0CC", "width": 1.2, "dash": "dot"}},
            decreasing={"marker": {"color": PALETTE["amber"]}},
            increasing={"marker": {"color": PALETTE["coral"]}},
            totals={"marker": {"color": PALETTE["teal"]}},
            hovertemplate=f"<b>%{{x}}</b><br>Impacto ({measure}): <b>%{{text}}</b> {unit}<extra></extra>",
        )
    )

    top_val = max(float(wdf["value"].max()), float(wdf.iloc[0]["value"] + wdf.iloc[1:-1]["value"].sum()))
    apply_clean_layout(
        fig,
        height=275,
        margin={"l": 44, "r": 14, "t": 22, "b": 54},
        show_legend=False,
    )
    fig.update_xaxes(
        showgrid=False,
        tickfont={"size": 10.2, "color": PALETTE["text_primary"]},
    )
    fig.update_yaxes(
        range=[0, max(top_val * 1.24, 10.0)],
        gridcolor=PALETTE["grid"],
        tickfont={"size": 10.5, "color": PALETTE["text_secondary"]},
    )
    return fig


def render_tab4(
    country: str = ALL_COUNTRIES_LABEL,
    disease: str = "Asma",
    measure: str = "Muertes",
    metric: str = "Tasa",
    pm25_delta: int = -15,
    horizon: int = 2028,
    sex: str = "Ambos sexos",
) -> html.Div:
    """Layout de la pestaña Proyecciones."""
    data = get_tab4_forecast(
        country=country,
        disease=disease,
        measure=measure,
        metric=metric,
        pm25_delta_pct=pm25_delta,
        horizon=horizon,
        sex=sex,
    )
    kpis = data["kpis"]
    gap_pct = kpis["impact_gap_pct"]
    gap_color = PALETTE["teal"] if gap_pct <= 0 else PALETTE["coral_deep"]
    gap_sub = (
        "Reducción estimada bajo el escenario simulado"
        if gap_pct <= 0
        else "Incremento estimado por mayor contaminación"
    )
    pill_cls = "slider-value-pill is-positive" if pm25_delta > 0 else "slider-value-pill"

    # KPIs
    kpi_row = dbc.Row(
        className="g-3 dash-row",
        children=[
            dbc.Col(
                md=4,
                xs=12,
                children=html.Div(
                    className="dash-card kpi-card",
                    children=[
                        html.Span("↗", className="kpi-arrow"),
                        html.Div(
                            f"{'Tasa' if metric == 'Tasa' else 'Carga'} Proyectada ({horizon})",
                            className="kpi-title",
                            id="tab4-kpi-proj-title",
                        ),
                        html.Div(
                            kpis["base_end_formatted"],
                            className="kpi-big-value",
                            id="tab4-kpi-proj-val",
                        ),
                        html.Div(
                            f"Tendencia base estimada para {data['focus_country']}",
                            className="kpi-subtext",
                            id="tab4-kpi-proj-sub",
                        ),
                    ],
                ),
            ),
            dbc.Col(
                md=4,
                xs=12,
                children=html.Div(
                    className="dash-card kpi-card",
                    children=[
                        html.Span("↗", className="kpi-arrow"),
                        html.Div("Precisión del Modelo (MAPE)", className="kpi-title"),
                        html.Div(
                            f"MAPE: {kpis['mape']:.1f}%",
                            className="kpi-big-value",
                            id="tab4-kpi-mape-val",
                        ),
                        html.Div(
                            "Backtesting real (2022–2023) · tendencia log-lineal + COVID-19",
                            className="kpi-subtext",
                        ),
                    ],
                ),
            ),
            dbc.Col(
                md=4,
                xs=12,
                children=html.Div(
                    className="dash-card kpi-card",
                    children=[
                        html.Span("↗", className="kpi-arrow"),
                        html.Div(
                            f"Brecha de Impacto ({horizon})",
                            className="kpi-title",
                            id="tab4-kpi-gap-title",
                        ),
                        html.Div(
                            f"{gap_pct:+.1f}% {measure.lower()}",
                            className="kpi-big-value",
                            id="tab4-kpi-gap-val",
                            style={"color": gap_color},
                        ),
                        html.Div(
                            gap_sub,
                            className="kpi-subtext",
                            id="tab4-kpi-gap-sub",
                        ),
                    ],
                ),
            ),
        ],
    )

    # Proyección y simulador
    unified_forecast_card = html.Div(
        className="dash-card dash-row",
        children=dbc.Row(
            className="g-3 align-items-stretch",
            children=[
                dbc.Col(
                    lg=9,
                    md=8,
                    xs=12,
                    children=[
                        html.Div(
                            className="card-title-row",
                            children=html.Div(
                                [
                                    html.Div(
                                        f"PROYECCIÓN ANUAL Y ESCENARIOS DE IMPACTO (2014–{horizon})",
                                        className="section-card-title",
                                        id="tab4-forecast-title",
                                    ),
                                    html.Div(
                                        f"Serie histórica + escenario simulado con banda de confianza del 95% · {data['focus_country']} · {data['sex']}",
                                        className="section-card-subtitle",
                                        id="tab4-forecast-subtitle",
                                    ),
                                ]
                            ),
                        ),
                        dcc.Graph(
                            id="tab4-forecast-graph",
                            figure=build_tab4_forecast_fig(data),
                            config=GRAPH_CONFIG,
                            style={"height": "295px", "width": "100%"},
                        ),
                    ],
                ),
                dbc.Col(
                    lg=3,
                    md=4,
                    xs=12,
                    children=html.Div(
                        className="simulator-divider",
                        children=[
                            html.Div(
                                "SIMULADOR DE IMPACTO (WHAT-IF)",
                                className="section-card-title",
                            ),
                            html.Div(
                                children=[
                                    html.Div(
                                        className="simulator-section-label",
                                        children=[
                                            html.Span("Ajuste de PM2.5 esperado:"),
                                            html.Span(
                                                f"{pm25_delta:+d}%",
                                                id="tab4-slider-badge",
                                                className=pill_cls,
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="pm-slider-wrap",
                                        children=dcc.Slider(
                                            id="tab4-pm25-slider",
                                            min=-30,
                                            max=30,
                                            step=5,
                                            value=pm25_delta,
                                            allow_direct_input=False,
                                            marks={
                                                -30: "-30%",
                                                -15: "-15%",
                                                0: "0%",
                                                15: "+15%",
                                                30: "+30%",
                                            },
                                            updatemode="drag",
                                        ),
                                    ),
                                ]
                            ),
                            html.Div(
                                children=[
                                    html.Div(
                                        "Horizonte temporal:",
                                        className="simulator-section-label",
                                    ),
                                    html.Div(
                                        className="horizon-toggle-group",
                                        children=[
                                            html.Button(
                                                "2028",
                                                id="tab4-horizon-2028",
                                                n_clicks=0,
                                                className=(
                                                    "horizon-btn horizon-btn-active"
                                                    if horizon == 2028
                                                    else "horizon-btn"
                                                ),
                                            ),
                                            html.Button(
                                                "2030",
                                                id="tab4-horizon-2030",
                                                n_clicks=0,
                                                className=(
                                                    "horizon-btn horizon-btn-active"
                                                    if horizon == 2030
                                                    else "horizon-btn"
                                                ),
                                            ),
                                        ],
                                    ),
                                ]
                            ),
                            html.Div(
                                className="scenario-legend-box",
                                children=[
                                    html.Div(
                                        className="scenario-legend-item",
                                        children=[
                                            html.Span(className="scenario-line-swatch swatch-hist"),
                                            html.Span("Histórico IHME (2014–2023)"),
                                        ],
                                    ),
                                    html.Div(
                                        className="scenario-legend-item",
                                        children=[
                                            html.Span(className="scenario-line-swatch swatch-sim"),
                                            html.Span(
                                                f"Escenario Simulado ({pm25_delta:+d}% PM2.5)",
                                                id="tab4-legend-sim-label",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ),
            ],
        ),
    )

    # Top 10 y cascada
    bottom_row = dbc.Row(
        className="g-3 dash-row align-items-stretch",
        children=[
            dbc.Col(
                lg=6,
                xs=12,
                children=html.Div(
                    className="dash-card",
                    children=[
                        html.Div(
                            className="card-title-row",
                            children=html.Div(
                                f"TOP 10 PAÍSES EN ALERTA AL {horizon} ({'Tasa %' if metric == 'Tasa' else 'Variación %'})",
                                className="section-card-title",
                                id="tab4-top10-title",
                            ),
                        ),
                        dcc.Graph(
                            id="tab4-top10-graph",
                            figure=build_tab4_top10_fig(data),
                            config=GRAPH_CONFIG,
                            className="dash-graph-clean",
                        ),
                    ],
                ),
            ),
            dbc.Col(
                lg=6,
                xs=12,
                children=html.Div(
                    className="dash-card",
                    children=[
                        html.Div(
                            className="card-title-row",
                            children=html.Div(
                                f"DESGLOSE DE IMPACTO: VIDAS SALVADAS AL {horizon}",
                                className="section-card-title",
                                id="tab4-waterfall-title",
                            ),
                        ),
                        dcc.Graph(
                            id="tab4-waterfall-graph",
                            figure=build_tab4_waterfall_fig(data),
                            config=GRAPH_CONFIG,
                            className="dash-graph-clean",
                        ),
                    ],
                ),
            ),
        ],
    )

    return html.Div(children=[kpi_row, unified_forecast_card, bottom_row])
