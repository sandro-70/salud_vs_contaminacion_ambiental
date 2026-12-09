"""Pestaña 2: Asma vs EPOC."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from src.data_loader import ALL_COUNTRIES_LABEL, format_spanish_number, get_tab2_data
from src.theme import GRAPH_CONFIG, PALETTE, apply_clean_layout


def _build_historical_fig(history_df, trend_labels: dict, disease: str, measure: str, metric: str) -> go.Figure:
    """Evolución 2014–2023 de Asma y EPOC."""
    fig = go.Figure()

    epoc_df = history_df[history_df["cause_name"] == "EPOC"].sort_values("year")
    asma_df = history_df[history_df["cause_name"] == "Asma"].sort_values("year")

    epoc_opacity = 0.28 if disease == "Asma" else 1.0
    asma_opacity = 0.28 if disease == "EPOC" else 1.0

    unit = "por 100k" if metric == "Tasa" else measure.lower()
    hover_fmt = "%{y:,.1f}" if metric == "Tasa" else "%{y:,.0f}"

    fig.add_trace(
        go.Scatter(
            x=epoc_df["year"],
            y=epoc_df["val"],
            mode="lines+markers",
            name="EPOC",
            opacity=epoc_opacity,
            line={"color": PALETTE["teal"], "width": 3.2},
            marker={"size": 6, "color": PALETTE["teal"]},
            customdata=list(zip(epoc_df["lower"], epoc_df["upper"])),
            hovertemplate=(
                f"<b>EPOC</b> (%{{x}})<br>{measure}: <b>{hover_fmt}</b> {unit}<br>"
                f"IC IHME 95%: {hover_fmt.replace('y', 'customdata[0]')} – "
                f"{hover_fmt.replace('y', 'customdata[1]')} {unit}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=asma_df["year"],
            y=asma_df["val"],
            mode="lines+markers",
            name="Asma",
            opacity=asma_opacity,
            line={"color": PALETTE["amber"], "width": 3.0, "dash": "dash"},
            marker={"size": 6, "color": PALETTE["amber"]},
            customdata=list(zip(asma_df["lower"], asma_df["upper"])),
            hovertemplate=(
                f"<b>Asma</b> (%{{x}})<br>{measure}: <b>{hover_fmt}</b> {unit}<br>"
                f"IC IHME 95%: {hover_fmt.replace('y', 'customdata[0]')} – "
                f"{hover_fmt.replace('y', 'customdata[1]')} {unit}<extra></extra>"
            ),
        )
    )

    # Etiquetas de inicio, fin y tendencia
    for cause, df_c, color, ay_offset in (
        ("EPOC", epoc_df, PALETTE["teal"], -28),
        ("Asma", asma_df, PALETTE["amber_deep"], -26),
    ):
        if df_c.empty:
            continue
        x0, y0 = int(df_c["year"].iloc[0]), float(df_c["val"].iloc[0])
        x1, y1 = int(df_c["year"].iloc[-1]), float(df_c["val"].iloc[-1])
        callout_row = df_c[df_c["year"] == 2022]
        callout_y = float(callout_row["val"].iloc[0]) if not callout_row.empty else y1
        y0_lbl = f"{y0:,.1f}" if metric == "Tasa" else format_spanish_number(y0, "Número")
        y1_lbl = f"{y1:,.1f}" if metric == "Tasa" else format_spanish_number(y1, "Número")

        fig.add_annotation(
            x=x0,
            y=y0,
            text=f"<b>{y0_lbl}</b>",
            showarrow=False,
            yshift=13,
            font={"size": 11, "color": color},
        )
        fig.add_annotation(
            x=x1,
            y=y1,
            text=f"<b>{y1_lbl}</b>",
            showarrow=False,
            yshift=13,
            font={"size": 11, "color": color},
        )
        fig.add_annotation(
            x=2021.8,
            y=callout_y,
            text=trend_labels.get(cause, ""),
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.2,
            arrowcolor=color,
            ax=-26,
            ay=ay_offset,
            bgcolor="#F4F7F5",
            bordercolor="#DDE5E2",
            borderwidth=1,
            borderpad=4,
            font={"size": 10.5, "color": PALETTE["text_primary"]},
        )

    apply_clean_layout(fig, height=285, margin={"l": 54, "r": 24, "t": 34, "b": 34})
    fig.update_xaxes(
        dtick=1,
        showgrid=False,
        linecolor="#DCE3E0",
        tickfont={"size": 11, "color": PALETTE["text_secondary"]},
    )
    fig.update_yaxes(
        title={"text": "Tasa por 100k" if metric == "Tasa" else f"{measure} (Número)", "font": {"size": 11.5}},
        gridcolor=PALETTE["grid"],
        zeroline=True,
        zerolinecolor="#DCE3E0",
        rangemode="tozero",
        tickfont={"size": 11, "color": PALETTE["text_secondary"]},
    )
    return fig


def _build_paradox_fig(paradox_df) -> go.Figure:
    """% de prevalencia vs % de muertes."""
    fig = go.Figure()

    for cause, color in (("Asma", PALETTE["amber"]), ("EPOC", PALETTE["teal"])):
        sub = paradox_df[paradox_df["cause_name"] == cause]
        fig.add_trace(
            go.Bar(
                x=sub["indicator"],
                y=sub["pct"],
                name=cause,
                marker_color=color,
                marker_line_width=0,
                text=[f"{v:.1f}%" for v in sub["pct"]],
                textposition="outside",
                textfont={"size": 12, "color": PALETTE["text_primary"], "weight": "bold"},
                customdata=sub["val"],
                hovertemplate=(
                    "<b>%{fullData.name}</b> — %{x}<br>"
                    "Participación: <b>%{y:.1f}%</b><br>"
                    "Volumen absoluto: <b>%{customdata:,.0f}</b><extra></extra>"
                ),
            )
        )

    apply_clean_layout(fig, height=285, margin={"l": 44, "r": 16, "t": 34, "b": 34})
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.14)
    fig.update_xaxes(
        showgrid=False,
        linecolor="#DCE3E0",
        tickfont={"size": 12, "color": PALETTE["text_primary"]},
    )
    fig.update_yaxes(
        title={"text": "Participación (%)", "font": {"size": 11.5}},
        range=[0, 105],
        ticksuffix="%",
        gridcolor=PALETTE["grid"],
        tickfont={"size": 11, "color": PALETTE["text_secondary"]},
    )
    return fig


def _build_sex_gap_fig(
    sex_gap_df, measure: str, metric: str, selected_sex: str = "Ambos sexos"
) -> go.Figure:
    """Comparación por sexo."""
    fig = go.Figure()

    causes_order = ["Asma", "EPOC"]
    sex_colors = {"Hombre": PALETTE["teal"], "Mujer": PALETTE["coral"], "Ambos sexos": PALETTE["lavender"]}
    unit = "por 100k" if metric == "Tasa" else measure.lower()
    hover_fmt = "%{y:,.1f}" if metric == "Tasa" else "%{y:,.0f}"
    lo_fmt = "%{customdata[0]:,.1f}" if metric == "Tasa" else "%{customdata[0]:,.0f}"
    hi_fmt = "%{customdata[1]:,.1f}" if metric == "Tasa" else "%{customdata[1]:,.0f}"

    for sex_name in ("Hombre", "Mujer", "Ambos sexos"):
        sub = (
            sex_gap_df[sex_gap_df["sex_name"] == sex_name]
            .set_index("cause_name")
            .reindex(causes_order)
            .reset_index()
        )
        if sub["val"].isna().all():
            continue
        labels = [
            "" if v != v else (f"{v:,.1f}" if metric == "Tasa" else format_spanish_number(v, "Número"))
            for v in sub["val"]
        ]
        opacity = 1.0 if selected_sex == "Ambos sexos" or selected_sex == sex_name else 0.32
        fig.add_trace(
            go.Bar(
                x=sub["cause_name"],
                y=sub["val"],
                name=sex_name,
                opacity=opacity,
                marker_color=sex_colors[sex_name],
                text=labels,
                textposition="outside",
                textfont={"size": 11.5, "color": PALETTE["text_primary"]},
                customdata=list(zip(sub["lower"], sub["upper"])),
                hovertemplate=(
                    f"<b>%{{x}}</b> · {sex_name}<br>{measure}: <b>{hover_fmt}</b> {unit}<br>"
                    f"IC IHME 95%: {lo_fmt} – {hi_fmt} {unit}<extra></extra>"
                ),
            )
        )

    y_max = float(sex_gap_df["val"].max()) * 1.22 if not sex_gap_df.empty else 100.0
    apply_clean_layout(fig, height=275, margin={"l": 54, "r": 18, "t": 32, "b": 34})
    fig.update_layout(barmode="group", bargap=0.26, bargroupgap=0.1)
    fig.update_xaxes(
        showgrid=False,
        linecolor="#DCE3E0",
        tickfont={"size": 12.5, "color": PALETTE["text_primary"]},
    )
    fig.update_yaxes(
        title={"text": "Tasa por 100k" if metric == "Tasa" else f"{measure} (Número)", "font": {"size": 11.5}},
        range=[0, y_max],
        gridcolor=PALETTE["grid"],
        tickfont={"size": 11, "color": PALETTE["text_secondary"]},
    )
    return fig


def _build_age_impact_fig(age_impact_df) -> go.Figure:
    """Distribución por grupo de edad (barras apiladas al 100%)."""
    fig = go.Figure()

    age_colors = {
        "<20 años": PALETTE["amber"],
        "20-54 años": PALETTE["lavender"],
        "55+ años": PALETTE["teal"],
    }

    for age_grp in ("<20 años", "20-54 años", "55+ años"):
        sub = age_impact_df[age_impact_df["age_name"] == age_grp]
        fig.add_trace(
            go.Bar(
                x=sub["bar_label"],
                y=sub["pct"],
                name=age_grp,
                marker_color=age_colors[age_grp],
                text=[f"{v:.0f}%" if v >= 10 else "" for v in sub["pct"]],
                textposition="inside",
                insidetextanchor="middle",
                textfont={"size": 11, "color": "#FFFFFF"},
                customdata=sub["val"],
                hovertemplate=(
                    "<b>%{x}</b><br>Grupo %{fullData.name}: <b>%{y:.1f}%</b><br>"
                    "Volumen (2023): <b>%{customdata:,.0f}</b><extra></extra>"
                ),
            )
        )

    apply_clean_layout(fig, height=275, margin={"l": 44, "r": 14, "t": 32, "b": 46})
    fig.update_layout(barmode="stack", bargap=0.28)
    fig.update_xaxes(
        showgrid=False,
        linecolor="#DCE3E0",
        tickfont={"size": 10.8, "color": PALETTE["text_primary"]},
    )
    fig.update_yaxes(
        range=[0, 102],
        ticksuffix="%",
        dtick=20,
        gridcolor=PALETTE["grid"],
        tickfont={"size": 11, "color": PALETTE["text_secondary"]},
    )
    return fig


def render_tab2(
    country: str = ALL_COUNTRIES_LABEL,
    disease: str = "Asma",
    measure: str = "Muertes",
    metric: str = "Tasa",
    year: int = 2023,
    sex: str = "Ambos sexos",
) -> html.Div:
    """Layout de la pestaña Asma vs EPOC."""
    data = get_tab2_data(
        country=country,
        disease=disease,
        measure=measure,
        metric=metric,
        year=year,
        sex=sex,
    )
    kpis = data["kpis"]
    country = data["country"]
    sex = data["sex"]
    age_year = data["age_year"]
    scope_note = " (promedio ponderado, 204 países)" if data["is_global"] else ""
    sex_note = f" · {sex}" if sex != "Ambos sexos" else ""
    metric_subtitle = (
        f"Tasas estandarizadas por edad (por 100k){scope_note}{sex_note}"
        if metric == "Tasa"
        else f"Evolución anual en número absoluto de {measure.lower()}{sex_note}"
    )
    sex_title = (
        f"BRECHA POR SEXO (Tasas est. por edad por 100k — {measure})"
        if metric == "Tasa"
        else f"BRECHA POR SEXO (Número total — {measure})"
    )
    age_subtitle = (
        "Composición porcentual por grupo etario (<20, 20-54, 55+ años)"
        if year == age_year
        else f"Composición por grupo etario · IHME publica este desglose solo para {age_year}"
    )

    def _kpi_card(title: str, value: str) -> dbc.Col:
        return dbc.Col(
            xl=3,
            md=6,
            xs=12,
            children=html.Div(
                className="dash-card kpi-card",
                children=[
                    html.Span("↗", className="kpi-arrow"),
                    html.Div(title, className="kpi-title"),
                    html.Div(value, className="kpi-big-value"),
                ],
            ),
        )

    kpi_cards = dbc.Row(
        className="g-3 dash-row",
        children=[
            _kpi_card("Concentración de Mortalidad", f"{kpis['death_share']:.1f}%"),
            _kpi_card("Concentración de Casos", f"{kpis['prev_share']:.1f}%"),
            _kpi_card("Concentración de AVISAs", f"{kpis['avisa_share']:.1f}%"),
            _kpi_card("Grupo de Mayor Vulnerabilidad", kpis["vuln_label"]),
        ],
    )

    row2 = dbc.Row(
        className="g-3 dash-row",
        children=[
            dbc.Col(
                lg=7,
                xs=12,
                children=html.Div(
                    className="dash-card",
                    children=[
                        html.Div(
                            className="card-title-row",
                            children=html.Div(
                                [
                                    html.Div("EVOLUCIÓN HISTÓRICA 2014–2023", className="section-card-title"),
                                    html.Div(metric_subtitle, className="section-card-subtitle"),
                                ]
                            ),
                        ),
                        dcc.Graph(
                            id="tab2-historical-graph",
                            figure=_build_historical_fig(
                                data["history_df"],
                                data["trend_labels"],
                                disease,
                                measure,
                                metric,
                            ),
                            config=GRAPH_CONFIG,
                            className="dash-graph-clean",
                        ),
                    ],
                ),
            ),
            dbc.Col(
                lg=5,
                xs=12,
                children=html.Div(
                    className="dash-card",
                    children=[
                        html.Div(
                            className="card-title-row",
                            children=html.Div(
                                [
                                    html.Div("PARADOJA: CASOS VS MUERTES", className="section-card-title"),
                                    html.Div(
                                        f"Distribución relativa Asma vs EPOC ({year})",
                                        className="section-card-subtitle",
                                    ),
                                ]
                            ),
                        ),
                        dcc.Graph(
                            id="tab2-paradox-graph",
                            figure=_build_paradox_fig(data["paradox_df"]),
                            config=GRAPH_CONFIG,
                            className="dash-graph-clean",
                        ),
                    ],
                ),
            ),
        ],
    )

    row3 = dbc.Row(
        className="g-3 dash-row",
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
                                [
                                    html.Div(sex_title, className="section-card-title"),
                                    html.Div(
                                        f"Comparación Hombre vs Mujer vs Ambos sexos en {country} ({year})",
                                        className="section-card-subtitle",
                                    ),
                                ]
                            ),
                        ),
                        dcc.Graph(
                            id="tab2-sex-gap-graph",
                            figure=_build_sex_gap_fig(data["sex_gap_df"], measure, metric, sex),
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
                                [
                                    html.Div(f"IMPACTO POR EDAD — {age_year}", className="section-card-title"),
                                    html.Div(
                                        age_subtitle,
                                        className="section-card-subtitle",
                                    ),
                                ]
                            ),
                        ),
                        dcc.Graph(
                            id="tab2-age-impact-graph",
                            figure=_build_age_impact_fig(data["age_impact_df"]),
                            config=GRAPH_CONFIG,
                            className="dash-graph-clean",
                        ),
                    ],
                ),
            ),
        ],
    )

    return html.Div(children=[kpi_cards, row2, row3])
