"""Pestaña 1: General."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from src.data_loader import ALL_COUNTRIES_LABEL, RISK_THRESHOLDS, get_filter_options, get_tab1_data
from src.theme import GRAPH_CONFIG, PALETTE


def _kpi_card(
    title: str,
    value: str,
    pct_change: float,
    subtext: str | None,
    delta_tooltip: str,
    card_tooltip: str | None = None,
    unit: str | None = None,
) -> html.Div:
    """Tarjeta KPI con valor y variación respecto al año base."""
    is_up = pct_change >= 0
    return html.Div(
        className="dash-card kpi-card kpi-card-top",
        title=card_tooltip,
        children=[
            html.Span("↗", className="kpi-arrow"),
            html.Div(title, className="kpi-title"),
            html.Div(
                className="kpi-inline-row",
                children=[
                    html.Span(
                        [value, html.Span(f" {unit}", className="kpi-unit")] if unit else value,
                        className="kpi-big-value",
                    ),
                    html.Span(
                        f"{'↗' if is_up else '↘'} {pct_change + 0.0:+.1f}%",
                        className="kpi-delta-up" if is_up else "kpi-delta-down",
                        title=delta_tooltip,
                    ),
                ],
            ),
            *([html.Div(subtext, className="kpi-subtext")] if subtext else []),
        ],
    )


def _build_world_map(map_df, selected_country: str, year: int) -> go.Figure:
    """Mapa mundial por categoría de riesgo."""
    fig = go.Figure()

    category_specs = [
        ("Baja", PALETTE["cat_low"]),
        ("Moderada", PALETTE["cat_mod"]),
        ("Alta", PALETTE["cat_high"]),
    ]

    for cat_name, cat_color in category_specs:
        sub = map_df[map_df["category"] == cat_name]
        if sub.empty:
            continue
        customdata = list(
            zip(
                sub["location_name"],
                sub["category"],
                sub["mortality_rate"],
                sub["total_deaths"],
                sub["pm25_sev"],
                sub["iso3"],
                sub["asma_rate"],
                sub["epoc_rate"],
                sub["mort_lower"],
                sub["mort_upper"],
                sub["deaths_lower"],
                sub["deaths_upper"],
                sub["pm25_lower"],
                sub["pm25_upper"],
            )
        )
        fig.add_trace(
            go.Choropleth(
                locations=sub["iso3"],
                locationmode="ISO-3",
                z=[1] * len(sub),
                colorscale=[[0, cat_color], [1, cat_color]],
                showscale=False,
                name=cat_name,
                customdata=customdata,
                marker_line_color="#465458",
                marker_line_width=0.75,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[5]})<br>"
                    "Categoría: <b>%{customdata[1]}</b><br>"
                    f"Tasa mortalidad est. por edad ({year}): <b>%{{customdata[2]:.1f}}</b> por 100k "
                    "(IC: %{customdata[8]:.1f}–%{customdata[9]:.1f})<br>"
                    "   Asma: %{customdata[6]:.1f} · EPOC: %{customdata[7]:.1f} por 100k<br>"
                    "Muertes totales: <b>%{customdata[3]:,.0f}</b> "
                    "(IC: %{customdata[10]:,.0f}–%{customdata[11]:,.0f})<br>"
                    "Exposición PM2.5 (SEV): <b>%{customdata[4]:.1f}</b> "
                    "(IC: %{customdata[12]:.1f}–%{customdata[13]:.1f})"
                    "<extra></extra>"
                ),
            )
        )

    # Resalta el país seleccionado
    if selected_country != ALL_COUNTRIES_LABEL:
        sel = map_df[map_df["location_name"] == selected_country]
        if not sel.empty:
            cat_c = PALETTE["cat_high"]
            if sel["category"].iloc[0] == "Baja":
                cat_c = PALETTE["cat_low"]
            elif sel["category"].iloc[0] == "Moderada":
                cat_c = PALETTE["cat_mod"]
            sel_cdata = list(
                zip(
                    sel["location_name"],
                    sel["category"],
                    sel["mortality_rate"],
                    sel["total_deaths"],
                    sel["pm25_sev"],
                    sel["iso3"],
                    sel["mort_lower"],
                    sel["mort_upper"],
                    sel["deaths_lower"],
                    sel["deaths_upper"],
                    sel["pm25_lower"],
                    sel["pm25_upper"],
                )
            )
            fig.add_trace(
                go.Choropleth(
                    locations=sel["iso3"],
                    locationmode="ISO-3",
                    z=[1],
                    colorscale=[[0, cat_c], [1, cat_c]],
                    showscale=False,
                    customdata=sel_cdata,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (%{customdata[5]} · País activo)<br>"
                        "Categoría: <b>%{customdata[1]}</b><br>"
                        f"Tasa mortalidad est. por edad ({year}): <b>%{{customdata[2]:.1f}}</b> por 100k "
                        "(IC: %{customdata[6]:.1f}–%{customdata[7]:.1f})<br>"
                        "Muertes totales: <b>%{customdata[3]:,.0f}</b> "
                        "(IC: %{customdata[8]:,.0f}–%{customdata[9]:,.0f})<br>"
                        "Exposición PM2.5 (SEV): <b>%{customdata[4]:.1f}</b> "
                        "(IC: %{customdata[10]:.1f}–%{customdata[11]:.1f})<br>"
                        "<i>Haz clic de nuevo para volver a Todos los países</i><extra></extra>"
                    ),
                    marker_line_color="#FFFFFF",
                    marker_line_width=2.8,
                )
            )

    fig.update_geos(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=False,
        showocean=True,
        oceancolor=PALETTE["ocean"],
        showland=True,
        landcolor=PALETTE["land_muted"],
        showcountries=True,
        countrycolor=PALETTE["ocean"],
        countrywidth=0.55,
        showlakes=True,
        lakecolor=PALETTE["ocean"],
        bgcolor=PALETTE["ocean"],
        lataxis_range=[-56, 78],
        lonaxis_range=[-155, 165],
    )

    fig.update_layout(
        paper_bgcolor=PALETTE["ocean"],
        plot_bgcolor=PALETTE["ocean"],
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=540,
        showlegend=False,
        clickmode="event+select",
        hoverlabel={
            "bgcolor": "#1A2421",
            "bordercolor": "#2A7B76",
            "font": {"size": 12.5, "color": "#FFFFFF"},
        },
        dragmode="pan",
    )
    return fig


def render_tab1(country: str = ALL_COUNTRIES_LABEL, year: int = 2023) -> html.Div:
    """Layout de la pestaña General."""
    data = get_tab1_data(country=country, year=year)
    opts = get_filter_options()

    base_year = data["base_year"]
    delta_tip = f"Variación respecto a {base_year}"
    top_pollutant = data["top_pollutant"]

    kpi_deaths = _kpi_card(
        "Muertes totales",
        data["total_deaths_formatted"],
        data["deaths_pct_change"],
        f"{data['deaths_epoc_pct']:.1f}% EPOC · {data['deaths_asma_pct']:.1f}% Asma ({year})",
        delta_tip,
    )
    kpi_avisa = _kpi_card(
        "Tasa de AVISAs",
        data["avisa_rate_formatted"],
        data["avisa_rate_pct_change"],
        "Años de vida saludable perdidos",
        delta_tip,
        card_tooltip="Tasa estandarizada por edad (Asma + EPOC) por 100 000 habitantes",
        unit="por 100k",
    )
    kpi_prevalence = _kpi_card(
        "Prevalencia global" if data["is_global"] else "Prevalencia total",
        data["prevalence_formatted"],
        data["prevalence_pct_change"],
        f"{data['prevalence_asma_pct']:.1f}% Asma · {data['prevalence_epoc_pct']:.1f}% EPOC ({year})",
        delta_tip,
    )
    kpi_pollutant = _kpi_card(
        "Contaminante de mayor exposición",
        f"{top_pollutant} · {data['pollutant_sev'][top_pollutant]:.2f}",
        data["top_pollutant_pct_change"],
        None,
        f"Variación de la exposición a {top_pollutant} respecto a {base_year}",
        card_tooltip="Contaminante con el valor de resumen de la exposición (SEV, 0–100) más alto entre PM2.5, NO2 y Ozono",
        unit="SEV",
    )

    alert_cls = "sidebar-alert-box"
    if data["alert_level"] == "moderate":
        alert_cls += " is-moderate"
    elif data["alert_level"] == "low":
        alert_cls += " is-low"

    # Panel lateral
    sidebar_card = html.Div(
        className="dash-card tab1-sidebar-card",
        children=[
            html.Div(
                className="hero-illustration-wrap",
                children=html.Img(
                    src="/assets/respiratory_hero.svg",
                    alt="Ilustración de salud respiratoria y calidad del aire",
                    className="hero-illustration-img",
                ),
            ),
            html.Div(
                children=[
                    html.Label("Region seleccionada:", className="sidebar-field-label"),
                    dbc.Select(
                        id="tab1-country-select",
                        options=[{"label": c, "value": c} for c in opts["countries"]],
                        value=country,
                        className="sidebar-select",
                    ),
                ]
            ),
            html.Div(
                children=[
                    html.Label("Periodo Seleccionado:", className="sidebar-field-label"),
                    dbc.Select(
                        id="tab1-year-select",
                        options=[{"label": f"Año {y}", "value": str(y)} for y in opts["years"]],
                        value=str(year),
                        className="sidebar-select",
                    ),
                ]
            ),
            html.Div(
                className=alert_cls,
                children=[
                    html.Span("!", className="alert-dot-icon"),
                    html.Div(data["alert_message"], className="alert-box-text"),
                    html.Span("↗", className="alert-box-arrow"),
                ],
            ),
            html.Div(
                className="category-legend-box",
                title=(
                    "Tasa de mortalidad estandarizada por edad (Asma + EPOC, por 100k): "
                    f"Baja < {RISK_THRESHOLDS['Moderada']:.0f} · "
                    f"Moderada {RISK_THRESHOLDS['Moderada']:.0f}–{RISK_THRESHOLDS['Alta']:.0f} · "
                    f"Alta ≥ {RISK_THRESHOLDS['Alta']:.0f}"
                ),
                children=[
                    html.Div("Categoria", className="category-legend-title"),
                    html.Div(
                        className="category-row",
                        children=[
                            html.Div(className="category-strip strip-low"),
                            html.Div(
                                className="category-row-meta",
                                children=[
                                    html.Span("Baja"),
                                    html.Span(f"{data['category_counts']['Baja']} países"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="category-row",
                        children=[
                            html.Div(className="category-strip strip-mod"),
                            html.Div(
                                className="category-row-meta",
                                children=[
                                    html.Span("Moderada"),
                                    html.Span(f"{data['category_counts']['Moderada']} países"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="category-row",
                        children=[
                            html.Div(className="category-strip strip-high"),
                            html.Div(
                                className="category-row-meta",
                                children=[
                                    html.Span("Alta"),
                                    html.Span(f"{data['category_counts']['Alta']} países"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    map_hint = (
        f"País activo: {country} · Haz clic en otro país del mapa o selecciona 'Todos los países'"
        if not data["is_global"]
        else "Haz clic en cualquier país del mapa para filtrar los indicadores globales"
    )

    map_card = html.Div(
        className="map-card-container",
        children=[
            dcc.Graph(
                id="tab1-world-map",
                figure=_build_world_map(data["map_df"], country, year),
                config=GRAPH_CONFIG,
                style={"height": "100%", "minHeight": "540px", "width": "100%"},
            ),
            html.Div(map_hint, className="map-overlay-hint"),
            html.Button(
                "↺ Restablecer vista global",
                id="tab1-reset-global-btn",
                n_clicks=0,
                className="map-reset-btn",
                style={} if not data["is_global"] else {"display": "none"},
            ),
        ],
    )

    return html.Div(
        children=[
            dbc.Row(
                className="g-3 dash-row",
                children=[
                    dbc.Col(kpi_deaths, xl=3, md=6, xs=12),
                    dbc.Col(kpi_avisa, xl=3, md=6, xs=12),
                    dbc.Col(kpi_prevalence, xl=3, md=6, xs=12),
                    dbc.Col(kpi_pollutant, xl=3, md=6, xs=12),
                ],
            ),
            dbc.Row(
                className="g-3 dash-row align-items-stretch",
                children=[
                    dbc.Col(sidebar_card, lg=3, md=4, xs=12),
                    dbc.Col(map_card, lg=9, md=8, xs=12),
                ],
            ),
        ]
    )
