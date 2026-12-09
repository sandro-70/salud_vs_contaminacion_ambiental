from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from src.data_loader import (
    ALL_COUNTRIES_LABEL,
    DEFAULT_DISEASE,
    get_filter_options,
    get_tab3_data,
    get_tab4_forecast,
    warm_cache,
)
from src.export import build_export_workbook
from src.tabs.tab1 import render_tab1
from src.tabs.tab2 import render_tab2
from src.tabs.tab3 import (
    build_tab3_heatmap_fig,
    build_tab3_joint_fig,
    build_tab3_parcoords_fig,
    build_tab3_scatter_fig,
    render_tab3,
)
from src.tabs.tab4 import (
    build_tab4_forecast_fig,
    build_tab4_top10_fig,
    build_tab4_waterfall_fig,
    render_tab4,
)
from src.theme import PALETTE


TAB_META = {
    "tab1": {"label": "General", "subtitle": "El Panorama actual"},
    "tab2": {"label": "Asma vs EPOC", "subtitle": "Perfil Demográfico — Asma vs. EPOC"},
    "tab3": {"label": "Diagnostico", "subtitle": "Análisis Diagnóstico — Contaminación vs. Salud"},
    "tab4": {"label": "Proyecciones", "subtitle": "Escenarios y Proyecciones — Análisis Predictivo + What-If"},
}

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True,
    title="Air Quality · Respiratory Health Dashboard",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server

# Carga los datos en memoria antes del primer request
warm_cache()


def _build_layout() -> html.Div:
    opts = get_filter_options()

    header = html.Header(
        className="dashboard-header",
        children=[
            html.Div(
                className="header-top-row",
                children=[
                    html.Div(
                        className="header-text-block",
                        children=[
                            html.Div("AIR QUALITY · RESPIRATORY HEALTH", className="header-eyebrow"),
                            html.H1(
                                "Evolución de las enfermedades respiratorias crónicas y el rol de la contaminación ambiental",
                                className="header-title",
                            ),
                        ],
                    ),
                ],
            ),
            html.P(
                TAB_META["tab1"]["subtitle"],
                id="header-subtitle",
                className="header-subtitle",
            ),
        ],
    )

    nav_bar = html.Nav(
        className="pill-nav-wrapper",
        children=[
            html.Div(className="pill-nav-spacer"),
            html.Div(
                className="pill-nav-bar",
                children=[
                    html.Button(
                        TAB_META[tab_key]["label"],
                        id=f"nav-{tab_key}",
                        n_clicks=0,
                        className=(
                            "pill-nav-btn pill-nav-btn-active"
                            if tab_key == "tab1"
                            else "pill-nav-btn"
                        ),
                    )
                    for tab_key in ("tab1", "tab2", "tab3", "tab4")
                ],
            ),
            html.Button(
                "⬇ Exportar a Excel (.xlsx)",
                id="export-excel-btn",
                n_clicks=0,
                className="export-excel-btn",
                title="Descarga los datos filtrados activos en un archivo .xlsx",
            ),
        ],
    )

    # Filtros globales (ocultos en la pestaña General)
    global_filters = html.Div(
        id="global-filter-bar",
        className="global-filter-bar is-hidden",
        children=[
            html.Div(
                className="global-filter-item",
                children=[
                    html.Label("Región/País", className="global-filter-label"),
                    dbc.Select(
                        id="global-country",
                        options=[{"label": c, "value": c} for c in opts["countries"]],
                        value=ALL_COUNTRIES_LABEL,
                        className="clean-select",
                    ),
                ],
            ),
            html.Div(
                className="global-filter-item",
                children=[
                    html.Label("Enfermedad", className="global-filter-label"),
                    dbc.Select(
                        id="global-disease",
                        options=[{"label": d, "value": d} for d in opts["diseases"]],
                        value=DEFAULT_DISEASE,
                        className="clean-select",
                    ),
                ],
            ),
            html.Div(
                className="global-filter-item",
                children=[
                    html.Label("Medida", className="global-filter-label"),
                    dbc.Select(
                        id="global-measure",
                        options=[{"label": m, "value": m} for m in opts["measures"]],
                        value="Muertes",
                        className="clean-select",
                    ),
                ],
            ),
            html.Div(
                className="global-filter-item",
                children=[
                    html.Label("Métrica", className="global-filter-label"),
                    dbc.Select(
                        id="global-metric",
                        options=[
                            {"label": "Tasa (est. por 100k)", "value": "Tasa"},
                            {"label": "Número absoluto", "value": "Número"},
                        ],
                        value="Tasa",
                        className="clean-select",
                    ),
                ],
            ),
            html.Div(
                id="global-pollutant-item",
                className="global-filter-item",
                style={"display": "none"},
                children=[
                    html.Label("Contaminante", className="global-filter-label"),
                    dbc.Select(
                        id="global-pollutant",
                        options=[{"label": p, "value": p} for p in opts["pollutants"]],
                        value="PM2.5",
                        className="clean-select",
                    ),
                ],
            ),
            html.Div(
                className="global-filter-item filter-sex",
                children=[
                    html.Label("Sexo", className="global-filter-label"),
                    dbc.Select(
                        id="global-sex",
                        options=[{"label": s, "value": s} for s in opts["sexes"]],
                        value="Ambos sexos",
                        className="clean-select",
                    ),
                ],
            ),
            html.Div(
                className="global-filter-item filter-year",
                children=[
                    html.Label("Año", className="global-filter-label"),
                    dbc.Select(
                        id="global-year",
                        options=[{"label": str(y), "value": str(y)} for y in opts["years"]],
                        value="2023",
                        className="clean-select",
                    ),
                ],
            ),
        ],
    )

    return html.Div(
        className="dashboard-shell",
        children=[
            dcc.Store(id="active-tab-store", data="tab1"),
            dcc.Store(id="tab3-topn-store", data="Top 10"),
            dcc.Store(id="tab4-horizon-store", data=2028),
            dcc.Store(id="tab4-pm25-store", data=-15),
            dcc.Download(id="download-filtered-excel"),
            # Slider oculto para precargar el componente usado en Proyecciones
            html.Div(
                style={"display": "none"},
                children=dcc.Slider(
                    id="_preload-slider",
                    min=-30,
                    max=30,
                    step=5,
                    value=-15,
                    allow_direct_input=False,
                ),
            ),
            header,
            nav_bar,
            global_filters,
            html.Main(
                id="tab-content-container",
                children=render_tab1(country=ALL_COUNTRIES_LABEL, year=2023),
            ),
        ],
    )


app.layout = _build_layout()


# Navegación entre pestañas
@app.callback(
    Output("active-tab-store", "data"),
    Output("header-subtitle", "children"),
    Output("global-filter-bar", "className"),
    Output("global-pollutant-item", "style"),
    Output("nav-tab1", "className"),
    Output("nav-tab2", "className"),
    Output("nav-tab3", "className"),
    Output("nav-tab4", "className"),
    Output("tab-content-container", "children"),
    Input("nav-tab1", "n_clicks"),
    Input("nav-tab2", "n_clicks"),
    Input("nav-tab3", "n_clicks"),
    Input("nav-tab4", "n_clicks"),
    Input("global-country", "value"),
    Input("global-disease", "value"),
    Input("global-measure", "value"),
    Input("global-metric", "value"),
    Input("global-sex", "value"),
    Input("global-year", "value"),
    Input("global-pollutant", "value"),
    State("active-tab-store", "data"),
    State("tab3-topn-store", "data"),
    State("tab4-pm25-store", "data"),
    State("tab4-horizon-store", "data"),
    prevent_initial_call=True,
)
def navigate_and_render_tab(
    _n1,
    _n2,
    _n3,
    _n4,
    country,
    disease,
    measure,
    metric,
    sex,
    year_str,
    pollutant,
    current_tab,
    tab3_topn,
    tab4_pm25,
    tab4_horizon,
):
    triggered = ctx.triggered_id
    tab_map = {
        "nav-tab1": "tab1",
        "nav-tab2": "tab2",
        "nav-tab3": "tab3",
        "nav-tab4": "tab4",
    }
    active = tab_map.get(triggered, current_tab or "tab1")
    subtitle = TAB_META[active]["subtitle"]
    filter_bar_cls = "global-filter-bar is-hidden" if active == "tab1" else "global-filter-bar"
    # El filtro de contaminante solo aplica a Diagnóstico y Proyecciones
    pollutant_item_style = {} if active in ("tab3", "tab4") else {"display": "none"}
    btn_classes = [
        "pill-nav-btn pill-nav-btn-active" if active == k else "pill-nav-btn"
        for k in ("tab1", "tab2", "tab3", "tab4")
    ]

    country = country or ALL_COUNTRIES_LABEL
    disease = disease or DEFAULT_DISEASE
    measure = measure or "Muertes"
    metric = metric or "Tasa"
    sex = sex or "Ambos sexos"
    year = int(year_str or 2023)
    pollutant = pollutant or "PM2.5"

    if active == "tab1":
        content = render_tab1(country=country, year=year)
    elif active == "tab2":
        content = render_tab2(
            country=country,
            disease=disease,
            measure=measure,
            metric=metric,
            year=year,
            sex=sex,
        )
    elif active == "tab3":
        content = render_tab3(
            country=country,
            disease=disease,
            measure=measure,
            metric=metric,
            year=year,
            pollutant=pollutant,
            top_n=tab3_topn or "Top 10",
            sex=sex,
        )
    else:
        content = render_tab4(
            country=country,
            disease=disease,
            measure=measure,
            metric=metric,
            pm25_delta=int(tab4_pm25 if tab4_pm25 is not None else -15),
            horizon=int(tab4_horizon or 2028),
            sex=sex,
        )

    return active, subtitle, filter_bar_cls, pollutant_item_style, *btn_classes, content


# Exportación a Excel
@app.callback(
    Output("download-filtered-excel", "data"),
    Input("export-excel-btn", "n_clicks"),
    State("active-tab-store", "data"),
    State("global-country", "value"),
    State("global-disease", "value"),
    State("global-measure", "value"),
    State("global-metric", "value"),
    State("global-sex", "value"),
    State("global-year", "value"),
    State("global-pollutant", "value"),
    State("tab3-topn-store", "data"),
    State("tab4-pm25-store", "data"),
    State("tab4-horizon-store", "data"),
    prevent_initial_call=True,
)
def export_filtered_excel(
    _n_clicks,
    active_tab,
    country,
    disease,
    measure,
    metric,
    sex,
    year_str,
    tab3_pollutant,
    tab3_topn,
    tab4_pm25,
    tab4_horizon,
):
    content, filename = build_export_workbook(
        active_tab=active_tab or "tab1",
        country=country or ALL_COUNTRIES_LABEL,
        disease=disease or DEFAULT_DISEASE,
        measure=measure or "Muertes",
        metric=metric or "Tasa",
        sex=sex or "Ambos sexos",
        year=int(year_str or 2023),
        tab3_pollutant=tab3_pollutant or "PM2.5",
        tab3_topn=tab3_topn or "Top 10",
        tab4_pm25_delta=int(tab4_pm25 if tab4_pm25 is not None else -15),
        tab4_horizon=int(tab4_horizon or 2028),
    )
    return dcc.send_bytes(lambda buf: buf.write(content), filename)


# Sincroniza los controles de la pestaña General con los filtros globales
@app.callback(
    Output("global-country", "value"),
    Output("global-year", "value"),
    Input("tab1-country-select", "value"),
    Input("tab1-year-select", "value"),
    Input("tab1-world-map", "clickData"),
    Input("tab1-reset-global-btn", "n_clicks"),
    State("global-country", "value"),
    State("global-year", "value"),
    prevent_initial_call=True,
)
def sync_tab1_controls_to_global(tab1_country, tab1_year, map_click, _reset_clicks, curr_country, curr_year):
    trig = ctx.triggered_id
    out_country = no_update
    out_year = no_update

    if trig == "tab1-reset-global-btn":
        if curr_country != ALL_COUNTRIES_LABEL:
            out_country = ALL_COUNTRIES_LABEL
    elif trig == "tab1-country-select" and tab1_country and tab1_country != curr_country:
        out_country = tab1_country
    elif trig == "tab1-year-select" and tab1_year and str(tab1_year) != str(curr_year):
        out_year = str(tab1_year)
    elif trig == "tab1-world-map" and map_click and map_click.get("points"):
        pt = map_click["points"][0]
        cdata = pt.get("customdata")
        if cdata and len(cdata) > 0:
            clicked_country = cdata[0]
            # Clic sobre el país activo vuelve a la vista global
            out_country = (
                ALL_COUNTRIES_LABEL if clicked_country == curr_country else clicked_country
            )

    return out_country, out_year


# Diagnóstico: selector Top 5 / Top 10
@app.callback(
    Output("tab3-topn-store", "data"),
    Output("tab3-topn-top-5", "className"),
    Output("tab3-topn-top-10", "className"),
    Output("tab3-scatter-graph", "figure"),
    Output("tab3-joint-graph", "figure"),
    Output("tab3-parcoords-graph", "figure"),
    Output("tab3-parcoords-legend", "children"),
    Output("tab3-heatmap-graph", "figure"),
    Output("tab3-kpi-r-val", "children"),
    Output("tab3-kpi-r2-val", "children"),
    Output("tab3-kpi-dom-val", "children"),
    Input("tab3-topn-top-5", "n_clicks"),
    Input("tab3-topn-top-10", "n_clicks"),
    State("global-pollutant", "value"),
    State("tab3-topn-store", "data"),
    State("global-country", "value"),
    State("global-disease", "value"),
    State("global-measure", "value"),
    State("global-metric", "value"),
    State("global-sex", "value"),
    State("global-year", "value"),
    prevent_initial_call=True,
)
def update_tab3_local_controls(
    _t5,
    _t10,
    curr_pol,
    curr_topn,
    country,
    disease,
    measure,
    metric,
    sex,
    year_str,
):
    # Ignora el disparo inicial con n_clicks = 0
    trig = ctx.triggered_id if ctx.triggered and ctx.triggered[0].get("value") else None
    topn_map = {
        "tab3-topn-top-5": "Top 5",
        "tab3-topn-top-10": "Top 10",
    }
    pollutant = curr_pol or "PM2.5"
    top_n = topn_map.get(trig, curr_topn or "Top 10")

    data = get_tab3_data(
        country=country or ALL_COUNTRIES_LABEL,
        disease=disease or DEFAULT_DISEASE,
        measure=measure or "Muertes",
        metric=metric or "Tasa",
        year=int(year_str or 2023),
        pollutant=pollutant,
        top_n=top_n,
        sex=sex or "Ambos sexos",
    )
    kpis = data["kpis"]
    focus_country = data["focus_country"]

    top_cls = [
        "mini-toggle-btn mini-toggle-btn-active" if top_n == t else "mini-toggle-btn"
        for t in ("Top 5", "Top 10")
    ]

    parcoords_legend = [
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
    ]

    return (
        top_n,
        *top_cls,
        build_tab3_scatter_fig(data),
        build_tab3_joint_fig(data),
        build_tab3_parcoords_fig(data),
        parcoords_legend,
        build_tab3_heatmap_fig(data),
        f"{kpis['pearson_r']:.2f} ({kpis['r_strength']})",
        f"{kpis['r_squared']:.2f}",
        kpis["dominant_pollutant"],
    )


# Proyecciones: simulador de PM2.5 y horizonte
@app.callback(
    Output("tab4-pm25-store", "data"),
    Output("tab4-horizon-store", "data"),
    Output("tab4-horizon-2028", "className"),
    Output("tab4-horizon-2030", "className"),
    Output("tab4-slider-badge", "children"),
    Output("tab4-slider-badge", "className"),
    Output("tab4-legend-sim-label", "children"),
    Output("tab4-kpi-proj-title", "children"),
    Output("tab4-kpi-proj-val", "children"),
    Output("tab4-kpi-proj-sub", "children"),
    Output("tab4-kpi-mape-val", "children"),
    Output("tab4-kpi-gap-title", "children"),
    Output("tab4-kpi-gap-val", "children"),
    Output("tab4-kpi-gap-val", "style"),
    Output("tab4-kpi-gap-sub", "children"),
    Output("tab4-forecast-title", "children"),
    Output("tab4-forecast-subtitle", "children"),
    Output("tab4-forecast-graph", "figure"),
    Output("tab4-top10-title", "children"),
    Output("tab4-top10-graph", "figure"),
    Output("tab4-waterfall-title", "children"),
    Output("tab4-waterfall-graph", "figure"),
    Input("tab4-pm25-slider", "value"),
    Input("tab4-horizon-2028", "n_clicks"),
    Input("tab4-horizon-2030", "n_clicks"),
    State("tab4-horizon-store", "data"),
    State("global-country", "value"),
    State("global-disease", "value"),
    State("global-measure", "value"),
    State("global-metric", "value"),
    State("global-sex", "value"),
    prevent_initial_call=True,
)
def update_tab4_simulator(
    pm_delta,
    _h2028,
    _h2030,
    curr_horizon,
    country,
    disease,
    measure,
    metric,
    sex,
):
    trig = ctx.triggered_id
    if trig == "tab4-horizon-2028":
        horizon = 2028
    elif trig == "tab4-horizon-2030":
        horizon = 2030
    else:
        horizon = int(curr_horizon or 2028)

    pm_delta = int(pm_delta if pm_delta is not None else -15)
    measure = measure or "Muertes"
    metric = metric or "Tasa"

    data = get_tab4_forecast(
        country=country or ALL_COUNTRIES_LABEL,
        disease=disease or DEFAULT_DISEASE,
        measure=measure,
        metric=metric,
        pm25_delta_pct=pm_delta,
        horizon=horizon,
        sex=sex or "Ambos sexos",
    )
    kpis = data["kpis"]
    gap_pct = kpis["impact_gap_pct"]
    gap_color = PALETTE["teal"] if gap_pct <= 0 else PALETTE["coral_deep"]
    gap_sub = (
        "Reducción estimada bajo el escenario simulado"
        if gap_pct <= 0
        else "Incremento estimado por mayor contaminación"
    )
    pill_cls = "slider-value-pill is-positive" if pm_delta > 0 else "slider-value-pill"

    h28_cls = "horizon-btn horizon-btn-active" if horizon == 2028 else "horizon-btn"
    h30_cls = "horizon-btn horizon-btn-active" if horizon == 2030 else "horizon-btn"

    return (
        pm_delta,
        horizon,
        h28_cls,
        h30_cls,
        f"{pm_delta:+d}%",
        pill_cls,
        f"Escenario Simulado ({pm_delta:+d}% PM2.5)",
        f"{'Tasa' if metric == 'Tasa' else 'Carga'} Proyectada ({horizon})",
        kpis["base_end_formatted"],
        f"Tendencia base estimada para {data['focus_country']}",
        f"MAPE: {kpis['mape']:.1f}%",
        f"Brecha de Impacto ({horizon})",
        f"{gap_pct:+.1f}% {measure.lower()}",
        {"color": gap_color},
        gap_sub,
        f"PROYECCIÓN ANUAL Y ESCENARIOS DE IMPACTO (2014–{horizon})",
        f"Serie histórica + escenario simulado con banda de confianza del 95% · {data['focus_country']} · {data['sex']}",
        build_tab4_forecast_fig(data),
        f"TOP 10 PAÍSES EN ALERTA AL {horizon} ({'Tasa %' if metric == 'Tasa' else 'Variación %'})",
        build_tab4_top10_fig(data),
        f"DESGLOSE DE IMPACTO: VIDAS SALVADAS AL {horizon}",
        build_tab4_waterfall_fig(data),
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
