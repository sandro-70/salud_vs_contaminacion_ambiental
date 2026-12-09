"""Exportación a Excel de los datos filtrados.

Hojas: resumen de filtros y KPIs, datos de salud filtrados y una tercera hoja
que depende de la pestaña activa (contaminantes, diagnóstico o proyección).
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from src.data_loader import (
    AGE_ALL,
    AGE_STD,
    ALL_COUNTRIES_LABEL,
    DEFAULT_DISEASE,
    DISEASES,
    SEX_BOTH,
    get_tab2_data,
    get_tab3_data,
    get_tab4_forecast,
    get_tab1_data,
    load_contaminantes,
    load_salud,
)

TAB_LABELS: dict[str, str] = {
    "tab1": "General (Panorama actual)",
    "tab2": "Asma vs. EPOC",
    "tab3": "Diagnóstico Multivariable",
    "tab4": "Proyecciones y Simulador What-If",
}

TAB2_KPI_LABELS: dict[str, str] = {
    "death_share": "Participación de la enfermedad en muertes Asma + EPOC (%)",
    "prev_share": "Participación de la enfermedad en prevalencia Asma + EPOC (%)",
    "avisa_share": "Participación de la enfermedad en AVISA Asma + EPOC (%)",
    "vuln_label": "Grupo demográfico más vulnerable",
    "vuln_rate": "Tasa del grupo más vulnerable (por 100k)",
}
TAB3_KPI_LABELS: dict[str, str] = {
    "pearson_r": "Correlación de Pearson (r)",
    "spearman_rho": "Correlación de Spearman (ρ)",
    "p_value": "Valor p",
    "r_strength": "Fuerza de la correlación",
    "r_squared": "Coeficiente de determinación (R²)",
    "r_squared_pct": "Variación explicada (%)",
    "dominant_pollutant": "Contaminante dominante",
    "dominant_desc": "Descripción de dominancia",
    "disease_label": "Enfermedad analizada",
}
TAB4_KPI_LABELS: dict[str, str] = {
    "base_end_formatted": "Proyección base al horizonte",
    "sim_end_formatted": "Proyección simulada al horizonte",
    "mape": "MAPE del modelo — backtesting (%)",
    "impact_gap_pct": "Brecha de impacto (%)",
    "events_delta": "Eventos evitados / en riesgo",
    "unit_label": "Unidad",
}


# Formato
def _slugify(text: str) -> str:
    text = re.sub(r"[^\w\s-]", "", str(text), flags=re.UNICODE).strip()
    return re.sub(r"[\s-]+", "_", text) or "Global"


def _style_worksheet(ws: Worksheet, df: pd.DataFrame) -> None:
    """Encabezados en negrita y ancho de columnas automático."""
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="2A7B76", end_color="2A7B76", fill_type="solid")
    for col_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

        sample = [str(v) for v in df[col_name].tolist()]
        max_len = max([len(str(col_name))] + [len(v) for v in sample]) if sample else len(str(col_name))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 10), 48)
    ws.freeze_panes = "A2"


def _kpi_rows(kpis: dict[str, Any], label_map: dict[str, str]) -> list[tuple[str, Any]]:
    return [(label_map.get(key, key), value) for key, value in kpis.items() if key in label_map]


# Hoja de datos de salud
def _salud_filtrada(country: str, disease: str, measure: str, metric: str, sex: str) -> pd.DataFrame:
    df = load_salud()
    age = AGE_STD if metric == "Tasa" else AGE_ALL
    mask = (
        (df["sex_name"] == sex)
        & (df["age_name"] == age)
        & (df["metric_name"] == metric)
        & (df["measure_name"] == measure)
    )
    if disease in DISEASES:
        mask &= df["cause_name"] == disease
    if country != ALL_COUNTRIES_LABEL:
        mask &= df["location_name"] == country

    cols = [
        "location_name", "iso3", "cause_name", "measure_name", "sex_name",
        "age_name", "metric_name", "year", "val", "lower", "upper",
    ]
    out = df.loc[mask, cols].sort_values(["location_name", "cause_name", "year"]).reset_index(drop=True)
    return out.rename(
        columns={
            "location_name": "País",
            "iso3": "ISO3",
            "cause_name": "Enfermedad",
            "measure_name": "Medida",
            "sex_name": "Sexo",
            "age_name": "Grupo de edad",
            "metric_name": "Métrica",
            "year": "Año",
            "val": "Valor",
            "lower": "IC Inferior (IHME)",
            "upper": "IC Superior (IHME)",
        }
    )


# Tercera hoja según la pestaña
def _contaminantes_filtrados(country: str) -> pd.DataFrame:
    df = load_contaminantes()
    mask = (df["sex_name"] == SEX_BOTH) & (df["age_name"] == AGE_ALL)
    if country != ALL_COUNTRIES_LABEL:
        mask &= df["location_name"] == country
    cols = ["location_name", "iso3", "rei_name", "year", "val", "lower", "upper"]
    out = df.loc[mask, cols].sort_values(["location_name", "rei_name", "year"]).reset_index(drop=True)
    return out.rename(
        columns={
            "location_name": "País",
            "iso3": "ISO3",
            "rei_name": "Contaminante",
            "year": "Año",
            "val": "SEV (0-100)",
            "lower": "IC Inferior (IHME)",
            "upper": "IC Superior (IHME)",
        }
    )


def _tab3_cruzado_export(data: dict[str, Any]) -> pd.DataFrame:
    health_label = f"{data['measure']} ({data['metric']}) — medida seleccionada"
    df = data["scatter_df"].rename(
        columns={
            "location_name": "País",
            "iso3": "ISO3",
            "health_val": health_label,
            "health_lower": "IC Inferior (IHME)",
            "health_upper": "IC Superior (IHME)",
            "asma_mort": "Tasa Mortalidad Asma (por 100k)",
            "epoc_mort": "Tasa Mortalidad EPOC (por 100k)",
            "total_mort": "Tasa Mortalidad Total (por 100k)",
            "total_avisa": "AVISA Total (por 100k)",
            "quadrant": "Cuadrante diagnóstico",
            "is_focus": "País foco",
        }
    )
    cols = [
        "País", "ISO3", "PM2.5", "NO2", "Ozono", health_label,
        "IC Inferior (IHME)", "IC Superior (IHME)",
        "Tasa Mortalidad Asma (por 100k)", "Tasa Mortalidad EPOC (por 100k)",
        "Tasa Mortalidad Total (por 100k)", "AVISA Total (por 100k)",
        "Cuadrante diagnóstico", "País foco",
    ]
    return df[cols].sort_values("Tasa Mortalidad Total (por 100k)", ascending=False).reset_index(drop=True)


def _tab4_series_export(data: dict[str, Any]) -> pd.DataFrame:
    sim_label = f"Escenario Simulado ({data['pm25_delta_pct']:+d}% PM2.5)"
    return data["series_df"].rename(
        columns={
            "year": "Año",
            "hist": "Histórico",
            "hist_lo": "Histórico IC Inf. (IHME)",
            "hist_hi": "Histórico IC Sup. (IHME)",
            "base": "Proyección Base",
            "base_lo": "Base IC Inf. (95%)",
            "base_hi": "Base IC Sup. (95%)",
            "critical": "Escenario Crítico (+15% PM2.5)",
            "crit_lo": "Crítico IC Inf. (95%)",
            "crit_hi": "Crítico IC Sup. (95%)",
            "simulated": sim_label,
            "sim_lo": "Simulado IC Inf. (95%)",
            "sim_hi": "Simulado IC Sup. (95%)",
        }
    )


# Construcción del archivo
def build_export_workbook(
    *,
    active_tab: str,
    country: str,
    disease: str,
    measure: str,
    metric: str,
    sex: str,
    year: int,
    tab3_pollutant: str = "PM2.5",
    tab3_topn: str = "Top 10",
    tab4_pm25_delta: int = -15,
    tab4_horizon: int = 2028,
) -> tuple[bytes, str]:
    """Genera el .xlsx y devuelve (contenido, nombre_de_archivo)."""
    active_tab = active_tab if active_tab in TAB_LABELS else "tab1"
    country = country or ALL_COUNTRIES_LABEL
    disease = disease or DEFAULT_DISEASE
    measure = measure or "Muertes"
    metric = metric or "Tasa"
    sex = sex or SEX_BOTH
    year = int(year or 2023)

    summary_rows: list[tuple[str, Any]] = [
        ("Pestaña activa", TAB_LABELS[active_tab]),
        ("País / Región", country),
        ("Enfermedad", disease),
        ("Medida", measure),
        ("Métrica", metric),
        ("Sexo", sex),
        ("Año", year),
    ]

    if active_tab == "tab1":
        data = get_tab1_data(country=country, year=year)
        kpis: list[tuple[str, Any]] = [
            ("Muertes totales", data["total_deaths_formatted"]),
            ("Variación de muertes vs. 2014 (%)", data["deaths_pct_change"]),
            ("Participación muertes EPOC (%)", data["deaths_epoc_pct"]),
            ("Participación muertes Asma (%)", data["deaths_asma_pct"]),
            ("Tasa AVISA estandarizada por edad (por 100k)", round(data["avisa_rate"], 1)),
            ("Variación tasa AVISA vs. 2014 (%)", data["avisa_rate_pct_change"]),
            ("Prevalencia total", data["prevalence_formatted"]),
            ("Variación de prevalencia vs. 2014 (%)", data["prevalence_pct_change"]),
            ("Participación prevalencia Asma (%)", data["prevalence_asma_pct"]),
            ("Participación prevalencia EPOC (%)", data["prevalence_epoc_pct"]),
            ("Contaminante de mayor exposición", data["top_pollutant"]),
            ("Exposición del contaminante de mayor exposición (SEV)",
             data["pollutant_sev"][data["top_pollutant"]]),
            ("Variación de su exposición vs. 2014 (%)", data["top_pollutant_pct_change"]),
            ("Nivel de alerta", data["alert_level"]),
            ("Mensaje de alerta", data["alert_message"]),
        ]
        sheet3_df = _contaminantes_filtrados(country)
    elif active_tab == "tab2":
        data = get_tab2_data(country=country, disease=disease, measure=measure, metric=metric, year=year, sex=sex)
        kpis = _kpi_rows(data["kpis"], TAB2_KPI_LABELS)
        sheet3_df = _contaminantes_filtrados(country)
    elif active_tab == "tab3":
        summary_rows.append(("Contaminante analizado", tab3_pollutant))
        summary_rows.append(("Top-N comparado", tab3_topn))
        data = get_tab3_data(
            country=country, disease=disease, measure=measure, metric=metric, year=year,
            pollutant=tab3_pollutant, top_n=tab3_topn, sex=sex,
        )
        kpis = _kpi_rows(data["kpis"], TAB3_KPI_LABELS)
        sheet3_df = _tab3_cruzado_export(data)
    else:  # tab4
        summary_rows.append(("Horizonte de proyección", tab4_horizon))
        summary_rows.append(("Escenario What-If PM2.5", f"{tab4_pm25_delta:+d}%"))
        data = get_tab4_forecast(
            country=country,
            disease=disease if disease in DISEASES else DEFAULT_DISEASE,
            measure=measure, metric=metric,
            pm25_delta_pct=tab4_pm25_delta, horizon=tab4_horizon, sex=sex,
        )
        kpis = _kpi_rows(data["kpis"], TAB4_KPI_LABELS)
        sheet3_df = _tab4_series_export(data)

    summary_rows.append(("Fecha y hora de descarga", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    summary_rows.extend(kpis)
    summary_df = pd.DataFrame(summary_rows, columns=["Campo", "Valor"])
    salud_df = _salud_filtrada(country, disease, measure, metric, sex)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Resumen_Filtros_y_KPIs", index=False)
        salud_df.to_excel(writer, sheet_name="Datos_Salud_Filtrados", index=False)
        sheet3_df.to_excel(writer, sheet_name="Contaminantes_o_Proyeccion", index=False)

        _style_worksheet(writer.sheets["Resumen_Filtros_y_KPIs"], summary_df)
        _style_worksheet(writer.sheets["Datos_Salud_Filtrados"], salud_df)
        _style_worksheet(writer.sheets["Contaminantes_o_Proyeccion"], sheet3_df)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"dashboard_{active_tab}_{_slugify(country)}_{timestamp}.xlsx"
    return buffer.getvalue(), filename
