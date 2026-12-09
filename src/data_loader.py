"""Carga y agregación de los datos procesados (IHME GBD 2014–2023, 204 países).

La población se estima como Número / Tasa * 100 000 a partir de la prevalencia de asma.
La vista global suma conteos y pondera las tasas por población.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression


# Constantes
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

SALUD_FILE = "salud_consolidado.csv"
CONTAMINANTES_FILE = "contaminantes_consolidado.csv"
CRUZADO_FILE = "salud_contaminantes_cruzado.csv"

ALL_COUNTRIES_LABEL = "Todos los países"
DEFAULT_FOCUS_COUNTRY = "Honduras"

# Etiqueta larga IHME -> etiqueta corta de la interfaz
CAUSE_LABELS: dict[str, str] = {
    "Asma": "Asma",
    "Enfermedad pulmonar obstructiva crónica": "EPOC",
}
MEASURE_LABELS: dict[str, str] = {
    "Muertes": "Muertes",
    "AVISA (Años de Vida Saludable Perdidos)": "AVISA",
    "Prevalencia": "Prevalencia",
}
# Etiqueta corta -> etiqueta larga IHME
CAUSE_LABELS_FULL: dict[str, str] = {v: k for k, v in CAUSE_LABELS.items()}
MEASURE_LABELS_FULL: dict[str, str] = {v: k for k, v in MEASURE_LABELS.items()}

DISEASES = ["Asma", "EPOC"]
DEFAULT_DISEASE = "Asma"
MEASURES = ["Muertes", "AVISA", "Prevalencia"]
METRICS = ["Tasa", "Número"]
POLLUTANTS = ["PM2.5", "NO2", "Ozono"]
POLLUTANT_META = {
    "PM2.5": {
        "short_label": "PM2.5 (Partículas)",
    },
    "NO2": {
        "short_label": "NO2 (Dióxido de Nitrógeno)",
    },
    "Ozono": {
        "short_label": "Ozono (Troposférico)",
    },
}

SEX_BOTH = "Ambos sexos"
SEXES = ["Hombre", "Mujer"]
SEXES_ALL = ["Hombre", "Mujer", SEX_BOTH]

AGE_ALL = "Todas las edades"
AGE_STD = "Estandarizada por edad"
AGE_GROUPS = ["<20 años", "20-54 años", "55+ años"]

HISTORICAL_YEARS = list(range(2014, 2024))
AGE_BREAKDOWN_YEAR = 2023  # único año con desglose por edad

# Umbrales de riesgo: tasa estandarizada de mortalidad Asma + EPOC por 100k (terciles de 2023)
RISK_THRESHOLDS = {"Moderada": 20.0, "Alta": 35.0}


# Carga de datos
def _read_processed(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró '{path}'. Ejecute los notebooks de preparación "
            "(Fase 1 y Fase 2) para generar los datasets de data/processed/."
        )
    return pd.read_csv(path, encoding="utf-8")


def homologate_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Reemplaza las etiquetas largas de IHME por las etiquetas cortas de la interfaz."""
    out = df.copy()
    if "cause_name" in out.columns:
        out["cause_name"] = out["cause_name"].map(lambda v: CAUSE_LABELS.get(v, v))
    if "measure_name" in out.columns:
        out["measure_name"] = out["measure_name"].map(lambda v: MEASURE_LABELS.get(v, v))
    return out


def _to_categories(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


@lru_cache(maxsize=1)
def load_salud() -> pd.DataFrame:
    """Dataset de salud (Asma y EPOC) con etiquetas homologadas."""
    df = homologate_labels(_read_processed(SALUD_FILE))
    return _to_categories(
        df, ["measure_name", "location_name", "sex_name", "age_name", "cause_name", "metric_name", "iso3"]
    )


@lru_cache(maxsize=1)
def load_contaminantes() -> pd.DataFrame:
    """Dataset de exposición SEV (PM2.5, NO2, Ozono)."""
    df = _read_processed(CONTAMINANTES_FILE)
    return _to_categories(df, ["location_name", "sex_name", "age_name", "rei_name", "iso3"])


@lru_cache(maxsize=1)
def load_cruzado() -> pd.DataFrame:
    """Tabla cruzada salud × contaminantes."""
    df = homologate_labels(_read_processed(CRUZADO_FILE))
    return _to_categories(
        df, ["measure_name", "location_name", "sex_name", "age_name", "cause_name", "metric_name", "iso3"]
    )


def warm_cache() -> None:
    """Precarga los datasets al iniciar la app."""
    load_salud()
    load_contaminantes()
    load_cruzado()
    load_population()
    get_countries()
    _panel_elasticities()


@lru_cache(maxsize=None)
def _salud_subset(sex: str, age: str, metric: str) -> pd.DataFrame:
    """Subconjunto de salud por sexo, edad y métrica."""
    df = load_salud()
    mask = (df["sex_name"] == sex) & (df["age_name"] == age) & (df["metric_name"] == metric)
    cols = ["location_name", "iso3", "sex_name", "age_name", "cause_name", "measure_name", "year", "val", "lower", "upper"]
    sub = df.loc[mask, cols].copy()
    for col in ("location_name", "iso3", "sex_name", "age_name", "cause_name", "measure_name"):
        sub[col] = sub[col].astype(str)
    return sub.reset_index(drop=True)


@lru_cache(maxsize=1)
def _contaminantes_both() -> pd.DataFrame:
    """Exposición SEV para ambos sexos y todas las edades."""
    df = load_contaminantes()
    mask = (df["sex_name"] == SEX_BOTH) & (df["age_name"] == AGE_ALL)
    sub = df.loc[mask, ["location_name", "iso3", "rei_name", "year", "val", "lower", "upper"]].copy()
    for col in ("location_name", "iso3", "rei_name"):
        sub[col] = sub[col].astype(str)
    return sub.reset_index(drop=True)


@lru_cache(maxsize=1)
def load_population() -> pd.DataFrame:
    """Población estimada por país, sexo, grupo de edad y año."""
    df = load_salud()
    mask = (
        (df["cause_name"] == "Asma")
        & (df["measure_name"] == "Prevalencia")
        & (df["metric_name"].isin(["Número", "Tasa"]))
        & (df["age_name"].isin([AGE_ALL, "20-54 años", "55+ años"]))
    )
    wide = (
        df.loc[mask, ["location_name", "sex_name", "age_name", "year", "metric_name", "val"]]
        .astype({"location_name": str, "sex_name": str, "age_name": str, "metric_name": str})
        .pivot_table(
            index=["location_name", "sex_name", "age_name", "year"],
            columns="metric_name",
            values="val",
            observed=True,
        )
        .reset_index()
    )
    wide["population"] = wide["Número"] / wide["Tasa"].replace(0, np.nan) * 100_000.0
    pop = wide[["location_name", "sex_name", "age_name", "year", "population"]].dropna()

    # <20 años (solo 2023) = Todas las edades - (20-54) - (55+)
    p23 = pop[pop["year"] == AGE_BREAKDOWN_YEAR].pivot_table(
        index=["location_name", "sex_name"], columns="age_name", values="population"
    )
    young = (p23[AGE_ALL] - p23["20-54 años"] - p23["55+ años"]).clip(lower=1.0).rename("population")
    young = young.reset_index()
    young["age_name"] = "<20 años"
    young["year"] = AGE_BREAKDOWN_YEAR

    return pd.concat([pop, young[pop.columns]], ignore_index=True)


@lru_cache(maxsize=1)
def get_countries() -> pd.DataFrame:
    """Lista de países con su código ISO3."""
    df = load_salud()
    cat = (
        df[["location_name", "iso3"]]
        .astype(str)
        .drop_duplicates()
        .sort_values("location_name")
        .reset_index(drop=True)
    )
    return cat


@lru_cache(maxsize=1)
def _country_set() -> frozenset[str]:
    return frozenset(get_countries()["location_name"])


def is_valid_country(country: str | None) -> bool:
    return bool(country) and country in _country_set()


def get_filter_options() -> dict[str, list[Any]]:
    """Opciones de los filtros."""
    return {
        "countries": [ALL_COUNTRIES_LABEL] + get_countries()["location_name"].tolist(),
        "diseases": DISEASES,
        "measures": MEASURES,
        "metrics": METRICS,
        "sexes": [SEX_BOTH, "Hombre", "Mujer"],
        "years": sorted(HISTORICAL_YEARS, reverse=True),
        "pollutants": POLLUTANTS,
    }


# Utilidades
def format_spanish_number(value: float, metric: str = "Número") -> str:
    """Formatea conteos grandes o tasas en español."""
    if metric == "Tasa":
        return f"{value:,.1f}".replace(",", " ")
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:.1f} millones"
    if abs_val >= 10_000:
        return f"{value / 1_000:.1f} mil"
    return f"{value:,.0f}".replace(",", ".")


def _scope(df: pd.DataFrame, country: str, is_global: bool) -> pd.DataFrame:
    return df if is_global else df[df["location_name"] == country]


def _classify_risk(mortality_rate: float) -> str:
    if mortality_rate < RISK_THRESHOLDS["Moderada"]:
        return "Baja"
    if mortality_rate < RISK_THRESHOLDS["Alta"]:
        return "Moderada"
    return "Alta"


def _weighted_rate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Promedio de tasas ponderado por población."""
    pop = load_population()
    pop_all = pop[pop["age_name"] == AGE_ALL][["location_name", "sex_name", "year", "population"]]
    tmp = df.merge(pop_all, on=["location_name", "sex_name", "year"], how="left")
    tmp["population"] = tmp["population"].fillna(0.0)
    value_cols = [c for c in ("val", "lower", "upper") if c in tmp.columns]
    agg_spec: dict[str, tuple[str, str]] = {"population": ("population", "sum")}
    for c in value_cols:
        tmp[f"_w_{c}"] = tmp[c] * tmp["population"]
        agg_spec[f"_w_{c}"] = (f"_w_{c}", "sum")
    g = tmp.groupby(group_cols, as_index=False).agg(**agg_spec)
    denom = g["population"].replace(0, np.nan)
    for c in value_cols:
        g[c] = g[f"_w_{c}"] / denom
    return g[group_cols + value_cols]


def _trend_label(v0: float, v1: float) -> str:
    pct = ((v1 - v0) / max(abs(v0), 1e-9)) * 100.0
    if pct <= -4.0:
        return f"Declive ({pct:+.1f}%)"
    if pct >= 4.0:
        return f"Alza sostenida ({pct:+.1f}%)"
    return f"Estable ({pct:+.1f}%)"


# Tab 1: General
@lru_cache(maxsize=16)
def _tab1_map_table(year: int) -> pd.DataFrame:
    """Tabla por país para el mapa."""
    std = _salud_subset(SEX_BOTH, AGE_STD, "Tasa")
    num = _salud_subset(SEX_BOTH, AGE_ALL, "Número")
    std_y = std[std["year"] == year]
    num_y = num[num["year"] == year]

    mort_rows = std_y[std_y["measure_name"] == "Muertes"]
    mort = (
        mort_rows.pivot_table(index=["location_name", "iso3"], columns="cause_name", values="val", aggfunc="sum")
        .reset_index()
        .rename(columns={"Asma": "asma_rate", "EPOC": "epoc_rate"})
    )
    mort["mortality_rate"] = mort["asma_rate"] + mort["epoc_rate"]
    mort_bounds = (
        mort_rows.groupby("location_name", as_index=False)[["lower", "upper"]]
        .sum()
        .rename(columns={"lower": "mort_lower", "upper": "mort_upper"})
    )

    deaths = (
        num_y[num_y["measure_name"] == "Muertes"]
        .groupby("location_name", as_index=False)[["val", "lower", "upper"]]
        .sum()
        .rename(columns={"val": "total_deaths", "lower": "deaths_lower", "upper": "deaths_upper"})
    )
    avisa = (
        std_y[std_y["measure_name"] == "AVISA"]
        .groupby("location_name", as_index=False)["val"]
        .sum()
        .rename(columns={"val": "avisa_rate"})
    )
    pol = _contaminantes_both()
    pm25 = (
        pol[(pol["year"] == year) & (pol["rei_name"] == "PM2.5")][
            ["location_name", "val", "lower", "upper"]
        ]
        .rename(columns={"val": "pm25_sev", "lower": "pm25_lower", "upper": "pm25_upper"})
    )

    map_df = (
        mort.merge(mort_bounds, on="location_name", how="left")
        .merge(deaths, on="location_name", how="left")
        .merge(avisa, on="location_name", how="left")
        .merge(pm25, on="location_name", how="left")
    )
    map_df["category"] = map_df["mortality_rate"].apply(_classify_risk)
    return map_df


def _pct_change(v0: float, v1: float) -> float:
    """Variación porcentual de ``v0`` a ``v1`` (0 si la base es nula)."""
    return ((v1 - v0) / v0) * 100.0 + 0.0 if v0 else 0.0


@lru_cache(maxsize=None)
def get_tab1_data(country: str = ALL_COUNTRIES_LABEL, year: int = 2023) -> dict[str, Any]:
    """KPIs, alerta y mapa de la pestaña General."""
    year = int(year) if int(year) in HISTORICAL_YEARS else max(HISTORICAL_YEARS)
    is_global = not is_valid_country(country)
    if is_global:
        country = ALL_COUNTRIES_LABEL
    base_year = min(HISTORICAL_YEARS)

    num = _scope(_salud_subset(SEX_BOTH, AGE_ALL, "Número"), country, is_global)
    num = num[num["year"].isin([base_year, year])]
    totals = num.groupby(["measure_name", "year", "cause_name"])["val"].sum()

    def _by_cause(measure: str, yr: int) -> tuple[float, float]:
        return float(totals.get((measure, yr, "Asma"), 0.0)), float(totals.get((measure, yr, "EPOC"), 0.0))

    def _shares(asma: float, epoc: float) -> tuple[float, float]:
        asma_pct = round(asma / max(asma + epoc, 1e-9) * 100.0, 1)
        return asma_pct, round(100.0 - asma_pct, 1)

    # 1. Muertes totales (Asma + EPOC) y participación por causa
    d_asma, d_epoc = _by_cause("Muertes", year)
    total_deaths_val = d_asma + d_epoc
    deaths_pct_change = _pct_change(sum(_by_cause("Muertes", base_year)), total_deaths_val)
    deaths_asma_pct, deaths_epoc_pct = _shares(d_asma, d_epoc)

    # 2. AVISA: tasa estandarizada por edad por 100k
    std = _scope(_salud_subset(SEX_BOTH, AGE_STD, "Tasa"), country, is_global)
    std = std[(std["measure_name"] == "AVISA") & (std["year"].isin([base_year, year]))]
    avisa_by_year = _weighted_rate(std, ["year", "cause_name"]).groupby("year")["val"].sum()
    avisa_rate = float(avisa_by_year.get(year, 0.0))
    avisa_rate_pct_change = _pct_change(float(avisa_by_year.get(base_year, 0.0)), avisa_rate)

    # 3. Prevalencia total (Asma + EPOC) y participación por causa
    p_asma, p_epoc = _by_cause("Prevalencia", year)
    prevalence_total = p_asma + p_epoc
    prevalence_pct_change = _pct_change(sum(_by_cause("Prevalencia", base_year)), prevalence_total)
    prev_asma_pct, prev_epoc_pct = _shares(p_asma, p_epoc)

    # 4. Contaminante con mayor exposición (SEV)
    pol = _scope(_contaminantes_both(), country, is_global)
    pol_avg = pol[pol["year"].isin([base_year, year])].groupby(["rei_name", "year"])["val"].mean()
    pollutant_sev = {p: round(float(pol_avg.get((p, year), 0.0)), 2) for p in POLLUTANTS}
    top_pollutant = max(POLLUTANTS, key=pollutant_sev.get)
    top_pollutant_pct_change = _pct_change(
        float(pol_avg.get((top_pollutant, base_year), 0.0)), pollutant_sev[top_pollutant]
    )

    # 5. Mapa
    map_df = _tab1_map_table(year).copy()
    map_df["is_selected"] = map_df["location_name"] == country

    high_risk_count = int((map_df["category"] == "Alta").sum())
    if is_global:
        alert_level = "high"
        alert_msg = (
            f"Se detectó una alta tasa de mortalidad (≥{RISK_THRESHOLDS['Alta']:.0f} por 100k, "
            f"estandarizada por edad) en {high_risk_count} de {len(map_df)} países durante {year}"
        )
    else:
        c_row = map_df[map_df["location_name"] == country].iloc[0]
        cat = c_row["category"]
        rate_c = float(c_row["mortality_rate"])
        if cat == "Alta":
            alert_level = "high"
            alert_msg = (
                f"{country} registra riesgo ALTO ({rate_c:.1f} muertes por 100k) "
                f"con exposición PM2.5 de {c_row['pm25_sev']:.1f} SEV"
            )
        elif cat == "Moderada":
            alert_level = "moderate"
            alert_msg = (
                f"{country} presenta riesgo MODERADO ({rate_c:.1f} muertes por 100k) "
                f"y requiere seguimiento preventivo"
            )
        else:
            alert_level = "low"
            alert_msg = (
                f"{country} mantiene riesgo BAJO ({rate_c:.1f} muertes por 100k) "
                f"con exposición PM2.5 de {c_row['pm25_sev']:.1f} SEV"
            )

    cat_counts = map_df["category"].value_counts().to_dict()

    return {
        "country": country,
        "year": year,
        "is_global": is_global,
        "base_year": base_year,
        "total_deaths": total_deaths_val,
        "total_deaths_formatted": (
            f"{total_deaths_val / 1_000_000:.2f} millones"
            if total_deaths_val >= 1_000_000
            else format_spanish_number(total_deaths_val, "Número")
        ),
        "deaths_pct_change": round(deaths_pct_change, 1),
        "deaths_asma_pct": deaths_asma_pct,
        "deaths_epoc_pct": deaths_epoc_pct,
        "avisa_rate": avisa_rate,
        "avisa_rate_formatted": format_spanish_number(avisa_rate, "Tasa"),
        "avisa_rate_pct_change": round(avisa_rate_pct_change, 1),
        "prevalence_total": prevalence_total,
        "prevalence_formatted": format_spanish_number(prevalence_total, "Número"),
        "prevalence_pct_change": round(prevalence_pct_change, 1),
        "prevalence_asma_pct": prev_asma_pct,
        "prevalence_epoc_pct": prev_epoc_pct,
        "pollutant_sev": pollutant_sev,
        "top_pollutant": top_pollutant,
        "top_pollutant_pct_change": round(top_pollutant_pct_change, 1),
        "map_df": map_df,
        "alert_level": alert_level,
        "alert_message": alert_msg,
        "category_counts": {
            "Baja": int(cat_counts.get("Baja", 0)),
            "Moderada": int(cat_counts.get("Moderada", 0)),
            "Alta": int(cat_counts.get("Alta", 0)),
        },
    }


# Tab 2: Asma vs EPOC
@lru_cache(maxsize=None)
def get_tab2_data(
    country: str = ALL_COUNTRIES_LABEL,
    disease: str = DEFAULT_DISEASE,
    measure: str = "Muertes",
    metric: str = "Tasa",
    year: int = 2023,
    sex: str = SEX_BOTH,
) -> dict[str, Any]:
    """Datos de la pestaña Asma vs EPOC."""
    year = int(year) if int(year) in HISTORICAL_YEARS else max(HISTORICAL_YEARS)
    measure = measure if measure in MEASURES else "Muertes"
    metric = metric if metric in METRICS else "Tasa"
    disease = disease if disease in DISEASES else DEFAULT_DISEASE
    sex = sex if sex in SEXES_ALL else SEX_BOTH
    is_global = not is_valid_country(country)
    if is_global:
        country = ALL_COUNTRIES_LABEL

    num_all = _scope(_salud_subset(sex, AGE_ALL, "Número"), country, is_global)
    num_y = num_all[num_all["year"] == year]

    # Desglose por edad (2023)
    age_num = pd.concat(
        [_scope(_salud_subset(sex, age, "Número"), country, is_global) for age in AGE_GROUPS],
        ignore_index=True,
    )
    age_num = age_num[age_num["year"] == AGE_BREAKDOWN_YEAR]

    # KPI 1: participación en muertes
    deaths_y = num_y[num_y["measure_name"] == "Muertes"].groupby("cause_name")["val"].sum()
    epoc_d = float(deaths_y.get("EPOC", 0.0))
    asma_d = float(deaths_y.get("Asma", 0.0))
    epoc_death_share = round((epoc_d / max(epoc_d + asma_d, 1e-9)) * 100.0, 1)
    asma_death_share = round(100.0 - epoc_death_share, 1)

    # KPI 2: participación en prevalencia
    prev_y = num_y[num_y["measure_name"] == "Prevalencia"].groupby("cause_name")["val"].sum()
    asma_p = float(prev_y.get("Asma", 0.0))
    epoc_p = float(prev_y.get("EPOC", 0.0))
    asma_prev_share = round((asma_p / max(asma_p + epoc_p, 1e-9)) * 100.0, 1)
    epoc_prev_share = round(100.0 - asma_prev_share, 1)

    # KPI 3: participación en AVISA
    avisa_y = num_y[num_y["measure_name"] == "AVISA"].groupby("cause_name")["val"].sum()
    avisa_d = float(avisa_y.get(disease, 0.0))
    avisa_share = round(avisa_d / max(float(avisa_y.sum()), 1e-9) * 100.0, 1)

    # KPI 4: grupo sexo × edad más afectado
    target_sexes = [sex] if sex in SEXES else SEXES
    sex_age_num = pd.concat(
        [
            _scope(_salud_subset(s_item, age, "Número"), country, is_global)
            for s_item in target_sexes
            for age in AGE_GROUPS
        ],
        ignore_index=True,
    )
    sex_age_num = sex_age_num[
        (sex_age_num["year"] == AGE_BREAKDOWN_YEAR) & (sex_age_num["measure_name"] == measure)
    ]
    if disease in DISEASES:
        sex_age_num = sex_age_num[sex_age_num["cause_name"] == disease]
    grp_num = sex_age_num.groupby(["sex_name", "age_name"], as_index=False)["val"].sum()
    pop = load_population()
    pop_scope = _scope(pop, country, is_global)
    grp_pop = (
        pop_scope[
            (pop_scope["year"] == AGE_BREAKDOWN_YEAR)
            & (pop_scope["sex_name"].isin(target_sexes))
            & (pop_scope["age_name"].isin(AGE_GROUPS))
        ]
        .groupby(["sex_name", "age_name"], as_index=False)["population"]
        .sum()
    )
    grp = grp_num.merge(grp_pop, on=["sex_name", "age_name"], how="left")
    grp["rate"] = grp["val"] / grp["population"].replace(0, np.nan) * 100_000.0
    grp = grp.dropna(subset=["rate"])
    if grp.empty:
        vuln_label, vuln_rate = "Sin datos", 0.0
    else:
        top_grp = grp.sort_values("rate", ascending=False).iloc[0]
        sex_plural = "Hombres" if top_grp["sex_name"] == "Hombre" else "Mujeres"
        vuln_label = f"{sex_plural} {top_grp['age_name']}"
        vuln_rate = float(top_grp["rate"])

    # Evolución 2014–2023
    if metric == "Número":
        hist_src = num_all[num_all["measure_name"] == measure]
        history_df = hist_src.groupby(["year", "cause_name"], as_index=False)[["val", "lower", "upper"]].sum()
    else:
        std = _scope(_salud_subset(sex, AGE_STD, "Tasa"), country, is_global)
        history_df = _weighted_rate(std[std["measure_name"] == measure], ["year", "cause_name"])
    history_df = history_df.sort_values(["cause_name", "year"]).reset_index(drop=True)

    trend_labels = {}
    for cause in DISEASES:
        sub = history_df[history_df["cause_name"] == cause].sort_values("year")
        if len(sub) >= 2:
            trend_labels[cause] = _trend_label(float(sub["val"].iloc[0]), float(sub["val"].iloc[-1]))

    # % de prevalencia vs % de muertes
    paradox_df = pd.DataFrame(
        [
            {"indicator": "Prevalencia %", "cause_name": "Asma", "pct": asma_prev_share, "val": asma_p},
            {"indicator": "Prevalencia %", "cause_name": "EPOC", "pct": epoc_prev_share, "val": epoc_p},
            {"indicator": "Muertes %", "cause_name": "Asma", "pct": asma_death_share, "val": asma_d},
            {"indicator": "Muertes %", "cause_name": "EPOC", "pct": epoc_death_share, "val": epoc_d},
        ]
    )

    # Brecha por sexo
    if metric == "Número":
        sex_src = pd.concat(
            [_scope(_salud_subset(s_item, AGE_ALL, "Número"), country, is_global) for s_item in SEXES_ALL],
            ignore_index=True,
        )
        sex_src = sex_src[(sex_src["year"] == year) & (sex_src["measure_name"] == measure)]
        sex_gap_df = sex_src.groupby(["cause_name", "sex_name"], as_index=False)[["val", "lower", "upper"]].sum()
    else:
        sex_src = pd.concat(
            [_scope(_salud_subset(s_item, AGE_STD, "Tasa"), country, is_global) for s_item in SEXES_ALL],
            ignore_index=True,
        )
        sex_src = sex_src[(sex_src["year"] == year) & (sex_src["measure_name"] == measure)]
        sex_gap_df = _weighted_rate(sex_src, ["cause_name", "sex_name"])

    # Impacto por edad (2023)
    age_agg = age_num.groupby(["cause_name", "measure_name", "age_name"], as_index=False)["val"].sum()
    totals = age_agg.groupby(["cause_name", "measure_name"])["val"].transform("sum")
    age_agg["pct"] = age_agg["val"] / totals.replace(0, np.nan) * 100.0
    category_order = [
        ("Asma", "Prevalencia", "Asma\nPrevalencia"),
        ("Asma", "AVISA", "Asma\nAVISA"),
        ("Asma", "Muertes", "Asma\nMuertes"),
        ("EPOC", "Prevalencia", "EPOC\nPrevalencia"),
        ("EPOC", "AVISA", "EPOC\nAVISA"),
        ("EPOC", "Muertes", "EPOC\nMuertes"),
    ]
    age_rows = []
    for c_name, m_name, x_lbl in category_order:
        sub = age_agg[(age_agg["cause_name"] == c_name) & (age_agg["measure_name"] == m_name)]
        for ag in AGE_GROUPS:
            row_sub = sub[sub["age_name"] == ag]
            pct_val = float(row_sub["pct"].iloc[0]) if len(row_sub) and pd.notna(row_sub["pct"].iloc[0]) else 0.0
            abs_val = float(row_sub["val"].iloc[0]) if len(row_sub) and pd.notna(row_sub["val"].iloc[0]) else 0.0
            age_rows.append(
                {
                    "bar_label": x_lbl,
                    "cause_name": c_name,
                    "measure_name": m_name,
                    "age_name": ag,
                    "pct": round(pct_val, 1),
                    "val": abs_val,
                }
            )
    age_impact_df = pd.DataFrame(age_rows)

    return {
        "country": country,
        "is_global": is_global,
        "disease": disease,
        "measure": measure,
        "metric": metric,
        "year": year,
        "sex": sex,
        "age_year": AGE_BREAKDOWN_YEAR,
        "kpis": {
            "death_share": asma_death_share if disease == "Asma" else epoc_death_share,
            "prev_share": asma_prev_share if disease == "Asma" else epoc_prev_share,
            "avisa_share": avisa_share,
            "vuln_label": vuln_label,
            "vuln_rate": round(vuln_rate, 1),
        },
        "history_df": history_df,
        "trend_labels": trend_labels,
        "paradox_df": paradox_df,
        "sex_gap_df": sex_gap_df,
        "age_impact_df": age_impact_df,
    }


# Tab 3: Diagnóstico
@lru_cache(maxsize=None)
def _cruzado_subset(age: str, metric: str, sex: str = SEX_BOTH) -> pd.DataFrame:
    """Subconjunto de la tabla cruzada por sexo, edad y métrica."""
    df = load_cruzado()
    mask = (df["sex_name"] == sex) & (df["age_name"] == age) & (df["metric_name"] == metric)
    cols = [
        "location_name",
        "iso3",
        "cause_name",
        "measure_name",
        "year",
        "val",
        "lower",
        "upper",
        "sev_pm25",
        "sev_no2",
        "sev_ozono",
    ]
    sub = df.loc[mask, cols].copy()
    sub["sex_name"] = sex
    for col in ("location_name", "iso3", "cause_name", "measure_name"):
        sub[col] = sub[col].astype(str)
    return sub.rename(columns={"sev_pm25": "PM2.5", "sev_no2": "NO2", "sev_ozono": "Ozono"}).reset_index(
        drop=True
    )


@lru_cache(maxsize=None)
def get_tab3_data(
    country: str = ALL_COUNTRIES_LABEL,
    disease: str = DEFAULT_DISEASE,
    measure: str = "Muertes",
    metric: str = "Tasa",
    year: int = 2023,
    pollutant: str = "PM2.5",
    top_n: str = "Top 10",
    sex: str = SEX_BOTH,
) -> dict[str, Any]:
    """Datos de la pestaña Diagnóstico."""
    year = int(year) if int(year) in HISTORICAL_YEARS else max(HISTORICAL_YEARS)
    disease = disease if disease in DISEASES else DEFAULT_DISEASE
    measure = measure if measure in MEASURES else "Muertes"
    metric = metric if metric in METRICS else "Tasa"
    pollutant = pollutant if pollutant in POLLUTANTS else "PM2.5"
    sex = sex if sex in SEXES_ALL else SEX_BOTH

    is_global_default = not is_valid_country(country)
    focus_country = DEFAULT_FOCUS_COUNTRY if is_global_default else country

    # Tasa usa la serie estandarizada por edad; Número usa todas las edades
    sel_age = AGE_STD if metric == "Tasa" else AGE_ALL
    cruz_sel = _cruzado_subset(sel_age, metric, sex)
    cruz_y = cruz_sel[cruz_sel["year"] == year]

    if disease in DISEASES:
        health_sel = cruz_y[
            (cruz_y["cause_name"] == disease) & (cruz_y["measure_name"] == measure)
        ][["location_name", "val", "lower", "upper"]].copy()
    else:
        health_sel = cruz_y[cruz_y["measure_name"] == measure].groupby(
            "location_name", as_index=False
        )[["val", "lower", "upper"]].sum()
    health_sel = health_sel.rename(
        columns={"val": "health_val", "lower": "health_lower", "upper": "health_upper"}
    )

    # Tasas estandarizadas para comparar países
    cruz_rate_y = _cruzado_subset(AGE_STD, "Tasa", sex)
    cruz_rate_y = cruz_rate_y[cruz_rate_y["year"] == year]
    pol_y = (
        cruz_rate_y.groupby(["location_name", "iso3"], as_index=False)[POLLUTANTS]
        .mean()
    )
    asma_mort = cruz_rate_y[
        (cruz_rate_y["cause_name"] == "Asma") & (cruz_rate_y["measure_name"] == "Muertes")
    ][["location_name", "val"]].rename(columns={"val": "asma_mort"})
    epoc_mort = cruz_rate_y[
        (cruz_rate_y["cause_name"] == "EPOC") & (cruz_rate_y["measure_name"] == "Muertes")
    ][["location_name", "val"]].rename(columns={"val": "epoc_mort"})
    total_mort = (
        cruz_rate_y[cruz_rate_y["measure_name"] == "Muertes"]
        .groupby("location_name", as_index=False)["val"]
        .sum()
        .rename(columns={"val": "total_mort"})
    )
    total_avisa = (
        cruz_rate_y[cruz_rate_y["measure_name"] == "AVISA"]
        .groupby("location_name", as_index=False)["val"]
        .sum()
        .rename(columns={"val": "total_avisa"})
    )

    cross_df = (
        pol_y.merge(health_sel, on="location_name")
        .merge(asma_mort, on="location_name")
        .merge(epoc_mort, on="location_name")
        .merge(total_mort, on="location_name")
        .merge(total_avisa, on="location_name")
    )

    x_vals = cross_df[pollutant].to_numpy(dtype=float)
    y_vals = cross_df["health_val"].to_numpy(dtype=float)
    x_med = float(np.median(x_vals))
    y_med = float(np.median(y_vals))

    def _quadrant(row: pd.Series) -> str:
        hi_x = row[pollutant] >= x_med
        hi_y = row["health_val"] >= y_med
        if hi_x and hi_y:
            return "Alto Riesgo (Crítico)"
        if hi_x and not hi_y:
            return "Alta Exposición (Resilientes)"
        if not hi_x and hi_y:
            return "Baja Exposición / Alta Mortalidad"
        return "Bajo Riesgo"

    cross_df["quadrant"] = cross_df.apply(_quadrant, axis=1)
    cross_df["is_focus"] = cross_df["location_name"] == focus_country

    # Regresión lineal con intervalo de confianza del 95%
    slope, intercept, r_val, p_val, _std_err = stats.linregress(x_vals, y_vals)
    r_val = float(r_val)
    r_sq = float(r_val**2)
    x_grid = np.linspace(float(x_vals.min()) * 0.92, float(x_vals.max()) * 1.04, 60)
    y_hat = intercept + slope * x_grid
    n = len(x_vals)
    residuals = y_vals - (intercept + slope * x_vals)
    s_err = float(np.sqrt(np.sum(residuals**2) / max(n - 2, 1)))
    t_crit = float(stats.t.ppf(0.975, max(n - 2, 1)))
    x_mean = float(np.mean(x_vals))
    ss_x = float(np.sum((x_vals - x_mean) ** 2))
    ci_half = t_crit * s_err * np.sqrt(1.0 / max(n, 1) + ((x_grid - x_mean) ** 2) / max(ss_x, 1e-9))

    ols_df = pd.DataFrame(
        {
            "x": x_grid,
            "y_hat": y_hat,
            "y_upper": y_hat + ci_half,
            "y_lower": np.maximum(0.0, y_hat - ci_half),
        }
    )

    abs_r = abs(r_val)
    if abs_r >= 0.75:
        r_strength = "Muy fuerte"
    elif abs_r >= 0.55:
        r_strength = "Fuerte"
    elif abs_r >= 0.35:
        r_strength = "Moderada"
    else:
        r_strength = "Débil"

    # Matriz de correlación
    row_vars = [
        ("PM2.5", "PM2.5"),
        ("Ozono", "Ozono"),
        ("NO2", "NO2"),
        ("AVISAs", "total_avisa"),
    ]
    col_vars = [
        ("Asma", "asma_mort"),
        ("EPOC", "epoc_mort"),
        ("Muertes", "total_mort"),
        ("AVISAs", "total_avisa"),
    ]
    corr_rows = []
    rho_rows = []
    for r_lbl, r_col in row_vars:
        row_dict: dict[str, Any] = {"row": r_lbl}
        rho_dict: dict[str, Any] = {"row": r_lbl}
        for c_lbl, c_col in col_vars:
            c_r = float(np.corrcoef(cross_df[r_col], cross_df[c_col])[0, 1])
            c_rho = float(stats.spearmanr(cross_df[r_col], cross_df[c_col])[0])
            row_dict[c_lbl] = round(c_r, 2)
            rho_dict[c_lbl] = round(c_rho, 2)
        corr_rows.append(row_dict)
        rho_rows.append(rho_dict)
    corr_matrix_df = pd.DataFrame(corr_rows).set_index("row")
    corr_spearman_df = pd.DataFrame(rho_rows).set_index("row")

    # Contaminante con mayor |r| de Pearson
    pol_stats: dict[str, tuple[float, float]] = {}
    for pol_name in POLLUTANTS:
        rp, _ = stats.pearsonr(cross_df[pol_name], cross_df["health_val"])
        rhos, _ = stats.spearmanr(cross_df[pol_name], cross_df["health_val"])
        pol_stats[pol_name] = (float(rp), float(rhos))
    dominant_pol = max(pol_stats, key=lambda k: abs(pol_stats[k][0]))
    dom_r, dom_rho = pol_stats[dominant_pol]

    disease_label = "EPOC y Asma" if disease == "Todas" else disease

    # Evolución conjunta (base 2014 = 100)
    cruz_focus = cruz_sel[cruz_sel["location_name"] == focus_country]
    pol_hist = (
        cruz_focus.groupby("year", as_index=False)[pollutant]
        .mean()
        .sort_values("year")
        .rename(columns={pollutant: "pollutant_raw"})
    )
    h_sub = cruz_focus[cruz_focus["measure_name"] == measure]
    if disease in DISEASES:
        h_sub = h_sub[h_sub["cause_name"] == disease]
    health_hist = (
        h_sub.groupby("year", as_index=False)[["val", "lower", "upper"]]
        .sum()
        .sort_values("year")
        .rename(columns={"val": "health_raw", "lower": "health_lower", "upper": "health_upper"})
    )
    joint_df = health_hist.merge(pol_hist, on="year").sort_values("year").reset_index(drop=True)
    joint_df["health_idx"] = (
        joint_df["health_raw"] / max(float(joint_df["health_raw"].iloc[0]), 1e-6)
    ) * 100.0
    joint_df["pollutant_idx"] = (
        joint_df["pollutant_raw"] / max(float(joint_df["pollutant_raw"].iloc[0]), 1e-6)
    ) * 100.0

    # Coordenadas paralelas: Top N por mortalidad, incluyendo siempre el país seleccionado
    limit_map = {"Top 5": 5, "Top 10": 10}
    top_n = top_n if top_n in limit_map else "Top 10"
    n_keep = limit_map[top_n]
    ranked = cross_df.sort_values("total_mort", ascending=False).reset_index(drop=True)
    ranked["mort_rank"] = ranked.index + 1
    top_subset = ranked.head(n_keep).copy()
    if focus_country not in set(top_subset["location_name"]):
        focus_row = ranked[ranked["location_name"] == focus_country]
        top_subset = pd.concat([top_subset.iloc[:-1], focus_row], ignore_index=True)
    top_subset["highlight"] = (top_subset["location_name"] == focus_country).astype(int)
    parcoords_df = top_subset.sort_values("highlight", ascending=True).reset_index(drop=True)

    return {
        "country": country,
        "focus_country": focus_country,
        "is_global_default": is_global_default,
        "disease": disease,
        "measure": measure,
        "metric": metric,
        "year": year,
        "sex": sex,
        "pollutant": pollutant,
        "top_n": top_n,
        "scatter_df": cross_df,
        "ols_df": ols_df,
        "x_median": x_med,
        "y_median": y_med,
        "kpis": {
            "pearson_r": round(r_val, 2),
            "spearman_rho": round(float(stats.spearmanr(x_vals, y_vals)[0]), 2),
            "p_value": float(p_val),
            "r_strength": r_strength,
            "r_squared": round(r_sq, 2),
            "r_squared_pct": int(round(r_sq * 100)),
            "dominant_pollutant": POLLUTANT_META[dominant_pol]["short_label"],
            "dominant_pollutant_key": dominant_pol,
            "dominant_desc": (
                f"Mayor asociación lineal con {disease_label} "
                f"(r = {dom_r:+.2f}, ρ = {dom_rho:+.2f})"
            ),
            "disease_label": disease_label,
        },
        "joint_df": joint_df,
        "parcoords_df": parcoords_df,
        "corr_matrix_df": corr_matrix_df,
        "corr_spearman_df": corr_spearman_df,
    }


# Tab 4: Proyecciones
@lru_cache(maxsize=1)
def _panel_elasticities() -> dict[tuple[str, str], dict[str, float]]:
    """Elasticidades contaminación-salud (regresión log-log con efectos fijos por país y dummy COVID)."""
    cruz = _cruzado_subset(AGE_STD, "Tasa").copy()
    cruz["cov"] = ((cruz["year"] == 2020) | (cruz["year"] == 2021)).astype(float)

    # Relación entre PM2.5 y NO2 dentro de cada país
    l_pm = np.log(cruz["PM2.5"].clip(lower=1e-6))
    l_no2 = np.log(cruz["NO2"].clip(lower=1e-6))
    dm_pm_all = l_pm - l_pm.groupby(cruz["location_name"]).transform("mean")
    dm_no2_all = l_no2 - l_no2.groupby(cruz["location_name"]).transform("mean")
    co_no2 = float(np.clip(np.dot(dm_pm_all, dm_no2_all) / max(float(np.dot(dm_pm_all, dm_pm_all)), 1e-9), 0.15, 0.75))

    median_pm25_2023 = float(cruz[cruz["year"] == 2023]["PM2.5"].median())

    def _estimate_for(df_slice: pd.DataFrame) -> dict[str, float]:
        s = df_slice.copy()
        for col in ("val", "PM2.5", "NO2"):
            s[f"l_{col}"] = np.log(s[col].clip(lower=1e-6))
            s[f"dm_{col}"] = s[f"l_{col}"] - s.groupby("location_name")[f"l_{col}"].transform("mean")
        s["dm_cov"] = s["cov"] - s.groupby("location_name")["cov"].transform("mean")

        reg_multi = LinearRegression(fit_intercept=False).fit(
            s[["dm_PM2.5", "dm_NO2", "dm_cov"]].to_numpy(),
            s["dm_val"].to_numpy(),
        )
        reg_univ = LinearRegression(fit_intercept=False).fit(
            s[["dm_PM2.5", "dm_cov"]].to_numpy(),
            s["dm_val"].to_numpy(),
        )
        # Coeficientes mínimos positivos
        beta_pm25 = max(float(reg_multi.coef_[0]), 0.025)
        beta_no2 = max(float(reg_multi.coef_[1]), 0.025)
        univ_pm25 = max(float(reg_univ.coef_[0]), beta_pm25 + beta_no2 * co_no2)
        return {
            "beta_pm25": beta_pm25,
            "beta_no2": beta_no2,
            "co_no2": co_no2,
            "univ_pm25": univ_pm25,
            "median_pm25_2023": median_pm25_2023,
        }

    out: dict[tuple[str, str], dict[str, float]] = {}
    for meas in MEASURES:
        sub_m = cruz[cruz["measure_name"] == meas]
        for cause in DISEASES:
            out[(cause, meas)] = _estimate_for(sub_m[sub_m["cause_name"] == cause])
        comb = (
            sub_m.groupby(["location_name", "year", "cov"], as_index=False)
            .agg(val=("val", "sum"), **{"PM2.5": ("PM2.5", "mean"), "NO2": ("NO2", "mean")})
        )
        out[("Todas", meas)] = _estimate_for(comb)
    return out


def _fit_log_covid_trend(years: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Tendencia log-lineal con dummy COVID (2020–2021) y validación 2022–2023."""
    x = years - 2014.0
    is_cov = ((years == 2020) | (years == 2021)).astype(float)
    log_y = np.log(np.maximum(values, 1e-6))

    X_full = np.column_stack([x, is_cov])
    reg_full = LinearRegression().fit(X_full, log_y)
    slope = float(reg_full.coef_[0])
    resid = log_y - reg_full.predict(X_full)
    s_err = max(float(np.sqrt(np.sum(resid**2) / max(len(years) - 3, 1))), 0.015)

    # Validación: entrena con 2014–2021 y evalúa en 2022–2023
    train_mask = years <= 2021
    test_mask = years >= 2022
    if train_mask.sum() >= 5 and test_mask.sum() >= 1:
        reg_bt = LinearRegression().fit(X_full[train_mask], log_y[train_mask])
        X_test = np.column_stack([x[test_mask], np.zeros(int(test_mask.sum()))])
        pred_bt = np.exp(reg_bt.predict(X_test))
        actual_bt = values[test_mask]
        mape = float(np.mean(np.abs(actual_bt - pred_bt) / np.maximum(actual_bt, 1e-6)) * 100.0)
    else:
        pred_in = np.exp(reg_full.predict(X_full))
        mape = float(np.mean(np.abs(values - pred_in) / np.maximum(values, 1e-6)) * 100.0)

    return {
        "slope": slope,
        "s_err": s_err,
        "x_mean": float(np.mean(x)),
        "ss_x": max(float(np.sum((x - np.mean(x)) ** 2)), 1.0),
        "n": float(len(years)),
        "mape": round(mape, 1),
    }


def _series_for_scope(
    cruz_sub: pd.DataFrame,
    country: str,
    is_global: bool,
    disease: str,
    measure: str,
    metric: str,
    sex: str = SEX_BOTH,
) -> pd.DataFrame:
    """Serie anual 2014–2023 de un país o del total global."""
    sub = _scope(cruz_sub, country, is_global)
    sub = sub[sub["measure_name"] == measure]
    if disease in DISEASES:
        sub = sub[sub["cause_name"] == disease]
    else:
        sub = sub.groupby(["location_name", "year"], as_index=False)[["val", "lower", "upper"]].sum()
        sub["sex_name"] = sex

    if not is_global or metric == "Número":
        return sub.groupby("year", as_index=False)[["val", "lower", "upper"]].sum().sort_values("year")

    if "sex_name" not in sub.columns:
        sub = sub.copy()
        sub["sex_name"] = sex
    return _weighted_rate(sub, ["year"]).sort_values("year")


@lru_cache(maxsize=128)
def _tab4_alert_table(
    disease: str, measure: str, metric: str, horizon: int, sex: str = SEX_BOTH
) -> pd.DataFrame:
    """Top 10 países con mayor crecimiento proyectado."""
    sel_age = AGE_STD if metric == "Tasa" else AGE_ALL
    cruz_sub = _cruzado_subset(sel_age, metric, sex)
    all_countries_src = cruz_sub[cruz_sub["measure_name"] == measure]
    if disease in DISEASES:
        all_countries_src = all_countries_src[all_countries_src["cause_name"] == disease]
    else:
        all_countries_src = all_countries_src.groupby(["location_name", "year"], as_index=False)["val"].sum()

    total_horizon_steps = horizon - 2023
    alert_rows = []
    for loc, grp in all_countries_src.groupby("location_name"):
        grp = grp.sort_values("year")
        g_yrs = grp["year"].to_numpy(dtype=float)
        g_vals = grp["val"].to_numpy(dtype=float)
        loc_fit = _fit_log_covid_trend(g_yrs, g_vals)
        v23 = float(g_vals[-1])
        proj_end = v23 * float(np.exp(loc_fit["slope"] * total_horizon_steps))
        pct_inc = ((proj_end - v23) / max(v23, 1e-6)) * 100.0
        alert_rows.append(
            {
                "location_name": loc,
                "val_2023": v23,
                "proj_end": proj_end,
                "pct_growth": round(pct_inc, 1),
            }
        )
    return (
        pd.DataFrame(alert_rows)
        .sort_values("pct_growth", ascending=False)
        .head(10)
        .sort_values("pct_growth", ascending=True)
        .reset_index(drop=True)
    )


@lru_cache(maxsize=None)
def get_tab4_forecast(
    country: str = ALL_COUNTRIES_LABEL,
    disease: str = DEFAULT_DISEASE,
    measure: str = "Muertes",
    metric: str = "Tasa",
    pm25_delta_pct: int = -15,
    horizon: int = 2028,
    sex: str = SEX_BOTH,
) -> dict[str, Any]:
    """Proyección al 2028/2030 y escenario simulado de PM2.5."""
    disease = disease if disease in DISEASES else DEFAULT_DISEASE
    measure = measure if measure in MEASURES else "Muertes"
    metric = metric if metric in METRICS else "Tasa"
    sex = sex if sex in SEXES_ALL else SEX_BOTH
    horizon = 2030 if int(horizon) >= 2030 else 2028
    pm25_delta_pct = int(pm25_delta_pct)

    is_global = not is_valid_country(country)
    if is_global:
        country = ALL_COUNTRIES_LABEL
        focus_country = "Global (204 países)"
    else:
        focus_country = country

    sel_age = AGE_STD if metric == "Tasa" else AGE_ALL
    cruz_sub = _cruzado_subset(sel_age, metric, sex)
    hist_df = _series_for_scope(cruz_sub, country, is_global, disease, measure, metric, sex=sex)

    yrs = hist_df["year"].to_numpy(dtype=float)
    vals = hist_df["val"].to_numpy(dtype=float)
    fit = _fit_log_covid_trend(yrs, vals)
    val_2023 = float(hist_df.loc[hist_df["year"] == 2023, "val"].iloc[0])

    # Elasticidad ajustada al nivel de PM2.5 del país o región
    elast = _panel_elasticities()[(disease, measure)]
    cruz_23 = cruz_sub[cruz_sub["year"] == 2023]
    if is_global:
        scope_pm25_23 = float(cruz_23.groupby("location_name")["PM2.5"].mean().median())
    else:
        scope_pm25_23 = float(cruz_23[cruz_23["location_name"] == focus_country]["PM2.5"].mean())
    exposure_scale = float(np.clip(scope_pm25_23 / max(elast["median_pm25_2023"], 1e-6), 0.65, 1.50))

    # Efecto del cambio porcentual de PM2.5
    pm_ratio = max(1.0 + pm25_delta_pct / 100.0, 0.20)
    total_eff_scale = max(elast["univ_pm25"] * exposure_scale, elast["beta_pm25"] + elast["beta_no2"] * elast["co_no2"])
    sim_total_log_delta = float(total_eff_scale * np.log(pm_ratio))
    crit_total_log_delta = float(total_eff_scale * np.log(1.15))

    forecast_years = list(range(2024, horizon + 1))
    total_horizon_steps = horizon - 2023
    t_crit = float(stats.t.ppf(0.975, max(int(fit["n"]) - 3, 1)))

    series_rows = []
    for _, row in hist_df.iterrows():
        yr = int(row["year"])
        v = float(row["val"])
        series_rows.append(
            {
                "year": yr,
                "hist": v,
                "hist_lo": round(float(row["lower"]), 2),
                "hist_hi": round(float(row["upper"]), 2),
                "base": v if yr == 2023 else np.nan,
                "base_lo": v if yr == 2023 else np.nan,
                "base_hi": v if yr == 2023 else np.nan,
                "critical": v if yr == 2023 else np.nan,
                "crit_lo": v if yr == 2023 else np.nan,
                "crit_hi": v if yr == 2023 else np.nan,
                "simulated": v if yr == 2023 else np.nan,
                "sim_lo": v if yr == 2023 else np.nan,
                "sim_hi": v if yr == 2023 else np.nan,
            }
        )

    for step_idx, yr in enumerate(forecast_years, start=1):
        frac = step_idx / total_horizon_steps
        base_v = val_2023 * float(np.exp(fit["slope"] * step_idx))
        crit_v = base_v * float(np.exp(crit_total_log_delta * frac))
        sim_v = base_v * float(np.exp(sim_total_log_delta * frac))

        x_step = (yr - 2014.0) - fit["x_mean"]
        se_pred = fit["s_err"] * float(np.sqrt(1.0 + 1.0 / fit["n"] + (x_step**2) / fit["ss_x"]))
        ci_mult = float(np.exp(t_crit * se_pred))

        series_rows.append(
            {
                "year": yr,
                "hist": np.nan,
                "hist_lo": np.nan,
                "hist_hi": np.nan,
                "base": round(base_v, 2),
                "base_lo": round(base_v / ci_mult, 2),
                "base_hi": round(base_v * ci_mult, 2),
                "critical": round(crit_v, 2),
                "crit_lo": round(crit_v / ci_mult, 2),
                "crit_hi": round(crit_v * ci_mult, 2),
                "simulated": round(sim_v, 2),
                "sim_lo": round(sim_v / ci_mult, 2),
                "sim_hi": round(sim_v * ci_mult, 2),
            }
        )

    series_df = pd.DataFrame(series_rows)
    base_end = float(series_df.loc[series_df["year"] == horizon, "base"].iloc[0])
    sim_end = float(series_df.loc[series_df["year"] == horizon, "simulated"].iloc[0])
    crit_end = float(series_df.loc[series_df["year"] == horizon, "critical"].iloc[0])
    impact_gap_pct = ((sim_end - base_end) / max(base_end, 1e-6)) * 100.0

    # Cascada: diferencia entre la proyección base y el escenario simulado
    pm25_component = sim_end - base_end
    waterfall_df = pd.DataFrame(
        [
            {"label": f"Proyección {horizon}<br>Base", "value": round(base_end, 2), "measure": "absolute"},
            {
                "label": f"Ajuste de PM2.5<br>({f'{pm25_delta_pct:+d}' if pm25_delta_pct else '0'}%)",
                "value": round(pm25_component, 2),
                "measure": "relative",
            },
            {"label": "Escenario<br>Simulado", "value": round(sim_end, 2), "measure": "total"},
        ]
    )

    # Top 10 países en alerta
    top10_alert_df = _tab4_alert_table(disease, measure, metric, horizon, sex).copy()
    top10_alert_df["is_focus"] = top10_alert_df["location_name"] == focus_country

    # Eventos evitados o adicionales según la población proyectada
    pop = load_population()
    pop_all = pop[(pop["sex_name"] == sex) & (pop["age_name"] == AGE_ALL)]
    pop_scope = _scope(pop_all, country, is_global).groupby("year", as_index=False)["population"].sum().sort_values("year")
    p14 = float(pop_scope["population"].iloc[0])
    p23 = float(pop_scope["population"].iloc[-1])
    pop_cagr = ((p23 / max(p14, 1.0)) ** (1.0 / 9.0)) - 1.0
    pop_horizon = p23 * ((1.0 + pop_cagr) ** total_horizon_steps)

    if metric == "Tasa":
        events_delta = ((sim_end - base_end) / 100_000.0) * pop_horizon
        unit_label = "por 100k"
    else:
        events_delta = sim_end - base_end
        unit_label = measure.lower()

    return {
        "country": country,
        "focus_country": focus_country,
        "is_global_default": is_global,
        "disease": disease,
        "measure": measure,
        "metric": metric,
        "sex": sex,
        "pm25_delta_pct": pm25_delta_pct,
        "horizon": horizon,
        "kpis": {
            "base_end": round(base_end, 1),
            "sim_end": round(sim_end, 1),
            "crit_end": round(crit_end, 1),
            "base_end_formatted": (
                f"{base_end:,.1f} por 100k".replace(",", " ")
                if metric == "Tasa"
                else format_spanish_number(base_end, "Número")
            ),
            "sim_end_formatted": (
                f"{sim_end:,.1f} por 100k".replace(",", " ")
                if metric == "Tasa"
                else format_spanish_number(sim_end, "Número")
            ),
            "mape": fit["mape"],
            "impact_gap_pct": round(impact_gap_pct, 1),
            "events_delta": int(round(events_delta)),
            "unit_label": unit_label,
        },
        "series_df": series_df,
        "top10_alert_df": top10_alert_df,
        "waterfall_df": waterfall_df,
    }
