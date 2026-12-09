# Calidad del Aire y Salud Respiratoria

Dashboard interactivo sobre la evolución de las enfermedades respiratorias crónicas (**asma** y **EPOC**) y su relación con la contaminación del aire (**PM2.5**, **NO2** y **ozono**) en 204 países, con datos del IHME Global Burden of Disease 2014–2023.

El dashboard tiene cuatro pestañas:

- **General:** indicadores principales y mapa mundial por nivel de riesgo.
- **Asma vs EPOC:** evolución histórica y comparación por sexo y edad.
- **Diagnóstico:** correlación entre contaminantes y salud.
- **Proyecciones:** proyección al 2028/2030 y simulador del efecto de cambios en PM2.5.

Los datos filtrados de cada pestaña se pueden exportar a Excel.

## Estructura

```text
app.py              # Punto de entrada del dashboard
src/                # Carga de datos, exportación y pestañas
assets/             # Estilos e imágenes
data/               # Datos originales, intermedios y procesados
notebooks/          # Preparación de datos y análisis exploratorio
eda/figures/        # Figuras del análisis exploratorio
docs/               # Manual de usuario e informe técnico
```

## Cómo correrlo

Requiere Python 3.10 o superior.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Luego abrir http://127.0.0.1:8050 en el navegador.

Los datos procesados ya están incluidos en `data/processed/`. Para regenerarlos, ejecutar los notebooks de `notebooks/` en orden.
