"""Paleta de colores y estilo común de los gráficos."""

from __future__ import annotations

import plotly.graph_objects as go


PALETTE = {
    "bg_canvas": "#DCE2DF",
    "card_bg": "#FFFFFF",
    "teal": "#2A7B76",
    "teal_slate": "#3B6E6C",
    "teal_light": "#6AA9A4",
    "amber": "#E8A838",
    "amber_deep": "#D99B26",
    "coral": "#E05A5A",
    "coral_deep": "#D9534F",
    "lavender": "#7B8CDE",
    "ocean": "#465458",
    "land_muted": "#617074",
    "text_primary": "#17201E",
    "text_secondary": "#566661",
    "text_muted": "#7C8B86",
    "grid": "#EDF2F0",
    "cat_low": "#3EB552",
    "cat_mod": "#D4B429",
    "cat_high": "#D9383A",
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

GRAPH_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"],
}

GRAPH_CONFIG_MINIMAL = {
    "displayModeBar": False,
    "responsive": True,
}


def apply_clean_layout(
    fig: go.Figure,
    height: int | None = None,
    margin: dict | None = None,
    show_legend: bool = True,
    legend_orientation: str = "h",
) -> go.Figure:
    """Aplica el estilo común a una figura de Plotly."""
    layout_kwargs: dict = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT_FAMILY, "color": PALETTE["text_primary"], "size": 12},
        "hoverlabel": {
            "bgcolor": "#1A2421",
            "bordercolor": "#1A2421",
            "font": {"family": FONT_FAMILY, "size": 12, "color": "#FFFFFF"},
        },
        "margin": margin or {"l": 46, "r": 18, "t": 18, "b": 38},
        "showlegend": show_legend,
    }
    if height is not None:
        layout_kwargs["height"] = height
    if show_legend and legend_orientation == "h":
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11.5, "color": PALETTE["text_secondary"]},
            "title": {"text": ""},
        }
    fig.update_layout(**layout_kwargs)
    return fig
