"""Reusable Streamlit CSS theme, layout helpers, and Plotly palette."""

from __future__ import annotations

import html
from typing import Optional

import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "accent": "#0EA5E9",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "purple": "#7C3AED",
    "slate_900": "#0F172A",
    "slate_700": "#334155",
    "slate_500": "#64748B",
    "slate_200": "#E2E8F0",
    "slate_100": "#F1F5F9",
    "slate_50": "#F8FAFC",
}

METHOD_COLORS = {
    "Vector RAG (Dense)": "#3B82F6",
    "BM25 (Sparse)": "#F59E0B",
    "Hybrid RAG (RRF)": "#8B5CF6",
    "Hybrid RAG + Reranker": "#059669",
}


def inject_theme() -> None:
    """Inject modern, crisp CSS styling for the research dashboard."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }

        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }

        .brand-box {
            padding: 0.5rem 0.25rem 0.75rem 0.25rem;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 0.75rem;
        }
        .brand-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
            margin: 0;
        }
        .brand-sub {
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 0.15rem;
        }

        .page-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
            color: #FFFFFF;
            border-radius: 14px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        }
        .page-hero h1 {
            color: #FFFFFF !important;
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.02em;
        }
        .page-hero p {
            color: #DBEAFE;
            font-size: 0.92rem;
            margin: 0;
            line-height: 1.45;
        }

        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.25rem;
        }

        .surface-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }

        .citation-pill {
            display: inline-block;
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }

        .badge {
            display: inline-block;
            padding: 0.14rem 0.55rem;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 600;
            margin-right: 0.3rem;
        }
        .badge-dense { background: #DBEAFE; color: #1E40AF; }
        .badge-bm25 { background: #FEF3C7; color: #92400E; }
        .badge-hybrid { background: #EDE9FE; color: #5B21B6; }
        .badge-rerank { background: #D1FAE5; color: #065F46; }
        .badge-neutral { background: #F1F5F9; color: #475569; }
        .badge-danger { background: #FEE2E2; color: #991B1B; }

        .pipeline-step {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2563EB;
            border-radius: 10px;
            padding: 0.7rem 0.75rem;
            text-align: center;
            height: 100%;
        }
        .pipeline-step .step-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #0F172A;
        }
        .pipeline-step .step-sub {
            font-size: 0.70rem;
            color: #64748B;
            margin-top: 0.2rem;
        }

        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 6px;
        }
        .status-ok { background: #10B981; }
        .status-warn { background: #F59E0B; }

        div.stButton > button[kind="primary"] {
            border-radius: 8px;
            font-weight: 600;
        }
        div.stButton > button {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-hero">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: Optional[str] = None,
) -> None:
    border_style = f"border-top: 3px solid {accent};" if accent else ""
    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="{border_style}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=24, r=24, t=42, b=32),
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    return fig
