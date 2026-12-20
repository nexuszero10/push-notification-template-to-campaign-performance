import html
import textwrap
from pathlib import Path

import joblib
import numpy as np
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Push Notification Analytics | BYOND by BSI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT_DIR / "artifacts"

COLOR_PRIMARY = "#00A0A0"
COLOR_ACCENT = "#F0B43C"
COLOR_DARK = "#006E6E"
COLOR_NEG = "#E05A47"
COLOR_GREY = "#A7BDBD"

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600&display=swap');

    :root {
        --primary: #00A0A0; --accent: #F0B43C; --dark: #006E6E; --neg: #E05A47;
        --primary-soft: #E8F7F7; --accent-soft: #FEF7E8; --neg-soft: #FDF0ED;
        --ink: #172B2B; --body: #33494A; --muted: #6B8282; --line: #E3EDED; --bg: #F5F9F9;
        --font-head: 'Plus Jakarta Sans', sans-serif; --font-body: 'Inter', sans-serif;
        --shadow: 0 1px 2px rgba(16, 60, 60, .04), 0 4px 14px rgba(16, 60, 60, .05);
    }

    html, body, .stApp, .stApp p, .stApp li, .stApp label, .stMarkdown, .stCaption,
    .stApp input, .stApp textarea, [data-baseweb="select"] {
        font-family: var(--font-body) !important;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp button, [data-baseweb="tab"],
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
        font-family: var(--font-head) !important;
    }

    .stApp { background-color: var(--bg); color: var(--body); }
    [data-testid="stHeader"] { background-color: var(--bg); }
    .block-container { max-width: 1140px; padding-top: 1.5rem; padding-bottom: 3rem; }
    [data-testid="stVerticalBlock"] { gap: 0.9rem; }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 { color: var(--ink); letter-spacing: -0.015em; }
    .stApp h2 { font-size: 1.55rem; font-weight: 800; margin: .4rem 0 .1rem 0; }
    .stApp h3 { font-size: 1.12rem; font-weight: 700; margin-top: 1.6rem; display: flex; align-items: center; gap: 10px; }
    .stApp h3::before { content: ""; width: 4px; height: 18px; border-radius: 4px; background: linear-gradient(var(--primary), var(--accent)); }
    p, li, label { color: var(--body); font-size: 14.5px; line-height: 1.7; overflow-wrap: anywhere; }
    .stCaption, [data-testid="stCaptionContainer"] p { color: var(--muted) !important; font-size: 12.5px !important; }

    .hero { position: relative; overflow: hidden; background: linear-gradient(125deg, #00A0A0 0%, #00807F 60%, #006E6E 100%);
            border-radius: 16px; padding: 26px 30px; margin-bottom: 16px; box-shadow: var(--shadow); }
    .hero::after { content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px; border-radius: 50%;
                   background: radial-gradient(circle, rgba(240,180,60,.35), rgba(240,180,60,0) 70%); }
    .hero-tag { display: inline-block; background: rgba(240,180,60,.18); color: var(--accent); font-family: var(--font-head);
                font-size: 11px; font-weight: 700; letter-spacing: 1.6px; padding: 4px 10px; border-radius: 999px; margin-bottom: 10px; }
    .hero h1 { color: #FFF !important; font-size: 28px; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 6px 0; padding: 0; }
    .hero p { color: rgba(255,255,255,.9); font-size: 14px; margin: 0; max-width: 760px; line-height: 1.65; }

    [role="tablist"] { gap: 6px; border: none; background: transparent; }
    [role="tablist"]::after, [role="tablist"]::before { display: none !important; }
    [role="tab"] { height: auto; padding: 9px 18px; border-radius: 10px; background: transparent; }
    [role="tab"]::after, [role="tab"]::before { display: none !important; }
    [role="tab"] p { margin: 0; font-family: var(--font-head) !important; font-size: 14.5px; font-weight: 600; color: var(--muted); }
    [role="tab"]:hover { background: var(--primary-soft); }
    [role="tab"][aria-selected="true"] { background: var(--primary); box-shadow: 0 4px 12px rgba(0,160,160,.25); }
    [role="tab"][aria-selected="true"] p { color: #FFF; }
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
    [role="tab"] > div:not([data-testid="stMarkdownContainer"]) { display: none !important; }

    [role="tabpanel"] [role="tablist"] { width: 100%; justify-content: center; flex-wrap: wrap; gap: 4px; margin: 14px 0 10px 0;
                                         background: #FFF; border: 1px solid var(--line); border-radius: 12px; padding: 5px; }
    [role="tabpanel"] [role="tab"] { padding: 6px 14px; border-radius: 8px; background: transparent; box-shadow: none; }
    [role="tabpanel"] [role="tab"] p { font-size: 13px; font-weight: 600; }
    [role="tabpanel"] [role="tab"][aria-selected="true"] { background: var(--accent) !important; box-shadow: none; }
    [role="tabpanel"] [role="tab"][aria-selected="true"] p { color: #3B2A00 !important; }

    .card { background: #FFF; border: 1px solid var(--line); border-radius: 14px; padding: 0; margin: 0 0 12px 0; width: 100%;
            overflow: hidden; box-shadow: var(--shadow); overflow-wrap: anywhere; }
    .card-head { display: flex; align-items: center; gap: 9px; padding: 12px 18px; border-bottom: 1px solid var(--line); }
    .card-icon { flex: none; width: 28px; height: 28px; border-radius: 8px; display: grid; place-items: center;
                 background: var(--primary-soft); color: var(--primary); font-family: var(--font-head); font-size: 13px; font-weight: 800; }
    .card-bar { flex: none; width: 4px; height: 16px; border-radius: 4px; background: var(--primary); }
    .card.accent .card-bar { background: var(--accent); }
    .card.neg .card-bar { background: var(--neg); }
    .card-title { font-family: var(--font-head); font-size: 14.5px; font-weight: 700; color: var(--ink); letter-spacing: -0.005em; line-height: 1.35; margin: 0; }
    .card-body { padding: 13px 18px 15px 18px; }
    .card-body p, .card-body li { font-size: 14px; line-height: 1.68; margin: 0; color: var(--body); }
    .card-body ul { margin: 0; padding: 0; list-style: none; }
    .card-body ul li { position: relative; padding-left: 16px; margin-bottom: 6px; }
    .card-body ul li::before { content: ""; position: absolute; left: 0; top: .68em; width: 6px; height: 6px; border-radius: 50%; background: var(--primary); }
    .card-body ol { margin: 0; padding: 0; list-style: none; counter-reset: step; }
    .card-body ol li { counter-increment: step; position: relative; padding-left: 34px; margin-bottom: 9px; min-height: 22px; }
    .card-body ol li::before { content: counter(step); position: absolute; left: 0; top: 1px; width: 22px; height: 22px; border-radius: 50%;
                               background: var(--primary-soft); color: var(--dark); font-family: var(--font-head); font-size: 11.5px; font-weight: 700;
                               display: grid; place-items: center; }
    .card-body li:last-child { margin-bottom: 0; }

    .card.primary .card-head { background: var(--primary-soft); border-bottom-color: #D3EEEE; }
    .card.primary .card-icon { background: var(--primary); color: #FFF; }
    .card.accent .card-head { background: var(--accent-soft); border-bottom-color: #F8E8C4; }
    .card.accent .card-icon { background: var(--accent); color: #3B2A00; }
    .card.accent .card-body ul li::before { background: var(--accent); }
    .card.neg .card-head { background: var(--neg-soft); border-bottom-color: #F7DAD3; }
    .card.neg .card-icon { background: var(--neg); color: #FFF; }
    .card.neg .card-body ul li::before { background: var(--neg); }

    .stage { display: grid; grid-template-columns: 2fr 3fr; gap: 12px; margin-bottom: 4px; }
    .stage .left { display: flex; flex-direction: column; gap: 12px; }
    .stage .card { margin: 0; }
    .stage .left .card:last-child { flex: 1; }
    @media (max-width: 900px) { .stage { grid-template-columns: 1fr; } }

    .kpi { background: #FFF; border: 1px solid var(--line); border-radius: 14px; padding: 14px 18px; width: 100%; box-shadow: var(--shadow);
           position: relative; overflow: hidden; }
    .kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--primary); }
    .kpi.accent::before { background: var(--accent); }
    .kpi-label { font-family: var(--font-head); font-size: 11px; font-weight: 700; letter-spacing: .9px; text-transform: uppercase; color: var(--muted); }
    .kpi-value { font-family: var(--font-head); font-size: 24px; font-weight: 800; color: var(--ink); letter-spacing: -0.02em; line-height: 1.25;
                 margin: 4px 0 3px 0; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
    .kpi-desc { font-size: 12.5px; color: var(--muted); line-height: 1.5; overflow-wrap: anywhere; }

    .lbl { font-family: var(--font-head); font-size: 13px; font-weight: 700; color: var(--dark); letter-spacing: .2px; margin: 14px 0 4px 0;
           display: flex; align-items: center; gap: 8px; }
    .lbl::after { content: ""; flex: 1; height: 1px; background: var(--line); }
    .chip { display: inline-block; background: var(--primary-soft); color: var(--dark); font-family: var(--font-head); font-size: 12px; font-weight: 600;
            padding: 4px 12px; border-radius: 999px; margin: 2px 5px 4px 0; }
    .chip.accent { background: var(--accent-soft); color: #7A5600; }
    .chip.neg { background: #FCE6E1; color: #9A2F1C; }

    .note { color: var(--muted); font-size: 14px; margin: 0 0 6px 0; line-height: 1.65; }
    .callout { background: var(--accent-soft); border: 1px solid #F5E3BC; border-left: 4px solid var(--accent); border-radius: 12px; padding: 12px 16px;
               font-size: 13.8px; line-height: 1.68; color: #4A3A10; margin: 8px 0; width: 100%; overflow-wrap: anywhere; }
    .callout b { color: #3B2A00; font-weight: 600; }
    .result { background: #FFF; border: 1px solid var(--line); border-left: 4px solid var(--primary); border-radius: 14px; padding: 14px 20px;
              margin-bottom: 12px; box-shadow: var(--shadow); }
    .result.accent { border-left-color: var(--accent); }
    .result .kpi-value { font-size: 30px; }

    .tbl-wrap { width: 100%; overflow-x: auto; background: #FFF; border: 1px solid var(--line); border-radius: 14px; margin: 4px 0 12px 0; box-shadow: var(--shadow); }
    table.tbl { font-family: var(--font-body); border-collapse: collapse; font-size: 13.5px; width: 100%; font-variant-numeric: tabular-nums; }
    .tbl th { background: #F2F8F8; color: var(--dark); text-align: left; font-family: var(--font-head); font-size: 12px; font-weight: 700;
              letter-spacing: .5px; text-transform: uppercase; padding: 10px 14px; border-bottom: 1px solid var(--line); white-space: nowrap; }
    .tbl td { padding: 9px 14px; border-top: 1px solid #EEF4F4; vertical-align: top; line-height: 1.55; color: var(--body); }
    .tbl tbody tr:hover td { background: #FAFDFD; }

    [data-testid="stMetric"] { background: #FFF; border: 1px solid var(--line); border-top: 3px solid var(--accent); border-radius: 14px;
                               padding: 12px 16px; box-shadow: var(--shadow); }
    [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-family: var(--font-head) !important; font-size: 12px !important;
                                      font-weight: 600 !important; letter-spacing: .3px; }
    [data-testid="stMetricValue"] { color: var(--ink); font-weight: 800; font-size: 1.45rem; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
    .stPlotlyChart { background: #FFF; border: 1px solid var(--line); border-radius: 14px; padding: 10px; box-shadow: var(--shadow); }
    [data-testid="stExpander"] { background: #FFF; border: 1px solid var(--line); border-radius: 14px; box-shadow: var(--shadow); }
    [data-testid="stExpander"] summary p { font-family: var(--font-head) !important; font-weight: 600; color: var(--dark); }
    [data-testid="stForm"] { background: #FFF; border: 1px solid var(--line); border-radius: 14px; padding: 18px; box-shadow: var(--shadow); }
    .stButton > button, [data-testid="stFormSubmitButton"] > button {
        background-color: var(--primary); color: #FFF; border: none; border-radius: 10px; font-weight: 700; padding: 8px 28px; }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover { background-color: var(--dark); color: #FFF; border: none; }

    .footer { text-align: center; color: var(--muted); font-size: 12.5px; padding: 20px 0 4px 0; margin-top: 28px; border-top: 1px solid var(--line); }
    .footer b { font-family: var(--font-head); color: var(--primary); font-weight: 700; }
</style>
""", unsafe_allow_html=True)


def fmt_num(x, decimals=0):
    text = f"{x:,.{decimals}f}"
    return text.replace(",", "§").replace(".", ",").replace("§", ".")


def bullets(items, ordered=False):
    tag = "ol" if ordered else "ul"
    return f"<{tag}>" + "".join(f"<li>{x}</li>" for x in items) + f"</{tag}>"


def chips(items, tone=""):
    return "".join(f'<span class="chip {tone}">{x}</span>' for x in items)


def section_label(text):
    st.markdown(f'<div class="lbl">{text}</div>', unsafe_allow_html=True)


def card_html(title, body, tone="", height=0, icon=None):
    style = f' style="min-height:{height}px;"' if height else ""
    mark = f'<span class="card-icon">{icon}</span>' if icon else '<span class="card-bar"></span>'
    return (f'<div class="card {tone}"{style}><div class="card-head">{mark}'
            f'<div class="card-title">{title}</div></div><div class="card-body">{body}</div></div>')


def card(title, body, tone="", height=0, icon=None):
    st.markdown(card_html(title, body, tone, height, icon), unsafe_allow_html=True)


def kpi_card(title, value, desc="", tone="", height=0):
    style = f' style="min-height:{height}px;"' if height else ""
    st.markdown(f'<div class="kpi {tone}"{style}><div class="kpi-label">{title}</div><div class="kpi-value">{value}</div>'
                f'<div class="kpi-desc">{desc}</div></div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def stage_box(goal, steps, outputs):
    st.markdown(
        '<div class="stage"><div class="left">'
        + card_html("Tujuan", f"<p>{goal}</p>", "primary")
        + card_html("Output", bullets(outputs), "accent")
        + '</div>' + card_html("Tahapan", bullets(steps, True)) + '</div>', unsafe_allow_html=True)


def fmt_cell(v):
    if isinstance(v, (float, np.floating)):
        if abs(v) >= 1000:
            return fmt_num(float(v), 0)
        return np.format_float_positional(float(v), precision=6, trim="-").replace(".", ",")
    if isinstance(v, (int, np.integer)):
        return fmt_num(int(v)) if abs(v) >= 10000 else str(v)
    return str(v)


def table(df, html_cols=()):
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if c in html_cols:
                cells.append(f"<td>{v}</td>")
            else:
                cells.append("<td>" + html.escape(fmt_cell(v)).replace("$", "&#36;") + "</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
                unsafe_allow_html=True)


def wrap_text(text, width=24):
    return "<br>".join(textwrap.wrap(str(text), width, break_long_words=False)) or str(text)


def style_fig(fig, height=320):
    has_title = bool(fig.layout.title.text)
    has_legend = len(fig.data) > 1 and any(getattr(t, "name", None) for t in fig.data)
    fig.update_layout(
        height=height, margin=dict(l=12, r=28, t=50 if has_title else 16, b=90 if has_legend else 44),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=",.",
        font=dict(family="Poppins, sans-serif", color="#1F3535", size=12),
        title_font=dict(size=14, color=COLOR_DARK), title_x=0, title_xanchor="left",
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title_text=""),
    )
    fig.update_xaxes(automargin=True, gridcolor="#EAF2F2", zeroline=False)
    fig.update_yaxes(automargin=True, gridcolor="#EAF2F2", zeroline=False)
    return fig


def show_chart(fig, height=320):
    st.plotly_chart(style_fig(fig, height), config={"displayModeBar": False})


def hbar(df, x, y, color=COLOR_PRIMARY, height=300, title=None, fmt=None, label_width=24):
    d = df.copy()
    d[y] = d[y].map(lambda s: wrap_text(s, label_width))
    d = d.sort_values(x)
    fig = px.bar(d, x=x, y=y, orientation="h", text=x, title=title, color_discrete_sequence=[color])
    fig.update_traces(textposition="outside", cliponaxis=False, **({"texttemplate": fmt} if fmt else {}))
    fig.update_xaxes(range=[0, float(d[x].max()) * 1.28], title=None)
    fig.update_yaxes(title=None)
    show_chart(fig, height)


@st.cache_resource
def load_vectorizers():
    return {
        "bow": (joblib.load(ARTIFACT_DIR / "bow_vectorizer.joblib"), joblib.load(ARTIFACT_DIR / "svd_bow.joblib")),
        "tfidf": (joblib.load(ARTIFACT_DIR / "tfidf_vectorizer.joblib"), joblib.load(ARTIFACT_DIR / "svd_tfidf.joblib")),
    }


def top_terms(terms, loading, sign, n):
    order = np.argsort(loading * sign)[::-1]
    unigrams, bigrams = [], []
    for i in order:
        if loading[i] * sign <= 0:
            break
        (bigrams if " " in terms[i] else unigrams).append(terms[i])
        if len(unigrams) >= n and len(bigrams) >= n:
            break
    return unigrams[:n], bigrams[:n]


def component_terms(name, n=4):
    try:
        kind = "bow" if name.startswith("svd_bow_") else "tfidf"
        index = int(name.rsplit("_", 1)[1]) - 1
        vectorizer, svd = load_vectorizers()[kind]
        terms = np.array(vectorizer.get_feature_names_out())
        loading = svd.components_[index]
        pos_uni, pos_bi = top_terms(terms, loading, 1, n)
        neg_uni, neg_bi = top_terms(terms, loading, -1, n)
        return {"pos_uni": pos_uni, "pos_bi": pos_bi, "neg_uni": neg_uni, "neg_bi": neg_bi}
    except Exception:
        return None


def term_html(name, n=4):
    terms = component_terms(name, n)
    if terms is None:
        return "Komponen SVD (term tampil bila artifacts tersedia)"

    def line(title, items):
        return f"<b>{title}</b> " + (html.escape(", ".join(items)) if items else "-")

    return "<br>".join([line("Unigram (+):", terms["pos_uni"]), line("Bigram (+):", terms["pos_bi"]),
                        line("Unigram (−):", terms["neg_uni"]), line("Bigram (−):", terms["neg_bi"])])


def run_page(file_name):
    with open(ROOT_DIR / file_name, encoding="utf-8") as file:
        exec(file.read(), globals())


st.markdown("""
<div class="hero">
    <div class="hero-tag">DASHBOARD PENELITIAN · BYOND BY BSI</div>
    <h1>Push Notification Analytics for Campaign Performance</h1>
    <p>Karakteristik teks push notification dan keterkaitannya dengan performa konversi campaign dengan pendekatan machine learning.</p>
</div>
""", unsafe_allow_html=True)

tab_overview, tab_workflow, tab_prediction = st.tabs(["Overview", "Research Workflow", "Prediction & Explainability"])

with tab_overview:
    run_page("overview.py")

with tab_workflow:
    run_page("research_workflow.py")

with tab_prediction:
    run_page("prediction_xai.py")

st.markdown('<div class="footer"><b>Campaign Analysis BYOND by BSI</b> · 2026</div>', unsafe_allow_html=True)