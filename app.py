"""
app.py
------
Streamlit tabanlı Ses Analizi ve Cinsiyet Sınıflandırma Arayüzü
Grup 16 – 2025-2026 Bahar Dönemi Dönemiçi Projesi
"""

import os
import tempfile
import io

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from audio_analysis import extract_features, get_autocorr_array, compute_fft
from classifier    import classify, evaluate, calibrate_thresholds, DEFAULT_THRESHOLDS, LABEL_MAP
from data_loader   import load_single_group, load_all_metadata, check_files, dataset_summary


# ══════════════════════════════════════════════
# SAYFA AYARLARI
# ══════════════════════════════════════════════
st.set_page_config(
    page_title  = "F0 Analiz · Grup 16",
    page_icon   = "〰️",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ══════════════════════════════════════════════
# TEMA — WAVEform × Akademik Lab
# ══════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500&display=swap');

/* ─── Değişkenler ─── */
:root {
    --bg-base:     #03060F;
    --bg-panel:    #070D1C;
    --bg-card:     #0B1326;
    --border:      rgba(0, 180, 255, 0.10);
    --border-hi:   rgba(0, 210, 255, 0.30);
    --accent:      #00C8FF;
    --accent2:     #0066FF;
    --accent3:     #00FFB0;
    --warn:        #FF4F8B;
    --text-hi:     #F0F6FF;
    --text-mid:    #7B9CBF;
    --text-lo:     #2E4A6A;
    --mono:        'Space Mono', monospace;
    --sans:        'Space Grotesk', sans-serif;
    --body:        'Inter', sans-serif;
    --r:           10px;
}

/* ─── Genel zemin ─── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background-color: var(--bg-base) !important;
    font-family: var(--body) !important;
}

/* Subtle scanline texture */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background-image: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0,180,255,0.012) 2px,
        rgba(0,180,255,0.012) 4px
    );
}

[data-testid="stHeader"] { background: transparent !important; }

[data-testid="stMainBlockContainer"],
section[data-testid="stSidebar"],
[data-testid="stMain"] { position: relative; z-index: 2; }

/* ─── Sidebar ─── */
[data-testid="stSidebar"] {
    background: var(--bg-panel) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebarContent"] { padding: 1.6rem 1.2rem !important; }

/* ─── Genel yazı ─── */
p, li, label { color: var(--text-mid) !important; font-family: var(--body) !important; }
h1,h2,h3,h4  { color: var(--text-hi)  !important; font-family: var(--sans) !important; font-weight: 600 !important; }
code { font-family: var(--mono) !important; color: var(--accent) !important; font-size: 0.85em !important; }

/* ─── Tab bar ─── */
[data-testid="stTabs"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    padding-bottom: 0 !important;
}
[data-testid="stTabs"] button {
    font-family: var(--sans) !important;
    font-weight: 500 !important;
    font-size: 0.875rem !important;
    color: var(--text-lo) !important;
    letter-spacing: 0.04em !important;
    padding: 10px 20px !important;
    border-radius: 0 !important;
    transition: all 0.2s !important;
}
[data-testid="stTabs"] button:hover { color: var(--text-mid) !important; }
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
    font-weight: 600 !important;
}

/* ─── Metrik kartları ─── */
[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-top: 2px solid var(--accent2) !important;
    border-radius: var(--r) !important;
    padding: 18px 20px 14px !important;
    transition: border-color 0.2s !important;
}
[data-testid="stMetric"]:hover { border-color: var(--border-hi) !important; }
[data-testid="stMetricLabel"] {
    font-family: var(--mono) !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: var(--text-lo) !important;
}
[data-testid="stMetricValue"] {
    font-family: var(--mono) !important;
    font-size: 1.55rem !important;
    color: var(--text-hi) !important;
}
[data-testid="stMetricDelta"] { color: var(--accent3) !important; font-family: var(--mono) !important; }

/* ─── Buton ─── */
[data-testid="stButton"] > button {
    background: transparent !important;
    color: var(--accent) !important;
    font-family: var(--sans) !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: var(--r) !important;
    padding: 11px 28px !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    transition: all 0.2s !important;
}
[data-testid="stButton"] > button:hover {
    background: rgba(0, 200, 255, 0.08) !important;
    border-color: var(--accent) !important;
    box-shadow: 0 0 20px rgba(0, 200, 255, 0.15) !important;
}

/* ─── Download butonu ─── */
[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    color: var(--accent3) !important;
    border: 1px solid rgba(0, 255, 176, 0.25) !important;
    font-family: var(--sans) !important;
    font-weight: 600 !important;
    border-radius: var(--r) !important;
    padding: 10px 24px !important;
    transition: all 0.2s !important;
}
[data-testid="stDownloadButton"] > button:hover {
    border-color: var(--accent3) !important;
    box-shadow: 0 0 16px rgba(0, 255, 176, 0.12) !important;
}

/* ─── File uploader ─── */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 1px dashed rgba(0, 180, 255, 0.20) !important;
    border-radius: var(--r) !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploader"]:hover { border-color: var(--border-hi) !important; }

/* ─── Slider ─── */
[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, var(--accent2), var(--accent)) !important;
}
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {
    font-family: var(--mono) !important;
    font-size: 0.68rem !important;
    color: var(--text-lo) !important;
}

/* ─── Expander ─── */
[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
}

/* ─── DataFrame ─── */
[data-testid="stDataFrame"] {
    border-radius: var(--r) !important;
    border: 1px solid var(--border) !important;
    overflow: hidden !important;
}

/* ─── Alert ─── */
[data-testid="stAlert"] {
    background: var(--bg-card) !important;
    border-radius: var(--r) !important;
}

/* ─── Progress ─── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, var(--accent2), var(--accent)) !important;
}

/* ─── HR ─── */
hr { border-color: var(--border) !important; }

/* ─── Scrollbar ─── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(0,180,255,0.2); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0,200,255,0.4); }

/* ─── Keyframes ─── */
@keyframes waveSlide {
    from { transform: translateX(0); }
    to   { transform: translateX(-50%); }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.3; }
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════


# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════
def sidebar_label(txt):
    st.markdown(f"""
    <div style="
        font-family: 'Space Mono', monospace;
        font-size: 0.62rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: #1E3A5A;
        margin: 18px 0 6px 0;
    ">{txt}</div>
    """, unsafe_allow_html=True)

def sidebar_card(content_html):
    st.markdown(f"""
    <div style="
        background: #070D1C;
        border: 1px solid rgba(0,180,255,0.10);
        border-left: 3px solid rgba(0,180,255,0.25);
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 16px;
        font-family: 'Inter', sans-serif;
        font-size: 0.82rem;
        line-height: 1.9;
    ">{content_html}</div>
    """, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style="margin-bottom: 4px;">
        <div style="
            font-family: 'Space Mono', monospace;
            font-size: 0.62rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: #1E3A5A;
            margin-bottom: 10px;
        ">// config</div>
        <div style="
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.1rem;
            font-weight: 600;
            color: #F0F6FF;
            letter-spacing: -0.01em;
        ">Sınıflandırıcı Eşikleri</div>
    </div>
    """, unsafe_allow_html=True)

    sidebar_card("""
        <div style="
            font-family:'Space Mono',monospace; font-size:0.65rem;
            letter-spacing:0.1em; text-transform:uppercase;
            color:#00C8FF; margin-bottom:10px;
        ">Karar Fonksiyonu — F₀(Hz)</div>
        <table style="width:100%; border-collapse:collapse;">
            <tr>
                <td style="padding:4px 0;">
                    <span style="
                        display:inline-block; width:8px; height:8px;
                        border-radius:2px; background:#4A80FF;
                        margin-right:8px; vertical-align:middle;
                    "></span>
                    <span style="color:#4A80FF; font-family:'Space Grotesk',sans-serif; font-weight:600;">Erkek</span>
                </td>
                <td style="color:#2E4A6A; font-family:'Space Mono',monospace; font-size:0.75rem; text-align:right;">
                    F₀ &lt; T₁
                </td>
            </tr>
            <tr>
                <td style="padding:4px 0;">
                    <span style="
                        display:inline-block; width:8px; height:8px;
                        border-radius:2px; background:#FF4F8B;
                        margin-right:8px; vertical-align:middle;
                    "></span>
                    <span style="color:#FF4F8B; font-family:'Space Grotesk',sans-serif; font-weight:600;">Kadın</span>
                </td>
                <td style="color:#2E4A6A; font-family:'Space Mono',monospace; font-size:0.75rem; text-align:right;">
                    T₁ ≤ F₀ &lt; T₂
                </td>
            </tr>
            <tr>
                <td style="padding:4px 0;">
                    <span style="
                        display:inline-block; width:8px; height:8px;
                        border-radius:2px; background:#00FFB0;
                        margin-right:8px; vertical-align:middle;
                    "></span>
                    <span style="color:#00FFB0; font-family:'Space Grotesk',sans-serif; font-weight:600;">Çocuk</span>
                </td>
                <td style="color:#2E4A6A; font-family:'Space Mono',monospace; font-size:0.75rem; text-align:right;">
                    F₀ ≥ T₂
                </td>
            </tr>
        </table>
    """)

    sidebar_label("T₁ — Erkek / Kadın Eşiği")
    erkek_max = st.slider(
        "Hz cinsinden",
        min_value=100, max_value=220,
        value=DEFAULT_THRESHOLDS["erkek_max"],
        step=5, label_visibility="collapsed",
    )
    st.markdown(f"""
    <div style="
        font-family:'Space Mono',monospace; font-size:0.75rem;
        color:#4A80FF; text-align:right; margin-top:-8px; margin-bottom:4px;
    ">T₁ = {erkek_max} Hz</div>
    """, unsafe_allow_html=True)

    sidebar_label("T₂ — Kadın / Çocuk Eşiği")
    kadin_max = st.slider(
        "Hz cinsinden",
        min_value=200, max_value=400,
        value=DEFAULT_THRESHOLDS["kadin_max"],
        step=5, label_visibility="collapsed",
    )
    st.markdown(f"""
    <div style="
        font-family:'Space Mono',monospace; font-size:0.75rem;
        color:#FF4F8B; text-align:right; margin-top:-8px;
    ">T₂ = {kadin_max} Hz</div>
    """, unsafe_allow_html=True)

    thresholds = {"erkek_max": erkek_max, "kadin_max": kadin_max}

    st.markdown("""
    <div style="
        height:1px;
        background: linear-gradient(90deg, transparent, rgba(0,180,255,0.15), transparent);
        margin: 22px 0;
    "></div>
    """, unsafe_allow_html=True)

    sidebar_card("""
        <div style="
            font-family:'Space Mono',monospace; font-size:0.62rem;
            letter-spacing:0.1em; text-transform:uppercase;
            color:#1E3A5A; margin-bottom:10px;
        ">Tipik Referans Aralıkları</div>
        <div style="display:flex; justify-content:space-between; color:#2E4A6A;
                    font-family:'Space Mono',monospace; font-size:0.72rem; padding:3px 0;">
            <span style="color:#4A80FF;">Erkek</span>
            <span>85 – 155 Hz</span>
        </div>
        <div style="display:flex; justify-content:space-between; color:#2E4A6A;
                    font-family:'Space Mono',monospace; font-size:0.72rem; padding:3px 0;">
            <span style="color:#FF4F8B;">Kadın</span>
            <span>165 – 255 Hz</span>
        </div>
        <div style="display:flex; justify-content:space-between; color:#2E4A6A;
                    font-family:'Space Mono',monospace; font-size:0.72rem; padding:3px 0;">
            <span style="color:#00FFB0;">Çocuk</span>
            <span>250 – 400 Hz</span>
        </div>
    """)


# ══════════════════════════════════════════════
# SEKMELER
# ══════════════════════════════════════════════
tab1, tab2 = st.tabs(["  〰  TEKLİ SES TESTİ  ", "  ▦  DATASET ANALİZİ  "])


# ──────────────────────────────────────────────
# SEKME 1 – TEKLİ SES TESTİ
# ──────────────────────────────────────────────
def section_title(label, desc=""):
    desc_html = f'<div style="color:#2E4A6A; font-size:0.8rem; margin-top:4px; font-family:Inter,sans-serif;">{desc}</div>' if desc else ""
    st.markdown(f"""
    <div style="margin: 28px 0 18px 0;">
        <div style="
            font-family:'Space Mono',monospace;
            font-size:0.62rem;
            letter-spacing:0.16em;
            text-transform:uppercase;
            color:#00C8FF;
            margin-bottom:6px;
        ">── {label}</div>
        {desc_html}
    </div>
    """, unsafe_allow_html=True)

def divider():
    st.markdown("""
    <div style="height:1px;
        background:linear-gradient(90deg,rgba(0,180,255,0.15),transparent);
        margin:24px 0 20px 0;">
    </div>
    """, unsafe_allow_html=True)

# Grafik renk paleti
COLORS = {
    "bg":      "#03060F",
    "panel":   "#070D1C",
    "grid":    "#0D1A2E",
    "tick":    "#1E3050",
    "label":   "#2E4A6A",
    "cyan":    "#00C8FF",
    "blue":    "#4A80FF",
    "pink":    "#FF4F8B",
    "green":   "#00FFB0",
    "orange":  "#FF9B3E",
    "text":    "#7B9CBF",
}

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(COLORS["panel"])
    ax.tick_params(colors=COLORS["tick"], labelsize=7.5, length=3)
    ax.tick_params(axis='x', colors=COLORS["tick"])
    ax.tick_params(axis='y', colors=COLORS["tick"])
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["grid"])
        spine.set_linewidth(0.8)
    ax.grid(True, color=COLORS["grid"], linewidth=0.6, linestyle="--", alpha=0.7)
    if title:
        ax.set_title(title, color=COLORS["text"], fontsize=8.5, pad=8,
                     fontweight="500", fontfamily="sans-serif")
    if xlabel:
        ax.set_xlabel(xlabel, color=COLORS["label"], fontsize=7.5, fontfamily="sans-serif")
    if ylabel:
        ax.set_ylabel(ylabel, color=COLORS["label"], fontsize=7.5, fontfamily="sans-serif")

with tab1:
    section_title("Tek Dosya Analizi",
                  "Bir .wav dosyası yükleyin — Otokorelasyon ile F₀ hesaplanır, kural tabanlı sınıflandırma yapılır.")

    uploaded = st.file_uploader(
        "WAV dosyası seçin",
        type=["wav"],
        help="Analiz edilecek .wav ses dosyasını sürükleyin veya seçin.",
        label_visibility="collapsed",
    )

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        with st.spinner("Sinyal işleniyor..."):
            try:
                feats = extract_features(tmp_path)
            except Exception as e:
                st.error(f"Analiz hatası: {e}")
                os.unlink(tmp_path)
                st.stop()
        os.unlink(tmp_path)

        mean_f0 = feats["mean_f0"]
        pred_code, pred_name = classify(mean_f0, thresholds)

        color_map = {"E": "#4A80FF", "K": "#FF4F8B", "C": "#00FFB0", "?": "#2E4A6A"}
        icon_map  = {"E": "♂", "K": "♀", "C": "◉", "?": "?"}
        color     = color_map.get(pred_code, "#2E4A6A")
        icon      = icon_map.get(pred_code, "?")
        border_top_color = color

        # ── Sonuç kartı ──
        st.markdown(f"""
        <div style="
            background: #070D1C;
            border: 1px solid rgba(255,255,255,0.05);
            border-top: 3px solid {border_top_color};
            border-radius: 10px;
            padding: 28px 32px;
            margin: 20px 0 28px 0;
            display: flex; align-items: center; gap: 28px;
            position: relative; overflow: hidden;
        ">
            <!-- arka plan renk bloğu -->
            <div style="
                position:absolute; top:0; right:0;
                width:40%; height:100%;
                background: linear-gradient(90deg, transparent, {color}06);
                pointer-events:none;
            "></div>

            <!-- İkon kutusu -->
            <div style="
                flex-shrink:0;
                width:70px; height:70px;
                border: 1px solid {color}30;
                border-radius: 10px;
                display:flex; align-items:center; justify-content:center;
                font-size: 2.2rem; color: {color};
                background: {color}0A;
            ">{icon}</div>

            <!-- Metin -->
            <div>
                <div style="
                    font-family:'Space Mono',monospace;
                    font-size:0.62rem; letter-spacing:0.16em;
                    text-transform:uppercase; color:#1E3A5A;
                    margin-bottom:6px;
                ">// sınıflandırma sonucu</div>
                <div style="
                    font-family:'Space Grotesk',sans-serif;
                    font-size:2.2rem; font-weight:700;
                    color:{color}; letter-spacing:-0.02em;
                    line-height:1; margin-bottom:10px;
                ">{pred_name}</div>
                <div style="
                    display:flex; gap:20px; flex-wrap:wrap;
                ">
                    <div style="
                        background:{color}10; border:1px solid {color}25;
                        border-radius:6px; padding:5px 14px;
                        font-family:'Space Mono',monospace;
                        font-size:0.78rem; color:{color};
                    ">F₀ = {mean_f0:.1f} Hz</div>
                    <div style="
                        background:rgba(0,180,255,0.06); border:1px solid rgba(0,180,255,0.15);
                        border-radius:6px; padding:5px 14px;
                        font-family:'Space Mono',monospace;
                        font-size:0.78rem; color:#2E4A6A;
                    ">Eşik T₁={erkek_max}Hz · T₂={kadin_max}Hz</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Metrikler ──
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ort. F₀",      f"{feats['mean_f0']:.1f} Hz")
        c2.metric("F₀ Std Dev",   f"{feats['std_f0']:.1f} Hz")
        c3.metric("Ort. ZCR",     f"{feats['mean_zcr']:.4f}")
        c4.metric("Voiced Oran",  f"%{feats['voiced_ratio']*100:.1f}")

        divider()
        section_title("Sinyal Görselleştirme")

        frame  = feats["sample_frame"]
        sr     = feats["sr"]
        col_l, col_r = st.columns(2)

        # Sol: Otokorelasyon + FFT
        with col_l:
            st.markdown("""
            <div style="
                font-family:'Space Mono',monospace; font-size:0.65rem;
                letter-spacing:0.1em; text-transform:uppercase;
                color:#2E4A6A; margin-bottom:10px;
            ">[ Otokorelasyon R(τ) &amp; FFT |X(f)| ]</div>
            """, unsafe_allow_html=True)

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 5.2))
            fig.patch.set_facecolor(COLORS["bg"])
            style_ax(ax1, "Otokorelasyon  R(τ)", "Gecikme τ (örnek)", "R(τ)")
            style_ax(ax2, "FFT Büyüklük Spektrumu  |X(f)|", "Frekans (Hz)", "|X(f)|")

            autocorr = get_autocorr_array(frame)
            half     = len(autocorr) // 2
            lags     = np.arange(half)
            ax1.plot(lags, autocorr[:half], color=COLORS["cyan"], linewidth=1.3, alpha=0.9)
            ax1.fill_between(lags, autocorr[:half], alpha=0.07, color=COLORS["cyan"])

            freqs, spectrum = compute_fft(frame, sr)
            mask = freqs < 900
            ax2.plot(freqs[mask], spectrum[mask], color=COLORS["pink"], linewidth=1.3, alpha=0.9)
            ax2.fill_between(freqs[mask], spectrum[mask], alpha=0.06, color=COLORS["pink"])
            if mean_f0 > 0:
                ax2.axvline(mean_f0, color=COLORS["green"], linestyle="--",
                            linewidth=1.6, label=f"F₀ = {mean_f0:.0f} Hz")
                ax2.legend(fontsize=7.5, facecolor=COLORS["panel"],
                           labelcolor=COLORS["text"], edgecolor=COLORS["grid"],
                           framealpha=0.9)

            fig.tight_layout(pad=1.8)
            st.pyplot(fig)
            plt.close(fig)

        # Sağ: Enerji + ZCR
        with col_r:
            st.markdown("""
            <div style="
                font-family:'Space Mono',monospace; font-size:0.65rem;
                letter-spacing:0.1em; text-transform:uppercase;
                color:#2E4A6A; margin-bottom:10px;
            ">[ Kısa Süreli Enerji &amp; ZCR Zaman Serisi ]</div>
            """, unsafe_allow_html=True)

            fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(6, 5.2))
            fig2.patch.set_facecolor(COLORS["bg"])
            style_ax(ax3, "Kısa Süreli Enerji (STE)", "Zaman (s)", "Enerji")
            style_ax(ax4, "Sıfır Geçiş Oranı (ZCR)", "Zaman (s)", "ZCR")

            energy_arr  = feats["energy_arr"]
            zcr_arr     = feats["zcr_arr"]
            voiced_mask = feats["voiced_mask"]
            hop         = feats["hop_length"]
            times       = np.arange(len(energy_arr)) * hop / sr

            ax3.plot(times, energy_arr, color=COLORS["blue"], linewidth=1.3, alpha=0.9)
            ax3.fill_between(times, energy_arr,
                             where=voiced_mask[:len(times)],
                             alpha=0.20, color=COLORS["green"], label="Voiced")
            ax3.fill_between(times, energy_arr, alpha=0.05, color=COLORS["blue"])
            ax3.legend(fontsize=7.5, facecolor=COLORS["panel"],
                       labelcolor=COLORS["text"], edgecolor=COLORS["grid"], framealpha=0.9)

            ax4.plot(times, zcr_arr[:len(times)], color=COLORS["orange"], linewidth=1.3, alpha=0.9)
            ax4.fill_between(times, zcr_arr[:len(times)], alpha=0.06, color=COLORS["orange"])
            ax4.axhline(0.15, color=COLORS["pink"], linestyle="--",
                        linewidth=1.2, label="Eşik = 0.15")
            ax4.legend(fontsize=7.5, facecolor=COLORS["panel"],
                       labelcolor=COLORS["text"], edgecolor=COLORS["grid"], framealpha=0.9)

            fig2.tight_layout(pad=1.8)
            st.pyplot(fig2)
            plt.close(fig2)

        # F0 Histogram
        if len(feats["f0_values"]) > 0:
            section_title("F₀ Dağılım Histogramı", "Sesli (Voiced) pencereler üzerinden hesaplanan F₀ değerleri.")
            fig3, ax5 = plt.subplots(figsize=(10, 3))
            fig3.patch.set_facecolor(COLORS["bg"])
            style_ax(ax5, "", "F₀ (Hz)", "Pencere Sayısı")

            n, bins, patches = ax5.hist(feats["f0_values"], bins=35,
                                         color=COLORS["blue"], edgecolor=COLORS["bg"],
                                         alpha=0.7, linewidth=0.4)
            # Renk kademesi
            for patch, left in zip(patches, bins[:-1]):
                if left < erkek_max:
                    patch.set_facecolor(COLORS["blue"])
                elif left < kadin_max:
                    patch.set_facecolor(COLORS["pink"])
                else:
                    patch.set_facecolor(COLORS["green"])

            ax5.axvline(mean_f0,    color="white",         linewidth=1.8, linestyle="--",
                        label=f"Ort. F₀ = {mean_f0:.0f} Hz")
            ax5.axvline(erkek_max,  color=COLORS["blue"],  linewidth=1.2, linestyle=":",
                        alpha=0.7, label=f"T₁ = {erkek_max} Hz")
            ax5.axvline(kadin_max,  color=COLORS["pink"],  linewidth=1.2, linestyle="-.",
                        alpha=0.7, label=f"T₂ = {kadin_max} Hz")
            ax5.legend(fontsize=8, facecolor=COLORS["panel"], labelcolor=COLORS["text"],
                       edgecolor=COLORS["grid"], framealpha=0.9)
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)


# ──────────────────────────────────────────────
# SEKME 2 – DATASET ANALİZİ
# ──────────────────────────────────────────────
with tab2:
    section_title("Toplu Dataset Analizi",
                  "Metadata Excel ve ses dosyalarını yükleyin — Confusion Matrix, başarı raporu ve istatistik.")

    # Klasör yapısı
    st.markdown("""
    <div style="
        background:#070D1C;
        border:1px solid rgba(0,180,255,0.10);
        border-left:3px solid rgba(0,180,255,0.20);
        border-radius:8px;
        padding:16px 20px;
        margin-bottom:22px;
    ">
        <div style="
            font-family:'Space Mono',monospace; font-size:0.62rem;
            letter-spacing:0.14em; text-transform:uppercase;
            color:#00C8FF; margin-bottom:10px;
        ">// Beklenen Dizin Yapısı</div>
        <pre style="
            font-family:'Space Mono',monospace; font-size:0.75rem;
            color:#2E4A6A; margin:0; line-height:1.8;
        ">Dataset/
  Grup_16/
    Grup_16_MetaVeri.xlsx
    G05_D01_C_09_Notr_C1.wav
    ...</pre>
    </div>
    """, unsafe_allow_html=True)

    col_up1, col_up2 = st.columns(2)
    with col_up1:
        excel_upload = st.file_uploader(
            "Metadata Excel (.xlsx)",
            type=["xlsx"], key="excel_upload",
        )
    with col_up2:
        wav_uploads = st.file_uploader(
            "Ses Dosyaları (.wav) — Çoklu",
            type=["wav"], accept_multiple_files=True, key="wav_upload",
        )

    if excel_upload and wav_uploads:
        with st.spinner("Dosyalar yükleniyor..."):
            tmp_dir    = tempfile.mkdtemp()
            excel_path = os.path.join(tmp_dir, excel_upload.name)
            with open(excel_path, "wb") as f:
                f.write(excel_upload.read())
            for wf in wav_uploads:
                wp = os.path.join(tmp_dir, wf.name)
                with open(wp, "wb") as f:
                    f.write(wf.read())

        df_meta = load_single_group(excel_path, wav_dir=tmp_dir)
        n_ok, missing = check_files(df_meta)
        st.success(f"✅  {n_ok} / {len(df_meta)} ses dosyası eşleşti.")
        if missing:
            with st.expander(f"⚠️  {len(missing)} eksik dosya"):
                st.write(missing)

        if st.button("▶  ANALİZİ BAŞLAT"):
            results  = []
            progress = st.progress(0)
            status   = st.empty()
            valid    = df_meta[df_meta["wav_path"].apply(os.path.exists)]

            for i, (_, row) in enumerate(valid.iterrows()):
                status.text(f"[{i+1}/{len(valid)}] {row['Dosya_Adi']}")
                try:
                    feats = extract_features(row["wav_path"])
                    pred_code, pred_name = classify(feats["mean_f0"], thresholds)
                    results.append({
                        "Dosya_Adi"   : row["Dosya_Adi"],
                        "Cinsiyet"    : row["Cinsiyet"],
                        "Yas"         : row["Yas"],
                        "Duygu"       : row.get("Duygu", "—"),
                        "mean_f0"     : round(feats["mean_f0"], 1),
                        "std_f0"      : round(feats["std_f0"],  1),
                        "mean_zcr"    : round(feats["mean_zcr"], 4),
                        "voiced_ratio": round(feats["voiced_ratio"], 3),
                        "Tahmin"      : pred_code,
                        "Dogru_mu"    : "✅" if pred_code == row["Cinsiyet"] else "❌",
                    })
                except Exception as e:
                    results.append({
                        "Dosya_Adi": row["Dosya_Adi"], "Cinsiyet": row["Cinsiyet"],
                        "Tahmin": "?", "Dogru_mu": "⚠️", "mean_f0": 0, "Hata": str(e),
                    })
                progress.progress((i+1) / len(valid))

            status.empty(); progress.empty()
            st.session_state["results_df"] = pd.DataFrame(results)

        if "results_df" in st.session_state:
            res_df = st.session_state["results_df"]
            cal_thresh, _ = calibrate_thresholds(res_df)

            with st.expander("💡  Otomatik Eşik Kalibrasyonu"):
                st.write(f"Önerilen T₁ (Erkek/Kadın): **{cal_thresh['erkek_max']} Hz**")
                st.write(f"Önerilen T₂ (Kadın/Çocuk): **{cal_thresh['kadin_max']} Hz**")
                st.caption("Sidebar sliderlarını güncelleyebilirsiniz.")

            accuracy, preds, conf = evaluate(res_df, thresholds)

            # ── Başarı metrikleri ──
            divider()
            section_title("Sınıflandırma Başarısı")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Genel Doğruluk", f"%{accuracy*100:.1f}")
            for cw, label in zip([m2, m3, m4], ["E", "K", "C"]):
                sub = res_df[res_df["Cinsiyet"] == label]
                if len(sub) > 0:
                    cw.metric(
                        f"{LABEL_MAP[label]} Doğruluk",
                        f"%{(sub['Tahmin']==sub['Cinsiyet']).mean()*100:.1f}",
                        delta=f"{len(sub)} kayıt",
                    )

            # ── Confusion Matrix (görsel) ──
            divider()
            section_title("Karışıklık Matrisi")

            labels = ["E", "K", "C"]
            label_names = ["Erkek", "Kadın", "Çocuk"]
            conf_data = [[conf.get(t, {}).get(p, 0) for p in labels] for t in labels]

            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            fig_cm.patch.set_facecolor(COLORS["bg"])
            ax_cm.set_facecolor(COLORS["panel"])
            for spine in ax_cm.spines.values():
                spine.set_edgecolor(COLORS["grid"])

            mat = np.array(conf_data, dtype=float)
            cax = ax_cm.imshow(mat, cmap="Blues", aspect="auto", vmin=0)
            ax_cm.set_xticks(range(3)); ax_cm.set_yticks(range(3))
            ax_cm.set_xticklabels([f"Tahmin\n{n}" for n in label_names],
                                   color=COLORS["text"], fontsize=8)
            ax_cm.set_yticklabels([f"Gerçek\n{n}" for n in label_names],
                                   color=COLORS["text"], fontsize=8)
            ax_cm.tick_params(colors=COLORS["tick"], length=0)
            for i in range(3):
                for j in range(3):
                    val = int(mat[i, j])
                    clr = "white" if mat[i,j] > mat.max()/2 else COLORS["text"]
                    ax_cm.text(j, i, str(val), ha="center", va="center",
                               color=clr, fontsize=13, fontweight="600",
                               fontfamily="monospace")
            ax_cm.set_title("Confusion Matrix", color=COLORS["text"], fontsize=9,
                            pad=10, fontfamily="sans-serif")
            cb = fig_cm.colorbar(cax, ax=ax_cm, pad=0.02)
            cb.ax.tick_params(colors=COLORS["tick"], labelsize=7)
            fig_cm.tight_layout()

            col_cm, col_stat = st.columns([1, 1.6])
            with col_cm:
                st.pyplot(fig_cm)
                plt.close(fig_cm)

            # ── İstatistik tablosu (confusion yanına) ──
            with col_stat:
                section_title("İstatistiksel Özet Tablo")
                stat_rows = []
                for label, name in LABEL_MAP.items():
                    sub = res_df[res_df["Cinsiyet"] == label]
                    if len(sub) > 0:
                        acc = (sub["Tahmin"] == sub["Cinsiyet"]).mean()
                        stat_rows.append({
                            "Sınıf"        : name,
                            "Örnek"        : len(sub),
                            "Ort. F₀ (Hz)" : round(sub["mean_f0"].mean(), 1),
                            "Std. Sapma"   : round(sub["mean_f0"].std(), 1),
                            "Başarı"       : f"%{acc*100:.0f}",
                        })
                st.dataframe(pd.DataFrame(stat_rows),
                             use_container_width=True, hide_index=True)

            # ── F0 Kutu grafiği ──
            divider()
            section_title("F₀ Sınıf Dağılımı — Box Plot")

            color_box = {"E": COLORS["blue"], "K": COLORS["pink"], "C": COLORS["green"]}
            fig4, ax4 = plt.subplots(figsize=(9, 4))
            fig4.patch.set_facecolor(COLORS["bg"])
            style_ax(ax4, "", "Sınıf", "F₀ (Hz)")

            data_bp, tick_bp, cols_bp = [], [], []
            for label, name in LABEL_MAP.items():
                sub = res_df[res_df["Cinsiyet"] == label]["mean_f0"]
                if len(sub) > 0:
                    data_bp.append(sub.values); tick_bp.append(name)
                    cols_bp.append(color_box[label])

            bp = ax4.boxplot(data_bp, patch_artist=True, vert=False,
                             medianprops=dict(color="white", linewidth=2.5),
                             whiskerprops=dict(color=COLORS["tick"], linewidth=1.1),
                             capprops=dict(color=COLORS["tick"], linewidth=1.1),
                             flierprops=dict(marker='o', markersize=4,
                                             markerfacecolor=COLORS["tick"], alpha=0.5))
            for patch, c in zip(bp["boxes"], cols_bp):
                patch.set_facecolor(c); patch.set_alpha(0.45)
                patch.set_edgecolor(c); patch.set_linewidth(1.5)

            ax4.axvline(erkek_max, color=COLORS["blue"], lw=1.2, ls=":",
                        alpha=0.65, label=f"T₁ = {erkek_max} Hz")
            ax4.axvline(kadin_max, color=COLORS["pink"], lw=1.2, ls="-.",
                        alpha=0.65, label=f"T₂ = {kadin_max} Hz")
            ax4.set_yticklabels(tick_bp, color=COLORS["text"], fontsize=9)
            ax4.set_xlabel("F₀ (Hz)", color=COLORS["label"], fontsize=8)
            ax4.legend(fontsize=8, facecolor=COLORS["panel"], labelcolor=COLORS["text"],
                       edgecolor=COLORS["grid"], framealpha=0.9)
            fig4.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)

            # ── Tüm sonuçlar ──
            divider()
            section_title("Tüm Sonuçlar")
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            excel_buf = io.BytesIO()
            res_df.to_excel(excel_buf, index=False, sheet_name="Sonuclar")
            excel_buf.seek(0)
            st.download_button(
                "⬇  Sonuçları Excel Olarak İndir",
                data=excel_buf,
                file_name="Grup16_Sonuclar.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    elif not excel_upload and wav_uploads:
        st.warning("Metadata Excel dosyasını da yükleyin.")
    elif excel_upload and not wav_uploads:
        st.warning(".wav ses dosyalarını da yükleyin.")