from __future__ import annotations

import json
from datetime import date, datetime
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER = {
    0: ("Nắng đẹp", "sun"),
    1: ("Ít mây", "partly"),
    2: ("Mây rải rác", "partly"),
    3: ("Nhiều mây", "cloud"),
    45: ("Sương mù", "fog"),
    48: ("Sương muối", "fog"),
    51: ("Mưa phùn nhẹ", "drizzle"),
    53: ("Mưa phùn", "drizzle"),
    55: ("Mưa phùn dày", "rain"),
    56: ("Mưa phùn đóng băng", "drizzle"),
    57: ("Mưa phùn đóng băng dày", "rain"),
    61: ("Mưa nhỏ", "drizzle"),
    63: ("Mưa vừa", "rain"),
    65: ("Mưa lớn", "rain"),
    66: ("Mưa rét nhẹ", "drizzle"),
    67: ("Mưa rét lớn", "rain"),
    71: ("Tuyết nhẹ", "snow"),
    73: ("Tuyết vừa", "snow"),
    75: ("Tuyết dày", "snow"),
    77: ("Mưa tuyết", "snow"),
    80: ("Mưa rào nhẹ", "drizzle"),
    81: ("Mưa rào vừa", "rain"),
    82: ("Mưa rào lớn", "thunder"),
    85: ("Tuyết rào nhẹ", "snow"),
    86: ("Tuyết rào dày", "snow"),
    95: ("Dông", "thunder"),
    96: ("Dông, mưa đá nhẹ", "thunder"),
    99: ("Dông, mưa đá lớn", "thunder"),
}

st.set_page_config(page_title="Dự báo thời tiết", page_icon="🌦️", layout="wide")
from weather_ml import load_model_metrics, load_weather_model, predict_next_day_high


@st.cache_resource(show_spinner=False)
def get_weather_model():
    return load_weather_model()


@st.cache_data(show_spinner=False)
def get_weather_model_metrics():
    return load_model_metrics()


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;500;600;700&family=Poppins:wght@400;500;600;700&display=swap');
    :root {
      --blue-950: #12365a; --blue-900: #174a77; --blue-800: #176ca8;
      --blue-700: #167fbd; --blue-600: #2498d0; --blue-500: #5db9e5;
      --blue-100: #dff3ff; --blue-50: #f0f9ff; --ink: #193a57;
      --muted: #60788d; --line: #dbe9f4; --surface: #fff;
      --shadow-sm: 0 6px 20px rgba(24, 83, 132, .07);
      --shadow-md: 0 15px 40px rgba(24, 83, 132, .13);
    }
    html, body, [class*="css"] { font-family: 'Open Sans', sans-serif; }
    h1, h2, h3, h4 { font-family: 'Poppins', sans-serif; letter-spacing: -.025em; }
    .stApp { background: radial-gradient(circle at 8% 18%, #ffffffd9 0 2px, transparent 4px), radial-gradient(circle at 78% 16%, #55b9e51a 0 2px, transparent 3px), radial-gradient(circle at 42% 76%, #2c8fc414 0 3px, transparent 4px), radial-gradient(ellipse at 8% 0%, #ffffff 0, transparent 40%), linear-gradient(145deg,#eef8ff 0%,#f7fbff 48%,#e8f5ff 100%); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#153b61 0%,#102e4e 100%); border-right:1px solid #284e70; }
    [data-testid="stSidebar"] > div:first-child { padding:1.1rem .85rem 1rem; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.5rem; }
    [data-testid="stSidebar"] [data-testid="stButton"] { margin:.12rem 0; }
    [data-testid="stSidebar"] [data-testid="stButton"] button { width:100%; min-height:54px; justify-content:flex-start; padding:.72rem .8rem; border:1px solid transparent !important; border-radius:10px; background:transparent !important; color:#d4e8f8 !important; text-align:left; transition:background .18s ease,border-color .18s ease,color .18s ease,transform .18s ease; }
    [data-testid="stSidebar"] [data-testid="stButton"] button * { color:#d4e8f8 !important; }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover { background:#ffffff12 !important; border-color:#ffffff12 !important; color:#fff !important; transform:translateX(2px); }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover * { color:#fff !important; }
    [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] { background:#ffffff19 !important; border-left:3px solid #61c4f1 !important; color:#fff !important; font-weight:700; }
    [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] * { color:#fff !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:inherit; }
    .sidebar-brand { display:flex; align-items:center; gap:.7rem; margin:.1rem 0 1.9rem; padding:.25rem .15rem 1.1rem; border-bottom:1px solid #ffffff20; }
    .sidebar-brand-icon { display:grid; place-items:center; flex:0 0 42px; width:42px; height:42px; border-radius:12px; color:#fff; background:linear-gradient(145deg,#31a8d8,#176ca8); font-size:1.35rem; font-weight:700; }
    .sidebar-brand-icon svg { display:block; width:25px; height:25px; }
    [data-testid="stSidebar"] .sidebar-brand-title { margin:0; color:#fff !important; font-family:'Poppins',sans-serif; font-size:1.02rem; font-weight:700; line-height:1.2; white-space:nowrap; }
    [data-testid="stSidebar"] .sidebar-brand-title span { color:#78d2fb !important; }
    [data-testid="stSidebar"] .sidebar-brand-subtitle { margin:.26rem 0 0; color:#a9c9df !important; font-size:.59rem; letter-spacing:.1em; text-transform:uppercase; white-space:nowrap; }
    [data-testid="stSidebar"] .sidebar-section { margin:.15rem .2rem .55rem; color:#90b4ce !important; font-size:.68rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
    .sidebar-status { margin-top:1.25rem; padding:.8rem; border:1px solid #ffffff20; border-radius:12px; background:#ffffff0b; color:#b6d0ce; font-size:.76rem; line-height:1.55; }
    .sidebar-status strong { display:block; margin-bottom:.15rem; color:#fff; font-size:.8rem; }
    .sidebar-footer { position:relative; margin-top:2.4rem; padding:1rem .2rem .2rem; border-top:1px solid #ffffff20; color:#a9c9df; font-size:.75rem; line-height:1.8; }
    .sidebar-footer strong { color:#e2f3ff; }
    .topbar { display:flex; justify-content:space-between; align-items:center; gap:1rem; margin:-.35rem 0 1.7rem; padding-bottom:1rem; border-bottom:1px solid #c9deef; color:#6a8298; font-size:.84rem; }
    .topbar strong { color:#176ca8; font-weight:600; }
    .topbar-status { display:inline-flex; align-items:center; gap:.5rem; padding:.5rem .75rem; border:1px solid #d7e8f5; border-radius:10px; background:#ffffffdf; color:#176ca8; font-weight:600; }
    .overview-hero { position:relative; overflow:hidden; min-height:300px; padding:2.2rem 2.4rem; border:1px solid #d5e7f5; border-radius:20px; color:var(--ink); background:linear-gradient(95deg,#ffffffed 0%,#ffffffd9 48%,#e1f3ffbd 100%); box-shadow:0 12px 30px #367bb01a; }
    .overview-hero:after { content:'☀'; position:absolute; right:8%; top:12%; color:#f4bd54; font-size:10rem; line-height:1; opacity:.26; text-shadow:35px 55px 0 #55aee0; pointer-events:none; }
    .overview-hero h2 { position:relative; z-index:1; max-width:620px; margin:.45rem 0 .65rem; color:#12365a; font-size:clamp(1.8rem,3vw,2.55rem); }
    .overview-hero p { position:relative; z-index:1; max-width:650px; margin:0; color:#58758e; line-height:1.75; }
    .hero-eyebrow { position:relative; z-index:1; color:#167fbd; font-size:.75rem; font-weight:700; letter-spacing:.12em; }
    .overview-card { min-height:135px; padding:1.1rem; border:1px solid var(--line); border-radius:18px; background:#fff; box-shadow:var(--shadow-sm); }
    .overview-card-label { color:var(--muted); font-size:.83rem; font-weight:600; }
    .overview-card-value { margin-top:.55rem; color:var(--blue-900); font-family:'Poppins',sans-serif; font-size:1.45rem; font-weight:700; }
    .overview-card-note { margin-top:.25rem; color:#71869a; font-size:.78rem; }
    .info-panel { padding:1rem 1.1rem; border:1px solid #d5e7f5; border-radius:15px; background:#fff; box-shadow:var(--shadow-sm); }
    .info-panel h3 { margin:.1rem 0 .45rem; color:var(--blue-950); font-size:1.05rem; }
    .info-panel p { margin:0; color:var(--muted); font-size:.88rem; line-height:1.6; }
    [data-testid="stAppViewContainer"] > .main .block-container { max-width: 1220px; padding: 2.2rem 2rem 3rem; }
    .brandline { display:flex; align-items:center; gap:.7rem; color:var(--blue-800); font-size:.76rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; margin-bottom:1.25rem; }
    .brandmark { display:grid; place-items:center; width:34px; height:34px; border-radius:11px; color:white; background:linear-gradient(145deg,var(--blue-600),var(--blue-800)); box-shadow:0 5px 14px #1683c433; }
    .page-heading { margin:0 !important; color:var(--blue-950); font-size:clamp(1.7rem,3vw,2.45rem) !important; line-height:1.18 !important; }
    .page-subtitle { color:var(--muted); font-size:1rem; line-height:1.65; margin:.45rem 0 1.45rem; }
    [data-testid="stForm"] { padding:1rem 1.1rem .7rem; background:var(--surface); border:1px solid var(--line); border-radius:20px; box-shadow:var(--shadow-sm); }
    [data-testid="stTextInput"] input, [data-testid="stSelectbox"] [data-baseweb="select"] > div { min-height:48px; border-radius:12px; border-color:#c9ddec; background:#fff; color:var(--ink); transition:border-color .18s ease, box-shadow .18s ease, background .18s ease; }
    [data-testid="stTextInput"] input:focus, [data-testid="stTextInput"] input:focus-visible { border-color:var(--blue-600); box-shadow:0 0 0 3px #1683c426; }
    [data-testid="stFormSubmitButton"] button { min-height:48px; border-radius:12px; background:var(--blue-700); border:1px solid var(--blue-700); color:#fff; font-weight:700; transition:transform .18s ease, box-shadow .18s ease, background .18s ease; }
    [data-testid="stFormSubmitButton"] button:hover { background:var(--blue-800); border-color:var(--blue-800); box-shadow:0 8px 18px #1269a833; transform:translateY(-1px); }
    button:focus-visible, [role="combobox"]:focus-visible { outline:3px solid #29a3e0 !important; outline-offset:2px; }
    .search-hint { color:var(--muted); font-size:.86rem; margin:.6rem .2rem 1.5rem; }
    .location-row { display:flex; align-items:center; justify-content:space-between; gap:1rem; margin:1.6rem 0 1rem; }
    .location-name { margin:0 !important; color:var(--blue-950); font-size:1.25rem !important; }
    .update-pill { display:inline-flex; align-items:center; gap:.45rem; padding:.48rem .75rem; border-radius:999px; background:#e9f6ff; color:var(--blue-800); font-size:.78rem; font-weight:600; }
    .status-dot { width:7px; height:7px; border-radius:50%; background:#24a276; box-shadow:0 0 0 4px #24a27620; }
    .weather-layout { display:grid; grid-template-columns:minmax(250px,.92fr) minmax(0,1.6fr); gap:1rem; align-items:stretch; }
    .weather-primary { position:relative; overflow:hidden; min-height:290px; padding:1.55rem; border-radius:24px; color:#fff; background:linear-gradient(145deg,#14518d 0%,#167fbd 62%,#39a9dc 100%); box-shadow:0 16px 34px #145a8a28; animation:rise-in .55s cubic-bezier(.2,.7,.2,1) both; }
    .weather-primary:after { content:''; position:absolute; width:230px; height:230px; right:-95px; top:-100px; border:1px solid #ffffff2b; border-radius:50%; box-shadow:0 0 0 24px #ffffff0d,0 0 0 50px #ffffff09; pointer-events:none; }
    .today-date { color:#d5edff; font-size:.88rem; }
    .today-condition { margin:.45rem 0 0; color:white; font-family:'Poppins',sans-serif; font-size:1.05rem; font-weight:600; }
    .today-temperature { display:flex; align-items:center; gap:.65rem; margin:.8rem 0 .3rem; font-family:'Poppins',sans-serif; font-size:clamp(3.7rem,6vw,5rem); font-weight:600; line-height:1; letter-spacing:-.07em; font-variant-numeric:tabular-nums; }
    .today-temperature .weather-icon { width:68px; height:68px; color:#fff; }
    .feels-like { color:#e1f3ff; font-size:.92rem; }
    .today-range { display:flex; gap:.75rem; margin-top:1.35rem; padding-top:1rem; border-top:1px solid #ffffff35; color:white; font-size:.9rem; font-weight:600; }
    .today-range span { color:#d5edff; font-weight:400; }
    .metrics-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.85rem; }
    .metric-card { display:flex; flex-direction:column; justify-content:space-between; min-height:137px; padding:1.05rem 1.1rem; border:1px solid var(--line); border-radius:18px; background:var(--surface); box-shadow:var(--shadow-sm); transition:transform .2s ease, box-shadow .2s ease, border-color .2s ease; animation:rise-in .5s cubic-bezier(.2,.7,.2,1) both; }
    .metric-card:hover { transform:translateY(-3px); border-color:#bbd9f2; box-shadow:var(--shadow-md); }
    .metric-label { display:flex; align-items:center; gap:.55rem; color:var(--muted); font-size:.87rem; font-weight:600; }
    .metric-icon { display:grid; place-items:center; width:32px; height:32px; color:var(--blue-700); background:var(--blue-50); border-radius:10px; }
    .metric-icon svg { width:17px; height:17px; }
    .metric-value { margin-top:.75rem; color:var(--blue-950); font-family:'Poppins',sans-serif; font-size:1.55rem; font-weight:600; line-height:1.2; font-variant-numeric:tabular-nums; }
    .section-heading { display:flex; align-items:flex-end; justify-content:space-between; gap:1rem; margin:2.2rem 0 .95rem; }
    .section-heading h3 { margin:0; color:var(--blue-950); font-size:1.18rem; }
    .section-heading p { margin:0; color:var(--muted); font-size:.84rem; }
    .forecast-grid { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:.75rem; }
    .forecast-card { min-width:0; padding:1rem .6rem; border:1px solid var(--line); border-radius:18px; background:var(--surface); box-shadow:var(--shadow-sm); text-align:center; transition:transform .2s ease, box-shadow .2s ease, border-color .2s ease; animation:rise-in .48s cubic-bezier(.2,.7,.2,1) both; }
    .forecast-card:hover { transform:translateY(-4px); border-color:#b6d6f0; box-shadow:var(--shadow-md); }
    .forecast-day { color:var(--blue-950); font-size:.82rem; font-weight:700; }
    .forecast-date { margin-top:.15rem; color:var(--muted); font-size:.77rem; }
    .forecast-icon-wrap { display:grid; place-items:center; min-height:68px; margin:.5rem 0 .15rem; color:var(--blue-600); }
    .weather-icon { width:46px; height:46px; stroke:currentColor; stroke-width:1.65; stroke-linecap:round; stroke-linejoin:round; fill:none; }
    .forecast-condition { min-height:2.6rem; color:var(--muted); font-size:.76rem; line-height:1.45; }
    .forecast-temps { display:flex; justify-content:center; gap:.45rem; margin-top:.45rem; color:var(--blue-950); font-size:.86rem; font-weight:700; font-variant-numeric:tabular-nums; }
    .forecast-temps .low { color:#71869a; font-weight:500; }
    .ml-panel { margin-top:1.4rem; padding:1.2rem 1.35rem; border:1px solid #cfe5f6; border-radius:20px; background:linear-gradient(110deg,#edf7ff,#fff 72%); box-shadow:var(--shadow-sm); animation:rise-in .55s cubic-bezier(.2,.7,.2,1) both; }
    .ml-top { display:flex; align-items:center; justify-content:space-between; gap:1.25rem; }
    .ml-badge { display:inline-flex; align-items:center; padding:.32rem .58rem; border:1px solid #c8e3f6; border-radius:999px; background:#fff; color:var(--blue-800); font-size:.68rem; font-weight:700; letter-spacing:.08em; }
    .ml-panel h3 { margin:.6rem 0 .2rem; color:var(--blue-950); font-size:1.1rem; }
    .ml-panel p { margin:0; color:var(--muted); font-size:.86rem; line-height:1.55; }
    .ml-prediction { color:var(--blue-800); font-family:'Poppins',sans-serif; font-size:2.4rem; font-weight:700; white-space:nowrap; font-variant-numeric:tabular-nums; }
    .ml-details { display:flex; flex-wrap:wrap; gap:.55rem 1.25rem; margin-top:.9rem; padding-top:.8rem; border-top:1px solid #dceaf5; color:#45627e; font-size:.8rem; }
    .ml-details strong { color:var(--blue-950); }
    .app-footer { display:flex; justify-content:space-between; gap:1rem; margin-top:1.8rem; padding-top:1rem; border-top:1px solid var(--line); color:#687f94; font-size:.78rem; line-height:1.5; }
    .empty-state { margin-top:1rem; padding:2rem 1.25rem; border:1px dashed #bfd3e6; border-radius:20px; background:#ffffffb8; text-align:center; }
    .empty-state svg { width:44px; height:44px; margin-bottom:.7rem; color:var(--blue-600); }
    .empty-state h3 { margin:0 0 .35rem; color:var(--blue-950); font-size:1.05rem; }
    .empty-state p { margin:0; color:var(--muted); font-size:.92rem; }
    [data-testid="stAlert"] { border-radius:14px; }
    @keyframes rise-in { from { opacity:0; transform:translateY(9px); } to { opacity:1; transform:translateY(0); } }
    @media (min-width:1440px) { [data-testid="stAppViewContainer"] > .main .block-container { max-width:1280px; } }
    @media (max-width:1024px) { [data-testid="stAppViewContainer"] > .main .block-container { padding:1.7rem 1.4rem 2.5rem; } .forecast-grid { grid-template-columns:repeat(3,minmax(0,1fr)); } }
    @media (max-width:767px) {
      [data-testid="stAppViewContainer"] > .main .block-container { padding:1.1rem .9rem 2rem; }
      .topbar { align-items:flex-start; flex-direction:column; margin-top:0; gap:.65rem; }
      .overview-hero { min-height:255px; padding:1.5rem 1.2rem; }
      .overview-hero:after { right:0; top:32%; font-size:7rem; }
      .page-subtitle { margin-bottom:1rem; font-size:.94rem; }
      [data-testid="stForm"] { padding:.85rem .8rem .55rem; }
      .weather-layout { grid-template-columns:1fr; }
      .weather-primary { min-height:255px; }
      .ml-top { align-items:flex-start; }
      .ml-prediction { font-size:2rem; }
      .metrics-grid { gap:.65rem; }
      .metric-card { min-height:118px; padding:.85rem; }
      .metric-label { font-size:.82rem; }
      .metric-value { font-size:1.35rem; }
      .forecast-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:.65rem; }
      .forecast-card { padding:.9rem .65rem; }
      .location-row { align-items:flex-start; flex-direction:column; gap:.55rem; }
      .section-heading { align-items:flex-start; flex-direction:column; gap:.3rem; margin-top:1.8rem; }
      .app-footer { flex-direction:column; gap:.35rem; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { scroll-behavior:auto !important; animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def weather_info(code: int) -> tuple[str, str]:
    return WEATHER.get(code, ("Không rõ", "cloud"))


def weather_svg(icon: str, size: int = 48) -> str:
    parts = {
        "sun": '<circle cx="32" cy="32" r="10"/><path d="M32 5v6m0 42v6M5 32h6m42 0h6M12.9 12.9l4.3 4.3m29.6 29.6 4.3 4.3m0-38.2-4.3 4.3m-29.6 29.6-4.3 4.3"/>',
        "partly": '<circle cx="43" cy="19" r="8"/><path d="M43 5v3m0 22v3m14-14h-3m-22 0h-3m24-10-2 2m-16 16-2 2m20 0-2-2m-16-16-2-2"/><path d="M43 47H19a10 10 0 1 1 2-19 14 14 0 0 1 27 4 8 8 0 0 1-5 15Z"/>',
        "cloud": '<path d="M48 48H17a12 12 0 1 1 3-23 17 17 0 0 1 33 5 9 9 0 0 1-5 18Z"/>',
        "fog": '<path d="M47 35H18a10 10 0 1 1 2-20 14 14 0 0 1 27 4 8 8 0 0 1 0 16Z"/><path d="M9 43h38M15 51h32"/>',
        "drizzle": '<path d="M47 36H18a10 10 0 1 1 2-20 14 14 0 0 1 27 4 8 8 0 0 1 0 16Z"/><path d="m23 43-2 5m13-5-2 5m13-5-2 5"/>',
        "rain": '<path d="M47 35H18a10 10 0 1 1 2-20 14 14 0 0 1 27 4 8 8 0 0 1 0 16Z"/><path d="m23 42-4 8m17-8-4 8m17-8-4 8"/>',
        "snow": '<path d="M47 35H18a10 10 0 1 1 2-20 14 14 0 0 1 27 4 8 8 0 0 1 0 16Z"/><path d="M23 43v10m-4-7 8 4m0-8-8 4m21-3v10m-4-7 8 4m0-8-8 4"/>',
        "thunder": '<path d="M47 35H18a10 10 0 1 1 2-20 14 14 0 0 1 27 4 8 8 0 0 1 0 16Z"/><path d="m34 39-8 12h8l-2 9 12-15h-9l3-6"/>',
    }
    return f'<svg class="weather-icon" width="{size}" height="{size}" viewBox="0 0 64 64" aria-hidden="true" focusable="false">{parts.get(icon, parts["cloud"])}</svg>'


def line_icon(name: str) -> str:
    paths = {
        "thermometer": '<path d="M14 14a4 4 0 0 0-8 0v18.3a8 8 0 1 0 8 0V14Z"/><path d="M10 22v18"/>',
        "drop": '<path d="M12 22a8 8 0 0 0 16 0c0-5-8-16-8-16s-8 11-8 16Z"/><path d="M17 23a3 3 0 0 0 3 3"/>',
        "wind": '<path d="M3 8h12a3 3 0 1 0-3-3"/><path d="M2 12h19a3 3 0 1 1-3 3"/><path d="M4 16h8a3 3 0 1 1-3 3"/>',
        "rain": '<path d="M7 13a5 5 0 0 1 4.9-6A7 7 0 0 1 25 9a4 4 0 0 1 0 8H8a5 5 0 0 1-1-4Z"/><path d="m11 20-1 3m7-3-1 3m7-3-1 3"/>',
    }
    return f'<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths[name]}</svg>'


def place_label(place: dict) -> str:
    parts = [place.get("name"), place.get("admin1"), place.get("country")]
    return ", ".join(dict.fromkeys(part for part in parts if part))


@st.cache_data(ttl=3600, show_spinner=False)
def search_places(query: str) -> list[dict]:
    response = requests.get(
        GEOCODING_URL,
        params={"name": query, "count": 8, "language": "vi", "format": "json"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json().get("results", [])


@st.cache_data(ttl=1800, show_spinner=False)
def get_forecast(latitude: float, longitude: float, timezone: str) -> dict:
    response = requests.get(
        FORECAST_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max",
            "forecast_days": 7,
            "timezone": timezone or "auto",
        },
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


PROJECT_DIR = Path(__file__).resolve().parent
HISTORY_PATH = PROJECT_DIR / "data" / "weather_forecast_history.json"


def load_forecast_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    try:
        payload = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_forecast_history(record: dict) -> None:
    history = load_forecast_history()
    key = (record["date"], record["location"])
    history = [item for item in history if (item.get("date"), item.get("location")) != key]
    history.insert(0, record)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(history[:100], ensure_ascii=False, indent=2), encoding="utf-8")


def open_forecast_page() -> None:
    st.session_state["weather_navigation"] = "Dự báo thời tiết"


def set_weather_navigation(page: str) -> None:
    st.session_state["weather_navigation"] = page


if st.session_state.get("weather_navigation") not in {"Tổng quan", "Dự báo thời tiết", "Lịch sử dự báo"}:
    st.session_state["weather_navigation"] = "Dự báo thời tiết"

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><span class="sidebar-brand-icon">'
        '<svg viewBox="0 0 32 32" fill="none" aria-hidden="true">'
        '<circle cx="22" cy="10" r="4" fill="#ffd166"/><path d="M22 2.5v2m0 11v2m7.5-7.5h-2m-11 0h-2m12.8-5.3-1.4 1.4m-8 8-1.4 1.4m10.8 0-1.4-1.4" stroke="#ffd166" stroke-width="1.6" stroke-linecap="round"/>'
        '<path d="M8.5 25h14a5 5 0 0 0 .4-10 7 7 0 0 0-13-1.8A5.5 5.5 0 0 0 8.5 25Z" fill="#f7fcff" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>'
        '</span><div><p class="sidebar-brand-title">Skycast<span> Weather</span></p><p class="sidebar-brand-subtitle">Weather forecast system</p></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<p class="sidebar-section">Menu chính</p>', unsafe_allow_html=True)
    nav_items = [
        ("Tổng quan", "▦　Tổng quan"),
        ("Dự báo thời tiết", "⌕　Dự báo thời tiết"),
        ("Lịch sử dự báo", "▤　Lịch sử dự báo"),
    ]
    for index, (page, label) in enumerate(nav_items):
        st.button(
            label,
            key=f"weather_nav_{index}",
            type="primary" if st.session_state["weather_navigation"] == page else "secondary",
            use_container_width=True,
            on_click=set_weather_navigation,
            args=(page,),
        )
    navigation = st.session_state["weather_navigation"]
    st.markdown(
        '<div class="sidebar-footer"><strong><span style="color:#53c39a">●</span> Dịch vụ khí tượng</strong><br>'
        'Dữ liệu trực tiếp từ Open-Meteo<br>Skycast · Weather Forecast</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    f'<div class="topbar"><span>Trang chủ / <strong>{escape(navigation)}</strong></span>'
    '<span class="topbar-status"><span class="status-dot"></span>Nguồn thời tiết · Open-Meteo</span></div>',
    unsafe_allow_html=True,
)


if navigation == "Tổng quan":
    saved_forecasts = load_forecast_history()
    st.markdown(
        '<div class="brandline"><span class="brandmark">SC</span> SKYCAST · WEATHER</div>'
        '<h1 class="page-heading">Trung tâm thời tiết</h1>'
        '<p class="page-subtitle">Theo dõi điều kiện khí tượng và xem dự báo cho địa điểm bạn quan tâm.</p>'
        '<section class="overview-hero"><span class="hero-eyebrow">DỰ BÁO THỜI TIẾT THÔNG MINH</span>'
        '<h2>Theo dõi thời tiết, lên kế hoạch mỗi ngày</h2>'
        '<p>Tìm địa điểm để xem thời tiết hiện tại, dự báo 6 ngày tiếp theo và ước tính nhiệt độ ngày mai bằng mô hình học máy.</p></section>',
        unsafe_allow_html=True,
    )
    st.markdown("### Tổng quan hệ thống")
    st.caption("Thông tin nhanh về các tính năng dự báo")
    cards = st.columns(3, gap="medium")
    cards[0].markdown(
        '<div class="overview-card"><div class="overview-card-label">Tra cứu địa điểm</div>'
        '<div class="overview-card-value">Toàn cầu</div>'
        '<div class="overview-card-note">Tìm thành phố và tỉnh thành</div></div>',
        unsafe_allow_html=True,
    )
    cards[1].markdown(
        '<div class="overview-card"><div class="overview-card-label">Tầm dự báo</div>'
        '<div class="overview-card-value">7 ngày</div>'
        '<div class="overview-card-note">Hôm nay và 6 ngày tiếp theo</div></div>',
        unsafe_allow_html=True,
    )
    cards[2].markdown(
        f'<div class="overview-card"><div class="overview-card-label">Lượt dự báo đã lưu</div>'
        f'<div class="overview-card-value">{len(saved_forecasts)}</div>'
        '<div class="overview-card-note">Lịch sử trên thiết bị này</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("### Quy trình dự báo")
    st.markdown(
        '<div class="info-panel"><h3>Địa điểm → dữ liệu khí tượng → dự báo</h3>'
        '<p>Ứng dụng tìm tọa độ thành phố, tải dự báo trực tiếp, rồi dùng model đã huấn luyện để đưa thêm một ước tính nhiệt độ ngày mai.</p></div>',
        unsafe_allow_html=True,
    )
    st.button("Mở dự báo thời tiết", type="primary", on_click=open_forecast_page)
    st.stop()

if navigation == "Lịch sử dự báo":
    history = load_forecast_history()
    st.markdown(
        '<div class="brandline"><span class="brandmark">▤</span> WEATHER HISTORY</div>'
        '<h1 class="page-heading">Lịch sử dự báo</h1>'
        '<p class="page-subtitle">Tra cứu các địa điểm và kết quả dự báo đã xem gần đây.</p>',
        unsafe_allow_html=True,
    )
    count_col, latest_col = st.columns([1, 2], gap="medium")
    count_col.metric("Tổng lượt đã lưu", len(history))
    latest_col.metric("Lần gần nhất", history[0].get("saved_at", "—") if history else "—")
    with st.container(border=True):
        st.markdown("#### Danh sách dự báo")
        st.caption("Mỗi địa điểm được lưu tối đa một lần trong ngày; lịch sử được giữ trên máy này.")
        if history:
            history_frame = pd.DataFrame(history)
            columns = [column for column in ["location", "date", "condition", "temperature_c", "high_c", "low_c", "ml_estimate_c"] if column in history_frame]
            history_frame = history_frame[columns].rename(columns={
                "location": "Địa điểm", "date": "Ngày", "condition": "Thời tiết",
                "temperature_c": "Hiện tại (°C)", "high_c": "Cao nhất (°C)",
                "low_c": "Thấp nhất (°C)", "ml_estimate_c": "ML ngày mai (°C)",
            })
            st.dataframe(history_frame, use_container_width=True, hide_index=True)
            csv_data = history_frame.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Tải lịch sử CSV", data=csv_data, file_name="weather_forecast_history.csv", mime="text/csv")
            if st.button("Xóa lịch sử đã lưu"):
                HISTORY_PATH.unlink(missing_ok=True)
                st.rerun()
        else:
            st.info("Chưa có dự báo nào được lưu. Hãy chọn địa điểm ở trang Dự báo thời tiết.")
    st.stop()

st.markdown(
    '<div class="brandline"><span class="brandmark">'
    '<svg viewBox="0 0 32 32" width="21" height="21" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">'
    '<path d="M7 20a5 5 0 0 1 2-9 8 8 0 0 1 15 3 3.5 3.5 0 0 1 0 7H7Z"/><path d="m12 24-1 2m7-2-1 2m7-2-1 2"/></svg>'
    '</span> SKYCAST <span style="color:#7892aa;font-weight:500;letter-spacing:.02em;text-transform:none">Dự báo khí tượng</span></div>'
    '<h1 class="page-heading">Thời tiết quanh bạn</h1>'
    '<p class="page-subtitle">Chọn một địa điểm để xem điều kiện hiện tại và dự báo những ngày tới.</p>',
    unsafe_allow_html=True,
)

with st.form("location_search"):
    search_col, button_col = st.columns([5, 1])
    query = search_col.text_input(
        "Tìm thành phố hoặc tỉnh/thành",
        placeholder="Nhập tên thành phố, ví dụ: Đà Nẵng",
    )
    submitted = button_col.form_submit_button("Tìm địa điểm", use_container_width=True, type="primary")
st.markdown('<p class="search-hint">Tìm địa điểm trên toàn thế giới · Ví dụ: Hà Nội, Việt Nam</p>', unsafe_allow_html=True)

if submitted:
    if len(query.strip()) < 2:
        st.warning("Hãy nhập ít nhất 2 ký tự để tìm địa điểm.")
    else:
        try:
            with st.spinner("Đang tìm địa điểm..."):
                results = search_places(query.strip())
            if results:
                st.session_state["weather_places"] = results
                st.session_state["weather_place_query"] = query.strip()
            else:
                st.session_state.pop("weather_places", None)
                st.info("Chưa tìm thấy địa điểm. Bạn thử tên thành phố khác nhé.")
        except requests.RequestException:
            st.error("Chưa kết nối được dịch vụ tìm địa điểm. Vui lòng thử lại sau.")

places = st.session_state.get("weather_places", [])
ml_estimate = None
if places:
    labels = [place_label(place) for place in places]
    selected_label = st.selectbox("Chọn địa điểm phù hợp", labels)
    selected_place = places[labels.index(selected_label)]
    timezone = selected_place.get("timezone", "auto")
    try:
        with st.spinner(f"Đang lấy dữ liệu khí tượng cho {selected_place['name']}..."):
            data = get_forecast(
                selected_place["latitude"], selected_place["longitude"], timezone
            )
        current = data["current"]
        daily = data["daily"]
        condition, icon = weather_info(int(current["weather_code"]))
        location_name = place_label(selected_place)
        current_time = datetime.fromisoformat(current["time"])
        chance = daily.get("precipitation_probability_max", [None])[0]
        st.markdown(
            f'<div class="location-row"><h2 class="location-name">{escape(location_name)}</h2>'
            f'<span class="update-pill"><span class="status-dot"></span>Cập nhật lúc {current_time:%H:%M}</span></div>',
            unsafe_allow_html=True,
        )

        metrics = [
            ("Độ ẩm", f"{current['relative_humidity_2m']}%", "drop"),
            ("Tốc độ gió", f"{current['wind_speed_10m']:.0f} km/h", "wind"),
            ("Khả năng mưa", f"{chance}%" if chance is not None else "—", "rain"),
            ("Lượng mưa", f"{daily['precipitation_sum'][0]:g} mm", "drop"),
        ]
        metric_cards = "".join(
            f'<article class="metric-card" style="animation-delay:{index * 55}ms">'
            f'<div class="metric-label"><span class="metric-icon">{line_icon(icon_name)}</span>{label}</div>'
            f'<div class="metric-value">{value}</div></article>'
            for index, (label, value, icon_name) in enumerate(metrics)
        )
        st.markdown(
            f'<section class="weather-layout" aria-label="Thời tiết hôm nay">'
            f'<article class="weather-primary"><div class="today-date">Hôm nay · {current_time:%d/%m}</div>'
            f'{weather_svg(icon, 68)}<div class="today-condition">{condition}</div>'
            f'<div class="today-temperature">{current["temperature_2m"]:.0f}°</div>'
            f'<div class="feels-like">Cảm giác như {current["apparent_temperature"]:.0f}°C</div>'
            f'<div class="today-range"><div>↑ {daily["temperature_2m_max"][0]:.0f}° <span>Cao nhất</span></div>'
            f'<div>↓ {daily["temperature_2m_min"][0]:.0f}° <span>Thấp nhất</span></div></div></article>'
            f'<div class="metrics-grid" aria-label="Chỉ số khí tượng">{metric_cards}</div></section>',
            unsafe_allow_html=True,
        )

        try:
            with st.spinner("Đang nạp mô hình học máy đã huấn luyện..."):
                model = get_weather_model()
            ml_estimate = predict_next_day_high(
                model, daily, selected_place["latitude"], selected_place["longitude"]
            )
            test_metrics = get_weather_model_metrics().get("test", {})
            tomorrow_official = daily["temperature_2m_max"][1]
            st.markdown(
                f'<section class="ml-panel" aria-label="Dự đoán bằng học máy">'
                f'<div class="ml-top"><div><span class="ml-badge">HỌC MÁY · RANDOM FOREST</span>'
                f'<h3>Ước tính nhiệt độ cao ngày mai</h3>'
                f'<p>Random Forest đã học từ lịch sử của 20 thành phố; dùng điều kiện dự báo hôm nay để ước tính.</p></div>'
                f'<div class="ml-prediction">{ml_estimate:.1f}°C</div></div>'
                f'<div class="ml-details"><span>Dự báo Open-Meteo: <strong>{tomorrow_official:.0f}°C</strong></span>'
                f'<span>MAE kiểm tra: <strong>{test_metrics.get("mae_c", float("nan")):.1f}°C</strong></span>'
                f'<span>MAE baseline: <strong>{test_metrics.get("persistence_mae_c", float("nan")):.1f}°C</strong></span>'
                f'<span>Đánh giá trên {test_metrics.get("samples", 0):,} ngày test</span></div></section>',
                unsafe_allow_html=True,
            )
        except (requests.RequestException, KeyError, ValueError, TypeError, IndexError, FileNotFoundError):
            st.warning("Chưa tạo được dự đoán học máy lúc này. Dự báo thời tiết chính vẫn hoạt động bình thường.")

        try:
            save_forecast_history({
                "location": location_name,
                "date": current_time.date().isoformat(),
                "saved_at": datetime.now().strftime("%d/%m/%Y %H:%M"),
                "condition": condition,
                "temperature_c": round(float(current["temperature_2m"]), 1),
                "high_c": round(float(daily["temperature_2m_max"][0]), 1),
                "low_c": round(float(daily["temperature_2m_min"][0]), 1),
                "ml_estimate_c": round(float(ml_estimate), 1) if ml_estimate is not None else None,
            })
        except (OSError, ValueError, TypeError, KeyError):
            st.caption("Không lưu được lượt dự báo vào lịch sử trên thiết bị này.")

        st.markdown(
            '<div class="section-heading"><h3>Dự báo 6 ngày tiếp theo</h3>'
            '<p>Nhiệt độ cao nhất / thấp nhất · °C</p></div>',
            unsafe_allow_html=True,
        )
        forecast_cards = []
        for index in range(1, 7):
            forecast_date = date.fromisoformat(daily["time"][index])
            day_name = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"][forecast_date.weekday()]
            day_condition, day_icon = weather_info(int(daily["weather_code"][index]))
            forecast_cards.append(
                f'<article class="forecast-card" style="animation-delay:{index * 50}ms">'
                f'<div class="forecast-day">{day_name}</div><div class="forecast-date">{forecast_date:%d/%m}</div>'
                f'<div class="forecast-icon-wrap">{weather_svg(day_icon)}</div>'
                f'<div class="forecast-condition">{day_condition}</div>'
                f'<div class="forecast-temps"><span>{daily["temperature_2m_max"][index]:.0f}°</span>'
                f'<span class="low">{daily["temperature_2m_min"][index]:.0f}°</span></div></article>'
            )
        st.markdown(
            f'<section class="forecast-grid" aria-label="Dự báo thời tiết 6 ngày">{"".join(forecast_cards)}</section>'
            '<footer class="app-footer"><span>Dự báo được cập nhật từ dữ liệu khí tượng và có thể thay đổi.</span>'
            '<span>Weather data by <a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer">Open-Meteo</a></span></footer>',
            unsafe_allow_html=True,
        )
    except (requests.RequestException, KeyError, ValueError, TypeError):
        st.error("Chưa lấy được dự báo cho địa điểm này. Vui lòng thử lại sau.")
else:
    st.markdown(
        '<div class="empty-state"><svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M31 34H14a8 8 0 1 1 2-16 12 12 0 0 1 23 3 6.5 6.5 0 0 1-8 13Z"/><path d="m18 40-1 3m10-3-1 3m10-3-1 3"/></svg>'
        '<h3>Bắt đầu với một địa điểm</h3><p>Tìm thành phố hoặc tỉnh/thành phía trên để xem dự báo.</p></div>',
        unsafe_allow_html=True,
    )
