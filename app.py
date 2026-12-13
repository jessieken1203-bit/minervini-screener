"""
Mark Minervini SEPA 美股選股與 Gemini AI 研究儀表板（手機／電腦兩用）
===================================================================
啟動方式:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

from minervini_screener import (
    download_price_history,
    enrich_fundamentals,
    get_us_universe,
    screen_minervini,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
CSV_PATH = OUTPUT_DIR / "minervini_passed_all.csv"
TOP10_JSON_PATH = OUTPUT_DIR / "minervini_top10.json"
REPORT_MD_PATH = OUTPUT_DIR / "minervini_top10_report.md"

st.set_page_config(
    page_title="Minervini 美股超級績效選股",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Mobile-friendly compact CSS tweaks
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
      }
      div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_cached_files() -> tuple[pd.DataFrame, List[Dict], str]:
    df = pd.DataFrame()
    top10: List[Dict] = []
    report_md = ""

    if CSV_PATH.exists():
        try:
            df = pd.read_csv(CSV_PATH)
        except Exception:
            df = pd.DataFrame()

    if TOP10_JSON_PATH.exists():
        try:
            with open(TOP10_JSON_PATH, "r", encoding="utf-8") as f:
                top10 = json.load(f)
        except Exception:
            top10 = []

    if REPORT_MD_PATH.exists():
        try:
            report_md = REPORT_MD_PATH.read_text(encoding="utf-8")
        except Exception:
            report_md = ""

    return df, top10, report_md


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_single_stock_chart_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        period="2y",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close"]).copy()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA150"] = df["Close"].rolling(150).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["Vol50"] = df["Volume"].rolling(50).mean()
    if period == "6mo":
        return df.tail(126)
    if period == "1y":
        return df.tail(252)
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_single_stock_fundamentals(ticker: str) -> Dict:
    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}
        return {
            "Name": info.get("shortName") or info.get("longName") or ticker,
            "Sector": info.get("sector") or "-",
            "Industry": info.get("industry") or "-",
            "MarketCap_B": round(info["marketCap"] / 1e9, 2) if info.get("marketCap") else None,
            "Forward_PE": round(info["forwardPE"], 2) if info.get("forwardPE") else None,
            "Trailing_PE": round(info["trailingPE"], 2) if info.get("trailingPE") else None,
            "PEG_Ratio": info.get("pegRatio"),
            "Revenue_Growth_YoY_Pct": round(info["revenueGrowth"] * 100, 1)
            if info.get("revenueGrowth") is not None
            else None,
            "Earnings_Growth_YoY_Pct": round(info["earningsGrowth"] * 100, 1)
            if info.get("earningsGrowth") is not None
            else None,
            "Gross_Margin_Pct": round(info["grossMargins"] * 100, 1)
            if info.get("grossMargins") is not None
            else None,
            "Operating_Margin_Pct": round(info["operatingMargins"] * 100, 1)
            if info.get("operatingMargins") is not None
            else None,
            "ROE_Pct": round(info["returnOnEquity"] * 100, 1)
            if info.get("returnOnEquity") is not None
            else None,
            "Short_Pct_Float": round(info["shortPercentOfFloat"] * 100, 2)
            if info.get("shortPercentOfFloat") is not None
            else None,
            "Analyst_Target_Mean": info.get("targetMeanPrice"),
            "Recommendation": info.get("recommendationKey") or "-",
        }
    except Exception as exc:
        return {"Name": ticker, "Error": str(exc)}


def plot_vcp_chart(df: pd.DataFrame, ticker: str, high_52w: Optional[float] = None) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.74, 0.26],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=ticker,
            increasing_line_color="#22C55E",
            decreasing_line_color="#EF4444",
        ),
        row=1,
        col=1,
    )

    for col, color, label in [
        ("SMA50", "#F59E0B", "50MA"),
        ("SMA150", "#38BDF8", "150MA"),
        ("SMA200", "#A855F7", "200MA"),
    ]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.6),
                ),
                row=1,
                col=1,
            )

    if high_52w:
        fig.add_hline(
            y=high_52w,
            line_dash="dot",
            line_color="#94A3B8",
            annotation_text=f"52W High ${high_52w:.2f}",
            annotation_position="top left",
            row=1,
            col=1,
        )

    vol_colors = [
        "#22C55E" if c >= o else "#EF4444"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            marker_color=vol_colors,
            opacity=0.65,
            name="成交量",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    if "Vol50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Vol50"],
                mode="lines",
                name="50日均量",
                line=dict(color="#E2E8F0", width=1.2),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        title=f"{ticker} 日線 K 線與 Minervini 均線排列（50 / 150 / 200MA）",
        height=520,
        margin=dict(l=10, r=10, t=42, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        template="plotly_dark",
    )
    fig.update_yaxes(title_text="價格 (USD)", row=1, col=1)
    fig.update_yaxes(title_text="量", row=2, col=1)
    return fig


def get_gemini_api_key() -> str:
    if st.session_state.get("user_gemini_api_key"):
        return st.session_state["user_gemini_api_key"].strip()
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def call_gemini(prompt: str, api_key: str, model_name: str = "gemini-2.5-flash", use_search: bool = True) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = None
    if use_search:
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.3,
        )
    else:
        config = types.GenerateContentConfig(temperature=0.3)

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )
    return response.text or "（模型未回傳內容）"


def build_copyable_gemini_prompt(df: pd.DataFrame, ticker: Optional[str] = None) -> str:
    if ticker and not df.empty and ticker in df["Ticker"].values:
        r = df[df["Ticker"] == ticker].iloc[0]
        return (
            f"請用 Mark Minervini《超級績效》SEPA 方法，幫我深入分析美股 {ticker}：\n"
            f"- 最新收盤價: ${r['Price']} (基準日 {r['AsOfDate']})\n"
            f"- RS 評分: {r['RS_Rating']} | 近3月: {r['Ret_3M_Pct']}% | 近12月: {r['Ret_12M_Pct']}%\n"
            f"- 均線: 50MA ${r['SMA50']} / 150MA ${r['SMA150']} / 200MA ${r['SMA200']} (200MA已連升 {r['SMA200_Up_Months']} 個月)\n"
            f"- 距52週高點: {r['Pct_From_52W_High']}% | 距52週低點: +{r['Pct_Above_52W_Low']}%\n"
            f"- VCP診斷: 距50MA乖離 {r['Ext_Above_SMA50_Pct']}% | 近10日振幅 {r['Range_10D_Pct']}% | 量縮比 {r['Vol_DryUp_10v50']}x\n\n"
            "請以繁體中文分段分析：(1) 基本面與商業模式 (2) 最新季財報與盈餘加速狀況 (3) 行業競爭對手比較 "
            "(4) VCP 技術型態、潛在樞紐點與停損位評估 (5) 未來 6-12 個月催化劑與主要風險。"
        )

    top10 = df.head(10)
    lines = [
        f"以下是我用 Mark Minervini 8 條趨勢模板篩出的最新美股 Top 10 領導股（基準日 {top10.iloc[0]['AsOfDate']}）："
    ]
    for idx, (_, r) in enumerate(top10.iterrows(), start=1):
        lines.append(
            f"{idx}. {r['Ticker']} | 價 ${r['Price']} | RS {r['RS_Rating']} | 12M {r['Ret_12M_Pct']}% | "
            f"距新高 {r['Pct_From_52W_High']}% | 距50MA +{r['Ext_Above_SMA50_Pct']}% | "
            f"10D振幅 {r['Range_10D_Pct']}% | 量縮比 {r['Vol_DryUp_10v50']}x"
        )
    lines.append(
        "\n請以繁體中文幫我：(1) 歸納目前盤面最強勢的族群；(2) 針對這 10 檔逐一簡評基本面、最新財報、競爭優勢與未來催化劑；"
        "(3) 按 VCP 風險報酬比排出優先觀察梯隊。"
    )
    return "\n".join(lines)


# --- Initialize Session State ---
if "screened_df" not in st.session_state:
    cached_df, cached_top10, cached_report = load_cached_files()
    st.session_state["screened_df"] = cached_df
    st.session_state["top10_enriched"] = cached_top10
    st.session_state["report_md"] = cached_report
    st.session_state["chat_history"] = []

# --- Header ---
st.title("📈 Minervini 美股超級績效選股")
st.caption("SEPA 8 條趨勢模板 × VCP 波動收縮診斷 × Gemini AI 研究（支援手機瀏覽器直接操作）")

# --- Mobile-Friendly Top Control Expander ---
with st.expander("⚙️ 調整選股條件 / 立即重跑最新美股掃描", expanded=False):
    c1, c2 = st.columns(2)
    with c1:
        universe_choice = st.selectbox(
            "掃描美股母體",
            options=["sp1000", "sp500", "sp400"],
            format_func=lambda x: {
                "sp1000": "S&P 500 + S&P 400（約 900 檔，推薦）",
                "sp500": "S&P 500（約 500 檔，較快）",
                "sp400": "S&P 400 MidCap（約 400 檔）",
            }[x],
            index=0,
        )
        min_rs = st.slider("最低 RS 相對強度評分", 50, 95, 70, step=1)
        min_sma200_months = st.slider("200 日均線最少上升月數", 1, 6, 1, step=1)
    with c2:
        min_above_low = st.slider("高於 52 週低點最少 (%)", 15, 100, 30, step=5)
        max_below_high = st.slider("距離 52 週高點以內 (%)", 5, 35, 25, step=1)
        min_price = st.number_input("最低股價 (USD)", min_value=1.0, value=10.0, step=5.0)

    run_live = st.button("🔄 立即抓取最新美股數據重跑（約 1～2 分鐘）", type="primary", width="stretch")

    if run_live:
        progress = st.progress(0, text="正在讀取美股成分股清單...")
        try:
            tickers, universe_map = get_us_universe(universe_choice)
            progress.progress(15, text=f"已取得 {len(tickers)} 檔美股，開始下載近 2 年日線資料...")
            history = download_price_history(tickers + ["SPY"], period="2y", batch_size=120)
            progress.progress(70, text=f"下載完成（{len(history)} 檔），套用 8 條趨勢模板計算 RS 與 VCP...")
            new_df = screen_minervini(
                history=history,
                universe_map=universe_map,
                min_rs=float(min_rs),
                min_price=float(min_price),
                min_dollar_vol=10_000_000.0,
                min_sma200_months=int(min_sma200_months),
                min_pct_above_low=float(min_above_low),
                max_pct_from_high=float(max_below_high),
            )
            progress.progress(85, text="正在抓取前 10 檔最新基本面與季度財報...")
            new_df_reset = new_df.reset_index()
            new_top10 = enrich_fundamentals(new_df.head(10)) if not new_df.empty else []

            st.session_state["screened_df"] = new_df_reset
            st.session_state["top10_enriched"] = new_top10

            # Persist locally if filesystem is writable
            try:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                new_df.to_csv(CSV_PATH, encoding="utf-8-sig")
                with open(TOP10_JSON_PATH, "w", encoding="utf-8") as f:
                    json.dump(new_top10, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

            progress.progress(100, text="掃描完成！")
            st.success(f"完成掃描！共有 {len(new_df_reset)} 檔通過你的 Minervini 條件（{datetime.now().strftime('%H:%M:%S')}）。")
        except Exception as exc:
            st.error(f"掃描過程發生錯誤：{exc}")

df_all: pd.DataFrame = st.session_state["screened_df"]

if df_all.empty:
    st.warning("目前尚未有選股資料，請點開上方「⚙️ 調整選股條件 / 立即重跑最新美股掃描」執行首次掃描。")
    st.stop()

# Client-side instant filtering based on current sliders
df_filtered = df_all[
    (df_all["RS_Rating"] >= min_rs)
    & (df_all["SMA200_Up_Months"] >= min_sma200_months)
    & (df_all["Pct_Above_52W_Low"] >= min_above_low)
    & (df_all["Pct_From_52W_High"] >= -max_below_high)
    & (df_all["Price"] >= min_price)
].copy()

# --- Summary KPIs ---
as_of = str(df_all["AsOfDate"].iloc[0]) if "AsOfDate" in df_all.columns else "-"
k1, k2, k3, k4 = st.columns(4)
k1.metric("通過條件家數", f"{len(df_filtered)} 檔")
k2.metric("最高 RS 領導股", f"{df_filtered.iloc[0]['Ticker']} ({df_filtered.iloc[0]['RS_Rating']})" if not df_filtered.empty else "-")
vcp_tight_df = df_filtered[
    (df_filtered["Range_10D_Pct"] <= 14.0)
    & (df_filtered["Ext_Above_SMA50_Pct"] <= 12.0)
    & (df_filtered["Vol_DryUp_10v50"] <= 1.05)
]
k3.metric("⭐ VCP 緊湊候選", f"{len(vcp_tight_df)} 檔")
k4.metric("收盤基準日", as_of)

# --- Main Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 選股清單",
    "📈 VCP 圖表＋停損",
    "📋 Top 10 深度報告",
    "🤖 Gemini AI 助手",
])

# ==================== TAB 1: SCREENER TABLE ====================
with tab1:
    view_mode = st.radio(
        "檢視篩選",
        options=["Top 10 領導股", "⭐ VCP 緊湊候選", "全部通過清單"],
        horizontal=True,
    )

    if view_mode == "Top 10 領導股":
        show_df = df_filtered.head(10)
    elif view_mode == "⭐ VCP 緊湊候選":
        show_df = vcp_tight_df
        st.caption("自動篩選：近 10 日振幅 ≤ 14%、距 50MA 乖離 ≤ 12%、量縮比 ≤ 1.05x（較接近低風險 VCP 右側買點）")
    else:
        show_df = df_filtered

    cols_to_show = [
        c
        for c in [
            "Ticker",
            "Price",
            "RS_Rating",
            "Ret_3M_Pct",
            "Ret_12M_Pct",
            "SMA200_Up_Months",
            "Pct_From_52W_High",
            "Ext_Above_SMA50_Pct",
            "Range_10D_Pct",
            "Vol_DryUp_10v50",
            "ATR_14D_Pct",
        ]
        if c in show_df.columns
    ]

    rename_map = {
        "Ticker": "代號",
        "Price": "股價($)",
        "RS_Rating": "RS",
        "Ret_3M_Pct": "3M%",
        "Ret_12M_Pct": "12M%",
        "SMA200_Up_Months": "200MA升(月)",
        "Pct_From_52W_High": "距新高%",
        "Ext_Above_SMA50_Pct": "距50MA%",
        "Range_10D_Pct": "10D振幅%",
        "Vol_DryUp_10v50": "量縮比",
        "ATR_14D_Pct": "ATR%",
    }

    st.dataframe(
        show_df[cols_to_show].rename(columns=rename_map),
        width="stretch",
        hide_index=True,
    )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ 下載完整 CSV 清單",
            data=df_filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"minervini_screen_{as_of}.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        if st.button("📋 顯示 Top 10 摘要（可貼去手機 Gemini App）", width="stretch"):
            st.session_state["show_top10_prompt"] = not st.session_state.get("show_top10_prompt", False)

    if st.session_state.get("show_top10_prompt") and not df_filtered.empty:
        st.code(build_copyable_gemini_prompt(df_filtered), language="text")

# ==================== TAB 2: VCP CHART & RISK CALCULATOR ====================
with tab2:
    if df_filtered.empty:
        st.info("目前篩選條件下沒有符合的股票，請放寬條件。")
    else:
        ticker_options = df_filtered["Ticker"].tolist()
        col_sel, col_per = st.columns([2, 1])
        with col_sel:
            selected_ticker = st.selectbox("選擇個股檢視 VCP 圖表與基本面", ticker_options, index=0)
        with col_per:
            chart_period = st.selectbox("K 線區間", ["6mo", "1y", "2y"], index=1)

        row_sel = df_filtered[df_filtered["Ticker"] == selected_ticker].iloc[0]

        with st.spinner(f"載入 {selected_ticker} K 線圖中..."):
            hist_df = fetch_single_stock_chart_data(selected_ticker, period=chart_period)

        if not hist_df.empty:
            fig = plot_vcp_chart(hist_df, selected_ticker, high_52w=float(row_sel["High_52W"]))
            st.plotly_chart(fig, width="stretch")
        else:
            st.warning(f"暫無法取得 {selected_ticker} K 線資料。")

        # Quick Technical Diagnostics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("RS / 12M漲幅", f"{row_sel['RS_Rating']} / +{row_sel['Ret_12M_Pct']}%")
        m2.metric("距 52W 高點", f"{row_sel['Pct_From_52W_High']}%")
        m3.metric("10D 振幅 / 量縮比", f"{row_sel['Range_10D_Pct']}% / {row_sel['Vol_DryUp_10v50']}x")
        m4.metric("距 50MA 乖離 / ATR", f"+{row_sel['Ext_Above_SMA50_Pct']}% / {row_sel['ATR_14D_Pct']}%")

        # Fundamentals Snapshot
        st.subheader(f"📊 {selected_ticker} 基本面快照")
        top10_map = {item["Ticker"]: item for item in st.session_state.get("top10_enriched", [])}
        fund = top10_map.get(selected_ticker) or fetch_single_stock_fundamentals(selected_ticker)

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("市值 (B)", f"${fund.get('MarketCap_B')}B" if fund.get("MarketCap_B") else "-")
        f2.metric("前瞻 P/E", f"{fund.get('Forward_PE')}x" if fund.get("Forward_PE") else "-")
        f3.metric("營收年增 YoY", f"{fund.get('Revenue_Growth_YoY_Pct')}%" if fund.get("Revenue_Growth_YoY_Pct") is not None else "-")
        f4.metric("毛利率 / 營益率", f"{fund.get('Gross_Margin_Pct') or '-'}% / {fund.get('Operating_Margin_Pct') or '-'}%")
        st.caption(
            f"公司：{fund.get('Name', selected_ticker)} ｜ 板塊：{fund.get('Sector', '-')} / {fund.get('Industry', '-')} "
            f"｜ ROE：{fund.get('ROE_Pct') or '-'}% ｜ 空單比例：{fund.get('Short_Pct_Float') or '-'}%"
        )

        # Minervini Position Sizing & Stop-Loss Calculator
        st.subheader("🛡️ Minervini 風險控管與倉位計算機")
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            acct_size = st.number_input("帳戶總資金 (USD)", min_value=1000.0, value=50000.0, step=5000.0)
        with rc2:
            risk_pct = st.number_input("單筆最大虧損 (%)", min_value=0.25, max_value=5.0, value=1.25, step=0.25)
        with rc3:
            entry_price = st.number_input(
                "預計進場價 ($)",
                min_value=1.0,
                value=float(row_sel["Price"]),
                step=0.5,
            )
        with rc4:
            default_stop = round(float(row_sel["Price"]) * 0.93, 2)
            stop_price = st.number_input(
                "停損價 ($)",
                min_value=0.1,
                max_value=max(0.2, entry_price - 0.01),
                value=min(default_stop, max(0.2, entry_price - 0.01)),
                step=0.5,
            )

        risk_per_share = entry_price - stop_price
        stop_dist_pct = (risk_per_share / entry_price) * 100.0
        max_dollar_risk = acct_size * (risk_pct / 100.0)
        shares = int(max_dollar_risk // risk_per_share) if risk_per_share > 0 else 0
        pos_value = shares * entry_price
        pos_weight = (pos_value / acct_size) * 100.0
        target_2r = entry_price + 2 * risk_per_share
        target_3r = entry_price + 3 * risk_per_share

        o1, o2, o3, o4 = st.columns(4)
        o1.metric("建議股數", f"{shares} 股")
        o2.metric("投入金額 / 倉位比重", f"${pos_value:,.0f} ({pos_weight:.1f}%)")
        o3.metric("停損幅度 / 最大虧損", f"-{stop_dist_pct:.1f}% / -${max_dollar_risk:,.0f}")
        o4.metric("2R / 3R 目標價", f"${target_2r:.2f} / ${target_3r:.2f}")

        if stop_dist_pct > 8.0:
            st.warning("⚠️ 停損幅度大於 Minervini 建議上限（7%～8%），建議等待更緊湊的 VCP 進場點或縮小部位。")

# ==================== TAB 3: TOP 10 DEEP REPORT ====================
with tab3:
    report_text = st.session_state.get("report_md", "")
    charts_dir = OUTPUT_DIR / "charts"
    if report_text:
        # Render markdown and inline local K-line PNG images cleanly in Streamlit
        import re

        img_pattern = re.compile(r"^!\[(.*?)\]\((charts/.*?\.png)\)\s*$")
        buffer_lines: List[str] = []
        for line in report_text.splitlines():
            m = img_pattern.match(line.strip())
            if m:
                if buffer_lines:
                    st.markdown("\n".join(buffer_lines))
                    buffer_lines = []
                caption, rel_path = m.group(1), m.group(2)
                img_file = OUTPUT_DIR / rel_path
                if img_file.exists():
                    st.image(str(img_file), caption=caption, width="stretch")
            else:
                buffer_lines.append(line)
        if buffer_lines:
            st.markdown("\n".join(buffer_lines))
    else:
        st.info("尚未載入 Top 10 深度分析報告（output/minervini_top10_report.md）。你可以到「🤖 Gemini AI 助手」即時生成！")

# ==================== TAB 4: GEMINI AI ANALYST ====================
with tab4:
    st.subheader("🤖 Gemini AI 個股深度分析與對話")
    api_key = get_gemini_api_key()

    with st.expander("🔑 Gemini API 設定（雲端部署時建議填在 Streamlit Secrets）", expanded=not bool(api_key)):
        entered_key = st.text_input(
            "輸入 Gemini API Key（免費申請：aistudio.google.com）",
            type="password",
            value=st.session_state.get("user_gemini_api_key", ""),
        )
        if entered_key:
            st.session_state["user_gemini_api_key"] = entered_key
            api_key = entered_key.strip()

        model_choice = st.selectbox(
            "選擇 Gemini 模型",
            options=["gemini-2.5-flash", "gemini-2.5-pro"],
            index=0,
        )
        use_web_search = st.checkbox("啟用 Google 搜尋聯網（抓最新財報與催化劑新聞）", value=True)

    ai_ticker = st.selectbox(
        "選擇想深度分析的股票",
        options=df_filtered["Ticker"].tolist() if not df_filtered.empty else ["MRNA"],
        key="ai_ticker_select",
    )

    b1, b2 = st.columns(2)
    with b1:
        gen_single = st.button(f"⚡ 用 Gemini 即時分析 {ai_ticker}", type="primary", width="stretch")
    with b2:
        gen_top10 = st.button("⚡ 用 Gemini 總結目前 Top 10 盤勢", width="stretch")

    if gen_single or gen_top10:
        target_prompt = build_copyable_gemini_prompt(
            df_filtered, ticker=ai_ticker if gen_single else None
        )
        if not api_key:
            st.info("尚未輸入 Gemini API Key！你可以直接複製下面整理好的數據 Prompt，貼到你手機免費版 Gemini App：")
            st.code(target_prompt, language="text")
        else:
            with st.spinner("Gemini 正在聯網分析中..."):
                try:
                    ans = call_gemini(
                        target_prompt,
                        api_key=api_key,
                        model_name=model_choice,
                        use_search=use_web_search,
                    )
                    st.session_state["chat_history"].append(
                        {"role": "user", "content": f"請分析 {ai_ticker}" if gen_single else "請總結目前 Top 10 強勢股"}
                    )
                    st.session_state["chat_history"].append({"role": "assistant", "content": ans})
                except Exception as exc:
                    st.error(f"呼叫 Gemini API 失敗：{exc}")

    # Free-form chat with context
    user_q = st.chat_input("直接追問任何選股問題（例如：比較 HAE 同 CROX 邊隻比較適合而家買？）")
    if user_q:
        if not api_key:
            st.warning("請先在上方填入 Gemini API Key，或先點選上方按鈕複製 Prompt 到手機 Gemini App。")
        else:
            context_table = build_copyable_gemini_prompt(df_filtered)
            full_prompt = (
                f"你是一位精通 Mark Minervini SEPA 交易法的專業美股分析師。\n"
                f"以下是目前最新美股選股資料：\n{context_table}\n\n"
                f"使用者提問：{user_q}\n"
                "請以繁體中文精準回答，必要時結合最新公開財報與新聞。"
            )
            st.session_state["chat_history"].append({"role": "user", "content": user_q})
            with st.spinner("Gemini 思考中..."):
                try:
                    ans = call_gemini(
                        full_prompt,
                        api_key=api_key,
                        model_name=model_choice,
                        use_search=use_web_search,
                    )
                    st.session_state["chat_history"].append({"role": "assistant", "content": ans})
                except Exception as exc:
                    st.session_state["chat_history"].append({"role": "assistant", "content": f"錯誤：{exc}"})

    for msg in st.session_state.get("chat_history", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
