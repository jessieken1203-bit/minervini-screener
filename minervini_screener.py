"""
Mark Minervini SEPA Trend Template Stock Screener (US Equities)
===============================================================
Implements all 8 Trend Template criteria from Mark Minervini's
"Trade Like a Stock Market Wizard" (《超級績效：金融怪傑交易之道》):

1. Current price > 150-day SMA and 200-day SMA
2. 150-day SMA > 200-day SMA
3. 200-day SMA trending up for at least 1 month (21 trading days; 4-5+ months preferred)
4. 50-day SMA > 150-day SMA and 200-day SMA
5. Current price > 50-day SMA
6. Current price >= 30% above 52-week low
7. Current price within 25% of 52-week high
8. IBD-style Relative Strength (RS) Rating >= 70 (80-90+ preferred)

Plus auxiliary VCP / tightness diagnostics (10d range %, volume dry-up ratio,
200MA uptrend duration in months) and fundamental enrichment for top candidates.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def normalize_ticker(symbol: str) -> str:
    """Convert exchange symbol conventions (e.g. BRK.B) to Yahoo Finance format (BRK-B)."""
    return symbol.strip().upper().replace(".", "-")


def fetch_wiki_table_symbols(url: str, candidate_cols: Tuple[str, ...]) -> List[str]:
    """Fetch ticker symbols from a Wikipedia constituents table."""
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    for table in tables:
        cols_lower = {str(c).strip().lower(): c for c in table.columns}
        for col_name in candidate_cols:
            if col_name.lower() in cols_lower:
                raw = table[cols_lower[col_name.lower()]].dropna().astype(str).tolist()
                cleaned = [
                    normalize_ticker(s)
                    for s in raw
                    if s.strip() and len(s.strip()) <= 8 and " " not in s.strip()
                ]
                if len(cleaned) >= 50:
                    return cleaned
    raise ValueError(f"Could not find ticker column {candidate_cols} in {url}")


def get_us_universe(universe: str = "sp1000") -> Tuple[List[str], Dict[str, str]]:
    """
    Build a liquid US stock universe.
    Options:
      - sp500: S&P 500 (~500 stocks)
      - sp400: S&P 400 MidCap (~400 stocks)
      - ndx100: Nasdaq-100 (~100 stocks)
      - sp500_ndx: S&P 500 + Nasdaq-100 (~520 stocks)
      - sp1000: S&P 500 + S&P 400 MidCap (~900 stocks)
    """
    sources: List[Tuple[str, str, Tuple[str, ...]]] = []
    if universe in ("sp500", "sp500_ndx", "sp1000"):
        sources.append((
            "S&P 500",
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            ("Symbol", "Ticker"),
        ))
    if universe in ("ndx100", "sp500_ndx"):
        sources.append((
            "Nasdaq-100",
            "https://en.wikipedia.org/wiki/Nasdaq-100",
            ("Ticker", "Symbol"),
        ))
    if universe in ("sp400", "sp1000"):
        sources.append((
            "S&P 400",
            "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
            ("Symbol", "Ticker"),
        ))

    ticker_set: Dict[str, str] = {}
    for label, url, cols in sources:
        try:
            syms = fetch_wiki_table_symbols(url, cols)
            print(f"  [Universe] Loaded {len(syms):>4d} tickers from {label}")
            for s in syms:
                if s in ticker_set:
                    ticker_set[s] += f", {label}"
                else:
                    ticker_set[s] = label
        except Exception as exc:
            print(f"  [Warning] Failed loading {label}: {exc}", file=sys.stderr)

    if not ticker_set:
        raise RuntimeError("Failed to load any ticker universe.")

    tickers = sorted(ticker_set.keys())
    return tickers, ticker_set


def download_price_history(
    tickers: List[str],
    period: str = "2y",
    batch_size: int = 120,
) -> Dict[str, pd.DataFrame]:
    """Download daily OHLCV history in batches using yfinance."""
    history: Dict[str, pd.DataFrame] = {}
    total = len(tickers)

    for start in range(0, total, batch_size):
        batch = tickers[start : start + batch_size]
        end = min(start + batch_size, total)
        print(f"  [Download] Batch {start + 1}-{end} / {total} ...", flush=True)
        try:
            data = yf.download(
                tickers=batch,
                period=period,
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=True,
            )
        except Exception as exc:
            print(f"  [Warning] Batch {start + 1}-{end} failed: {exc}", file=sys.stderr)
            continue

        if data is None or data.empty:
            continue

        if len(batch) == 1:
            sym = batch[0]
            df = data.dropna(subset=["Close"]).copy()
            if not df.empty:
                history[sym] = df
        else:
            available = set(data.columns.get_level_values(0))
            for sym in batch:
                if sym not in available:
                    continue
                df = data[sym].dropna(subset=["Close"]).copy()
                if not df.empty:
                    history[sym] = df

        time.sleep(0.3)

    return history


def compute_rs_raw(close: pd.Series) -> Optional[float]:
    """
    IBD-style weighted Relative Strength score:
      40% * 3-month return (63d) + 20% * 6-month (126d)
    + 20% * 9-month (189d)      + 20% * 12-month (252d)
    """
    if len(close) < 253:
        return None

    c_now = float(close.iloc[-1])
    c_3m = float(close.iloc[-64])
    c_6m = float(close.iloc[-127])
    c_9m = float(close.iloc[-190])
    c_12m = float(close.iloc[-253])

    if min(c_3m, c_6m, c_9m, c_12m) <= 0:
        return None

    r_3m = c_now / c_3m - 1.0
    r_6m = c_now / c_6m - 1.0
    r_9m = c_now / c_9m - 1.0
    r_12m = c_now / c_12m - 1.0
    return 0.40 * r_3m + 0.20 * r_6m + 0.20 * r_9m + 0.20 * r_12m


def calc_sma200_uptrend_months(sma200: pd.Series) -> Tuple[bool, int]:
    """
    Determine whether the 200-day SMA has been trending up for at least 1 month
    (21 trading days) and estimate consecutive months of uptrend (up to 6 months).
    """
    valid = sma200.dropna()
    if len(valid) < 22:
        return False, 0

    # Strict 1-month uptrend check:
    # Today > 21d ago AND Today > 10d ago > 21d ago AND at least 75% of daily steps positive
    recent_21 = valid.iloc[-22:]
    diffs = recent_21.diff().dropna()
    up_ratio = float((diffs > 0).mean())
    is_up_1m = bool(
        valid.iloc[-1] > valid.iloc[-22]
        and valid.iloc[-1] > valid.iloc[-11] > valid.iloc[-22]
        and up_ratio >= 0.70
    )

    if not is_up_1m:
        return False, 0

    months = 1
    for m in range(2, 7):
        lookback = m * 21
        if len(valid) <= lookback:
            break
        seg = valid.iloc[-(lookback + 1) : -((m - 1) * 21)]
        if len(seg) < 10:
            break
        seg_diffs = seg.diff().dropna()
        if seg.iloc[-1] > seg.iloc[0] and float((seg_diffs > 0).mean()) >= 0.65:
            months = m
        else:
            break

    return True, months


def screen_minervini(
    history: Dict[str, pd.DataFrame],
    universe_map: Dict[str, str],
    min_rs: float = 70.0,
    min_price: float = 10.0,
    min_dollar_vol: float = 10_000_000.0,
    min_sma200_months: int = 1,
    min_pct_above_low: float = 30.0,
    max_pct_from_high: float = 25.0,
) -> pd.DataFrame:
    """Apply all 8 Mark Minervini Trend Template criteria across downloaded stocks."""
    # Step 1: Compute IBD-style RS raw score for the entire universe
    rs_raw_map: Dict[str, float] = {}
    for sym, df in history.items():
        if sym == "SPY":
            continue
        score = compute_rs_raw(df["Close"])
        if score is not None and np.isfinite(score):
            rs_raw_map[sym] = score

    if not rs_raw_map:
        return pd.DataFrame()

    rs_series = pd.Series(rs_raw_map)
    # Percentile rank scaled 1 to 99 (IBD convention)
    rs_ratings = (rs_series.rank(pct=True) * 98.0 + 1.0).round(1)

    spy_12m_ret = None
    if "SPY" in history and len(history["SPY"]) >= 253:
        spy_c = history["SPY"]["Close"]
        spy_12m_ret = float(spy_c.iloc[-1] / spy_c.iloc[-253] - 1.0)

    rows = []
    for sym, df in history.items():
        if sym == "SPY" or sym not in rs_ratings:
            continue
        if len(df) < 260:
            continue

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        sma50 = close.rolling(50).mean()
        sma150 = close.rolling(150).mean()
        sma200 = close.rolling(200).mean()

        if pd.isna(sma200.iloc[-1]) or pd.isna(sma150.iloc[-1]) or pd.isna(sma50.iloc[-1]):
            continue

        price = float(close.iloc[-1])
        ma50 = float(sma50.iloc[-1])
        ma150 = float(sma150.iloc[-1])
        ma200 = float(sma200.iloc[-1])

        # Liquidity / price hygiene filter
        avg_vol_50 = float(volume.tail(50).mean())
        avg_dollar_vol_50 = price * avg_vol_50
        if price < min_price or avg_dollar_vol_50 < min_dollar_vol:
            continue

        # 52-week (252 trading days) high and low
        high_52w = float(high.tail(252).max())
        low_52w = float(low.tail(252).min())
        if low_52w <= 0 or high_52w <= 0:
            continue

        pct_above_52w_low = (price / low_52w - 1.0) * 100.0
        pct_from_52w_high = (price / high_52w - 1.0) * 100.0  # <= 0%

        # 200-day SMA uptrend check
        sma200_up_1m, sma200_up_months = calc_sma200_uptrend_months(sma200)

        rs_rating = float(rs_ratings[sym])
        rs_raw = float(rs_raw_map[sym])

        # --- The 8 Minervini Trend Template Rules ---
        cond1 = (price > ma150) and (price > ma200)
        cond2 = ma150 > ma200
        cond3 = sma200_up_1m and (sma200_up_months >= min_sma200_months)
        cond4 = (ma50 > ma150) and (ma50 > ma200)
        cond5 = price > ma50
        cond6 = price >= (1.0 + min_pct_above_low / 100.0) * low_52w
        cond7 = price >= (1.0 - max_pct_from_high / 100.0) * high_52w
        cond8 = rs_rating >= min_rs

        if not all([cond1, cond2, cond3, cond4, cond5, cond6, cond7, cond8]):
            continue

        # Auxiliary VCP / technical diagnostics
        ret_3m = (price / float(close.iloc[-64]) - 1.0) * 100.0
        ret_6m = (price / float(close.iloc[-127]) - 1.0) * 100.0
        ret_12m = (price / float(close.iloc[-253]) - 1.0) * 100.0

        # 10-day & 20-day price range % (lower = tighter consolidation)
        range_10d_pct = (
            (float(high.tail(10).max()) - float(low.tail(10).min())) / price * 100.0
        )
        range_20d_pct = (
            (float(high.tail(20).max()) - float(low.tail(20).min())) / price * 100.0
        )
        range_50d_pct = (
            (float(high.tail(50).max()) - float(low.tail(50).min())) / price * 100.0
        )

        # Volume dry-up ratio: 10d avg vol / 50d avg vol (< 0.85 suggests dry-up)
        avg_vol_10 = float(volume.tail(10).mean())
        vol_dryup_ratio = avg_vol_10 / avg_vol_50 if avg_vol_50 > 0 else np.nan

        # Extension above 50-day SMA (watch for overextension vs tight near pivot)
        ext_above_ma50_pct = (price / ma50 - 1.0) * 100.0

        # 14-day ATR %
        prev_close = close.shift(1)
        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr_14_pct = float(tr.tail(14).mean()) / price * 100.0

        rows.append(
            {
                "Ticker": sym,
                "Index": universe_map.get(sym, ""),
                "AsOfDate": str(df.index[-1].date()),
                "Price": round(price, 2),
                "RS_Rating": rs_rating,
                "RS_Raw_Pct": round(rs_raw * 100.0, 2),
                "Ret_3M_Pct": round(ret_3m, 2),
                "Ret_6M_Pct": round(ret_6m, 2),
                "Ret_12M_Pct": round(ret_12m, 2),
                "Alpha_vs_SPY_12M": (
                    round(ret_12m - spy_12m_ret * 100.0, 2)
                    if spy_12m_ret is not None
                    else None
                ),
                "SMA50": round(ma50, 2),
                "SMA150": round(ma150, 2),
                "SMA200": round(ma200, 2),
                "SMA200_Up_Months": sma200_up_months,
                "High_52W": round(high_52w, 2),
                "Low_52W": round(low_52w, 2),
                "Pct_From_52W_High": round(pct_from_52w_high, 2),
                "Pct_Above_52W_Low": round(pct_above_52w_low, 2),
                "Ext_Above_SMA50_Pct": round(ext_above_ma50_pct, 2),
                "Range_10D_Pct": round(range_10d_pct, 2),
                "Range_20D_Pct": round(range_20d_pct, 2),
                "Range_50D_Pct": round(range_50d_pct, 2),
                "Vol_DryUp_10v50": round(vol_dryup_ratio, 2),
                "ATR_14D_Pct": round(atr_14_pct, 2),
                "Avg_Vol_50D": int(avg_vol_50),
                "Avg_Dollar_Vol_M": round(avg_dollar_vol_50 / 1e6, 1),
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Rank by RS Rating (and raw RS score), breaking ties by closer to 52W high
    result = result.sort_values(
        by=["RS_Rating", "RS_Raw_Pct", "Pct_From_52W_High"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    result.index = result.index + 1
    result.index.name = "Rank"
    return result


def enrich_fundamentals(df_top: pd.DataFrame) -> List[Dict]:
    """Fetch fundamental & quarterly financial snapshots from Yahoo Finance for top stocks."""
    enriched: List[Dict] = []
    for rank, row in df_top.iterrows():
        sym = row["Ticker"]
        print(f"  [Fundamentals] Fetching {sym} (#{rank}) ...", flush=True)
        record = row.to_dict()
        record["Rank"] = int(rank)

        try:
            tk = yf.Ticker(sym)
            info = tk.info or {}
            record["Name"] = info.get("shortName") or info.get("longName") or sym
            record["Sector"] = info.get("sector")
            record["Industry"] = info.get("industry")
            record["MarketCap_B"] = (
                round(info["marketCap"] / 1e9, 2) if info.get("marketCap") else None
            )
            record["Trailing_PE"] = (
                round(info["trailingPE"], 2) if info.get("trailingPE") else None
            )
            record["Forward_PE"] = (
                round(info["forwardPE"], 2) if info.get("forwardPE") else None
            )
            record["PEG_Ratio"] = info.get("pegRatio")
            record["Price_To_Sales"] = (
                round(info["priceToSalesTrailing12Months"], 2)
                if info.get("priceToSalesTrailing12Months")
                else None
            )
            record["Revenue_Growth_YoY_Pct"] = (
                round(info["revenueGrowth"] * 100.0, 2)
                if info.get("revenueGrowth") is not None
                else None
            )
            record["Earnings_Growth_YoY_Pct"] = (
                round(info["earningsGrowth"] * 100.0, 2)
                if info.get("earningsGrowth") is not None
                else None
            )
            record["Gross_Margin_Pct"] = (
                round(info["grossMargins"] * 100.0, 2)
                if info.get("grossMargins") is not None
                else None
            )
            record["Operating_Margin_Pct"] = (
                round(info["operatingMargins"] * 100.0, 2)
                if info.get("operatingMargins") is not None
                else None
            )
            record["Profit_Margin_Pct"] = (
                round(info["profitMargins"] * 100.0, 2)
                if info.get("profitMargins") is not None
                else None
            )
            record["ROE_Pct"] = (
                round(info["returnOnEquity"] * 100.0, 2)
                if info.get("returnOnEquity") is not None
                else None
            )
            record["Debt_To_Equity"] = info.get("debtToEquity")
            record["Free_Cash_Flow_B"] = (
                round(info["freeCashflow"] / 1e9, 2)
                if info.get("freeCashflow")
                else None
            )
            record["Analyst_Target_Mean"] = info.get("targetMeanPrice")
            record["Recommendation"] = info.get("recommendationKey")
            record["Short_Pct_Float"] = (
                round(info["shortPercentOfFloat"] * 100.0, 2)
                if info.get("shortPercentOfFloat") is not None
                else None
            )

            # Recent quarterly revenue & net income (up to 4 quarters)
            q_fin = tk.quarterly_income_stmt
            quarterly_summary = []
            if q_fin is not None and not q_fin.empty:
                cols = list(q_fin.columns)[:5]
                for dt in cols:
                    q_entry = {"QuarterEnd": str(pd.Timestamp(dt).date())}
                    for key, label in [
                        ("Total Revenue", "Revenue_M"),
                        ("Net Income", "NetIncome_M"),
                        ("Operating Income", "OpIncome_M"),
                        ("Diluted EPS", "DilutedEPS"),
                    ]:
                        if key in q_fin.index and pd.notna(q_fin.loc[key, dt]):
                            val = float(q_fin.loc[key, dt])
                            q_entry[label] = (
                                round(val, 2)
                                if key == "Diluted EPS"
                                else round(val / 1e6, 1)
                            )
                    quarterly_summary.append(q_entry)
            record["Recent_Quarters"] = quarterly_summary
        except Exception as exc:
            record["Fundamentals_Error"] = str(exc)

        enriched.append(record)
        time.sleep(0.25)

    return enriched


def generate_kline_chart(
    ticker: str,
    df: pd.DataFrame,
    out_path: Path,
    rank: Optional[int] = None,
    rs_rating: Optional[float] = None,
    high_52w: Optional[float] = None,
    lookback_days: int = 160,
) -> bool:
    """Generate a clean dark-theme daily K-line (candlestick) + 50/150/200MA + Volume PNG chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if df is None or df.empty or len(df) < 30:
        return False

    data = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    data["SMA50"] = data["Close"].rolling(50).mean()
    data["SMA150"] = data["Close"].rolling(150).mean()
    data["SMA200"] = data["Close"].rolling(200).mean()
    data["Vol50"] = data["Volume"].rolling(50).mean()

    plot_df = data.tail(lookback_days).copy()
    n = len(plot_df)
    x = np.arange(n)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.0),
        dpi=140,
        gridspec_kw={"height_ratios": [3.3, 1.0], "hspace": 0.06},
        sharex=True,
    )
    bg_color = "#0E1117"
    panel_color = "#131722"
    grid_color = "#262C3A"
    text_color = "#E6EDF3"

    fig.patch.set_facecolor(bg_color)
    for ax in (ax1, ax2):
        ax.set_facecolor(panel_color)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.5, alpha=0.7)
        ax.tick_params(colors=text_color, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    # Candlesticks
    up_color = "#22C55E"
    down_color = "#EF4444"
    opens = plot_df["Open"].to_numpy(dtype=float)
    highs = plot_df["High"].to_numpy(dtype=float)
    lows = plot_df["Low"].to_numpy(dtype=float)
    closes = plot_df["Close"].to_numpy(dtype=float)
    vols = plot_df["Volume"].to_numpy(dtype=float)

    bar_w = 0.62
    for i in range(n):
        c_col = up_color if closes[i] >= opens[i] else down_color
        ax1.vlines(x[i], lows[i], highs[i], color=c_col, linewidth=0.95, zorder=2)
        body_bottom = min(opens[i], closes[i])
        body_h = max(abs(closes[i] - opens[i]), (highs[i] - lows[i]) * 0.015 + 1e-4)
        ax1.add_patch(
            Rectangle(
                (x[i] - bar_w / 2.0, body_bottom),
                bar_w,
                body_h,
                facecolor=c_col,
                edgecolor=c_col,
                linewidth=0.6,
                zorder=3,
            )
        )

    # Moving averages
    for col, color, label in [
        ("SMA50", "#F59E0B", "50MA"),
        ("SMA150", "#38BDF8", "150MA"),
        ("SMA200", "#A855F7", "200MA"),
    ]:
        vals = plot_df[col].to_numpy(dtype=float)
        if np.isfinite(vals).any():
            ax1.plot(x, vals, color=color, linewidth=1.45, label=label, zorder=4)

    # 52-week high reference line (potential Pivot)
    pivot_val = high_52w if high_52w else float(data["High"].tail(252).max())
    ax1.axhline(
        pivot_val,
        color="#94A3B8",
        linestyle=":",
        linewidth=1.1,
        label=f"52W High (${pivot_val:.2f})",
        zorder=2,
    )

    last_close = closes[-1]
    ax1.annotate(
        f"${last_close:.2f}",
        xy=(n - 1, last_close),
        xytext=(5, 0),
        textcoords="offset points",
        color="#FFFFFF",
        fontsize=8.5,
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#2563EB", ec="none"),
    )

    # Volume bars + 50D avg volume
    vol_colors = [up_color if closes[i] >= opens[i] else down_color for i in range(n)]
    ax2.bar(x, vols / 1e6, width=0.65, color=vol_colors, alpha=0.65, zorder=2)
    vol50 = plot_df["Vol50"].to_numpy(dtype=float) / 1e6
    if np.isfinite(vol50).any():
        ax2.plot(x, vol50, color="#E2E8F0", linewidth=1.1, label="50D Avg Vol", zorder=3)

    # X-axis date ticks
    tick_step = max(1, n // 8)
    tick_idx = list(range(0, n, tick_step))
    if tick_idx[-1] != n - 1:
        tick_idx.append(n - 1)
    tick_labels = [plot_df.index[i].strftime("%Y-%m-%d") for i in tick_idx]
    ax2.set_xticks(tick_idx)
    ax2.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=8)

    # Title & legends
    rank_str = f"#{rank} " if rank is not None else ""
    rs_str = f" | RS {rs_rating:.1f}" if rs_rating is not None else ""
    as_of = plot_df.index[-1].strftime("%Y-%m-%d")
    ax1.set_title(
        f"{rank_str}{ticker} Daily K-Line & Minervini Trend Template{rs_str} (As of {as_of})",
        color=text_color,
        fontsize=11.5,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax1.set_ylabel("Price (USD)", color=text_color, fontsize=9)
    ax2.set_ylabel("Vol (M)", color=text_color, fontsize=9)
    ax1.legend(
        loc="upper left",
        facecolor="#161B22",
        edgecolor=grid_color,
        labelcolor=text_color,
        fontsize=8,
        ncol=4,
    )
    ax2.legend(
        loc="upper left",
        facecolor="#161B22",
        edgecolor=grid_color,
        labelcolor=text_color,
        fontsize=7.5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=bg_color, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_top_charts(
    top_df: pd.DataFrame,
    charts_dir: Path,
    history: Optional[Dict[str, pd.DataFrame]] = None,
) -> List[str]:
    """Generate K-line PNG charts for all rows in top_df."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []
    for idx, (rank_idx, row) in enumerate(top_df.iterrows(), start=1):
        sym = str(row["Ticker"])
        rank_num = int(row["Rank"]) if "Rank" in row and pd.notna(row["Rank"]) else idx
        df = history.get(sym) if history and sym in history else None
        if df is None or df.empty:
            raw = yf.download(
                tickers=sym,
                period="2y",
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                df = raw
        out_file = charts_dir / f"{sym}_kline.png"
        ok = generate_kline_chart(
            ticker=sym,
            df=df,
            out_path=out_file,
            rank=rank_num,
            rs_rating=float(row["RS_Rating"]) if "RS_Rating" in row and pd.notna(row["RS_Rating"]) else None,
            high_52w=float(row["High_52W"]) if "High_52W" in row and pd.notna(row["High_52W"]) else None,
        )
        if ok:
            print(f"  [Chart] Saved {out_file}")
            generated.append(str(out_file))
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mark Minervini SEPA Trend Template US Stock Screener"
    )
    parser.add_argument(
        "--universe",
        choices=["sp500", "sp400", "ndx100", "sp500_ndx", "sp1000"],
        default="sp1000",
        help="US equity universe (default: sp1000 = S&P 500 + S&P 400 MidCap)",
    )
    parser.add_argument(
        "--min-rs",
        type=float,
        default=70.0,
        help="Minimum IBD-style RS Rating (default: 70)",
    )
    parser.add_argument(
        "--min-sma200-months",
        type=int,
        default=1,
        help="Minimum months of 200-day SMA uptrend (default: 1; ideal: 4-5)",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=10.0,
        help="Minimum share price in USD (default: 10)",
    )
    parser.add_argument(
        "--min-dollar-vol",
        type=float,
        default=10_000_000.0,
        help="Minimum 50-day average daily dollar volume in USD (default: 10M)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top stocks to enrich with fundamentals (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory to write CSV/JSON results (default: output)",
    )
    parser.add_argument(
        "--charts",
        action="store_true",
        default=True,
        help="Generate daily K-line PNG charts for Top N stocks (default: enabled)",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Disable K-line chart generation",
    )
    parser.add_argument(
        "--charts-only",
        action="store_true",
        help="Generate K-line charts from existing output/minervini_passed_all.csv without full rescan",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "charts"

    if args.charts_only:
        csv_path = out_dir / "minervini_passed_all.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Cannot run --charts-only: {csv_path} not found.")
        cached_df = pd.read_csv(csv_path).head(args.top_n)
        print(f"Generating K-line charts for Top {len(cached_df)} stocks from {csv_path}...")
        generate_top_charts(cached_df, charts_dir)
        return

    print("=" * 72)
    print("Mark Minervini Trend Template Screener (US Stocks)")
    print(f"Run Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(
        f"Config  : universe={args.universe}, min_rs={args.min_rs}, "
        f"min_sma200_months={args.min_sma200_months}, min_price=${args.min_price}"
    )
    print("=" * 72)

    tickers, universe_map = get_us_universe(args.universe)
    print(f"Total unique tickers to scan: {len(tickers)} (+ SPY benchmark)\n")

    history = download_price_history(tickers + ["SPY"], period="2y")
    print(f"\nDownloaded valid price history for {len(history)} symbols.")

    passed_df = screen_minervini(
        history=history,
        universe_map=universe_map,
        min_rs=args.min_rs,
        min_price=args.min_price,
        min_dollar_vol=args.min_dollar_vol,
        min_sma200_months=args.min_sma200_months,
    )

    print(f"\nStocks passing all 8 Minervini Trend Template rules: {len(passed_df)}")
    if passed_df.empty:
        print("No stocks matched all criteria.")
        return

    csv_path = out_dir / "minervini_passed_all.csv"
    passed_df.to_csv(csv_path, encoding="utf-8-sig")
    print(f"Saved full screened list to: {csv_path}")

    display_cols = [
        "Ticker",
        "Price",
        "RS_Rating",
        "Ret_3M_Pct",
        "Ret_12M_Pct",
        "SMA200_Up_Months",
        "Pct_From_52W_High",
        "Pct_Above_52W_Low",
        "Range_10D_Pct",
        "Vol_DryUp_10v50",
    ]
    print(f"\nTop {min(20, len(passed_df))} Leaders by RS Rating:")
    print(passed_df[display_cols].head(20).to_string())

    top_df = passed_df.head(args.top_n)
    print(f"\nEnriching fundamentals for Top {len(top_df)} stocks...")
    enriched_top = enrich_fundamentals(top_df)

    json_path = out_dir / f"minervini_top{args.top_n}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(enriched_top, f, ensure_ascii=False, indent=2)
    print(f"Saved Top {len(top_df)} enriched data to: {json_path}")

    if args.charts and not args.no_charts:
        print(f"\nGenerating K-line PNG charts for Top {len(top_df)} stocks...")
        generate_top_charts(top_df, charts_dir, history=history)


if __name__ == "__main__":
    main()
