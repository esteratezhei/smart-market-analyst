import math
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="تحلیلگر هوشمند بازار | نسخه ۴", page_icon="📊", layout="wide")
st.title("تحلیلگر هوشمند بازار")
st.caption("نسخه ۴ | زیرساخت داده بیت‌کوین — بدون سیگنال‌سازی تأییدنشده")

SOURCE_URL = "https://api.kraken.com/0/public/OHLC"
TIMEFRAMES = {
    "4 ساعته": {"source_interval": 240, "minutes": 240},
    "روزانه": {"source_interval": 1440, "minutes": 1440},
    "هفتگی": {"source_interval": 1440, "minutes": 10080},
}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlc(interval: int) -> pd.DataFrame:
    """Fetch Kraken OHLC rows and exclude its final, still-forming candle."""
    response = requests.get(
        SOURCE_URL,
        params={"pair": "XBTUSD", "interval": interval},
        headers={"User-Agent": "SmartMarketAnalyst/4.0"},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    errors = payload.get("error") or []
    if errors:
        raise RuntimeError("; ".join(errors))

    result = payload.get("result") or {}
    pair_keys = [key for key in result if key != "last"]
    if not pair_keys:
        raise RuntimeError("پاسخ Kraken فاقد داده جفت‌ارز درخواستی است.")

    rows = result[pair_keys[0]]
    if not isinstance(rows, list) or len(rows) < 3:
        raise RuntimeError("تعداد کندل‌های دریافتی کافی نیست.")

    columns = ["timestamp", "open", "high", "low", "close", "vwap", "volume", "trades"]
    df = pd.DataFrame(rows, columns=columns)
    df["time"] = pd.to_datetime(df["timestamp"], unit="s", utc=True, errors="coerce")
    for col in ["open", "high", "low", "close", "volume", "trades"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index("time").sort_index()

    # Kraken's final OHLC row is the currently forming candle.
    df = df.iloc[:-1]
    return df[["open", "high", "low", "close", "volume", "trades"]]


@st.cache_data(ttl=300, show_spinner=False)
def fetch_weekly() -> pd.DataFrame:
    """Build complete UTC Monday-Sunday candles from closed daily candles."""
    daily = fetch_ohlc(1440)
    if daily.empty:
        return daily

    week_start = daily.index.normalize() - pd.to_timedelta(daily.index.weekday, unit="D")
    grouped = daily.groupby(week_start).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        trades=("trades", "sum"),
    )
    now = pd.Timestamp.now(tz="UTC")
    # Keep only weeks whose full seven-day interval has ended.
    grouped = grouped.loc[(grouped.index + pd.Timedelta(days=7)) <= now]
    return grouped


def validate_data(df: pd.DataFrame, interval_minutes: int) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if df.empty:
        return ["داده بسته‌شده‌ای دریافت نشد."], warnings

    required = ["open", "high", "low", "close", "volume"]
    if not df.index.is_monotonic_increasing:
        errors.append("ترتیب زمانی کندل‌ها نامعتبر است.")
    if df.index.has_duplicates:
        errors.append("زمان تکراری در کندل‌ها وجود دارد.")
    if df[required].isna().any().any():
        errors.append("داده ناقص یا غیرعددی در OHLCV وجود دارد.")
    numeric_values = df[required].to_numpy(dtype=float)
    if not all(math.isfinite(float(value)) for value in numeric_values.ravel()):
        errors.append("مقدار نامتناهی یا غیرمعتبر در OHLCV وجود دارد.")

    if not errors:
        prices = df[["open", "high", "low", "close"]]
        if (prices <= 0).any().any():
            errors.append("قیمت صفر یا منفی مشاهده شد.")
        if (df["volume"] < 0).any():
            errors.append("حجم منفی مشاهده شد.")
        if (df["high"] < df[["open", "low", "close"]].max(axis=1)).any():
            errors.append("رابطه سقف کندل با سایر قیمت‌ها ناسازگار است.")
        if (df["low"] > df[["open", "high", "close"]].min(axis=1)).any():
            errors.append("رابطه کف کندل با سایر قیمت‌ها ناسازگار است.")

    if len(df) < 210:
        warnings.append(
            f"فقط {len(df)} کندل موجود است؛ میانگین‌های ۲۰۰ دوره‌ای و تحلیل بلندمدت ممکن است کامل نباشند."
        )

    if len(df) > 1:
        expected = pd.Timedelta(minutes=interval_minutes)
        gaps = df.index.to_series().diff().dropna()
        if (gaps > expected * 2.5).any():
            warnings.append("شکاف زمانی بزرگ‌تر از حد انتظار در داده مشاهده شد.")

    last_close_time = df.index[-1] + pd.Timedelta(minutes=interval_minutes)
    age = pd.Timestamp.now(tz="UTC") - last_close_time
    if age > pd.Timedelta(minutes=interval_minutes * 2.5):
        warnings.append(f"آخرین کندل بسته‌شده قدیمی است؛ سن داده حدود {age} است.")

    return errors, warnings


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]

    for period in (20, 50, 100, 200):
        out[f"EMA{period}"] = close.ewm(span=period, adjust=False).mean()
    out["SMA200"] = close.rolling(200, min_periods=200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)
    out["RSI14"] = rsi

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()

    previous = close.shift(1)
    true_range = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - previous).abs(),
            (out["low"] - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["Volume_SMA20"] = out["volume"].rolling(20).mean()
    out["Relative_Volume"] = out["volume"] / out["Volume_SMA20"].replace(0, float("nan"))
    return out


timeframe_label = st.selectbox("تایم‌فریم", list(TIMEFRAMES), index=1)
timeframe = TIMEFRAMES[timeframe_label]

with st.spinner("دریافت و کنترل کندل‌های بیت‌کوین از Kraken..."):
    try:
        if timeframe_label == "هفتگی":
            raw = fetch_weekly()
        else:
            raw = fetch_ohlc(timeframe["source_interval"])

        errors, warnings = validate_data(raw, timeframe["minutes"])
        st.subheader("سلامت و کیفیت داده")
        st.caption(
            f"منبع: Kraken Spot OHLC | جفت‌ارز: XBT/USD | "
            f"آخرین کندل در حال تشکیل حذف شده است."
        )

        if errors:
            for issue in errors:
                st.error(issue)
            st.warning("به دلیل خطای کیفیت داده، محاسبه و نمایش شاخص‌ها متوقف شد.")
        else:
            for issue in warnings:
                st.warning(issue)
            if not warnings:
                st.success("کنترل‌های اولیه کیفیت داده بدون هشدار گذشتند.")

            data = add_indicators(raw)
            latest = data.iloc[-1]
            a, b, c, d = st.columns(4)
            a.metric("آخرین قیمت بسته‌شدن", f"${latest['close']:,.2f}")
            b.metric("RSI (14)", "ناموجود" if pd.isna(latest["RSI14"]) else f"{latest['RSI14']:.1f}")
            c.metric("EMA 20", f"${latest['EMA20']:,.2f}")
            d.metric(
                "حجم نسبت به میانگین ۲۰",
                "ناموجود" if pd.isna(latest["Relative_Volume"]) else f"{latest['Relative_Volume']:.2f}x",
            )

            st.caption(
                f"تعداد کندل کامل: {len(data):,} | "
                f"آخرین زمان کندل: {data.index[-1].strftime('%Y-%m-%d %H:%M UTC')}"
            )
            st.subheader("قیمت و میانگین‌های متحرک")
            chart = data[["close", "EMA20", "EMA50", "EMA100", "EMA200", "SMA200"]].rename(
                columns={
                    "close": "قیمت",
                    "EMA20": "EMA 20",
                    "EMA50": "EMA 50",
                    "EMA100": "EMA 100",
                    "EMA200": "EMA 200",
                    "SMA200": "SMA 200",
                }
            )
            st.line_chart(chart)
            st.subheader("حجم معاملات")
            st.bar_chart(data[["volume"]].rename(columns={"volume": "حجم"}))
            st.subheader("شاخص‌های محاسبه‌شده")
            st.dataframe(data.tail(12).sort_index(ascending=False), use_container_width=True)

    except Exception as exc:
        st.error("دریافت یا پردازش داده ناموفق بود.")
        st.code(str(exc))
        st.warning("تا رفع خطای منبع داده، هیچ تحلیل یا سیگنالی صادر نمی‌شود.")

st.info(
    "این نسخه هنوز موتور تشخیص کف/سقف، سیگنال خریدوفروش یا بک‌تست معتبر ندارد. "
    "درصد احتمال تا زمان اعتبارسنجی تاریخی نمایش داده نخواهد شد."
)
st.caption("نسخه ۴ آزمایشی — داده عمومی؛ بدون توصیه سرمایه‌گذاری")
