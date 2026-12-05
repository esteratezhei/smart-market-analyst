import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="تحلیلگر هوشمند بازار | نسخه ۴", page_icon="📊", layout="wide")
st.title("تحلیلگر هوشمند بازار")
st.caption("نسخه ۴ | زیرساخت داده معتبر بیت‌کوین — بدون سیگنال‌سازی تأییدنشده")

SOURCE_URL = "https://api.kraken.com/0/public/OHLC"
INTERVALS = {"4 ساعته": 240, "روزانه": 1440, "هفتگی": 10080}

@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlc(interval: int) -> pd.DataFrame:
    response = requests.get(
        SOURCE_URL,
        params={"pair": "XBTUSD", "interval": interval},
        headers={"User-Agent": "SmartMarketAnalyst/4.0"},
        timeout=20
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError("; ".join(payload["error"]))
    result = payload.get("result", {})
    pair_keys = [key for key in result if key != "last"]
    if not pair_keys:
        raise RuntimeError("پاسخ منبع داده فاقد کندل معتبر است.")
    rows = result[pair_keys[0]]
    if len(rows) < 5:
        raise RuntimeError("تعداد کندل‌های دریافتی کافی نیست.")

    columns = ["timestamp", "open", "high", "low", "close", "vwap", "volume", "trades"]
    df = pd.DataFrame(rows, columns=columns)
    df["time"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    for col in ["open", "high", "low", "close", "vwap", "volume", "trades"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    # Kraken's final OHLC row is the currently forming candle; exclude it.
    if len(df) > 1:
        df = df.iloc[:-1]
    return df[["open", "high", "low", "close", "volume", "trades"]].dropna()

def validate_data(df: pd.DataFrame, interval: int) -> list:
    problems = []
    if len(df) < 210:
        problems.append(f"برای ارزیابی میانگین‌های بلندمدت فقط {len(df)} کندل موجود است؛ حداقل ۲۱۰ کندل مطلوب است.")
    if df.empty:
        return problems + ["داده‌ای دریافت نشد."]
    if (df[["open", "high", "low", "close", "volume"]] < 0).any().any():
        problems.append("مقادیر منفی در داده‌ها مشاهده شد.")
    if (df["close"] <= 0).any():
        problems.append("قیمت بسته‌شدن نامعتبر مشاهده شد.")
    if (df["high"] < df[["open", "low", "close"]].max(axis=1)).any():
        problems.append("ناسازگاری در مقادیر سقف کندل مشاهده شد.")
    if (df["low"] > df[["open", "high", "close"]].min(axis=1)).any():
        problems.append("ناسازگاری در مقادیر کف کندل مشاهده شد.")
    if df.index.has_duplicates:
        problems.append("زمان‌های تکراری در داده وجود دارد.")
    if len(df) > 1:
        expected = pd.Timedelta(minutes=interval)
        gaps = df.index.to_series().diff().dropna()
        if (gaps > expected * 2.5).any():
            problems.append("در توالی زمانی کندل‌ها شکاف غیرعادی وجود دارد.")
    return problems

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    for period in (20, 50, 100, 200):
        out[f"EMA{period}"] = close.ewm(span=period, adjust=False).mean()
    out["SMA200"] = close.rolling(200, min_periods=200).mean()

    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    out["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()

    previous = close.shift(1)
    true_range = pd.concat([
        out["high"] - out["low"],
        (out["high"] - previous).abs(),
        (out["low"] - previous).abs()
    ], axis=1).max(axis=1)
    out["ATR14"] = true_range.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    out["Volume_SMA20"] = out["volume"].rolling(20).mean()
    out["Relative_Volume"] = out["volume"] / out["Volume_SMA20"].replace(0, float("nan"))
    return out

timeframe_label = st.selectbox("تایم‌فریم", list(INTERVALS.keys()), index=1)
interval = INTERVALS[timeframe_label]

with st.spinner("دریافت کندل‌های بیت‌کوین از Kraken..."):
    try:
        raw = fetch_ohlc(interval)
        if raw.empty:
            raise RuntimeError("پس از حذف کندل در حال تشکیل، داده بسته‌شده‌ای باقی نماند.")
        issues = validate_data(raw, interval)
        data = add_indicators(raw)
        st.success("داده از منبع عمومی Kraken دریافت شد.")
        st.caption("منبع: Kraken Spot OHLC API | جفت‌ارز: XBT/USD | آخرین کندل در حال تشکیل حذف شده است.")

        latest = data.iloc[-1]
        a, b, c, d = st.columns(4)
        a.metric("آخرین قیمت بسته‌شدن", f"${latest['close']:,.2f}")
        b.metric("RSI (14)", "ناموجود" if pd.isna(latest["RSI14"]) else f"{latest['RSI14']:.1f}")
        c.metric("EMA 20", f"${latest['EMA20']:,.2f}")
        d.metric("حجم نسبت به میانگین ۲۰", "ناموجود" if pd.isna(latest["Relative_Volume"]) else f"{latest['Relative_Volume']:.2f}x")

        st.subheader("وضعیت کیفیت داده")
        if issues:
            for issue in issues:
                st.warning(issue)
        else:
            st.success("کنترل‌های اولیه کیفیت داده بدون خطای شناخته‌شده گذشتند.")

        st.caption(f"تعداد کندل بسته‌شده: {len(data):,} | آخرین زمان کندل: {data.index[-1].strftime('%Y-%m-%d %H:%M UTC')}")
        st.subheader("قیمت و میانگین‌های متحرک")
        chart = data[["close", "EMA20", "EMA50", "EMA100", "EMA200", "SMA200"]].rename(columns={
            "close": "قیمت", "EMA20": "EMA 20", "EMA50": "EMA 50",
            "EMA100": "EMA 100", "EMA200": "EMA 200", "SMA200": "SMA 200"
        })
        st.line_chart(chart)
        st.subheader("حجم معاملات")
        st.bar_chart(data[["volume"]].rename(columns={"volume": "حجم"}))
        st.subheader("اطلاعات فنی")
        st.dataframe(data.tail(12).sort_index(ascending=False), use_container_width=True)
        st.info("این نسخه فعلاً فقط زیرساخت داده و شاخص‌های پایه را می‌سازد. تا پیش از آزمون تاریخی و اعتبارسنجی، هیچ سیگنال خرید/فروش یا درصد احتمال ساختگی نمایش داده نمی‌شود.")
    except Exception as exc:
        st.error("دریافت یا پردازش داده ناموفق بود.")
        st.code(str(exc))
        st.warning("تا رفع خطای منبع داده، هیچ تحلیل یا سیگنالی صادر نمی‌شود.")

st.divider()
st.caption("نسخه ۴ آزمایشی — داده عمومی؛ بدون توصیه سرمایه‌گذاری")
