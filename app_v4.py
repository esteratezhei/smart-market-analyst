import pandas as pd
import requests
import streamlit as st

from market_data import (
    aggregate_complete_utc_weeks,
    calculate_indicators,
    parse_kraken_ohlc_payload,
    validate_ohlcv,
)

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
    response = requests.get(
        SOURCE_URL,
        params={"pair": "XBTUSD", "interval": interval},
        headers={"User-Agent": "SmartMarketAnalyst/4.0"},
        timeout=20,
    )
    response.raise_for_status()
    return parse_kraken_ohlc_payload(response.json())


@st.cache_data(ttl=300, show_spinner=False)
def fetch_weekly() -> pd.DataFrame:
    return aggregate_complete_utc_weeks(fetch_ohlc(1440))


timeframe_label = st.selectbox("تایم‌فریم", list(TIMEFRAMES), index=1)
timeframe = TIMEFRAMES[timeframe_label]

with st.spinner("دریافت و کنترل کندل‌های بیت‌کوین از Kraken..."):
    try:
        raw = fetch_weekly() if timeframe_label == "هفتگی" else fetch_ohlc(timeframe["source_interval"])
        errors, warnings = validate_ohlcv(raw, timeframe["minutes"])

        st.subheader("سلامت و کیفیت داده")
        st.caption(
            "منبع: Kraken Spot OHLC | جفت‌ارز: XBT/USD | "
            "کندل در حال تشکیل حذف شده است؛ کندل هفتگی از داده روزانه کامل ساخته می‌شود."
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

            data = calculate_indicators(raw)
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
    "API عمومی Kraken فقط تاریخچه محدود اخیر را می‌دهد و بارگذاری آرشیو تاریخی هنوز پیاده‌سازی نشده است؛ "
    "بنابراین داده فعلی برای نتیجه‌گیری چرخه‌ای بلندمدت یا بک‌تست چندساله کافی نیست. "
    "درصد احتمال تا زمان اعتبارسنجی تاریخی نمایش داده نخواهد شد."
)
st.caption("نسخه ۴ آزمایشی — داده عمومی؛ بدون توصیه سرمایه‌گذاری")
