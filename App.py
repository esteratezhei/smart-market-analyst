
import streamlit as st
import pandas as pd
import requests

st.set_page_config(
    page_title="تحلیلگر هوشمند بازار",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
html, body, [class*="css"] {
    direction: rtl;
    text-align: right;
}
</style>
""", unsafe_allow_html=True)

st.title("تحلیلگر هوشمند بازار")
st.caption("نسخه آزمایشی ۱ - موتور داده و تحلیل تکنیکال")

symbols = {
    "بیت کوین": "BTCUSDT",
    "اتریوم": "ETHUSDT",
    "سولانا": "SOLUSDT",
    "چین لینک": "LINKUSDT",
    "آوه": "AAVEUSDT",
    "بایننس کوین": "BNBUSDT",
    "تائو": "TAOUSDT",
    "هایپرلیکویید": "HYPEUSDT"
}

col1, col2 = st.columns(2)

with col1:
    name = st.selectbox("انتخاب دارایی", list(symbols.keys()))

with col2:
    interval = st.selectbox(
        "تایم فریم",
        ["1h", "4h", "1d", "1w"],
        index=2
    )

symbol = symbols[name]

@st.cache_data(ttl=300)
def get_market_data(symbol, interval):
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": 300
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame(data, columns=[
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "buy_volume", "buy_quote",
        "ignore"
    ])

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col])

    df["time"] = pd.to_datetime(df["time"], unit="ms")

    return df

try:
    df = get_market_data(symbol, interval)

    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    df["EMA200"] = df["close"].ewm(
        span=200, adjust=False
    ).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

    latest = df.iloc[-1]

    st.subheader(f"وضعیت {name}")

    a, b, c = st.columns(3)

    a.metric("قیمت فعلی", f"{latest['close']:,.4f} USDT")
    b.metric("RSI", f"{latest['RSI']:.2f}")
    c.metric("حجم معاملات", f"{latest['volume']:,.2f}")

    st.subheader("نمودار قیمت و میانگین‌ها")

    chart = df.set_index("time")[
        ["close", "EMA20", "EMA50", "EMA200"]
    ]

    st.line_chart(chart)

    st.subheader("وضعیت تکنیکال")

    if latest["close"] > latest["EMA20"] > latest["EMA50"]:
        st.success("روند کوتاه‌مدت صعودی است.")

    elif latest["close"] < latest["EMA20"] < latest["EMA50"]:
        st.error("روند کوتاه‌مدت نزولی است.")

    else:
        st.warning("روند کوتاه‌مدت فاقد جهت مشخص است.")

    if latest["RSI"] >= 70:
        st.warning("RSI در محدوده اشباع خرید است.")

    elif latest["RSI"] <= 30:
        st.warning("RSI در محدوده اشباع فروش است.")

    else:
        st.info("RSI در محدوده میانی قرار دارد.")

    st.subheader("آخرین اطلاعات بازار")

    st.dataframe(
        df.tail(10).sort_values(
            "time", ascending=False
        ),
        use_container_width=True
    )

except Exception as e:
    st.error("دریافت اطلاعات بازار ناموفق بود.")
    st.caption(f"جزئیات خطا: {e}")

st.caption(
    "این نسخه آزمایشی است و هنوز پیش‌بینی کف و سقف انجام نمی‌دهد."
)
