
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="تحلیلگر هوشمند بازار", layout="wide")

st.title("تحلیلگر هوشمند بازار")
st.caption("نسخه آزمایشی ۲ - دریافت داده از CoinGecko")

assets = {
    "بیت کوین": "bitcoin",
    "اتریوم": "ethereum",
    "سولانا": "solana",
    "چین لینک": "chainlink",
    "آوه": "aave",
    "بایننس کوین": "binancecoin",
    "تائو": "bittensor",
    "هایپرلیکویید": "hyperliquid"
}

col1, col2 = st.columns(2)

with col1:
    asset_name = st.selectbox("انتخاب دارایی", list(assets.keys()))

with col2:
    timeframe = st.selectbox("تایم فریم", ["1h", "4h", "1d", "1w"], index=2)

days_map = {"1h": 30, "4h": 90, "1d": 365, "1w": 365}
days = days_map[timeframe]

@st.cache_data(ttl=300)
def get_market_data(coin_id, days):
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    response = requests.get(
        url,
        params={"vs_currency": "usd", "days": days},
        headers={"accept": "application/json"},
        timeout=30
    )
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame({
        "time": [x[0] for x in data["prices"]],
        "price": [x[1] for x in data["prices"]],
        "volume": [x[1] for x in data["total_volumes"]]
    })

    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df = df.set_index("time").sort_index()

    if timeframe == "4h":
        df = df.resample("4h").agg({
            "price": "last",
            "volume": "sum"
        }).dropna()
    elif timeframe == "1d":
        df = df.resample("1D").agg({
            "price": "last",
            "volume": "sum"
        }).dropna()
    elif timeframe == "1w":
        df = df.resample("1W").agg({
            "price": "last",
            "volume": "sum"
        }).dropna()

    return df.dropna()

try:
    with st.spinner("در حال دریافت اطلاعات بازار..."):
        df = get_market_data(assets[asset_name], days)

    if df.empty or len(df) < 30:
        st.warning("اطلاعات کافی برای تحلیل دریافت نشد.")
        st.stop()

    df["EMA20"] = df["price"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["price"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["price"].ewm(span=200, adjust=False).mean()

    delta = df["price"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 0.0000001)
    df["RSI"] = 100 - (100 / (1 + rs))

    latest = df.iloc[-1]
    previous = df.iloc[-2]
    change = ((latest["price"] / previous["price"]) - 1) * 100

    st.subheader(asset_name)

    a, b, c = st.columns(3)
    a.metric("قیمت فعلی", f"${latest['price']:,.4f}", f"{change:.2f}%")
    b.metric("RSI", f"{latest['RSI']:.2f}")
    c.metric("حجم معاملات", f"${latest['volume']:,.0f}")

    st.subheader("نمودار قیمت و میانگین‌های متحرک")
    st.line_chart(df[["price", "EMA20", "EMA50", "EMA200"]])

    st.subheader("تحلیل تکنیکال")
    if latest["price"] > latest["EMA20"] > latest["EMA50"]:
        st.success("روند کوتاه‌مدت: صعودی")
    elif latest["price"] < latest["EMA20"] < latest["EMA50"]:
        st.warning("روند کوتاه‌مدت: نزولی")
    else:
        st.info("روند کوتاه‌مدت: خنثی یا نامشخص")

    if latest["RSI"] >= 70:
        st.warning("RSI: محدوده اشباع خرید")
    elif latest["RSI"] <= 30:
        st.success("RSI: محدوده اشباع فروش")
    else:
        st.info("RSI: محدوده میانی")

    st.subheader("آخرین اطلاعات")
    st.dataframe(df.tail(10), use_container_width=True)

except Exception as e:
    st.error("دریافت اطلاعات بازار ناموفق بود.")
    st.write("جزئیات خطا:", str(e))
    st.info("چند دقیقه بعد دوباره امتحان کنید؛ ممکن است سرویس داده محدودیت موقت داشته باشد.")

st.caption("این نسخه آزمایشی است و پیش‌بینی قطعی کف و سقف بازار ارائه نمی‌دهد.")
