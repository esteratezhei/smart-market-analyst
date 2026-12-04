
import streamlit as st
import pandas as pd
import requests

st.set_page_config(
    page_title="تحلیلگر هوشمند بازار",
    page_icon="📊",
    layout="wide"
)

st.title("تحلیلگر هوشمند بازار")
st.caption("نسخه ۳ | تحلیل تکنیکال چندابزاری")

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
    timeframe = st.selectbox(
        "تایم‌فریم",
        ["1h", "4h", "1d", "1w"],
        index=2
    )

days_map = {
    "1h": 30,
    "4h": 90,
    "1d": 365,
    "1w": 365
}

@st.cache_data(ttl=300)
def get_market_data(coin_id, days, selected_timeframe):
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

    if selected_timeframe == "4h":
        df = df.resample("4h").agg({
            "price": "last",
            "volume": "sum"
        }).dropna()

    elif selected_timeframe == "1d":
        df = df.resample("1D").agg({
            "price": "last",
            "volume": "sum"
        }).dropna()

    elif selected_timeframe == "1w":
        df = df.resample("1W").agg({
            "price": "last",
            "volume": "sum"
        }).dropna()

    return df.dropna()


def calculate_indicators(df):
    df = df.copy()

    for period in [20, 50, 100, 200]:
        df[f"EMA{period}"] = df["price"].ewm(
            span=period, adjust=False
        ).mean()

    df["SMA200"] = df["price"].rolling(200).mean()

    delta = df["price"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, 0.0000001)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["price"].ewm(span=12, adjust=False).mean()
    ema26 = df["price"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    df["TR"] = df["price"].diff().abs()
    df["ATR"] = df["TR"].rolling(14).mean()

    return df


def find_support_resistance(df):
    recent = df["price"].tail(120)

    supports = []
    resistances = []

    for i in range(2, len(recent) - 2):
        value = recent.iloc[i]
        window = recent.iloc[i-2:i+3]

        if value == window.min():
            supports.append(value)

        if value == window.max():
            resistances.append(value)

    current = recent.iloc[-1]

    supports = sorted(
        [x for x in supports if x < current],
        reverse=True
    )

    resistances = sorted(
        [x for x in resistances if x > current]
    )

    return supports[:3], resistances[:3]


def calculate_fibonacci(df):
    recent = df["price"].tail(120)
    low = recent.min()
    high = recent.max()

    if high <= low:
        return {}

    diff = high - low

    return {
        "23.6%": high - diff * 0.236,
        "38.2%": high - diff * 0.382,
        "50%": high - diff * 0.500,
        "61.8%": high - diff * 0.618,
        "78.6%": high - diff * 0.786
    }


def dow_trend(df):
    price = df["price"].tail(60)

    highs = []
    lows = []

    for i in range(2, len(price) - 2):
        window = price.iloc[i-2:i+3]
        value = price.iloc[i]

        if value == window.max():
            highs.append(value)

        if value == window.min():
            lows.append(value)

    if len(highs) < 2 or len(lows) < 2:
        return "داده کافی برای تشخیص روند داو وجود ندارد"

    higher_high = highs[-1] > highs[-2]
    higher_low = lows[-1] > lows[-2]
    lower_high = highs[-1] < highs[-2]
    lower_low = lows[-1] < lows[-2]

    if higher_high and higher_low:
        return "صعودی: سقف‌ها و کف‌های بالاتر"

    if lower_high and lower_low:
        return "نزولی: سقف‌ها و کف‌های پایین‌تر"

    return "خنثی یا در حال تغییر روند"


def approximate_elliott(df):
    price = df["price"].tail(100)
    pivots = []

    for i in range(2, len(price) - 2):
        window = price.iloc[i-2:i+3]
        value = price.iloc[i]

        if value == window.max() or value == window.min():
            if not pivots or value != pivots[-1]:
                pivots.append(value)

    if len(pivots) < 5:
        return "نقاط چرخش کافی برای شمارش تقریبی وجود ندارد"

    last = pivots[-6:]

    if last[-1] > last[-2] and last[-2] < last[-3]:
        return "حرکت اخیر نوسانی است؛ شمارش موج نیازمند بررسی بیشتر است"

    return "ساختار موجی نیازمند تأیید با تایم‌فریم بالاتر است"


def scenario_analysis(latest):
    score = 0

    if latest["price"] > latest["EMA20"]:
        score += 1
    else:
        score -= 1

    if latest["EMA20"] > latest["EMA50"]:
        score += 1
    else:
        score -= 1

    if latest["MACD"] > latest["MACD_signal"]:
        score += 1
    else:
        score -= 1

    if latest["RSI"] > 50:
        score += 1
    else:
        score -= 1

    bullish = max(20, min(80, 50 + score * 7))
    bearish = 100 - bullish

    return bullish, bearish


try:
    with st.spinner("در حال دریافت و تحلیل اطلاعات بازار..."):
        df = get_market_data(
            assets[asset_name],
            days_map[timeframe],
            timeframe
        )

    if df.empty or len(df) < 30:
        st.warning("اطلاعات کافی برای تحلیل دریافت نشد.")
        st.stop()

    df = calculate_indicators(df)
    latest = df.iloc[-1]
    previous = df.iloc[-2]

    change = (
        (latest["price"] / previous["price"]) - 1
    ) * 100

    st.subheader(f"تحلیل {asset_name}")

    a, b, c, d = st.columns(4)

    a.metric("قیمت", f"${latest['price']:,.4f}", f"{change:.2f}%")
    b.metric("RSI", f"{latest['RSI']:.2f}")
    c.metric("MACD", f"{latest['MACD']:.4f}")
    d.metric("حجم معاملات", f"${latest['volume']:,.0f}")

    st.divider()

    st.subheader("۱. نمودار و میانگین‌های متحرک")

    st.line_chart(
        df[[
            "price", "EMA20", "EMA50",
            "EMA100", "EMA200", "SMA200"
        ]]
    )

    st.subheader("۲. وضعیت روند")

    if latest["price"] > latest["EMA20"] > latest["EMA50"]:
        st.success("روند کوتاه‌مدت: صعودی")
    elif latest["price"] < latest["EMA20"] < latest["EMA50"]:
        st.warning("روند کوتاه‌مدت: نزولی")
    else:
        st.info("روند کوتاه‌مدت: خنثی یا نامشخص")

    st.write("**نظریه داو:**", dow_trend(df))

    st.subheader("۳. حمایت و مقاومت")

    supports, resistances = find_support_resistance(df)

    col_s, col_r = st.columns(2)

    with col_s:
        st.write("**حمایت‌های احتمالی**")
        if supports:
            for level in supports:
                st.write(f"${level:,.4f}")
        else:
            st.write("حمایت مشخصی پیدا نشد.")

    with col_r:
        st.write("**مقاومت‌های احتمالی**")
        if resistances:
            for level in resistances:
                st.write(f"${level:,.4f}")
        else:
            st.write("مقاومت مشخصی پیدا نشد.")

    st.subheader("۴. فیبوناچی")

    fib = calculate_fibonacci(df)

    fib_df = pd.DataFrame(
        list(fib.items()),
        columns=["سطح", "قیمت"]
    )

    fib_df["قیمت"] = fib_df["قیمت"].map(
        lambda x: f"${x:,.4f}"
    )

    st.dataframe(fib_df, use_container_width=True)

    st.subheader("۵. شاخص‌های مومنتوم")

    rsi = latest["RSI"]

    if rsi >= 70:
        st.warning("RSI: اشباع خرید")
    elif rsi <= 30:
        st.success("RSI: اشباع فروش")
    else:
        st.info("RSI: محدوده میانی")

    if latest["MACD"] > latest["MACD_signal"]:
        st.success("MACD: وضعیت مثبت")
    else:
        st.warning("MACD: وضعیت منفی")

    st.subheader("۶. بررسی تقریبی امواج الیوت")
    st.write(approximate_elliott(df))

    st.subheader("۷. سناریوهای احتمالی")

    bullish, bearish = scenario_analysis(latest)

    col_bull, col_bear = st.columns(2)

    col_bull.metric("سناریوی صعودی", f"{bullish}%")
    col_bear.metric("سناریوی نزولی", f"{bearish}%")

    st.caption(
        "این درصدها امتیازدهی الگوریتمی بر اساس چند شاخص هستند؛ "
        "احتمال آماری کالیبره‌شده یا تضمین پیش‌بینی نیستند."
    )

    st.subheader("۸. اطلاعات اخیر بازار")
    st.dataframe(
        df.tail(15),
        use_container_width=True
    )

    if "forecast_log" not in st.session_state:
        st.session_state.forecast_log = []

    if st.button("ثبت پیش‌بینی فعلی"):
        st.session_state.forecast_log.append({
            "زمان ثبت": str(pd.Timestamp.now()),
            "دارایی": asset_name,
            "تایم‌فریم": timeframe,
            "قیمت ثبت": float(latest["price"]),
            "سناریوی صعودی": bullish,
            "سناریوی نزولی": bearish
        })
        st.success("پیش‌بینی در نشست فعلی ثبت شد.")

    if st.session_state.forecast_log:
        st.subheader("۹. دفتر ثبت پیش‌بینی‌ها")
        st.dataframe(
            pd.DataFrame(st.session_state.forecast_log),
            use_container_width=True
        )

    st.caption(
        "منبع داده: CoinGecko | نسخه آزمایشی ۳. "
        "داده‌ها ممکن است با تأخیر یا محدودیت همراه باشند. "
        "این ابزار به‌تنهایی مبنای تصمیم مالی نیست."
    )

except Exception as e:
    st.error("دریافت یا تحلیل اطلاعات با خطا مواجه شد.")
    st.write("جزئیات خطا:", str(e))
    st.info("چند دقیقه بعد دوباره امتحان کنید.")
