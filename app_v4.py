from pathlib import Path
import hashlib
import time
import uuid

import pandas as pd
import requests
import streamlit as st

from cycle_events import detect_structural_turns, summarize_turn_intervals
from analysis_journal import (
    append_analysis_record, empty_journal, load_journal_csv, serialize_journal_csv,
)
from decision_engine import build_decision_snapshot
from chart_patterns import detect_double_patterns
from triangle_patterns import detect_triangle_patterns
from head_shoulders import detect_head_shoulders
from liquidity_proxies import detect_liquidity_proxies
from candlestick_patterns import detect_candlestick_patterns
from macro_series import FRED_CSV_URL, parse_fred_macro_csv
from macro_calendar import (
    BLS_CALENDAR_URL, BLS_SCHEDULE_URL_TEMPLATE, FOMC_CALENDAR_URL,
    parse_bls_ics, parse_bls_schedule_html, parse_fomc_calendar,
)
from market_microstructure import (
    combine_microstructure_snapshot, parse_kraken_order_book, parse_kraken_recent_trades,
)
from historical_data import load_kraken_history_csv, reconcile_archive_with_live
from market_regime import classify_market_regime
from support_resistance import calculate_support_resistance
from fibonacci_analysis import calculate_fibonacci_context
from market_structure import detect_market_structure
from price_action import detect_price_action
from market_data import (
    aggregate_complete_utc_weeks,
    calculate_indicators,
    parse_kraken_ohlc_payload,
    validate_ohlcv,
)

st.set_page_config(page_title="تحلیلگر هوشمند بازار | نسخه ۴", page_icon="📊", layout="centered")
st.title("تحلیلگر هوشمند بازار")
st.caption("نسخه ۴ | زیرساخت داده بیت‌کوین — بدون سیگنال‌سازی تأییدنشده")

SOURCE_URL = "https://api.kraken.com/0/public/OHLC"
DATA_DIR = Path(__file__).resolve().parent / "data"

def request_with_retry(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: int = 15,
    attempts: int = 2,
):
    """Retry transient public-data failures without hiding a final error."""
    last_error = None
    for attempt in range(attempts):
        try:
            response = requests.get(
                url, params=params, headers=headers, timeout=timeout
            )
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise
            if attempt + 1 < attempts:
                time.sleep(1.0 * (attempt + 1))
    raise last_error


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bls_calendar() -> dict:
    now = pd.Timestamp.now(tz="UTC").to_pydatetime()
    try:
        response = request_with_retry(
            BLS_CALENDAR_URL,
            headers={"User-Agent": "SmartMarketAnalyst/4.0"},
            timeout=12,
        )
        return {
            "events": parse_bls_ics(response.text, now=now, days_ahead=45),
            "unavailable_months": [],
            "source_status": "complete",
        }
    except Exception as ics_error:
        # The official ICS feed can be blocked in hosted environments.
        # Use only published official monthly pages; never infer a missing month.
        start_month = pd.Timestamp(now.year, now.month, 1, tz="UTC")
        end_month = start_month + pd.Timedelta(days=45)
        cursor = start_month
        events: list[dict[str, str]] = []
        month_failures: list[str] = []
        while cursor <= end_month:
            url = BLS_SCHEDULE_URL_TEMPLATE.format(
                year=cursor.year, month=cursor.month
            )
            try:
                response = request_with_retry(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 SmartMarketAnalyst/4.0"},
                    timeout=8,
                )
                events.extend(
                    parse_bls_schedule_html(response.text, now=now, days_ahead=45)
                )
            except Exception as exc:
                month_failures.append(f"{cursor.year}-{cursor.month:02d}: {exc}")
            cursor = cursor + pd.DateOffset(months=1)
        unique = {
            (event["starts_at_utc"], event["title"]): event
            for event in events
        }
        if not unique:
            raise RuntimeError(
                f"No published upcoming BLS releases found. "
                f"ICS error: {ics_error}; monthly page errors: {month_failures}."
            )
        return {
            "events": sorted(unique.values(), key=lambda event: event["starts_at_utc"]),
            "unavailable_months": month_failures,
            "source_status": "partial" if month_failures else "complete",
        }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fred_macro_context() -> dict:
    response = request_with_retry(
        FRED_CSV_URL,
        headers={"User-Agent": "Mozilla/5.0 SmartMarketAnalyst/4.0"},
        timeout=20,
    )
    return parse_fred_macro_csv(
        response.text,
        now=pd.Timestamp.now(tz="UTC").to_pydatetime(),
    )


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_fomc_calendar() -> list[dict[str, str]]:
    response = requests.get(
        FOMC_CALENDAR_URL,
        headers={"User-Agent": "SmartMarketAnalyst/4.0"},
        timeout=20,
    )
    response.raise_for_status()
    return parse_fomc_calendar(
        response.text,
        now=pd.Timestamp.now(tz="UTC").to_pydatetime(),
        years_ahead=2,
    )


@st.cache_data(ttl=60, show_spinner=False)
def fetch_microstructure_snapshot() -> dict:
    # Respect Kraken's public market-data request cadence.
    time.sleep(1.05)
    depth_response = request_with_retry(
        "https://api.kraken.com/0/public/Depth",
        params={"pair": "XBTUSD", "count": 100},
        headers={"User-Agent": "SmartMarketAnalyst/4.0"},
        timeout=15,
    )
    time.sleep(1.05)
    trades_response = request_with_retry(
        "https://api.kraken.com/0/public/Trades",
        params={"pair": "XBTUSD"},
        headers={"User-Agent": "SmartMarketAnalyst/4.0"},
        timeout=15,
    )
    book = parse_kraken_order_book(depth_response.json())
    trades = parse_kraken_recent_trades(trades_response.json())
    return combine_microstructure_snapshot(
        book, trades, fetched_at=pd.Timestamp.now(tz="UTC").to_pydatetime()
    )


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlc(interval: int) -> pd.DataFrame:
    time.sleep(1.05)
    response = request_with_retry(
        SOURCE_URL,
        params={"pair": "XBTUSD", "interval": interval},
        headers={"User-Agent": "SmartMarketAnalyst/4.0"},
        timeout=20,
    )
    return parse_kraken_ohlc_payload(response.json())


@st.cache_data(show_spinner=False)
def load_archive(interval: int) -> pd.DataFrame:
    filename = "btc_4h.csv.gz" if interval == 240 else "btc_1d.csv.gz"
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Historical archive is missing: {filename}")
    return load_kraken_history_csv(path)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_combined(interval: int) -> tuple[pd.DataFrame, dict]:
    archive = load_archive(interval)
    live = fetch_ohlc(interval)
    return reconcile_archive_with_live(archive, live)


timeframe_col, refresh_col = st.columns([3, 1])
with timeframe_col:
    timeframe_label = st.selectbox(
        "تایم‌فریم", ["4 ساعته", "روزانه", "هفتگی"], index=1
    )
with refresh_col:
    if st.button(
        "تازه‌سازی",
        width="stretch",
        help="پاک‌کردن cache و دریافت دوباره داده‌ها از منابع عمومی",
    ):
        st.cache_data.clear()
        st.rerun()

with st.spinner("دریافت و کنترل کندل‌های بیت‌کوین از Kraken..."):
    try:
        raw_4h, diagnostics_4h = fetch_combined(240)
        raw_daily, diagnostics_daily = fetch_combined(1440)
        raw_weekly = aggregate_complete_utc_weeks(raw_daily)
        timeframe_data = {
            "4 ساعته": (raw_4h, diagnostics_4h, 240),
            "روزانه": (raw_daily, diagnostics_daily, 1440),
            "هفتگی": (raw_weekly, diagnostics_daily, 10080),
        }
        raw, diagnostics, selected_minutes = timeframe_data[timeframe_label]
        errors, warnings = validate_ohlcv(raw, selected_minutes)

        st.subheader("سلامت و کیفیت داده")
        st.caption(
            "منبع: آرشیو رسمی Kraken + API زنده Spot | جفت‌ارز: XBT/USD | "
            "کندل در حال تشکیل حذف شده و هم‌پوشانی آرشیو/API پیش از ادغام کنترل می‌شود؛ "
            "کندل هفتگی از داده روزانه ادغام‌شده ساخته می‌شود."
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

            st.caption(
                f"تطبیق آرشیو و API: {diagnostics['overlap_rows']:,} کندل مشترک | "
                f"بیشینه اختلاف قیمت: {diagnostics['max_absolute_overlap_error']:.3g} | "
                f"اختلاف حجم: {diagnostics['volume_mismatch_rows']} کندل، "
                f"اختلاف تعداد معاملات: {diagnostics['trade_count_mismatch_rows']} کندل | "
                f"تعداد کل پس از ادغام: {diagnostics['merged_rows']:,}"
            )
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

            with st.expander("شاخص‌های کلان آمریکا — آخرین داده منتشرشده", expanded=False):
                if st.toggle("بارگذاری شاخص‌های کلان", key="load_macro_context"):
                    try:
                        macro = fetch_fred_macro_context()
                        macro_ids = ["FEDFUNDS", "CPI_YOY", "UNRATE", "DGS2", "DTWEXBGS"]
                        labels = st.columns(5)
                        for column, series_id in zip(labels, macro_ids):
                            item = macro[series_id]
                            value = item["value"]
                            if value is None:
                                shown = "ناموجود"
                            elif item["unit"] == "%":
                                shown = f"{value:.2f}٪"
                            else:
                                shown = f"{value:.2f}"
                            status = "کهنه" if item["status"] == "stale" else (
                                "موجود" if item["status"] == "fresh" else "ناکافی"
                            )
                            column.metric(item["label"], shown, help=f"وضعیت: {status} | تاریخ مشاهده: {item['observation_date']}")
                        dates = [
                            f"{macro[k]['label']}: {macro[k]['observation_date'] or 'ناموجود'}"
                            for k in macro_ids
                        ]
                        st.caption(" | ".join(dates))
                        stale_items = [macro[k]["label"] for k in macro_ids if macro[k]["status"] == "stale"]
                        missing_items = [macro[k]["label"] for k in macro_ids if macro[k]["status"] == "unavailable"]
                        if stale_items:
                            st.warning("داده کهنه: " + "، ".join(stale_items))
                        if missing_items:
                            st.warning("داده در دسترس نیست: " + "، ".join(missing_items))
                        st.markdown(f"[منبع رسمی سری‌های FRED]({FRED_CSV_URL})")
                        st.caption(
                            "این مقادیر فقط زمینه کلان‌اند. تاریخ مشاهده با تاریخ انتشار یکسان نیست؛ "
                            "FRED ممکن است داده‌های تاریخی را بازبینی کند، بنابراین این سری‌ها "
                            "فعلاً وارد آموزش/آزمون تاریخی یا تولید سیگنال نشده‌اند."
                        )
                    except Exception as exc:
                        st.warning(f"سری‌های کلان FRED در دسترس نیستند: {exc}")
    
            with st.expander("تقویم رویدادهای مهم اقتصاد آمریکا", expanded=False):
                if st.toggle("بارگذاری تقویم اقتصادی", key="load_macro_calendar"):
                    try:
                        bls_result = fetch_bls_calendar()
                        upcoming_events = bls_result["events"]
                        if bls_result["source_status"] == "partial":
                            st.warning(
                                "پوشش تقویم BLS ناقص است؛ ماه‌های منتشرنشده یا در دسترس‌نبوده "
                                "نمایش داده نمی‌شوند."
                            )
                        if upcoming_events:
                            st.markdown("**انتشارهای BLS در ۴۵ روز آینده**")
                            for event in upcoming_events[:8]:
                                event_time = pd.Timestamp(event["starts_at_utc"]).strftime(
                                    "%Y-%m-%d %H:%M UTC"
                                )
                                st.write(f"{event['title']} — {event_time}")
                        else:
                            st.write("رویداد مهم BLS در ۴۵ روز آینده ثبت نشده است.")
                        st.markdown(f"[تقویم رسمی BLS]({BLS_CALENDAR_URL})")
                    except Exception as exc:
                        st.warning(f"تقویم BLS در دسترس نیست: {exc}")
    
                    try:
                        fomc_events = fetch_fomc_calendar()
                        if fomc_events:
                            st.markdown("**پنجره جلسات FOMC**")
                            for event in fomc_events[:4]:
                                status = " (موقت)" if event["tentative"] == "true" else ""
                                st.write(
                                    f"{event['start_date']} تا {event['end_date']}{status}"
                                )
                        else:
                            st.write("جلسه آتی FOMC در صفحه رسمی پیدا نشد.")
                        st.markdown(f"[تقویم رسمی FOMC]({FOMC_CALENDAR_URL})")
                    except Exception as exc:
                        st.warning(f"تقویم FOMC در دسترس نیست: {exc}")
    
                    st.caption(
                        "این تقویم‌ها فقط پنجره زمان رویداد را نشان می‌دهند؛ "
                        "زمان دقیق تصمیم در روز جلسه حدس زده نمی‌شود. "
                        "سری‌های جاری FRED فقط برای زمینه‌اند و به دلیل نبود vintage point-in-time "
                        "وارد بک‌تست یا سیگنال نمی‌شوند."
                    )
    
            structure = detect_market_structure(raw, left_bars=3, right_bars=3)
            regime = classify_market_regime(data, structure)
            high_points = structure.dropna(subset=["swing_high"])
            low_points = structure.dropna(subset=["swing_low"])
            events = structure[structure["structure_event"] != ""]
            latest_event = events.iloc[-1] if not events.empty else None

            st.subheader("ساختار بازارِ تأییدشده")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("رژیم بازار", regime["regime"])
            s2.metric(
                "آخرین شکست ساختار",
                "ثبت نشده" if latest_event is None else latest_event["structure_event"],
            )
            s3.metric(
                "آخرین سقف سوئینگ",
                "ناموجود" if high_points.empty else f"${high_points.iloc[-1]['swing_high']:,.2f}",
            )
            s4.metric(
                "آخرین کف سوئینگ",
                "ناموجود" if low_points.empty else f"${low_points.iloc[-1]['swing_low']:,.2f}",
            )
            if latest_event is not None:
                st.caption(
                    f"آخرین رویداد {latest_event['structure_event']} در "
                    f"{events.index[-1].strftime('%Y-%m-%d %H:%M UTC')} تأیید شده است."
                )
            st.caption("دلایل طبقه‌بندی: " + "؛ ".join(regime["reasons"]))

            sr = calculate_support_resistance(
                raw.tail(600), structure.tail(600),
                atr_period=14, tolerance_atr=0.5,
                max_age_bars=500, minimum_touches=2,
            )
            latest_sr = sr.iloc[-1]
            st.subheader("حمایت و مقاومت از خوشه سوئینگ‌های تأییدشده")
            r1, r2 = st.columns(2)
            r1.metric(
                "نزدیک‌ترین حمایت",
                "ناموجود" if pd.isna(latest_sr["support"]) else f"${latest_sr['support']:,.2f}",
                help=(
                    "تعداد برخوردهای سوئینگ: "
                    + ("ناموجود" if pd.isna(latest_sr["support_touches"])
                       else str(int(latest_sr["support_touches"])))
                ),
            )
            r2.metric(
                "نزدیک‌ترین مقاومت",
                "ناموجود" if pd.isna(latest_sr["resistance"]) else f"${latest_sr['resistance']:,.2f}",
                help=(
                    "تعداد برخوردهای سوئینگ: "
                    + ("ناموجود" if pd.isna(latest_sr["resistance_touches"])
                       else str(int(latest_sr["resistance_touches"])))
                ),
            )
            st.caption(
                "سطوح از خوشه حداقل دو سوئینگ تأییدشده ساخته می‌شوند؛ "
                "فقط نقاطی که پیش از کندل جاری قابل‌شناسایی بوده‌اند لحاظ شده‌اند. "
                "این سطوح ناحیه احتمالی‌اند، نه قیمت قطعی برگشت."
            )

            fib = calculate_fibonacci_context(raw.tail(600), structure.tail(600))
            latest_fib = fib.iloc[-1]
            with st.expander("فیبوناچی قیمت و پنجره‌های زمانی", expanded=False):
                if latest_fib["swing_direction"]:
                    st.write(
                        "آخرین موج تأییدشده: "
                        + ("صعودی" if latest_fib["swing_direction"] == "UP" else "نزولی")
                    )
                    f1, f2, f3, f4 = st.columns(4)
                    for column, ratio, label in zip(
                        (f1, f2, f3, f4),
                        ("0_382", "0_500", "0_618", "0_786"),
                        ("38.2٪", "50٪", "61.8٪", "78.6٪"),
                    ):
                        column.metric(label, f"${latest_fib[f'retracement_{ratio}']:,.2f}")
                    st.caption(
                        f"گسترش 127.2٪: ${latest_fib['extension_1_272']:,.2f} | "
                        f"گسترش 161.8٪: ${latest_fib['extension_1_618']:,.2f}"
                    )
                    time_labels = (
                        ("0.618", "time_0_618"),
                        ("1.0", "time_1_0"),
                        ("1.618", "time_1_618"),
                    )
                    projections = [
                        f"{ratio}× طول موج: {latest_fib[column].strftime('%Y-%m-%d')}"
                        for ratio, column in time_labels
                        if pd.notna(latest_fib[column])
                    ]
                    st.caption(
                        "پنجره‌های زمانی مکانیکی از طول آخرین موج: "
                        + (" | ".join(projections) if projections else "ناکافی")
                    )
                else:
                    st.write("برای محاسبه فیبوناچی، دو سوئینگ متضادِ تأییدشده کافی نیست.")
                st.caption(
                    "سطوح قیمت و زمان از آخرین موج کامل محاسبه می‌شوند؛ "
                    "این‌ها نواحی مرجع هندسی‌اند، نه پیش‌بینی قطعی یا سیگنال."
                )

            price_action = detect_price_action(raw.tail(81), window=80)
            latest_action = price_action.iloc[-1]
            st.subheader("رفتار قیمت: روند، کانال و محدوده")
            p1, p2, p3 = st.columns(3)
            p1.metric("وضعیت رفتار قیمت", latest_action["price_action_state"])
            p2.metric(
                "شکست محدوده کانال",
                latest_action["breakout"] if latest_action["breakout"] else "ثبت نشده",
            )
            p3.metric(
                "شیب در پنجره تحلیل",
                "ناموجود" if pd.isna(latest_action["slope_pct_per_window"])
                else f"{latest_action['slope_pct_per_window']:.2f}٪",
            )
            if pd.notna(latest_action["channel_upper"]) and pd.notna(latest_action["channel_lower"]):
                st.caption(
                    f"مرز بالایی کانال برآوردی: ${latest_action['channel_upper']:,.2f} | "
                    f"مرز پایینی: ${latest_action['channel_lower']:,.2f} | "
                    f"R² برازش: {latest_action['fit_r_squared']:.2f} | "
                    f"تماس سقف/کف: {int(latest_action['upper_touches'])}/{int(latest_action['lower_touches'])}"
                )
            st.caption(
                "کانال از ۸۰ کندل بسته‌شده قبلی برازش می‌شود و کندل جاری فقط برای بررسی شکست "
                "با مرز پیش‌بینی‌شده مقایسه می‌شود؛ این خروجی توصیفی است و سیگنال معامله نیست."
            )

            patterns = detect_double_patterns(raw.tail(500), left_bars=3, right_bars=3)
            latest_pattern = patterns.iloc[-1]
            pattern_events = patterns[patterns["pattern_event"] != ""]
            recent_pattern_event = (
                pattern_events.iloc[-1]
                if not pattern_events.empty
                and patterns.index.get_loc(pattern_events.index[-1]) >= len(patterns) - 100
                else None
            )
            st.subheader("الگوهای کلاسیک: سقف و کف دوقلو")
            if latest_pattern["pattern_state"] != "بدون الگوی تأییدشده":
                st.write(latest_pattern["pattern_state"])
                q1, q2, q3 = st.columns(3)
                q1.metric(
                    "خط گردن",
                    "ناموجود" if pd.isna(latest_pattern["neckline"])
                    else f"${latest_pattern['neckline']:,.2f}",
                )
                q2.metric(
                    "هدف اندازه‌گیری‌شده",
                    "ناموجود" if pd.isna(latest_pattern["measured_target"])
                    else f"${latest_pattern['measured_target']:,.2f}",
                )
                q3.metric(
                    "سطح ابطال",
                    "ناموجود" if pd.isna(latest_pattern["invalidation_level"])
                    else f"${latest_pattern['invalidation_level']:,.2f}",
                )
                st.caption(
                    f"سوئینگ دوم: {latest_pattern['second_pivot_time']} | "
                    f"زمان تأیید سوئینگ دوم: {latest_pattern['second_pivot_confirmed_at']}"
                )
            elif recent_pattern_event is not None:
                st.write(
                    f"{recent_pattern_event['pattern_state']} — "
                    f"زمان شکست تأییدشده: {pattern_events.index[-1]}"
                )
                st.caption(
                    f"خط گردن: ${recent_pattern_event['neckline']:,.2f} | "
                    f"هدف اندازه‌گیری‌شده: ${recent_pattern_event['measured_target']:,.2f} | "
                    f"سطح ابطال: ${recent_pattern_event['invalidation_level']:,.2f}"
                )
            else:
                st.write("در داده‌های اخیر الگوی دوقلوی معتبر و تکمیل‌شده‌ای ثبت نشده است.")
            st.caption(
                "الگو فقط پس از تأیید سوئینگ دوم و بسته‌شدن قیمت آن‌سوی خط گردن تکمیل می‌شود؛ "
                "این تشخیص هنوز توصیفی است و سیگنال خریدوفروش محسوب نمی‌شود."
            )

            triangles = detect_triangle_patterns(raw.tail(500), left_bars=3, right_bars=3)
            recent_triangle = triangles[triangles["triangle_event"] != ""].tail(1)
            latest_triangle = triangles.iloc[-1]
            st.subheader("الگوهای مثلثی")
            if not recent_triangle.empty:
                triangle_row = recent_triangle.iloc[-1]
                st.write(
                    f"{triangle_row['triangle_event'].replace('_', ' ')} | "
                    f"زمان شکست: {recent_triangle.index[-1]}"
                )
                st.caption(
                    f"مرز بالایی: ${triangle_row['upper_boundary']:,.2f} | "
                    f"مرز پایینی: ${triangle_row['lower_boundary']:,.2f}"
                )
            elif latest_triangle["triangle_state"]:
                st.write(f"الگوی در حال فشردگی: {latest_triangle['triangle_state'].replace('_', ' ')}")
                st.caption(
                    f"مرز بالایی: ${latest_triangle['upper_boundary']:,.2f} | "
                    f"مرز پایینی: ${latest_triangle['lower_boundary']:,.2f}"
                )
            else:
                st.write("در داده‌های اخیر الگوی مثلثی معتبر ثبت نشده است.")
            st.caption(
                "مرزها از سه سوئینگ تأییدشده در هر سمت ساخته می‌شوند؛ "
                "شکست فقط با بسته‌شدن قیمت بیرون مرز گزارش می‌شود و سیگنال مستقل نیست."
            )

            hs_patterns = detect_head_shoulders(raw.tail(600))
            recent_hs_events = hs_patterns[hs_patterns["pattern_event"] != ""]
            latest_hs = hs_patterns.iloc[-1]
            st.subheader("الگوی سر و شانه و معکوس")
            if (
                not recent_hs_events.empty
                and hs_patterns.index.get_loc(recent_hs_events.index[-1]) >= len(hs_patterns) - 30
            ):
                hs_row = recent_hs_events.iloc[-1]
                st.write(
                    f"{hs_row['pattern_event'].replace('_', ' ')} | "
                    f"زمان شکست: {recent_hs_events.index[-1]}"
                )
                st.caption(
                    f"خط گردن: ${hs_row['neckline']:,.2f} | "
                    f"هدف اندازه‌گیری‌شده: ${hs_row['measured_target']:,.2f}"
                )
            elif latest_hs["pattern_state"]:
                st.write(latest_hs["pattern_state"])
                st.caption(
                    f"خط گردن فعلی: ${latest_hs['neckline']:,.2f} | "
                    f"ابطال هندسی: ${latest_hs['invalidation_level']:,.2f}"
                )
            else:
                st.write("الگوی سر و شانه تأییدشده‌ای در داده‌های اخیر وجود ندارد.")
            st.caption(
                "ساختار پنج‌سوئینگی و شکست خط گردن پس از تأیید شانه راست؛ "
                "تشخیص توصیفی است و سیگنال خریدوفروش محسوب نمی‌شود."
            )

            liquidity = detect_liquidity_proxies(raw.tail(500))
            recent_sweeps = liquidity[liquidity["liquidity_event"] != ""].tail(1)
            recent_fvgs = liquidity[liquidity["fvg_event"] != ""].tail(1)
            recent_displacements = liquidity[liquidity["displacement"] != ""].tail(1)
            st.subheader("نقدینگی قیمتی و عدم‌تعادل")
            l1, l2, l3 = st.columns(3)
            l1.metric(
                "آخرین جمع‌آوری نقدینگی",
                "ثبت نشده" if recent_sweeps.empty
                else recent_sweeps.iloc[-1]["liquidity_event"].replace("_", " "),
            )
            l2.metric(
                "آخرین FVG",
                "ثبت نشده" if recent_fvgs.empty else recent_fvgs.iloc[-1]["fvg_event"],
            )
            l3.metric(
                "آخرین کندل جابه‌جایی",
                "ثبت نشده" if recent_displacements.empty
                else recent_displacements.iloc[-1]["displacement"],
            )
            if not recent_sweeps.empty:
                sweep_row = recent_sweeps.iloc[-1]
                st.caption(
                    f"سطح تقریبی pool: ${sweep_row['liquidity_level']:,.2f} | "
                    f"زمان رویداد: {recent_sweeps.index[-1]} | "
                    f"تأیید pool: {sweep_row['pool_confirmed_at']}"
                )
            if not recent_fvgs.empty:
                fvg_row = recent_fvgs.iloc[-1]
                st.caption(
                    f"محدوده FVG: ${fvg_row['fvg_lower']:,.2f} تا "
                    f"${fvg_row['fvg_upper']:,.2f} | "
                    f"اندازه: {fvg_row['fvg_size_atr']:.2f} ATR"
                )
            st.caption(
                "این‌ها فقط proxyهای استخراج‌شده از OHLC هستند؛ دفتر سفارش، معاملات اجراشده، "
                "جریان نهنگ‌ها یا فعالیت نهادی را نشان نمی‌دهند و سیگنال معامله نیستند."
            )

            with st.expander("دفتر سفارش و معاملات اجراشده — Kraken Spot", expanded=False):
                if st.toggle("بارگذاری snapshot دفتر سفارش", key="load_orderbook_snapshot"):
                    try:
                        micro = fetch_microstructure_snapshot()
                        book = micro["order_book"]
                        trades = micro["trades"]
                        m1, m2, m3 = st.columns(3)
                        m1.metric("فاصله بهترین خرید/فروش", f"{book['spread_bps']:.2f} bps")
                        m2.metric(
                            "عدم‌تعادل عمق ۰٫۲۵٪",
                            f"{book['bands']['0.25%']['imbalance'] * 100:.1f}٪",
                        )
                        m3.metric(
                            "CVD آخرین معاملات",
                            "داده کهنه" if micro["trades_stale"]
                            else f"{trades['cvd_btc']:+.3f} BTC",
                        )
                        st.caption(
                            f"عمق خرید/فروش در محدوده ۰٫۱۰٪: "
                            f"${book['bands']['0.10%']['bid_depth_usd']:,.0f} / "
                            f"${book['bands']['0.10%']['ask_depth_usd']:,.0f} | "
                            f"تعداد معاملات نمونه: {trades['trade_count']:,} | "
                            f"آخرین معامله: {trades['last_trade_at']}"
                        )
                        st.caption(
                            f"زمان دریافت snapshot: {micro['fetched_at']} | "
                            "CVD فقط بر اساس حداکثر ۱۰۰۰ معامله اخیر همین صرافی است."
                        )
                        if micro["trades_stale"]:
                            st.warning("نمونه معاملات قدیمی است؛ CVD در تصمیم‌گیری قابل استفاده نیست.")
                    except Exception as exc:
                        st.warning(f"داده دفتر سفارش/معاملات Kraken در دسترس نیست: {exc}")
                    st.caption(
                        "این داده‌ها snapshot محلی بازار Spot کراکن هستند؛ سفارش‌ها ممکن است لغو شوند، "
                        "و از آن‌ها نمی‌توان هویت نهنگ یا جریان سرمایه نهادی را نتیجه گرفت."
                    )
    
            candles = detect_candlestick_patterns(raw.tail(300))
            candle_events = candles[candles["candle_patterns"] != ""]
            recent_candle = (
                candle_events.iloc[-1]
                if not candle_events.empty
                and candles.index.get_loc(candle_events.index[-1]) >= len(candles) - 30
                else None
            )
            st.subheader("الگوهای کندلی با زمینه روند")
            if recent_candle is None:
                st.write("در ۳۰ کندل اخیر الگوی کندلی معتبر ثبت نشده است.")
            else:
                st.write(
                    f"{recent_candle['candle_patterns'].replace('|', '، ')} | "
                    f"زمینه روند قبل از کندل: {recent_candle['trend_context']}"
                )
                st.caption(
                    f"زمان بسته‌شدن کندل: {candle_events.index[-1]} | "
                    f"جهت هندسی الگو: "
                    f"{'صعودی' if recent_candle['pattern_direction'] > 0 else 'نزولی' if recent_candle['pattern_direction'] < 0 else 'خنثی'}"
                )
            st.caption(
                "الگوهای کندلی با نسبت بدنه و سایه و روند پنج‌کندلی قبلی تشخیص داده می‌شوند؛ "
                "به‌تنهایی مبنای ورود یا خروج نیستند."
            )

            turns = detect_structural_turns(structure)
            bottoms = turns[turns["turn_type"] == "potential_bottom"]
            tops = turns[turns["turn_type"] == "potential_top"]
            latest_bottom = bottoms.iloc[-1] if not bottoms.empty else None
            latest_top = tops.iloc[-1] if not tops.empty else None
            t1, t2 = st.columns(2)
            t1.metric(
                "آخرین تأیید تغییر ساختار صعودی",
                "ثبت نشده" if latest_bottom is None else f"${latest_bottom['pivot_price']:,.2f}",
                help="قیمت سوئینگ کف؛ رویداد CHOCH صعودی پس از تأیید چند کندل ثبت شده است.",
            )
            t2.metric(
                "آخرین تأیید تغییر ساختار نزولی",
                "ثبت نشده" if latest_top is None else f"${latest_top['pivot_price']:,.2f}",
                help="قیمت سوئینگ سقف؛ رویداد CHOCH نزولی پس از تأیید چند کندل ثبت شده است.",
            )
            if latest_bottom is not None or latest_top is not None:
                st.caption(
                    "زمان آخرین تأیید صعودی: "
                    + ("ثبت نشده" if latest_bottom is None else bottoms.index[-1].strftime("%Y-%m-%d %H:%M UTC"))
                    + " | زمان آخرین تأیید نزولی: "
                    + ("ثبت نشده" if latest_top is None else tops.index[-1].strftime("%Y-%m-%d %H:%M UTC"))
                )

            bottom_timing = summarize_turn_intervals(turns, "potential_bottom")
            top_timing = summarize_turn_intervals(turns, "potential_top")
            def timing_label(summary):
                if not summary["sufficient"]:
                    return "نمونه تاریخی ناکافی"
                return (
                    f"{summary['q25_days']:.0f} تا {summary['q75_days']:.0f} روز "
                    f"(میانه {summary['median_days']:.0f} روز؛ "
                    f"{summary['interval_count']} فاصله)"
                )
            ct1, ct2 = st.columns(2)
            ct1.metric("فاصله تاریخی سوئینگ‌های کف", timing_label(bottom_timing))
            ct2.metric("فاصله تاریخی سوئینگ‌های سقف", timing_label(top_timing))
            st.caption(
                "بازه‌های زمانی فقط از فاصله سوئینگ‌های تأییدشده تاریخی محاسبه می‌شوند؛ "
                "تا وقتی نمونه کافی نباشد، تاریخ چرخه بعدی تخمین زده نمی‌شود."
            )
            st.caption(
                "این رویدادها تأیید تغییر ساختارند، نه اثبات کف یا سقف چرخه‌ای؛ "
                "پس از وقوع نیز امکان ادامه روند قبلی وجود دارد."
            )
            st.caption(
                "سوئینگ‌ها فقط پس از بسته‌شدن سه کندل سمت راست تأیید می‌شوند. "
                "این بخش ساختار بازار را توصیف می‌کند و به‌تنهایی سیگنال خرید یا فروش نیست."
            )

            multi_regimes = {}
            for other_label, other_minutes in (("4 ساعته", 240), ("روزانه", 1440), ("هفتگی", 10080)):
                if other_label == timeframe_label:
                    multi_regimes[other_label] = regime["regime"]
                    continue
                other_frame = timeframe_data[other_label][0]
                other_errors, _ = validate_ohlcv(other_frame, other_minutes)
                if other_errors:
                    multi_regimes[other_label] = "داده نامعتبر"
                    continue
                other_indicators = calculate_indicators(other_frame)
                other_structure = detect_market_structure(
                    other_frame, left_bars=3, right_bars=3
                )
                multi_regimes[other_label] = classify_market_regime(
                    other_indicators, other_structure
                )["regime"]

            st.subheader("هم‌سویی چندتایم‌فریم")
            m1, m2, m3 = st.columns(3)
            m1.metric("۴ ساعته", multi_regimes["4 ساعته"])
            m2.metric("روزانه", multi_regimes["روزانه"])
            m3.metric("هفتگی", multi_regimes["هفتگی"])
            st.caption(
                "این سه ارزیابی مستقل‌اند؛ اختلاف آن‌ها پنهان نمی‌شود و هیچ رأی‌گیری "
                "ساده‌ای برای ساخت سیگنال انجام نمی‌شود."
            )

            decision = build_decision_snapshot(
                data_errors=errors,
                data_warnings=warnings,
                regimes={
                    "4h": multi_regimes["4 ساعته"],
                    "1d": multi_regimes["روزانه"],
                    "1w": multi_regimes["هفتگی"],
                },
                approved_tactical_strategy_id=None,
                approved_cycle_model_id=None,
            )
            st.subheader("خروجی موتور تصمیم‌گیری")
            st.info("WAIT — فعلاً ورود یا خروج معاملاتی صادر نمی‌شود.")
            st.write("**افق معاملاتی:** " + "؛ ".join(decision["tactical"]["blockers"]))
            st.write("**افق چرخه‌ای:** " + "؛ ".join(decision["cycle"]["blockers"]))
            st.caption(
                "این توقف عمدی است: آزمون‌های فعلی هنوز مزیت آماری پایدار برای استراتژی "
                "معاملاتی یا دقت قابل دفاع برای کف و سقف ماژور نشان نداده‌اند. "
                "هیچ احتمال، قیمت ورود، حدضرر یا هدف ساختگی نمایش داده نمی‌شود."
            )

            with st.expander("نمودارها و داده خام", expanded=False):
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
                st.dataframe(data.tail(12).sort_index(ascending=False), width="stretch")

            with st.expander("دفتر ثبت تحلیل و خروجی پشتیبان", expanded=False):
                st.caption(
                    "این دفتر، snapshot تحلیل و وضعیت WAIT را ثبت می‌کند؛ "
                    "تا پیش از تأیید مدل، پیش‌بینی جهت‌دار یا هدف قیمت/زمان تولید نمی‌شود."
                )
                uploaded_journal = st.file_uploader(
                    "بارگذاری فایل CSV قبلی برای ادامه دفتر",
                    type=["csv"],
                    key="analysis_journal_upload",
                )
                if "analysis_journal" not in st.session_state:
                    st.session_state.analysis_journal = empty_journal()
                if uploaded_journal is not None:
                    uploaded_bytes = uploaded_journal.getvalue()
                    uploaded_hash = hashlib.sha256(uploaded_bytes).hexdigest()
                    if uploaded_hash != st.session_state.get("analysis_journal_upload_hash"):
                        try:
                            st.session_state.analysis_journal = load_journal_csv(uploaded_bytes)
                            st.session_state.analysis_journal_upload_hash = uploaded_hash
                            st.success("دفتر قبلی با موفقیت بارگذاری شد.")
                        except ValueError as journal_error:
                            st.error(str(journal_error))

                if st.button("ثبت snapshot تحلیل فعلی", key="save_analysis_snapshot"):
                    latest_turn = turns.iloc[-1] if not turns.empty else None
                    record = {
                        "schema_version": "1",
                        "record_id": uuid.uuid4().hex,
                        "recorded_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                        "symbol": "XBT/USD",
                        "timeframe": timeframe_label,
                        "source": "Kraken Spot + committed historical archive",
                        "last_candle_at_utc": data.index[-1].isoformat(),
                        "reference_price": float(latest["close"]),
                        "selected_regime": regime["regime"],
                        "regime_4h": multi_regimes["4 ساعته"],
                        "regime_1d": multi_regimes["روزانه"],
                        "regime_1w": multi_regimes["هفتگی"],
                        "rsi14": latest["RSI14"],
                        "ema20": latest["EMA20"],
                        "ema50": latest["EMA50"],
                        "ema100": latest["EMA100"],
                        "ema200": latest["EMA200"],
                        "sma200": latest["SMA200"],
                        "relative_volume": latest["Relative_Volume"],
                        "structure_event": structure.iloc[-1]["structure_event"],
                        "last_turn_type": "" if latest_turn is None else latest_turn["turn_type"],
                        "last_turn_pivot_time_utc": "" if latest_turn is None else pd.Timestamp(latest_turn["pivot_time"]).isoformat(),
                        "last_turn_pivot_price": "" if latest_turn is None else latest_turn["pivot_price"],
                        "overall_action": decision["overall_action"],
                        "tactical_action": decision["tactical"]["action"],
                        "cycle_action": decision["cycle"]["action"],
                        "tactical_blockers": " | ".join(decision["tactical"]["blockers"]),
                        "cycle_blockers": " | ".join(decision["cycle"]["blockers"]),
                        "forecast_status": decision["release_status"],
                        "forecast_direction": "",
                        "target_low": "",
                        "target_high": "",
                        "target_time_start_utc": "",
                        "target_time_end_utc": "",
                        "invalidation_price": "",
                        "model_version": "V4-research",
                    }
                    try:
                        st.session_state.analysis_journal = append_analysis_record(
                            st.session_state.analysis_journal, record
                        )
                        st.success("snapshot این تحلیل به دفتر نشست اضافه شد.")
                    except ValueError as journal_error:
                        st.error(f"ثبت snapshot ناموفق بود: {journal_error}")

                journal = st.session_state.analysis_journal
                st.metric("تعداد رکوردهای دفتر در این نشست", len(journal))
                st.download_button(
                    "دانلود دفتر تحلیل CSV",
                    data=serialize_journal_csv(journal),
                    file_name="smart_market_analysis_journal.csv",
                    mime="text/csv",
                    width="stretch",
                )
                st.caption(
                    "برای ماندگاری بین نشست‌ها، فایل CSV را پس از ثبت تحلیل دانلود و نگهداری کنید؛ "
                    "در نشست بعد همان فایل را بارگذاری کنید. این روش فایل‌محور است و ادعای "
                    "ذخیره‌سازی دائمی سمت سرور ندارد."
                )

    except Exception as exc:
        st.error("دریافت یا پردازش داده ناموفق بود.")
        st.code(str(exc))
        st.warning("تا رفع خطای منبع داده، هیچ تحلیل یا سیگنالی صادر نمی‌شود.")

st.info(
    "نسخه ۴ اکنون موتور تصمیم‌گیری محافظه‌کارانه دارد؛ تا ثبت مزیت آماری مستقل برای استراتژی "
    "و اعتبارسنجی جداگانه مدل چرخه، خروجی آن WAIT است. تحلیل ساختار، روند، کانال، الگوها، "
    "نقدینگی قیمتی و داده لحظه‌ای صرفاً زمینه تحلیلی‌اند و به‌تنهایی مجوز معامله نیستند."
)
st.caption("نسخه ۴ پژوهشی — داده عمومی؛ سیگنال معاملاتی تأییدنشده")
