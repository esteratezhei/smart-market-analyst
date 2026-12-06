# گزارش آزمون و اعتبارسنجی — V4

آخرین بازبینی سوابق: 2026-12-06  
این گزارش نتایج تاریخی را از وضعیت فعلی CI و استقرار جدا می‌کند.

## وضعیت CI قابل تأیید در این بازبینی
- GitHub Actions run `47635034564` (run 305) در 2026-12-06 با نتیجه `completed / success` خاتمه یافت.
- job `data-core-check` و همه مراحل تعریف‌شده آن موفق شدند.
- run روی commit تغییر README اجرا شد؛ همه آزمون‌های workflow در آن اجرا موفق‌اند. این نتیجه، استقرار ابری، پایش مستقل ۱۵ دقیقه‌ای، DB/forecast ledger یا Telegram end-to-end را تأیید نمی‌کند.
- اجرای بعدی run `47642302726` (run 306) برای آخرین تغییر README آغاز شده و در آخرین مشاهده هنوز در حال اجرا بوده است؛ نتیجه نهایی آن تا زمان تکمیل ثبت نمی‌شود.

## آخرین اجرای موفق ثبت‌شده در سوابق قبلی پروژه
- اجرای قبلی workflow شامل ۲۴ مرحله در job داده/هسته با موفقیت گزارش شده بود.
- پوشش: compile، تست‌های واحد، Streamlit AppTest، آرشیو Kraken، تطبیق کندل‌های زنده/تاریخی، baseline، CHOCH، چرخه، price action، الگوهای نموداری، liquidity، candlestick، triangle، head-and-shoulders، macro calendars، FRED و microstructure.
- این سابقه به commit فعلی تعمیم داده نمی‌شود؛ SHA/run ID باید هنگام ممیزی بعدی دوباره از GitHub خوانده شود.

## نتایج پژوهشی ثبت‌شده
### Baseline و استراتژی CHOCH
- در ارزیابی‌های 4h و روزانه، استراتژی CHOCH در holdout و walk-forward به‌طور پایدار از buy-and-hold یا baseline بهتر نبود.
- نمونه‌های گزارش‌شده: 4h holdout بازده CHOCH حدود +222.2%، EMA baseline حدود +348.8% و B&H حدود +404.2%؛ افت سرمایه CHOCH حدود 46.2%.
- daily holdout: CHOCH حدود +175.9%، EMA حدود +284% و B&H حدود +375.3%.
- نتیجه: استراتژی برای سیگنال زنده آزاد نشده است.

### چرخه و نقاط چرخش
- دقت/precision تشخیص رخدادهای کف و سقف در آزمون‌های ثبت‌شده ناپایدار و با false warning قابل توجه بوده است.
- ارزیابی close-only مستقل: precision کف حدود 54.3% و سقف حدود 58.8%؛ برای ادعای edge معاملاتی کافی نیست.
- latency میانه تأیید CHOCH روزانه حدود 16 روز (کف‌ها 19، سقف‌ها 14 روز) بوده؛ این تأخیر تشخیص است نه پیش‌بینی زودهنگام.

### سایر الگوها و نقدینگی
- price action، double patterns، liquidity proxies و candlestick در آزمون‌های توصیفی عمدتاً برتری پایدار و قانع‌کننده‌ای نسبت به کنترل نشان نداده‌اند.
- مثلث و سر و شانه نمونه‌های محدود و عدم قطعیت بالا دارند.
- snapshot دفتر سفارش/معاملات Kraken فعلی venue-local و کوتاه‌مدت است و سابقه لازم برای backtest رفتار نهنگ‌ها را نمی‌دهد.

## کیفیت منابع کلان
- تقویم‌های رسمی BLS/FOMC بخشی از پوشش را دارند.
- FRED در بعضی اجراها timeout شده؛ داده ناموجود باید unavailable بماند.
- سری‌های جاری بدون vintage/time-of-release point-in-time نباید در بک‌تست تاریخی یا سیگنال استفاده شوند.

## نتیجه انتشار
**V4 فعلاً ابزار پژوهشی است، نه سامانه سیگنال معاملاتی تأییدشده و نه سرویس پایش ابری عملیاتی.** خروجی محافظه‌کارانه WAIT صحیح است تا زمانی که شواهد معتبر خلاف آن را ثابت کند.

## آزمون‌های بعدی الزامی
1. اجرای کامل workflow روی HEAD جاری و ثبت SHA/run/job.
2. ممیزی فایل‌به‌فایل پوشش و جلوگیری از ادعای قابلیت‌های صرفاً مستندشده.
3. پس از ساخت scheduler و DB: آزمون ۷۲ ساعته، دوام داده، restart/recovery و duplicate handling.
4. آزمون forecast ledger از ثبت تا ارزیابی نتیجه.
5. آزمون هشدار Telegram end-to-end بدون افشای secrets.
6. تست استقرار واقعی از گوشی و چند نشست مستقل.


## اجرای جاری پس از ایجاد فهرست اسناد
- GitHub Actions run: `47635034564` (run 305)، trigger: push روی commit README `afa7bd829c194112d81970410ab06682c390e79c`.
- آخرین مشاهده: job در حال اجرا؛ compile و unit tests موفق؛ Streamlit AppTest در حال اجرا؛ مراحل بعدی pending.
- تا پایان run نتیجه نهایی اعلام نمی‌شود.


## تأیید نهایی اجرای GitHub Actions در 2026-12-06
- Run ID: `47635034564`، run number: 305، workflow: `V4 Kraken data health and tests`.
- نتیجه run: `completed / success`.
- نتیجه job `data-core-check`: `completed / success`.
- همه مراحل شماره 5 تا 21 موفق: compile، market data unit tests، Streamlit live-data smoke test، تأیید آرشیو Kraken، تطبیق کندل‌های زنده و تاریخی، baseline، CHOCH، cycle turns، price action، double patterns، liquidity، candlestick، triangle، head-and-shoulders، macro calendars، FRED smoke check و Kraken orderbook/trades.
- محدودیت: run روی push README اجرا شد؛ این نتیجه آزمون‌های workflow در آن commit است. پایش مستقل ۱۵ دقیقه‌ای، DB/forecast ledger، Telegram end-to-end و استقرار cloud در workflow فعلی آزموده نشده‌اند.
- مستندات تاریخچه و الزامات احیاشده در `CHAT_HISTORY_RECONSTRUCTION.md` ثبت شده‌اند.


## تأیید نهایی اجرای 306 و تطبیق با HEAD — 2026-12-06
- Run ID: `47642302726`، run number: 306، نتیجه: `completed / success`.
- job: `data-core-check`، نتیجه: `completed / success`.
- تمام 24 مرحله job موفق شدند: checkout، setup، نصب وابستگی‌ها، compile، unit tests، Streamlit live-data smoke، آرشیو Kraken، تطبیق داده زنده/تاریخی، baseline، CHOCH، چرخه، price action، الگوهای دوقلو، liquidity، candlestick، triangle، head-and-shoulders، تقویم BLS/FOMC، FRED smoke و orderbook/trades.
- SHA اجرا: `4794098055b26a6b57814e8a755fba0453fdf8f7`.
- HEAD شاخه در ممیزی: `defa7ef8f4acdb80696d1ecef8c8fec420b9e6e1`.
- Git compare: HEAD هشت commit جلوتر است؛ فقط فایل‌های مستنداتی `CHAT_HISTORY_RECONSTRUCTION.md`, `DECISIONS_LOG.md`, `PROJECT_MASTER.md`, `PROJECT_STATE.md`, `ROADMAP.md`, `TEST_REPORT.md` تغییر کرده‌اند؛ هیچ فایل کد اجرایی در این فاصله تغییر نکرده است.
- بنابراین نتیجه CI از نظر کد به HEAD فعلی قابل انتساب است. این آزمون، پیش‌بینی دقیق کف/سقف، مزیت معاملاتی، Forecast Ledger دائمی، استقرار cloud، پایش مستقل یا Telegram را اثبات نمی‌کند.
- ماتریس قابلیت‌ها و محدودیت‌ها در `CAPABILITY_AUDIT.md` ثبت شده است.


## کیفیت واقعی منابع خارجی در run 306
- BLS: وضعیت `partial`، پنج رویداد پیدا شد؛ صفحه برنامه رسمی ژانویه 2027 با 404 مواجه شد.
- FRED: وضعیت `unavailable` به علت timeout اتصال (12 ثانیه). این مرحله در workflow `continue-on-error: true` است؛ بنابراین run موفق باقی ماند، اما FRED در آن اجرا قابل استفاده نبود.
- Kraken order book: وضعیت `ok`، 100 سطح عمق؛ معاملات: وضعیت `ok`، 1000 معامله نمونه. این snapshot است و تاریخچه کافی برای ادعای رفتار نهنگ‌ها فراهم نمی‌کند.
- تفسیر صحیح: CI موفق، سلامت کد و آزمون‌های غیرمسدودکننده را نشان می‌دهد؛ دسترسی همه منابع یا صحت تمام داده‌های بیرونی را تضمین نمی‌کند.


## اجرای CI پس از افزودن دفتر CSV — run 311
- Run ID `47643918463`، شماره 311، SHA اجرا `eb72007610cca4716daa229c6dca70736b4f0798`، نتیجه نهایی `completed / success`.
- تمام 24 مرحله job موفق شدند؛ compile و Streamlit live-data smoke نیز موفق بودند.
- تست‌های واحد: `Ran 135 tests`، نتیجه `OK`.
- هر شش آزمون `analysis_journal` موفق: round-trip، idempotency شناسه، رد شناسه تکراری، رد قیمت نامعتبر، رد ستون ناقص و رد زمان بدون timezone.
- آزمون‌های داده تاریخی Kraken، تطبیق API زنده، baseline، CHOCH، چرخه، price action، الگوها، liquidity و snapshot microstructure موفق شدند.
- محدودیت منابع: BLS `partial`، FRED `unavailable` به علت timeout، order book/trades Kraken `ok` با 100 سطح و 1000 معامله. دو مرحله FRED و microstructure `continue-on-error` هستند؛ نتیجه کل CI نباید با دسترسی کامل همه منابع اشتباه شود.
- HEAD فعلی سه commit مستنداتی جلوتر از SHA اجرای CI است؛ مقایسه Git تأیید می‌کند هیچ کد اجرایی پس از اجرای 311 تغییر نکرده است.


## تأیید نهایی CI شماره 312 — 2026-12-06
- Run ID: `47646400878`، شماره اجرا: 312، workflow: `V4 Kraken data health and tests`.
- نتیجه نهایی: `completed / success`؛ job `data-core-check` نیز `completed / success`.
- SHA اجرا: `4b63bfd0c7243ccd9f26ff2db718ebe690de5e7d`؛ همان commit تغییر رابط موبایل.
- همه مراحل اصلی workflow موفق شدند: نصب وابستگی‌ها، compile، unit tests، Streamlit live-data smoke، تأیید آرشیو تاریخی Kraken، مقایسه داده زنده/آرشیو، ارزیابی baseline و CHOCH، ارزیابی رویدادهای چرخه و خانواده الگوها، و smoke check تقویم کلان/FRED و microstructure.
- این run تأیید می‌کند تغییر UI در همان SHA آزموده شده است. نتیجه مراحل غیرمسدودکننده FRED و microstructure فقط تکمیل اجرای step را نشان می‌دهد؛ به‌تنهایی دسترس‌پذیری/کیفیت داده آن منابع را تضمین نمی‌کند.
- این موفقیت، edge معاملاتی، پیش‌بینی زودهنگام کف/سقف، استقرار Streamlit Cloud، دوام server-side دفتر ثبت یا آزمون واقعی Android را اثبات نمی‌کند.


## تأیید CI و نتیجه ممیزی علّی کف/سقف — 2026-12-06
- GitHub Actions run `47688355525` (شماره 315)، SHA `55d6f51fd6122d7c313e040e5090df74908c03c5`، نتیجه نهایی `completed / success`؛ job `data-core-check` نیز موفق.
- تعداد تست‌های واحد: 137 مورد، همگی موفق؛ شامل دو آزمون جدید برای رد زمان تأیید ناممکن (تأیید پیش از زمان pivot).
- compile، Streamlit live-data smoke، آرشیو و تطبیق داده Kraken، baseline، CHOCH، چرخه، price action، الگوها، liquidity و macro/microstructure steps تکمیل شدند.
- داده ارزیابی چرخه: 4,731 کندل روزانه BTC از 2013-10-06 تا 2026-09-30؛ cutoff ارزیابی 2026-04-03.
- ارزیابی اصلی با مرجع major-turn: کف‌ها precision=40.0%، recall=82.4%، 21 هشدار کاذب از 35 پیش‌بینی؛ سقف‌ها precision=44.1%، recall=83.3%، 19 هشدار کاذب از 34 پیش‌بینی. خطای مطلق میانه زمان به‌ترتیب 4.5 و 16 روز و خطای مطلق میانه قیمت 1.25% و 2.69% بود.
- تأخیر میانه از pivot تا تأیید علّی: کف 19 روز و سقف 14 روز؛ بنابراین این خروجی پیش‌بینی زودهنگام نیست و تأیید ساختاری پس از بخشی از حرکت رخ می‌دهد.
- مرجع مستقل close-only: precision کف 54.3% و سقف 58.8%، recall به‌ترتیب 63.3% و 64.5%؛ این ارقام نیز edge معاملاتی را اثبات نمی‌کنند.
- holdout ماژور از 2022 به بعد فقط 1 تا 2 رخداد مرجع در هر نوع turn داشت؛ نمونه برای تأیید آماری کافی نیست و نباید از بهترین ترکیب حساسیت به‌عنوان پارامتر منتخب استفاده شود.
- تصمیم: **موتور کف/سقف تأیید معاملاتی نمی‌شود؛ BUY/SELL همچنان قفل و WAIT حفظ می‌شود.** این نسخه برای پژوهش و ثبت داده قابل اجراست، نه برای اتکای مستقل به زمان‌بندی کف/سقف.
- BLS در این run `partial` (5 رویداد و ماه 2027-01 ناموجود)، FRED `unavailable` به علت timeout، و Kraken order book/trades `ok` (100 سطح و 1000 معامله نمونه) بود. FRED و microstructure مراحل `continue-on-error` هستند؛ CI موفق به معنی دسترسی کامل منابع نیست.


## تأیید CI شماره 317 و بهینه‌سازی ارزیابی چرخه — 2026-12-06
- Run ID: `47689199090`، شماره اجرا: 317، SHA: `4616387256c749e70d7b1e18163c28df6ad8cd9f`؛ نتیجه نهایی `completed / success`.
- job `data-core-check`: هر 24 مرحله موفق؛ شامل compile، 137 آزمون واحد، Streamlit live-data smoke، اعتبارسنجی آرشیو Kraken، تطبیق داده زنده/آرشیو، baseline، CHOCH و تمام ارزیابی‌های پژوهشی.
- تغییر کد این commit فقط محاسبه ساختار علّی بازار را در حلقه حساسیت ارزیابی چرخه از حالت تکراری به محاسبه یک‌باره برای هر swing window تبدیل کرد؛ تعریف سیگنال، آستانه‌ها و معیار پذیرش تغییر نکردند.
- معیارهای اصلی ارزیابی کف/سقف با run 315 هم‌خوان ماندند: کف precision=40.0%، recall=82.4%، 21 هشدار کاذب از 35؛ سقف precision=44.1%، recall=83.3%، 19 هشدار کاذب از 34. خطای مطلق میانه زمان 4.5 روز برای کف و 16 روز برای سقف؛ خطای مطلق میانه قیمت 1.248% و 2.695%.
- تفسیر: بهینه‌سازی، تکرار محاسبات را حذف کرد بدون آنکه معیارهای اصلی گزارش‌شده تغییر کنند؛ این موضوع کیفیت پیش‌بینی یا edge معاملاتی را ارتقا نمی‌دهد. موتور همچنان research-only است؛ BUY/SELL قفل و WAIT حفظ می‌شود.
- منابع در همین اجرا: BLS برابر `partial` با 5 رویداد و صفحه ژانویه 2027 ناموجود؛ FOMC برابر `ok` با 9 رویداد؛ FRED برابر `unavailable` به علت timeout؛ Kraken order book برابر `ok` با 100 سطح و trades برابر `ok` با 1000 معامله نمونه. موفقیت کلی workflow به معنی دسترسی کامل منابع نیست.
- استقرار Streamlit Cloud و آزمون واقعی Android در این workflow انجام نشده‌اند.
