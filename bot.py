# -*- coding: utf-8 -*-

# الخطوة 1: استيراد المكتبات
import logging
from datetime import datetime, timedelta
import pytz
from functools import lru_cache
import httpx
import os
import json
import asyncio
import uuid
import pandas as pd
import numpy as np
import mplfinance as mpf
import yfinance as yf
from io import BytesIO

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, InputFile
from telegram.ext import (
    ApplicationBuilder, CommandHandler, ContextTypes, 
    MessageHandler, filters, CallbackQueryHandler
)
from tradingview_ta import TA_Handler, Interval, Analysis

# --- إعدادات الكود ---
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

# --- المفاتيح والملفات (يتم قراءتها من متغيرات البيئة) ---
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
FINNHUB_API_KEY = os.environ.get("FINNHUB_API_KEY")

# --- تحديد مسار مجلد البيانات ---
DATA_DIR = "/var/data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

WATCHLIST_FILE = os.path.join(DATA_DIR, "watchlist.json")
ALERTS_FILE = os.path.join(DATA_DIR, "alerts.json")
SCANNER_SETTINGS_FILE = os.path.join(DATA_DIR, "scanner_settings.json")
NEWS_ALERTS_FILE = os.path.join(DATA_DIR, "news_alerts_settings.json")

# --- دوال إدارة الملفات ---
def load_json_data(filename):
    if not os.path.exists(filename): return {}
    try:
        with open(filename, 'r') as f: return json.load(f)
    except (json.JSONDecodeError, IOError): return {}

def save_json_data(data, filename):
    with open(filename, 'w') as f: json.dump(data, f, indent=4)

# --- دوال التحليل المتقدم والاستراتيجية (بدون pandas-ta) ---
def interval_from_text(text: str) -> Interval:
    mapping = {"1M": Interval.INTERVAL_1_MINUTE, "5M": Interval.INTERVAL_5_MINUTES, "15M": Interval.INTERVAL_15_MINUTES, "30M": Interval.INTERVAL_30_MINUTES, "1H": Interval.INTERVAL_1_HOUR, "4H": Interval.INTERVAL_4_HOURS, "1D": Interval.INTERVAL_1_DAY}
    return mapping.get(text.upper())

def get_yfinance_symbol(symbol: str) -> str:
    symbol = symbol.upper()
    if symbol.endswith("USDT"): return f"{symbol[:-4]}-USD"
    if len(symbol) == 6 and symbol.isalpha(): return f"{symbol}=X"
    if symbol == "XAUUSD": return "GC=F"
    if symbol == "XAGUSD": return "SI=F"
    if symbol == "USOIL": return "CL=F"
    return symbol

def get_yfinance_interval(timeframe: str) -> str:
    mapping = {"1M": "1m", "5M": "5m", "15M": "15m", "30M": "30m", "1H": "60m", "4H": "4h", "1D": "1d"}
    return mapping.get(timeframe, "1h")

def manual_candlestick_patterns(df: pd.DataFrame) -> dict:
    patterns = {}
    if len(df) < 2: return patterns
    last, prev = df.iloc[-1], df.iloc[-2]
    body_size = abs(last['Close'] - last['Open'])
    if (prev['Close'] < prev['Open'] and last['Close'] > last['Open'] and last['Close'] > prev['Open'] and last['Open'] < prev['Close']): patterns['Bullish Engulfing'] = 100
    if (prev['Close'] > prev['Open'] and last['Close'] < last['Open'] and last['Open'] > prev['Close'] and last['Close'] < prev['Open']): patterns['Bearish Engulfing'] = -100
    if (min(last['Open'], last['Close']) - last['Low']) > 2 * body_size and (last['High'] - max(last['Open'], last['Close'])) < body_size: patterns['Hammer'] = 100
    return patterns

def manual_support_resistance(df: pd.DataFrame) -> (float, float):
    if df.empty: return None, None
    recent_df = df.tail(30)
    support, resistance = recent_df['Low'].min(), recent_df['High'].max()
    return support, resistance

@lru_cache(maxsize=128)
def get_advanced_analysis(symbol: str, timeframe: str):
    try:
        symbol_upper = symbol.upper()
        if symbol_upper.endswith("USDT") or symbol_upper in ["BTCUSD", "ETHUSD"]: screener, exchange = "crypto", "BINANCE"
        elif symbol_upper in ["XAUUSD", "XAGUSD", "USOIL"]: screener, exchange = "cfd", "FX_IDC"
        else: screener, exchange = "forex", "FX_IDC"
        handler = TA_Handler(symbol=symbol, screener=screener, exchange=exchange, interval=interval_from_text(timeframe))
        tv_analysis = handler.get_analysis()
        if not isinstance(tv_analysis, Analysis): return {"error": "فشل جلب بيانات TradingView."}

        yf_symbol, yf_interval = get_yfinance_symbol(symbol), get_yfinance_interval(timeframe)
        df = yf.download(tickers=yf_symbol, period="60d", interval=yf_interval, progress=False, auto_adjust=True)
        df.dropna(inplace=True)
        if df.empty: return {"tv_analysis": tv_analysis, "advanced_analysis": {}}

        candle_patterns = manual_candlestick_patterns(df)
        support, resistance = manual_support_resistance(df)
        advanced_analysis = {"candle_patterns": candle_patterns, "support": support, "resistance": resistance}
        return {"tv_analysis": tv_analysis, "advanced_analysis": advanced_analysis, "dataframe": df}
    except Exception as e:
        logger.error(f"Error in get_advanced_analysis for {symbol}: {e}", exc_info=True)
        return {"error": f"الرمز '{symbol}' غير موجود أو غير مدعوم."}

def run_ultimate_strategy(tv_analysis: Analysis, advanced_analysis: dict) -> (str, str):
    indicators = tv_analysis.indicators
    ema10, ema50, rsi, macd_line, macd_signal, adx, current_price = (indicators.get(k) for k in ['EMA10', 'EMA50', 'RSI', 'MACD.macd', 'MACD.signal', 'ADX', 'close'])
    if any(v is None for v in [ema10, ema50, rsi, macd_line, macd_signal, adx, current_price]): return "NEUTRAL", "مؤشرات أساسية مفقودة."

    candle_patterns = advanced_analysis.get("candle_patterns", {})
    bullish_patterns = {k: v for k, v in candle_patterns.items() if v > 0}
    bearish_patterns = {k: v for k, v in candle_patterns.items() if v < 0}
    support, resistance = advanced_analysis.get("support"), advanced_analysis.get("resistance")
    is_near_support = support and (abs(current_price - support) / support < 0.005)
    is_near_resistance = resistance and (abs(current_price - resistance) / resistance < 0.005)
    is_strong_trend = adx > 23

    if ema10 > ema50 and ((rsi > 52) or (macd_line > macd_signal)) and is_strong_trend:
        if bullish_patterns and is_near_support: return "BUY", f"اتجاه صاعد + زخم إيجابي + قوة اتجاه + نموذج شموع إيجابي ({next(iter(bullish_patterns.keys()))}) + قرب من منطقة دعم."
        if bullish_patterns: return "NEUTRAL", "شروط الشراء متحققة لكن السعر ليس قريبًا من منطقة دعم."
        if is_near_support: return "NEUTRAL", "شروط الشراء متحققة لكن لا يوجد نموذج شموع إيجابي."

    if ema10 < ema50 and ((rsi < 48) or (macd_line < macd_signal)) and is_strong_trend:
        if bearish_patterns and is_near_resistance: return "SELL", f"اتجاه هابط + زخم سلبي + قوة اتجاه + نموذج شموع سلبي ({next(iter(bearish_patterns.keys()))}) + قرب من منطقة مقاومة."
        if bearish_patterns: return "NEUTRAL", "شروط البيع متحققة لكن السعر ليس قريبًا من منطقة مقاومة."
        if is_near_resistance: return "NEUTRAL", "شروط البيع متحققة لكن لا يوجد نموذج شموع سلبي."

    return "NEUTRAL", "لا توجد فرصة واضحة تتوافق مع جميع شروط الاستراتيجية."

async def create_advanced_chart(symbol: str, timeframe: str, df: pd.DataFrame) -> BytesIO:
    try:
        if df.empty: return None
        data = df.tail(100)
        support, resistance = manual_support_resistance(data)
        data['EMA10'], data['EMA50'] = data['Close'].ewm(span=10, adjust=False).mean(), data['Close'].ewm(span=50, adjust=False).mean()
        delta, gain, loss = data['Close'].diff(), (data['Close'].diff().where(data['Close'].diff() > 0, 0)).rolling(window=14).mean(), (-data['Close'].diff().where(data['Close'].diff() < 0, 0)).rolling(window=14).mean()
        data['RSI'] = 100 - (100 / (1 + (gain / loss)))
        addplots = [mpf.make_addplot(data['EMA10'], color='blue', width=0.7), mpf.make_addplot(data['EMA50'], color='orange', width=0.7), mpf.make_addplot(data['RSI'], panel=1, color='purple', ylabel='RSI')]
        hlines = dict(hlines=[support, resistance], colors=['g', 'r'], linestyle='--')
        style = mpf.make_mpf_style(base_mpf_style='yahoo', gridstyle='--', y_on_right=False)
        buffer = BytesIO()
        mpf.plot(data, type='candle', style=style, title=f"\n{symbol} - {timeframe}", ylabel='Price', addplot=addplots, panel_ratios=(3, 1), figratio=(12, 7), hlines=hlines, savefig=buffer)
        buffer.seek(0)
        return buffer
    except Exception as e:
        logger.error(f"Failed to create advanced chart for {symbol}: {e}", exc_info=True)
        return None

def build_advanced_message(symbol: str, tv_analysis: Analysis, advanced_analysis: dict, timeframe: str) -> str:
    timezone, now = pytz.timezone("Asia/Riyadh"), datetime.now(pytz.timezone("Asia/Riyadh"))
    dt_str, indicators, price = now.strftime("%Y-%m-%d %H:%M:%S"), tv_analysis.indicators, tv_analysis.indicators.get("close", 0)
    strategy_rec, reason = run_ultimate_strategy(tv_analysis, advanced_analysis)
    rec_map = {"BUY": "شراء (استراتيجية متكاملة) 🟢", "SELL": "بيع (استراتيجية متكاملة) 🔴", "NEUTRAL": "محايد (انتظار) ⚪️"}
    strategy_rec_text = rec_map.get(strategy_rec, "محايد ⚪️")
    message = f"*📊 التحليل الفني المتقدم لـ {symbol} | فريم {timeframe}*\n_آخر تحديث: {dt_str} (توقيت الرياض)_\n*💰 السعر الحالي:* `{price:.5f}`\n*🎯 التوصية الرئيسية:* *{strategy_rec_text}*\n*📝 سبب القرار:* _{reason}_\n---\n"
    candle_patterns = advanced_analysis.get("candle_patterns", {})
    if candle_patterns:
        pattern_name, pattern_type = next(iter(candle_patterns.keys())), "إيجابي" if next(iter(candle_patterns.values())) > 0 else "سلبي"
        message += f"*🕯️ نموذج الشموع:* `{pattern_name}` ({pattern_type})\n"
    support, resistance = advanced_analysis.get("support"), advanced_analysis.get("resistance")
    if support and resistance: message += f"*📈 مناطق الدعم/المقاومة:*\n  • دعم: `{support:.5f}`\n  • مقاومة: `{resistance:.5f}`\n"
    message += f"---\n*مؤشرات فنية (للمعلومة):*\n• RSI: {indicators.get('RSI', 0):.2f}\n• ADX: {indicators.get('ADX', 0):.2f}\n• EMA(10): {indicators.get('EMA10', 0):.5f}\n• EMA(50): {indicators.get('EMA50', 0):.5f}\n"
    return message.strip()

async def check_opportunity_scanner(app_bot):
    scanner_settings, watchlist = load_json_data(SCANNER_SETTINGS_FILE), load_json_data(WATCHLIST_FILE)
    if not scanner_settings or not watchlist: return
    for user_id, settings in scanner_settings.items():
        if not settings.get("is_active", False): continue
        user_watchlist, timeframe, confidence_level = watchlist.get(str(user_id), []), settings["timeframe"], settings.get("confidence", 75)
        if not user_watchlist: continue
        logger.info(f"Scanning opportunities for user {user_id} on {timeframe} with confidence >= {confidence_level}%...")
        for symbol in user_watchlist:
            analysis_result = get_advanced_analysis(symbol, timeframe)
            if "error" in analysis_result: continue
            tv_analysis, advanced_analysis = analysis_result["tv_analysis"], analysis_result["advanced_analysis"]
            current_confidence, (rec, reason) = 0, run_ultimate_strategy(tv_analysis, advanced_analysis)
            if rec != "NEUTRAL":
                if "اتجاه" in reason: current_confidence += 25
                if "زخم" in reason: current_confidence += 25
                if "قوة اتجاه" in reason: current_confidence += 25
                if "نموذج شموع" in reason: current_confidence += 15
                if "منطقة دعم" in reason or "منطقة مقاومة" in reason: current_confidence += 10
            if current_confidence >= confidence_level:
                rec_text = "شراء 🟢" if rec == "BUY" else "بيع 🔴"
                message = f"🚨 *كشاف الفرص المتقدم* 🚨\n\nتم رصد فرصة ذات ثقة عالية بناءً على الاستراتيجية المتكاملة!\n\n▪️ *الأصل:* `{symbol}`\n▪️ *الفريم:* `{timeframe}`\n▪️ *التوصية:* *{rec_text}*\n▪️ *مستوى الثقة:* *{current_confidence}%*\n\nللحصول على تحليل تفصيلي ورسم بياني، أرسل: `{symbol} {timeframe}`"
                try:
                    await app_bot.send_message(chat_id=user_id, text=message, parse_mode='Markdown')
                    logger.info(f"Advanced opportunity alert sent to user {user_id} for {symbol}.")
                    await asyncio.sleep(3) 
                except Exception as e: logger.error(f"Failed to send advanced opportunity alert to user {user_id}: {e}")

async def background_monitoring_task(app_bot):
    logger.info("Starting background monitoring task...")
    while True:
        try:
            if datetime.now().minute % 5 == 0: await check_opportunity_scanner(app_bot)
        except Exception as e: logger.error(f"An error occurred in the background task: {e}", exc_info=True)
        await asyncio.sleep(60)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.message.from_user.id)
    watchlist = load_json_data(WATCHLIST_FILE)
    if user_id not in watchlist:
        watchlist[user_id] = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"]
        save_json_data(watchlist, WATCHLIST_FILE)
        await update.message.reply_text("مرحبًا بك! لقد قمت بإعداد قائمة مراقبة افتراضية لك بأهم أزواج العملات.")
    keyboard = [[InlineKeyboardButton("🧠 تحليل MTF الذكي", callback_data='nav_mtf_symbol'), InlineKeyboardButton("📊 تحليل فردي (مع شارت)", callback_data='nav_analyze_symbol')], [InlineKeyboardButton("🤖 تفعيل كشاف الفرص", callback_data='nav_scanner_on'), InlineKeyboardButton("⚙️ إدارة قائمة المراقبة", callback_data='help_watchlist')]]
    reply_markup = InlineKeyboardMarkup(keyboard)
    welcome_text = "*مرحبًا بك في بوت التداول الذكي!* 🚀\n\nاختر أحد الخيارات أدناه للبدء:"
    if update.callback_query: await update.callback_query.message.edit_text(welcome_text, reply_markup=reply_markup, parse_mode='Markdown')
    else: await update.message.reply_text(welcome_text, reply_markup=reply_markup, parse_mode='Markdown')

async def analyze_symbol(update: Update, context: ContextTypes.DEFAULT_TYPE, symbol: str = None, timeframe: str = None, from_watchlist=False):
    message_object, chat_id = None, update.effective_chat.id
    try:
        if update.callback_query: message_object = update.callback_query.message; await message_object.edit_text("⏳ جاري التحليل المتقدم والرسم البياني...")
        elif not from_watchlist: message_object = await context.bot.send_message(chat_id=chat_id, text="⏳ جاري التحليل المتقدم والرسم البياني...")
        analysis_result = get_advanced_analysis(symbol, timeframe)
        if "error" in analysis_result:
            error_msg = f"⚠️ خطأ في تحليل `{symbol}`: {analysis_result['error']}"
            if from_watchlist: await context.bot.send_message(chat_id=chat_id, text=error_msg, parse_mode='Markdown')
            elif message_object: await message_object.edit_text(error_msg, parse_mode='Markdown')
            else: await context.bot.send_message(chat_id=chat_id, text=error_msg, parse_mode='Markdown')
            return
        tv_analysis, advanced_analysis, dataframe = analysis_result["tv_analysis"], analysis_result["advanced_analysis"], analysis_result.get("dataframe")
        message_text = build_advanced_message(symbol, tv_analysis, advanced_analysis, timeframe)
        keyboard = [[InlineKeyboardButton(tf, callback_data=f"analyze_{symbol}_{tf.upper()}") for tf in ["15m", "30m", "1h", "4h", "1d"]]]
        reply_markup = InlineKeyboardMarkup(keyboard)
        if message_object: await message_object.delete()
        if dataframe is not None and not dataframe.empty:
            chart_buffer = await create_advanced_chart(symbol, timeframe, dataframe)
            if chart_buffer: await context.bot.send_photo(chat_id=chat_id, photo=InputFile(chart_buffer, filename=f"{symbol}_{timeframe}.png"))
            else: await context.bot.send_message(chat_id=chat_id, text="⚠️ تعذر إنشاء الرسم البياني لهذه الفترة.", parse_mode='Markdown')
        else: await context.bot.send_message(chat_id=chat_id, text="⚠️ تعذر جلب بيانات الشارت.", parse_mode='Markdown')
        await context.bot.send_message(chat_id=chat_id, text=message_text, parse_mode='Markdown', reply_markup=reply_markup)
    except Exception as e:
        logger.error(f"Critical error in analyze_symbol for {symbol}: {e}", exc_info=True)
        try:
            if message_object: await message_object.edit_text("⚠️ حدث خطأ غير متوقع.")
        except Exception as inner_e: logger.error(f"Could not even send error message: {inner_e}")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    parts = update.message.text.strip().upper().split()
    if len(parts) != 2: await update.message.reply_text("⚠️ صيغة غير صحيحة. استخدم: `BTCUSDT 1h` أو اضغط `/start` للمساعدة.", parse_mode='Markdown'); return
    symbol, timeframe = parts[0], parts[1]
    if not interval_from_text(timeframe): await update.message.reply_text("⚠️ فريم زمني غير مدعوم.", parse_mode='Markdown'); return
    await analyze_symbol(update, context, symbol=symbol, timeframe=timeframe)

# (باقي دوال الأوامر والأزرار سيتم إرسالها في الجزء الثاني)
async def mtf_analysis(update: Update, context: ContextTypes.DEFAULT_TYPE, symbol: str):
    message_object = update.callback_query.message
    await message_object.edit_text(f"🧠 جاري إجراء تحليل MTF متقدم لـ `{symbol}`...", parse_mode='Markdown')
    timeframes, recommendations = {"4H": None, "1H": None, "15M": None}, {}
    for tf in timeframes.keys():
        analysis_result = get_advanced_analysis(symbol, tf)
        if "error" in analysis_result:
            await message_object.edit_text(f"⚠️ تعذر تحليل `{symbol}` على فريم {tf}. لا يمكن إكمال تحليل MTF.", parse_mode='Markdown'); return
        rec, _ = run_ultimate_strategy(analysis_result["tv_analysis"], analysis_result["advanced_analysis"])
        recommendations[tf] = rec
        await asyncio.sleep(0.2)
    rec_4h, rec_1h, rec_15m = recommendations["4H"], recommendations["1H"], recommendations["15M"]
    is_buy_opportunity, is_sell_opportunity = (rec_4h == "BUY" and rec_1h == "BUY"), (rec_4h == "SELL" and rec_1h == "SELL")
    def get_rec_text(rec): return "صاعد 🟢" if rec == "BUY" else ("هابط 🔴" if rec == "SELL" else "محايد ⚪️")
    if is_buy_opportunity: message = f"✅ *فرصة شراء متوافقة على {symbol}* ✅\n\nتم رصد توافق بين الأطر الزمنية، مما يزيد من احتمالية نجاح الصفقة:\n\n▪️ *الاتجاه العام (4H):* {get_rec_text(rec_4h)}\n▪️ *تأكيد الاتجاه (1H):* {get_rec_text(rec_1h)}\n▪️ *إشارة الدخول (15M):* {get_rec_text(rec_15m)}\n\nهذه فرصة شراء ذات احتمالية عالية. يرجى إجراء تحليلك الخاص قبل الدخول."
    elif is_sell_opportunity: message = f"✅ *فرصة بيع متوافقة على {symbol}* ✅\n\nتم رصد توافق بين الأطر الزمنية، مما يزيد من احتمالية نجاح الصفقة:\n\n▪️ *الاتجاه العام (4H):* {get_rec_text(rec_4h)}\n▪️ *تأكيد الاتجاه (1H):* {get_rec_text(rec_1h)}\n▪️ *إشارة الدخول (15M):* {get_rec_text(rec_15m)}\n\nهذه فرصة بيع ذات احتمالية عالية. يرجى إجراء تحليلك الخاص قبل الدخول."
    else: message = f"⚠️ *لا يوجد توافق على {symbol} حاليًا.* ⚠️\n\nالأطر الزمنية غير متفقة، مما يعني أن السوق في حالة تذبذب أو أن الاتجاه غير واضح. يفضل الانتظار.\n\n▪️ *الاتجاه العام (4H):* {get_rec_text(rec_4h)}\n▪️ *تأكيد الاتجاه (1H):* {get_rec_text(rec_1h)}\n▪️ *إشارة الدخول (15M):* {get_rec_text(rec_15m)}"
    keyboard = [[InlineKeyboardButton("🔙 العودة", callback_data='nav_mtf_symbol')]]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await message_object.edit_text(message, parse_mode='Markdown', reply_markup=reply_markup)

async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query, user_id = update.callback_query, str(update.callback_query.from_user.id)
    await query.answer()
    data = query.data
    if data == 'nav_mtf_symbol':
        watchlist = load_json_data(WATCHLIST_FILE).get(user_id, [])
        if not watchlist: await query.edit_message_text("قائمة المراقبة فارغة. أضف رموزًا أولاً باستخدام `/add`.", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 العودة", callback_data='back_to_main')]])); return
        keyboard = [[InlineKeyboardButton(symbol, callback_data=f"exec_mtf_{symbo