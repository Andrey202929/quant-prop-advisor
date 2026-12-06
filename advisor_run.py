import os
import re
import json
import requests
import yfinance as yf
import numpy as np
import pandas as pd
import itertools
from datetime import datetime, timezone, timedelta
import warnings
warnings.filterwarnings('ignore')

raw_token   = os.environ.get("TG_TOKEN", "")
raw_chat_id = os.environ.get("TG_CHAT_ID", "")

m_tok  = re.search(r'\d{6,15}:[A-Za-z0-9_-]{30,50}', raw_token)
m_chat = re.search(r'-?\d{5,15}', raw_chat_id)

TG_TOKEN     = m_tok.group(0) if m_tok else ""
TG_CHAT_ID   = m_chat.group(0) if m_chat else ""
ACCOUNT_SIZE = 10000.0
MAX_LEVERAGE = 5.0
STATE_FILE   = "prop_advisor_state.json"

PROP_UNIVERSE = [
    'BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD', 'ADA-USD',
    'AVAX-USD', 'DOGE-USD', 'TRX-USD', 'ETC-USD', 'HBAR-USD'
]

def build_e8():
    cb = []
    for i, j in itertools.combinations(range(8), 2):
        for s1, s2 in itertools.product([-1.0, 1.0], repeat=2):
            v = np.zeros(8); v[i], v[j] = s1 / np.sqrt(2.0), s2 / np.sqrt(2.0); cb.append(v)
    for signs in itertools.product([-1.0, 1.0], repeat=8):
        if sum(1 for s in signs if s < 0) % 2 == 0:
            cb.append(np.array(signs) / (2.0 * np.sqrt(2.0)))
    for j in range(8):
        for s in [-1.0, 1.0]:
            v = np.zeros(8); v[j] = s; cb.append(v)
    Q, _ = np.linalg.qr(np.random.default_rng(42).standard_normal((8, 8)))
    return np.array(cb) @ Q.T

E8_CODEBOOK = build_e8()

def send_telegram(text):
    print(text)
    if not TG_TOKEN:
        print(f"ОШИБКА СЕКРЕТА TG_TOKEN: длина={len(raw_token)}, двоеточие={':' in raw_token}")
        return
    if not TG_CHAT_ID:
        print(f"ОШИБКА СЕКРЕТА TG_CHAT_ID: длина={len(raw_chat_id)}")
        return
    url = f"https://telegram.org{TG_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text}, timeout=10)
    print("Ответ Telegram API:", r.status_code, r.text)

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "stage": "STAGE_1",
        "equity": ACCOUNT_SIZE,
        "peak_equity": ACCOUNT_SIZE,
        "profit_days": 0,
        "last_update_id": 0,
        "last_daily_candle": "",
        "positions": {}
    }

def save_state(st):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)

def check_commands(st):
    if not TG_TOKEN or not TG_CHAT_ID:
        return st
    url = f"https://telegram.org{TG_TOKEN}/getUpdates"
    try:
        resp = requests.get(url, params={"offset": st["last_update_id"] + 1}, timeout=8).json()
        for upd in resp.get("result", []):
            st["last_update_id"] = upd["update_id"]
            msg = upd.get("message", {})
            if str(msg.get("chat", {}).get("id")) != str(TG_CHAT_ID):
                continue
            txt = msg.get("text", "").strip()
            if txt.startswith("/bal "):
                new_eq = float(txt.split()[1].replace("$", "").replace(",", ""))
                if (new_eq - st["equity"]) >= ACCOUNT_SIZE * 0.005:
                    st["profit_days"] += 1
                st["equity"] = new_eq
                st["peak_equity"] = max(st["peak_equity"], new_eq)
                send_telegram(f"✅ Баланс обновлен: ${new_eq:,.2f} | Профитных дней: {st['profit_days']}")
            elif txt.startswith("/stage "):
                new_st = txt.split()[1].upper()
                if new_st in ["STAGE_1", "STAGE_2", "FUNDED"]:
                    st.update({"stage": new_st, "equity": ACCOUNT_SIZE, "peak_equity": ACCOUNT_SIZE, "profit_days": 0, "positions": {}})
                    send_telegram(f"🔄 Стадия изменена на {new_st}.")
            elif txt == "/status":
                pct = (st["equity"] - ACCOUNT_SIZE) / ACCOUNT_SIZE
                send_telegram(f"📊 Стадия: {st['stage']} | Баланс: ${st['equity']:,.2f} ({pct:+.2%}) | Дней >= $50: {st['profit_days']} | Сделок: {len(st['positions'])}")
    except Exception:
        pass
    return st

def main():
    st = check_commands(load_state())
    mkt = {}
    for sym in PROP_UNIVERSE:
        df = yf.download(sym, period='2y', interval='1d', progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        d = df[['Open', 'High', 'Low', 'Close']].dropna().copy()
        if len(d) < 200: continue

        h, l, c = d['High'], d['Low'], d['Close']
        lr = np.log(c / c.shift(1))
        vol = lr.rolling(20).std() + 1e-9
        d['score'] = ((0.25 * c.pct_change(7) + 0.40 * c.pct_change(14) + 0.35 * c.pct_change(21)) / (vol * np.sqrt(14))) - 0.15 * (c.pct_change(2) / (vol * np.sqrt(2)))
        delta = c.diff()
        d['rsi'] = 100 - (100 / (1 + delta.where(delta > 0, 0.0).ewm(alpha=1/14, adjust=False).mean() / (-delta.where(delta < 0, 0.0).ewm(alpha=1/14, adjust=False).mean() + 1e-9)))
        d['kf'] = (lr.ewm(span=8).mean() - lr.ewm(span=35).mean()) / vol
        d['vol'] = vol
        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        d['atr'] = tr.ewm(alpha=1/14, adjust=False).mean()

        zr = (lr / vol).fillna(0.0).values
        N = len(d)
        qv = np.zeros((N, 8))
        for t in range(8, N):
            w = zr[t-7:t+1]; nw = np.linalg.norm(w)
            if nw > 1e-6: qv[t] = E8_CODEBOOK[int(np.argmax(E8_CODEBOOK @ (w / nw)))]
        fwd5 = (c.shift(-5) / c - 1.0).values
        sims = qv[8:N-6] @ qv[N-1]
        m = (sims >= 0.85) & (~np.isnan(fwd5[8:N-6]))
        e8_now = float(np.mean(fwd5[8:N-6][m])) if np.sum(m) >= 6 else 0.0

        sig = d.iloc[-2]
        mkt[sym] = {
            'candle_date': d.index[-2].strftime('%Y-%m-%d'),
            'live_price': float(d['Close'].iloc[-1]),
            'score': float(sig['score']), 'rsi': float(sig['rsi']),
            'kf': float(sig['kf']), 'atr': float(sig['atr']), 'vol': float(sig['vol']),
            'e8': e8_now, 'ema80_bull': bool(sig['Close'] > d['Close'].ewm(span=80, adjust=False).mean().iloc[-2])
        }

    if 'BTC-USD' not in mkt:
        save_state(st); return

    saratov_now = datetime.now(timezone(timedelta(hours=4))).strftime('%d.%m.%Y %H:%M')
    to_close = []
    for sym, pos in st['positions'].items():
        if sym not in mkt: continue
        cur_p, side = mkt[sym]['live_price'], pos['side']
        if not pos['be_done'] and ((side == 'LONG' and cur_p >= pos['be_trigger']) or (side == 'SHORT' and cur_p <= pos['be_trigger'])):
            pos['be_done'] = True
            send_telegram(f"🔄 БЕЗУБЫТОК | {sym} ({side}) достиг ${cur_p:,.4f} -> перенесите SL на ${pos['entry']:,.4f}")
        if (side == 'LONG' and cur_p <= pos['sl']) or (side == 'SHORT' and cur_p >= pos['sl']):
            send_telegram(f"🛑 СТОП-ЛОСС | {sym} ({side}) ~${cur_p:,.4f}. Обновите баланс /bal <сумма>"); to_close.append(sym)
        elif (side == 'LONG' and cur_p >= pos['tp']) or (side == 'SHORT' and cur_p <= pos['tp']):
            send_telegram(f"🎯 ТЕЙК-ПРОФИТ | {sym} ({side}) ~${cur_p:,.4f}! Обновите баланс /bal <сумма>"); to_close.append(sym)
    for sym in to_close: del st['positions'][sym]

    latest_candle = mkt['BTC-USD']['candle_date']
    if latest_candle != st['last_daily_candle']:
        st['last_daily_candle'] = latest_candle
        eq, pk = st['equity'], st['peak_equity']
        curr_dd = max(0.0, (pk - eq) / pk)
        cushion = 1.0 if curr_dd <= 0.042 else np.clip((0.092 - curr_dd) / 0.050, 0.20, 1.0)
        stage = st['stage']
        profit_pct = (eq - ACCOUNT_SIZE) / ACCOUNT_SIZE

        if stage == 'STAGE_1': ratchet = 0.55 if profit_pct >= 0.035 else 1.00
        elif stage == 'STAGE_2': ratchet = 0.45 if profit_pct >= 0.062 else (0.65 if profit_pct >= 0.040 else 0.78)
        else: ratchet = 0.34

        is_bull = mkt['BTC-USD']['ema80_bull']
        max_l, max_s = (3, 1) if is_bull else (1, 3)
        W_L, W_S = (0.75 / max_l), (0.25 / max_s)
        ranked = sorted([(v['score'], s, v['rsi'], v['e8']) for s, v in mkt.items()])
        t_long = [s for sc, s, rsi, e8 in reversed(ranked) if sc > 0.10 and rsi < 78 and e8 >= -0.006][:max_l]
        t_short = [s for sc, s, rsi, e8 in ranked if sc < -0.10 and rsi > 22 and e8 <= 0.006][:max_s]

        orders = []
        for side, cands, slot_w in [('LONG', t_long, W_L), ('SHORT', t_short, W_S)]:
            for sym in cands:
                if sym in st['positions'] or len(st['positions']) >= 4: continue
                v = mkt[sym]; price, atr = v['live_price'], v['atr']
                sld = 1.55 * atr
                vol_sc = np.clip(0.035 / v['vol'], 0.65, 1.35)
                sz = min(1.2 * cushion, (0.215 * cushion * ratchet * vol_sc) / (sld / price + 1e-9))
                btn_pct = 25 if (eq * slot_w * sz >= ACCOUNT_SIZE * MAX_LEVERAGE * 0.18 and (sld / price) * 1.25 <= 0.035) else 10
                lev = MAX_LEVERAGE * (btn_pct / 100.0)
                safe_stop_pct = min(sld / price, 0.035 / lev)
                sld = price * safe_stop_pct; tpd = sld * 1.15
                sl_p = price - sld if side == 'LONG' else price + sld
                tp_p = price + tpd if side == 'LONG' else price - tpd
                be_p = price + 0.40 * sld if side == 'LONG' else price - 0.40 * sld
                st['positions'][sym] = {'side': side, 'entry': price, 'sl': sl_p, 'tp': tp_p, 'be_trigger': be_p, 'be_done': False, 'opened_at': datetime.now(timezone.utc).isoformat()}
                icon = "🟢" if side == 'LONG' else "🔴"
                orders.append(f"{icon} {sym} ({side}) | Кнопка: 🔘 {btn_pct}%\nВход: ~${price:,.4f} | SL: ${sl_p:,.4f} | TP: ${tp_p:,.4f} | BE: ${be_p:,.4f}")

        hdr = f"📡 СИГНАЛЫ ПРОП | {saratov_now} | {stage} ({ratchet:.2f}x)\n"
        send_telegram(hdr + ("\n\n".join(orders) if orders else "⚪️ Новых входов сегодня нет."))

    save_state(st)

main()
