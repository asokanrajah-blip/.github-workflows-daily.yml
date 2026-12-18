name: Daily trading guide

# One-file setup: this file contains the whole agent. It runs Mon-Fri at 8:45 am and 4:15 pm IST,
# fetches fresh prices, scores all stocks, and publishes the guide to your GitHub Pages web address.

on:
  schedule:
    - cron: "15 3 * * 1-5"    # 8:45 am IST (before market opens, uses last close)
    - cron: "45 10 * * 1-5"   # 4:15 pm IST (after market close, final prices)
  workflow_dispatch: {}      # lets you press "Run workflow" to test

permissions:
  contents: read
  pages: write
  id-token: write

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install
        run: pip install -U yfinance pandas numpy
      - name: Write agent code
        run: |
          cat > super_agent.py <<'PYEOF'
          #!/usr/bin/env python3
          """
          Super Agent - multi-factor stock screener for Indian markets (NSE).

          Scores every stock on FOUR pillars and outputs BUY / HOLD / SELL with entry,
          stop-loss and targets:
            1. Technical    (40%): trend, momentum, volume, volatility, 52w position
            2. Fundamental  (30%): valuation, profitability, growth, balance sheet
            3. News         (15%): headline sentiment (lexicon, optional VADER)
            4. Global/macro (15%): US/Asia/Europe indices, VIX, India VIX, USDINR, crude, gold, US 10y

          Setup:   pip install yfinance pandas numpy
          Run:     python super_agent.py                     # Nifty-50 sample universe
                   python super_agent.py --universe my.csv   # CSV with a 'symbol' column (e.g. RELIANCE)
                   python super_agent.py --capital 500000 --risk 1 --top 15

          Output: signals.csv + console table. EDUCATIONAL TOOL, NOT INVESTMENT ADVICE.
          No model predicts markets reliably; backtest and paper-trade before using real money.
          """
          import argparse, math, sys, time
          import numpy as np
          import pandas as pd
          import yfinance as yf

          NIFTY50 = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL
          CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO HINDUNILVR
          ICICIBANK INDUSINDBK INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC POWERGRID RELIANCE
          SBILIFE SBIN SHRIRAMFIN SUNPHARMA TATACONSUM TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO WIPRO""".split()

          GLOBAL = {"S&P500": "^GSPC", "Nasdaq": "^IXIC", "Nikkei": "^N225", "HangSeng": "^HSI", "DAX": "^GDAXI",
                    "VIX": "^VIX", "IndiaVIX": "^INDIAVIX", "USDINR": "INR=X", "Brent": "BZ=F", "Gold": "GC=F",
                    "US10Y": "^TNX", "Nifty": "^NSEI"}

          POS = set("beat beats surge surges jump jumps rally record profit growth upgrade upgrades buy outperform strong "
                    "wins order orders expansion dividend bonus rise rises gain gains bullish boost approval acquires".split())
          NEG = set("miss misses fall falls drop plunge plunges loss losses downgrade downgrades sell underperform weak "
                    "probe fraud penalty fine default decline cut cuts bearish ban raid lawsuit resigns slump halts recall".split())


          # ---------- indicators ----------
          def ema(s, n): return s.ewm(span=n, adjust=False).mean()

          def rsi(s, n=14):
              d = s.diff(); up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
              dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
              return 100 - 100 / (1 + up / dn.replace(0, np.nan))

          def atr(df, n=14):
              pc = df.Close.shift()
              tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
              return tr.ewm(alpha=1/n, adjust=False).mean()

          def adx(df, n=14):
              up, dn = df.High.diff(), -df.Low.diff()
              pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
              a = atr(df, n)
              pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
              mdi = 100 * pd.Series(mdm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
              dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
              return dx.ewm(alpha=1/n, adjust=False).mean(), pdi, mdi


          def clamp(x, lo=0, hi=100): return max(lo, min(hi, x))


          # ---------- pillar 1: technical ----------
          def technical(df):
              c = df.Close; last = c.iloc[-1]; pts = []; notes = []
              e20, e50, e200 = ema(c, 20).iloc[-1], ema(c, 50).iloc[-1], ema(c, 200).iloc[-1]
              trend = (last > e20) * 8 + (e20 > e50) * 8 + (e50 > e200) * 9 + (last > e200) * 5   # max 30
              pts.append(trend)
              r = rsi(c).iloc[-1]
              mom = 15 if 50 <= r <= 68 else 10 if 40 <= r < 50 else 6 if r > 68 else 8 if r < 30 else 3  # max 15
              notes.append(f"RSI {r:.0f}"); pts.append(mom)
              macd = ema(c, 12) - ema(c, 26); sig = ema(macd, 9)
              pts.append(8 * (macd.iloc[-1] > sig.iloc[-1]) + 7 * (macd.iloc[-1] > 0))                      # 15
              a, pdi, mdi = adx(df)
              pts.append(10 * (a.iloc[-1] > 20) * (1 if pdi.iloc[-1] > mdi.iloc[-1] else 0) + 5 * (a.iloc[-1] > 25))  # 15
              vr = df.Volume.iloc[-1] / df.Volume.rolling(20).mean().iloc[-1]
              up_day = c.iloc[-1] > c.iloc[-2]
              pts.append(10 if (vr > 1.3 and up_day) else 6 if vr > 0.8 else 2 if (vr > 1.3 and not up_day) else 4)  # 10
              hi52, lo52 = c.tail(252).max(), c.tail(252).min()
              pos = (last - lo52) / (hi52 - lo52) if hi52 > lo52 else 0.5
              pts.append(15 * (0.6 if pos > 0.9 else 1 if pos > 0.5 else 0.5 if pos > 0.3 else 0.2))        # 15
              score = clamp(sum(pts))
              return score, dict(rsi=r, ema20=e20, ema50=e50, ema200=e200, atr=atr(df).iloc[-1], vol_ratio=vr, pos52=pos,
                                 swing_low=df.Low.tail(10).min(), swing_high=df.High.tail(20).max())


          # ---------- pillar 2: fundamental ----------
          def fundamental(info):
              def g(k):
                  v = info.get(k); return v if isinstance(v, (int, float)) and not math.isnan(v) else None
              s, n = 0, 0
              def add(v, rules, w=1):
                  nonlocal s, n
                  if v is None: return
                  n += w; s += w * next(sc for cond, sc in rules if cond(v))
              add(g("trailingPE"), [(lambda x: x <= 0, 10), (lambda x: x < 15, 90), (lambda x: x < 25, 75), (lambda x: x < 40, 50), (lambda x: True, 25)], 1.5)
              add(g("returnOnEquity"), [(lambda x: x > .20, 95), (lambda x: x > .12, 70), (lambda x: x > .05, 40), (lambda x: True, 15)], 1.5)
              add(g("profitMargins"), [(lambda x: x > .15, 90), (lambda x: x > .07, 65), (lambda x: x > 0, 40), (lambda x: True, 10)])
              add(g("revenueGrowth"), [(lambda x: x > .15, 90), (lambda x: x > .05, 65), (lambda x: x > 0, 45), (lambda x: True, 15)])
              add(g("earningsGrowth"), [(lambda x: x > .20, 95), (lambda x: x > .05, 65), (lambda x: x > 0, 45), (lambda x: True, 10)], 1.5)
              add(g("debtToEquity"), [(lambda x: x < 30, 90), (lambda x: x < 100, 65), (lambda x: x < 200, 35), (lambda x: True, 10)])
              add(g("currentRatio"), [(lambda x: x > 1.5, 80), (lambda x: x > 1, 60), (lambda x: True, 25)], .5)
              add(g("dividendYield"), [(lambda x: x > 1, 70), (lambda x: x > 0, 55), (lambda x: True, 45)], .3)
              pt, px = g("targetMeanPrice"), g("currentPrice")
              if pt and px: add((pt - px) / px, [(lambda x: x > .20, 90), (lambda x: x > .08, 70), (lambda x: x > 0, 50), (lambda x: True, 20)])
              return (s / n if n else 50.0), n


          # ---------- pillar 3: news ----------
          def news_score(tk):
              try:
                  items = tk.news or []
              except Exception:
                  items = []
              sc = []
              for it in items[:15]:
                  c = it.get("content", it); title = (c.get("title") or "").lower().replace(",", " ").split()
                  p, m = sum(w in POS for w in title), sum(w in NEG for w in title)
                  if p or m: sc.append((p - m) / (p + m))
              if not sc: return 50.0, 0
              return clamp(50 + 40 * np.mean(sc)), len(sc)


          # ---------- pillar 4: global / macro (same for every stock) ----------
          def _global_raw():
              d = yf.download(list(GLOBAL.values()), period="3mo", progress=False, auto_adjust=True)["Close"]
              ch = lambda t, n=1: d[t].dropna().pct_change(n).iloc[-1] * 100 if t in d else 0
              k = GLOBAL; s = 50.0; parts = {}
              eq = np.mean([ch(k["S&P500"]), ch(k["Nasdaq"]), ch(k["Nikkei"]), ch(k["HangSeng"]), ch(k["DAX"])])
              s += clamp(eq * 8, -15, 15); parts["global_eq_1d%"] = eq
              vix = d[k["VIX"]].dropna().iloc[-1]; s += 8 if vix < 15 else 3 if vix < 20 else -5 if vix < 28 else -12; parts["VIX"] = vix
              ivix = d[k["IndiaVIX"]].dropna().iloc[-1] if k["IndiaVIX"] in d else 15
              s += 5 if ivix < 14 else 0 if ivix < 20 else -8; parts["IndiaVIX"] = ivix
              s += clamp(-ch(k["USDINR"], 5) * 6, -6, 6); parts["USDINR_5d%"] = ch(k["USDINR"], 5)       # rupee weakness hurts
              s += clamp(-ch(k["Brent"], 5) * 1.5, -6, 6); parts["Brent_5d%"] = ch(k["Brent"], 5)       # crude up hurts India
              s += clamp(-(d[k["US10Y"]].dropna().diff(5).iloc[-1]) * 10, -5, 5)                         # yields up hurts EMs
              n50 = d[k["Nifty"]].dropna(); s += 6 if n50.iloc[-1] > n50.rolling(50).mean().iloc[-1] else -6
              return clamp(s), parts


          def global_score():
              for _ in range(3):
                  try: return _global_raw()
                  except Exception as ex: err = ex; time.sleep(2)
              print(f"Global data unavailable ({err}); using neutral 50", file=sys.stderr)
              return 50.0, {"note": "global data unavailable"}


          # ---------- levels & sizing ----------
          def levels(side, t, last, capital, risk_pct):
              a = t["atr"]
              if side == "BUY":
                  entry = last if last <= t["ema20"] + 0.5 * a else t["ema20"] + 0.25 * a    # don't chase extended moves
                  sl = min(entry - 1.5 * a, t["swing_low"] - 0.25 * a)
                  r = entry - sl; t1, t2 = entry + 2 * r, entry + 3 * r
              else:
                  entry = last if last >= t["ema20"] - 0.5 * a else t["ema20"] - 0.25 * a
                  sl = max(entry + 1.5 * a, t["swing_high"] + 0.25 * a)
                  r = sl - entry; t1, t2 = entry - 2 * r, entry - 3 * r
              qty = int((capital * risk_pct / 100) // r) if r > 0 else 0
              return entry, sl, t1, t2, qty


          def get_hist(tk, sym):
              df = None
              try: df = tk.history(period="2y", auto_adjust=True)
              except Exception: pass
              if df is None or df.empty:                      # backup route
                  df = yf.download(sym + ".NS", period="2y", progress=False, auto_adjust=True)
                  if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
              return df.dropna()


          def run(symbols, capital, risk_pct, top):
              gs, gparts = global_score()
              print(f"Global/macro score: {gs:.0f}/100  {{{', '.join(f'{k}: {v:.2f}' for k, v in gparts.items())}}}\n")
              rows, skipped = [], []
              for sym in symbols:
                  try:
                      tk = yf.Ticker(sym + ".NS")
                      df = get_hist(tk, sym)
                      if len(df) < 210: skipped.append(sym); continue
                      info = tk.info or {}
                      ts, t = technical(df); fs, nf = fundamental(info); ns, nn = news_score(tk)
                      total = .40 * ts + .30 * fs + .15 * ns + .15 * gs
                      # guardrails: no BUY against a broken trend or a hostile market
                      side = "BUY" if total >= 63 and ts >= 55 and gs >= 40 else "SELL" if total <= 40 or (ts <= 25 and fs < 50) else "HOLD"
                      last = df.Close.iloc[-1]
                      e = sl = t1 = t2 = q = np.nan
                      if side != "HOLD": e, sl, t1, t2, q = levels(side, t, last, capital, risk_pct)
                      rows.append(dict(symbol=sym, signal=side, score=round(total, 1), tech=round(ts), fund=round(fs), news=round(ns),
                                       ltp=round(last, 2), entry=round(e, 2), stoploss=round(sl, 2), target1=round(t1, 2),
                                       target2=round(t2, 2), qty=q, rsi=round(t["rsi"]), sector=info.get("sector", ""), asof=df.index[-1].date().isoformat()))
                      print(f"{sym:12s} {side:4s} {total:5.1f}", flush=True); time.sleep(0.4)
                  except Exception as ex:
                      skipped.append(sym); print(f"{sym}: skipped ({ex})", file=sys.stderr)
              print(f"\nLoaded {len(rows)} stocks, skipped {len(skipped)}.", "Latest price date:", max((r['asof'] for r in rows), default='none'))
              if not rows: sys.exit('No price data downloaded. In Colab run: !pip install -U yfinance  then Runtime > Restart session, and run again. Yahoo may also be rate-limiting; wait 10 minutes.')
              out = pd.DataFrame(rows).sort_values("score", ascending=False)
              out.to_csv("signals.csv", index=False)
              pd.set_option("display.width", 200)
              print("\nTOP BUYS\n", out[out.signal == "BUY"].head(top).to_string(index=False))
              print("\nTOP SELLS / AVOID\n", out[out.signal == "SELL"].tail(top).to_string(index=False))
              print("\nSaved signals.csv. Feed entry/stoploss/target into the Trade Net Profit Calculator to see after-tax results.")
              return out, gs, gparts


          if __name__ == "__main__":
              ap = argparse.ArgumentParser()
              ap.add_argument("--universe"); ap.add_argument("--capital", type=float, default=500000)
              ap.add_argument("--risk", type=float, default=1.0, help="%% of capital risked per trade")
              ap.add_argument("--top", type=int, default=10)
              a = ap.parse_args()
              syms = pd.read_csv(a.universe)["symbol"].str.strip().tolist() if a.universe else NIFTY50
              run(syms, a.capital, a.risk, a.top)

          PYEOF
          cat > daily_guide.py <<'PYEOF'
          #!/usr/bin/env python3
          """
          Daily Guide: runs super_agent, then writes a mobile-friendly daily trading plan.

            python daily_guide.py                      # Nifty-50, Rs 5 lakh, 1% risk
            python daily_guide.py --capital 300000 --risk 0.5 --universe my.csv

          Creates  guide_YYYY-MM-DD.html  (open on phone)  and  guide_latest.txt
          Optional phone push via Telegram: set env TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.
          Best time to run: after market close (about 4:00 pm IST) for the next day's plan.
          Educational tool, not investment advice.
          """
          import argparse, os, sys, json, datetime as dt, urllib.request, urllib.parse
          import pandas as pd
          import super_agent as sa


          def cost(buy_v, sell_v):  # delivery charges, same as the calculator defaults
              txn = (buy_v + sell_v) * 0.00297 / 100; sebi = (buy_v + sell_v) * 0.0001 / 100
              return (buy_v + sell_v) * 0.001 + txn + sebi + buy_v * 0.00015 + (txn + sebi) * 0.18 + 15.34


          def net(entry, exit_, qty):  # short-term delivery: 20% STCG + 4% cess on positive profit
              pre = (exit_ - entry) * qty - cost(entry * qty, exit_ * qty)
              return pre - (pre * 0.20 * 1.04 if pre > 0 else 0)


          def mood(gs):
              return ("FAVOURABLE: normal position sizes allowed", "#0b7a43") if gs >= 60 else \
                     ("NEUTRAL: be selective, prefer the top 3 only", "#b7791f") if gs >= 45 else \
                     ("CAUTIOUS: halve position sizes or stay in cash", "#c0262d")


          def build(out, gs, gp, capital, risk):
              today = dt.date.today().strftime("%a %d %b %Y"); m, col = mood(gs)
              asof = out["asof"].max() if "asof" in out else "unknown"
              stale = asof != "unknown" and (dt.date.today() - dt.date.fromisoformat(asof)).days > 3
              prices = f"Prices as of {asof}" + (" (STALE: data is old, do not trade on this)" if stale else "")
              buys = out[out.signal == "BUY"].head(8); sells = out[out.signal == "SELL"].sort_values("score").head(8)
              txt = [f"DAILY GUIDE {today}", prices, f"Market mood {gs:.0f}/100 - {m}", ""]
              html = [f"""<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
          <title>Daily Guide {today}</title><style>body{{font:15px system-ui;margin:0;padding:12px;background:#f6f7f9;color:#14171c;max-width:640px;margin:auto}}
          .c{{background:#fff;border:1px solid #e3e6eb;border-radius:12px;padding:12px;margin:10px 0}}.b{{border-left:5px solid #0b7a43}}.s{{border-left:5px solid #c0262d}}
          h1{{font-size:19px}}h2{{font-size:16px;margin:14px 0 4px}}table{{width:100%;font-size:14px}}td:last-child{{text-align:right}}.g{{color:#0b7a43}}.r{{color:#c0262d}}.m{{color:#667085;font-size:12px}}</style></head><body>
          <h1>Daily Guide: {today}</h1><div class=c style="border-left:5px solid {"#c0262d" if stale else "#667085"}"><b>{prices}</b><br><span class=m>Last close during market hours is a delayed live price. Re-run after 4 pm IST for the final close.</span></div><div class=c style="border-left:5px solid {col}"><b>Market mood {gs:.0f}/100</b><br>{m}<br><span class=m>{', '.join(f'{k} {v:.2f}' if isinstance(v,float) else f'{k} {v}' for k,v in gp.items())}</span></div>
          <h2>BUY candidates</h2>"""]
              if buys.empty: html.append("<div class=c>No stock passes the filters today. Staying in cash is a position.</div>"); txt.append("BUY: none today")
              for _, r in buys.iterrows():
                  q = int(r.qty) if r.qty == r.qty else 0
                  risk_amt = (r.entry - r.stoploss) * q
                  n1, nl = net(r.entry, r.target1, q), net(r.entry, r.stoploss, q)
                  html.append(f"""<div class="c b"><b>{r.symbol}</b> &nbsp; score {r.score} (tech {r.tech} / fund {r.fund} / news {r.news}) {r.sector or ''}
          <table><tr><td>Buy near</td><td><b>₹{r.entry}</b> (LTP {r.ltp})</td></tr><tr><td>Stop-loss</td><td class=r>₹{r.stoploss}</td></tr>
          <tr><td>Target 1 / 2</td><td class=g>₹{r.target1} / ₹{r.target2}</td></tr><tr><td>Quantity</td><td>{q} (risk ₹{risk_amt:,.0f})</td></tr>
          <tr><td>Net profit at T1 (after charges + tax)</td><td class=g>₹{n1:,.0f}</td></tr><tr><td>Net loss at stop-loss</td><td class=r>₹{nl:,.0f}</td></tr></table></div>""")
                  txt.append(f"BUY {r.symbol}: entry {r.entry} SL {r.stoploss} T1 {r.target1} T2 {r.target2} qty {q} | net@T1 {n1:,.0f} net@SL {nl:,.0f}")
              html.append("<h2>SELL / AVOID</h2>")
              for _, r in sells.iterrows():
                  html.append(f"<div class='c s'><b>{r.symbol}</b> score {r.score}: weak trend/fundamentals. Avoid new buys; exit if you hold it and it breaks ₹{r.stoploss if r.stoploss==r.stoploss else r.ltp}.</div>")
                  txt.append(f"AVOID {r.symbol} (score {r.score})")
              html.append("""<h2>Rules for today</h2><div class=c><ol>
          <li>Place orders only after 9:30 am. If the price is more than 0.5% above "Buy near", skip it; never chase.</li>
          <li>Put the stop-loss order in as soon as you are filled. Never move it down.</li>
          <li>Sell half at Target 1 and trail the stop to entry; sell the rest at Target 2 or on a stop hit.</li>
          <li>No more than 5 open positions, and stop trading for the day if you lose 2% of capital.</li>
          <li>Check results/news for the stock first. A result date within 3 days means skip it.</li></ol>
          <span class=m>Signals use the last closing prices. Educational tool, not investment advice; you carry all the risk.</span></div></body></html>""")
              return "\n".join(html), "\n".join(txt)


          def telegram(msg):
              t, c = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
              if not (t and c): return
              data = urllib.parse.urlencode({"chat_id": c, "text": msg[:4000]}).encode()
              try: urllib.request.urlopen(f"https://api.telegram.org/bot{t}/sendMessage", data, timeout=20); print("Telegram sent")
              except Exception as e: print("Telegram failed:", e, file=sys.stderr)


          if __name__ == "__main__":
              ap = argparse.ArgumentParser(); ap.add_argument("--universe"); ap.add_argument("--capital", type=float, default=500000)
              ap.add_argument("--risk", type=float, default=1.0); a = ap.parse_args()
              syms = pd.read_csv(a.universe)["symbol"].str.strip().tolist() if a.universe else sa.NIFTY50
              out, gs, gp = sa.run(syms, a.capital, a.risk, 10)
              html, txt = build(out, gs, gp, a.capital, a.risk)
              d = dt.date.today().isoformat()
              open(f"guide_{d}.html", "w", encoding="utf-8").write(html); open("guide_latest.txt", "w", encoding="utf-8").write(txt); open("guide_latest.html", "w", encoding="utf-8").write(html)
              print(f"\nWrote guide_{d}.html and guide_latest.txt"); telegram(txt)

          PYEOF
      - name: Run agent
        env:
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: |
          python daily_guide.py --capital 500000 --risk 1
          mkdir site
          cp guide_*.html site/index.html
          cp signals.csv site/signals.csv
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: site
  deploy:
    needs: build
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v4
        #!/usr/bin/env python3
"""
Super Agent - multi-factor stock screener for Indian markets (NSE).

Scores every stock on FOUR pillars and outputs BUY / HOLD / SELL with entry,
stop-loss and targets:
  1. Technical    (40%): trend, momentum, volume, volatility, 52w position
  2. Fundamental  (30%): valuation, profitability, growth, balance sheet
  3. News         (15%): headline sentiment (lexicon, optional VADER)
  4. Global/macro (15%): US/Asia/Europe indices, VIX, India VIX, USDINR, crude, gold, US 10y

Setup:   pip install yfinance pandas numpy
Run:     python super_agent.py                     # Nifty-50 sample universe
         python super_agent.py --universe my.csv   # CSV with a 'symbol' column (e.g. RELIANCE)
         python super_agent.py --capital 500000 --risk 1 --top 15

Output: signals.csv + console table. EDUCATIONAL TOOL, NOT INVESTMENT ADVICE.
No model predicts markets reliably; backtest and paper-trade before using real money.
"""
import argparse, math, sys, time
import numpy as np
import pandas as pd
import yfinance as yf

NIFTY50 = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL
CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO HINDUNILVR
ICICIBANK INDUSINDBK INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC POWERGRID RELIANCE
SBILIFE SBIN SHRIRAMFIN SUNPHARMA TATACONSUM TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO WIPRO""".split()

GLOBAL = {"S&P500": "^GSPC", "Nasdaq": "^IXIC", "Nikkei": "^N225", "HangSeng": "^HSI", "DAX": "^GDAXI",
          "VIX": "^VIX", "IndiaVIX": "^INDIAVIX", "USDINR": "INR=X", "Brent": "BZ=F", "Gold": "GC=F",
          "US10Y": "^TNX", "Nifty": "^NSEI"}

POS = set("beat beats surge surges jump jumps rally record profit growth upgrade upgrades buy outperform strong "
          "wins order orders expansion dividend bonus rise rises gain gains bullish boost approval acquires".split())
NEG = set("miss misses fall falls drop plunge plunges loss losses downgrade downgrades sell underperform weak "
          "probe fraud penalty fine default decline cut cuts bearish ban raid lawsuit resigns slump halts recall".split())


# ---------- indicators ----------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff(); up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def atr(df, n=14):
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def adx(df, n=14):
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    mdi = 100 * pd.Series(mdm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean(), pdi, mdi


def clamp(x, lo=0, hi=100): return max(lo, min(hi, x))


# ---------- pillar 1: technical ----------
def technical(df):
    c = df.Close; last = c.iloc[-1]; pts = []; notes = []
    e20, e50, e200 = ema(c, 20).iloc[-1], ema(c, 50).iloc[-1], ema(c, 200).iloc[-1]
    trend = (last > e20) * 8 + (e20 > e50) * 8 + (e50 > e200) * 9 + (last > e200) * 5   # max 30
    pts.append(trend)
    r = rsi(c).iloc[-1]
    mom = 15 if 50 <= r <= 68 else 10 if 40 <= r < 50 else 6 if r > 68 else 8 if r < 30 else 3  # max 15
    notes.append(f"RSI {r:.0f}"); pts.append(mom)
    macd = ema(c, 12) - ema(c, 26); sig = ema(macd, 9)
    pts.append(8 * (macd.iloc[-1] > sig.iloc[-1]) + 7 * (macd.iloc[-1] > 0))                      # 15
    a, pdi, mdi = adx(df)
    pts.append(10 * (a.iloc[-1] > 20) * (1 if pdi.iloc[-1] > mdi.iloc[-1] else 0) + 5 * (a.iloc[-1] > 25))  # 15
    vr = df.Volume.iloc[-1] / df.Volume.rolling(20).mean().iloc[-1]
    up_day = c.iloc[-1] > c.iloc[-2]
    pts.append(10 if (vr > 1.3 and up_day) else 6 if vr > 0.8 else 2 if (vr > 1.3 and not up_day) else 4)  # 10
    hi52, lo52 = c.tail(252).max(), c.tail(252).min()
    pos = (last - lo52) / (hi52 - lo52) if hi52 > lo52 else 0.5
    pts.append(15 * (0.6 if pos > 0.9 else 1 if pos > 0.5 else 0.5 if pos > 0.3 else 0.2))        # 15
    score = clamp(sum(pts))
    return score, dict(rsi=r, ema20=e20, ema50=e50, ema200=e200, atr=atr(df).iloc[-1], vol_ratio=vr, pos52=pos,
                       swing_low=df.Low.tail(10).min(), swing_high=df.High.tail(20).max())


# ---------- pillar 2: fundamental ----------
def fundamental(info):
    def g(k):
        v = info.get(k); return v if isinstance(v, (int, float)) and not math.isnan(v) else None
    s, n = 0, 0
    def add(v, rules, w=1):
        nonlocal s, n
        if v is None: return
        n += w; s += w * next(sc for cond, sc in rules if cond(v))
    add(g("trailingPE"), [(lambda x: x <= 0, 10), (lambda x: x < 15, 90), (lambda x: x < 25, 75), (lambda x: x < 40, 50), (lambda x: True, 25)], 1.5)
    add(g("returnOnEquity"), [(lambda x: x > .20, 95), (lambda x: x > .12, 70), (lambda x: x > .05, 40), (lambda x: True, 15)], 1.5)
    add(g("profitMargins"), [(lambda x: x > .15, 90), (lambda x: x > .07, 65), (lambda x: x > 0, 40), (lambda x: True, 10)])
    add(g("revenueGrowth"), [(lambda x: x > .15, 90), (lambda x: x > .05, 65), (lambda x: x > 0, 45), (lambda x: True, 15)])
    add(g("earningsGrowth"), [(lambda x: x > .20, 95), (lambda x: x > .05, 65), (lambda x: x > 0, 45), (lambda x: True, 10)], 1.5)
    add(g("debtToEquity"), [(lambda x: x < 30, 90), (lambda x: x < 100, 65), (lambda x: x < 200, 35), (lambda x: True, 10)])
    add(g("currentRatio"), [(lambda x: x > 1.5, 80), (lambda x: x > 1, 60), (lambda x: True, 25)], .5)
    add(g("dividendYield"), [(lambda x: x > 1, 70), (lambda x: x > 0, 55), (lambda x: True, 45)], .3)
    pt, px = g("targetMeanPrice"), g("currentPrice")
    if pt and px: add((pt - px) / px, [(lambda x: x > .20, 90), (lambda x: x > .08, 70), (lambda x: x > 0, 50), (lambda x: True, 20)])
    return (s / n if n else 50.0), n


# ---------- pillar 3: news ----------
def news_score(tk):
    try:
        items = tk.news or []
    except Exception:
        items = []
    sc = []
    for it in items[:15]:
        c = it.get("content", it); title = (c.get("title") or "").lower().replace(",", " ").split()
        p, m = sum(w in POS for w in title), sum(w in NEG for w in title)
        if p or m: sc.append((p - m) / (p + m))
    if not sc: return 50.0, 0
    return clamp(50 + 40 * np.mean(sc)), len(sc)


# ---------- pillar 4: global / macro (same for every stock) ----------
def _global_raw():
    d = yf.download(list(GLOBAL.values()), period="3mo", progress=False, auto_adjust=True)["Close"]
    ch = lambda t, n=1: d[t].dropna().pct_change(n).iloc[-1] * 100 if t in d else 0
    k = GLOBAL; s = 50.0; parts = {}
    eq = np.mean([ch(k["S&P500"]), ch(k["Nasdaq"]), ch(k["Nikkei"]), ch(k["HangSeng"]), ch(k["DAX"])])
    s += clamp(eq * 8, -15, 15); parts["global_eq_1d%"] = eq
    vix = d[k["VIX"]].dropna().iloc[-1]; s += 8 if vix < 15 else 3 if vix < 20 else -5 if vix < 28 else -12; parts["VIX"] = vix
    ivix = d[k["IndiaVIX"]].dropna().iloc[-1] if k["IndiaVIX"] in d else 15
    s += 5 if ivix < 14 else 0 if ivix < 20 else -8; parts["IndiaVIX"] = ivix
    s += clamp(-ch(k["USDINR"], 5) * 6, -6, 6); parts["USDINR_5d%"] = ch(k["USDINR"], 5)       # rupee weakness hurts
    s += clamp(-ch(k["Brent"], 5) * 1.5, -6, 6); parts["Brent_5d%"] = ch(k["Brent"], 5)       # crude up hurts India
    s += clamp(-(d[k["US10Y"]].dropna().diff(5).iloc[-1]) * 10, -5, 5)                         # yields up hurts EMs
    n50 = d[k["Nifty"]].dropna(); s += 6 if n50.iloc[-1] > n50.rolling(50).mean().iloc[-1] else -6
    return clamp(s), parts


def global_score():
    for _ in range(3):
        try: return _global_raw()
        except Exception as ex: err = ex; time.sleep(2)
    print(f"Global data unavailable ({err}); using neutral 50", file=sys.stderr)
    return 50.0, {"note": "global data unavailable"}


# ---------- levels & sizing ----------
def levels(side, t, last, capital, risk_pct):
    a = t["atr"]
    if side == "BUY":
        entry = last if last <= t["ema20"] + 0.5 * a else t["ema20"] + 0.25 * a    # don't chase extended moves
        sl = min(entry - 1.5 * a, t["swing_low"] - 0.25 * a)
        r = entry - sl; t1, t2 = entry + 2 * r, entry + 3 * r
    else:
        entry = last if last >= t["ema20"] - 0.5 * a else t["ema20"] - 0.25 * a
        sl = max(entry + 1.5 * a, t["swing_high"] + 0.25 * a)
        r = sl - entry; t1, t2 = entry - 2 * r, entry - 3 * r
    qty = int((capital * risk_pct / 100) // r) if r > 0 else 0
    return entry, sl, t1, t2, qty


def run(symbols, capital, risk_pct, top):
    gs, gparts = global_score()
    print(f"Global/macro score: {gs:.0f}/100  {{{', '.join(f'{k}: {v:.2f}' for k, v in gparts.items())}}}\n")
    rows = []
    for sym in symbols:
        try:
            tk = yf.Ticker(sym + ".NS")
            df = tk.history(period="2y", auto_adjust=True).dropna()
            if len(df) < 210: continue
            info = tk.info or {}
            ts, t = technical(df); fs, nf = fundamental(info); ns, nn = news_score(tk)
            total = .40 * ts + .30 * fs + .15 * ns + .15 * gs
            # guardrails: no BUY against a broken trend or a hostile market
            side = "BUY" if total >= 63 and ts >= 55 and gs >= 40 else "SELL" if total <= 40 or (ts <= 25 and fs < 50) else "HOLD"
            last = df.Close.iloc[-1]
            e = sl = t1 = t2 = q = np.nan
            if side != "HOLD": e, sl, t1, t2, q = levels(side, t, last, capital, risk_pct)
            rows.append(dict(symbol=sym, signal=side, score=round(total, 1), tech=round(ts), fund=round(fs), news=round(ns),
                             ltp=round(last, 2), entry=round(e, 2), stoploss=round(sl, 2), target1=round(t1, 2),
                             target2=round(t2, 2), qty=q, rsi=round(t["rsi"]), sector=info.get("sector", "")))
            print(f"{sym:12s} {side:4s} {total:5.1f}", flush=True); time.sleep(0.4)
        except Exception as ex:
            print(f"{sym}: skipped ({ex})", file=sys.stderr)
    if not rows: sys.exit('No data downloaded. Check internet / try again later (Yahoo may be rate-limiting).')
    out = pd.DataFrame(rows).sort_values("score", ascending=False)
    out.to_csv("signals.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nTOP BUYS\n", out[out.signal == "BUY"].head(top).to_string(index=False))
    print("\nTOP SELLS / AVOID\n", out[out.signal == "SELL"].tail(top).to_string(index=False))
    print("\nSaved signals.csv. Feed entry/stoploss/target into the Trade Net Profit Calculator to see after-tax results.")
    return out, gs, gparts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe"); ap.add_argument("--capital", type=float, default=500000)
    ap.add_argument("--risk", type=float, default=1.0, help="%% of capital risked per trade")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    syms = pd.read_csv(a.universe)["symbol"].str.strip().tolist() if a.universe else NIFTY50
    run(syms, a.capital, a.risk, a.top)
    #!/usr/bin/env python3
"""
Daily Guide: runs super_agent, then writes a mobile-friendly daily trading plan.

  python daily_guide.py                      # Nifty-50, Rs 5 lakh, 1% risk
  python daily_guide.py --capital 300000 --risk 0.5 --universe my.csv

Creates  guide_YYYY-MM-DD.html  (open on phone)  and  guide_latest.txt
Optional phone push via Telegram: set env TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.
Best time to run: after market close (about 4:00 pm IST) for the next day's plan.
Educational tool, not investment advice.
"""
import argparse, os, sys, json, datetime as dt, urllib.request, urllib.parse
import pandas as pd
import super_agent as sa


def cost(buy_v, sell_v):  # delivery charges, same as the calculator defaults
    txn = (buy_v + sell_v) * 0.00297 / 100; sebi = (buy_v + sell_v) * 0.0001 / 100
    return (buy_v + sell_v) * 0.001 + txn + sebi + buy_v * 0.00015 + (txn + sebi) * 0.18 + 15.34


def net(entry, exit_, qty):  # short-term delivery: 20% STCG + 4% cess on positive profit
    pre = (exit_ - entry) * qty - cost(entry * qty, exit_ * qty)
    return pre - (pre * 0.20 * 1.04 if pre > 0 else 0)


def mood(gs):
    return ("FAVOURABLE: normal position sizes allowed", "#0b7a43") if gs >= 60 else \
           ("NEUTRAL: be selective, prefer the top 3 only", "#b7791f") if gs >= 45 else \
           ("CAUTIOUS: halve position sizes or stay in cash", "#c0262d")


def build(out, gs, gp, capital, risk):
    today = dt.date.today().strftime("%a %d %b %Y"); m, col = mood(gs)
    buys = out[out.signal == "BUY"].head(8); sells = out[out.signal == "SELL"].sort_values("score").head(8)
    txt = [f"DAILY GUIDE {today}", f"Market mood {gs:.0f}/100 - {m}", ""]
    html = [f"""<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Daily Guide {today}</title><style>body{{font:15px system-ui;margin:0;padding:12px;background:#f6f7f9;color:#14171c;max-width:640px;margin:auto}}
.c{{background:#fff;border:1px solid #e3e6eb;border-radius:12px;padding:12px;margin:10px 0}}.b{{border-left:5px solid #0b7a43}}.s{{border-left:5px solid #c0262d}}
h1{{font-size:19px}}h2{{font-size:16px;margin:14px 0 4px}}table{{width:100%;font-size:14px}}td:last-child{{text-align:right}}.g{{color:#0b7a43}}.r{{color:#c0262d}}.m{{color:#667085;font-size:12px}}</style></head><body>
<h1>Daily Guide: {today}</h1><div class=c style="border-left:5px solid {col}"><b>Market mood {gs:.0f}/100</b><br>{m}<br><span class=m>{', '.join(f'{k} {v:.2f}' if isinstance(v,float) else f'{k} {v}' for k,v in gp.items())}</span></div>
<h2>BUY candidates</h2>"""]
    if buys.empty: html.append("<div class=c>No stock passes the filters today. Staying in cash is a position.</div>"); txt.append("BUY: none today")
    for _, r in buys.iterrows():
        q = int(r.qty) if r.qty == r.qty else 0
        risk_amt = (r.entry - r.stoploss) * q
        n1, nl = net(r.entry, r.target1, q), net(r.entry, r.stoploss, q)
        html.append(f"""<div class="c b"><b>{r.symbol}</b> &nbsp; score {r.score} (tech {r.tech} / fund {r.fund} / news {r.news}) {r.sector or ''}
<table><tr><td>Buy near</td><td><b>₹{r.entry}</b> (LTP {r.ltp})</td></tr><tr><td>Stop-loss</td><td class=r>₹{r.stoploss}</td></tr>
<tr><td>Target 1 / 2</td><td class=g>₹{r.target1} / ₹{r.target2}</td></tr><tr><td>Quantity</td><td>{q} (risk ₹{risk_amt:,.0f})</td></tr>
<tr><td>Net profit at T1 (after charges + tax)</td><td class=g>₹{n1:,.0f}</td></tr><tr><td>Net loss at stop-loss</td><td class=r>₹{nl:,.0f}</td></tr></table></div>""")
        txt.append(f"BUY {r.symbol}: entry {r.entry} SL {r.stoploss} T1 {r.target1} T2 {r.target2} qty {q} | net@T1 {n1:,.0f} net@SL {nl:,.0f}")
    html.append("<h2>SELL / AVOID</h2>")
    for _, r in sells.iterrows():
        html.append(f"<div class='c s'><b>{r.symbol}</b> score {r.score}: weak trend/fundamentals. Avoid new buys; exit if you hold it and it breaks ₹{r.stoploss if r.stoploss==r.stoploss else r.ltp}.</div>")
        txt.append(f"AVOID {r.symbol} (score {r.score})")
    html.append("""<h2>Rules for today</h2><div class=c><ol>
<li>Place orders only after 9:30 am. If the price is more than 0.5% above "Buy near", skip it; never chase.</li>
<li>Put the stop-loss order in as soon as you are filled. Never move it down.</li>
<li>Sell half at Target 1 and trail the stop to entry; sell the rest at Target 2 or on a stop hit.</li>
<li>No more than 5 open positions, and stop trading for the day if you lose 2% of capital.</li>
<li>Check results/news for the stock first. A result date within 3 days means skip it.</li></ol>
<span class=m>Signals use the last closing prices. Educational tool, not investment advice; you carry all the risk.</span></div></body></html>""")
    return "\n".join(html), "\n".join(txt)


def telegram(msg):
    t, c = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (t and c): return
    data = urllib.parse.urlencode({"chat_id": c, "text": msg[:4000]}).encode()
    try: urllib.request.urlopen(f"https://api.telegram.org/bot{t}/sendMessage", data, timeout=20); print("Telegram sent")
    except Exception as e: print("Telegram failed:", e, file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--universe"); ap.add_argument("--capital", type=float, default=500000)
    ap.add_argument("--risk", type=float, default=1.0); a = ap.parse_args()
    syms = pd.read_csv(a.universe)["symbol"].str.strip().tolist() if a.universe else sa.NIFTY50
    out, gs, gp = sa.run(syms, a.capital, a.risk, 10)
    html, txt = build(out, gs, gp, a.capital, a.risk)
    d = dt.date.today().isoformat()
    open(f"guide_{d}.html", "w", encoding="utf-8").write(html); open("guide_latest.txt", "w", encoding="utf-8").write(txt)
    print(f"\nWrote guide_{d}.html and guide_latest.txt"); telegram(txt)
