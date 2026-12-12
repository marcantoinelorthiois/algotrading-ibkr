"""Backtest APPROCHÉ de put credit spreads sur SPY.

Pas de données d'options historiques (payantes) : les primes sont estimées par
Black-Scholes avec une volatilité implicite déduite du VIX et une pente de skew.
Les résultats donnent un ordre de grandeur, pas une promesse.

Hypothèses :
- vol ATM = 0.9 x VIX ; vol(K) = vol ATM + SKEW x ln(S/K) (les puts OTM sont plus chers)
- strikes au dollar, écart (width) fixe entre put vendu et put acheté
- frais IBKR ~0,70 $ par contrat et par jambe + glissement 0,03 $ par jambe, entrée et sortie
- suivi au cours de clôture : un trou d'ouverture peut être pire en réalité
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

R = 0.03
SKEW = 0.8
FEE_LEG = 0.70
SLIP_LEG = 0.03


def bs_put(S, K, T, vol, r=R):
    if T <= 0:
        return max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + vol * vol / 2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def iv(S, K, vix):
    return max(0.05, 0.9 * vix / 100 + SKEW * max(0.0, math.log(S / K)))


def strike_for_delta(S, T, vix, delta):
    K = S
    for _ in range(5):
        vol = iv(S, K, vix)
        d1 = norm.ppf(1 - delta)
        K = S * math.exp(-(d1 * vol * math.sqrt(T) - (R + vol * vol / 2) * T))
    return float(round(K))


def spread_value(S, K1, K2, T, vix):
    return bs_put(S, K1, T, iv(S, K1, vix)) - bs_put(S, K2, T, iv(S, K2, vix))


def load():
    spy = yf.download("SPY", start="2004-01-01", auto_adjust=False, progress=False)["Close"].squeeze()
    vix = yf.download("^VIX", start="2004-01-01", auto_adjust=False, progress=False)["Close"].squeeze()
    adj = yf.download("SPY", start="2004-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
    df = pd.concat({"spy": spy, "vix": vix, "adj": adj}, axis=1).dropna()
    df["sma200"] = df["spy"].rolling(200).mean()
    return df.loc["2005-01-01":]


def run(df, delta=0.16, width=5, dte=45, take_profit=0.5, stop=2.0, exit_dte=21,
        trend_filter=False, capital=1100.0, max_pos=2):
    cash = capital
    open_pos, trades, equity = [], [], []
    last_entry = None
    for d, row in df.iterrows():
        S, vix = row.spy, row.vix
        # gestion des positions ouvertes
        still = []
        for p in open_pos:
            T = (p["exp"] - d).days / 365
            val = spread_value(S, p["K1"], p["K2"], T, vix) if T > 0 else max(0, min(p["K1"] - S, width))
            pnl_ps = p["credit"] - val
            reason = None
            if T <= 0:
                reason = "échéance"
            elif take_profit and pnl_ps >= take_profit * p["credit"]:
                reason = "profit"
            elif stop and val >= (1 + stop) * p["credit"]:
                reason = "stop"
            elif (p["exp"] - d).days <= exit_dte:
                reason = "temps"
            if reason:
                cost = val + 2 * SLIP_LEG if T > 0 else val
                fees = 2 * FEE_LEG if T > 0 and val > 0.05 else 0.0
                cash -= p["n"] * (cost * 100 + fees)
                pnl = p["n"] * ((p["credit"] - cost) * 100 - fees - p["fees_in"])
                trades.append({"open": p["open"], "close": d, "n": p["n"], "pnl": pnl, "reason": reason})
            else:
                p["val"] = val
                still.append(p)
        open_pos = still
        # nouvelle entrée (au plus une par semaine)
        ok_trend = (not trend_filter) or (S > row.sma200)
        week_ok = last_entry is None or (d - last_entry).days >= 7
        if len(open_pos) < max_pos and ok_trend and week_ok:
            T = dte / 365
            K1 = strike_for_delta(S, T, vix, delta)
            K2 = K1 - width
            credit = spread_value(S, K1, K2, T, vix) - 2 * SLIP_LEG
            max_loss = (width - credit) * 100 + 2 * FEE_LEG
            reserved = sum(p["n"] * (width * 100) for p in open_pos)
            n = int((cash - reserved) // max_loss) if credit > 0.10 else 0
            n = min(n, 1)
            if n > 0:
                cash += n * (credit * 100 - 2 * FEE_LEG)
                open_pos.append({"open": d, "exp": d + pd.Timedelta(days=dte), "K1": K1, "K2": K2,
                                 "credit": credit, "n": n, "fees_in": 2 * FEE_LEG, "val": credit})
                last_entry = d
        mtm = cash - sum(p["n"] * p.get("val", p["credit"]) * 100 for p in open_pos)
        equity.append(mtm)
    return pd.Series(equity, index=df.index), pd.DataFrame(trades)


def summarize(eq, tr, start, end):
    e = eq.loc[start:end]
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    t = tr[(tr["open"] >= start) & (tr["open"] <= end)] if len(tr) else tr
    return {
        "cagr%": round(((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1) * 100, 1),
        "dd%": round((e / e.cummax() - 1).min() * 100, 1),
        "trades": len(t),
        "gagnants%": round((t["pnl"] > 0).mean() * 100) if len(t) else 0,
        "pire_trade$": round(t["pnl"].min()) if len(t) else 0,
    }


def main():
    df = load()
    periods = {"2005-2015": ("2005-01-01", "2015-12-31"), "2016-2026": ("2016-01-01", "2026-12-31")}
    rows = {}
    bh = df["adj"]
    for lab, (a, b) in periods.items():
        e = bh.loc[a:b]
        yrs = (e.index[-1] - e.index[0]).days / 365.25
        rows.setdefault("SPY_conserve", {})[f"{lab} cagr%"] = round(((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1) * 100, 1)
        rows["SPY_conserve"][f"{lab} dd%"] = round((e / e.cummax() - 1).min() * 100, 1)
    grid = itertools.product([0.10, 0.16, 0.25], [0.5, None], [2.0, None], [False, True])
    for delta, tp, stop, trend in grid:
        name = f"d{int(delta*100)}_tp{'50' if tp else 'non'}_stop{'2x' if stop else 'non'}{'_tendance' if trend else ''}"
        eq, tr = run(df, delta=delta, take_profit=tp, stop=stop, trend_filter=trend)
        for lab, (a, b) in periods.items():
            for k, v in summarize(eq, tr, a, b).items():
                rows.setdefault(name, {})[f"{lab} {k}"] = v
    t = pd.DataFrame(rows).T
    pd.set_option("display.width", 250)
    print(t.to_string())


if __name__ == "__main__":
    main()
