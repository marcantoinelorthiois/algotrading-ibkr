"""Backtest APPROCHÉ de call spreads sur SPY (même méthode que put_spread_backtest.py).

- vente de call spread (bear call, crédit) : on vend un call OTM, on achète un call plus haut
- achat de call spread (bull call, débit) : on achète un call proche de la monnaie, on vend un call plus haut
vol(K) pour les calls = 0.9 x VIX - CALL_SKEW x ln(K/S) (les calls OTM sont moins chers)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import put_spread_backtest as m  # noqa: E402

CALL_SKEW = 0.3


def call_iv(S, K, vix):
    return max(0.05, 0.9 * vix / 100 - CALL_SKEW * max(0.0, math.log(K / S)) + m.SKEW * max(0.0, math.log(S / K)))


def bs_call(S, K, T, vol):
    return m.bs_put(S, K, T, vol) + S - K * math.exp(-m.R * T)


def cs_value(S, Klow, Khigh, T, vix):
    """Valeur du call spread long (call bas - call haut)."""
    if T <= 0:
        return min(max(S - Klow, 0), Khigh - Klow)
    return bs_call(S, Klow, T, call_iv(S, Klow, vix)) - bs_call(S, Khigh, T, call_iv(S, Khigh, vix))


def call_strike(S, T, vix, delta):
    K = S
    for _ in range(5):
        vol = call_iv(S, K, vix)
        d1 = m.norm.ppf(delta)
        K = S * math.exp(-(d1 * vol * math.sqrt(T) - (m.R + vol * vol / 2) * T))
    return float(round(K))


def run(df, side, capital, delta, width_pct=0.03, risk_pct=0.05, tp=0.5, stop=2.0,
        dte=45, exit_dte=21, max_pos=2, trend=False):
    """side='short' : crédit (bear call) ; side='long' : débit (bull call)."""
    cash, pos, eqs, last = capital, [], [], None
    sign = -1 if side == "short" else 1
    for d, row in df.iterrows():
        S, v = row.spy, row.vix
        keep = []
        for p in pos:
            T = (p["exp"] - d).days / 365
            val = cs_value(S, p["Kl"], p["Kh"], T, v)
            pnl = sign * (val - p["px"])
            close = (p["exp"] - d).days <= exit_dte
            if side == "short":
                close |= (tp and pnl >= tp * p["px"]) or (stop and val >= (1 + stop) * p["px"])
            else:
                close |= (tp and pnl >= 1.0 * p["px"]) or (stop and val <= 0.5 * p["px"])
            if close:
                exitpx = val - sign * 2 * m.SLIP_LEG
                cash += sign * p["n"] * exitpx * 100 - p["n"] * 2 * m.FEE_LEG
            else:
                p["val"] = val
                keep.append(p)
        pos = keep
        ok = (not trend) or (S > row.sma200 if side == "long" else S < row.sma200)
        if ok and len(pos) < max_pos and (last is None or (d - last).days >= 7):
            T = dte / 365
            w = max(1, round(S * width_pct))
            Kl = call_strike(S, T, v, delta)
            Kh = Kl + w
            px = cs_value(S, Kl, Kh, T, v)
            entry = px + sign * 2 * m.SLIP_LEG  # on paie plus cher à l'achat, on reçoit moins à la vente
            risk = (entry if side == "long" else (w - entry)) * 100 + 2 * m.FEE_LEG
            eq = cash + sum(sign * p["n"] * p.get("val", p["px"]) * 100 for p in pos)
            n = int(eq * risk_pct // risk) if px > 0.10 else 0
            if n > 0:
                cash -= sign * n * entry * 100 + n * 2 * m.FEE_LEG
                pos.append(dict(exp=d + pd.Timedelta(days=dte), Kl=Kl, Kh=Kh, px=entry, n=n, val=px))
                last = d
        eqs.append(cash + sum(sign * p["n"] * p.get("val", p["px"]) * 100 for p in pos))
    return pd.Series(eqs, index=df.index)


def st(e, a, b):
    e = e.loc[a:b]
    y = (e.index[-1] - e.index[0]).days / 365.25
    return round(((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1) * 100, 1), round((e / e.cummax() - 1).min() * 100, 1)


def main():
    df = m.load()
    rows = {}
    for cap in (1100, 11000, 55000):
        for side, delta in (("short", 0.16), ("short", 0.30), ("long", 0.50), ("long", 0.70)):
            for trend in (False, True):
                eq = run(df, side, cap, delta, trend=trend)
                name = f"{cap}$ {'vente' if side == 'short' else 'achat'} d{int(delta*100)}{' tendance' if trend else ''}"
                a, b = st(eq, "2005", "2015"), st(eq, "2016", "2026")
                rows[name] = {"2005-15 cagr%": a[0], "2005-15 dd%": a[1], "2016-26 cagr%": b[0], "2016-26 dd%": b[1]}
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
