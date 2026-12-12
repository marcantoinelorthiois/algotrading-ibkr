"""Stratégie proposée : acheter une action dont la perf sur 1 mois glissant (21 séances) >= +5 %,
la revendre quand cette perf retombe <= +1 %. Univers : composition actuelle du CAC 40.

Exécution à la clôture du lendemain du signal. Actions entières, frais IBKR (0,05 %, min 3 €),
au plus 5 ordres par semaine. Quand plusieurs signaux, on prend les plus fortes hausses.
Référence : panier équipondéré des mêmes 40 actions conservé (même biais du survivant) et MSCI World.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from bot.data import load_prices
from cac40_list import CAC40

ENTRY, EXIT, LOOK = 0.05, 0.01, 21


def load_universe():
    cols = {}
    for t in CAC40 + ["EUNL.DE"]:
        cols[t] = load_prices([t], start="2009-01-01")[t]
    return pd.concat(cols, axis=1, sort=True).ffill().loc["2010-01-01":]


def run(px, capital=1000.0, slots=3, fee_pct=0.0005, fee_min=3.0, max_orders_week=5):
    stocks = [c for c in px.columns if c != "EUNL.DE"]
    mom = px[stocks].pct_change(LOOK, fill_method=None)
    cash, hold, eq, trades = capital, {}, [], []
    week, used = None, 0
    dates = px.index
    for i in range(1, len(dates)):
        d, prev = dates[i], dates[i - 1]
        p = px.loc[d]
        wk = d.to_period("W")
        if wk != week:
            week, used = wk, 0
        m = mom.loc[prev]
        # ventes
        for t in list(hold):
            if used >= max_orders_week:
                break
            if pd.notna(m.get(t)) and m[t] <= EXIT and pd.notna(p[t]):
                amt = hold[t] * p[t]
                f = max(amt * fee_pct, fee_min)
                cash += amt - f
                trades.append((d, t, -hold[t], p[t], f))
                del hold[t]
                used += 1
        # achats
        cands = m[(m >= ENTRY)].drop(labels=list(hold), errors="ignore").sort_values(ascending=False)
        for t in cands.index:
            if len(hold) >= slots or used >= max_orders_week or pd.isna(p[t]):
                break
            value = cash + sum(q * p[k] for k, q in hold.items() if pd.notna(p[k]))
            budget = min(cash, value / slots)
            qty = int((budget - fee_min) // p[t])
            if qty <= 0:
                continue
            amt = qty * p[t]
            f = max(amt * fee_pct, fee_min)
            if amt + f > cash:
                continue
            cash -= amt + f
            hold[t] = qty
            trades.append((d, t, qty, p[t], f))
            used += 1
        eq.append(cash + sum(q * (p[k] if pd.notna(p[k]) else 0) for k, q in hold.items()))
    return pd.Series(eq, index=dates[1:]), pd.DataFrame(trades, columns=["date", "ticker", "qty", "price", "fee"])


def stats(e, a, b):
    e = e.loc[a:b]
    y = (e.index[-1] - e.index[0]).days / 365.25
    return round(((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1) * 100, 1), round((e / e.cummax() - 1).min() * 100, 1)


def main():
    px = load_universe()
    stocks = [c for c in px.columns if c != "EUNL.DE"]
    ew = (1 + px[stocks].pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    world = px["EUNL.DE"].ffill()
    periods = {"2010-2018": ("2010-02-01", "2018-12-31"), "2019-2026": ("2019-01-01", "2026-12-31")}
    rows = {}
    for name, s in {"CAC40_equipondere_conserve": ew, "MSCI_World_conserve": world}.items():
        for lab, (a, b) in periods.items():
            rows.setdefault(name, {})[f"{lab} cagr%"], rows[name][f"{lab} dd%"] = stats(s, a, b)
    for label, kw in {"1000€ 3 lignes frais réels": dict(capital=1000, slots=3),
                      "1000€ 2 lignes frais réels": dict(capital=1000, slots=2),
                      "100k€ 10 lignes frais réels": dict(capital=100000, slots=10, fee_min=1.25),
                      "100k€ 10 lignes sans frais": dict(capital=100000, slots=10, fee_pct=0, fee_min=0,
                                                         max_orders_week=10**6)}.items():
        eq, tr = run(px, **kw)
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        for lab, (a, b) in periods.items():
            rows.setdefault(label, {})[f"{lab} cagr%"], rows[label][f"{lab} dd%"] = stats(eq, a, b)
        rows[label]["ordres/an"] = round(len(tr) / yrs)
        rows[label]["frais/an €"] = round(tr["fee"].sum() / yrs)
        if label.startswith("1000€ 3"):
            buys = tr[tr.qty > 0].reset_index(drop=True)
            sells = tr[tr.qty < 0]
            # durée moyenne de détention
            hd = []
            for _, s in sells.iterrows():
                b_ = buys[(buys.ticker == s.ticker) & (buys.date <= s.date)].iloc[-1]
                hd.append((s.date - b_.date).days)
            rows[label]["détention moy. jours"] = round(np.mean(hd))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
