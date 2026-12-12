"""Piste 1 : MSCI World (EUNL.DE) avec effet de levier modéré + filtre de tendance.

Modèle :
- levier L recalé chaque jour (comme un ETF à levier ou une marge suivie de près) :
  rendement = L x r_jour - (L-1) x coût_emprunt/252
- coût d'emprunt : €STR approché + 1,5 % (marge IBKR), voir FIN_RATE ci-dessous
- quand le filtre est négatif : refuge en cash (0 %) ou en obligations d'État euro (EUNH.DE), sans levier
- chaque bascule coûte 2 ordres à 3 € sur un compte de 1 000 € (0,6 %)
Le signal est lu à la clôture et appliqué le jour de bourse suivant.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from bot.data import load_prices

# €STR (ou EONIA avant 2019) approximatif par année + 1,5 % de marge IBKR
ESTR = {2010: 0.4, 2011: 0.9, 2012: 0.2, 2013: 0.1, 2014: 0.1, 2015: -0.1, 2016: -0.3, 2017: -0.4,
        2018: -0.4, 2019: -0.4, 2020: -0.5, 2021: -0.6, 2022: 0.0, 2023: 3.2, 2024: 3.6, 2025: 2.2, 2026: 2.0}
SPREAD = 1.5
SWITCH_COST = 0.006


def fin_rate(idx):
    return pd.Series([max(ESTR[d.year] + SPREAD, 0.0) / 100 for d in idx], index=idx)


def signal(px: pd.Series, kind: str) -> pd.Series:
    if kind == "aucun":
        return pd.Series(True, index=px.index)
    if kind == "sma200_hebdo":
        raw = px > px.rolling(200).mean()
        per = pd.Series(px.index.to_period("W"), index=px.index)
    else:  # sma10m_mensuel
        per = pd.Series(px.index.to_period("M"), index=px.index)
        month_end = per != per.shift(-1)
        monthly = px[month_end]
        raw_m = monthly > monthly.rolling(10).mean()
        raw = raw_m.reindex(px.index).ffill()
        return raw.fillna(True).astype(bool)
    check = per != per.shift(-1)
    return raw.where(check).ffill().fillna(True).astype(bool)


def simulate(prices, L, kind, refuge):
    r = prices["EUNL.DE"].pct_change().fillna(0)
    rb = prices["EUNH.DE"].pct_change().fillna(0)
    on = signal(prices["EUNL.DE"], kind).shift(1).fillna(True).astype(bool)
    fin = fin_rate(prices.index)
    lev_ret = L * r - (L - 1) * fin / 252
    off_ret = rb if refuge == "oblig" else 0.0 * r
    ret = lev_ret.where(on, off_ret)
    switches = on.ne(on.shift(1)) & on.shift(1).notna()
    switches.iloc[0] = False
    ret = ret - switches.astype(float) * SWITCH_COST
    return (1 + ret).cumprod()


def stats(eq, a, b):
    e = eq.loc[a:b]
    e = e / e.iloc[0]
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    return round((e.iloc[-1] ** (1 / yrs) - 1) * 100, 1), round((e / e.cummax() - 1).min() * 100, 1)


def main():
    prices = load_prices(["EUNL.DE", "EUNH.DE"], start="2009-01-01")
    periods = {"2011-2018": ("2011-01-01", "2018-12-31"), "2019-2026": ("2019-01-01", "2026-12-31")}
    rows = {}
    for L in (1.0, 1.5, 2.0):
        for kind in ("aucun", "sma200_hebdo", "sma10m_mensuel"):
            for refuge in (("cash", "oblig") if kind != "aucun" else ("-",)):
                eq = simulate(prices, L, kind, refuge)
                name = f"x{L} {kind} {refuge}"
                row = {}
                for lab, (a, b) in periods.items():
                    c, d = stats(eq, a, b)
                    row[f"{lab} cagr%"], row[f"{lab} dd%"] = c, d
                sig = signal(prices["EUNL.DE"], kind)
                row["bascules/an"] = round(sig.ne(sig.shift()).sum() / 16.9, 1)
                rows[name] = row
    t = pd.DataFrame(rows).T
    b = t.loc["x1.0 aucun -"]
    t["bat_les_2"] = (t["2011-2018 cagr%"] > b["2011-2018 cagr%"]) & (t["2019-2026 cagr%"] > b["2019-2026 cagr%"])
    print(t.to_string())


if __name__ == "__main__":
    main()
