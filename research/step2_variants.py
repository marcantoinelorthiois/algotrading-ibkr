"""Étape 2 : variantes à faible rotation contre le MSCI World conservé (EUNL.DE).

Découpage : apprentissage 2010-2018, validation hors échantillon 2019-aujourd'hui.
Une variante n'est retenue que si elle bat le MSCI World conservé sur LES DEUX périodes,
frais IBKR et actions entières inclus.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from bot.backtest import run_backtest
from bot.data import load_prices
from bot.risk import RiskManager

BENCH = "EUNL.DE"
TICKERS = ["EUNL.DE", "IUSA.DE", "EXSA.DE", "EQQQ.DE", "EUNH.DE", "4GLD.DE"]
CAPITAL, FEE_PCT, FEE_MIN = 1000, 0.0005, 3.0


def rebalance_days(index, freq):
    per = pd.Series(index.to_period(freq), index=index)
    return per != per.shift(-1)


def rotation(prices, universe, lookback, freq, defensive=None, abs_filter=False, buffer=0.0):
    """Top-1 par momentum ; garde la ligne actuelle sauf si un concurrent la bat de `buffer`."""
    mom = prices.pct_change(lookback, fill_method=None)
    chk = rebalance_days(prices.index, freq)
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    current = None
    for d in prices.index:
        if chk[d] and mom.loc[d, universe].notna().all():
            m = mom.loc[d, universe]
            best = m.idxmax()
            if current not in universe or m[best] > m[current] + buffer:
                current = best
            pick = current
            if abs_filter and m[current] <= 0:
                pick = defensive
            w.loc[d] = 0.0
            if pick:
                w.loc[d, pick] = 1.0
        elif chk[d]:
            w.loc[d] = 0.0
        else:
            w.loc[d] = float("nan")
    return w.ffill().fillna(0.0)


def sma_filter(prices, asset, months, defensive=None):
    """Filtre tendance mensuel (moyenne 10 mois façon Faber) sur un seul actif."""
    chk = rebalance_days(prices.index, "M")
    monthly = prices[asset][chk]
    above = monthly > monthly.rolling(months).mean()
    w = pd.DataFrame(float("nan"), index=prices.index, columns=prices.columns)
    for d, a in above.items():
        w.loc[d] = 0.0
        if monthly.rolling(months).mean().notna()[d]:
            w.loc[d, asset if a else defensive] = 1.0 if (a or defensive) else 0.0
    return w.ffill().fillna(0.0)


VARIANTS = {
    "rot_actions_12m_mensuel": lambda p: rotation(p, ["EUNL.DE", "IUSA.DE", "EXSA.DE", "EQQQ.DE"], 252, "M"),
    "rot_actions_12m_trim": lambda p: rotation(p, ["EUNL.DE", "IUSA.DE", "EXSA.DE", "EQQQ.DE"], 252, "Q"),
    "rot_actions_6m_mensuel_marge5": lambda p: rotation(p, ["EUNL.DE", "IUSA.DE", "EXSA.DE", "EQQQ.DE"], 126, "M", buffer=0.05),
    "rot_actions_12m_mensuel_marge5": lambda p: rotation(p, ["EUNL.DE", "IUSA.DE", "EXSA.DE", "EQQQ.DE"], 252, "M", buffer=0.05),
    "dual_mom_12m_or": lambda p: rotation(p, ["EUNL.DE", "IUSA.DE", "EXSA.DE", "EQQQ.DE"], 252, "M", "4GLD.DE", True, 0.05),
    "dual_mom_12m_oblig": lambda p: rotation(p, ["EUNL.DE", "IUSA.DE", "EXSA.DE", "EQQQ.DE"], 252, "M", "EUNH.DE", True, 0.05),
    "world_vs_or_12m": lambda p: rotation(p, ["EUNL.DE", "4GLD.DE"], 252, "M", buffer=0.05),
    "faber_10m_world": lambda p: sma_filter(p, "EUNL.DE", 10, "EUNH.DE"),
}


def stats(eq):
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    dd = (eq / eq.cummax() - 1).min()
    return round(((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) * 100, 2), round(dd * 100, 1)


def evaluate(prices, name, w):
    rows = {}
    for label, (a, b) in {"2010-2018": ("2010-01-01", "2018-12-31"),
                          "2019-2026": ("2019-01-01", None)}.items():
        # 1 an d'historique avant chaque période pour calculer les indicateurs
        p = prices.loc[:b] if b else prices
        start = pd.Timestamp(a)
        r = run_backtest(p, w.loc[p.index], CAPITAL, FEE_PCT, FEE_MIN, RiskManager())
        eq = r.equity.loc[start:]
        # on repart de 1000 € au début de la période : on ne garde que la courbe relative
        if label == "2019-2026":
            r = run_backtest(prices.loc["2018-01-01":], w.loc["2018-01-01":], CAPITAL, FEE_PCT, FEE_MIN, RiskManager())
            eq = r.equity.loc[start:]
        cagr, dd = stats(eq)
        n = len(r.trades[pd.to_datetime(r.trades["date"]) >= start]) if len(r.trades) else 0
        rows[f"{label} cagr%"] = cagr
        rows[f"{label} dd%"] = dd
        rows[f"{label} ordres"] = n
    return rows


def main():
    prices = load_prices(TICKERS, start="2009-01-01")
    print(f"Données : {prices.index[0].date()} -> {prices.index[-1].date()}\n")
    out = {}
    bh = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    bh[BENCH] = 1.0
    out["MSCI_World_conserve"] = evaluate(prices, "bh", bh)
    for name, f in VARIANTS.items():
        out[name] = evaluate(prices, name, f(prices))
    t = pd.DataFrame(out).T
    b = t.loc["MSCI_World_conserve"]
    t["bat_les_2"] = (t["2010-2018 cagr%"] > b["2010-2018 cagr%"]) & (t["2019-2026 cagr%"] > b["2019-2026 cagr%"])
    print(t.to_string())
    return t


if __name__ == "__main__":
    main()
