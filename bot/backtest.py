"""Backtest simple : actions entières, frais IBKR, exécution à la clôture du lendemain."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .risk import RiskManager


def fee(amount: float, pct: float, min_eur: float) -> float:
    return max(abs(amount) * pct, min_eur)


@dataclass
class Result:
    equity: pd.Series
    trades: pd.DataFrame

    def stats(self) -> dict:
        eq = self.equity
        years = (eq.index[-1] - eq.index[0]).days / 365.25
        rets = eq.pct_change().dropna()
        dd = eq / eq.cummax() - 1
        n_years = max(years, 1e-9)
        return {
            "valeur_finale": round(eq.iloc[-1], 2),
            "cagr_pct": round(((eq.iloc[-1] / eq.iloc[0]) ** (1 / n_years) - 1) * 100, 2),
            "max_drawdown_pct": round(dd.min() * 100, 2),
            "sharpe": round(rets.mean() / rets.std() * np.sqrt(252), 2) if rets.std() > 0 else 0.0,
            "nb_ordres": len(self.trades),
            "ordres_par_an": round(len(self.trades) / n_years, 1),
            "frais_totaux": round(self.trades["fee"].sum(), 2) if len(self.trades) else 0.0,
        }


def run_backtest(prices: pd.DataFrame, weights: pd.DataFrame, capital: float,
                 fee_pct: float = 0.0005, fee_min: float = 3.0,
                 risk: RiskManager | None = None) -> Result:
    risk = risk or RiskManager()
    target = weights.shift(1).fillna(0.0)  # signal de la veille, exécuté aujourd'hui
    cash, shares = float(capital), {c: 0 for c in prices.columns}
    equity, trades = [], []
    prev_target = None
    for d, px in prices.iterrows():
        w = target.loc[d]
        if prev_target is None or not w.equals(prev_target):
            value = cash + sum(shares[c] * px[c] for c in shares)
            investable = max(0.0, value - risk.cash_buffer_eur)
            wanted = {c: int(investable * min(w[c], risk.max_position_pct) // px[c]) for c in shares}
            # ventes d'abord, puis achats
            orders = sorted(((c, wanted[c] - shares[c]) for c in shares if wanted[c] != shares[c]),
                            key=lambda x: x[1])
            for c, qty in orders:
                if risk.orders_left(d) == 0:
                    break
                amount = qty * px[c]
                f = fee(amount, fee_pct, fee_min)
                if qty > 0 and amount + f > cash:
                    qty = int((cash - f) // px[c])
                    if qty <= 0:
                        continue
                    amount = qty * px[c]
                cash -= amount + f
                shares[c] += qty
                risk.record_order(d)
                trades.append({"date": d, "ticker": c, "qty": qty, "price": px[c], "fee": f})
            prev_target = w
        equity.append(cash + sum(shares[c] * px[c] for c in shares))
    return Result(pd.Series(equity, index=prices.index, name="equity"),
                  pd.DataFrame(trades, columns=["date", "ticker", "qty", "price", "fee"]))
