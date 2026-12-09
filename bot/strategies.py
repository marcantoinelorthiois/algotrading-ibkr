"""Stratégies : chacune renvoie des poids cibles (lignes = dates, colonnes = tickers).

Les poids sont calculés avec l'information disponible à la clôture du jour t ;
le backtest les exécute à la clôture suivante pour éviter tout biais d'anticipation.
"""
from __future__ import annotations

import pandas as pd


def _last_day_of(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    per = pd.Series(index.to_period(freq), index=index)
    return per != per.shift(-1)


def trend_ma(prices: pd.DataFrame, asset: str, defensive: str | None = None, window: int = 200) -> pd.DataFrame:
    """Suivi de tendance : 100 % sur `asset` si clôture > moyenne mobile, sinon refuge/cash.
    Décision une fois par semaine (vendredi)."""
    p = prices[asset]
    above = p > p.rolling(window).mean()
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    w[asset] = above.astype(float)
    if defensive:
        w[defensive] = (~above).astype(float)
    w[p.rolling(window).mean().isna()] = 0.0
    check = _last_day_of(prices.index, "W")
    return w.where(check).ffill().fillna(0.0)


def dual_momentum(prices: pd.DataFrame, universe: list[str], defensive: str | None = None,
                  lookback: int = 126) -> pd.DataFrame:
    """Momentum dual : chaque fin de mois, 100 % sur l'ETF au meilleur rendement 6 mois,
    à condition qu'il batte le refuge (ou soit positif) ; sinon refuge."""
    mom = prices.pct_change(lookback, fill_method=None)
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    best = mom[universe].fillna(-1e9).idxmax(axis=1)
    best_val = mom[universe].max(axis=1)
    hurdle = mom[defensive] if defensive else 0.0
    for d in prices.index:
        if pd.isna(best_val.loc[d]):
            continue
        h = hurdle.loc[d] if defensive else 0.0
        if best_val.loc[d] > max(h if pd.notna(h) else 0.0, 0.0):
            w.loc[d, best.loc[d]] = 1.0
        elif defensive:
            w.loc[d, defensive] = 1.0
    check = _last_day_of(prices.index, "M")
    return w.where(check).ffill().fillna(0.0)


def rsi(series: pd.Series, n: int = 2) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def rsi2_mean_reversion(prices: pd.DataFrame, asset: str, entry: float = 10, exit_window: int = 5,
                        trend_window: int = 200) -> pd.DataFrame:
    """Retour à la moyenne court terme : achat quand RSI(2) < 10 en tendance haussière,
    vente quand la clôture repasse au-dessus de la moyenne 5 jours. Plus d'ordres."""
    p = prices[asset]
    r = rsi(p)
    trend = p > p.rolling(trend_window).mean()
    exit_ma = p.rolling(exit_window).mean()
    pos, holding = [], False
    for d in prices.index:
        if not holding and trend.loc[d] and r.loc[d] < entry:
            holding = True
        elif holding and p.loc[d] > exit_ma.loc[d]:
            holding = False
        pos.append(1.0 if holding else 0.0)
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    w[asset] = pos
    return w


def build_weights(name: str, prices: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    universe, defensive = cfg["universe"], cfg.get("defensive")
    if name == "trend_ma":
        return trend_ma(prices, universe[0], defensive)
    if name == "dual_momentum":
        return dual_momentum(prices, universe, defensive)
    if name == "rsi2_mean_reversion":
        return rsi2_mean_reversion(prices, universe[0])
    raise ValueError(f"Stratégie inconnue : {name}")
