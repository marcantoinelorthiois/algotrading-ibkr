"""Chargement des cours de clôture (Yahoo Finance) avec cache CSV local."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("data_cache")


def load_prices(tickers: list[str], start: str = "2010-01-01", refresh: bool = False) -> pd.DataFrame:
    """Renvoie un DataFrame de clôtures ajustées (index = dates, colonnes = tickers)."""
    CACHE.mkdir(exist_ok=True)
    frames = {}
    for t in tickers:
        f = CACHE / f"{t}.csv"
        if f.exists() and not refresh:
            s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            import yfinance as yf

            df = yf.download(t, start=start, auto_adjust=True, progress=False)
            if df.empty:
                raise RuntimeError(f"Aucune donnée pour {t}")
            s = df["Close"].squeeze()
            s.to_frame(t).to_csv(f)
        frames[t] = s.rename(t)
    prices = pd.concat(frames.values(), axis=1).sort_index()
    return prices.dropna(how="all").ffill().dropna()


def synthetic_prices(tickers: list[str], days: int = 2500, seed: int = 0) -> pd.DataFrame:
    """Cours simulés (marche aléatoire géométrique) pour les tests hors connexion."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=days)
    data = {}
    for i, t in enumerate(tickers):
        drift = 0.0002 + 0.0001 * i
        rets = rng.normal(drift, 0.011, days)
        data[t] = 50 * np.exp(np.cumsum(rets))
    return pd.DataFrame(data, index=idx)
