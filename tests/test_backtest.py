import pandas as pd

from bot.backtest import run_backtest
from bot.config import load_config
from bot.data import synthetic_prices
from bot.risk import RiskManager
from bot.strategies import build_weights

CFG = load_config("config.example.yaml")
TICKERS = CFG["universe"] + [CFG["defensive"]]


def test_strategies_produce_valid_weights():
    prices = synthetic_prices(TICKERS)
    for name in ("trend_ma", "dual_momentum", "rsi2_mean_reversion"):
        w = build_weights(name, prices, CFG)
        assert w.shape == prices.shape
        assert (w.sum(axis=1) <= 1.0 + 1e-9).all()


def test_backtest_respects_order_cap_and_cash():
    prices = synthetic_prices(TICKERS)
    w = build_weights("rsi2_mean_reversion", prices, CFG)
    r = run_backtest(prices, w, 1000, risk=RiskManager(max_orders_per_week=2))
    if len(r.trades):
        per_week = r.trades.groupby(pd.to_datetime(r.trades["date"]).dt.to_period("W")).size()
        assert per_week.max() <= 2
    assert (r.equity > 0).all()


def test_no_lookahead():
    prices = synthetic_prices(TICKERS)
    w = build_weights("dual_momentum", prices, CFG)
    r = run_backtest(prices, w, 1000)
    first_signal = w.ne(0).any(axis=1).idxmax()
    assert r.trades["date"].min() > first_signal
