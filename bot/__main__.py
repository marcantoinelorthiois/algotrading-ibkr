"""Point d'entrée :
    python -m bot compare             # compare les 3 stratégies sur l'historique
    python -m bot backtest            # backtest de la stratégie du config.yaml
    python -m bot run                 # exécution du jour (paper ou réel selon le config)
Option --synthetic pour travailler hors connexion sur des cours simulés.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .config import load_config
from .data import load_prices, synthetic_prices
from .risk import RiskManager
from .strategies import build_weights

STRATEGIES = ["trend_ma", "dual_momentum", "rsi2_mean_reversion"]


def _prices(cfg: dict, synthetic: bool) -> pd.DataFrame:
    tickers = list(dict.fromkeys(cfg["universe"] + [cfg.get("defensive")] if cfg.get("defensive") else cfg["universe"]))
    return synthetic_prices(tickers) if synthetic else load_prices(tickers)


def _backtest(cfg: dict, prices: pd.DataFrame, name: str):
    w = build_weights(name, prices, cfg)
    return run_backtest(prices, w, cfg["capital_eur"], cfg["fees"]["pct"], cfg["fees"]["min_eur"],
                        RiskManager.from_config(cfg))


def cmd_compare(cfg, prices):
    rows = {n: _backtest(cfg, prices, n).stats() for n in STRATEGIES}
    bh = prices[cfg["universe"][0]]
    rows[f"achat_conserve_{cfg['universe'][0]}"] = {
        "valeur_finale": round(cfg["capital_eur"] * bh.iloc[-1] / bh.iloc[0], 2)}
    table = pd.DataFrame(rows).T
    print(f"Période : {prices.index[0].date()} -> {prices.index[-1].date()}")
    print(table.to_string())
    return table


def cmd_run(cfg):
    from .broker_ibkr import IBKRBroker
    from .notify import send_alert

    Path("logs").mkdir(exist_ok=True)
    prices = load_prices(list(dict.fromkeys(cfg["universe"] + [cfg["defensive"]])), refresh=True)
    target = build_weights(cfg["strategy"], prices, cfg).iloc[-1]
    b = cfg["broker"]
    broker = IBKRBroker(b["host"], b["port"], b["client_id"], b["dry_run"])
    broker.connect()
    try:
        risk = RiskManager.from_config(cfg)
        value = broker.net_liquidation_eur()
        held = broker.positions()
        investable = max(0.0, min(value, cfg["capital_eur"]) - risk.cash_buffer_eur)
        last = prices.iloc[-1]
        orders = []
        for t in target.index:
            want = int(investable * min(target[t], risk.max_position_pct) // last[t])
            if want != held.get(t, 0):
                orders.append((t, want - held.get(t, 0)))
        orders.sort(key=lambda x: x[1])  # ventes d'abord
        for t, q in orders[: risk.max_orders_per_week]:
            broker.place_market(t, q)
        lines = [f"{t}: {q:+d}" for t, q in orders] or ["Aucun ordre"]
        send_alert(f"Exécution {pd.Timestamp.today().date()}",
                   f"Stratégie : {cfg['strategy']}\nValeur compte : {value:.2f} EUR\n"
                   f"Dry run : {b['dry_run']}\n\n" + "\n".join(lines))
    except Exception as e:  # toute erreur déclenche une alerte
        send_alert("ERREUR", repr(e))
        raise
    finally:
        broker.disconnect()


def main():
    ap = argparse.ArgumentParser(prog="bot")
    ap.add_argument("command", choices=["compare", "backtest", "run"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.command == "run":
        return cmd_run(cfg)
    prices = _prices(cfg, args.synthetic)
    if args.command == "compare":
        cmd_compare(cfg, prices)
    else:
        r = _backtest(cfg, prices, cfg["strategy"])
        print(r.stats())
        print(r.trades.tail(10).to_string())


if __name__ == "__main__":
    main()
