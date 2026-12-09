"""Connexion à Interactive Brokers via ib_async (TWS ou IB Gateway doit tourner sur le Mac).

En mode dry_run, aucun ordre n'est transmis : ils sont seulement journalisés.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# Correspondance symbole Yahoo -> (symbole IBKR, place de cotation, devise)
CONTRACTS = {
    "IWDA.AS": ("IWDA", "AEB", "EUR"),
    "EXSA.DE": ("EXSA", "IBIS", "EUR"),
    "IS3N.DE": ("IS3N", "IBIS", "EUR"),
    "XEON.DE": ("XEON", "IBIS", "EUR"),
}


class IBKRBroker:
    def __init__(self, host: str = "127.0.0.1", port: int = 7497, client_id: int = 17, dry_run: bool = True):
        self.host, self.port, self.client_id, self.dry_run = host, port, client_id, dry_run
        self.ib = None

    def connect(self) -> None:
        from ib_async import IB

        self.ib = IB()
        self.ib.connect(self.host, self.port, clientId=self.client_id)
        log.info("Connecté à IBKR %s:%s", self.host, self.port)

    def _contract(self, ticker: str):
        from ib_async import Stock

        sym, exch, ccy = CONTRACTS[ticker]
        return Stock(sym, exch, ccy)

    def positions(self) -> dict[str, int]:
        inv = {v[0]: k for k, v in CONTRACTS.items()}
        return {inv.get(p.contract.symbol, p.contract.symbol): int(p.position) for p in self.ib.positions()}

    def net_liquidation_eur(self) -> float:
        for v in self.ib.accountSummary():
            if v.tag == "NetLiquidation" and v.currency == "EUR":
                return float(v.value)
        raise RuntimeError("NetLiquidation EUR introuvable")

    def place_market(self, ticker: str, qty: int) -> None:
        action = "BUY" if qty > 0 else "SELL"
        if self.dry_run:
            log.info("[DRY RUN] %s %d %s", action, abs(qty), ticker)
            return
        from ib_async import MarketOrder

        trade = self.ib.placeOrder(self._contract(ticker), MarketOrder(action, abs(qty)))
        log.info("Ordre envoyé : %s", trade)

    def disconnect(self) -> None:
        if self.ib:
            self.ib.disconnect()
