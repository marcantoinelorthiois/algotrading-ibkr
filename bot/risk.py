"""Garde-fous appliqués avant tout envoi d'ordre (backtest comme réel)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class RiskManager:
    max_orders_per_week: int = 5
    max_position_pct: float = 1.0
    daily_loss_stop_pct: float = 0.05
    cash_buffer_eur: float = 20.0
    _orders: list[pd.Timestamp] = field(default_factory=list)
    halted: bool = False

    @classmethod
    def from_config(cls, cfg: dict) -> "RiskManager":
        r = cfg.get("risk", {})
        return cls(**{k: r[k] for k in ("max_orders_per_week", "max_position_pct",
                                        "daily_loss_stop_pct", "cash_buffer_eur") if k in r})

    def orders_left(self, when: pd.Timestamp) -> int:
        week = pd.Timestamp(when).to_period("W")
        used = sum(1 for o in self._orders if o.to_period("W") == week)
        return max(0, self.max_orders_per_week - used)

    def record_order(self, when: pd.Timestamp) -> None:
        self._orders.append(pd.Timestamp(when))

    def check_daily_loss(self, prev_value: float, value: float) -> bool:
        """Renvoie True (et bloque le bot) si la perte du jour dépasse le seuil."""
        if prev_value > 0 and (value / prev_value - 1) <= -self.daily_loss_stop_pct:
            self.halted = True
        return self.halted
