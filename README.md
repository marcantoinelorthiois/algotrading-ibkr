# algotrading-ibkr

Bot d'algotrading à fréquence modérée (5 ordres par semaine maximum) pour Interactive Brokers,
pensé pour un petit capital (1 000 €) et des ETF UCITS cotés en euros.

## Démarrage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp config.example.yaml config.yaml      # ajuster la stratégie, le capital, les frais
cp .env.example .env                    # identifiants SMTP pour les alertes e-mail
pytest -q
python -m bot compare                   # compare les 3 stratégies sur l'historique
python -m bot backtest                  # détaille la stratégie choisie
```

## Structure

| Fichier | Rôle |
|---|---|
| `bot/data.py` | cours de clôture Yahoo Finance + cache CSV |
| `bot/strategies.py` | `trend_ma`, `dual_momentum`, `rsi2_mean_reversion` → poids cibles |
| `bot/backtest.py` | backtest en actions entières, frais IBKR, exécution au lendemain |
| `bot/risk.py` | plafond d'ordres par semaine, taille de position, stop de perte journalière |
| `bot/broker_ibkr.py` | connexion TWS / IB Gateway via `ib_async`, mode `dry_run` |
| `bot/notify.py` | alertes e-mail SMTP |

## Exécution sur le Mac (étape 3)

1. Lancer TWS ou IB Gateway en mode **paper**, activer l'API (port 7497 ou 4002).
2. `python -m bot run` (laisser `dry_run: true` au début).
3. Planifier l'exécution quotidienne avec `launchd` ou `cron` (vers 17 h 45, après la clôture européenne).

Aucun ordre réel n'est envoyé tant que `dry_run` est à `true` et que le port pointe sur le compte paper.
