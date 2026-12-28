"""Moteur de backtest.

Convention : à une date de rebalancement J, les poids sont calculés avec les
données jusqu'à J-1 et appliqués à la clôture de J (performance à partir de J+1).
Ni frais ni slippage.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.backtesting_crypto_strats.backtest.result import BacktestResult
from src.backtesting_crypto_strats.data.data_loader.data_loader import DataLoader
from src.backtesting_crypto_strats.exceptions import MissingDataError

logger = logging.getLogger(__name__)

FREQUENCIES = {"daily": "D", "weekly": "W-MON", "monthly": "MS", "quarterly": "QS"}
MIN_THEME_ASSETS = 5


class Backtest:
    def __init__(self, config: dict):
        required = {"start", "end", "universe", "strategy", "rebalancing", "source"}
        missing = required - config.keys()
        if missing:
            raise ValueError(f"Clés manquantes dans la configuration : {sorted(missing)}")

        self.start = pd.Timestamp(config["start"]).normalize()
        self.end = pd.Timestamp(config["end"]).normalize()
        if self.end <= self.start:
            raise ValueError("end doit être postérieure à start.")
        if config["rebalancing"] not in FREQUENCIES:
            raise ValueError(f"rebalancing doit être parmi {list(FREQUENCIES)}.")

        self.frequency = FREQUENCIES[config["rebalancing"]]
        self.universe = config["universe"]
        self.strategy = config["strategy"]
        self.initial_value = config.get("initial_value", 100)
        self.risk_free_rate = config.get("risk_free_rate", 0.0)
        self.loader = self._make_loader(config["source"])

    @staticmethod
    def _make_loader(source) -> DataLoader:
        if isinstance(source, DataLoader):
            return source
        # imports ici : le mode CSV n'a pas besoin des clients API
        from src.backtesting_crypto_strats.data.data_loader.csv_loader import CSVLoader
        if source["type"] == "csv":
            return CSVLoader(source.get("path", "data_cache"))
        if source["type"] == "api":
            from src.backtesting_crypto_strats.data.data_loader.api_loader import APILoader
            return APILoader(cache_dir=source.get("path"))
        raise ValueError("source['type'] doit être 'csv' ou 'api'.")

    # ------------------------------------------------------------ données
    def _assets(self) -> list[str]:
        if "assets" in self.universe:
            return list(self.universe["assets"])
        theme = self.universe.get("theme")  # None = tout l'univers
        assets = self.loader.get_theme_universe(theme)["coin_id"].tolist()
        if theme and len(assets) < MIN_THEME_ASSETS:
            raise MissingDataError(f"Thème {theme} : seulement {len(assets)} actifs.")
        return assets

    def _warmup_days(self) -> int:
        """Historique nécessaire avant la date de début."""
        parts = (self.strategy.selector, self.strategy.weighting)
        return max(getattr(p, "lookback", 1) for p in parts) + 1

    def _load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        assets = self._assets()
        first = self.start - pd.Timedelta(days=self._warmup_days())
        prices = self.loader.get_historical_prices(assets, first, self.end)
        caps = self.loader.get_market_caps(assets)

        absent = sorted(set(assets) - set(prices.columns))
        if absent:
            logger.warning("Actifs sans prix, écartés : %s", absent)
        if prices.index.max() < self.end:
            raise MissingDataError(f"Les prix s'arrêtent au {prices.index.max().date()}.")
        return prices.sort_index(), caps[caps.columns.intersection(prices.columns)]

    # --------------------------------------------------------- simulation
    def run(self) -> BacktestResult:
        prices, caps = self._load()
        days = pd.date_range(self.start, self.end, freq="D")
        rebalancing = set(pd.date_range(self.start, self.end, freq=self.frequency))
        rebalancing.add(self.start)

        # pour valoriser le portefeuille, un trou garde le dernier prix connu
        filled = prices.reindex(prices.index.union(days)).ffill()
        returns = filled.pct_change(fill_method=None).loc[days]

        value = self.initial_value
        weights = pd.Series(dtype=float)
        values, daily, targets = [], {}, {}

        for day in days:
            if not weights.empty:
                r = returns.loc[day, weights.index]
                if r.isna().any():
                    raise MissingDataError(f"Prix manquant le {day.date()}.")
                growth = 1 + (weights * r).sum()
                value *= growth
                weights = weights * (1 + r) / growth  # dérive avec les prix

            if day in rebalancing:
                weights = self.strategy.target_weights(prices, caps, day)
                targets[day] = weights

            values.append(value)
            daily[day] = weights

        return BacktestResult(
            track_record=pd.Series(values, index=days, name="track_record"),
            target_weights=self._table(targets),
            daily_weights=self._table(daily),
            risk_free_rate=self.risk_free_rate,
        )

    @staticmethod
    def _table(weights: dict) -> pd.DataFrame:
        """Une ligne par date, une colonne par actif (0 si non détenu)."""
        return pd.DataFrame.from_dict(weights, orient="index").fillna(0.0).rename_axis("date")