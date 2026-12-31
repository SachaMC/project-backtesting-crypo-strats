"""Moteur de backtesting piloté par configuration pour stratégies crypto long-only."""
from __future__ import annotations

import pandas as pd

from src.backtesting_crypto_strats.backtest.result import BacktestResult
from src.backtesting_crypto_strats.data.data_loaders.data_loader import DataLoader
from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError
from src.backtesting_crypto_strats.strategy.strategy import Strategy

FREQUENCIES = {
    "daily": "D",
    "weekly": "W-MON",
    "monthly": "MS",
    "quarterly": "QS",
}


class Backtest:
    """Moteur de simulation d'une stratégie crypto long-only piloté par dictionnaire."""

    def __init__(self, config: dict):
        """Valide la configuration et prépare la stratégie ainsi que la source de données."""
        required = {"start", "end", "universe", "strategy", "rebalancing", "source"}
        missing = required - config.keys()
        if missing:
            raise ValueError(f"Clés manquantes dans la configuration : {sorted(missing)}")

        self.start = pd.Timestamp(config["start"]).normalize()
        self.end = pd.Timestamp(config["end"]).normalize()
        if self.end <= self.start:
            raise ValueError("La date de fin doit être strictement postérieure à la date de début.")

        rebalancing = config["rebalancing"]
        if rebalancing not in FREQUENCIES:
            raise ValueError(f"Fréquence '{rebalancing}' invalide. Choix : {list(FREQUENCIES)}.")
        self.frequency = FREQUENCIES[rebalancing]

        self.initial_value = float(config.get("initial_value", 100.0))
        if self.initial_value <= 0:
            raise ValueError("La valeur initiale du track record doit être strictement positive.")

        if not isinstance(config["strategy"], Strategy):
            raise ValueError("config['strategy'] doit être une instance de Strategy.")
        if not isinstance(config["source"], DataLoader):
            raise ValueError("config['source'] doit être une instance de DataLoader.")

        self.risk_free_rate = float(config.get("risk_free_rate", 0.0))
        self.universe = config["universe"] if config["universe"] is not None else {}
        self.strategy: Strategy = config["strategy"]
        self.loader: DataLoader = config["source"]

    def _required_history_days(self) -> int:
        """Détermine le nombre de jours d'historique requis par le sélecteur et la pondération."""
        return max(
            getattr(self.strategy.selector, "lookback", 1),
            getattr(self.strategy.weighting, "lookback", 1),
            1,
        )

    def _load_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Charge les prix (avec warmup) et les market caps disponibles, alignés jour par jour."""
        assets = self.universe['coin_id'].tolist()
        first_date = self.start - pd.Timedelta(days=self._required_history_days())
        prices = self.loader.get_historical_prices(assets, first_date, self.end).sort_index()

        if prices.empty or prices.index.max() < self.end:
            last = prices.index.max().date() if not prices.empty else "aucune date"
            raise MissingDataError(f"Prix incomplets : arrêt au {last} (attendu : {self.end.date()}).")

        calendar = pd.date_range(first_date, self.end, freq="D")
        prices = prices.reindex(calendar)

        try:
            caps = self.loader.get_market_caps(list(prices.columns)).sort_index()
        except (MissingDataError, MarketCapHistoryError):
            caps = pd.DataFrame(dtype=float)

        # Pas de remplissage rétroactif : les dates hors fenêtre de 365 j restent NaN
        caps = caps.reindex(index=calendar, columns=prices.columns)
        return prices, caps

    def _eligible_assets(self, prices: pd.DataFrame, date: pd.Timestamp) -> list[str]:
        """Filtre les actifs disposant de l'historique minimal continu jusqu'à la veille (J-1)."""
        veille = date - pd.Timedelta(days=1)
        required = self._required_history_days()
        window = prices.loc[:veille].iloc[-required:]

        if len(window) < required:
            raise MissingDataError(
                f"Historique insuffisant avant le {date.date()} ({len(window)}/{required} jours)."
            )
        eligible = list(window.columns[window.notna().all()])
        if not eligible:
            raise MissingDataError(
                f"Aucun actif ne dispose de {required} jours d'historique continu au {veille.date()}."
            )
        return eligible

    def _compute_target_weights(
        self, prices: pd.DataFrame, caps: pd.DataFrame, date: pd.Timestamp
    ) -> pd.Series:
        """Calcule les poids cibles à une date de rebalancement sur les seuls actifs éligibles."""
        eligible = self._eligible_assets(prices, date)
        try:
            return self.strategy.target_weights(prices[eligible], caps[eligible], date)
        except MarketCapHistoryError as exc:
            raise MarketCapHistoryError(
                f"Market cap indisponible au rebalancement du {date.date()} "
                f"(limite historique de 365 jours CoinGecko) : {exc}"
            ) from exc

    def _rebalancing_dates(self) -> set[pd.Timestamp]:
        """Génère les dates de rebalancement de la période en incluant toujours le jour de départ."""
        dates = set(pd.date_range(self.start, self.end, freq=self.frequency))
        dates.add(self.start)
        return dates

    @staticmethod
    def _compute_turnover(previous: pd.Series, target: pd.Series) -> float:
        """Calcule le turnover simple entre poids dérivés et nouveaux poids cibles."""
        assets = previous.index.union(target.index)
        diff = target.reindex(assets, fill_value=0.0) - previous.reindex(assets, fill_value=0.0)
        return float(diff.abs().sum() / 2)

    @staticmethod
    def _weights_table(weights_by_date: dict[pd.Timestamp, pd.Series]) -> pd.DataFrame:
        """Transforme un historique date -> poids en DataFrame (0 si un actif n'est pas détenu)."""
        return pd.DataFrame.from_dict(weights_by_date, orient="index").fillna(0.0).rename_axis("date")

    def run(self) -> BacktestResult:
        """Exécute la simulation quotidienne (valorisation, dérive et rebalancement à la clôture)."""
        prices, caps = self._load_data()
        days = pd.date_range(self.start, self.end, freq="D")
        rebalancing = self._rebalancing_dates()
        returns = prices.pct_change(fill_method=None).loc[days]
        #returns = prices.ffill().pct_change(fill_method=None).loc[days]

        value = self.initial_value
        weights = pd.Series(dtype=float)
        values: list[float] = []
        daily_weights: dict[pd.Timestamp, pd.Series] = {}
        target_weights: dict[pd.Timestamp, pd.Series] = {}
        turnovers: dict[pd.Timestamp, float] = {}

        for day in days:
            if not weights.empty:
                day_returns = returns.loc[day, weights.index]
                if day_returns.isna().any():
                    raise MissingDataError(f"Prix manquant pour valoriser le portefeuille le {day.date()}.")
                growth = 1.0 + (weights * day_returns).sum()
                value *= growth
                # Entre deux dates de rebalancement, on ne fait aucun achat ni vente :
                # les quantités détenues restent fixes, mais les prix bougent.
                # Par conséquent, un actif qui monte pèse mécaniquement plus lourd dans le portefeuille,
                # et un actif qui baisse pèse moins lourd.
                weights = weights * (1.0 + day_returns) / growth  # dérive des poids avec les prix

            if day in rebalancing:
                new_weights = self._compute_target_weights(prices, caps, day)
                if not weights.empty:
                    turnovers[day] = self._compute_turnover(weights, new_weights)
                weights = new_weights
                target_weights[day] = weights

            values.append(value)
            daily_weights[day] = weights

        return BacktestResult(
            track_record=pd.Series(values, index=days, name="track_record"),
            target_weights=self._weights_table(target_weights),
            daily_weights=self._weights_table(daily_weights),
            risk_free_rate=self.risk_free_rate,
            turnovers=pd.Series(turnovers, name="turnover", dtype=float),
        )


def run_backtest(config: dict) -> BacktestResult:
    """Point d'entrée unique : lance un backtest à partir d'un dictionnaire de configuration."""
    return Backtest(config).run()
