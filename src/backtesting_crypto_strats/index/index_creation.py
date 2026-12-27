"""Calcul des poids des indices à une date de rebalancement."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.backtesting_crypto_strats.data.data_loader.data_load import DataLoad
from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError


MIN_THEME_ASSETS = 5 # taille minimale d'un thème dans l'univers


class IndexCreation:
    """`universe` : DataFrame ou chemin CSV (index = date, colonnes = coin_id)."""

    def __init__(self, source: DataLoad | None = None):
        self.source = source  # sert seulement aux membres d'un thème

    # ------------------------------------------------------------ outils
    @staticmethod
    def _past_data(universe, date) -> pd.DataFrame:
        """Données jusqu'à J-1 : rien de la date J ni après."""
        if isinstance(universe, (str, Path)):
            universe = pd.read_csv(universe, index_col=0, parse_dates=True)
        veille = pd.Timestamp(date).normalize() - pd.Timedelta(days=1)
        data = universe.sort_index().loc[:veille]
        if data.empty or data.index[-1] != veille:
            raise MissingDataError(f"Pas de données au {veille.date()}.")
        return data

    @staticmethod
    def _cap(weights: pd.Series, max_weight: float) -> pd.Series:
        """Plafonne les poids et redistribue l'excédent."""
        if max_weight * len(weights) < 1 - 1e-9:
            raise ValueError(f"Plafond {max_weight} impossible avec {len(weights)} actifs.")
        while (weights > max_weight + 1e-9).any():
            over = weights > max_weight
            excess = (weights[over] - max_weight).sum()
            weights[over] = max_weight
            under = weights < max_weight
            weights[under] += excess * weights[under] / weights[under].sum()
        return weights

    @staticmethod
    def _output(weights: pd.Series, eligible: pd.Index) -> dict:
        df = weights.sort_values(ascending=False).rename_axis("coin_id").reset_index(name="weight")
        return {"weights": df, "universe": list(eligible)}

    def get_eligible_themes(self, universe: pd.DataFrame, themes: list[str]) -> dict[str, int]:
        """{thème: nombre d'actifs dans l'univers}, pour les thèmes assez grands."""
        counts = {t: int(universe.columns.isin(self.source.get_theme_members(t)["coin_id"]).sum())
                  for t in themes}
        return {t: n for t, n in counts.items() if n >= MIN_THEME_ASSETS}

    # ------------------------------------------------------------ indices
    def get_weights_market_index(self, universe, n_asset: int, date,
                                 max_weight: float = 1.0,
                                 is_equal_weighted: bool = False) -> dict:
        """N plus grosses market caps connues à J-1."""
        try:
            caps = self._past_data(universe, date).iloc[-1].dropna()
        except MissingDataError as exc:
            raise MarketCapHistoryError(f"Indice impossible : {exc}") from exc
        if caps.empty:
            raise MarketCapHistoryError("Aucune market cap disponible à cette date.")
        top = caps.nlargest(n_asset)
        weights = pd.Series(1 / len(top), index=top.index) if is_equal_weighted else top / top.sum()
        return self._output(self._cap(weights, max_weight), caps.index)

    def get_weights_thematic_index(self, universe, n_asset: int, date, theme: str,
                                   max_weight: float = 1.0,
                                   is_equal_weighted: bool = False) -> dict:
        """Même logique que l'indice de marché, restreinte à un thème."""
        if self.source is None:
            raise ValueError("Une source de données est nécessaire pour les thèmes.")
        if isinstance(universe, (str, Path)):
            universe = pd.read_csv(universe, index_col=0, parse_dates=True)
        members = self.source.get_theme_members(theme)["coin_id"]
        universe = universe.loc[:, universe.columns.isin(members)]
        if universe.shape[1] < MIN_THEME_ASSETS:
            raise MissingDataError(
                f"Thème {theme} : {universe.shape[1]} actifs dans l'univers, "
                f"minimum {MIN_THEME_ASSETS}.")
        return self.get_weights_market_index(universe, n_asset, date,
                                             max_weight, is_equal_weighted)

    def get_weights_quant_index(self, universe, date, is_equal_weighted: bool,
                                n_asset: int = 10, lookback: int = 30,
                                max_weight: float = 1.0) -> dict:
        """N meilleurs momentums ; `universe` contient ici des PRIX."""
        window = self._past_data(universe, date).iloc[-lookback:]
        if len(window) < lookback:
            raise MissingDataError(f"Il faut {lookback} jours de prix avant le {date}.")
        window = window.dropna(axis=1)  # historique complet sur la fenêtre
        if window.shape[1] == 0:
            raise MissingDataError("Aucun actif avec un historique suffisant.")

        momentum = window.iloc[-1] / window.iloc[0] - 1  # prix J-1 / prix J-30 - 1
        selected = momentum.nlargest(n_asset).index
        if is_equal_weighted:
            weights = pd.Series(1 / len(selected), index=selected)
        else:  # inverse de la volatilité
            vol = window[selected].pct_change().iloc[1:].std()
            if (vol == 0).any():
                raise MissingDataError("Volatilité nulle : prix probablement figés.")
            weights = (1 / vol) / (1 / vol).sum()
        return self._output(self._cap(weights, max_weight), window.columns)