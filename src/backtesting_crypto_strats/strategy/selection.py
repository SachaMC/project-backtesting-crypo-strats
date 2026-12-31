from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError


class Selector(ABC):
    @abstractmethod
    def select(self, prices: pd.DataFrame, caps: pd.DataFrame) -> list[str]:
        """Retourne la liste des coin_id sélectionnés à partir des données passées."""
        pass


@dataclass
class TopMarketCap(Selector):
    n_assets: int = 10

    def select(self, prices, caps):
        """Retient les n_assets plus grandes market caps à J-1 parmi les actifs cotés."""
        # on écarte les actifs sans prix à J-1
        tradable = prices.iloc[-1].dropna().index
        last = caps.iloc[-1].dropna()
        last = last[last.index.isin(tradable)]
        if last.empty:
            raise MarketCapHistoryError("Aucune market cap disponible.")
        return list(last.nlargest(self.n_assets).index)


@dataclass
class TopMomentum(Selector):
    n_assets: int = 10
    lookback: int = 30

    def select(self, prices, caps):  # caps inutilisé ici
        """Retient les n_assets actifs au plus fort rendement cumulé sur la fenêtre lookback."""
        window = prices.iloc[-self.lookback:]
        if len(window) < self.lookback:
            raise MissingDataError(f"Il faut {self.lookback} jours de prix.")
        window = window.dropna(axis=1)
        if window.shape[1] == 0:
            raise MissingDataError("Aucun actif avec un historique suffisant.")
        momentum = window.iloc[-1] / window.iloc[0] - 1
        return list(momentum.nlargest(self.n_assets).index)

@dataclass
class LowVolatilitySelector(Selector):
    n_assets: int = 10
    lookback: int = 30

    def select(self, prices: pd.DataFrame, caps: pd.DataFrame) -> list[str]:
        """Retient les n_assets actifs à l'écart-type des rendements le plus faible sur lookback."""
        window = prices.iloc[-self.lookback:].dropna(axis=1)
        vol = window.pct_change().iloc[1:].std()
        return list(vol.nsmallest(self.n_assets).index)