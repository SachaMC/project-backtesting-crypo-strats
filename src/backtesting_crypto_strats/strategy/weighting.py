from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError


class Weighting(ABC):
    @abstractmethod
    def weigh(self, prices: pd.DataFrame, caps: pd.DataFrame, assets: list[str]) -> pd.Series:
        """Calcule les poids normalisés (somme égale à 1) pour la liste d'actifs fournie."""
        pass


class EqualWeighting(Weighting):
    def weigh(self, prices, caps, assets):
        """Retourne une série de poids égaux à 1 / len(assets)."""
        return pd.Series(1 / len(assets), index=assets)


class MarketCapWeighting(Weighting):
    def weigh(self, prices, caps, assets):
        """Calcule des poids proportionnels à la dernière market cap connue de chaque actif."""
        last = caps.iloc[-1].reindex(assets)
        if last.isna().any():
            raise MarketCapHistoryError("Market cap manquante pour un actif sélectionné.")
        return last / last.sum()


@dataclass
class InverseVolatilityWeighting(Weighting):
    lookback: int = 30

    def weigh(self, prices, caps, assets):
        """Calcule des poids proportionnels à l'inverse de l'écart-type des rendements quotidiens."""
        window = prices[assets].iloc[-self.lookback:]
        if len(window) < self.lookback or window.isna().any().any():
            raise MissingDataError("Historique de prix incomplet.")
        vol = window.pct_change().iloc[1:].std()
        if (vol == 0).any():
            raise MissingDataError("Volatilité nulle : prix probablement figés.")
        return (1 / vol) / (1 / vol).sum()