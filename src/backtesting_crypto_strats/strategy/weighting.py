from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError


class Weighting(ABC):
    @abstractmethod
    def weigh(self, prices: pd.DataFrame, caps: pd.DataFrame,
              assets: list[str]) -> pd.Series: ...


class EqualWeighting(Weighting):
    def weigh(self, prices, caps, assets):
        return pd.Series(1 / len(assets), index=assets)


class MarketCapWeighting(Weighting):
    def weigh(self, prices, caps, assets):
        last = caps.iloc[-1].reindex(assets)
        if last.isna().any():
            raise MarketCapHistoryError("Market cap manquante pour un actif sélectionné.")
        return last / last.sum()


@dataclass
class InverseVolatilityWeighting(Weighting):
    lookback: int = 30

    def weigh(self, prices, caps, assets):
        window = prices[assets].iloc[-self.lookback:]
        if len(window) < self.lookback or window.isna().any().any():
            raise MissingDataError("Historique de prix incomplet.")
        vol = window.pct_change().iloc[1:].std()
        if (vol == 0).any():
            raise MissingDataError("Volatilité nulle : prix probablement figés.")
        return (1 / vol) / (1 / vol).sum()