
"""Interface commune aux sources de données (API en direct ou CSV locaux).

Le moteur de backtest ne connaît QUE cette classe : changer de source
(API <-> CSV) se fait dans la configuration, sans toucher au moteur.

Convention de format, valable pour toutes les implémentations :
  - tableaux de séries temporelles : index = dates (DatetimeIndex, sans fuseau,
    à minuit UTC), colonnes = coin_id CoinGecko (ex : "bitcoin")
  - le moteur ne voit jamais les symboles Binance (BTCUSDT)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional

import pandas as pd

from binance.client import Client

class DataLoader(ABC):
    """Classe mère abstraite des sources de données."""

    # --- méthodes abstraites
    @abstractmethod
    def get_universe(self) -> pd.DataFrame:
        """Actifs cotés sur Binance. Colonnes : coin_id, base, binance_symbol, volume_usd."""

    @abstractmethod
    def get_categories(self) -> pd.DataFrame:
        """Liste des thèmes. Colonnes : category_id, name."""

    @abstractmethod
    def get_theme_members(self, category_id: str) -> pd.DataFrame:
        """Membres d'un thème. Colonnes : coin_id, symbol, name, market_cap_now, ..."""

    @abstractmethod
    def get_market_caps(self, coin_ids: List[str]) -> pd.DataFrame:
        """Market caps quotidiennes (USD). Index = date, colonnes = coin_id."""

    @abstractmethod
    def get_historical_prices(self,
                              coin_ids: list[str],
                              start: datetime,
                              end: datetime | None = None,
                              frequency: str = Client.KLINE_INTERVAL_1DAY,
                              save: bool = True,
                              ) -> pd.DataFrame:
        """Prix de clôture Binance. Index = date, colonnes = coin_id."""
        pass

    # --- méthode concrète partagée
    def get_theme_universe(self, category_id: Optional[str] = None) -> pd.DataFrame:
        """Univers investissable : actifs Binance, restreints à un thème si demandé."""
        universe = self.get_universe()
        if category_id is None:
            return universe
        members = self.get_theme_members(category_id)
        return universe[universe["coin_id"].isin(members["coin_id"])].reset_index(drop=True)

    # --- utilitaires
    @staticmethod
    def _to_timestamp(dt) -> pd.Timestamp:
        """Date quelconque -> Timestamp sans fuseau, à minuit UTC."""
        ts = pd.Timestamp(dt)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return ts.normalize()
