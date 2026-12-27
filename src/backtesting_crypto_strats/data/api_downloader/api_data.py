"""Classe abstraite commune aux sources de données API (Binance, CoinGecko)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
import datetime

from binance.client import Client
from pycoingecko import CoinGeckoAPI

from src.backtesting_crypto_strats.decorators import rate_limit, retry
from src.backtesting_crypto_strats.exceptions import DataSourceError
from src.backtesting_crypto_strats.utils import _yesterday, _to_timestamp


class APIData(ABC):
    """Regroupe la logique commune aux sources de données en direct via API.

    Les méthodes présentes dans ``BinanceData`` et ``CoinGeckoData`` avec un
    comportement identique ou factorisable sont implémentées ici ; celles qui
    portent le même nom mais diffèrent par leur implémentation (ou leurs
    paramètres de décorateur) sont déclarées abstraites.
    """

    # ---------------------------------------------------------- appel API
    @abstractmethod
    def _client(self) -> Client | CoinGeckoAPI:
        """Initialise le client à la première requête."""
        pass

    def _raw_call(self, endpoint: str, **kwargs):
        """Appelle directement l'endpoint sur le client API."""
        return getattr(self._client, endpoint)(**kwargs)

    @retry(attempts=3, backoff=20.0)
    def _safe_call(self, endpoint: str, **kwargs):
        """Point de passage unique des appels API : rate limit + retry."""
        return self._call(endpoint, **kwargs)



    # ------------------------------------------------------------- cache
    def _load_cache_file(self) -> pd.DataFrame:
        """Charge le fichier CSV de cache s'il existe, sinon renvoie un DataFrame vide."""
        if not self.cache_path.exists():
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        try:
            df = pd.read_csv(self.cache_path, index_col=0, parse_dates=True)
        except (OSError, ValueError) as exc:
            raise DataSourceError(f"Lecture impossible de {self.cache_path} : {exc}") from exc
        df.index = pd.DatetimeIndex(df.index, name="date")
        return df.sort_index()

    def _load_cached_series(self, symbol: str) -> pd.Series | None:
        """Retourne la série non vide associée à ``symbol`` dans le cache, ou ``None``."""
        if symbol not in self._cache.columns:
            return None
        s = self._cache[symbol].dropna()
        return s if not s.empty else None
