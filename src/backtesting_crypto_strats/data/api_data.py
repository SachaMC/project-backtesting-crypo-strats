"""Classe abstraite commune aux sources de données API (Binance, CoinGecko)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from ..decorators import rate_limit
from ..exceptions import DataSourceError


class APIData(ABC):
    """Regroupe la logique commune aux sources de données en direct via API.

    Les méthodes présentes dans ``BinanceData`` et ``CoinGeckoData`` avec un
    comportement identique ou factorisable sont implémentées ici ; celles qui
    portent le même nom mais diffèrent par leur implémentation (ou leurs
    paramètres de décorateur) sont déclarées abstraites.
    """

    def __init__(
        self,
        cache_dir: str | Path = "data_cache",
        cache_filename: str = "cache.csv",
        calls_per_min: int = 60,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / cache_filename
        self._cache = self._load_cache_file()
        self._call = rate_limit(calls_per_min)(self._raw_call)
        self._rejected: set[str] = set()

    # ---------------------------------------------------------- appel API
    @abstractmethod
    def _raw_call(self, endpoint: str, **kwargs):
        """Appelle directement l'endpoint sur le client API.

        Abstraite car ``BinanceData`` passe par la propriété paresseuse
        ``self.client`` tandis que ``CoinGeckoData`` utilise ``self._client``.
        """

    @abstractmethod
    def _safe_call(self, endpoint: str, **kwargs):
        """Point de passage unique des appels API : rate limit + retry.

        Abstraite car la stratégie de retry diffère entre les sources
        (``backoff=2.0`` pour Binance, ``backoff=20.0`` pour CoinGecko).
        """

    # ------------------------------------------------------------ outils
    @staticmethod
    def _yesterday() -> pd.Timestamp:
        """Retourne la date d'hier à minuit UTC (sans fuseau horaire)."""
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        return today - pd.Timedelta(days=1)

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

    def _load_cached_series(self, key: str) -> pd.Series | None:
        """Retourne la série non vide associée à ``key`` dans le cache, ou ``None``."""
        if key not in self._cache.columns:
            return None
        s = self._cache[key].dropna()
        return s if not s.empty else None

    def _save_cache(self) -> None:
        """Persiste ``self._cache`` dans ``self.cache_path``."""
        self._cache.index.name = "date"
        self._cache.to_csv(self.cache_path, index_label="date")
