"""Source de données locale : relit les CSV exportés par CoinGeckoData (aucun appel API)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.backtesting_crypto_strats.data.data_loaders.data_loader import DataLoader
from src.backtesting_crypto_strats.exceptions import DataSourceError, MissingDataError, UnknownThemeError
from src.backtesting_crypto_strats.utils import _to_timestamp

MAX_MARKET_CAP_DAYS = 365
MAX_MARKET_CAP_GAP_DAYS = 3


class CSVLoader(DataLoader):
    """Mêmes méthodes et mêmes formats que la source en direct."""

    def __init__(self,
                 cache_dir: str | Path,
                 ):
        """Initialise le loader CSV et vérifie l'existence du dossier de cache."""
        if cache_dir is None:
            raise ValueError("cache_dir n'a pas été défini")
        self.cache_dir = Path(cache_dir)
        if not self.cache_dir.is_dir():
            raise MissingDataError(f"Dossier introuvable : {self.cache_dir}")

    # ----------------------------------------------------------- lecture
    def _read(self, filename: str, **kwargs) -> pd.DataFrame:
        """Lit un fichier CSV dans cache_dir et lève une erreur s'il est absent, illisible ou vide."""
        path = self.cache_dir / filename
        if not path.exists():
            raise MissingDataError(f"Fichier manquant : {path}")
        try:
            df = pd.read_csv(path, **kwargs)
        except (OSError, ValueError) as exc:
            raise DataSourceError(f"Lecture impossible de {path} : {exc}") from exc
        if df.empty:
            raise MissingDataError(f"Fichier vide : {path}")
        return df

    def _files(self, name: str) -> list[str]:
        """name.csv et les exports par thème name_<thème>.csv."""
        paths = [*self.cache_dir.glob(f"{name}.csv"), *self.cache_dir.glob(f"{name}_*.csv")]
        if not paths:
            raise MissingDataError(f"Aucun fichier {name}.csv dans {self.cache_dir}")
        return [p.name for p in sorted(paths)]

    def _complete_caps(self) -> pd.DataFrame:
        """Coins couvrant toute la fenêtre qui finit à la dernière date du fichier."""
        caps = self._read("market_caps.csv", index_col=0, parse_dates=True).sort_index()
        end = caps.index.max()
        start = end - pd.Timedelta(days=MAX_MARKET_CAP_DAYS - 2)
        calendar = pd.date_range(caps.index.min(), end, freq="D", name="date")
        filled = caps.reindex(calendar).ffill(limit=MAX_MARKET_CAP_GAP_DAYS)
        window = filled.loc[start:end]
        keep = [c for c in caps.columns
                if caps[c].first_valid_index() is not None
                and caps[c].first_valid_index() <= start
                and caps[c].last_valid_index() >= end
                and window[c].notna().all()]
        return window[keep]

    # --------------------------------------------------------- interface
    def get_universe(self) -> pd.DataFrame:
        """Charge l'univers CSV filtré aux actifs ayant des market caps complètes, trié par volume."""
        frames = [self._read(f) for f in self._files("universe")]
        universe = pd.concat(frames).drop_duplicates("coin_id")
        universe = universe[universe["coin_id"].isin(self._complete_caps().columns)]
        if universe.empty:
            raise MissingDataError("Aucun coin avec un historique de market cap complet.")
        return universe.sort_values("volume_usd", ascending=False).reset_index(drop=True)

    def get_categories(self) -> pd.DataFrame:
        """Retourne la table des thèmes depuis categories.csv."""
        return self._read("categories.csv")

    def get_theme_members(self, category_id: str) -> pd.DataFrame:
        """Retourne les membres d'un thème depuis son fichier CSV dédié."""
        if category_id not in set(self.get_categories()["category_id"]):
            raise UnknownThemeError(f"Thème inconnu : {category_id}")
        return self._read(f"theme_members_{category_id}.csv")

    def get_market_caps(self, coin_ids: list[str]) -> pd.DataFrame:
        """Retourne les market caps quotidiennes complètes pour les coin_id demandés."""
        caps = self._complete_caps()
        found = [c for c in coin_ids if c in caps.columns]
        if not found:
            raise MissingDataError("Aucune market cap disponible pour ces coins.")
        return caps[found]

    def get_historical_prices(self, coin_ids: list[str],
                              start: datetime,
                              end: datetime | None = None) -> pd.DataFrame:
        """Retourne les prix historiques quotidiens des coin_id sur la période [start, end]."""
        prices = None
        for f in self._files("historical_prices"):
            df = self._read(f, index_col=0, parse_dates=True)
            prices = df if prices is None else prices.combine_first(df)

        missing = [c for c in coin_ids if c not in prices.columns]
        if missing:
            raise MissingDataError(f"Pas de prix pour : {missing}")

        start = _to_timestamp(dt=start, normalize=True)
        end = prices.index.max() if end is None else _to_timestamp(dt=end, normalize=True)
        if start < prices.index.min():
            raise MissingDataError(f"Les prix commencent le {prices.index.min().date()}.")

        result = prices.sort_index().loc[start:end, coin_ids]
        if result.empty:
            raise MissingDataError("Aucun prix sur la période demandée.")
        return result