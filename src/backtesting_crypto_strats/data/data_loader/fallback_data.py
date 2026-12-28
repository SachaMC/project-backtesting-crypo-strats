"""Source qui lit les CSV s'ils suffisent, sinon l'API (avec repli sur les CSV)."""
from __future__ import annotations

import logging

import pandas as pd

from src.backtesting_crypto_strats.data.data_loader.data_loader import DataLoader
from src.backtesting_crypto_strats.exceptions import (
    APIRateLimitError, DataSourceError, MissingDataError)
from src.backtesting_crypto_strats.utils import _to_timestamp, _yesterday

logger = logging.getLogger(__name__)


class FallbackData(DataLoader):
    """`backup` (CSV) s'il couvre la demande, sinon `primary` (API)."""

    def __init__(self, primary: DataLoader, backup: DataLoader):
        self.primary = primary
        self.backup = backup
        self.used_backup = False

    def _call(self, method: str, *args, is_complete=lambda data: True):
        # 1. les CSV suffisent-ils ?
        try:
            data = getattr(self.backup, method)(*args)
            if is_complete(data):
                return data
        except (MissingDataError, DataSourceError):
            pass

        # 2. sinon, l'API
        if not self.used_backup:
            try:
                return getattr(self.primary, method)(*args)
            except (APIRateLimitError, DataSourceError) as exc:
                logger.warning("Erreur API (%s) : passage aux fichiers CSV.", exc)
                self.used_backup = True

        # 3. API indisponible : ce que les CSV contiennent (ou leur erreur)
        data = getattr(self.backup, method)(*args)
        if not is_complete(data):
            logger.warning("%s : les données CSV sont incomplètes.", method)
        return data

    def get_universe(self):
        return self._call("get_universe")

    def get_categories(self):
        return self._call("get_categories")

    def get_theme_members(self, category_id):
        return self._call("get_theme_members", category_id)

    def get_theme_universe(self, category_id=None):
        return self._call("get_theme_universe", category_id)

    def get_market_caps(self, coin_ids):
        def complete(df):
            return set(coin_ids) <= set(df.columns) and df.index.max() >= _yesterday()

        return self._call("get_market_caps", coin_ids, is_complete=complete)

    def get_historical_prices(self, coin_ids, start, end=None,
                              frequency="1d", save=True):
        first = _to_timestamp(start)
        last = _yesterday() if end is None else _to_timestamp(end)

        def complete(df):
            return (df.index.min() <= first and df.index.max() >= last
                    and bool(df.iloc[[0, -1]].notna().all().all()))

        if frequency != "1d":  # CSVLoader ne gère que le quotidien
            return self.primary.get_historical_prices(coin_ids, start, end, frequency, save)
        return self._call("get_historical_prices", coin_ids, start, end,
                          is_complete=complete)