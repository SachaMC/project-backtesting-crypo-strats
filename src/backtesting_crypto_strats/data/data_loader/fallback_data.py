"""Source API avec repli sur les CSV en cas d'erreur."""
from __future__ import annotations

import logging

from backtesting_crypto_strats.data.data_loader.data_loader import DataLoader
from backtesting_crypto_strats.exceptions import APIRateLimitError, DataSourceError

logger = logging.getLogger(__name__)


class FallbackData(DataLoader):
    """Interroge `primary` ; à la première erreur d'API, passe sur `backup`."""

    def __init__(self, primary: DataLoader, backup: DataLoader):
        self.primary = primary
        self.backup = backup
        self.used_backup = False

    def _call(self, method: str, *args):
        if not self.used_backup:
            try:
                return getattr(self.primary, method)(*args)
            except (APIRateLimitError, DataSourceError) as exc:
                logger.warning("Erreur API (%s) : passage aux fichiers CSV.", exc)
                self.used_backup = True  # on reste sur les CSV ensuite
        return getattr(self.backup, method)(*args)

    def get_universe(self):
        return self._call("get_universe")

    def get_categories(self):
        return self._call("get_categories")

    def get_theme_members(self, category_id):
        return self._call("get_theme_members", category_id)

    def get_theme_universe(self, category_id=None):
        return self._call("get_theme_universe", category_id)

    def get_market_caps(self, coin_ids):
        return self._call("get_market_caps", coin_ids)

    def get_prices(self, coin_ids, start, end=None):
        return self._call("get_prices", coin_ids, start, end)