"""Source de données en direct : combine CoinGecko (univers, thèmes, market caps) et Binance (prix)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.backtesting_crypto_strats.data.api_downloader.binance_data import BinanceData
from src.backtesting_crypto_strats.data.api_downloader.coingecko_data import CoinGeckoData
from src.backtesting_crypto_strats.data.data_loaders.data_loader import DataLoader
from src.backtesting_crypto_strats.exceptions import MissingDataError
from src.backtesting_crypto_strats.utils import _yesterday


class APILoader(DataLoader):
    """Même interface que CSVData, mais interroge les API CoinGecko et Binance."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        quote: str = "USDC",
        coingecko_api_key: str | None = None,
        binance_api_key: str | None = None,
        binance_api_secret: str | None = None,
        binance_calls_per_min: int = 60,
        ):

        cg_kwargs = {"quote": quote, "api_key": coingecko_api_key}
        bn_kwargs = {"api_key": binance_api_key,
                     "api_secret": binance_api_secret,
                     "calls_per_min": binance_calls_per_min}

        if cache_dir is not None:
            cg_kwargs["cache_dir"] = cache_dir
            bn_kwargs["cache_dir"] = cache_dir
            self.cache_dir = Path(cache_dir)

        if not self.cache_dir.is_dir():
            raise MissingDataError(f"Dossier introuvable : {self.cache_dir}")


        self.coingecko = CoinGeckoData(**cg_kwargs)
        self.binance = BinanceData(**bn_kwargs)

    # --------------------------------------------------------- interface
    def get_universe(self) -> pd.DataFrame:
        """Actifs avec market caps ET prix complets sur les mêmes dates."""
        return self._with_full_prices(self.coingecko.get_universe())

    def get_theme_universe(self, category_id: str | None = None) -> pd.DataFrame:
        """Même filtre, en ne téléchargeant que les membres du thème."""
        return self._with_full_prices(self.coingecko.get_theme_universe(category_id))

    def _with_full_prices(self, universe: pd.DataFrame) -> pd.DataFrame:
        dates = self.coingecko.get_market_caps(universe["coin_id"].tolist()).index
        prices = self.binance.get_historical_prices(
            universe["binance_symbol"].tolist(), dates.min(), dates.max())
        self.binance.save_prices(prices)
        full = prices.reindex(dates).notna().all()  # aucun jour manquant
        result = universe[universe["binance_symbol"].isin(full[full].index)]
        if result.empty:
            raise MissingDataError("Aucun actif avec un historique de prix complet.")
        return result.reset_index(drop=True)


    def get_categories(self) -> pd.DataFrame:
        """Liste des thèmes CoinGecko. Colonnes : category_id, name."""
        return self.coingecko.get_categories()

    def get_theme_members(self, category_id: str) -> pd.DataFrame:
        """Membres actuels d'un thème CoinGecko."""
        return self.coingecko.get_theme_members(category_id)

    def get_market_caps(self, coin_ids: list[str]) -> pd.DataFrame:
        """Market caps quotidiennes (USD). Index = date, colonnes = coin_id."""
        return self.coingecko.get_market_caps(coin_ids)

    def get_historical_prices(self,
                              coin_ids: list[str],
                              start: datetime,
                              end: datetime | None = None,
                              ) -> pd.DataFrame:
        """Prix de clôture quotidiens Binance. Index = date, colonnes = coin_id."""
        tickers = self.coingecko.fetch_binance_tickers()
        symbols = tickers.set_index("coin_id")["binance_symbol"].reindex(coin_ids).dropna()
        prices = self.binance.get_historical_prices(symbols.tolist(), start, end)
        return prices.rename(columns={symbol: coin for coin, symbol in symbols.items()})

    # ------------------------------------------------------------- export

    def save_csv(self, df: pd.DataFrame, name: str, index: bool = False) -> Path:
        path = self.cache_dir / f"{name}.csv"
        df.to_csv(path, index=index)
        return path

    def update_csv(self) -> dict[str, Path]:
        """Exporte toutes les datas issues de coingecko et binance au format CSV."""
        if self.cache_dir is None:
            raise ValueError("cache_dir n'a pas été défini")

        universe = self.get_universe()
        coin_ids = universe["coin_id"].tolist()

        start_date = _yesterday() - pd.Timedelta(days=self.binance.DEFAULT_HISTORY_DAYS)
        end_date = _yesterday()
        prices = self.get_historical_prices(coin_ids, start_date, end_date)

        dico_paths = {
            "universe": self.save_csv(universe, f"universe"),
            "categories": self.save_csv(self.get_categories(), "categories"),
            "market_caps": self.save_csv(self.get_market_caps(coin_ids), f"market_caps", index=True),
            "historical_prices": self.binance.save_prices(prices),
        }

        return dico_paths
