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
        """Initialise les clients CoinGecko et Binance partageant le même dossier de cache."""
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
        return self._build_universe(self.coingecko.get_universe())["universe"]

    def get_theme_universe(self, theme: str | None = None) -> pd.DataFrame:
        """Même filtre, en ne téléchargeant que les membres du thème."""
        return self._build_universe(self.coingecko.get_theme_universe(theme))["universe"]

    def _build_universe(self,
                        cg_universe: pd.DataFrame,
                        start_date: datetime | None = None) -> dict[str, pd.DataFrame]:
        """Charge market caps et prix une seule fois et filtre les actifs complets."""
        market_caps = self.coingecko.get_market_caps(cg_universe["coin_id"].tolist())
        dates = market_caps.index
        price_start = min(dates.min(), start_date) if start_date is not None else dates.min()

        historical_prices = self.get_historical_prices(
            cg_universe["coin_id"].tolist(), price_start, dates.max()
        )
        full = historical_prices.reindex(dates).notna().all()
        universe = cg_universe[cg_universe["coin_id"].isin(full[full].index)].reset_index(drop=True)
        if universe.empty:
            raise MissingDataError("Aucun actif avec un historique de prix complet.")

        market_caps = market_caps[universe["coin_id"].tolist()]
        historical_prices = historical_prices[universe["coin_id"].tolist()]
        dico = {
            "universe": universe,
            "market_caps": market_caps,
            "historical_prices": historical_prices,
        }
        return dico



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
        self.coingecko.fetch_binance_tickers()
        return self.binance.get_historical_prices(coin_ids, start, end)

    # ------------------------------------------------------------- export

    def save_csv(self, df: pd.DataFrame, name: str, index: bool = False) -> Path:
        """Enregistre un DataFrame au format CSV dans cache_dir sous le nom `<name>.csv`."""
        path = self.cache_dir / f"{name}.csv"
        df.to_csv(path, index=index)
        return path

    def update_themes_csv(self, themes: list[str]) -> dict[str, Path]:
        """Exporte uniquement les fichiers theme_members_<category_id>.csv pour les thèmes choisis."""
        if self.cache_dir is None:
            raise ValueError("cache_dir n'a pas été défini")
        cleaned = list(dict.fromkeys(t.strip() for t in themes if isinstance(t, str) and t.strip()))
        if not cleaned:
            raise ValueError("La liste 'themes' doit contenir au moins un category_id.")

        if not (self.cache_dir / "categories.csv").exists():
            self.save_csv(self.get_categories(), "categories")

        dico_paths: dict[str, Path] = {}
        for category_id in cleaned:
            members = self.get_theme_members(category_id)
            dico_paths[category_id] = self.save_csv(members, f"theme_members_{category_id}")
        return dico_paths

    def update_csv(self, themes: list[str] | None = None) -> dict[str, Path]:
        """Exporte toutes les datas issues de coingecko et binance au format CSV.

        Si `themes` est fourni, exporte également les fichiers `theme_members_<category_id>.csv`
        correspondants dans `cache_dir`.
        """
        if self.cache_dir is None:
            raise ValueError("cache_dir n'a pas été défini")
        dico = self._build_universe(self.coingecko.get_universe())

        universe = dico["universe"]
        categories = self.get_categories()
        market_caps = dico["market_caps"]
        historical_prices = dico["historical_prices"]

        dico_paths = {
            "universe": self.save_csv(universe, "universe"),
            "categories": self.save_csv(categories, "categories"),
            "market_caps": self.save_csv(market_caps, "market_caps", index=True),
            "historical_prices": self.binance.save_prices(historical_prices),
        }

        if themes:
            theme_paths = self.update_themes_csv(themes)
            for category_id, path in theme_paths.items():
                dico_paths[f"theme_members_{category_id}"] = path

        return dico_paths
