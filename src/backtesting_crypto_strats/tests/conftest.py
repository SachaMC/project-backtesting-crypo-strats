"""Fixtures partagées pour les tests unitaires des modules dataloader, strategy et backtest."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtesting_crypto_strats.data.data_loaders.data_loader import DataLoader


class FakeDataLoader(DataLoader):
    """Implémentation minimale de DataLoader en mémoire pour tester Backtest et DataLoader."""

    def __init__(
        self,
        universe: pd.DataFrame,
        prices: pd.DataFrame,
        caps: pd.DataFrame | None = None,
        categories: pd.DataFrame | None = None,
        theme_members: dict[str, pd.DataFrame] | None = None,
        caps_error: Exception | None = None,
    ) -> None:
        """Initialise la source factice en mémoire avec les DataFrames de test fournis."""
        self._universe = universe
        self._prices = prices
        self._caps = caps
        self._categories = categories if categories is not None else pd.DataFrame(
            {"category_id": ["defi", "layer-1"], "name": ["DeFi", "Layer 1"]}
        )
        self._theme_members = theme_members or {}
        self._caps_error = caps_error

    def get_universe(self) -> pd.DataFrame:
        """Retourne une copie de l'univers factice en mémoire."""
        return self._universe.copy()

    def get_categories(self) -> pd.DataFrame:
        """Retourne une copie des catégories factices en mémoire."""
        return self._categories.copy()

    def get_theme_members(self, category_id: str) -> pd.DataFrame:
        """Retourne une copie des membres associés au thème demandé."""
        return self._theme_members[category_id].copy()

    def get_market_caps(self, coin_ids: list[str]) -> pd.DataFrame:
        """Retourne les market caps factices demandées ou lève l'erreur simulée."""
        if self._caps_error is not None:
            raise self._caps_error
        assert self._caps is not None
        cols = [c for c in coin_ids if c in self._caps.columns]
        return self._caps[cols].copy()

    def get_historical_prices(
        self,
        coin_ids: list[str],
        start: datetime,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Retourne les prix historiques factices découpés sur [start, end]."""
        start_ts = pd.Timestamp(start).normalize()
        end_ts = self._prices.index.max() if end is None else pd.Timestamp(end).normalize()
        return self._prices.sort_index().loc[start_ts:end_ts, coin_ids].copy()


@pytest.fixture
def sample_dates() -> pd.DatetimeIndex:
    """Calendrier quotidien de 60 jours (sans fuseau, minuit UTC)."""
    return pd.date_range("2025-01-01", periods=60, freq="D", name="date")


@pytest.fixture
def sample_prices(sample_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Prix déterministes pour 4 actifs avec tendances et volatilités distinctes."""
    t = np.arange(len(sample_dates), dtype=float)
    return pd.DataFrame(
        {
            # bitcoin : hausse régulière, faible volatilité
            "bitcoin": 100.0 + 0.5 * t,
            # ethereum : hausse modérée + petites oscillations
            "ethereum": 50.0 + 0.4 * t + 1.5 * np.sin(t),
            # solana : forte hausse + forte volatilité
            "solana": 20.0 + 0.8 * t + 4.0 * np.cos(t),
            # cardano : baisse régulière + volatilité moyenne
            "cardano": 10.0 - 0.05 * t + 0.3 * np.sin(2 * t),
        },
        index=sample_dates,
    )


@pytest.fixture
def sample_caps(sample_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Market caps déterministes pour les 4 actifs."""
    t = np.arange(len(sample_dates), dtype=float)
    return pd.DataFrame(
        {
            "bitcoin": 1_000_000.0 + 1_000.0 * t,
            "ethereum": 400_000.0 + 500.0 * t,
            "solana": 100_000.0 + 200.0 * t,
            "cardano": 50_000.0 + 50.0 * t,
        },
        index=sample_dates,
    )


@pytest.fixture
def sample_universe() -> pd.DataFrame:
    """Table univers minimale compatible avec Backtest et DataLoader."""
    return pd.DataFrame(
        {
            "coin_id": ["bitcoin", "ethereum", "solana", "cardano"],
            "base": ["BTC", "ETH", "SOL", "ADA"],
            "binance_symbol": ["BTCUSDC", "ETHUSDC", "SOLUSDC", "ADAUSDC"],
            "volume_usd": [5_000_000.0, 3_000_000.0, 1_500_000.0, 500_000.0],
        }
    )


@pytest.fixture
def csv_cache_dir(tmp_path: Path) -> Path:
    """Crée un dossier cache complet (365 jours) prêt pour CSVLoader."""
    dates = pd.date_range("2025-01-01", periods=365, freq="D", name="date")
    t = np.arange(len(dates), dtype=float)

    # bitcoin & ethereum : complets ; solana : trou de 3 jours (comblé par ffill) ;
    # incomplete_short : commence trop tard ; incomplete_gap : trou de 4 jours (> 3j)
    caps = pd.DataFrame(
        {
            "bitcoin": 1_000_000.0 + 100.0 * t,
            "ethereum": 400_000.0 + 50.0 * t,
            "solana": 100_000.0 + 20.0 * t,
            "incomplete_short": 80_000.0 + 10.0 * t,
            "incomplete_gap": 70_000.0 + 10.0 * t,
        },
        index=dates,
    )
    caps.loc[dates[100:103], "solana"] = np.nan  # 3 jours manquants -> toléré
    caps.loc[dates[:10], "incomplete_short"] = np.nan  # démarre après window_start -> exclu
    caps.loc[dates[150:154], "incomplete_gap"] = np.nan  # 4 jours manquants -> exclu
    caps.to_csv(tmp_path / "market_caps.csv", index_label="date")

    prices = pd.DataFrame(
        {
            "bitcoin": 100.0 + 0.2 * t,
            "ethereum": 50.0 + 0.1 * t,
            "solana": 20.0 + 0.05 * t,
        },
        index=dates,
    )
    prices.to_csv(tmp_path / "historical_prices.csv", index_label="date")

    universe = pd.DataFrame(
        {
            "coin_id": ["solana", "bitcoin", "ethereum", "incomplete_short", "incomplete_gap"],
            "base": ["SOL", "BTC", "ETH", "INC1", "INC2"],
            "binance_symbol": ["SOLUSDC", "BTCUSDC", "ETHUSDC", "INC1USDC", "INC2USDC"],
            "volume_usd": [1_500_000.0, 5_000_000.0, 3_000_000.0, 900_000.0, 800_000.0],
        }
    )
    universe.to_csv(tmp_path / "universe.csv", index=False)

    categories = pd.DataFrame(
        {
            "category_id": ["layer-1", "defi"],
            "name": ["Layer 1", "DeFi"],
        }
    )
    categories.to_csv(tmp_path / "categories.csv", index=False)

    theme_l1 = pd.DataFrame(
        {
            "coin_id": ["bitcoin", "solana", "not-on-binance"],
            "symbol": ["BTC", "SOL", "NOB"],
            "name": ["Bitcoin", "Solana", "NotOnBinance"],
            "market_cap_now": [1_000_000.0, 100_000.0, 50_000.0],
        }
    )
    theme_l1.to_csv(tmp_path / "theme_members_layer-1.csv", index=False)

    return tmp_path
