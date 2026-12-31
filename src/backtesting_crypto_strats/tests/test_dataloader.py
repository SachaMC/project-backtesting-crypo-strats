"""Tests unitaires pour le module data_loaders (DataLoader, CSVLoader, APILoader)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.backtesting_crypto_strats.data.data_loaders.api_loader import APILoader
from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader
from src.backtesting_crypto_strats.data.data_loaders.data_loader import DataLoader
from src.backtesting_crypto_strats.exceptions import (
    DataSourceError,
    MissingDataError,
    UnknownThemeError,
)
from src.backtesting_crypto_strats.tests.conftest import FakeDataLoader


# =============================================================================
# DataLoader (interface abstraite et méthode partagée get_theme_universe)
# =============================================================================


class TestDataLoader:
    def test_cannot_instantiate_abstract_class(self):
        """Vérifie que la classe abstraite DataLoader ne peut pas être instanciée directement."""
        with pytest.raises(TypeError):
            DataLoader()

    def test_get_theme_universe_none_returns_full_universe(self, sample_universe, sample_prices):
        """Vérifie que get_theme_universe(None) renvoie l'univers complet sans filtrage."""
        loader = FakeDataLoader(universe=sample_universe, prices=sample_prices)
        result = loader.get_theme_universe(None)
        pd.testing.assert_frame_equal(result, sample_universe)

    def test_get_theme_universe_filters_by_theme_members(self, sample_universe, sample_prices):
        """Vérifie que get_theme_universe restreint l'univers aux seuls membres du thème présents sur Binance."""
        members = pd.DataFrame({"coin_id": ["ethereum", "cardano", "unknown-coin"]})
        loader = FakeDataLoader(
            universe=sample_universe,
            prices=sample_prices,
            theme_members={"defi": members},
        )
        result = loader.get_theme_universe("defi")
        assert result["coin_id"].tolist() == ["ethereum", "cardano"]
        assert list(result.index) == [0, 1]


# =============================================================================
# CSVLoader
# =============================================================================


class TestCSVLoader:
    def test_init_raises_if_cache_dir_none(self):
        """Vérifie que CSVLoader lève ValueError si cache_dir vaut None."""
        with pytest.raises(ValueError, match="cache_dir"):
            CSVLoader(cache_dir=None)

    def test_init_raises_if_cache_dir_missing(self, tmp_path: Path):
        """Vérifie que CSVLoader lève MissingDataError si le dossier cache n'existe pas."""
        with pytest.raises(MissingDataError, match="Dossier introuvable"):
            CSVLoader(cache_dir=tmp_path / "does_not_exist")

    def test_get_universe_filters_incomplete_and_sorts_by_volume(self, csv_cache_dir: Path):
        """Vérifie que get_universe filtre les actifs aux market caps incomplètes et trie par volume décroissant."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        universe = loader.get_universe()
        # Seuls bitcoin, ethereum et solana ont une market cap complète (gap <= 3j)
        assert universe["coin_id"].tolist() == ["bitcoin", "ethereum", "solana"]
        assert universe["volume_usd"].is_monotonic_decreasing

    def test_get_universe_merges_theme_exports_and_deduplicates(self, csv_cache_dir: Path):
        """Vérifie que get_universe fusionne universe.csv et universe_*.csv en supprimant les doublons."""
        extra = pd.DataFrame(
            {
                "coin_id": ["bitcoin", "solana"],
                "base": ["BTC", "SOL"],
                "binance_symbol": ["BTCUSDC", "SOLUSDC"],
                "volume_usd": [9_999_999.0, 1_500_000.0],
            }
        )
        extra.to_csv(csv_cache_dir / "universe_extra.csv", index=False)

        loader = CSVLoader(cache_dir=csv_cache_dir)
        universe = loader.get_universe()
        assert universe["coin_id"].is_unique
        assert set(universe["coin_id"]) == {"bitcoin", "ethereum", "solana"}

    def test_get_universe_raises_when_no_coin_has_complete_caps(self, csv_cache_dir: Path):
        """Vérifie que get_universe lève MissingDataError si aucun actif n'a un historique de market cap complet."""
        only_incomplete = pd.DataFrame(
            {
                "coin_id": ["incomplete_short"],
                "base": ["INC1"],
                "binance_symbol": ["INC1USDC"],
                "volume_usd": [100.0],
            }
        )
        only_incomplete.to_csv(csv_cache_dir / "universe.csv", index=False)

        loader = CSVLoader(cache_dir=csv_cache_dir)
        with pytest.raises(MissingDataError, match="historique de market cap complet"):
            loader.get_universe()

    def test_get_universe_raises_when_file_missing(self, tmp_path: Path):
        """Vérifie que get_universe lève MissingDataError si aucun fichier universe.csv n'existe."""
        loader = CSVLoader(cache_dir=tmp_path)
        with pytest.raises(MissingDataError, match="Aucun fichier universe.csv"):
            loader.get_universe()

    def test_get_categories(self, csv_cache_dir: Path):
        """Vérifie la lecture correcte des thèmes depuis categories.csv."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        cats = loader.get_categories()
        assert list(cats.columns) == ["category_id", "name"]
        assert set(cats["category_id"]) == {"layer-1", "defi"}

    def test_get_categories_raises_on_empty_file(self, csv_cache_dir: Path):
        """Vérifie qu'un CSV contenant uniquement des en-têtes (DataFrame vide) lève MissingDataError."""
        pd.DataFrame(columns=["category_id", "name"]).to_csv(
            csv_cache_dir / "categories.csv", index=False
        )
        loader = CSVLoader(cache_dir=csv_cache_dir)
        with pytest.raises(MissingDataError, match="Fichier vide"):
            loader.get_categories()

    def test_read_raises_data_source_error_on_corrupted_csv(self, csv_cache_dir: Path):
        """Vérifie qu'un fichier CSV illisible ou totalement vide (0 octet) lève DataSourceError."""
        (csv_cache_dir / "categories.csv").write_text("", encoding="utf-8")
        loader = CSVLoader(cache_dir=csv_cache_dir)
        with pytest.raises(DataSourceError, match="Lecture impossible"):
            loader.get_categories()

    def test_get_theme_members_valid_and_unknown(self, csv_cache_dir: Path):
        """Vérifie la lecture des membres d'un thème valide et la levée de UnknownThemeError sinon."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        members = loader.get_theme_members("layer-1")
        assert members["coin_id"].tolist() == ["bitcoin", "solana", "not-on-binance"]

        with pytest.raises(UnknownThemeError, match="inexistant"):
            loader.get_theme_members("inexistant")

    def test_get_theme_members_missing_file_for_known_theme(self, csv_cache_dir: Path):
        """Vérifie que get_theme_members lève MissingDataError si le fichier du thème connu est absent."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        with pytest.raises(MissingDataError, match="Fichier manquant"):
            loader.get_theme_members("defi")

    def test_get_theme_universe_filters_correctly(self, csv_cache_dir: Path):
        """Vérifie que get_theme_universe croise correctement l'univers CSV et les membres du thème."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        theme_u = loader.get_theme_universe("layer-1")
        assert theme_u["coin_id"].tolist() == ["bitcoin", "solana"]

    def test_get_market_caps_returns_complete_and_fills_small_gap(self, csv_cache_dir: Path):
        """Vérifie que get_market_caps comble les trous <= 3 jours par ffill et écarte les séries incomplètes."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        caps = loader.get_market_caps(["bitcoin", "solana", "incomplete_gap", "unknown"])
        assert list(caps.columns) == ["bitcoin", "solana"]
        assert not caps.isna().any().any()
        assert len(caps) == 364  # [end - 363j, end]

    def test_get_market_caps_raises_if_none_found(self, csv_cache_dir: Path):
        """Vérifie que get_market_caps lève MissingDataError si aucun coin demandé n'est disponible."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        with pytest.raises(MissingDataError, match="Aucune market cap disponible"):
            loader.get_market_caps(["incomplete_short", "incomplete_gap", "ghost"])

    def test_get_historical_prices_slicing_and_default_end(self, csv_cache_dir: Path):
        """Vérifie le découpage par dates [start, end] et le comportement par défaut lorsque end=None."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        prices = loader.get_historical_prices(
            ["ethereum", "bitcoin"],
            start=pd.Timestamp("2025-02-01"),
            end=pd.Timestamp("2025-02-10"),
        )
        assert list(prices.columns) == ["ethereum", "bitcoin"]
        assert prices.index.min() == pd.Timestamp("2025-02-01")
        assert prices.index.max() == pd.Timestamp("2025-02-10")
        assert len(prices) == 10

        prices_to_end = loader.get_historical_prices(["bitcoin"], start=pd.Timestamp("2025-12-20"))
        assert prices_to_end.index.max() == pd.Timestamp("2025-12-31")

    def test_get_historical_prices_merges_multiple_files(self, csv_cache_dir: Path):
        """Vérifie que get_historical_prices fusionne historical_prices.csv et historical_prices_*.csv."""
        dates = pd.date_range("2025-01-01", periods=365, freq="D", name="date")
        extra_prices = pd.DataFrame({"cardano": np.linspace(1.0, 2.0, len(dates))}, index=dates)
        extra_prices.to_csv(csv_cache_dir / "historical_prices_extra.csv", index_label="date")

        loader = CSVLoader(cache_dir=csv_cache_dir)
        prices = loader.get_historical_prices(
            ["bitcoin", "cardano"],
            start=pd.Timestamp("2025-01-01"),
            end=pd.Timestamp("2025-01-05"),
        )
        assert list(prices.columns) == ["bitcoin", "cardano"]
        assert len(prices) == 5

    def test_get_historical_prices_error_cases(self, csv_cache_dir: Path):
        """Vérifie les erreurs de get_historical_prices : actif absent, date trop ancienne ou période vide."""
        loader = CSVLoader(cache_dir=csv_cache_dir)

        with pytest.raises(MissingDataError, match="Pas de prix pour"):
            loader.get_historical_prices(["unknown_coin"], start=pd.Timestamp("2025-02-01"))

        with pytest.raises(MissingDataError, match="Les prix commencent le"):
            loader.get_historical_prices(["bitcoin"], start=pd.Timestamp("2024-01-01"))

        with pytest.raises(MissingDataError, match="Aucun prix sur la période"):
            loader.get_historical_prices(
                ["bitcoin"],
                start=pd.Timestamp("2025-03-10"),
                end=pd.Timestamp("2025-03-01"),
            )


# =============================================================================
# APILoader (avec CoinGeckoData et BinanceData mockés, sans appel réseau)
# =============================================================================


class TestAPILoader:
    def _make_api_loader(self, tmp_path: Path) -> tuple[APILoader, MagicMock, MagicMock]:
        """Instancie un APILoader avec des clients CoinGeckoData et BinanceData mockés."""
        with (
            patch(
                "src.backtesting_crypto_strats.data.data_loaders.api_loader.CoinGeckoData"
            ) as mock_cg_cls,
            patch(
                "src.backtesting_crypto_strats.data.data_loaders.api_loader.BinanceData"
            ) as mock_bn_cls,
        ):
            cg_instance = MagicMock()
            bn_instance = MagicMock()
            mock_cg_cls.return_value = cg_instance
            mock_bn_cls.return_value = bn_instance
            loader = APILoader(cache_dir=tmp_path)
        return loader, cg_instance, bn_instance

    def test_init_raises_if_cache_dir_missing(self, tmp_path: Path):
        """Vérifie que APILoader lève MissingDataError si le dossier cache_dir n'existe pas."""
        with pytest.raises(MissingDataError, match="Dossier introuvable"):
            APILoader(cache_dir=tmp_path / "missing_dir")

    def test_get_universe_filters_assets_with_incomplete_prices(
        self, tmp_path: Path, sample_universe: pd.DataFrame, sample_caps: pd.DataFrame, sample_prices: pd.DataFrame
    ):
        """Vérifie que get_universe exclut les actifs dont l'historique de prix Binance contient des NaN."""
        loader, cg, bn = self._make_api_loader(tmp_path)
        prices_with_nan = sample_prices.copy()
        prices_with_nan.iloc[5, prices_with_nan.columns.get_loc("cardano")] = np.nan

        cg.get_universe.return_value = sample_universe
        cg.get_market_caps.return_value = sample_caps
        bn.get_historical_prices.return_value = prices_with_nan

        universe = loader.get_universe()
        assert universe["coin_id"].tolist() == ["bitcoin", "ethereum", "solana"]
        cg.fetch_binance_tickers.assert_called_once()

    def test_build_universe_raises_if_no_asset_has_complete_prices(
        self, tmp_path: Path, sample_universe: pd.DataFrame, sample_caps: pd.DataFrame, sample_prices: pd.DataFrame
    ):
        """Vérifie que _build_universe lève MissingDataError si aucun actif n'a de prix complets."""
        loader, cg, bn = self._make_api_loader(tmp_path)
        broken_prices = sample_prices.copy()
        broken_prices.iloc[0, :] = np.nan

        cg.get_universe.return_value = sample_universe
        cg.get_market_caps.return_value = sample_caps
        bn.get_historical_prices.return_value = broken_prices

        with pytest.raises(MissingDataError, match="historique de prix complet"):
            loader.get_universe()

    def test_get_theme_universe_delegates_to_coingecko_theme(
        self, tmp_path: Path, sample_universe: pd.DataFrame, sample_caps: pd.DataFrame, sample_prices: pd.DataFrame
    ):
        """Vérifie que get_theme_universe délègue le filtrage initial à CoinGeckoData puis valide les prix."""
        loader, cg, bn = self._make_api_loader(tmp_path)
        subset = sample_universe[sample_universe["coin_id"].isin(["bitcoin", "ethereum"])].reset_index(drop=True)
        cg.get_theme_universe.return_value = subset
        cg.get_market_caps.return_value = sample_caps[["bitcoin", "ethereum"]]
        bn.get_historical_prices.return_value = sample_prices[["bitcoin", "ethereum"]]

        result = loader.get_theme_universe("layer-1")
        cg.get_theme_universe.assert_called_once_with("layer-1")
        assert result["coin_id"].tolist() == ["bitcoin", "ethereum"]

    def test_delegated_getters(self, tmp_path: Path, sample_caps: pd.DataFrame, sample_prices: pd.DataFrame):
        """Vérifie que get_categories, get_theme_members, get_market_caps et get_historical_prices délèguent correctement."""
        loader, cg, bn = self._make_api_loader(tmp_path)
        cats = pd.DataFrame({"category_id": ["defi"], "name": ["DeFi"]})
        members = pd.DataFrame({"coin_id": ["ethereum"]})

        cg.get_categories.return_value = cats
        cg.get_theme_members.return_value = members
        cg.get_market_caps.return_value = sample_caps[["bitcoin"]]
        bn.get_historical_prices.return_value = sample_prices[["bitcoin"]]

        pd.testing.assert_frame_equal(loader.get_categories(), cats)
        pd.testing.assert_frame_equal(loader.get_theme_members("defi"), members)
        pd.testing.assert_frame_equal(loader.get_market_caps(["bitcoin"]), sample_caps[["bitcoin"]])

        start = pd.Timestamp("2025-01-01")
        end = pd.Timestamp("2025-01-10")
        prices = loader.get_historical_prices(["bitcoin"], start=start, end=end)
        pd.testing.assert_frame_equal(prices, sample_prices[["bitcoin"]])
        cg.fetch_binance_tickers.assert_called_once()
        bn.get_historical_prices.assert_called_once_with(["bitcoin"], start, end)

    def test_save_csv_writes_file(self, tmp_path: Path):
        """Vérifie que save_csv enregistre le DataFrame dans cache_dir/<name>.csv."""
        loader, _, _ = self._make_api_loader(tmp_path)
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        path = loader.save_csv(df, "test_export", index=False)
        assert path == tmp_path / "test_export.csv"
        assert path.exists()
        pd.testing.assert_frame_equal(pd.read_csv(path), df)

    def test_update_themes_csv_cleans_deduplicates_and_creates_categories(self, tmp_path: Path):
        """Vérifie que update_themes_csv nettoie/déduplique les thèmes et exporte categories.csv si absent."""
        loader, cg, _ = self._make_api_loader(tmp_path)
        cg.get_categories.return_value = pd.DataFrame({"category_id": ["defi", "layer-1"], "name": ["DeFi", "L1"]})
        cg.get_theme_members.side_effect = lambda cid: pd.DataFrame({"coin_id": [f"coin_{cid}"]})

        paths = loader.update_themes_csv(["  defi ", "defi", "", "layer-1"])
        assert list(paths.keys()) == ["defi", "layer-1"]
        assert (tmp_path / "categories.csv").exists()
        assert (tmp_path / "theme_members_defi.csv").exists()
        assert (tmp_path / "theme_members_layer-1.csv").exists()

    def test_update_themes_csv_raises_on_empty_or_invalid_list(self, tmp_path: Path):
        """Vérifie que update_themes_csv lève ValueError si aucun category_id valide n'est fourni."""
        loader, _, _ = self._make_api_loader(tmp_path)
        with pytest.raises(ValueError, match="au moins un category_id"):
            loader.update_themes_csv(["   ", ""])

    def test_update_csv_exports_all_files_and_optional_themes(
        self, tmp_path: Path, sample_universe: pd.DataFrame, sample_caps: pd.DataFrame, sample_prices: pd.DataFrame
    ):
        """Vérifie que update_csv exporte univers, catégories, market caps, prix et thèmes optionnels."""
        loader, cg, bn = self._make_api_loader(tmp_path)
        cg.get_universe.return_value = sample_universe
        cg.get_market_caps.return_value = sample_caps
        bn.get_historical_prices.return_value = sample_prices
        bn.save_prices.side_effect = lambda df: (
            df.to_csv(tmp_path / "historical_prices.csv", index_label="date")
            or (tmp_path / "historical_prices.csv")
        )
        cg.get_categories.return_value = pd.DataFrame({"category_id": ["defi"], "name": ["DeFi"]})
        cg.get_theme_members.return_value = pd.DataFrame({"coin_id": ["ethereum"]})

        paths = loader.update_csv(themes=["defi"])
        assert set(paths.keys()) == {
            "universe",
            "categories",
            "market_caps",
            "historical_prices",
            "theme_members_defi",
        }
        for path in paths.values():
            assert path.exists()
        bn.save_prices.assert_called_once()
