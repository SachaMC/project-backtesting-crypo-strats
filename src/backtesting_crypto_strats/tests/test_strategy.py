"""Tests unitaires pour le module strategy (selection, weighting, contraintes, strategy) et past_data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError
from src.backtesting_crypto_strats.strategy.contraintes import Constraints
from src.backtesting_crypto_strats.strategy.selection import (
    LowVolatilitySelector,
    Selector,
    TopMarketCap,
    TopMomentum,
)
from src.backtesting_crypto_strats.strategy.strategy import Strategy
from src.backtesting_crypto_strats.strategy.weighting import (
    EqualWeighting,
    InverseVolatilityWeighting,
    MarketCapWeighting,
    Weighting,
)
from src.backtesting_crypto_strats.utils import past_data


# =============================================================================
# Utilitaire anti-look-ahead past_data
# =============================================================================


class TestPastData:
    def test_past_data_truncates_to_previous_day(self, sample_prices: pd.DataFrame):
        """Vérifie que past_data tronque les données jusqu'à J-1 inclus et exclut le jour J."""
        date = pd.Timestamp("2025-01-20")
        sliced = past_data(sample_prices, date)
        assert sliced.index.max() == pd.Timestamp("2025-01-19")
        assert date not in sliced.index

    def test_past_data_handles_unsorted_index(self, sample_prices: pd.DataFrame):
        """Vérifie que past_data trie l'index avant de tronquer jusqu'à la veille."""
        shuffled = sample_prices.sample(frac=1.0, random_state=42)
        sliced = past_data(shuffled, "2025-01-15")
        assert sliced.index.is_monotonic_increasing
        assert sliced.index[-1] == pd.Timestamp("2025-01-14")

    def test_past_data_raises_when_previous_day_missing(self, sample_prices: pd.DataFrame):
        """Vérifie que past_data lève MissingDataError si la date J-1 est absente du DataFrame."""
        # La veille du 2025-01-01 est 2024-12-31 -> absente
        with pytest.raises(MissingDataError, match="2024-12-31"):
            past_data(sample_prices, pd.Timestamp("2025-01-01"))

        # Trou exact à la veille
        incomplete = sample_prices.drop(index=pd.Timestamp("2025-01-19"))
        with pytest.raises(MissingDataError, match="2025-01-19"):
            past_data(incomplete, pd.Timestamp("2025-01-20"))


# =============================================================================
# Sélecteurs (Selector, TopMarketCap, TopMomentum, LowVolatilitySelector)
# =============================================================================


class TestSelectors:
    def test_selector_is_abstract(self):
        """Vérifie que la classe abstraite Selector ne peut pas être instanciée directement."""
        with pytest.raises(TypeError):
            Selector()

    def test_top_market_cap_selects_largest_tradable_assets(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que TopMarketCap sélectionne les N actifs aux plus fortes market caps à la dernière date."""
        selector = TopMarketCap(n_assets=2)
        selected = selector.select(sample_prices, sample_caps)
        assert selected == ["bitcoin", "ethereum"]

    def test_top_market_cap_excludes_assets_without_price_at_last_day(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que TopMarketCap écarte un actif dont le prix est NaN à J-1 malgré une forte market cap."""
        prices = sample_prices.copy()
        prices.iloc[-1, prices.columns.get_loc("bitcoin")] = np.nan

        selected = TopMarketCap(n_assets=2).select(prices, sample_caps)
        assert selected == ["ethereum", "solana"]

    def test_top_market_cap_caps_result_to_available_assets(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que TopMarketCap renvoie tous les actifs disponibles si n_assets dépasse leur nombre."""
        selected = TopMarketCap(n_assets=10).select(sample_prices, sample_caps)
        assert selected == ["bitcoin", "ethereum", "solana", "cardano"]

    def test_top_market_cap_raises_when_no_market_cap_available(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que TopMarketCap lève MarketCapHistoryError si aucune market cap n'est disponible."""
        empty_caps = sample_caps.copy()
        empty_caps.iloc[-1, :] = np.nan
        with pytest.raises(MarketCapHistoryError, match="Aucune market cap"):
            TopMarketCap(n_assets=2).select(sample_prices, empty_caps)

    def test_top_momentum_selects_highest_cumulative_return(self, sample_caps: pd.DataFrame):
        """Vérifie que TopMomentum sélectionne les N actifs ayant le meilleur rendement cumulé sur le lookback."""
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        prices = pd.DataFrame(
            {
                "a": np.linspace(100, 150, 10),  # +50%
                "b": np.linspace(100, 200, 10),  # +100%
                "c": np.linspace(100, 90, 10),   # -10%
                "d": np.linspace(100, 120, 10),  # +20%
            },
            index=dates,
        )
        selected = TopMomentum(n_assets=2, lookback=10).select(prices, sample_caps)
        assert selected == ["b", "a"]

    def test_top_momentum_ignores_assets_with_nan_in_window(self, sample_caps: pd.DataFrame):
        """Vérifie que TopMomentum ignore les actifs présentant au moins un NaN dans la fenêtre de lookback."""
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        prices = pd.DataFrame(
            {
                "a": np.linspace(100, 300, 10),  # meilleur mais NaN au milieu
                "b": np.linspace(100, 120, 10),
                "c": np.linspace(100, 110, 10),
            },
            index=dates,
        )
        prices.iloc[5, prices.columns.get_loc("a")] = np.nan

        selected = TopMomentum(n_assets=2, lookback=10).select(prices, sample_caps)
        assert selected == ["b", "c"]

    def test_top_momentum_raises_on_insufficient_history_or_all_nan(self, sample_caps: pd.DataFrame):
        """Vérifie que TopMomentum lève MissingDataError si l'historique est trop court ou incomplet pour tous les actifs."""
        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        short_prices = pd.DataFrame({"a": [100, 101, 102, 103, 104]}, index=dates)

        with pytest.raises(MissingDataError, match="Il faut 10 jours"):
            TopMomentum(n_assets=1, lookback=10).select(short_prices, sample_caps)

        all_nan = pd.DataFrame({"a": [100, np.nan, 102, 103, 104]}, index=dates)
        with pytest.raises(MissingDataError, match="historique suffisant"):
            TopMomentum(n_assets=1, lookback=5).select(all_nan, sample_caps)

    def test_low_volatility_selector_picks_least_volatile_assets(self, sample_caps: pd.DataFrame):
        """Vérifie que LowVolatilitySelector retient les N actifs les moins volatils en écartant ceux avec NaN."""
        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        t = np.arange(20, dtype=float)
        prices = pd.DataFrame(
            {
                "stable": 100.0 * (1.001 ** t),
                "medium": 100.0 + 2.0 * np.sin(t),
                "wild": 100.0 + 20.0 * ((-1.0) ** t),
                "with_nan": [100.0 if i != 10 else np.nan for i in range(20)],
            },
            index=dates,
        )
        selected = LowVolatilitySelector(n_assets=2, lookback=20).select(prices, sample_caps)
        assert selected == ["stable", "medium"]


# =============================================================================
# Pondérations (Weighting, EqualWeighting, MarketCapWeighting, InverseVolatilityWeighting)
# =============================================================================


class TestWeightings:
    def test_weighting_is_abstract(self):
        """Vérifie que la classe abstraite Weighting ne peut pas être instanciée directement."""
        with pytest.raises(TypeError):
            Weighting()

    def test_equal_weighting(self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame):
        """Vérifie que EqualWeighting attribue un poids identique 1/N à chaque actif sélectionné."""
        assets = ["bitcoin", "ethereum", "solana", "cardano"]
        w = EqualWeighting().weigh(sample_prices, sample_caps, assets)
        assert list(w.index) == assets
        assert w.sum() == pytest.approx(1.0)
        assert all(val == pytest.approx(0.25) for val in w)

    def test_market_cap_weighting(self, sample_prices: pd.DataFrame):
        """Vérifie que MarketCapWeighting pondère proportionnellement à la dernière market cap connue."""
        dates = pd.date_range("2025-01-01", periods=3, freq="D")
        caps = pd.DataFrame(
            {"bitcoin": [100, 100, 300.0], "ethereum": [50, 50, 100.0]},
            index=dates,
        )
        w = MarketCapWeighting().weigh(sample_prices, caps, ["bitcoin", "ethereum"])
        assert w["bitcoin"] == pytest.approx(0.75)
        assert w["ethereum"] == pytest.approx(0.25)
        assert w.sum() == pytest.approx(1.0)

    def test_market_cap_weighting_raises_if_cap_missing(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que MarketCapWeighting lève MarketCapHistoryError si la market cap d'un actif manque."""
        caps = sample_caps.copy()
        caps.iloc[-1, caps.columns.get_loc("ethereum")] = np.nan
        with pytest.raises(MarketCapHistoryError, match="Market cap manquante"):
            MarketCapWeighting().weigh(sample_prices, caps, ["bitcoin", "ethereum"])

    def test_inverse_volatility_weighting(self, sample_caps: pd.DataFrame):
        """Vérifie que InverseVolatilityWeighting calcule des poids exactement proportionnels à 1 / volatilité."""
        dates = pd.date_range("2025-01-01", periods=15, freq="D")
        # Actif low_vol a des rendements alternés +/- 1%, high_vol +/- 4%
        r_low = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(14)])
        r_high = np.array([0.04 if i % 2 == 0 else -0.04 for i in range(14)])
        p_low = np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r_low)])
        p_high = np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r_high)])
        prices = pd.DataFrame({"low_vol": p_low, "high_vol": p_high}, index=dates)

        w = InverseVolatilityWeighting(lookback=15).weigh(prices, sample_caps, ["low_vol", "high_vol"])
        assert w.sum() == pytest.approx(1.0)
        # vol(high_vol) == 4 * vol(low_vol) -> poids 0.80 / 0.20
        assert w["low_vol"] == pytest.approx(0.8, rel=1e-6)
        assert w["high_vol"] == pytest.approx(0.2, rel=1e-6)

    def test_inverse_volatility_weighting_error_cases(self, sample_caps: pd.DataFrame):
        """Vérifie que InverseVolatilityWeighting lève MissingDataError si l'historique est court, troué ou figé."""
        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        short_prices = pd.DataFrame({"a": [10, 11, 12, 13, 14]}, index=dates)
        with pytest.raises(MissingDataError, match="incomplet"):
            InverseVolatilityWeighting(lookback=10).weigh(short_prices, sample_caps, ["a"])

        nan_prices = pd.DataFrame({"a": [10, np.nan, 12, 13, 14]}, index=dates)
        with pytest.raises(MissingDataError, match="incomplet"):
            InverseVolatilityWeighting(lookback=5).weigh(nan_prices, sample_caps, ["a"])

        flat_prices = pd.DataFrame({"a": [10.0] * 5, "b": [10, 12, 11, 13, 12]}, index=dates)
        with pytest.raises(MissingDataError, match="Volatilité nulle"):
            InverseVolatilityWeighting(lookback=5).weigh(flat_prices, sample_caps, ["a", "b"])


# =============================================================================
# Contraintes (Constraints)
# =============================================================================


class TestConstraints:
    def test_no_cap_returns_copy_unchanged(self):
        """Vérifie qu'avec cap_weight=None, les poids sont retournés à l'identique sans muter la série source."""
        original = pd.Series({"a": 0.7, "b": 0.3})
        result = Constraints(cap_weight=None).apply_cap_weight(original)
        pd.testing.assert_series_equal(result, original)
        result["a"] = 0.0
        assert original["a"] == 0.7  # ne mute pas l'entrée

    def test_impossible_cap_raises_value_error(self):
        """Vérifie que apply_cap_weight lève ValueError si cap_weight * N < 1 (somme à 100 % impossible)."""
        weights = pd.Series({"a": 0.5, "b": 0.5})
        with pytest.raises(ValueError, match="impossible"):
            Constraints(cap_weight=0.4).apply_cap_weight(weights)

    def test_cap_weight_redistributes_proportionally_without_weighting(self):
        """Vérifie que l'excédent au-dessus du cap est redistribué proportionnellement aux poids restants."""
        weights = pd.Series({"a": 0.70, "b": 0.20, "c": 0.10})
        capped = Constraints(cap_weight=0.50).apply_cap_weight(weights)
        assert capped["a"] == pytest.approx(0.50)
        # Excédent = 0.20 redistribué au prorata 2/3 pour b et 1/3 pour c
        assert capped["b"] == pytest.approx(0.20 + 0.20 * (2 / 3))
        assert capped["c"] == pytest.approx(0.10 + 0.20 * (1 / 3))
        assert capped.sum() == pytest.approx(1.0)
        assert (capped <= 0.50 + 1e-9).all()

    def test_cap_weight_cascade_with_weighting(self):
        """Vérifie le plafonnement itératif en cascade lorsqu'une redistribution fait dépasser le cap à un autre actif."""
        dates = pd.date_range("2025-01-01", periods=3, freq="D")
        caps = pd.DataFrame({"a": [700, 700, 700.0], "b": [250, 250, 250.0], "c": [50, 50, 50.0]}, index=dates)
        prices = pd.DataFrame({"a": [1, 1, 1.0], "b": [1, 1, 1.0], "c": [1, 1, 1.0]}, index=dates)
        weighting = MarketCapWeighting()
        raw = weighting.weigh(prices, caps, ["a", "b", "c"])  # 0.70, 0.25, 0.05

        # Cap à 0.40 : a plafonné à 0.40, b dépasse 0.40 après redistribution -> plafonné aussi à 0.40, c reçoit 0.20
        capped = Constraints(cap_weight=0.40).apply_cap_weight(
            raw, weighting=weighting, prices=prices, caps=caps
        )
        assert capped["a"] == pytest.approx(0.40)
        assert capped["b"] == pytest.approx(0.40)
        assert capped["c"] == pytest.approx(0.20)
        assert capped.sum() == pytest.approx(1.0)


# =============================================================================
# Strategy (assemblage complet et anti-look-ahead)
# =============================================================================


class TestStrategy:
    def test_target_weights_prevents_look_ahead_bias(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que modifier les prix ou market caps à partir de la date J ne change pas les poids cibles."""
        rebal_date = pd.Timestamp("2025-02-15")
        strategy = Strategy(
            selector=TopMarketCap(n_assets=3),
            weighting=MarketCapWeighting(),
            constraints=Constraints(cap_weight=0.50),
        )

        w_clean = strategy.target_weights(sample_prices, sample_caps, rebal_date)

        # Modifie les données à partir de rebal_date inclus -> ne doit pas affecter w_clean
        mutated_prices = sample_prices.copy()
        mutated_caps = sample_caps.copy()
        mutated_prices.loc[rebal_date:, :] *= 100.0
        mutated_caps.loc[rebal_date:, "cardano"] = 999_999_999.0

        w_mutated = strategy.target_weights(mutated_prices, mutated_caps, rebal_date)
        pd.testing.assert_series_equal(w_clean, w_mutated)

    def test_target_weights_applies_cap_constraint(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que Strategy.target_weights applique le plafond de poids tout en conservant une somme égale à 1."""
        rebal_date = pd.Timestamp("2025-02-15")
        strategy = Strategy(
            selector=TopMarketCap(n_assets=4),
            weighting=MarketCapWeighting(),
            constraints=Constraints(cap_weight=0.35),
        )
        weights = strategy.target_weights(sample_prices, sample_caps, rebal_date)
        assert len(weights) == 4
        assert weights.sum() == pytest.approx(1.0)
        assert (weights <= 0.35 + 1e-9).all()

    def test_target_weights_without_cap_or_cap_equal_one(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie qu'un cap_weight=1.0 produit les mêmes poids cibles que l'absence de contrainte."""
        rebal_date = pd.Timestamp("2025-02-15")
        strat_default = Strategy(selector=TopMomentum(n_assets=2, lookback=15), weighting=EqualWeighting())
        strat_cap_one = Strategy(
            selector=TopMomentum(n_assets=2, lookback=15),
            weighting=EqualWeighting(),
            constraints=Constraints(cap_weight=1.0),
        )
        w1 = strat_default.target_weights(sample_prices, sample_caps, rebal_date)
        w2 = strat_cap_one.target_weights(sample_prices, sample_caps, rebal_date)
        pd.testing.assert_series_equal(w1, w2)
        assert w1.sum() == pytest.approx(1.0)
        assert len(w1) == 2

    def test_target_weights_raises_if_no_previous_day_data(
        self, sample_prices: pd.DataFrame, sample_caps: pd.DataFrame
    ):
        """Vérifie que target_weights lève MissingDataError s'il n'existe aucune donnée à J-1."""
        strategy = Strategy(selector=TopMarketCap(n_assets=2), weighting=EqualWeighting())
        with pytest.raises(MissingDataError):
            strategy.target_weights(sample_prices, sample_caps, pd.Timestamp("2025-01-01"))
