"""Tests unitaires pour le module backtest (Backtest, run_backtest, BacktestResult)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtesting_crypto_strats.backtest.backtest import Backtest, FREQUENCIES, run_backtest
from src.backtesting_crypto_strats.backtest.result import BacktestResult, DAYS_PER_YEAR
from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader
from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError
from src.backtesting_crypto_strats.strategy.constraints import Constraints
from src.backtesting_crypto_strats.strategy.selection import (
    LowVolatilitySelector,
    TopMarketCap,
    TopMomentum,
)
from src.backtesting_crypto_strats.strategy.strategy import Strategy
from src.backtesting_crypto_strats.strategy.weighting import (
    EqualWeighting,
    InverseVolatilityWeighting,
    MarketCapWeighting,
)
from src.backtesting_crypto_strats.tests.conftest import FakeDataLoader


def _base_config(sample_universe, sample_prices, sample_caps, **overrides) -> dict:
    """Construit une configuration de backtest valide par défaut avec surcharges optionnelles."""
    loader = FakeDataLoader(universe=sample_universe, prices=sample_prices, caps=sample_caps)
    config = {
        "start": pd.Timestamp("2025-02-01"),
        "end": pd.Timestamp("2025-02-28"),
        "universe": sample_universe,
        "strategy": Strategy(selector=TopMarketCap(n_assets=2), weighting=EqualWeighting()),
        "rebalancing": "monthly",
        "initial_value": 100.0,
        "risk_free_rate": 0.0,
        "source": loader,
    }
    config.update(overrides)
    return config


# =============================================================================
# Validation de configuration et helpers de Backtest
# =============================================================================


class TestBacktestInitAndHelpers:
    def test_init_missing_required_keys(self, sample_universe, sample_prices, sample_caps):
        """Vérifie que Backtest lève ValueError si des clés obligatoires manquent dans la config."""
        cfg = _base_config(sample_universe, sample_prices, sample_caps)
        del cfg["rebalancing"]
        del cfg["strategy"]
        with pytest.raises(ValueError, match="Clés manquantes"):
            Backtest(cfg)

    def test_init_invalid_dates(self, sample_universe, sample_prices, sample_caps):
        """Vérifie que Backtest refuse une date de fin antérieure ou égale à la date de début."""
        cfg_equal = _base_config(
            sample_universe, sample_prices, sample_caps, start="2025-02-10", end="2025-02-10"
        )
        with pytest.raises(ValueError, match="strictement postérieure"):
            Backtest(cfg_equal)

        cfg_reversed = _base_config(
            sample_universe, sample_prices, sample_caps, start="2025-02-15", end="2025-02-10"
        )
        with pytest.raises(ValueError, match="strictement postérieure"):
            Backtest(cfg_reversed)

    def test_init_invalid_rebalancing_frequency(self, sample_universe, sample_prices, sample_caps):
        """Vérifie que Backtest lève ValueError pour une fréquence de rebalancement non supportée."""
        cfg = _base_config(sample_universe, sample_prices, sample_caps, rebalancing="yearly")
        with pytest.raises(ValueError, match="invalide"):
            Backtest(cfg)

    def test_init_invalid_initial_value(self, sample_universe, sample_prices, sample_caps):
        """Vérifie que Backtest refuse une valeur initiale nulle ou négative."""
        for bad_val in (0.0, -50.0):
            cfg = _base_config(sample_universe, sample_prices, sample_caps, initial_value=bad_val)
            with pytest.raises(ValueError, match="strictement positive"):
                Backtest(cfg)

    def test_init_invalid_strategy_or_source_type(self, sample_universe, sample_prices, sample_caps):
        """Vérifie la validation de type pour config['strategy'] (Strategy) et config['source'] (DataLoader)."""
        cfg_bad_strat = _base_config(sample_universe, sample_prices, sample_caps, strategy="not_a_strategy")
        with pytest.raises(ValueError, match="instance de Strategy"):
            Backtest(cfg_bad_strat)

        cfg_bad_src = _base_config(sample_universe, sample_prices, sample_caps, source=object())
        with pytest.raises(ValueError, match="instance de DataLoader"):
            Backtest(cfg_bad_src)

    def test_init_defaults(self, sample_universe, sample_prices, sample_caps):
        """Vérifie les valeurs par défaut initial_value=100.0 et risk_free_rate=0.0 lorsqu'omises."""
        cfg = _base_config(sample_universe, sample_prices, sample_caps)
        del cfg["initial_value"]
        del cfg["risk_free_rate"]
        bt = Backtest(cfg)
        assert bt.initial_value == 100.0
        assert bt.risk_free_rate == 0.0

    def test_required_history_days_uses_max_lookback(self, sample_universe, sample_prices, sample_caps):
        """Vérifie que _required_history_days retourne le max entre les lookbacks du sélecteur, du weighting et 1."""
        strat_mcap = Strategy(selector=TopMarketCap(n_assets=2), weighting=EqualWeighting())
        assert Backtest(_base_config(sample_universe, sample_prices, sample_caps, strategy=strat_mcap))._required_history_days() == 1

        strat_mom = Strategy(selector=TopMomentum(n_assets=2, lookback=20), weighting=InverseVolatilityWeighting(lookback=35))
        assert Backtest(_base_config(sample_universe, sample_prices, sample_caps, strategy=strat_mom))._required_history_days() == 35

        strat_lowvol = Strategy(selector=LowVolatilitySelector(n_assets=2, lookback=25), weighting=EqualWeighting())
        assert Backtest(_base_config(sample_universe, sample_prices, sample_caps, strategy=strat_lowvol))._required_history_days() == 25

    @pytest.mark.parametrize("freq_name", list(FREQUENCIES.keys()))
    def test_rebalancing_dates_always_include_start(
        self, sample_universe, sample_prices, sample_caps, freq_name: str
    ):
        """Vérifie que la date start est toujours incluse dans les dates de rebalancement quelle que soit la fréquence."""
        # 2025-02-05 n'est ni un lundi, ni un 1er du mois, ni un début de trimestre
        cfg = _base_config(
            sample_universe,
            sample_prices,
            sample_caps,
            start="2025-02-05",
            end="2025-02-28",
            rebalancing=freq_name,
        )
        dates = Backtest(cfg)._rebalancing_dates()
        assert pd.Timestamp("2025-02-05") in dates
        if freq_name == "daily":
            assert len(dates) == 24
        elif freq_name == "monthly":
            assert dates == {pd.Timestamp("2025-02-05")}

    def test_compute_turnover_static_method(self):
        """Vérifie le calcul du turnover simple pour une absence de changement, une rotation totale et partielle."""
        prev = pd.Series({"btc": 0.6, "eth": 0.4})
        assert Backtest._compute_turnover(prev, prev) == pytest.approx(0.0)

        # Rotation totale : btc/eth -> sol/ada => turnover = 1.0
        full_rot = pd.Series({"sol": 0.5, "ada": 0.5})
        assert Backtest._compute_turnover(prev, full_rot) == pytest.approx(1.0)

        # Rebalancement partiel : btc 0.6->0.5 (-0.1), eth 0.4->0.5 (+0.1) => turnover = 0.1
        partial = pd.Series({"btc": 0.5, "eth": 0.5})
        assert Backtest._compute_turnover(prev, partial) == pytest.approx(0.1)

    def test_weights_table_fills_missing_with_zero(self):
        """Vérifie que _weights_table remplit les actifs non détenus avec 0.0 et nomme l'index 'date'."""
        d1 = pd.Timestamp("2025-02-01")
        d2 = pd.Timestamp("2025-02-02")
        table = Backtest._weights_table(
            {
                d1: pd.Series({"btc": 1.0}),
                d2: pd.Series({"btc": 0.5, "eth": 0.5}),
            }
        )
        assert table.index.name == "date"
        assert table.loc[d1, "eth"] == 0.0
        assert table.loc[d2, "eth"] == 0.5


# =============================================================================
# Exécution de Backtest (run / run_backtest)
# =============================================================================


class TestBacktestRun:
    def test_exact_valuation_weight_drift_and_turnover(self, sample_universe):
        """Vérifie exactement la valorisation quotidienne, la dérive des poids et le turnover au rebalancement."""
        dates = pd.date_range("2025-01-31", periods=5, freq="D", name="date")
        # 2 actifs : btc double le 02-02 (+100%), eth reste flat (0%)
        prices = pd.DataFrame(
            {
                "bitcoin": [100.0, 100.0, 200.0, 200.0, 200.0],
                "ethereum": [100.0, 100.0, 100.0, 100.0, 100.0],
            },
            index=dates,
        )
        caps = pd.DataFrame(
            {
                "bitcoin": [1000.0] * 5,
                "ethereum": [500.0] * 5,
            },
            index=dates,
        )
        universe = sample_universe[sample_universe["coin_id"].isin(["bitcoin", "ethereum"])].reset_index(drop=True)
        loader = FakeDataLoader(universe=universe, prices=prices, caps=caps)

        # Rebalancement mensuel uniquement le 01/02 (start) -> dérive pure ensuite
        cfg_monthly = {
            "start": "2025-02-01",
            "end": "2025-02-04",
            "universe": universe,
            "strategy": Strategy(selector=TopMarketCap(n_assets=2), weighting=EqualWeighting()),
            "rebalancing": "monthly",
            "initial_value": 100.0,
            "source": loader,
        }
        res_monthly = run_backtest(cfg_monthly)

        # Jour 1 (02-01) : investi 50/50, valeur = 100
        assert res_monthly.track_record.loc["2025-02-01"] == pytest.approx(100.0)
        assert res_monthly.daily_weights.loc["2025-02-01", "bitcoin"] == pytest.approx(0.5)
        # Jour 2 (02-02) : btc +100%, eth 0% -> portefeuille +50% => 150, poids dérivés 2/3 btc et 1/3 eth
        assert res_monthly.track_record.loc["2025-02-02"] == pytest.approx(150.0)
        assert res_monthly.daily_weights.loc["2025-02-02", "bitcoin"] == pytest.approx(2 / 3)
        assert res_monthly.daily_weights.loc["2025-02-02", "ethereum"] == pytest.approx(1 / 3)
        assert res_monthly.turnovers.empty  # un seul rebalancement au départ

        # Rebalancement quotidien -> le 02-02, poids dérivés (2/3, 1/3) rebalancés vers (0.5, 0.5) => turnover = 1/6
        cfg_daily = {**cfg_monthly, "rebalancing": "daily"}
        res_daily = run_backtest(cfg_daily)
        assert res_daily.turnovers.loc["2025-02-02"] == pytest.approx(1 / 6)
        assert res_daily.daily_weights.loc["2025-02-02", "bitcoin"] == pytest.approx(0.5)
        assert res_daily.turnovers.loc["2025-02-03"] == pytest.approx(0.0)

    def test_load_data_raises_when_prices_end_before_backtest_end(
        self, sample_universe, sample_prices, sample_caps
    ):
        """Vérifie que run_backtest lève MissingDataError si les prix s'arrêtent avant la date de fin."""
        cfg = _base_config(
            sample_universe,
            sample_prices,
            sample_caps,
            start="2025-02-01",
            end="2025-04-01",  # sample_prices s'arrête début mars
        )
        with pytest.raises(MissingDataError, match="Prix incomplets"):
            run_backtest(cfg)

    def test_price_only_strategy_works_without_market_caps(self, sample_universe, sample_prices):
        """Vérifie qu'une stratégie basée uniquement sur les prix tourne même sans market caps disponibles."""
        loader = FakeDataLoader(
            universe=sample_universe,
            prices=sample_prices,
            caps=None,
            caps_error=MissingDataError("Pas de market caps"),
        )
        cfg = {
            "start": "2025-02-01",
            "end": "2025-02-20",
            "universe": sample_universe,
            "strategy": Strategy(selector=TopMomentum(n_assets=2, lookback=10), weighting=EqualWeighting()),
            "rebalancing": "weekly",
            "source": loader,
        }
        result = run_backtest(cfg)
        assert len(result.track_record) == 20
        assert np.allclose(result.daily_weights.sum(axis=1), 1.0)

    def test_market_cap_strategy_wraps_market_cap_history_error(self, sample_universe, sample_prices):
        """Vérifie qu'une stratégie nécessitant les market caps remonte une MarketCapHistoryError contextualisée."""
        loader = FakeDataLoader(
            universe=sample_universe,
            prices=sample_prices,
            caps=None,
            caps_error=MarketCapHistoryError("365j dépassés"),
        )
        cfg = {
            "start": "2025-02-01",
            "end": "2025-02-10",
            "universe": sample_universe,
            "strategy": Strategy(selector=TopMarketCap(n_assets=2), weighting=MarketCapWeighting()),
            "rebalancing": "monthly",
            "source": loader,
        }
        with pytest.raises(MarketCapHistoryError, match="Market cap indisponible au rebalancement"):
            run_backtest(cfg)

    def test_eligible_assets_excludes_assets_with_gap_in_warmup(
        self, sample_universe, sample_prices, sample_caps
    ):
        """Vérifie qu'un actif ayant un prix manquant dans la fenêtre de warmup est exclu du rebalancement."""
        prices = sample_prices.copy()
        # bitcoin a un NaN dans la fenêtre de warmup (10 jours avant 2025-02-01)
        prices.loc["2025-01-25", "bitcoin"] = np.nan
        cfg = _base_config(
            sample_universe,
            prices,
            sample_caps,
            start="2025-02-01",
            end="2025-02-10",
            strategy=Strategy(selector=TopMomentum(n_assets=2, lookback=10), weighting=EqualWeighting()),
        )
        result = run_backtest(cfg)
        assert "bitcoin" not in result.target_weights.columns or result.target_weights.loc["2025-02-01", "bitcoin"] == 0.0

    def test_run_raises_if_held_asset_has_missing_price_during_simulation(
        self, sample_universe, sample_prices, sample_caps
    ):
        """Vérifie que run_backtest lève MissingDataError si un actif détenu n'a pas de prix un jour donné."""
        prices = sample_prices.copy()
        prices.loc["2025-02-05", "bitcoin"] = np.nan
        cfg = _base_config(
            sample_universe,
            prices,
            sample_caps,
            start="2025-02-01",
            end="2025-02-10",
            strategy=Strategy(selector=TopMarketCap(n_assets=2), weighting=EqualWeighting()),
        )
        with pytest.raises(MissingDataError, match="Prix manquant pour valoriser"):
            run_backtest(cfg)

    def test_end_to_end_integration_with_csv_loader_like_exemples(self, csv_cache_dir: Path):
        """Vérifie le pipeline complet CSVLoader -> Strategy -> run_backtest sur le modèle de exemples.py."""
        loader = CSVLoader(cache_dir=csv_cache_dir)
        universe = loader.get_universe()
        coin_ids = universe["coin_id"].tolist()
        caps = loader.get_market_caps(coin_ids)
        prices = loader.get_historical_prices(coin_ids, start=caps.index.min(), end=caps.index.max())

        start = max(prices.index.min(), caps.index.min()) + pd.Timedelta(days=30)
        end = min(prices.index.max(), caps.index.max())

        strategies = [
            Strategy(
                selector=TopMarketCap(n_assets=3),
                weighting=MarketCapWeighting(),
                constraints=Constraints(cap_weight=0.50),
            ),
            Strategy(
                selector=TopMomentum(n_assets=3, lookback=30),
                weighting=EqualWeighting(),
                constraints=Constraints(cap_weight=0.50),
            ),
        ]

        for strategy in strategies:
            result = run_backtest(
                {
                    "start": start,
                    "end": end,
                    "universe": universe,
                    "strategy": strategy,
                    "rebalancing": "monthly",
                    "initial_value": 100.0,
                    "risk_free_rate": 0.0,
                    "source": loader,
                }
            )
            assert isinstance(result, BacktestResult)
            assert result.track_record.iloc[0] == pytest.approx(100.0)
            assert result.track_record.index[0] == start
            assert result.track_record.index[-1] == end
            assert (result.target_weights.max(axis=1) <= 0.50 + 1e-9).all()
            assert np.allclose(result.daily_weights.sum(axis=1), 1.0)


# =============================================================================
# BacktestResult (métriques, turnover, export CSV, __repr__)
# =============================================================================


class TestBacktestResult:
    def _sample_result(self, risk_free_rate: float = 0.0) -> BacktestResult:
        """Construit un BacktestResult synthétique pour vérifier métriques, export et affichage."""
        dates = pd.date_range("2025-01-01", periods=5, freq="D", name="date")
        # Valeurs : 100 -> 110 -> 99 (-10% drawdown) -> 108.9 -> 120
        track = pd.Series([100.0, 110.0, 99.0, 108.9, 120.0], index=dates, name="track_record")
        target = pd.DataFrame(
            {"bitcoin": [0.6, 0.4], "ethereum": [0.4, 0.6]},
            index=pd.DatetimeIndex(["2025-01-01", "2025-01-03"], name="date"),
        )
        daily = pd.DataFrame(
            {
                "bitcoin": [0.6, 0.62, 0.4, 0.41, 0.42],
                "ethereum": [0.4, 0.38, 0.6, 0.59, 0.58],
            },
            index=dates,
        )
        turnovers = pd.Series([0.22], index=pd.DatetimeIndex(["2025-01-03"]), name="turnover")
        return BacktestResult(
            track_record=track,
            target_weights=target,
            daily_weights=daily,
            risk_free_rate=risk_free_rate,
            turnovers=turnovers,
        )

    def test_metrics_exact_calculations(self):
        """Vérifie le calcul exact des 6 métriques de performance (rendements, volatilité, Sharpe, drawdown, turnover)."""
        res = self._sample_result(risk_free_rate=0.05)
        m = res.metrics()

        expected_total = 120.0 / 100.0 - 1.0
        expected_annual = (1.0 + expected_total) ** (DAYS_PER_YEAR / 4) - 1.0
        expected_vol = res.track_record.pct_change().dropna().std() * (DAYS_PER_YEAR ** 0.5)
        expected_sharpe = (expected_annual - 0.05) / expected_vol
        expected_dd = 99.0 / 110.0 - 1.0  # -0.10

        assert m["rendement_total"] == pytest.approx(expected_total)
        assert m["rendement_annualise"] == pytest.approx(expected_annual)
        assert m["volatilite_annualisee"] == pytest.approx(expected_vol)
        assert m["sharpe"] == pytest.approx(expected_sharpe)
        assert m["max_drawdown"] == pytest.approx(expected_dd)
        assert m["turnover_moyen"] == pytest.approx(0.22)

    def test_metrics_zero_volatility_gives_nan_sharpe(self):
        """Vérifie qu'un track record constant produit une volatilité nulle et un ratio de Sharpe égal à NaN."""
        dates = pd.date_range("2025-01-01", periods=4, freq="D", name="date")
        track = pd.Series([100.0, 100.0, 100.0, 100.0], index=dates, name="track_record")
        weights = pd.DataFrame({"bitcoin": [1.0] * 4}, index=dates)
        res = BacktestResult(
            track_record=track,
            target_weights=weights.iloc[[0]],
            daily_weights=weights,
            turnovers=pd.Series(dtype=float),
        )
        m = res.metrics()
        assert m["rendement_total"] == pytest.approx(0.0)
        assert m["volatilite_annualisee"] == pytest.approx(0.0)
        assert math.isnan(m["sharpe"])
        assert m["max_drawdown"] == pytest.approx(0.0)
        assert m["turnover_moyen"] == pytest.approx(0.0)

    def test_average_turnover_fallback_when_turnovers_is_none(self):
        """Vérifie le calcul de repli de average_turnover() à partir de target_weights quand turnovers=None."""
        res = self._sample_result()
        res.turnovers = None
        # |0.4 - 0.6| + |0.6 - 0.4| = 0.4 -> / 2 = 0.2
        assert res.average_turnover() == pytest.approx(0.2)

        # Avec un seul rebalancement -> 0.0
        res.target_weights = res.target_weights.iloc[[0]]
        assert res.average_turnover() == pytest.approx(0.0)

    def test_to_csv_creates_all_four_files(self, tmp_path: Path):
        """Vérifie que to_csv crée le dossier cible et exporte les 4 fichiers CSV attendus."""
        res = self._sample_result()
        out_dir = tmp_path / "exports" / "run_1"
        paths = res.to_csv(out_dir)

        assert set(paths.keys()) == {"track_record", "target_weights", "daily_weights", "metrics"}
        for name, path in paths.items():
            assert path.exists(), f"{name}.csv manquant"

        loaded_track = pd.read_csv(paths["track_record"], index_col="date")
        assert len(loaded_track) == 5
        loaded_metrics = pd.read_csv(paths["metrics"], index_col="metrique")
        assert "sharpe" in loaded_metrics.index

    def test_repr_contains_summary_and_sorted_last_weights(self):
        """Vérifie que __repr__ affiche le résumé du backtest et les derniers poids triés par ordre décroissant."""
        res = self._sample_result()
        text = repr(res)
        assert "Backtest du 2025-01-01 au 2025-01-05" in text
        assert "Valeur : 100.00 -> 120.00" in text
        assert "Rebalancements : 2" in text
        assert "rendement_total" in text
        assert "Derniers poids :" in text
        # ethereum (58%) doit apparaître avant bitcoin (42%)
        assert text.index("ethereum") < text.index("bitcoin")

    def test_rebased_track_record_from_arbitrary_initial_value(self):
        """Vérifie que rebased_track_record rebase correctement un track record à 100 (ou à une base donnée)."""
        res = self._sample_result()
        res.track_record = res.track_record * 25.0  # démarre à 2500.0, finit à 3000.0

        rebased = res.rebased_track_record()
        assert rebased.name == "track_record_base_100"
        assert rebased.iloc[0] == pytest.approx(100.0)
        assert rebased.iloc[-1] == pytest.approx(120.0)
        pd.testing.assert_index_equal(rebased.index, res.track_record.index)

        rebased_1000 = res.rebased_track_record(base=1000.0)
        assert rebased_1000.name == "track_record_base_1000"
        assert rebased_1000.iloc[0] == pytest.approx(1000.0)
        assert rebased_1000.iloc[-1] == pytest.approx(1200.0)

        assert "Base 100 : 100.00 -> 120.00" in repr(res)

    def test_rebased_track_record_error_cases(self):
        """Vérifie que rebased_track_record rejette une base <= 0 ou un track record vide/nul au départ."""
        res = self._sample_result()
        with pytest.raises(ValueError, match="strictement positive"):
            res.rebased_track_record(base=0.0)
        with pytest.raises(ValueError, match="strictement positive"):
            res.rebased_track_record(base=-10.0)

        res.track_record = pd.Series(dtype=float)
        with pytest.raises(ValueError, match="vide ou nul"):
            res.rebased_track_record()
