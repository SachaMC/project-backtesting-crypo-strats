"""Exemples d'utilisation de bout en bout du moteur de backtesting crypto.

Ce script regroupe l'ensemble des exemples Python illustrant chaque module du projet :
1. Module `data` : chargement en direct via `APILoader` (+ export CSV) et hors-ligne via `CSVLoader`.
2. Module `strategy` : combinaison de sélecteurs, pondérations, contraintes et calcul ponctuel des poids cibles.
3. Extension du module `strategy` : création d'un sélecteur personnalisé héritant de `Selector`.
4. Module `backtest` : exécution d'un backtest unitaire, lecture des métriques et export CSV.
5. Exemple complet de bout en bout : comparaison de plusieurs stratégies sur un même univers.

Exécution depuis la racine du projet :
    python src/backtesting_crypto_strats/exemples.py
    # ou :
    uv run python -m src.backtesting_crypto_strats.exemples
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtesting_crypto_strats.backtest.backtest import run_backtest
from src.backtesting_crypto_strats.data.data_loaders.api_loader import APILoader
from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader
from src.backtesting_crypto_strats.data.data_loaders.data_loader import DataLoader
from src.backtesting_crypto_strats.strategy.constraints import Constraints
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
)


# =============================================================================
# 1. Module `data` — Chargement en direct via APILoader (+ export CSV)
# =============================================================================


def exemple_api_loader(cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[APILoader, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Interroge CoinGecko et Binance en direct et met à jour le cache CSV local.

    Attention : le téléchargement complet via API peut prendre 10 à 20 minutes
    selon la disponibilité d'une clé API CoinGecko (`COINGECKO_API_KEY`).
    """
    loader = APILoader(
        cache_dir=cache_dir,
        quote="USDC",
        # coingecko_api_key="...",   # optionnel (sinon lit COINGECKO_API_KEY)
        # binance_calls_per_min=60,
    )

    # 1. Mettre à jour et exporter tous les CSV locaux (pour un usage ultérieur hors-ligne)
    exported_paths = loader.update_csv()
    print("Fichiers CSV exportés :", exported_paths)

    # Optionnel : exporter uniquement les membres de certains thèmes en CSV
    # theme_paths = loader.update_themes_csv(["decentralized-finance-defi", "layer-1"])

    # 2. Récupérer l'univers complet (ou filtré par thème)
    universe = loader.get_universe()
    # universe_defi = loader.get_theme_universe("decentralized-finance-defi")
    coin_ids = universe["coin_id"].tolist()

    # 3. Récupérer les séries temporelles
    caps = loader.get_market_caps(coin_ids)
    prices = loader.get_historical_prices(
        coin_ids,
        start=caps.index.min(),
        end=caps.index.max(),
    )
    return loader, universe, prices, caps


# =============================================================================
# 2. Module `data` — Chargement hors-ligne via CSVLoader
# =============================================================================


def exemple_csv_loader(cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[CSVLoader, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge l'univers, les market caps et les prix localement sans appel réseau."""
    loader = CSVLoader(cache_dir=cache_dir)

    universe = loader.get_universe()
    coin_ids = universe["coin_id"].tolist()
    caps = loader.get_market_caps(coin_ids)
    prices = loader.get_historical_prices(
        coin_ids,
        start=caps.index.min(),
        end=caps.index.max(),
    )
    return loader, universe, prices, caps


# =============================================================================
# 3. Module `strategy` — Définition de stratégies et calcul ponctuel des poids
# =============================================================================


def exemple_strategies(prices: pd.DataFrame, caps: pd.DataFrame) -> dict[str, Strategy]:
    """Illustre différentes combinaisons Selector / Weighting / Constraints."""
    # Stratégie 1 : Top 10 Momentum (30j), pondération inverse-volatilité (30j), plafonnée à 20 %
    strat_mom_ivol = Strategy(
        selector=TopMomentum(n_assets=10, lookback=30),
        weighting=InverseVolatilityWeighting(lookback=30),
        constraints=Constraints(cap_weight=0.20),
    )

    # Stratégie 2 : Top 10 Market Cap, pondération Market Cap, plafonnée à 15 %
    strat_mcap = Strategy(
        selector=TopMarketCap(n_assets=10),
        weighting=MarketCapWeighting(),
        constraints=Constraints(cap_weight=0.15),
    )

    # Stratégie 3 : Top 10 Market Cap équipondéré sans contrainte additionnelle
    strat_ew = Strategy(
        selector=TopMarketCap(n_assets=10),
        weighting=EqualWeighting(),
    )

    # Stratégie 4 : Top 10 faible volatilité (30j), équipondéré
    strat_low_vol = Strategy(
        selector=LowVolatilitySelector(n_assets=10, lookback=30),
        weighting=EqualWeighting(),
    )

    # Appel ponctuel pour une date de rebalancement donnée (utilise les données jusqu'à J-1 inclus)
    rebal_date = min(prices.index.max(), caps.index.max()) + pd.Timedelta(days=1)
    weights = strat_mcap.target_weights(prices, caps, date=rebal_date)
    print(f"\nPoids cibles calculés au {rebal_date.date()} (données jusqu'à J-1) :")
    print(weights)

    return {
        "TopMomentum(30j) - InverseVol(30j) - Cap 20%": strat_mom_ivol,
        "TopMarketCap - MarketCapWeighted - Cap 15%": strat_mcap,
        "TopMarketCap - EqualWeighted": strat_ew,
        "LowVolatility(30j) - EqualWeighted": strat_low_vol,
    }


# =============================================================================
# 4. Extension du module `strategy` — Sélecteur personnalisé
# =============================================================================


@dataclass
class CustomRiskAdjustedMomentumSelector(Selector):
    """Exemple d'extension de `Selector` sélectionnant les actifs au meilleur ratio rendement / volatilité.

    Exposer un attribut `lookback` permet à `Backtest._required_history_days()`
    de dimensionner automatiquement la période de warmup.
    (Un sélecteur `LowVolatilitySelector` prêt à l'emploi existe déjà dans `strategy/selection.py`.)
    """

    n_assets: int = 10
    lookback: int = 30

    def select(self, prices: pd.DataFrame, caps: pd.DataFrame) -> list[str]:
        """Retient les n_assets actifs présentant le meilleur ratio rendement cumulé / volatilité."""
        window = prices.iloc[-self.lookback:].dropna(axis=1)
        cumulative_return = window.iloc[-1] / window.iloc[0] - 1.0
        vol = window.pct_change().iloc[1:].std().replace(0.0, pd.NA)
        score = (cumulative_return / vol).dropna()
        return list(score.nlargest(self.n_assets).index)


# =============================================================================
# 5. Module `backtest` — Exécution unitaire, accès aux résultats et export CSV
# =============================================================================


def exemple_backtest_unique(
    loader: DataLoader,
    universe: pd.DataFrame,
    prices: pd.DataFrame,
    caps: pd.DataFrame,
    export_dir: str | Path | None = None,
):
    """Lance un backtest unique, affiche le résumé, les métriques et montre l'export CSV."""
    strategy = Strategy(
        selector=TopMarketCap(n_assets=10),
        weighting=MarketCapWeighting(),
        constraints=Constraints(cap_weight=0.15),
    )

    start_date = max(prices.index.min(), caps.index.min()) + pd.Timedelta(days=30)
    end_date = min(prices.index.max(), caps.index.max())

    config = {
        "start": start_date,
        "end": end_date,
        "universe": universe,
        "strategy": strategy,
        "rebalancing": "monthly",
        "initial_value": 100.0,
        "risk_free_rate": 0.02,
        "source": loader,  # APILoader ou CSVLoader
    }

    result = run_backtest(config)

    # Affichage résumé dans la console
    print("\n=== Exemple de backtest unitaire ===")
    print(result)

    # Accès programmatique aux métriques et séries
    metrics = result.metrics()
    track = result.track_record
    weights_history = result.daily_weights
    print(
        f"Nombre de jours simulés : {len(track)} | "
        f"Sharpe : {metrics['sharpe']:.2f} | "
        f"Colonnes de poids : {weights_history.shape[1]}"
    )

    # Export complet au format CSV (track_record, target_weights, daily_weights, metrics)
    if export_dir is not None:
        paths = result.to_csv(export_dir)
        print("Résultats exportés dans :", paths)

    return result


# =============================================================================
# 6. Exemple complet de bout en bout — Comparaison de plusieurs stratégies
# =============================================================================


def exemple_complet_comparaison(
    loader: DataLoader,
    universe: pd.DataFrame,
    prices: pd.DataFrame,
    caps: pd.DataFrame,
) -> None:
    """Compare plusieurs stratégies (y compris un sélecteur personnalisé) sur la même période."""
    constraints = Constraints(cap_weight=0.15)
    strategies = {
        "TopMarketCap - MarketCapWeighted": Strategy(
            selector=TopMarketCap(n_assets=10),
            weighting=MarketCapWeighting(),
            constraints=constraints,
        ),
        "TopMomentum(30j) - MarketCapWeighted": Strategy(
            selector=TopMomentum(n_assets=10, lookback=30),
            weighting=MarketCapWeighting(),
            constraints=constraints,
        ),
        "TopMarketCap - EqualWeighted": Strategy(
            selector=TopMarketCap(n_assets=10),
            weighting=EqualWeighting(),
            constraints=constraints,
        ),
        "TopMomentum(30j) - EqualWeighted": Strategy(
            selector=TopMomentum(n_assets=10, lookback=30),
            weighting=EqualWeighting(),
            constraints=constraints,
        ),
        "TopMomentum(30j) - InverseVol(30j)": Strategy(
            selector=TopMomentum(n_assets=10, lookback=30),
            weighting=InverseVolatilityWeighting(lookback=30),
            constraints=constraints,
        ),
        "CustomRiskAdjMomentum(30j) - EqualWeighted": Strategy(
            selector=CustomRiskAdjustedMomentumSelector(n_assets=10, lookback=30),
            weighting=EqualWeighting(),
            constraints=constraints,
        ),
    }

    # On laisse 30 jours de warmup au début de la fenêtre commune
    start_date = max(prices.index.min(), caps.index.min()) + pd.Timedelta(days=30)
    end_date = min(prices.index.max(), caps.index.max())

    print("\n=== Comparaison de stratégies de bout en bout ===")
    for name, strategy in strategies.items():
        config = {
            "start": start_date,
            "end": end_date,
            "universe": universe,
            "strategy": strategy,
            "rebalancing": "monthly",
            "initial_value": 100.0,
            "risk_free_rate": 0.0,
            "source": loader,
        }
        result = run_backtest(config)
        print(f"\n--- {name} ---")
        print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Pour rafraîchir le cache CSV depuis les API CoinGecko et Binance (10 à 20 min),
    # remplacer `exemple_csv_loader()` par `exemple_api_loader()` :
    # loader, universe, prices, caps = exemple_api_loader()
    loader, universe, prices, caps = exemple_csv_loader()

    exemple_strategies(prices, caps)
    exemple_backtest_unique(
        loader,
        universe,
        prices,
        caps,
        # export_dir=PROJECT_ROOT / "exports" / "top_mcap_monthly",
    )
    exemple_complet_comparaison(loader, universe, prices, caps)
