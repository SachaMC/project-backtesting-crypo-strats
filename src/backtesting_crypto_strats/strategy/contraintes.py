from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.backtesting_crypto_strats.strategy.weighting import Weighting

@dataclass
class Constraints:
    max_weight: float = 1.0
    cap_weight: float | None = None

    def apply_max_weight(self, weights: pd.Series) -> pd.Series:
        eps = 1e-9
        weights = weights.copy()
        if self.max_weight * len(weights) < 1 - eps:
            raise ValueError(f"Plafond {self.max_weight} impossible avec {len(weights)} actifs.")
        while (weights > self.max_weight + eps).any():
            over = weights > self.max_weight
            excess = (weights[over] - self.max_weight).sum()
            weights[over] = self.max_weight
            under = weights < self.max_weight
            weights[under] += excess * weights[under] / weights[under].sum()
        return weights

    def apply_cap_weight(self, weights: pd.Series, weighting: Weighting | None = None,
                         prices: pd.DataFrame | None = None, caps: pd.DataFrame | None = None) -> pd.Series:
        eps = 1e-9
        weights = weights.copy()
        if self.cap_weight is None:
            return weights
        if self.cap_weight * len(weights) < 1 - eps:
            raise ValueError(f"Cap {self.cap_weight} impossible avec {len(weights)} actifs.")

        while (weights > self.cap_weight + eps).any():
            over = weights > self.cap_weight
            excess = (weights[over] - self.cap_weight).sum()
            weights[over] = self.cap_weight
            under = weights < self.cap_weight - eps
            under_assets = list(weights.index[under])
            if not under_assets:
                break
            if weighting is not None and prices is not None and caps is not None:
                shares = weighting.weigh(prices, caps, under_assets)
            else:
                shares = weights[under] / weights[under].sum()
            weights.loc[under_assets] += excess * shares

        return weights

