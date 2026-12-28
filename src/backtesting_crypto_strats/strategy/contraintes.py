from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
    
@dataclass
class Constraints:
    max_weight: float = 1.0

    def apply(self, weights: pd.Series) -> pd.Series:
        weights = weights.copy()
        if self.max_weight * len(weights) < 1 - 1e-9:
            raise ValueError(f"Plafond {self.max_weight} impossible avec {len(weights)} actifs.")
        while (weights > self.max_weight + 1e-9).any():
            over = weights > self.max_weight
            excess = (weights[over] - self.max_weight).sum()
            weights[over] = self.max_weight
            under = weights < self.max_weight
            weights[under] += excess * weights[under] / weights[under].sum()
        return weights