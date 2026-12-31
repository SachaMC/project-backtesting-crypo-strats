from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.backtesting_crypto_strats.strategy.contraintes import Constraints
from src.backtesting_crypto_strats.strategy.selection import Selector
from src.backtesting_crypto_strats.strategy.weighting import Weighting
from src.backtesting_crypto_strats.utils import past_data
    
@dataclass
class Strategy:
    selector: Selector
    weighting: Weighting
    constraints: Constraints = field(default_factory=Constraints)

    def target_weights(self, prices: pd.DataFrame, caps: pd.DataFrame, date) -> pd.Series:
        """Calcule les poids cibles à la date donnée en utilisant uniquement les données jusqu'à J-1."""
        prices = past_data(prices, date)
        caps = past_data(caps, date)
        assets = self.selector.select(prices, caps)
        weights = self.weighting.weigh(prices, caps, assets)
        if self.constraints.cap_weight is not None and self.constraints.cap_weight < 1:
            weights = self.constraints.apply_cap_weight(weights=weights, weighting=self.weighting, prices=prices, caps=caps)
        return weights
