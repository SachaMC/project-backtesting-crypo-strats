
import pandas as pd
import logging

from src.backtesting_crypto_strats.strategy.contraintes import Constraints
from src.backtesting_crypto_strats.strategy.selection import Selector
from src.backtesting_crypto_strats.strategy.weighting import Weighting
from src.backtesting_crypto_strats.utils import past_data
from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader
from src.backtesting_crypto_strats.data.data_loaders.api_loader import APILoader

from src.backtesting_crypto_strats.strategy.selection import TopMarketCap, TopMomentum
from src.backtesting_crypto_strats.strategy.weighting import EqualWeighting, MarketCapWeighting
from src.backtesting_crypto_strats.strategy.strategy import Strategy

loader = APILoader(cache_dir="/Users/sachamace/Documents/#ECOLE/DAUPHINE/#M2 IEF/S1/Python POO/project-backtesting-crypo-strats/data_cache") #CSVLoader(cache_dir="/Users/sachamace/Documents/#ECOLE/DAUPHINE/#M2 IEF/S1/Python POO/project-backtesting-crypo-strats/data_cache")

# 0. MAJ CSV
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
update_all_csv = loader.update_csv()


# 1. Univers investissable

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
universe = loader.get_universe()
coin_ids = universe["coin_id"].tolist()

# 2. Market caps et prix pour cet univers
caps = loader.get_market_caps(coin_ids)
prices = loader.get_historical_prices(
    coin_ids,
    start=caps.index.min(),
    end=caps.index.max(),
)

# 3. Deux sélections différentes et un mode de pondération
sel_market_cap = TopMarketCap(n_assets=10)
sel_momentum = TopMomentum(n_assets=10, lookback=30)
weighting = MarketCapWeighting() #EqualWeighting()
constraints = Constraints(cap_weight=0.10)

# 4. Stratégies et calcul des poids cibles (données jusqu'à J-1)
date = min(prices.index.max(), caps.index.max()) + pd.Timedelta(days=1)

strategy_market_cap = Strategy(selector=sel_market_cap, weighting=weighting, constraints=constraints)
strategy_momentum = Strategy(selector=sel_momentum, weighting=weighting, constraints=constraints)

print("TopMarketCap :")
print(strategy_market_cap.target_weights(prices, caps, date))

print("\nTopMomentum :")
print(strategy_momentum.target_weights(prices, caps, date))