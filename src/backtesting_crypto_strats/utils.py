import pandas as pd
from datetime import datetime

from src.backtesting_crypto_strats.exceptions import MissingDataError

def _yesterday() -> pd.Timestamp:
    """Retourne la date d'hier à minuit UTC (sans fuseau horaire)."""
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    return today - pd.Timedelta(days=1)

def _to_timestamp(dt: datetime | str | pd.Timestamp, normalize: bool) -> pd.Timestamp:
    """Convertit une date en Timestamp UTC sans fuseau."""
    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize() if normalize else ts

def _to_ms(ts: pd.Timestamp) -> int:
    return int(ts.tz_localize("UTC").timestamp() * 1000)

def past_data(df: pd.DataFrame, date) -> pd.DataFrame:
    """Données connues avant la date de rebalancement (jusqu'à J-1)."""
    veille = pd.Timestamp(date).normalize() - pd.Timedelta(days=1)
    data = df.sort_index().loc[:veille]
    if data.empty or data.index[-1] != veille:
        raise MissingDataError(f"Pas de données au {veille.date()}.")
    return data