import pandas as pd
from datetime import datetime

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