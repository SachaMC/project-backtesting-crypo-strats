"""Source de données en direct : Binance (historiques de prix)."""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException

from src.backtesting_crypto_strats.data.api_downloader.api_data import APIData
from src.backtesting_crypto_strats.decorators import rate_limit, retry
from src.backtesting_crypto_strats.exceptions import APIRateLimitError, DataSourceError, MissingDataError
from src.backtesting_crypto_strats.utils import _yesterday, _to_timestamp, _to_ms


logger = logging.getLogger(__name__)

# Chemin vers la racine du projet et le dossier de cache
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"
DEFAULT_HISTORY_DAYS = 800

VALID_FREQUENCIES = {
    Client.KLINE_INTERVAL_1SECOND,
    Client.KLINE_INTERVAL_1MINUTE,
    Client.KLINE_INTERVAL_3MINUTE,
    Client.KLINE_INTERVAL_5MINUTE,
    Client.KLINE_INTERVAL_15MINUTE,
    Client.KLINE_INTERVAL_30MINUTE,
    Client.KLINE_INTERVAL_1HOUR,
    Client.KLINE_INTERVAL_2HOUR,
    Client.KLINE_INTERVAL_4HOUR,
    Client.KLINE_INTERVAL_6HOUR,
    Client.KLINE_INTERVAL_8HOUR,
    Client.KLINE_INTERVAL_12HOUR,
    Client.KLINE_INTERVAL_1DAY,
    Client.KLINE_INTERVAL_3DAY,
    Client.KLINE_INTERVAL_1WEEK,
    Client.KLINE_INTERVAL_1MONTH,
}
DAILY_OR_COARSER = {
    Client.KLINE_INTERVAL_1DAY,
    Client.KLINE_INTERVAL_3DAY,
    Client.KLINE_INTERVAL_1WEEK,
    Client.KLINE_INTERVAL_1MONTH,
}


class BinanceData(APIData):
    """Charge et met en cache les prix de clôture historiques depuis Binance."""

    def __init__(self,
                 cache_dir: str | Path = DEFAULT_CACHE_DIR,
                 api_key: str | None = None,
                 api_secret: str | None = None,
                 calls_per_min: int = 60,
                 ) -> None:

        self._api_key = api_key
        self._api_secret = api_secret
        self.call_per_min = calls_per_min

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / "historical_prices.csv"
        self._cache = self._load_cache_file()

        self._call = rate_limit(self.call_per_min)(self._raw_call)
        self._rejected: set[str] = set()

    # ---------------------------------------------------------- appel API
    @property
    def _client(self) -> Client:
        """Initialise le client Binance à la première requête."""
        if self._api_key is None:
            self.client = Client()
        else:
            self.client = Client(api_key=self._api_key, api_secret=self._api_secret)
        return self.client

    # ------------------------------------------------------------ outils
    @classmethod
    def _resolve_bounds(cls, start_date: datetime | str | pd.Timestamp,
                        end_date: datetime | str | pd.Timestamp | None,
                        frequency: str) -> tuple[pd.Timestamp, pd.Timestamp, bool]:

        daily = frequency in DAILY_OR_COARSER
        start = _to_timestamp(start_date, normalize=daily)
        if end_date is None:
            end = _yesterday() if daily else pd.Timestamp.now(tz="UTC").tz_localize(None)
        else:
            end = _to_timestamp(end_date, normalize=daily)
        if end < start:
            raise ValueError("end_date doit être postérieure ou égale à start_date.")
        return start, end, daily

    @staticmethod
    def _validate_inputs(tickers: list[str], frequency: str) -> list[str]:
        if not isinstance(tickers, (list, tuple)) or not tickers:
            raise ValueError("tickers doit être une liste non vide de symboles.")
        if frequency not in VALID_FREQUENCIES:
            valid = ", ".join(sorted(VALID_FREQUENCIES))
            raise ValueError(f"Fréquence invalide '{frequency}'. Valeurs valides : {valid}")
        cleaned = []
        for t in tickers:
            if not isinstance(t, str) or not t.strip():
                raise ValueError("Chaque ticker doit être une chaîne non vide.")
            symbol = t.strip().upper()
            if symbol not in cleaned:
                cleaned.append(symbol)
        return cleaned

    # ------------------------------------------------------------- cache
    def _store_prices(self, data: pd.Series | pd.DataFrame) -> None:
        """Met à jour historical_prices.csv sans écraser les valeurs existantes."""
        new_df = data.to_frame() if isinstance(data, pd.Series) else data.copy()
        new_df.index = pd.DatetimeIndex(new_df.index, name="date")
        if self._cache.empty:
            self._cache = new_df.sort_index()
        else:
            # combine_first conserve les valeurs déjà présentes et ne complète que les trous
            self._cache = self._cache.combine_first(new_df).sort_index()
        self._cache.index.name = "date"
        self._cache.to_csv(self.cache_path, index_label="date")

    def save_prices(self, df: pd.DataFrame) -> Path:
        """Ajoute les prix de `df` dans historical_prices.csv sans écraser l'existant."""
        if df.empty:
            raise MissingDataError("Aucun prix à sauvegarder.")
        self._store_prices(df)
        return self.cache_path

    # -------------------------------------------------------------- prix
    def fetch_price_history(
        self,
        symbol: str,
        start_date: datetime | str | pd.Timestamp,
        end_date: datetime | str | pd.Timestamp | None = None,
        frequency: str = Client.KLINE_INTERVAL_1DAY,
    ) -> pd.Series:
        """Récupère les prix de clôture Binance d'un symbole (1 appel logique)."""
        symbol = symbol.strip().upper()
        start, end, daily = self._resolve_bounds(start_date, end_date, frequency)

        try:
            klines = self._safe_call(
                "get_historical_klines",
                symbol=symbol,
                interval=frequency,
                start_str=_to_ms(start),
                end_str=_to_ms(end),
            )
        except APIRateLimitError:
            raise
        except DataSourceError as exc:
            cause = exc.__cause__
            if isinstance(cause, BinanceAPIException):
                if cause.status_code in (418, 429) or cause.code == -1003:
                    raise APIRateLimitError(f"Limite d'appels Binance dépassée : {cause}") from cause
                if cause.code == -1121:
                    raise MissingDataError(f"Symbole Binance inconnu : {symbol}") from cause
            raise

        if not klines:
            raise MissingDataError(f"Aucun prix Binance pour {symbol}.")

        dates = pd.to_datetime([k[0] for k in klines], unit="ms")
        if daily:
            dates = dates.normalize()
        closes = [float(k[4]) for k in klines]
        s = pd.Series(closes, index=pd.DatetimeIndex(dates, name="date"), name=symbol)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if daily:
            s = s[s.index <= _yesterday()]  # le jour en cours est incomplet
        if s.empty:
            raise MissingDataError(f"Aucun prix clôturé Binance pour {symbol}.")
        return s

    @staticmethod
    def _missing_ranges(old: pd.Series | None, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Intervalles [début, fin] absents du cache pour un symbole."""
        if old is None:
            return [(start, end)]
        ranges = []
        if start < old.index.min():
            ranges.append((start, old.index.min()))
        if end > old.index.max():
            ranges.append((old.index.max(), end))
        return ranges

    def _update_symbol(
        self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, frequency: str
    ) -> pd.Series | None:
        if symbol in self._rejected:
            return None
        old = self._load_cached_series(symbol)
        full = old

        for r_start, r_end in self._missing_ranges(old, start, end):
            try:
                new = self.fetch_price_history(symbol, r_start, r_end, frequency)
            except MissingDataError as exc:
                logger.warning("%s écarté : %s", symbol, exc)
                if full is None:
                    self._rejected.add(symbol)
                    return None
                continue
            full = new if full is None else full.combine_first(new)

        if full is None or full.empty:
            return None
        full = full.sort_index()
        sliced = full.loc[start:end]
        return sliced if not sliced.empty else None

    def get_historical_prices(self,
                              tickers: list[str],
                              start_date: datetime | str | pd.Timestamp,
                              end_date: datetime | str | pd.Timestamp | None = None,
                              frequency: str = Client.KLINE_INTERVAL_1DAY) -> pd.DataFrame:
        """Retourne les prix de clôture (index = date, colonnes = actifs) sans écrire sur le disque."""
        symbols = self._validate_inputs(tickers, frequency)
        start, end, _ = self._resolve_bounds(start_date, end_date, frequency)

        series = []
        for i, symbol in enumerate(symbols, 1):
            logger.info("Prix %d/%d : %s", i, len(symbols), symbol)
            s = self._update_symbol(symbol, start, end, frequency)
            if s is not None:
                series.append(s)

        if not series:
            raise MissingDataError("Aucun historique de prix récupéré.")
        return pd.concat(series, axis=1).sort_index()

    # ------------------------------------------------------------- export
    def fetch_and_save_all(
                        self,
                        tickers: list[str],
                        start_date: datetime | str | pd.Timestamp | None = None,
                        end_date: datetime | str | pd.Timestamp | None = None,
                        frequency: str = Client.KLINE_INTERVAL_1DAY,
                    ) -> Path:
        """Récupère les historiques de prix de `tickers` et met à jour historical_prices.csv."""
        if start_date is None:
            start_date = _yesterday() - pd.Timedelta(days=DEFAULT_HISTORY_DAYS)
        prices = self.get_historical_prices(tickers, start_date, end_date, frequency)
        return self.save_prices(prices)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    loader = BinanceData()
    ticker_path = "/Users/sachamace/Documents/#ECOLE/DAUPHINE/#M2 IEF/S1/Python POO/project-backtesting-crypo-strats/data_cache/universe.csv"
    path = loader.fetch_and_save_all(tickers=pd.read_csv(ticker_path)["binance_symbol"].tolist())
    print(f"Sauvegardé -> {path}")
