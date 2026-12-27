"""Source de données en direct : Binance (historiques de prix)."""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException

from ..decorators import rate_limit, retry
from ..exceptions import APIRateLimitError, DataSourceError, MissingDataError

logger = logging.getLogger(__name__)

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


class BinanceData:
    """Charge et met en cache les prix de clôture historiques depuis Binance."""

    def __init__(self,
                 cache_dir: str | Path = "data_cache",
                 api_key: str | None = None,
                 api_secret: str | None = None,
                 client: Client | None = None,
                 calls_per_min: int = 60,
                 ) -> None:

        self._api_key = api_key or os.getenv("BINANCE_API_KEY")
        self._api_secret = api_secret or os.getenv("BINANCE_API_SECRET")
        self._client = client

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prices_path = self.cache_dir / "historical_prices.csv"
        self._prices = self._load_cache_file()
        self._call = rate_limit(calls_per_min)(self._raw_call)
        self._rejected: set[str] = set()

    # ---------------------------------------------------------- appel API
    @property
    def client(self) -> Client:
        """Initialise le client Binance à la première requête."""
        if self._client is None:
            self._client = Client(api_key=self._api_key, api_secret=self._api_secret)
        return self._client

    def _raw_call(self, endpoint: str, **kwargs):
        return getattr(self.client, endpoint)(**kwargs)

    @retry(attempts=3, backoff=2.0)
    def _safe_call(self, endpoint: str, **kwargs):
        """Point de passage unique des appels Binance : rate limit + retry."""
        return self._call(endpoint, **kwargs)

    # ------------------------------------------------------------ outils
    @staticmethod
    def _yesterday() -> pd.Timestamp:
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        return today - pd.Timedelta(days=1)

    @staticmethod
    def _to_timestamp(dt: datetime | str | pd.Timestamp, normalize: bool) -> pd.Timestamp:
        """Convertit une date en Timestamp UTC sans fuseau."""
        ts = pd.Timestamp(dt)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return ts.normalize() if normalize else ts

    @classmethod
    def _resolve_bounds(cls, start_date: datetime | str | pd.Timestamp,
                        end_date: datetime | str | pd.Timestamp | None,
                        frequency: str) -> tuple[pd.Timestamp, pd.Timestamp, bool]:

        daily = frequency in DAILY_OR_COARSER
        start = cls._to_timestamp(start_date, normalize=daily)
        if end_date is None:
            end = cls._yesterday() if daily else pd.Timestamp.now(tz="UTC").tz_localize(None)
        else:
            end = cls._to_timestamp(end_date, normalize=daily)
        if end < start:
            raise ValueError("end_date doit être postérieure ou égale à start_date.")
        return start, end, daily

    @staticmethod
    def _to_ms(ts: pd.Timestamp) -> int:
        return int(ts.tz_localize("UTC").timestamp() * 1000)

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
    def _load_cache_file(self) -> pd.DataFrame:
        if not self.prices_path.exists():
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        try:
            df = pd.read_csv(self.prices_path, index_col=0, parse_dates=True)
        except (OSError, ValueError) as exc:
            raise DataSourceError(f"Lecture impossible de {self.prices_path} : {exc}") from exc
        df.index = pd.DatetimeIndex(df.index, name="date")
        return df.sort_index()

    def load_cached_prices(self, symbol: str) -> pd.Series | None:
        if symbol not in self._prices.columns:
            return None
        s = self._prices[symbol].dropna()
        return s if not s.empty else None

    def _store_prices(self, data: pd.Series | pd.DataFrame) -> None:
        """Met à jour historical_prices.csv sans écraser les valeurs existantes."""
        new_df = data.to_frame() if isinstance(data, pd.Series) else data.copy()
        new_df.index = pd.DatetimeIndex(new_df.index, name="date")
        if self._prices.empty:
            self._prices = new_df.sort_index()
        else:
            # combine_first conserve les valeurs déjà présentes et ne complète que les trous
            self._prices = self._prices.combine_first(new_df).sort_index()
        self._prices.index.name = "date"
        self._prices.to_csv(self.prices_path, index_label="date")

    def save_prices(self, df: pd.DataFrame) -> Path:
        """Ajoute les prix de `df` dans historical_prices.csv sans écraser l'existant."""
        if df.empty:
            raise MissingDataError("Aucun prix à sauvegarder.")
        self._store_prices(df)
        return self.prices_path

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
                start_str=self._to_ms(start),
                end_str=self._to_ms(end),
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
            s = s[s.index <= self._yesterday()]  # le jour en cours est incomplet
        if s.empty:
            raise MissingDataError(f"Aucun prix clôturé Binance pour {symbol}.")
        return s

    @staticmethod
    def _missing_ranges(
        old: pd.Series | None, start: pd.Timestamp, end: pd.Timestamp
    ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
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
        self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, frequency: str, save: bool
    ) -> pd.Series | None:
        if symbol in self._rejected:
            return None
        old = self.load_cached_prices(symbol)
        full, changed = old, False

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
            changed = True

        if full is None or full.empty:
            return None
        if changed:
            full = full.sort_index()
            if save:
                self._store_prices(full)
        sliced = full.loc[start:end]
        return sliced if not sliced.empty else None

    def get_historical_prices(
        self,
        tickers: list[str],
        start_date: datetime | str | pd.Timestamp,
        end_date: datetime | str | pd.Timestamp | None = None,
        frequency: str = Client.KLINE_INTERVAL_1DAY,
        save: bool = True,
    ) -> pd.DataFrame:
        """Retourne un DataFrame des prix de clôture (index = date, colonnes = actifs)."""
        symbols = self._validate_inputs(tickers, frequency)
        start, end, _ = self._resolve_bounds(start_date, end_date, frequency)

        series = []
        for i, symbol in enumerate(symbols, 1):
            logger.info("Prix %d/%d : %s", i, len(symbols), symbol)
            s = self._update_symbol(symbol, start, end, frequency, save)
            if s is not None:
                series.append(s)

        if not series:
            raise MissingDataError("Aucun historique de prix récupéré.")
        return pd.concat(series, axis=1).sort_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    loader = BinanceData()
    prices = loader.get_historical_prices(
        tickers=["BTCUSDT", "ETHUSDT"],
        start_date=datetime(2025, 1, 1),
        end_date=datetime(2026, 1, 1),
    )
    print(f"Sauvegardé -> {loader.prices_path} ({len(prices)} lignes, {len(prices.columns)} actifs)")
