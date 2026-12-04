from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from binance.client import Client

from src.backtesting_crypto_strats.data.data_load import DataLoad


class BinanceData(DataLoad):
    """Class for loading historical market data from the Binance API."""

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

    def __init__(self, api_key: Optional[str] = None, api_secret: Optional[str] = None, client: Optional[Client] = None) -> None:
        super().__init__()
        self._api_key = api_key
        self._api_secret = api_secret
        self._client = client

    @property
    def client(self) -> Client:
        """Return the Binance client instance, initializing it lazily if needed."""
        if self._client is None:
            self._client = Client(api_key=self._api_key, api_secret=self._api_secret)
        return self._client

    @staticmethod
    def _datetime_to_milliseconds(dt: datetime) -> int:
        """Convert a datetime object to a UTC Unix timestamp in milliseconds."""
        if not isinstance(dt, datetime):
            raise TypeError(f"Expected a datetime object, got {type(dt).__name__}.")
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return int(dt.timestamp() * 1000)

    def get_historical_price(self, tickers: List[str],
                             start_date: datetime, end_date: Optional[datetime] = None,
                             frequency: str = Client.KLINE_INTERVAL_1DAY,
                             ) -> Dict[str, List[Dict[str, Any]]]:
        """Fetch historical OHLCV prices from Binance for multiple tickers.

        Args:
            tickers: List of Binance trading pair symbols (e.g. ["BTCUSDT", "ETHUSDT"]).
            start_date: Start datetime for historical data (naive datetimes are assumed UTC).
            end_date: Optional end datetime for historical data. Defaults to None (up to now).
            frequency: Binance kline interval (e.g. "1m", "1h", "1d", "1w", "1M").

        Returns:
            A dictionary mapping each ticker to a list of OHLCV candle dictionaries
            with keys: "timestamp", "open", "high", "low", "close", "volume".
        """
        if not isinstance(tickers, (list, tuple)):
            raise TypeError("tickers must be a list of strings.")
        if frequency not in self.VALID_FREQUENCIES:
            valid = ", ".join(sorted(self.VALID_FREQUENCIES))
            raise ValueError(f"Invalid frequency '{frequency}'. Valid values: {valid}")

        start_ms = self._datetime_to_milliseconds(start_date)
        end_ms: Optional[int] = None
        if end_date is not None:
            end_ms = self._datetime_to_milliseconds(end_date)
            if end_ms < start_ms:
                raise ValueError("end_date must be greater than or equal to start_date.")

        historical_prices: Dict[str, List[Dict[str, Any]]] = {}

        for raw_ticker in tickers:
            if not isinstance(raw_ticker, str) or not raw_ticker.strip():
                raise ValueError("Each ticker must be a non-empty string.")

            ticker = raw_ticker.strip().upper()
            klines = self.client.get_historical_klines(
                symbol=ticker,
                interval=frequency,
                start_str=start_ms,
                end_str=end_ms,
            )

            historical_prices[ticker] = [
                {
                    "timestamp": datetime.fromtimestamp(kline[0] / 1000, tz=timezone.utc),
                    "open": float(kline[1]),
                    "high": float(kline[2]),
                    "low": float(kline[3]),
                    "close": float(kline[4]),
                    "volume": float(kline[5]),
                }
                for kline in klines
            ]

        return historical_prices

data_load = BinanceData()
dico_prices = data_load.get_historical_price(tickers=["BTCUSDT", "ETHUSDT"], start_date=datetime(2025, 1, 1), end_date=datetime(2026, 1, 1), frequency="1d")
