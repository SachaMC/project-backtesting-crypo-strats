"""Exceptions propres au package."""


class BacktestingCryptoError(Exception):
    """Exception de base du package."""


class DataSourceError(BacktestingCryptoError):
    """Erreur générique de récupération de données."""


class APIRateLimitError(DataSourceError):
    """Limite d'appels de l'API dépassée (HTTP 429)."""


class MissingDataError(DataSourceError):
    """Donnée absente ou vide."""


class MarketCapHistoryError(DataSourceError):
    """Historique de market cap demandé au-delà de 365 jours."""


class UnknownThemeError(DataSourceError):
    """Le thème demandé n'existe pas chez CoinGecko."""