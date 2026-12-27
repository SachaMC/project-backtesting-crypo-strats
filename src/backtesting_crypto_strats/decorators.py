import functools
import logging
import time

from .exceptions import APIRateLimitError, DataSourceError

def rate_limit(calls_per_min: int = 5):
    """Garantit un intervalle minimal entre deux appels de la fonction décorée."""
    interval = 60.0 / calls_per_min
    state = {"last": 0.0}

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            wait = interval - (time.monotonic() - state["last"])
            if wait > 0:
                time.sleep(wait)
            try:
                return func(*args, **kwargs)
            finally:
                state["last"] = time.monotonic()

        return wrapper

    return decorator

def retry(attempts: int = 3, backoff: float = 20.0):
    """Relance la fonction avec attente croissante, puis lève une exception du package."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for i in range(attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # erreurs requests / pycoingecko / binance
                    last_exc = exc
                    if i < attempts - 1:
                        time.sleep(backoff * (2 ** i))

            # --- c'est ici que va votre bloc ---
            status = (getattr(getattr(last_exc, "response", None), "status_code", None)
                      or getattr(last_exc, "status_code", None))
            if status == 429 or "429" in str(last_exc):
                raise APIRateLimitError(f"Limite d'appels dépassée : {last_exc}") from last_exc
            raise DataSourceError(f"Échec de l'appel API : {last_exc}") from last_exc

        return wrapper

    return decorator