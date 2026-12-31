"""Résultats d'un backtest : métriques de performance, export CSV et affichage."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DAYS_PER_YEAR = 365  # les crypto-actifs cotent tous les jours de l'année


@dataclass(repr=False)
class BacktestResult:
    """Regroupe les sorties d'un backtest : track record, poids et métriques."""

    track_record: pd.Series
    target_weights: pd.DataFrame
    daily_weights: pd.DataFrame
    risk_free_rate: float = 0.0
    turnovers: pd.Series | None = None

    def rebased_track_record(self, base: float = 100.0) -> pd.Series:
        """Retourne le track record rebasé à `base` (par défaut 100) à la date de départ."""
        if base <= 0:
            raise ValueError("La base de rebasage doit être strictement positive.")
        if self.track_record.empty or self.track_record.iloc[0] == 0:
            raise ValueError("Impossible de rebaser un track record vide ou nul au départ.")
        name = "track_record_base_100" if base == 100.0 else f"track_record_base_{base:g}"
        return (self.track_record / self.track_record.iloc[0] * base).rename(name)

    def average_turnover(self) -> float:
        """Calcule le turnover moyen par rebalancement (part du portefeuille renouvelée)."""
        if self.turnovers is not None:
            return float(self.turnovers.mean()) if not self.turnovers.empty else 0.0
        if len(self.target_weights) <= 1:
            return 0.0
        return float(self.target_weights.diff().abs().sum(axis=1).iloc[1:].mean() / 2)

    def metrics(self) -> pd.Series:
        """Calcule les métriques de performance clés du backtest."""
        values = self.track_record
        returns = values.pct_change().dropna()
        n_days = len(returns)

        total_return = values.iloc[-1] / values.iloc[0] - 1
        annual_return = (1 + total_return) ** (DAYS_PER_YEAR / n_days) - 1 if n_days > 0 else 0.0
        annual_vol = returns.std() * (DAYS_PER_YEAR ** 0.5) if n_days > 1 else 0.0
        sharpe = (annual_return - self.risk_free_rate) / annual_vol if annual_vol > 0 else float("nan")
        max_drawdown = (values / values.cummax() - 1).min()

        return pd.Series(
            {
                "rendement_total": total_return,
                "rendement_annualise": annual_return,
                "volatilite_annualisee": annual_vol,
                "sharpe": sharpe,
                "max_drawdown": max_drawdown,
                "turnover_moyen": self.average_turnover(),
            },
            name="valeur",
        )

    def to_csv(self, folder: str | Path) -> dict[str, Path]:
        """Exporte le track record, les poids et les métriques en fichiers CSV."""
        out_dir = Path(folder)
        out_dir.mkdir(parents=True, exist_ok=True)

        paths = {
            "track_record": out_dir / "track_record.csv",
            "target_weights": out_dir / "target_weights.csv",
            "daily_weights": out_dir / "daily_weights.csv",
            "metrics": out_dir / "metrics.csv",
        }
        self.track_record.to_csv(paths["track_record"], index_label="date")
        self.target_weights.to_csv(paths["target_weights"], index_label="date")
        self.daily_weights.to_csv(paths["daily_weights"], index_label="date")
        self.metrics().to_csv(paths["metrics"], index_label="metrique")
        return paths

    def __repr__(self) -> str:
        """Retourne un résumé texte lisible des performances et des derniers poids."""
        values = self.track_record
        m = self.metrics()
        lines = [
            f"Backtest du {values.index[0].date()} au {values.index[-1].date()}",
            f"Valeur : {values.iloc[0]:.2f} -> {values.iloc[-1]:.2f}",
        ]
        if values.iloc[0] != 100.0:
            rebased = self.rebased_track_record(100.0)
            lines.append(f"Base 100 : {rebased.iloc[0]:.2f} -> {rebased.iloc[-1]:.2f}")
        lines += [
            f"Rebalancements : {len(self.target_weights)}",
            "-" * 38,
        ]
        for name, val in m.items():
            formatted = f"{val:.2f}" if name == "sharpe" else f"{val:.2%}"
            lines.append(f"{name:<24}{formatted:>14}")

        last_weights = self.daily_weights.iloc[-1]
        active = last_weights[last_weights > 0].sort_values(ascending=False)
        lines += ["-" * 38, "Derniers poids :"]
        lines += [f"  {asset:<22}{weight:>14.2%}" for asset, weight in active.items()]
        return "\n".join(lines)
