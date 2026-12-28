"""Résultats d'un backtest : métriques, export CSV, affichage."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DAYS_PER_YEAR = 365  # les cryptos cotent tous les jours


@dataclass(repr=False)
class BacktestResult:
    track_record: pd.Series        # valeur quotidienne
    target_weights: pd.DataFrame   # une ligne par rebalancement
    daily_weights: pd.DataFrame    # poids effectifs à la clôture
    risk_free_rate: float = 0.0

    def metrics(self) -> pd.Series:
        values = self.track_record
        returns = values.pct_change().dropna()
        total = values.iloc[-1] / values.iloc[0] - 1
        annual = (1 + total) ** (DAYS_PER_YEAR / len(returns)) - 1
        vol = returns.std() * DAYS_PER_YEAR ** 0.5
        sharpe = (annual - self.risk_free_rate) / vol if vol > 0 else float("nan")
        drawdown = (values / values.cummax() - 1).min()
        calmar = annual / abs(drawdown) if drawdown < 0 else float("nan")
        return pd.Series({
            "rendement_total": total,
            "rendement_annualise": annual,
            "volatilite_annualisee": vol,
            "sharpe": sharpe,
            "max_drawdown": drawdown,
            "calmar": calmar,
        }, name="valeur")

    def to_csv(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.track_record.to_csv(folder / "track_record.csv", index_label="date")
        self.target_weights.to_csv(folder / "target_weights.csv", index_label="date")
        self.daily_weights.to_csv(folder / "daily_weights.csv", index_label="date")
        self.metrics().to_csv(folder / "metrics.csv", index_label="metrique")
        return folder

    def __repr__(self) -> str:
        values, m = self.track_record, self.metrics()
        ratios = {"sharpe", "calmar"}
        lines = [
            f"Backtest du {values.index[0].date()} au {values.index[-1].date()}",
            f"Valeur : {values.iloc[0]:.2f} -> {values.iloc[-1]:.2f}",
            f"Rebalancements : {len(self.target_weights)}",
            "-" * 36,
        ]
        for name, v in m.items():
            shown = f"{v:.2f}" if name in ratios else f"{v:.2%}"
            lines.append(f"{name:<24}{shown:>12}")
        last = self.daily_weights.iloc[-1]
        lines += ["-" * 36, "Derniers poids :"]
        lines += [f"  {a:<22}{w:>12.2%}" for a, w in last[last > 0].sort_values(ascending=False).items()]
        return "\n".join(lines)