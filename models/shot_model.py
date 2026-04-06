"""
shot_model.py — Modelo de predicción de remates por jugador
============================================================

Arquitectura de dos capas:

  CAPA 1 — Estimación de μ (media esperada de remates)
  ──────────────────────────────────────────────────────
  XGBoostRegressor entrenado sobre las features de features.py.
  Predice cuántos remates espera disparar un jugador en el partido.
  Se elige XGBoost sobre regresión lineal porque:
    - Las features tienen interacciones no lineales (ej. jugador en
      forma + rival débil se multiplica, no suma)
    - Maneja bien nulos y features irrelevantes (xG en Segunda)
    - Produce buenas estimaciones de μ sin over-fitting con early stopping

  CAPA 2 — Distribución de probabilidad sobre líneas de apuestas
  ───────────────────────────────────────────────────────────────
  Binomial Negativa con μ de la Capa 1 y α estimado por jugador.
  Permite calcular P(remates > N) para cualquier línea (1.5, 2.5, 3.5...).
  Se elige NegBin sobre Poisson porque los remates por partido tienen
  sobredispersión real: hay partidos donde el jugador dispara 6 veces
  y partidos donde no dispara ninguna, más de lo que Poisson predice.

  P(X > N | μ, α) = 1 - CDF_NegBin(N, μ, α)

FLUJO COMPLETO
──────────────
  train_df = FeatureEngineer(...).build_training_set(...)

  model = ShotModel()
  model.fit(train_df)                        # entrena XGB + estima alphas
  model.save("models/shot_model_v1.pkl")

  pred_df = FeatureEngineer(...).build_prediction_set(match_ids=[...])
  predictions = model.predict(pred_df, lines=[1.5, 2.5, 3.5])
  # → DataFrame con P(over 1.5), P(over 2.5), P(over 3.5) por jugador

  model.load("models/shot_model_v1.pkl")     # reload en producción

Uso con value_detector.py (siguiente módulo):
  predictions → value_detector.detect(predictions, odds_df) → value_bets
"""

import logging
import pickle
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Intentar importar XGBoost; fallback a GradientBoosting de sklearn
# ---------------------------------------------------------------------------
try:
    from xgboost import XGBRegressor
    _XGB_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor
    _XGB_AVAILABLE = False
    logger.warning(
        "XGBoost no instalado. Usando GradientBoostingRegressor como fallback. "
        "Instala con: pip install xgboost"
    )

from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Columnas de features que entran al modelo XGB
# (excluye identificadores, targets y features solo-Primera cuando
#  entrenamos solo Segunda, pero el modelo aprende a ignorarlas si son 0)
# ---------------------------------------------------------------------------
FEATURE_COLS_MODEL = [
    # Forma reciente
    "shots_avg_3g",
    "shots_avg_5g",
    "shots_avg_10g",
    "sot_avg_5g",
    "xg_avg_5g",          # 0 en Segunda → el modelo aprende a ignorarla
    "xg_avg_10g",
    "goals_avg_5g",
    "minutes_avg_5g",
    "shots_std_5g",
    "shots_cv_5g",
    "xg_per_shot_5g",     # 0 en Segunda

    # Perfil estable
    "shots_season_pg",
    "sot_season_pg",
    "xg_season_pg",       # 0 en Segunda
    "avg_minutes_season",
    "games_played_season",

    # Contexto partido
    "is_home",
    "matchweek",
    "days_since_last_match",

    # Rival
    "rival_shots_conceded_pg",
    "rival_xga_pg",
    "rival_defensive_rank",

    # Rol táctico
    "started_rate_5g",
    "is_penalty_taker",
    "open_play_shot_rate",
    "position_code",

    # Liga (permite al modelo diferenciar Primera de Segunda)
    "league_tier",
]

TARGET_COL = "shots_actual"


# ---------------------------------------------------------------------------
# Capa 2: Binomial Negativa
# ---------------------------------------------------------------------------

class NegativeBinomial:
    """
    Distribución Binomial Negativa parametrizada con (μ, α).

    μ     = media esperada de remates
    α     = parámetro de dispersión (α > 0)
            α → 0 converge a Poisson
            α grande → más dispersión (partidos de 0 o muchos disparos)

    PMF:  P(X=k) = Γ(k+r)/(Γ(r)·k!) · p^r · (1-p)^k
          donde r = 1/α, p = r/(r+μ)

    CDF usada para P(X > threshold) = 1 - CDF(threshold)
    """

    @staticmethod
    def log_likelihood(alpha: float, data: np.ndarray, mu: float) -> float:
        """Log-verosimilitud negativa para optimizar α dado μ."""
        if alpha <= 0:
            return 1e10
        r = 1.0 / alpha
        p = r / (r + mu)
        ll = np.sum(
            gammaln(data + r) - gammaln(r) - gammaln(data + 1)
            + r * np.log(p)
            + data * np.log(1 - p + 1e-10)
        )
        return -ll  # negativo porque minimize_scalar minimiza

    @staticmethod
    def fit_alpha(shots_series: np.ndarray, mu: float) -> float:
        """
        Estima α por MLE dado μ conocido.
        Devuelve alpha en [0.01, 5.0].
        """
        if len(shots_series) < 3:
            return 0.5   # prior razonable con poca muestra

        result = minimize_scalar(
            NegativeBinomial.log_likelihood,
            bounds=(0.01, 5.0),
            method="bounded",
            args=(shots_series, mu),
        )
        return float(result.x)

    @staticmethod
    def prob_over(threshold: float, mu: float, alpha: float) -> float:
        """
        P(X > threshold) para una línea de apuestas.
        ej. threshold=1.5 → P(remates >= 2) = P(X > 1.5)
        """
        if mu <= 0:
            return 0.0
        r = 1.0 / max(alpha, 1e-6)
        p = r / (r + mu)
        # scipy.stats.nbinom parametriza con (n=r, p=p)
        # donde p es la probabilidad de éxito del trial original
        k = int(threshold)   # parte entera inferior
        prob_leq_k = stats.nbinom.cdf(k, r, p)
        return float(1.0 - prob_leq_k)

    @staticmethod
    def prob_over_batch(
        thresholds: list[float], mu: float, alpha: float
    ) -> dict[str, float]:
        """Calcula P(over N) para varias líneas de una vez."""
        return {
            f"prob_over_{str(t).replace('.', '_')}": NegativeBinomial.prob_over(t, mu, alpha)
            for t in thresholds
        }


# ---------------------------------------------------------------------------
# Modelo principal
# ---------------------------------------------------------------------------

class ShotModel:
    """
    Modelo de dos capas para predicción de remates por jugador.

    Capa 1: XGBRegressor → estima μ (remates esperados)
    Capa 2: NegativeBinomial → convierte μ en P(over N)

    Parámetros de α:
      - Se estima un α por jugador usando sus residuos históricos.
      - Si el jugador no tiene historial, se usa el α global de la liga.
      - Permite que el modelo capture que algunos jugadores son más
        consistentes (α bajo) y otros más volátiles (α alto).
    """

    VERSION = "nb_xgb_v1"

    def __init__(
        self,
        n_estimators:   int   = 400,
        max_depth:       int   = 4,
        learning_rate:   float = 0.05,
        subsample:       float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int  = 10,    # evita over-fit en jugadores con pocos datos
        random_state:    int   = 42,
    ):
        xgb_params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            random_state=random_state,
            objective="reg:squarederror",
        )
        if _XGB_AVAILABLE:
            xgb_params.update(dict(
                early_stopping_rounds=30,
                eval_metric="mae",
                tree_method="hist",
            ))

        self.xgb = XGBRegressor(**xgb_params)
        self.feature_cols   = FEATURE_COLS_MODEL
        self.alpha_by_player: dict[int, float] = {}   # player_id → α
        self.alpha_global:    float = 0.5              # fallback
        self.alpha_by_league: dict[int, float] = {}   # league_id → α global de la liga
        self.feature_importance_: Optional[pd.DataFrame] = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Entrenamiento
    # ------------------------------------------------------------------

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df:   Optional[pd.DataFrame] = None,
        cv_folds: int = 5,
    ) -> "ShotModel":
        """
        Entrena el modelo completo.

        Args:
            train_df:  DataFrame de FeatureEngineer.build_training_set()
            val_df:    Conjunto de validación opcional (para early stopping XGB)
            cv_folds:  Folds para cross-validation (si val_df es None)

        Returns:
            self (para encadenamiento)
        """
        logger.info(f"Entrenando ShotModel {self.VERSION}...")
        logger.info(f"  Train: {len(train_df)} filas | {train_df['player_id'].nunique()} jugadores")

        X, y = self._prepare_xy(train_df)

        # ── Capa 1: XGBoost ───────────────────────────────────────────
        if val_df is not None and _XGB_AVAILABLE:
            X_val, y_val = self._prepare_xy(val_df)
            self.xgb.fit(
                X, y,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            # Cross-validation para estimar rendimiento
            cv_scores = cross_val_score(
                self.xgb, X, y,
                cv=KFold(n_splits=cv_folds, shuffle=True, random_state=42),
                scoring="neg_mean_absolute_error",
            )
            logger.info(
                f"  CV MAE: {-cv_scores.mean():.3f} ± {cv_scores.std():.3f} "
                f"(over {cv_folds} folds)"
            )
            self.xgb.fit(X, y)

        # Feature importance
        if _XGB_AVAILABLE:
            self.feature_importance_ = pd.DataFrame({
                "feature":   self.feature_cols,
                "importance": self.xgb.feature_importances_,
            }).sort_values("importance", ascending=False)

        # ── Capa 2: estimar α por jugador ─────────────────────────────
        logger.info("  Estimando dispersión α por jugador...")
        self._fit_alphas(train_df, X)

        # Métricas en train
        y_pred_train = self.xgb.predict(X).clip(0)
        mae  = mean_absolute_error(y, y_pred_train)
        rmse = np.sqrt(mean_squared_error(y, y_pred_train))
        logger.info(f"  Train MAE: {mae:.3f} | RMSE: {rmse:.3f}")

        self._is_fitted = True
        logger.info("✅ Modelo entrenado correctamente")
        return self

    def _prepare_xy(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Extrae X (features) e y (target) del DataFrame."""
        available = [c for c in self.feature_cols if c in df.columns]
        missing   = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            logger.warning(f"Features ausentes (se rellenan con 0): {missing}")
            for c in missing:
                df = df.copy()
                df[c] = 0.0

        X = df[self.feature_cols].fillna(0).values.astype(np.float32)
        y = df[TARGET_COL].fillna(0).values.astype(np.float32)
        return X, y

    def _fit_alphas(self, train_df: pd.DataFrame, X: np.ndarray):
        """
        Para cada jugador, estima α usando sus residuos históricos.

        Proceso:
          1. Predecir μ en todo el train con el XGB ya entrenado.
          2. Para cada jugador, tomar sus μ predichos y sus shots reales.
          3. Estimar α por MLE.
          4. Guardar en self.alpha_by_player[player_id].
        """
        mu_train = self.xgb.predict(X).clip(0.01)
        train_df = train_df.copy()
        train_df["mu_pred"] = mu_train

        # Alpha global (fallback)
        self.alpha_global = NegativeBinomial.fit_alpha(
            train_df[TARGET_COL].values,
            float(train_df[TARGET_COL].mean()),
        )
        logger.info(f"  α global: {self.alpha_global:.4f}")

        # Alpha por liga (fallback intermedio)
        for league_id, grp in train_df.groupby("league_id"):
            alpha_league = NegativeBinomial.fit_alpha(
                grp[TARGET_COL].values,
                float(grp["mu_pred"].mean()),
            )
            self.alpha_by_league[int(league_id)] = alpha_league

        # Alpha por jugador (requiere mínimo 10 partidos para ser fiable)
        for player_id, grp in train_df.groupby("player_id"):
            if len(grp) < 10:
                continue
            alpha_p = NegativeBinomial.fit_alpha(
                grp[TARGET_COL].values,
                float(grp["mu_pred"].mean()),
            )
            self.alpha_by_player[int(player_id)] = alpha_p

        logger.info(
            f"  α estimado para {len(self.alpha_by_player)} jugadores "
            f"(de {train_df['player_id'].nunique()} totales)"
        )

    def _get_alpha(self, player_id: int, league_id: int) -> float:
        """Devuelve α en orden de preferencia: jugador → liga → global."""
        return (
            self.alpha_by_player.get(player_id)
            or self.alpha_by_league.get(league_id)
            or self.alpha_global
        )

    # ------------------------------------------------------------------
    # Predicción
    # ------------------------------------------------------------------

    def predict(
        self,
        pred_df: pd.DataFrame,
        lines:   list[float] = [0.5, 1.5, 2.5, 3.5],
    ) -> pd.DataFrame:
        """
        Genera predicciones completas para un conjunto de jugadores/partidos.

        Args:
            pred_df:  DataFrame de FeatureEngineer.build_prediction_set()
            lines:    Líneas de apuestas a calcular (ej. [1.5, 2.5, 3.5])

        Returns:
            DataFrame con columnas:
              player_id, match_id, player_name, match_date,
              mu_pred, alpha,
              prob_over_0_5, prob_over_1_5, prob_over_2_5, prob_over_3_5,
              features_snapshot (JSON para guardar en model_predictions)
        """
        if not self._is_fitted:
            raise RuntimeError("Llama a .fit() antes de .predict()")

        X, _ = self._prepare_xy(pred_df)
        mu_pred = self.xgb.predict(X).clip(0.01)

        rows = []
        for i, (_, row) in enumerate(pred_df.iterrows()):
            player_id = int(row["player_id"])
            league_id = int(row.get("league_id", 1))
            mu        = float(mu_pred[i])
            alpha     = self._get_alpha(player_id, league_id)

            probs = NegativeBinomial.prob_over_batch(lines, mu, alpha)

            # Snapshot de features para guardar en model_predictions.features_snapshot
            snapshot = {
                col: round(float(row.get(col, 0)), 4)
                for col in [
                    "shots_avg_5g", "shots_avg_10g", "shots_season_pg",
                    "rival_shots_conceded_pg", "rival_defensive_rank",
                    "is_home", "started_rate_5g", "xg_avg_5g",
                ]
            }

            record = {
                "player_id":    player_id,
                "match_id":     int(row["match_id"]),
                "player_name":  row.get("player_name", ""),
                "match_date":   row.get("match_date"),
                "league_id":    league_id,
                "league_tier":  int(row.get("league_tier", 2)),
                "mu_pred":      round(mu, 4),
                "alpha":        round(alpha, 6),
                **probs,
                "features_snapshot": snapshot,
            }
            rows.append(record)

        result = pd.DataFrame(rows)
        logger.info(f"Predicciones generadas: {len(result)} jugadores/partidos")
        return result

    def predict_player(
        self,
        player_id:  int,
        match_id:   int,
        pred_df:    pd.DataFrame,
        lines:      list[float] = [0.5, 1.5, 2.5, 3.5],
    ) -> dict:
        """
        Predicción para un jugador concreto en un partido concreto.
        Wrapper conveniente sobre predict().
        """
        mask = (pred_df["player_id"] == player_id) & (pred_df["match_id"] == match_id)
        row_df = pred_df[mask]
        if row_df.empty:
            raise ValueError(f"No se encontró player_id={player_id} en match_id={match_id}")
        result = self.predict(row_df, lines)
        return result.iloc[0].to_dict()

    # ------------------------------------------------------------------
    # Evaluación
    # ------------------------------------------------------------------

    def evaluate(self, test_df: pd.DataFrame, lines: list[float] = [1.5, 2.5, 3.5]) -> dict:
        """
        Evalúa el modelo sobre un conjunto de test.

        Métricas:
          - MAE / RMSE de μ (regresión)
          - Calibración de probabilidades por línea:
            P(over N) predicho vs frecuencia real de over N
          - Brier score por línea
        """
        X, y_true = self._prepare_xy(test_df)
        mu_pred   = self.xgb.predict(X).clip(0.01)

        mae  = mean_absolute_error(y_true, mu_pred)
        rmse = np.sqrt(mean_squared_error(y_true, mu_pred))

        metrics = {"mae": round(mae, 4), "rmse": round(rmse, 4)}

        # Calibración por línea
        for line in lines:
            line_key  = str(line).replace(".", "_")
            y_over    = (y_true > line).astype(float)
            freq_real = y_over.mean()

            # Calcular probabilidades predichas
            probs = []
            for i, (_, row) in enumerate(test_df.iterrows()):
                pid    = int(row["player_id"])
                lid    = int(row.get("league_id", 1))
                mu     = float(mu_pred[i])
                alpha  = self._get_alpha(pid, lid)
                p_over = NegativeBinomial.prob_over(line, mu, alpha)
                probs.append(p_over)
            probs = np.array(probs)

            freq_pred = probs.mean()
            brier     = np.mean((probs - y_over) ** 2)

            # Log-loss (más sensible a la calibración)
            eps = 1e-7
            logloss = -np.mean(
                y_over * np.log(probs + eps)
                + (1 - y_over) * np.log(1 - probs + eps)
            )

            metrics[f"over_{line_key}"] = {
                "freq_real":   round(float(freq_real), 4),
                "freq_pred":   round(float(freq_pred), 4),
                "calibration_error": round(abs(freq_real - freq_pred), 4),
                "brier_score": round(float(brier), 4),
                "log_loss":    round(float(logloss), 4),
            }

        return metrics

    # ------------------------------------------------------------------
    # Persistencia
    # ------------------------------------------------------------------

    def save(self, path: str):
        """Serializa el modelo completo a disco."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "version":          self.VERSION,
                "xgb":              self.xgb,
                "feature_cols":     self.feature_cols,
                "alpha_by_player":  self.alpha_by_player,
                "alpha_by_league":  self.alpha_by_league,
                "alpha_global":     self.alpha_global,
                "feature_importance": self.feature_importance_,
            }, f)
        logger.info(f"Modelo guardado en: {path}")

    @classmethod
    def load(cls, path: str) -> "ShotModel":
        """Carga un modelo serializado desde disco."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        model = cls()
        model.xgb                  = data["xgb"]
        model.feature_cols         = data["feature_cols"]
        model.alpha_by_player      = data["alpha_by_player"]
        model.alpha_by_league      = data["alpha_by_league"]
        model.alpha_global         = data["alpha_global"]
        model.feature_importance_  = data.get("feature_importance")
        model._is_fitted           = True
        logger.info(f"Modelo cargado desde: {path} (version: {data.get('version')})")
        return model

    # ------------------------------------------------------------------
    # Utilidades de diagnóstico
    # ------------------------------------------------------------------

    def distribution_plot_data(
        self,
        mu: float,
        alpha: float,
        max_k: int = 12,
    ) -> pd.DataFrame:
        """
        Devuelve la PMF completa para visualizar la distribución predicha.
        Útil para el dashboard: muestra la distribución de remates esperados.

        Args:
            mu:    media predicha de remates
            alpha: dispersión estimada del jugador
            max_k: máximo número de remates a mostrar

        Returns:
            DataFrame con columnas: k, prob, cumulative_prob
        """
        r = 1.0 / max(alpha, 1e-6)
        p = r / (r + mu)

        ks    = list(range(max_k + 1))
        probs = [float(stats.nbinom.pmf(k, r, p)) for k in ks]
        cdfs  = [float(stats.nbinom.cdf(k, r, p)) for k in ks]

        return pd.DataFrame({
            "k":               ks,
            "prob":            probs,
            "cumulative_prob": cdfs,
            "prob_over":       [1 - c for c in cdfs],
        })

    def print_feature_importance(self, top_n: int = 15):
        """Imprime las features más importantes del XGBoost."""
        if self.feature_importance_ is None:
            logger.warning("Feature importance no disponible (requiere XGBoost)")
            return
        print(f"\n── Top {top_n} features ─────────────────────────")
        print(
            self.feature_importance_.head(top_n)
            .to_string(index=False)
        )
        print("─" * 46)


# ---------------------------------------------------------------------------
# Ejemplo de uso end-to-end
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    from sklearn.model_selection import train_test_split

    # Simular datos si no hay DB disponible
    _SIMULATE = not bool(os.environ.get("DATABASE_URL"))

    if _SIMULATE:
        logger.info("Modo simulación: generando datos sintéticos...")
        np.random.seed(42)
        n = 3000

        # Generar features sintéticas con señal realista
        shots_avg_5g       = np.random.gamma(2, 0.8, n)
        rival_weakness     = np.random.uniform(0.2, 0.9, n)
        is_home            = np.random.binomial(1, 0.5, n)

        # Target con ruido NegBin
        mu_true = shots_avg_5g * (0.8 + 0.4 * rival_weakness) * (1 + 0.15 * is_home)
        shots_actual = np.random.negative_binomial(
            n=2,  # r ≈ 1/alpha → alpha ≈ 0.5
            p=2 / (2 + mu_true),
            size=n,
        ).astype(float)

        train_df = pd.DataFrame({
            "player_id":               np.random.randint(1, 200, n),
            "match_id":                np.arange(n),
            "season_id":               np.random.randint(1, 6, n),
            "league_id":               np.random.choice([1, 2], n),
            "league_tier":             np.random.choice([1, 2], n),
            "player_name":             [f"Player_{i}" for i in np.random.randint(1, 200, n)],
            "match_date":              pd.date_range("2019-08-01", periods=n, freq="6h"),
            "season_year":             np.random.randint(2019, 2024, n),
            "source":                  np.random.choice(["understat", "api_football"], n),
            "shots_avg_3g":            shots_avg_5g * np.random.uniform(0.85, 1.15, n),
            "shots_avg_5g":            shots_avg_5g,
            "shots_avg_10g":           shots_avg_5g * np.random.uniform(0.90, 1.10, n),
            "sot_avg_3g":              shots_avg_5g * 0.4,
            "sot_avg_5g":              shots_avg_5g * 0.4,
            "sot_avg_10g":             shots_avg_5g * 0.38,
            "xg_avg_5g":               shots_avg_5g * 0.12 * np.random.choice([1, 0], n, p=[0.5, 0.5]),
            "xg_avg_10g":              shots_avg_5g * 0.11 * np.random.choice([1, 0], n, p=[0.5, 0.5]),
            "goals_avg_5g":            shots_avg_5g * 0.15,
            "minutes_avg_5g":          np.random.uniform(60, 90, n),
            "shots_std_5g":            shots_avg_5g * 0.5,
            "shots_cv_5g":             np.random.uniform(0.3, 1.0, n),
            "xg_per_shot_5g":          np.random.uniform(0, 0.15, n),
            "shots_season_pg":         shots_avg_5g * np.random.uniform(0.9, 1.1, n),
            "sot_season_pg":           shots_avg_5g * 0.38,
            "xg_season_pg":            shots_avg_5g * 0.10,
            "avg_minutes_season":      np.random.uniform(65, 90, n),
            "games_played_season":     np.random.randint(3, 35, n),
            "is_home":                 is_home.astype(float),
            "matchweek":               np.random.randint(1, 38, n),
            "days_since_last_match":   np.random.uniform(3, 14, n),
            "rival_shots_conceded_pg": rival_weakness * 15,
            "rival_xga_pg":            rival_weakness * 1.2,
            "rival_defensive_rank":    rival_weakness,
            "started_rate_5g":         np.random.uniform(0.6, 1.0, n),
            "is_penalty_taker":        np.random.binomial(1, 0.15, n).astype(float),
            "open_play_shot_rate":     np.random.uniform(0.6, 0.95, n),
            "position_code":           np.random.choice([1, 2, 3], n),
            "shots_actual":            shots_actual,
            "sot_actual":              (shots_actual * 0.4).astype(int).astype(float),
        })

    else:
        logger.info("Cargando datos desde PostgreSQL...")
        from models.features import FeatureEngineer
        fe       = FeatureEngineer(dsn=os.environ["DATABASE_URL"])
        train_df = fe.build_training_set(league_ids=[1, 2], seasons=list(range(2019, 2024)))

    # ── Train / test split temporal (no aleatorio — respeta cronología) ──
    train_df = train_df.sort_values("match_date")
    split    = int(len(train_df) * 0.85)
    train    = train_df.iloc[:split]
    test     = train_df.iloc[split:]

    logger.info(f"Train: {len(train)} | Test: {len(test)}")

    # ── Entrenar ──────────────────────────────────────────────────────────
    model = ShotModel(n_estimators=300, max_depth=4, learning_rate=0.05)
    model.fit(train)

    # ── Evaluar ───────────────────────────────────────────────────────────
    print("\n=== Métricas de evaluación ===")
    metrics = model.evaluate(test, lines=[0.5, 1.5, 2.5, 3.5])
    print(f"MAE:  {metrics['mae']}")
    print(f"RMSE: {metrics['rmse']}")
    for line in [0.5, 1.5, 2.5, 3.5]:
        key = str(line).replace(".", "_")
        m   = metrics[f"over_{key}"]
        print(
            f"\nOver {line}:"
            f"  real={m['freq_real']:.3f}"
            f"  pred={m['freq_pred']:.3f}"
            f"  err={m['calibration_error']:.3f}"
            f"  brier={m['brier_score']:.4f}"
        )

    # ── Feature importance ────────────────────────────────────────────────
    model.print_feature_importance(top_n=12)

    # ── Distribución de un jugador concreto ───────────────────────────────
    if _SIMULATE:
        ex_mu    = 2.5
        ex_alpha = 0.45
    else:
        sample   = model.predict(test.head(1), lines=[0.5, 1.5, 2.5, 3.5])
        ex_mu    = float(sample["mu_pred"].iloc[0])
        ex_alpha = float(sample["alpha"].iloc[0])

    dist = model.distribution_plot_data(mu=ex_mu, alpha=ex_alpha)
    print(f"\n=== Distribución predicha (μ={ex_mu:.2f}, α={ex_alpha:.3f}) ===")
    print(dist[["k", "prob", "prob_over"]].head(8).to_string(index=False))

    # ── Guardar ───────────────────────────────────────────────────────────
    model.save("models/shot_model_v1.pkl")

    # ── Reload y predicción ───────────────────────────────────────────────
    model2 = ShotModel.load("models/shot_model_v1.pkl")
    preds  = model2.predict(test.head(20), lines=[1.5, 2.5, 3.5])
    print("\n=== Primeras 5 predicciones ===")
    print(preds[[
        "player_name", "mu_pred", "alpha",
        "prob_over_1_5", "prob_over_2_5", "prob_over_3_5"
    ]].head(5).to_string(index=False))