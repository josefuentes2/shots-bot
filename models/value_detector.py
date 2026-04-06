"""
value_detector.py — Detección de value bets y gestión de bankroll
==================================================================

Recibe el output de ShotModel.predict() y las cuotas disponibles,
y produce las apuestas con value real ordenadas por prioridad.

CONCEPTO DE VALUE
─────────────────
  Una apuesta tiene value cuando la probabilidad real estimada por
  el modelo es mayor que la probabilidad implícita en la cuota:

      edge = prob_modelo - prob_implícita
      prob_implícita = 1 / cuota_decimal

  Ejemplo:
    Cuota Bet365 "Kike García over 1.5 remates": 2.10
    prob_implícita = 1/2.10 = 0.476 (47.6%)
    prob_modelo    = 0.58   (58.0%)
    edge           = 0.58 - 0.476 = +0.104  → HAY VALUE

  Cuotas con margen de la casa (overround) ya están incorporadas
  en prob_implícita, así que un edge positivo es genuino.

KELLY CRITERION
───────────────
  Fracción óptima del bankroll a apostar dado un edge conocido:

      kelly = edge / (cuota - 1)

  Se usa Kelly fraccionario (por defecto Kelly/4) para reducir la
  varianza y proteger el bankroll en rachas negativas.

  kelly_fraction = kelly / kelly_divisor
  stake = bankroll * kelly_fraction

FLUJO
─────
  predictions_df = ShotModel.predict(pred_df, lines=[1.5, 2.5, 3.5])
  odds_df        = <cuotas de bookmakers para esos partidos/mercados>

  detector = ValueDetector(
      min_edge=0.04,         # mínimo 4% de edge
      min_prob=0.45,         # no apostar si el modelo dice <45%
      max_kelly_fraction=0.05,  # máximo 5% del bankroll por apuesta
      kelly_divisor=4,       # Kelly conservador
  )

  value_bets = detector.detect(predictions_df, odds_df)
  detector.save_to_db(value_bets, conn)   # → tabla model_predictions
  detector.log_bets(value_bets, bankroll=1000, conn)   # → tabla bets
"""

import json
import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import psycopg2
import psycopg2.extras
from psycopg2.extras import execute_values

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _prob_implied(odds: float) -> float:
    """Convierte cuota decimal en probabilidad implícita."""
    if odds <= 1.0:
        return 1.0
    return 1.0 / odds


def _kelly(edge: float, odds: float, divisor: float = 4.0) -> float:
    """
    Kelly fraccionario.
    kelly_full = edge / (odds - 1)
    kelly_frac = kelly_full / divisor
    Devuelve 0 si edge <= 0.
    """
    if edge <= 0 or odds <= 1.0:
        return 0.0
    kelly_full = edge / (odds - 1.0)
    return max(0.0, kelly_full / divisor)


def _line_col(line: float) -> str:
    """Convierte línea 1.5 → nombre de columna 'prob_over_1_5'."""
    return f"prob_over_{str(line).replace('.', '_')}"


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class ValueDetector:
    """
    Detecta value bets cruzando predicciones del modelo con cuotas reales.

    Parámetros de filtrado (todos configurables):
      min_edge           mínimo edge absoluto para considerar value
      min_prob_model     probabilidad mínima del modelo (evitar apostar
                         en eventos que el modelo considera improbables)
      max_prob_model     probabilidad máxima (mercados muy seguros tienen
                         cuotas demasiado bajas para dar value real)
      min_odds           cuota mínima aceptable
      max_odds           cuota máxima (evitar mercados muy ilíquidos)
      max_kelly_fraction tope duro de fracción del bankroll por apuesta
      kelly_divisor      divisor de Kelly (4 = conservador, 2 = agresivo)
      model_version      etiqueta de versión para la tabla model_predictions
    """

    def __init__(
        self,
        min_edge:            float = 0.04,
        min_prob_model:      float = 0.35,
        max_prob_model:      float = 0.90,
        min_odds:            float = 1.30,
        max_odds:            float = 8.00,
        max_kelly_fraction:  float = 0.05,
        kelly_divisor:       float = 4.0,
        model_version:       str   = "nb_xgb_v1",
    ):
        self.min_edge           = min_edge
        self.min_prob_model     = min_prob_model
        self.max_prob_model     = max_prob_model
        self.min_odds           = min_odds
        self.max_odds           = max_odds
        self.max_kelly_fraction = max_kelly_fraction
        self.kelly_divisor      = kelly_divisor
        self.model_version      = model_version

    # ------------------------------------------------------------------
    # Detección principal
    # ------------------------------------------------------------------

    def detect(
        self,
        predictions_df: pd.DataFrame,
        odds_df:        pd.DataFrame,
        lines:          list[float] = [0.5, 1.5, 2.5, 3.5],
    ) -> pd.DataFrame:
        """
        Cruza predicciones del modelo con cuotas y detecta value bets.

        Args:
            predictions_df: output de ShotModel.predict()
                Columnas requeridas:
                    player_id, match_id, player_name, match_date,
                    mu_pred, alpha, league_tier, features_snapshot,
                    prob_over_0_5, prob_over_1_5, prob_over_2_5, prob_over_3_5

            odds_df: cuotas disponibles para esos partidos/mercados
                Columnas requeridas:
                    match_id, player_id (puede ser None para mercados de equipo),
                    market_type, line, side, bookmaker, odds_decimal

            lines: líneas a evaluar (deben existir en predictions_df)

        Returns:
            DataFrame de value bets ordenado por edge descendente.
            Una fila = una combinación (jugador × partido × línea × bookmaker)
            con value.
        """
        if predictions_df.empty:
            logger.warning("predictions_df vacío — nada que detectar")
            return pd.DataFrame()

        if odds_df.empty:
            logger.warning("odds_df vacío — no hay cuotas para cruzar")
            return pd.DataFrame()

        # ── 1. Pivotar predicciones a formato largo ────────────────────
        # Una fila por (jugador × partido × línea) en vez de columnas
        pred_long = self._pivot_predictions(predictions_df, lines)

        # ── 2. Filtrar odds relevantes ─────────────────────────────────
        odds_filtered = odds_df[
            (odds_df["side"] == "over") &
            (odds_df["odds_decimal"] >= self.min_odds) &
            (odds_df["odds_decimal"] <= self.max_odds)
        ].copy()

        odds_filtered["line"] = odds_filtered["line"].astype(float)

        # ── 3. Join predicciones × cuotas ─────────────────────────────
        merged = pred_long.merge(
            odds_filtered[[
                "match_id", "player_id", "market_type",
                "line", "side", "bookmaker", "odds_decimal",
            ]],
            on=["match_id", "player_id", "line"],
            how="inner",
        )

        if merged.empty:
            logger.info("No se encontraron cruces predicción × cuota")
            return pd.DataFrame()

        # ── 4. Calcular edge y Kelly ───────────────────────────────────
        merged["prob_implied"]  = merged["odds_decimal"].apply(_prob_implied)
        merged["edge"]          = merged["prob_model"] - merged["prob_implied"]
        merged["kelly_full"]    = merged.apply(
            lambda r: _kelly(r["edge"], r["odds_decimal"], divisor=1.0), axis=1
        )
        merged["kelly_fraction"] = (merged["kelly_full"] / self.kelly_divisor).clip(
            upper=self.max_kelly_fraction
        )

        # ── 5. Filtrar por criterios de value ─────────────────────────
        value = merged[
            (merged["edge"]       >= self.min_edge) &
            (merged["prob_model"] >= self.min_prob_model) &
            (merged["prob_model"] <= self.max_prob_model) &
            (merged["kelly_fraction"] > 0)
        ].copy()

        if value.empty:
            logger.info(
                f"Sin value bets (edge mínimo: {self.min_edge:.0%}, "
                f"prob mínima: {self.min_prob_model:.0%})"
            )
            return pd.DataFrame()

        # ── 6. Para cada (jugador × partido × línea), quedarse con
        #       la mejor cuota (mayor edge) entre bookmakers ───────────
        best = (
            value
            .sort_values("edge", ascending=False)
            .drop_duplicates(subset=["player_id", "match_id", "line"])
            .reset_index(drop=True)
        )

        # Columnas finales ordenadas por relevancia operativa
        output_cols = [
            "match_date", "player_name", "match_id", "player_id",
            "league_tier", "market_type", "line", "side",
            "prob_model", "prob_implied", "edge",
            "odds_decimal", "bookmaker",
            "kelly_fraction", "mu_pred", "alpha",
            "features_snapshot",
        ]
        existing_cols = [c for c in output_cols if c in best.columns]
        best = best[existing_cols].sort_values("edge", ascending=False)

        logger.info(
            f"Value bets detectadas: {len(best)} | "
            f"Edge medio: {best['edge'].mean():.3f} | "
            f"Edge máx: {best['edge'].max():.3f}"
        )
        return best

    def _pivot_predictions(
        self, predictions_df: pd.DataFrame, lines: list[float]
    ) -> pd.DataFrame:
        """
        Convierte el formato ancho de predictions_df al formato largo
        necesario para el join con odds_df.

        Entrada (ancho):
            player_id | match_id | prob_over_1_5 | prob_over_2_5 | ...

        Salida (largo):
            player_id | match_id | line | prob_model
        """
        rows = []
        for _, row in predictions_df.iterrows():
            for line in lines:
                col = _line_col(line)
                if col not in row.index:
                    continue
                prob = float(row[col])
                rows.append({
                    "player_id":         int(row["player_id"]),
                    "match_id":          int(row["match_id"]),
                    "player_name":       row.get("player_name", ""),
                    "match_date":        row.get("match_date"),
                    "league_tier":       int(row.get("league_tier", 2)),
                    "mu_pred":           float(row.get("mu_pred", 0)),
                    "alpha":             float(row.get("alpha", 0.5)),
                    "line":              line,
                    "side":              "over",
                    "market_type":       "player_shots_over_under",
                    "prob_model":        prob,
                    "features_snapshot": row.get("features_snapshot", {}),
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Resumen ejecutivo
    # ------------------------------------------------------------------

    def summary(self, value_bets: pd.DataFrame) -> None:
        """Imprime un resumen legible de las value bets detectadas."""
        if value_bets.empty:
            print("Sin value bets para esta jornada.")
            return

        print(f"\n{'='*62}")
        print(f"  VALUE BETS DETECTADAS — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*62}")

        for _, row in value_bets.iterrows():
            league_label = "1ª" if row.get("league_tier") == 1 else "2ª"
            print(
                f"\n  {row.get('player_name', 'Jugador')}  [{league_label}]"
                f"\n  Over {row['line']} remates  →  {row['bookmaker']}  @{row['odds_decimal']:.2f}"
                f"\n  Prob modelo: {row['prob_model']:.1%}  |  "
                f"Prob implícita: {row['prob_implied']:.1%}  |  "
                f"Edge: {row['edge']:+.1%}"
                f"\n  Kelly fraccionario: {row['kelly_fraction']:.2%} del bankroll"
                f"\n  μ predicho: {row['mu_pred']:.2f} remates"
            )

        print(f"\n{'─'*62}")
        print(
            f"  Total: {len(value_bets)} bets  |  "
            f"Edge medio: {value_bets['edge'].mean():+.1%}  |  "
            f"Kelly medio: {value_bets['kelly_fraction'].mean():.2%}"
        )
        print(f"{'='*62}\n")

    # ------------------------------------------------------------------
    # Stake sugerido dado bankroll
    # ------------------------------------------------------------------

    def stake_plan(
        self, value_bets: pd.DataFrame, bankroll: float
    ) -> pd.DataFrame:
        """
        Añade la columna stake_eur (euros a apostar) basada en kelly_fraction
        y el bankroll actual.

        También calcula el profit esperado si el modelo es correcto.
        """
        df = value_bets.copy()
        df["stake_eur"]       = (df["kelly_fraction"] * bankroll).round(2)
        df["expected_profit"] = (
            df["stake_eur"] * (df["odds_decimal"] - 1) * df["prob_model"]
            - df["stake_eur"] * (1 - df["prob_model"])
        ).round(2)
        df["total_staked"]    = df["stake_eur"].sum()
        return df

    # ------------------------------------------------------------------
    # Persistencia en DB
    # ------------------------------------------------------------------

    def save_predictions_to_db(
        self,
        value_bets: pd.DataFrame,
        conn: psycopg2.extensions.connection,
    ) -> list[int]:
        """
        Guarda las predicciones con value en la tabla model_predictions.
        Devuelve lista de IDs insertados.

        Se guarda ANTES del partido (requisito del schema para backtesting limpio).
        Usa ON CONFLICT DO NOTHING — si ya existe la predicción, la ignora.
        """
        if value_bets.empty:
            return []

        rows = []
        for _, row in value_bets.iterrows():
            snapshot = row.get("features_snapshot", {})
            if isinstance(snapshot, dict):
                snapshot_json = json.dumps(snapshot)
            else:
                snapshot_json = "{}"

            rows.append((
                int(row["match_id"]),
                int(row["player_id"]),
                str(row.get("market_type", "player_shots_over_under")),
                float(row["line"]),
                str(row.get("side", "over")),
                float(row["prob_model"]),
                float(row["mu_pred"]),
                float(row["alpha"]),
                self.model_version,
                float(row.get("odds_decimal", 0)),
                str(row.get("bookmaker", "")),
                float(row["prob_implied"]),
                float(row["edge"]),
                float(row["kelly_fraction"]),
                True,   # has_value
                snapshot_json,
            ))

        sql = """
            INSERT INTO model_predictions (
                match_id, player_id, market_type, line, side,
                prob_model, mu_predicted, alpha_dispersion, model_version,
                best_odds, best_bookmaker, prob_implied, edge, kelly_fraction,
                has_value, features_snapshot
            ) VALUES %s
            ON CONFLICT (match_id, player_id, market_type, line, side, model_version)
            DO UPDATE SET
                prob_model       = EXCLUDED.prob_model,
                mu_predicted     = EXCLUDED.mu_predicted,
                edge             = EXCLUDED.edge,
                kelly_fraction   = EXCLUDED.kelly_fraction,
                has_value        = EXCLUDED.has_value,
                best_odds        = EXCLUDED.best_odds,
                best_bookmaker   = EXCLUDED.best_bookmaker,
                features_snapshot = EXCLUDED.features_snapshot
            RETURNING id
        """

        with conn.cursor() as cur:
            execute_values(cur, sql, rows)
            ids = [row[0] for row in cur.fetchall()]

        logger.info(f"Predicciones guardadas en DB: {len(ids)}")
        return ids

    def log_bets(
        self,
        value_bets:    pd.DataFrame,
        bankroll:      float,
        conn:          psycopg2.extensions.connection,
        prediction_ids: Optional[list[int]] = None,
        is_simulation: bool = True,
    ) -> None:
        """
        Registra las apuestas en la tabla bets.

        Args:
            value_bets:     DataFrame de detect()
            bankroll:       bankroll actual en euros
            conn:           conexión psycopg2 activa
            prediction_ids: IDs de model_predictions (si ya se guardaron)
            is_simulation:  True = backtest/simulación, False = apuesta real
        """
        if value_bets.empty:
            return

        plan = self.stake_plan(value_bets, bankroll)
        pred_ids = prediction_ids or [None] * len(plan)

        rows = []
        for i, (_, row) in enumerate(plan.iterrows()):
            rows.append((
                pred_ids[i] if i < len(pred_ids) else None,
                int(row["match_id"]),
                int(row["player_id"]),
                str(row.get("market_type", "player_shots_over_under")),
                float(row["line"]),
                str(row.get("side", "over")),
                str(row.get("bookmaker", "")),
                float(row["odds_decimal"]),
                float(row["stake_eur"]),
                is_simulation,
                "pending",
            ))

        sql = """
            INSERT INTO bets (
                prediction_id, match_id, player_id,
                market_type, line, side, bookmaker, odds_decimal,
                stake, is_simulation, outcome
            ) VALUES %s
            ON CONFLICT DO NOTHING
        """
        with conn.cursor() as cur:
            execute_values(cur, sql, rows)

        total_stake = plan["stake_eur"].sum()
        logger.info(
            f"Apuestas registradas: {len(rows)} | "
            f"Stake total: {total_stake:.2f}€ | "
            f"{'SIMULACIÓN' if is_simulation else 'REAL'}"
        )

    def settle_bets(
        self,
        conn: psycopg2.extensions.connection,
    ) -> pd.DataFrame:
        """
        Liquida las apuestas pendientes que ya tienen resultado.
        Lee actual_shots de player_match_stats y actualiza outcome y profit_loss.

        Se ejecuta automáticamente desde scheduler.py después de cada jornada.
        """
        sql_pending = """
            SELECT
                b.id,
                b.match_id,
                b.player_id,
                b.line,
                b.side,
                b.odds_decimal,
                b.stake,
                pms.shots_total AS actual_shots
            FROM bets b
            JOIN player_match_stats pms
                ON pms.match_id  = b.match_id
               AND pms.player_id = b.player_id
            WHERE b.outcome = 'pending'
              AND pms.shots_total IS NOT NULL
        """
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql_pending)
            pending = cur.fetchall()

        if not pending:
            logger.info("No hay apuestas pendientes de liquidar")
            return pd.DataFrame()

        settled_rows = []
        for bet in pending:
            actual = int(bet["actual_shots"] or 0)
            line   = float(bet["line"])
            side   = bet["side"]

            if side == "over":
                won = actual > line
            else:
                won = actual < line

            outcome     = "win" if won else "loss"
            profit_loss = (
                float(bet["stake"]) * (float(bet["odds_decimal"]) - 1)
                if won
                else -float(bet["stake"])
            )

            settled_rows.append({
                "id":           bet["id"],
                "actual_shots": actual,
                "outcome":      outcome,
                "profit_loss":  round(profit_loss, 2),
                "settled_at":   datetime.now(timezone.utc),
            })

        # Actualizar en DB
        with conn.cursor() as cur:
            for row in settled_rows:
                cur.execute("""
                    UPDATE bets
                    SET actual_shots = %s,
                        outcome      = %s,
                        profit_loss  = %s,
                        settled_at   = %s
                    WHERE id = %s
                """, (
                    row["actual_shots"],
                    row["outcome"],
                    row["profit_loss"],
                    row["settled_at"],
                    row["id"],
                ))

        result_df = pd.DataFrame(settled_rows)
        wins   = (result_df["outcome"] == "win").sum()
        losses = (result_df["outcome"] == "loss").sum()
        pl     = result_df["profit_loss"].sum()

        logger.info(
            f"Liquidadas {len(settled_rows)} apuestas | "
            f"✅ {wins} ganadas | ❌ {losses} perdidas | "
            f"P&L: {pl:+.2f}€"
        )
        return result_df

    # ------------------------------------------------------------------
    # Análisis de rendimiento histórico
    # ------------------------------------------------------------------

    def roi_report(self, conn: psycopg2.extensions.connection) -> pd.DataFrame:
        """
        Lee la vista v_backtest_roi del schema y devuelve un DataFrame
        con el ROI histórico por modelo y tipo de simulación.
        """
        sql = "SELECT * FROM v_backtest_roi ORDER BY is_simulation, roi_pct DESC"
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql)
            rows = cur.fetchall()
        return pd.DataFrame(rows)

    def edge_decay_analysis(
        self, conn: psycopg2.extensions.connection
    ) -> pd.DataFrame:
        """
        Analiza si el edge del modelo se mantiene en el tiempo.
        Agrupa apuestas por mes y calcula ROI mensual.
        Útil para detectar si el modelo se está degradando.
        """
        sql = """
            SELECT
                DATE_TRUNC('month', b.placed_at)   AS month,
                mp.model_version,
                COUNT(*)                           AS bets,
                ROUND(AVG(mp.edge)::NUMERIC, 4)    AS avg_edge_predicted,
                ROUND(
                    100.0 * COUNT(*) FILTER (WHERE b.outcome = 'win')
                    / NULLIF(COUNT(*) FILTER (WHERE b.outcome IN ('win','loss')), 0),
                    2
                )                                  AS hit_rate_pct,
                ROUND(
                    100.0 * SUM(b.profit_loss) / NULLIF(SUM(b.stake), 0),
                    2
                )                                  AS roi_pct
            FROM bets b
            LEFT JOIN model_predictions mp ON mp.id = b.prediction_id
            WHERE b.outcome IN ('win', 'loss', 'pending')
            GROUP BY 1, 2
            ORDER BY 1 DESC, 2
        """
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql)
            rows = cur.fetchall()
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ejemplo de uso
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import numpy as np

    # ── Datos sintéticos para demo sin DB ─────────────────────────────
    np.random.seed(42)
    N = 30

    # Simular output de ShotModel.predict()
    player_ids  = list(range(1, N + 1))
    match_id    = 9001
    predictions = pd.DataFrame({
        "player_id":         player_ids,
        "match_id":          match_id,
        "player_name":       [f"Jugador_{i}" for i in player_ids],
        "match_date":        pd.Timestamp("2024-11-02 20:00", tz="UTC"),
        "league_tier":       np.random.choice([1, 2], N),
        "mu_pred":           np.random.gamma(2, 0.9, N),
        "alpha":             np.random.uniform(0.3, 0.8, N),
        "prob_over_0_5":     np.random.uniform(0.55, 0.95, N),
        "prob_over_1_5":     np.random.uniform(0.30, 0.75, N),
        "prob_over_2_5":     np.random.uniform(0.15, 0.55, N),
        "prob_over_3_5":     np.random.uniform(0.05, 0.30, N),
        "features_snapshot": [{"shots_avg_5g": round(v, 2)} for v in np.random.uniform(1, 4, N)],
    })

    # Simular cuotas de bookmakers
    bookmakers = ["Bet365", "Pinnacle", "Betfair", "Bwin"]
    odds_rows  = []
    for pid in player_ids:
        for line in [0.5, 1.5, 2.5, 3.5]:
            for bm in np.random.choice(bookmakers, size=2, replace=False):
                col  = _line_col(line)
                p    = float(predictions.loc[predictions["player_id"] == pid, col].values[0])
                # Cuota con margen del 6-10% (típico de las casas)
                margin = np.random.uniform(1.06, 1.10)
                odds   = round((1 / p) * margin + np.random.uniform(-0.05, 0.05), 2)
                odds   = max(1.10, odds)
                odds_rows.append({
                    "match_id":    match_id,
                    "player_id":   pid,
                    "market_type": "player_shots_over_under",
                    "line":        line,
                    "side":        "over",
                    "bookmaker":   bm,
                    "odds_decimal": odds,
                })
    odds_df = pd.DataFrame(odds_rows)

    # ── Detección ─────────────────────────────────────────────────────
    detector = ValueDetector(
        min_edge=0.04,
        min_prob_model=0.40,
        max_kelly_fraction=0.05,
        kelly_divisor=4,
    )

    value_bets = detector.detect(predictions, odds_df, lines=[0.5, 1.5, 2.5, 3.5])

    # Resumen
    detector.summary(value_bets)

    # Plan de stakes con bankroll de 1000€
    plan = detector.stake_plan(value_bets, bankroll=1000.0)
    print("── Plan de stakes (bankroll 1000€) ─────────────────────────")
    if not plan.empty:
        print(
            plan[[
                "player_name", "line", "odds_decimal", "bookmaker",
                "edge", "kelly_fraction", "stake_eur", "expected_profit"
            ]].to_string(index=False)
        )
        print(f"\nStake total: {plan['stake_eur'].sum():.2f}€")
        print(f"Profit esperado (si modelo correcto): {plan['expected_profit'].sum():.2f}€")