"""
scheduler.py — Automatización del pipeline completo
=====================================================

Ejecuta tres jobs automáticos:

  1. daily_data_refresh    (cada día a las 06:00)
     → Descarga los partidos de la jornada anterior
     → Inserta shots / stats en DB
     → Liquida apuestas pendientes

  2. pre_match_predictions (cada día a las 10:00)
     → Obtiene partidos de los próximos 3 días
     → Genera features y predicciones
     → Detecta value bets
     → Guarda en model_predictions y bets (simulación)
     → Envía notificación (notifier.py)

  3. weekly_model_retrain  (cada lunes a las 03:00)
     → Reentrena el modelo con los últimos datos
     → Evalúa en el test set más reciente
     → Guarda el modelo si mejora el anterior

Uso:
    # Arrancar el scheduler en background
    python scheduler.py

    # Ejecutar un job manualmente (sin esperar al schedule)
    python scheduler.py --job predictions
    python scheduler.py --job refresh
    python scheduler.py --job retrain
"""

import argparse
import logging
import os
import pickle
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import psycopg2
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

# Imports del proyecto
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.collectors.understat_scraper import UnderstatScraper
from data.collectors.api_football import APIFootballClient
from data.loaders.db_loader import DBLoader
from models.features import FeatureEngineer
from models.shot_model import ShotModel
from models.value_detector import ValueDetector
from pipeline.notifier import Notifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config desde variables de entorno
# ---------------------------------------------------------------------------

DSN              = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/shots_bot")
API_KEY          = os.environ.get("API_FOOTBALL_KEY", "")
MODEL_PATH       = os.environ.get("MODEL_PATH", "models/shot_model_v1.pkl")
BANKROLL         = float(os.environ.get("BANKROLL", "1000"))
PREDICTION_LINES = [0.5, 1.5, 2.5, 3.5]
LEAGUE_IDS_DB    = [1, 2]   # 1=Primera, 2=Segunda


# ---------------------------------------------------------------------------
# Helpers de conexión
# ---------------------------------------------------------------------------

def _get_conn():
    return psycopg2.connect(DSN)


def _load_model() -> ShotModel:
    """Carga el modelo desde disco. Lanza error si no existe."""
    path = Path(MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Modelo no encontrado en {MODEL_PATH}. "
            "Ejecuta primero: python shot_model.py"
        )
    return ShotModel.load(str(path))


# ---------------------------------------------------------------------------
# JOB 1 — Actualización diaria de datos
# ---------------------------------------------------------------------------

def job_daily_data_refresh():
    """
    Descarga partidos terminados del día anterior, inserta en DB
    y liquida apuestas pendientes.

    Cubre:
      - Primera División: scraper Understat (1 temporada activa)
      - Segunda División: API-Football (1 temporada activa)
    """
    logger.info("=" * 55)
    logger.info("JOB: daily_data_refresh")
    logger.info("=" * 55)

    today    = datetime.now(timezone.utc)
    season   = today.year if today.month >= 7 else today.year - 1
    loader   = DBLoader(dsn=DSN)

    # ── Primera: Understat ─────────────────────────────────────────────
    try:
        logger.info("Actualizando Primera División (Understat)...")
        scraper    = UnderstatScraper()
        shots_df   = scraper.get_season_shots("La_liga", season)
        players_df = scraper.get_league_players("La_liga", season)
        matches_df = scraper.get_league_matches("La_liga", season)

        if not shots_df.empty:
            loader.load_understat_season(shots_df, players_df, matches_df, season=season)
            logger.info(f"Primera: {len(shots_df)} remates actualizados")
        else:
            logger.warning("Primera: no se obtuvieron datos de Understat")
    except Exception as e:
        logger.error(f"Error actualizando Primera: {e}", exc_info=True)

    # ── Segunda: API-Football ──────────────────────────────────────────
    try:
        logger.info("Actualizando Segunda División (API-Football)...")
        client   = APIFootballClient(api_key=API_KEY)
        stats_df = client.get_season_player_stats(season=season, min_minutes=1)

        if not stats_df.empty:
            loader.load_segunda_season(stats_df, season=season)
            logger.info(f"Segunda: {len(stats_df)} registros actualizados")
        else:
            logger.warning("Segunda: no se obtuvieron datos de API-Football")
    except Exception as e:
        logger.error(f"Error actualizando Segunda: {e}", exc_info=True)

    # ── Liquidar apuestas pendientes ───────────────────────────────────
    try:
        logger.info("Liquidando apuestas pendientes...")
        detector = ValueDetector()
        conn     = _get_conn()
        with conn:
            settled = detector.settle_bets(conn)
        conn.close()

        if not settled.empty:
            pl = settled["profit_loss"].sum()
            logger.info(f"Liquidadas {len(settled)} apuestas | P&L: {pl:+.2f}€")
    except Exception as e:
        logger.error(f"Error liquidando apuestas: {e}", exc_info=True)

    logger.info("JOB daily_data_refresh completado\n")


# ---------------------------------------------------------------------------
# JOB 2 — Predicciones pre-partido
# ---------------------------------------------------------------------------

def job_pre_match_predictions():
    """
    Genera predicciones para los partidos de los próximos 3 días,
    detecta value bets y envía notificación.
    """
    logger.info("=" * 55)
    logger.info("JOB: pre_match_predictions")
    logger.info("=" * 55)

    # ── Obtener próximos partidos ──────────────────────────────────────
    try:
        client   = APIFootballClient(api_key=API_KEY)
        upcoming = client.get_upcoming_fixtures(days_ahead=3)

        if upcoming.empty:
            logger.info("No hay partidos programados en los próximos 3 días")
            return

        match_ids = upcoming["fixture_id"].tolist()
        logger.info(f"Partidos próximos: {len(match_ids)}")
    except Exception as e:
        logger.error(f"Error obteniendo próximos partidos: {e}", exc_info=True)
        return

    # ── Feature engineering ────────────────────────────────────────────
    try:
        fe      = FeatureEngineer(dsn=DSN)
        pred_df = fe.build_prediction_set(match_ids=match_ids)

        if pred_df.empty:
            logger.warning("No se generaron features para los próximos partidos")
            return
    except Exception as e:
        logger.error(f"Error en feature engineering: {e}", exc_info=True)
        return

    # ── Predicción del modelo ──────────────────────────────────────────
    try:
        model        = _load_model()
        predictions  = model.predict(pred_df, lines=PREDICTION_LINES)
        logger.info(f"Predicciones generadas: {len(predictions)}")
    except Exception as e:
        logger.error(f"Error en predicción: {e}", exc_info=True)
        return

    # ── Obtener cuotas actuales ────────────────────────────────────────
    # En producción aquí iría odds_scraper.py
    # Por ahora se intenta leer cuotas pre-partido de la DB
    try:
        conn = _get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            ids_str = ",".join(str(i) for i in match_ids)
            cur.execute(f"""
                SELECT match_id, player_id, market_type, line, side,
                       bookmaker, odds_decimal, recorded_at
                FROM odds
                WHERE match_id IN ({ids_str})
                  AND is_closing = FALSE
                  AND side = 'over'
            """)
            odds_rows = cur.fetchall()
        conn.close()

        import pandas as pd
        odds_df = pd.DataFrame(odds_rows) if odds_rows else pd.DataFrame()
    except Exception as e:
        logger.error(f"Error cargando cuotas de DB: {e}", exc_info=True)
        import pandas as pd
        odds_df = pd.DataFrame()

    if odds_df.empty:
        logger.warning(
            "No hay cuotas en la DB para estos partidos. "
            "Añade cuotas manualmente o configura odds_scraper.py"
        )
        return

    # ── Detección de value ─────────────────────────────────────────────
    try:
        detector   = ValueDetector(
            min_edge=0.04,
            min_prob_model=0.40,
            max_kelly_fraction=0.05,
            kelly_divisor=4,
        )
        value_bets = detector.detect(predictions, odds_df, lines=PREDICTION_LINES)

        if value_bets.empty:
            logger.info("Sin value bets para esta jornada")
            return

        detector.summary(value_bets)
    except Exception as e:
        logger.error(f"Error en detección de value: {e}", exc_info=True)
        return

    # ── Guardar en DB ──────────────────────────────────────────────────
    try:
        conn = _get_conn()
        with conn:
            pred_ids = detector.save_predictions_to_db(value_bets, conn)
            detector.log_bets(
                value_bets,
                bankroll=BANKROLL,
                conn=conn,
                prediction_ids=pred_ids,
                is_simulation=True,
            )
        conn.close()
    except Exception as e:
        logger.error(f"Error guardando en DB: {e}", exc_info=True)

    # ── Notificación ───────────────────────────────────────────────────
    try:
        notifier = Notifier()
        plan     = detector.stake_plan(value_bets, bankroll=BANKROLL)
        notifier.send_value_bets(plan)
    except Exception as e:
        logger.warning(f"Error en notificación (no crítico): {e}")

    logger.info("JOB pre_match_predictions completado\n")


# ---------------------------------------------------------------------------
# JOB 3 — Reentrenamiento semanal
# ---------------------------------------------------------------------------

def job_weekly_model_retrain():
    """
    Reentrena el modelo con todos los datos disponibles hasta hoy.
    Solo reemplaza el modelo en disco si las métricas mejoran.
    """
    logger.info("=" * 55)
    logger.info("JOB: weekly_model_retrain")
    logger.info("=" * 55)

    import pandas as pd

    # ── Cargar datos ───────────────────────────────────────────────────
    try:
        fe       = FeatureEngineer(dsn=DSN)
        train_df = fe.build_training_set(
            league_ids=LEAGUE_IDS_DB,
            seasons=list(range(2019, datetime.now().year + 1)),
            min_games=5,
        )

        if train_df.empty or len(train_df) < 500:
            logger.warning(f"Datos insuficientes para reentrenar ({len(train_df)} filas)")
            return
    except Exception as e:
        logger.error(f"Error cargando datos: {e}", exc_info=True)
        return

    # ── Split temporal 85/15 ───────────────────────────────────────────
    train_df = train_df.sort_values("match_date")
    split    = int(len(train_df) * 0.85)
    train    = train_df.iloc[:split]
    test     = train_df.iloc[split:]
    logger.info(f"Train: {len(train)} | Test: {len(test)}")

    # ── Entrenar nuevo modelo ──────────────────────────────────────────
    try:
        new_model = ShotModel(n_estimators=400, max_depth=4, learning_rate=0.05)
        new_model.fit(train, val_df=test)
        new_metrics = new_model.evaluate(test, lines=[1.5, 2.5, 3.5])
        logger.info(f"Nuevo modelo — MAE: {new_metrics['mae']} | RMSE: {new_metrics['rmse']}")
    except Exception as e:
        logger.error(f"Error entrenando nuevo modelo: {e}", exc_info=True)
        return

    # ── Comparar con modelo actual ─────────────────────────────────────
    try:
        current_model   = _load_model()
        current_metrics = current_model.evaluate(test, lines=[1.5, 2.5, 3.5])
        logger.info(f"Modelo actual — MAE: {current_metrics['mae']} | RMSE: {current_metrics['rmse']}")

        if new_metrics["mae"] < current_metrics["mae"] * 0.99:  # mejora >1%
            new_model.save(MODEL_PATH)
            logger.info(
                f"✅ Modelo actualizado: MAE {current_metrics['mae']:.4f} → {new_metrics['mae']:.4f}"
            )
        else:
            logger.info(
                f"Modelo actual se mantiene (nueva MAE {new_metrics['mae']:.4f} "
                f"no mejora suficiente sobre {current_metrics['mae']:.4f})"
            )
    except FileNotFoundError:
        # Primer entrenamiento — guardar directamente
        new_model.save(MODEL_PATH)
        logger.info(f"✅ Primer modelo guardado en {MODEL_PATH}")
    except Exception as e:
        logger.error(f"Error comparando modelos: {e}", exc_info=True)

    logger.info("JOB weekly_model_retrain completado\n")


# ---------------------------------------------------------------------------
# Arranque del scheduler
# ---------------------------------------------------------------------------

def run_scheduler():
    """Arranca el scheduler con los tres jobs configurados."""
    scheduler = BlockingScheduler(timezone="Europe/Madrid")

    # Job 1: actualización diaria a las 06:00
    scheduler.add_job(
        job_daily_data_refresh,
        trigger=CronTrigger(hour=6, minute=0),
        id="daily_refresh",
        name="Actualización diaria de datos",
        replace_existing=True,
        misfire_grace_time=3600,  # tolera hasta 1h de retraso
    )

    # Job 2: predicciones a las 10:00
    scheduler.add_job(
        job_pre_match_predictions,
        trigger=CronTrigger(hour=10, minute=0),
        id="pre_match_predictions",
        name="Predicciones pre-partido",
        replace_existing=True,
        misfire_grace_time=3600,
    )

    # Job 3: reentrenamiento semanal, lunes a las 03:00
    scheduler.add_job(
        job_weekly_model_retrain,
        trigger=CronTrigger(day_of_week="mon", hour=3, minute=0),
        id="weekly_retrain",
        name="Reentrenamiento semanal del modelo",
        replace_existing=True,
        misfire_grace_time=7200,
    )

    logger.info("Scheduler arrancado. Jobs programados:")
    for job in scheduler.get_jobs():
        logger.info(f"  [{job.id}] {job.name} → {job.next_run_time}")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler detenido")


# ---------------------------------------------------------------------------
# CLI — ejecución manual de jobs
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shot Bot Scheduler")
    parser.add_argument(
        "--job",
        choices=["refresh", "predictions", "retrain", "settle"],
        help="Ejecutar un job específico ahora (sin esperar al schedule)",
    )
    args = parser.parse_args()

    if args.job == "refresh":
        job_daily_data_refresh()
    elif args.job == "predictions":
        job_pre_match_predictions()
    elif args.job == "retrain":
        job_weekly_model_retrain()
    elif args.job == "settle":
        conn = _get_conn()
        detector = ValueDetector()
        with conn:
            detector.settle_bets(conn)
        conn.close()
    else:
        run_scheduler()