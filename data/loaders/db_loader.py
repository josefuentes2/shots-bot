"""
db_loader.py — Carga de datos en PostgreSQL
============================================

Puente entre los scrapers y la base de datos.
Recibe DataFrames de understat_scraper.py y api_football.py
y los inserta en las tablas del schema.sql con toda la lógica
de resolución de FKs, deduplicación y upsert.

Orden de inserción (respeta dependencias de FK):
  1. leagues   → ya poblada por schema.sql con INSERT iniciales
  2. seasons   → upsert por (league_id, year_start)
  3. teams     → upsert por understat_name o api_football_id
  4. players   → upsert por understat_id o api_football_id
  5. matches   → upsert por understat_id o api_football_id
  6. shots     → upsert por understat_id          [solo Primera]
  7. player_match_stats → upsert por (match_id, player_id)
                          se llama aggregate_shots_to_stats() para Primera

Uso básico:
    from db_loader import DBLoader

    loader = DBLoader()                         # lee DATABASE_URL del entorno

    # Cargar temporada completa de Primera (Understat)
    loader.load_understat_season(shots_df, players_df, matches_df, season=2023)

    # Cargar temporada completa de Segunda (API-Football)
    loader.load_segunda_season(stats_df, season=2023)

    # Cargar cuotas
    loader.load_odds(odds_df)

Variables de entorno requeridas:
    DATABASE_URL=postgresql://user:password@localhost:5432/shots_bot

    O bien las variables individuales:
    DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
"""

import os
import logging
from contextlib import contextmanager
from typing import Optional

import pandas as pd
import psycopg2
import psycopg2.extras
from psycopg2.extras import execute_values

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _get_dsn() -> str:
    """Construye la cadena de conexión desde variables de entorno."""
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    host     = os.environ.get("DB_HOST",     "localhost")
    port     = os.environ.get("DB_PORT",     "5432")
    name     = os.environ.get("DB_NAME",     "shots_bot")
    user     = os.environ.get("DB_USER",     "postgres")
    password = os.environ.get("DB_PASSWORD", "")
    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


def _safe_val(val, cast=None):
    """None-safe cast. Devuelve None si el valor es NaN o vacío."""
    if val is None:
        return None
    try:
        import math
        if isinstance(val, float) and math.isnan(val):
            return None
    except Exception:
        pass
    if val == "":
        return None
    if cast:
        try:
            return cast(val)
        except (TypeError, ValueError):
            return None
    return val


def _df_to_records(df: pd.DataFrame, cols: list[str]) -> list[tuple]:
    """
    Convierte un DataFrame a lista de tuplas con las columnas indicadas.
    Columnas ausentes se rellenan con None.
    """
    rows = []
    for _, row in df.iterrows():
        record = tuple(
            _safe_val(row.get(col)) for col in cols
        )
        rows.append(record)
    return rows


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class DBLoader:
    """
    Carga DataFrames de los scrapers en PostgreSQL.

    Todas las operaciones usan ON CONFLICT DO UPDATE (upsert),
    por lo que es seguro ejecutar el loader varias veces sobre
    los mismos datos sin generar duplicados.
    """

    def __init__(self, dsn: Optional[str] = None):
        self.dsn = dsn or _get_dsn()
        self._test_connection()

    def _test_connection(self):
        try:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
            logger.info("Conexión a PostgreSQL OK")
        except Exception as e:
            logger.error(f"No se pudo conectar a la DB: {e}")
            raise

    @contextmanager
    def _conn(self):
        """Context manager que abre y cierra la conexión automáticamente."""
        conn = psycopg2.connect(self.dsn)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 1. Seasons
    # ------------------------------------------------------------------

    def upsert_season(
        self,
        conn,
        league_id: int,
        year_start: int,
    ) -> int:
        """
        Inserta o recupera una temporada. Devuelve su season_id interno.
        """
        label = f"{year_start}/{str(year_start + 1)[2:]}"
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO seasons (league_id, year_start, label)
                VALUES (%s, %s, %s)
                ON CONFLICT (league_id, year_start) DO UPDATE
                    SET label = EXCLUDED.label
                RETURNING id
            """, (league_id, year_start, label))
            return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # 2. Teams
    # ------------------------------------------------------------------

    def upsert_team_understat(self, conn, name: str, league_id: int) -> int:
        """
        Upsert por understat_name. Devuelve team_id interno.
        """
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO teams (name, understat_name, league_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (understat_name) DO UPDATE
                    SET name = EXCLUDED.name
                RETURNING id
            """, (name, name, league_id))
            return cur.fetchone()[0]

    def upsert_team_api_football(
        self, conn, api_id: int, name: str, league_id: int
    ) -> int:
        """
        Upsert por api_football_id. Devuelve team_id interno.
        """
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO teams (name, api_football_id, league_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (api_football_id) DO UPDATE
                    SET name = EXCLUDED.name
                RETURNING id
            """, (name, api_id, league_id))
            return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # 3. Players
    # ------------------------------------------------------------------

    def upsert_player_understat(self, conn, understat_id: str, name: str) -> int:
        """
        Upsert jugador por understat_id. Devuelve player_id interno.
        """
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO players (name, understat_id)
                VALUES (%s, %s)
                ON CONFLICT (understat_id) DO UPDATE
                    SET name = EXCLUDED.name,
                        updated_at = NOW()
                RETURNING id
            """, (name, str(understat_id)))
            return cur.fetchone()[0]

    def upsert_player_api_football(
        self, conn, api_id: int, name: str, position: Optional[str] = None
    ) -> int:
        """
        Upsert jugador por api_football_id. Devuelve player_id interno.
        Normaliza la posición de API-Football (G/D/M/F → GK/DF/MF/FW).
        """
        pos_map = {"G": "GK", "D": "DF", "M": "MF", "F": "FW"}
        pos = pos_map.get(position or "", None)

        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO players (name, api_football_id, position)
                VALUES (%s, %s, %s)
                ON CONFLICT (api_football_id) DO UPDATE
                    SET name     = EXCLUDED.name,
                        position = COALESCE(EXCLUDED.position, players.position),
                        updated_at = NOW()
                RETURNING id
            """, (name, api_id, pos))
            return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # 4. Matches
    # ------------------------------------------------------------------

    def upsert_match_understat(
        self,
        conn,
        understat_match_id: str,
        season_id: int,
        home_team_id: int,
        away_team_id: int,
        match_date: str,
        home_goals: Optional[int] = None,
        away_goals: Optional[int] = None,
        home_xg: Optional[float] = None,
        away_xg: Optional[float] = None,
    ) -> int:
        """Upsert partido por understat_id. Devuelve match_id interno."""
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO matches (
                    understat_id, season_id, home_team_id, away_team_id,
                    match_date, home_goals, away_goals, home_xg, away_xg,
                    status, source
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'finished', 'understat')
                ON CONFLICT (understat_id) DO UPDATE SET
                    home_goals  = COALESCE(EXCLUDED.home_goals,  matches.home_goals),
                    away_goals  = COALESCE(EXCLUDED.away_goals,  matches.away_goals),
                    home_xg     = COALESCE(EXCLUDED.home_xg,     matches.home_xg),
                    away_xg     = COALESCE(EXCLUDED.away_xg,     matches.away_xg),
                    updated_at  = NOW()
                RETURNING id
            """, (
                str(understat_match_id), season_id, home_team_id, away_team_id,
                match_date, home_goals, away_goals, home_xg, away_xg,
            ))
            return cur.fetchone()[0]

    def upsert_match_api_football(
        self,
        conn,
        api_fixture_id: int,
        season_id: int,
        home_team_id: int,
        away_team_id: int,
        match_date: str,
        home_goals: Optional[int] = None,
        away_goals: Optional[int] = None,
    ) -> int:
        """Upsert partido por api_football_id. Devuelve match_id interno."""
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO matches (
                    api_football_id, season_id, home_team_id, away_team_id,
                    match_date, home_goals, away_goals, status, source
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'finished', 'api_football')
                ON CONFLICT (api_football_id) DO UPDATE SET
                    home_goals = COALESCE(EXCLUDED.home_goals, matches.home_goals),
                    away_goals = COALESCE(EXCLUDED.away_goals, matches.away_goals),
                    updated_at = NOW()
                RETURNING id
            """, (
                api_fixture_id, season_id, home_team_id, away_team_id,
                match_date, home_goals, away_goals,
            ))
            return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # 5. Shots batch (Understat — Primera)
    # ------------------------------------------------------------------

    def _bulk_insert_shots(self, conn, rows: list[tuple]):
        """
        Inserción masiva de remates con execute_values (muy eficiente).
        Cada tupla: (understat_id, match_id, player_id, season_id,
                     minute, is_home, xg, result, shot_type,
                     situation, last_action, pos_x, pos_y)
        """
        sql = """
            INSERT INTO shots (
                understat_id, match_id, player_id, season_id,
                minute, is_home, xg, result, shot_type,
                situation, last_action, pos_x, pos_y
            ) VALUES %s
            ON CONFLICT (understat_id) DO NOTHING
        """
        with conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=500)
        logger.info(f"  → {len(rows)} remates insertados/ignorados")

    # ------------------------------------------------------------------
    # 6. player_match_stats batch (API-Football — Segunda)
    # ------------------------------------------------------------------

    def _bulk_upsert_segunda_stats(self, conn, rows: list[tuple]):
        """
        Upsert masivo de stats de jugador por partido para Segunda División.
        Cada tupla: (match_id, player_id, team_id, season_id,
                     is_home, minutes_played, started,
                     shots_total, shots_on_target, shots_off_target, shots_blocked,
                     goals, assists, source)
        """
        sql = """
            INSERT INTO player_match_stats (
                match_id, player_id, team_id, season_id,
                is_home, minutes_played, started,
                shots_total, shots_on_target, shots_off_target, shots_blocked,
                goals, source
            ) VALUES %s
            ON CONFLICT (match_id, player_id) DO UPDATE SET
                minutes_played   = COALESCE(EXCLUDED.minutes_played,   player_match_stats.minutes_played),
                shots_total      = COALESCE(EXCLUDED.shots_total,      player_match_stats.shots_total),
                shots_on_target  = COALESCE(EXCLUDED.shots_on_target,  player_match_stats.shots_on_target),
                shots_off_target = COALESCE(EXCLUDED.shots_off_target, player_match_stats.shots_off_target),
                shots_blocked    = COALESCE(EXCLUDED.shots_blocked,    player_match_stats.shots_blocked),
                goals            = COALESCE(EXCLUDED.goals,            player_match_stats.goals)
        """
        with conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=500)
        logger.info(f"  → {len(rows)} filas player_match_stats upserted")

    # ------------------------------------------------------------------
    # 7. Odds
    # ------------------------------------------------------------------

    def load_odds(self, odds_df: pd.DataFrame):
        """
        Inserta cuotas históricas en la tabla odds.

        El DataFrame debe tener las columnas:
            match_id (interno DB), player_id (interno DB, opcional),
            market_type, line, side, bookmaker, odds_decimal,
            recorded_at, is_closing, source
        """
        required = ["match_id", "market_type", "line", "side", "bookmaker", "odds_decimal", "recorded_at"]
        missing = [c for c in required if c not in odds_df.columns]
        if missing:
            raise ValueError(f"Columnas requeridas ausentes en odds_df: {missing}")

        cols = [
            "match_id", "player_id", "market_type", "line", "side",
            "bookmaker", "odds_decimal", "recorded_at", "is_closing", "source",
        ]
        rows = _df_to_records(odds_df, cols)

        sql = """
            INSERT INTO odds (
                match_id, player_id, market_type, line, side,
                bookmaker, odds_decimal, recorded_at, is_closing, source
            ) VALUES %s
            ON CONFLICT DO NOTHING
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                execute_values(cur, sql, rows, page_size=500)
        logger.info(f"Cuotas insertadas: {len(rows)}")

    # ------------------------------------------------------------------
    # 8. Pipeline principal — Understat (Primera División)
    # ------------------------------------------------------------------

    def load_understat_season(
        self,
        shots_df: pd.DataFrame,
        players_df: pd.DataFrame,
        matches_df: pd.DataFrame,
        season: int,
        league_id_db: int = 1,         # 1 = La Liga en nuestra DB
    ):
        """
        Carga una temporada completa de Understat en PostgreSQL.

        Args:
            shots_df:    DataFrame de understat_scraper.get_season_shots()
            players_df:  DataFrame de understat_scraper.get_league_players()
            matches_df:  DataFrame de understat_scraper.get_league_matches()
            season:      año de inicio de la temporada (ej. 2023)
            league_id_db: FK a la tabla leagues (1 = La Liga)

        Orden de inserción:
            season → teams (home/away) → players → matches → shots
            → aggregate_shots_to_stats() por cada match_id
        """
        logger.info(f"\n{'='*55}")
        logger.info(f"Cargando Understat — La Liga {season}/{season+1}")
        logger.info(f"{'='*55}")
        logger.info(f"  shots: {len(shots_df)} | players: {len(players_df)} | matches: {len(matches_df)}")

        with self._conn() as conn:

            # ── Season ────────────────────────────────────────────────
            season_id = self.upsert_season(conn, league_id_db, season)
            logger.info(f"Season ID: {season_id}")

            # ── Teams ──────────────────────────────────────────────────
            # Extraer equipos únicos desde shots_df
            team_names = set()
            if "home_team" in shots_df.columns:
                team_names |= set(shots_df["home_team"].dropna().unique())
            if "away_team" in shots_df.columns:
                team_names |= set(shots_df["away_team"].dropna().unique())

            team_name_to_id: dict[str, int] = {}
            for name in team_names:
                if name:
                    tid = self.upsert_team_understat(conn, name, league_id_db)
                    team_name_to_id[name] = tid
            logger.info(f"Teams procesados: {len(team_name_to_id)}")

            # ── Players ────────────────────────────────────────────────
            # Extraer jugadores únicos desde shots_df
            player_map: dict[str, int] = {}   # understat_player_id → db_player_id
            unique_players = (
                shots_df[["player_id", "player_name"]]
                .drop_duplicates(subset=["player_id"])
                .dropna(subset=["player_id"])
            )
            for _, row in unique_players.iterrows():
                pid = self.upsert_player_understat(
                    conn,
                    understat_id=str(row["player_id"]),
                    name=str(row["player_name"]),
                )
                player_map[str(row["player_id"])] = pid
            logger.info(f"Players procesados: {len(player_map)}")

            # ── Matches ────────────────────────────────────────────────
            match_map: dict[str, int] = {}   # understat_match_id → db_match_id
            unique_matches = (
                shots_df[["match_id", "home_team", "away_team", "date"]]
                .drop_duplicates(subset=["match_id"])
                .dropna(subset=["match_id"])
            )
            for _, row in unique_matches.iterrows():
                home_id = team_name_to_id.get(str(row.get("home_team", "")))
                away_id = team_name_to_id.get(str(row.get("away_team", "")))
                if not home_id or not away_id:
                    continue
                mid = self.upsert_match_understat(
                    conn,
                    understat_match_id=str(row["match_id"]),
                    season_id=season_id,
                    home_team_id=home_id,
                    away_team_id=away_id,
                    match_date=str(row.get("date", "")),
                )
                match_map[str(row["match_id"])] = mid
            logger.info(f"Matches procesados: {len(match_map)}")

            # ── Shots ──────────────────────────────────────────────────
            shot_rows = []
            skipped   = 0
            for _, row in shots_df.iterrows():
                match_id_db  = match_map.get(str(row.get("match_id", "")))
                player_id_db = player_map.get(str(row.get("player_id", "")))
                shot_id      = str(row.get("shot_id", ""))

                if not match_id_db or not player_id_db or not shot_id:
                    skipped += 1
                    continue

                # Normalizar valores que tienen CHECKs en la DB
                result    = str(row.get("result", "MissedShot"))
                shot_type = str(row.get("shot_type", "RightFoot"))
                situation = str(row.get("situation", "OpenPlay"))

                # Mapeos de valores que Understat usa de forma distinta al schema
                RESULT_MAP = {
                    "Goal":        "Goal",
                    "SavedShot":   "SavedShot",
                    "MissedShots": "MissedShot",
                    "MissedShot":  "MissedShot",
                    "BlockedShot": "BlockedShot",
                    "OwnGoal":     "OwnGoal",
                }
                SITUATION_MAP = {
                    "OpenPlay":        "OpenPlay",
                    "FromCorner":      "FromCorner",
                    "DirectFreekick":  "DirectFreekick",
                    "Penalty":         "Penalty",
                    "SetPiece":        "SetPiece",
                    "FreekickShot":    "DirectFreekick",
                }
                SHOTTYPE_MAP = {
                    "RightFoot":     "RightFoot",
                    "LeftFoot":      "LeftFoot",
                    "Head":          "Head",
                    "OtherBodyPart": "OtherBodyPart",
                }

                result    = RESULT_MAP.get(result, "MissedShot")
                situation = SITUATION_MAP.get(situation, "OpenPlay")
                shot_type = SHOTTYPE_MAP.get(shot_type, "RightFoot")

                xg    = _safe_val(row.get("xg", 0), float) or 0.0
                xg    = min(max(xg, 0.0), 1.0)       # clamp al rango del CHECK
                pos_x = _safe_val(row.get("x"), float)
                pos_y = _safe_val(row.get("y"), float)
                if pos_x: pos_x = min(max(pos_x, 0.0), 1.0)
                if pos_y: pos_y = min(max(pos_y, 0.0), 1.0)

                shot_rows.append((
                    shot_id,
                    match_id_db,
                    player_id_db,
                    season_id,
                    _safe_val(row.get("minute", 0), int) or 0,
                    bool(row.get("is_home", False)),
                    xg,
                    result,
                    shot_type,
                    situation,
                    _safe_val(row.get("last_action")),
                    pos_x,
                    pos_y,
                ))

            if skipped:
                logger.warning(f"Remates saltados (FK no resuelta): {skipped}")

            self._bulk_insert_shots(conn, shot_rows)

            # ── Aggregate → player_match_stats ─────────────────────────
            logger.info("Agregando shots → player_match_stats...")
            match_ids_db = list(set(match_map.values()))
            with conn.cursor() as cur:
                for mid in match_ids_db:
                    cur.execute("SELECT aggregate_shots_to_stats(%s)", (mid,))
            logger.info(f"  → {len(match_ids_db)} partidos agregados")

        logger.info(f"✅ Understat {season}/{season+1} cargado correctamente")

    # ------------------------------------------------------------------
    # 9. Pipeline principal — API-Football (Segunda División)
    # ------------------------------------------------------------------

    def load_segunda_season(
        self,
        stats_df: pd.DataFrame,
        season: int,
        league_id_db: int = 2,         # 2 = Segunda División en nuestra DB
    ):
        """
        Carga una temporada completa de API-Football (Segunda) en PostgreSQL.

        Args:
            stats_df:    DataFrame de APIFootballClient.get_season_player_stats()
            season:      año de inicio de la temporada
            league_id_db: FK a la tabla leagues (2 = Segunda División)

        Orden de inserción:
            season → teams → players → matches → player_match_stats
        """
        logger.info(f"\n{'='*55}")
        logger.info(f"Cargando API-Football — Segunda {season}/{season+1}")
        logger.info(f"{'='*55}")
        logger.info(f"  Filas: {len(stats_df)}")

        with self._conn() as conn:

            # ── Season ────────────────────────────────────────────────
            season_id = self.upsert_season(conn, league_id_db, season)
            logger.info(f"Season ID: {season_id}")

            # ── Teams ──────────────────────────────────────────────────
            team_api_to_db: dict[int, int] = {}

            # Equipos locales
            home_teams = (
                stats_df[stats_df["is_home"] == True][["home_team_id", "home_team_name"]]
                .drop_duplicates(subset=["home_team_id"])
                .dropna(subset=["home_team_id"])
            )
            for _, row in home_teams.iterrows():
                api_id = _safe_val(row["home_team_id"], int)
                if api_id:
                    tid = self.upsert_team_api_football(conn, api_id, str(row["home_team_name"]), league_id_db)
                    team_api_to_db[api_id] = tid

            # Equipos visitantes
            away_teams = (
                stats_df[stats_df["is_home"] == False][["away_team_id", "away_team_name"]]
                .drop_duplicates(subset=["away_team_id"])
                .dropna(subset=["away_team_id"])
            )
            for _, row in away_teams.iterrows():
                api_id = _safe_val(row["away_team_id"], int)
                if api_id:
                    tid = self.upsert_team_api_football(conn, api_id, str(row["away_team_name"]), league_id_db)
                    team_api_to_db[api_id] = tid

            logger.info(f"Teams procesados: {len(team_api_to_db)}")

            # ── Players ────────────────────────────────────────────────
            player_api_to_db: dict[int, int] = {}
            unique_players = (
                stats_df[["api_football_player_id", "player_name", "position"]]
                .drop_duplicates(subset=["api_football_player_id"])
                .dropna(subset=["api_football_player_id"])
            )
            for _, row in unique_players.iterrows():
                api_id = _safe_val(row["api_football_player_id"], int)
                if api_id:
                    pid = self.upsert_player_api_football(
                        conn,
                        api_id=api_id,
                        name=str(row["player_name"]),
                        position=_safe_val(row.get("position")),
                    )
                    player_api_to_db[api_id] = pid
            logger.info(f"Players procesados: {len(player_api_to_db)}")

            # ── Matches ────────────────────────────────────────────────
            fixture_to_db: dict[int, int] = {}
            unique_fixtures = (
                stats_df[[
                    "api_football_fixture_id", "home_team_id", "away_team_id",
                    "match_date", "home_goals", "away_goals",
                ]]
                .drop_duplicates(subset=["api_football_fixture_id"])
                .dropna(subset=["api_football_fixture_id"])
            )
            skipped_matches = 0
            for _, row in unique_fixtures.iterrows():
                fid      = _safe_val(row["api_football_fixture_id"], int)
                home_api = _safe_val(row["home_team_id"], int)
                away_api = _safe_val(row["away_team_id"], int)
                home_db  = team_api_to_db.get(home_api)
                away_db  = team_api_to_db.get(away_api)

                if not fid or not home_db or not away_db:
                    skipped_matches += 1
                    continue

                mid = self.upsert_match_api_football(
                    conn,
                    api_fixture_id=fid,
                    season_id=season_id,
                    home_team_id=home_db,
                    away_team_id=away_db,
                    match_date=str(row.get("match_date", "")),
                    home_goals=_safe_val(row.get("home_goals"), int),
                    away_goals=_safe_val(row.get("away_goals"), int),
                )
                fixture_to_db[fid] = mid

            if skipped_matches:
                logger.warning(f"Fixtures saltados (team FK no resuelta): {skipped_matches}")
            logger.info(f"Matches procesados: {len(fixture_to_db)}")

            # ── player_match_stats ─────────────────────────────────────
            stat_rows = []
            skipped_stats = 0
            for _, row in stats_df.iterrows():
                fid      = _safe_val(row.get("api_football_fixture_id"), int)
                pid_api  = _safe_val(row.get("api_football_player_id"), int)
                match_db = fixture_to_db.get(fid)
                player_db = player_api_to_db.get(pid_api)

                if not match_db or not player_db:
                    skipped_stats += 1
                    continue

                # team_id: se determina por is_home
                is_home  = bool(row.get("is_home", False))
                home_api = _safe_val(row.get("home_team_id"), int)
                away_api = _safe_val(row.get("away_team_id"), int)
                team_api = home_api if is_home else away_api
                team_db  = team_api_to_db.get(team_api)

                if not team_db:
                    skipped_stats += 1
                    continue

                stat_rows.append((
                    match_db,
                    player_db,
                    team_db,
                    season_id,
                    is_home,
                    _safe_val(row.get("minutes_played"), int),
                    _safe_val(row.get("started"), bool),
                    _safe_val(row.get("shots_total"), int) or 0,
                    _safe_val(row.get("shots_on_target"), int) or 0,
                    _safe_val(row.get("shots_off_target"), int) or 0,
                    0,   # shots_blocked (no disponible en API-Football por jugador)
                    _safe_val(row.get("goals"), int) or 0,
                    "api_football",
                ))

            if skipped_stats:
                logger.warning(f"Stats saltadas (FK no resuelta): {skipped_stats}")

            self._bulk_upsert_segunda_stats(conn, stat_rows)

        logger.info(f"✅ API-Football {season}/{season+1} cargado correctamente")

    # ------------------------------------------------------------------
    # 10. Utilidades de diagnóstico
    # ------------------------------------------------------------------

    def row_counts(self) -> dict:
        """Devuelve el número de filas de cada tabla principal."""
        tables = [
            "leagues", "seasons", "teams", "players",
            "matches", "shots", "player_match_stats", "odds", "bets",
        ]
        counts = {}
        with self._conn() as conn:
            with conn.cursor() as cur:
                for table in tables:
                    cur.execute(f"SELECT COUNT(*) FROM {table}")
                    counts[table] = cur.fetchone()[0]
        return counts

    def print_summary(self):
        """Imprime un resumen del estado de la base de datos."""
        counts = self.row_counts()
        print("\n── Estado de la base de datos ──────────────────")
        for table, count in counts.items():
            print(f"  {table:<25} {count:>10,} filas")
        print("─" * 49)


# ---------------------------------------------------------------------------
# Ejemplo de uso end-to-end
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    # Configurar conexión
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/shots_bot")

    loader = DBLoader()

    # ── Verificar estado inicial ───────────────────────────────────────
    loader.print_summary()

    # ── Pipeline Understat (Primera) ──────────────────────────────────
    # from data.collectors.understat_scraper import UnderstatScraper
    # scraper = UnderstatScraper()
    # season = 2023
    # shots_df   = scraper.get_season_shots("La_liga", season)
    # players_df = scraper.get_league_players("La_liga", season)
    # matches_df = scraper.get_league_matches("La_liga", season)
    # loader.load_understat_season(shots_df, players_df, matches_df, season=season)

    # ── Pipeline API-Football (Segunda) ───────────────────────────────
    # from data.collectors.api_football import APIFootballClient
    # client = APIFootballClient(api_key=os.environ["API_FOOTBALL_KEY"])
    # stats_df = client.get_season_player_stats(season=2023)
    # loader.load_segunda_season(stats_df, season=2023)

    # ── Resumen final ──────────────────────────────────────────────────
    # loader.print_summary()