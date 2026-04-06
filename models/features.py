"""
features.py — Feature Engineering para el modelo de remates
=============================================================

Lee de PostgreSQL y produce un DataFrame listo para entrenar
o para hacer predicciones. Una fila = un jugador en un partido.

GRUPOS DE FEATURES
──────────────────
  A. Forma reciente del jugador     (ventanas 3, 5, 10 partidos)
  B. Perfil estable del jugador     (temporada completa / histórico)
  C. Contexto del partido           (local/visitante, rival, jornada)
  D. Perfil defensivo del rival     (remates concedidos, xGA)
  E. Situación táctica              (minutos esperados, rol en equipo)
  F. Features de Primera exclusivas (xG por remate, situación del disparo)

COLUMNAS PRODUCIDAS
───────────────────
  Forma reciente
    shots_avg_3g, shots_avg_5g, shots_avg_10g
    sot_avg_3g,   sot_avg_5g,   sot_avg_10g
    xg_avg_5g,    xg_avg_10g                   [solo Primera]
    xg_per_shot_5g                             [solo Primera]
    minutes_avg_5g
    goals_avg_5g

  Varianza / estabilidad
    shots_std_5g                               (dispersión → parámetro alpha NegBin)
    shots_cv_5g                                (coef. de variación)

  Perfil estable
    shots_season_pg                            (remates/partido en la temporada actual)
    sot_season_pg
    xg_season_pg                               [solo Primera]
    games_played_season

  Contexto partido
    is_home                                    (bool)
    home_advantage                             (shots_avg_5g si local - shots_avg_5g si visitante)
    days_since_last_match                      (descanso)
    matchweek

  Rival defensivo
    rival_shots_conceded_pg                    (remates concedidos por partido, últimas 5 jornadas)
    rival_xga_pg                               [solo Primera]
    rival_defensive_rank                       (percentil 0-1, 1 = defensa más débil)

  Rol táctico / minutos
    started_rate_5g                            (% de partidos como titular, últimos 5)
    avg_minutes_season
    is_penalty_taker                           (bool)
    open_play_shot_rate                        [solo Primera]

  Target (solo en modo entrenamiento)
    shots_actual                               (remates reales del partido)
    sot_actual

Uso:
    fe = FeatureEngineer(dsn="postgresql://...")

    # Para entrenamiento: todos los partidos históricos de un jugador
    df = fe.build_training_set(
        league_ids=[1, 2],      # 1=Primera, 2=Segunda
        seasons=range(2019, 2024),
        min_games=10,
    )

    # Para predicción: próximos partidos (sin target)
    df = fe.build_prediction_set(match_ids=[123456, 123457])
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import psycopg2
import psycopg2.extras

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Queries SQL base
# ---------------------------------------------------------------------------

# Todos los registros de player_match_stats con contexto de partido
_SQL_MATCH_STATS = """
SELECT
    pms.id              AS pms_id,
    pms.player_id,
    p.name              AS player_name,
    p.understat_id,
    p.api_football_id,
    p.position,
    pms.match_id,
    pms.team_id,
    pms.season_id,
    pms.source,
    pms.is_home,
    pms.minutes_played,
    pms.started,
    pms.shots_total,
    pms.shots_on_target,
    pms.shots_off_target,
    pms.shots_blocked,
    pms.xg_total,
    pms.xg_per_shot,
    pms.goals,
    pms.open_play_shots,
    pms.penalty_shots,
    pms.right_foot_shots,
    pms.left_foot_shots,
    pms.headed_shots,
    m.match_date,
    m.matchweek,
    m.home_team_id,
    m.away_team_id,
    m.home_goals,
    m.away_goals,
    s.year_start        AS season_year,
    l.id                AS league_id,
    l.tier              AS league_tier,
    -- Equipo rival
    CASE WHEN pms.is_home THEN m.away_team_id ELSE m.home_team_id END AS rival_team_id
FROM player_match_stats pms
JOIN players   p ON p.id = pms.player_id
JOIN matches   m ON m.id = pms.match_id
JOIN seasons   s ON s.id = pms.season_id
JOIN leagues   l ON l.id = s.league_id
WHERE m.status = 'finished'
  AND pms.minutes_played >= 15
  {where_extra}
ORDER BY pms.player_id, m.match_date
"""

# Stats del equipo rival (para el contexto defensivo)
_SQL_RIVAL_DEFENSE = """
SELECT
    rival_team_id,
    match_date,
    -- remates que el rival permitió en ese partido
    SUM(pms.shots_total)    AS shots_allowed,
    SUM(pms.xg_total)       AS xg_allowed
FROM (
    SELECT
        m.id AS match_id,
        m.match_date,
        m.home_team_id   AS rival_team_id,
        pms.shots_total,
        pms.xg_total
    FROM player_match_stats pms
    JOIN matches m ON m.id = pms.match_id
    WHERE pms.team_id = m.away_team_id
      AND m.status = 'finished'
      AND pms.minutes_played >= 15

    UNION ALL

    SELECT
        m.id,
        m.match_date,
        m.away_team_id,
        pms.shots_total,
        pms.xg_total
    FROM player_match_stats pms
    JOIN matches m ON m.id = pms.match_id
    WHERE pms.team_id = m.home_team_id
      AND m.status = 'finished'
      AND pms.minutes_played >= 15
) sub
GROUP BY rival_team_id, match_date, match_id
ORDER BY rival_team_id, match_date
"""


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """
    Construye el DataFrame de features leyendo directamente de PostgreSQL.

    El procesamiento ocurre en Python/Pandas (no en SQL) para mantener
    la lógica de ventanas deslizantes fácil de auditar y modificar.
    """

    def __init__(self, dsn: str):
        self.dsn = dsn
        self._rival_defense_cache: Optional[pd.DataFrame] = None

    def _query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """Ejecuta una query y devuelve un DataFrame."""
        with psycopg2.connect(self.dsn) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    # ------------------------------------------------------------------
    # Carga de datos base
    # ------------------------------------------------------------------

    def _load_match_stats(
        self,
        league_ids: list[int],
        seasons: list[int],
        player_ids: Optional[list[int]] = None,
        match_ids: Optional[list[int]] = None,
    ) -> pd.DataFrame:
        """
        Carga player_match_stats con contexto completo de partido.
        Filtra por liga, temporada y opcionalmente jugador/partido.
        """
        conditions = []
        if league_ids:
            ids = ",".join(str(i) for i in league_ids)
            conditions.append(f"l.id IN ({ids})")
        if seasons:
            years = ",".join(str(y) for y in seasons)
            conditions.append(f"s.year_start IN ({years})")
        if player_ids:
            pids = ",".join(str(i) for i in player_ids)
            conditions.append(f"pms.player_id IN ({pids})")
        if match_ids:
            mids = ",".join(str(i) for i in match_ids)
            conditions.append(f"pms.match_id IN ({mids})")

        where_extra = ("AND " + " AND ".join(conditions)) if conditions else ""
        sql = _SQL_MATCH_STATS.format(where_extra=where_extra)

        df = self._query(sql)
        df["match_date"] = pd.to_datetime(df["match_date"], utc=True)
        logger.info(f"Registros cargados de DB: {len(df)}")
        return df

    def _load_rival_defense(self) -> pd.DataFrame:
        """
        Carga el perfil defensivo de todos los equipos.
        Se cachea en memoria para evitar queries repetidas.
        """
        if self._rival_defense_cache is None:
            df = self._query(_SQL_RIVAL_DEFENSE)
            df["match_date"] = pd.to_datetime(df["match_date"], utc=True)
            self._rival_defense_cache = df
            logger.info(f"Perfil defensivo cargado: {len(df)} registros")
        return self._rival_defense_cache

    # ------------------------------------------------------------------
    # A + B: Features del jugador (forma reciente + perfil estable)
    # ------------------------------------------------------------------

    def _rolling_player_features(
        self, df: pd.DataFrame, windows: list[int] = [3, 5, 10]
    ) -> pd.DataFrame:
        """
        Calcula features de ventana deslizante por jugador.

        IMPORTANTE: usa .shift(1) para que las features de cada partido
        usen SOLO los partidos ANTERIORES, nunca el partido actual.
        Esto evita look-ahead bias en el entrenamiento.
        """
        df = df.sort_values(["player_id", "match_date"]).copy()

        grp = df.groupby("player_id", sort=False)

        for w in windows:
            # Ventana deslizante con shift(1): excluye el partido actual
            rolled = grp[["shots_total", "shots_on_target", "xg_total",
                           "goals", "minutes_played", "started"]].apply(
                lambda g: g.shift(1).rolling(w, min_periods=1).agg({
                    "shots_total":     ["mean", "std"],
                    "shots_on_target": "mean",
                    "xg_total":        "mean",
                    "goals":           "mean",
                    "minutes_played":  "mean",
                    "started":         "mean",   # tasa de titular
                })
            )

            # Aplanar columnas multi-index
            rolled.columns = [
                f"shots_avg_{w}g",
                f"shots_std_{w}g",
                f"sot_avg_{w}g",
                f"xg_avg_{w}g",
                f"goals_avg_{w}g",
                f"minutes_avg_{w}g",
                f"started_rate_{w}g",
            ]

            df = df.join(rolled)

        # Coeficiente de variación (shots_std / shots_mean) → parámetro alpha NegBin
        for w in windows:
            mean_col = f"shots_avg_{w}g"
            std_col  = f"shots_std_{w}g"
            df[f"shots_cv_{w}g"] = (
                df[std_col] / df[mean_col].replace(0, np.nan)
            ).fillna(0)

        # xG por remate (forma reciente, solo Primera)
        df["xg_per_shot_5g"] = (
            df["xg_avg_5g"] / df["shots_avg_5g"].replace(0, np.nan)
        ).fillna(0)

        return df

    def _season_profile_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula el perfil estable del jugador dentro de la temporada.
        Usa una ventana expandida (todos los partidos anteriores en la temporada).
        También usa shift(1) para evitar look-ahead.
        """
        df = df.sort_values(["player_id", "season_id", "match_date"]).copy()

        grp = df.groupby(["player_id", "season_id"], sort=False)

        expanded = grp[["shots_total", "shots_on_target", "xg_total", "minutes_played"]].apply(
            lambda g: g.shift(1).expanding(min_periods=1).mean()
        )
        expanded.columns = [
            "shots_season_pg",
            "sot_season_pg",
            "xg_season_pg",
            "avg_minutes_season",
        ]

        # Partidos jugados hasta ese momento en la temporada
        games_played = grp["shots_total"].apply(
            lambda g: g.shift(1).expanding().count()
        ).rename("games_played_season")

        df = df.join(expanded).join(games_played)
        return df

    # ------------------------------------------------------------------
    # C: Contexto del partido
    # ------------------------------------------------------------------

    def _match_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Añade features de contexto del partido."""

        # Días desde el último partido del jugador
        df = df.sort_values(["player_id", "match_date"]).copy()
        df["days_since_last_match"] = (
            df.groupby("player_id")["match_date"]
            .diff()
            .dt.total_seconds()
            .div(86400)
            .round(1)
        )
        # En el primer partido no hay dato → usar mediana de la liga (~7 días)
        df["days_since_last_match"] = df["days_since_last_match"].fillna(7.0)
        # Cap en 30 días (pretemporada o lesión no aporta info extra)
        df["days_since_last_match"] = df["days_since_last_match"].clip(upper=30.0)

        # Ventaja local: diferencia entre shots_avg_5g en casa vs fuera
        # Se calcula como feature simple: is_home ya lleva mucha señal sola
        df["is_home"] = df["is_home"].astype(int)

        # Matchweek: tratar nulos
        df["matchweek"] = df["matchweek"].fillna(0).astype(int)

        return df

    # ------------------------------------------------------------------
    # D: Perfil defensivo del rival
    # ------------------------------------------------------------------

    def _rival_defense_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Para cada registro (jugador × partido), calcula las features
        defensivas del equipo rival usando SOLO partidos anteriores al
        partido en cuestión (no look-ahead).

        Usa una ventana de 5 partidos del rival para capturar la forma
        defensiva reciente.
        """
        rival_df = self._load_rival_defense()

        # Para cada rival en cada partido, calcular su forma defensiva
        # reciente a esa fecha usando rolling sobre el histórico del rival
        rival_df = rival_df.sort_values(["rival_team_id", "match_date"]).copy()

        # Rolling 5 partidos del rival (shift(1) para no incluir ese mismo partido)
        rival_rolling = (
            rival_df.groupby("rival_team_id")[["shots_allowed", "xg_allowed"]]
            .apply(lambda g: g.shift(1).rolling(5, min_periods=1).mean())
        )
        rival_rolling.columns = ["rival_shots_conceded_pg", "rival_xga_pg"]
        rival_df = rival_df.join(rival_rolling)

        # Percentil defensivo (en toda la muestra → rank relativo de debilidad)
        rival_season_avg = (
            rival_df.groupby("rival_team_id")["rival_shots_conceded_pg"]
            .mean()
            .rank(pct=True)
            .rename("rival_defensive_rank")
            .reset_index()
        )

        # Merge: para cada fila del df principal, buscar stats del rival
        # usando el rival_team_id y la fecha del partido
        df = df.merge(
            rival_df[["rival_team_id", "match_date",
                       "rival_shots_conceded_pg", "rival_xga_pg"]],
            on=["rival_team_id", "match_date"],
            how="left",
        )
        df = df.merge(rival_season_avg, on="rival_team_id", how="left")

        # Rellenar nulos (equipos nuevos en la liga sin historial)
        df["rival_shots_conceded_pg"]  = df["rival_shots_conceded_pg"].fillna(
            df["rival_shots_conceded_pg"].median()
        )
        df["rival_xga_pg"]             = df["rival_xga_pg"].fillna(
            df["rival_xga_pg"].median()
        )
        df["rival_defensive_rank"]     = df["rival_defensive_rank"].fillna(0.5)

        return df

    # ------------------------------------------------------------------
    # E: Rol táctico
    # ------------------------------------------------------------------

    def _tactical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Features de rol táctico del jugador.
        Usa historial acumulado hasta el partido actual (shift+expanding).
        """
        df = df.sort_values(["player_id", "season_id", "match_date"]).copy()

        # Tasa de penaltis lanzados (proxy: penalty_shots > 0)
        if "penalty_shots" in df.columns:
            grp = df.groupby(["player_id", "season_id"], sort=False)
            penalty_rate = grp["penalty_shots"].apply(
                lambda g: (g.shift(1) > 0).expanding(min_periods=1).mean()
            ).rename("is_penalty_taker_rate")
            df = df.join(penalty_rate)
            df["is_penalty_taker"] = (df["is_penalty_taker_rate"] > 0.3).astype(int)
        else:
            df["is_penalty_taker"] = 0

        # Tasa de remates en juego abierto (solo Primera, donde tenemos situation)
        if "open_play_shots" in df.columns and "shots_total" in df.columns:
            df["open_play_shot_rate"] = (
                df["open_play_shots"] / df["shots_total"].replace(0, np.nan)
            ).fillna(0.0)
        else:
            df["open_play_shot_rate"] = np.nan

        # Posición codificada (para el modelo)
        pos_map = {"FW": 3, "MF": 2, "DF": 1, "GK": 0}
        df["position_code"] = df["position"].map(pos_map).fillna(2).astype(int)

        return df

    # ------------------------------------------------------------------
    # Limpieza final y selección de columnas
    # ------------------------------------------------------------------

    FEATURE_COLS = [
        # Identificadores (no features, para trazabilidad)
        "player_id", "match_id", "season_id", "league_id", "league_tier",
        "player_name", "match_date", "season_year", "source",

        # A. Forma reciente
        "shots_avg_3g",   "sot_avg_3g",
        "shots_avg_5g",   "sot_avg_5g",   "xg_avg_5g",   "goals_avg_5g",
        "shots_avg_10g",  "sot_avg_10g",  "xg_avg_10g",
        "minutes_avg_5g",
        "shots_std_5g",   "shots_cv_5g",
        "xg_per_shot_5g",

        # B. Perfil estable
        "shots_season_pg", "sot_season_pg", "xg_season_pg",
        "avg_minutes_season", "games_played_season",

        # C. Contexto partido
        "is_home", "matchweek", "days_since_last_match",

        # D. Rival
        "rival_shots_conceded_pg", "rival_xga_pg", "rival_defensive_rank",

        # E. Rol táctico
        "started_rate_5g", "is_penalty_taker",
        "open_play_shot_rate", "position_code",

        # Targets (NaN en predicción)
        "shots_actual", "sot_actual",
    ]

    def _add_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Añade las columnas target para entrenamiento.
        En predicción estas columnas serán NaN.
        """
        df["shots_actual"] = df["shots_total"]
        df["sot_actual"]   = df["shots_on_target"]
        return df

    def _select_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Selecciona las columnas finales, rellena nulos residuales
        y elimina filas sin suficiente historial.
        """
        # Asegurar que todas las columnas existen
        for col in self.FEATURE_COLS:
            if col not in df.columns:
                df[col] = np.nan

        df = df[self.FEATURE_COLS].copy()

        # Rellenar nulos numéricos con 0 (features de xG solo en Primera)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)

        return df

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def build_training_set(
        self,
        league_ids: list[int] = [1, 2],
        seasons: list[int] = None,
        player_ids: Optional[list[int]] = None,
        min_games: int = 5,
    ) -> pd.DataFrame:
        """
        Construye el DataFrame completo para entrenamiento.

        Incluye todas las features + columnas target (shots_actual, sot_actual).
        Filtra jugadores con menos de min_games partidos (poca muestra).

        Args:
            league_ids:  [1] = Primera, [2] = Segunda, [1,2] = ambas
            seasons:     lista de años de inicio; None = todas las disponibles
            player_ids:  filtrar jugadores específicos; None = todos
            min_games:   mínimo de partidos para incluir al jugador

        Returns:
            DataFrame con una fila por jugador por partido,
            ordenado por player_id y match_date.
        """
        seasons = seasons or list(range(2019, 2025))

        logger.info("Construyendo training set...")
        df = self._load_match_stats(league_ids, seasons, player_ids)

        if df.empty:
            logger.warning("No se encontraron datos. Comprueba la DB.")
            return pd.DataFrame(columns=self.FEATURE_COLS)

        logger.info("Calculando features del jugador...")
        df = self._rolling_player_features(df)
        df = self._season_profile_features(df)

        logger.info("Calculando contexto del partido...")
        df = self._match_context_features(df)

        logger.info("Calculando perfil defensivo del rival...")
        df = self._rival_defense_features(df)

        logger.info("Calculando features tácticas...")
        df = self._tactical_features(df)

        logger.info("Añadiendo targets...")
        df = self._add_targets(df)

        logger.info("Limpiando y seleccionando columnas...")
        df = self._select_and_clean(df)

        # Filtrar jugadores con poca muestra
        games_by_player = df.groupby("player_id")["match_id"].count()
        valid_players = games_by_player[games_by_player >= min_games].index
        df = df[df["player_id"].isin(valid_players)]

        logger.info(
            f"Training set final: {len(df)} filas | "
            f"{df['player_id'].nunique()} jugadores | "
            f"{df['match_id'].nunique()} partidos"
        )
        return df

    def build_prediction_set(
        self,
        match_ids: list[int],
        player_ids: Optional[list[int]] = None,
    ) -> pd.DataFrame:
        """
        Construye el DataFrame de features para partidos futuros (sin targets).

        Se usa antes de cada jornada para generar predicciones.
        Los targets (shots_actual, sot_actual) quedarán en NaN.

        Args:
            match_ids:  IDs internos de los partidos a predecir (tabla matches)
            player_ids: filtrar jugadores específicos; None = todos los del partido

        Returns:
            DataFrame de features, una fila por jugador por partido.
        """
        logger.info(f"Construyendo prediction set para {len(match_ids)} partidos...")

        # Para predicción necesitamos todos los partidos históricos del jugador
        # (para calcular el rolling), más el partido futuro.
        # Cargamos el historial completo y filtramos al final.
        df_hist = self._load_match_stats(
            league_ids=[1, 2],
            seasons=list(range(2019, 2026)),
            player_ids=player_ids,
        )

        if df_hist.empty:
            return pd.DataFrame(columns=self.FEATURE_COLS)

        df_hist = self._rolling_player_features(df_hist)
        df_hist = self._season_profile_features(df_hist)
        df_hist = self._match_context_features(df_hist)
        df_hist = self._rival_defense_features(df_hist)
        df_hist = self._tactical_features(df_hist)

        # targets vacíos
        df_hist["shots_actual"] = np.nan
        df_hist["sot_actual"]   = np.nan

        df_hist = self._select_and_clean(df_hist)

        # Filtrar solo los partidos que queremos predecir
        prediction = df_hist[df_hist["match_id"].isin(match_ids)]
        logger.info(f"Prediction set: {len(prediction)} filas")
        return prediction

    def feature_importance_check(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Correlaciones rápidas de cada feature con el target shots_actual.
        Útil para detectar features con poca señal antes de entrenar.
        """
        numeric_features = [
            c for c in df.columns
            if c not in ["player_id", "match_id", "season_id", "league_id",
                         "player_name", "match_date", "source",
                         "shots_actual", "sot_actual"]
            and df[c].dtype in [np.float64, np.int64, int, float]
        ]

        corr = (
            df[numeric_features + ["shots_actual"]]
            .corr()["shots_actual"]
            .drop("shots_actual")
            .abs()
            .sort_values(ascending=False)
            .reset_index()
        )
        corr.columns = ["feature", "abs_corr_with_shots"]
        return corr


# ---------------------------------------------------------------------------
# Ejemplo de uso
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    DSN = os.environ.get(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/shots_bot"
    )

    fe = FeatureEngineer(dsn=DSN)

    # ── Training set completo ──────────────────────────────────────────
    print("\n=== Building training set ===")
    train_df = fe.build_training_set(
        league_ids=[1, 2],
        seasons=list(range(2019, 2024)),
        min_games=5,
    )

    if not train_df.empty:
        print(f"\nShape: {train_df.shape}")
        print(f"Ligas: {train_df['league_id'].value_counts().to_dict()}")
        print(f"Temporadas: {sorted(train_df['season_year'].unique())}")
        print(f"\nPrimeras 5 columnas de features:\n")
        print(train_df[[
            "player_name", "match_date", "is_home",
            "shots_avg_5g", "rival_shots_conceded_pg", "shots_actual"
        ]].head(10).to_string(index=False))

        # ── Correlaciones ──────────────────────────────────────────────
        print("\n=== Top 10 features por correlación con shots_actual ===")
        corr = fe.feature_importance_check(train_df)
        print(corr.head(10).to_string(index=False))

        # ── Split Primera vs Segunda ───────────────────────────────────
        primera = train_df[train_df["league_tier"] == 1]
        segunda = train_df[train_df["league_tier"] == 2]
        print(f"\nPrimera: {len(primera)} filas | Segunda: {len(segunda)} filas")
        print(f"xG disponible en Primera: {primera['xg_avg_5g'].notna().sum()} filas")
        print(f"xG disponible en Segunda: {segunda['xg_avg_5g'].notna().sum()} filas (esperado: 0)")