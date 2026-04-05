"""
API-Football — Módulo para Segunda División Española
=====================================================

Fuente: v3.football.api-sports.io  (mismo proveedor que api-football.com)
Auth:   Header  "x-apisports-key: TU_API_KEY"
Plan:   Free → 100 req/día | Pro → 7 500 req/día | Ultra → sin límite

IDs clave:
    La Liga (Primera)  → league_id = 140
    Segunda División   → league_id = 141

Estrategia de requests (eficiencia de créditos):
    1. fixtures?league=141&season=YYYY&status=FT
       → devuelve todos los fixture_ids de la temporada (1 request)
    2. fixtures?ids=ID1-ID2-...-ID20
       → stats completas de hasta 20 partidos por request
       → (~22 requests para temporada completa de Segunda ~460 partidos)
    Total histórico 5 temporadas ≈ 110 requests

Datos por jugador que provee API-Football para Segunda:
    shots.total, shots.on, offsides, goals.total, goals.assists,
    passes.total, passes.key, passes.accuracy,
    tackles.total, dribbles, fouls, cards, minutes, rating

NOTA: API-Football NO da xG ni posición del disparo.
      Para eso usamos Understat (solo Primera).
      Esta tabla alimenta player_match_stats con source='api_football'.

Uso básico:
    client = APIFootballClient(api_key="TU_KEY")

    # Temporada completa → DataFrame listo para insertar en DB
    df = client.get_season_player_stats(season=2023)

    # Un solo partido
    df = client.get_fixture_player_stats(fixture_id=1234567)

    # Pipeline histórico completo
    client.build_dataset(seasons=range(2019, 2024), output_path="data/segunda_stats.csv")

    # Próximos partidos (para predicciones)
    upcoming = client.get_upcoming_fixtures(days_ahead=7)
"""

import os
import time
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import requests
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

BASE_URL    = "https://v3.football.api-sports.io"
LEAGUE_ID   = 141          # Segunda División
PRIMERA_ID  = 140          # La Liga (referencia cruzada)

# Máximo de fixture IDs por request (límite de la API)
CHUNK_SIZE  = 20

# Segundos entre requests (plan Free → 10 req/min máximo)
REQUEST_DELAY = 6.5

# Statuses de partidos terminados
FINISHED_STATUSES = "FT-AET-PEN"

# Campos de shots que nos interesan del response de la API
SHOT_FIELDS = [
    "shots_total",
    "shots_on_target",
]


# ---------------------------------------------------------------------------
# Helpers de parsing
# ---------------------------------------------------------------------------

def _safe_int(val) -> Optional[int]:
    try:
        return int(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _parse_rating(val) -> Optional[float]:
    """Rating de jugador: string '7.5' → float 7.5"""
    if val is None:
        return None
    try:
        return round(float(str(val)), 2)
    except (TypeError, ValueError):
        return None


def _parse_player_stats(player_block: dict, fixture_meta: dict, is_home: bool) -> dict:
    """
    Extrae y normaliza las estadísticas de un jugador de un partido.

    Estructura del response de API-Football:
    {
      "player": {"id": 123, "name": "...", "photo": "..."},
      "statistics": [{
        "games": {"minutes": 90, "number": 9, "position": "F", "rating": "7.5",
                  "captain": false, "substitute": false},
        "shots": {"total": 3, "on": 2},
        "goals": {"total": 1, "conceded": 0, "assists": 0, "saves": null},
        "passes": {"total": 22, "key": 1, "accuracy": "79"},
        "tackles": {"total": 0, "blocks": null, "interceptions": null},
        "duels":   {"total": 4, "won": 2},
        "dribbles":{"attempts": 1, "success": 1, "past": null},
        "fouls":   {"drawn": 1, "committed": 0},
        "cards":   {"yellow": 0, "red": 0},
        "penalty": {"won": null, "committed": null, "scored": 0, "missed": 0, "saved": null}
      }]
    }
    """
    player  = player_block.get("player", {})
    stats   = player_block.get("statistics", [{}])[0]

    games    = stats.get("games",    {})
    shots    = stats.get("shots",    {})
    goals    = stats.get("goals",    {})
    passes   = stats.get("passes",   {})
    tackles  = stats.get("tackles",  {})
    duels    = stats.get("duels",    {})
    dribbles = stats.get("dribbles", {})
    fouls    = stats.get("fouls",    {})
    cards    = stats.get("cards",    {})
    penalty  = stats.get("penalty",  {})

    minutes = _safe_int(games.get("minutes"))

    # Shots inside/outside box no están en el response de jugador individual,
    # solo en el de equipo. Los dejamos None (se pueden cruzar con fixture stats).
    return {
        # Identidad
        "api_football_player_id":   _safe_int(player.get("id")),
        "player_name":              player.get("name", ""),

        # Contexto del partido
        "api_football_fixture_id":  fixture_meta["fixture_id"],
        "match_date":               fixture_meta["match_date"],
        "season":                   fixture_meta["season"],
        "league_id":                fixture_meta["league_id"],
        "home_team_id":             fixture_meta["home_team_id"],
        "away_team_id":             fixture_meta["away_team_id"],
        "home_team_name":           fixture_meta["home_team_name"],
        "away_team_name":           fixture_meta["away_team_name"],
        "is_home":                  is_home,

        # Participación
        "minutes_played":           minutes,
        "position":                 games.get("position"),       # G / D / M / F
        "jersey_number":            _safe_int(games.get("number")),
        "started":                  not games.get("substitute", True),
        "rating":                   _parse_rating(games.get("rating")),

        # ── REMATES (columnas centrales) ──────────────────────────────────
        "shots_total":              _safe_int(shots.get("total")),
        "shots_on_target":          _safe_int(shots.get("on")),
        # shots_off_target se deriva: total - on (si ambos disponibles)
        "shots_off_target": (
            (_safe_int(shots.get("total")) or 0) - (_safe_int(shots.get("on")) or 0)
            if shots.get("total") is not None and shots.get("on") is not None
            else None
        ),

        # Goles
        "goals":                    _safe_int(goals.get("total")),
        "assists":                  _safe_int(goals.get("assists")),
        "saves":                    _safe_int(goals.get("saves")),

        # Pases
        "passes_total":             _safe_int(passes.get("total")),
        "passes_key":               _safe_int(passes.get("key")),
        "passes_accuracy_pct":      _safe_int(passes.get("accuracy")),

        # Defensa
        "tackles_total":            _safe_int(tackles.get("total")),
        "blocks":                   _safe_int(tackles.get("blocks")),
        "interceptions":            _safe_int(tackles.get("interceptions")),

        # Duelos y regates
        "duels_total":              _safe_int(duels.get("total")),
        "duels_won":                _safe_int(duels.get("won")),
        "dribbles_attempts":        _safe_int(dribbles.get("attempts")),
        "dribbles_success":         _safe_int(dribbles.get("success")),

        # Disciplina
        "fouls_drawn":              _safe_int(fouls.get("drawn")),
        "fouls_committed":          _safe_int(fouls.get("committed")),
        "yellow_cards":             _safe_int(cards.get("yellow")),
        "red_cards":                _safe_int(cards.get("red")),

        # Penaltis
        "penalties_scored":         _safe_int(penalty.get("scored")),
        "penalties_missed":         _safe_int(penalty.get("missed")),
        "penalties_won":            _safe_int(penalty.get("won")),
    }


def _parse_fixture_meta(fixture_data: dict) -> dict:
    """Extrae metadata del partido del response de fixtures."""
    fixture = fixture_data.get("fixture", {})
    league  = fixture_data.get("league",  {})
    teams   = fixture_data.get("teams",   {})

    return {
        "fixture_id":      fixture.get("id"),
        "match_date":      fixture.get("date"),
        "season":          league.get("season"),
        "league_id":       league.get("id"),
        "home_team_id":    teams.get("home", {}).get("id"),
        "away_team_id":    teams.get("away", {}).get("id"),
        "home_team_name":  teams.get("home", {}).get("name", ""),
        "away_team_name":  teams.get("away", {}).get("name", ""),
        "home_goals":      fixture_data.get("goals", {}).get("home"),
        "away_goals":      fixture_data.get("goals", {}).get("away"),
        "status":          fixture.get("status", {}).get("short", ""),
    }


# ---------------------------------------------------------------------------
# Cliente principal
# ---------------------------------------------------------------------------

class APIFootballClient:
    """
    Cliente para v3.football.api-sports.io enfocado en stats de jugadores
    de Segunda División Española.

    Gestiona automáticamente:
      - Rate limiting (respeta el plan Free y Pro)
      - Chunking de fixture IDs (máx. 20 por request)
      - Reintentos con backoff exponencial
      - Tracking de requests restantes (cabeceras x-ratelimit-*)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        league_id: int = LEAGUE_ID,
        request_delay: float = REQUEST_DELAY,
    ):
        self.api_key       = api_key or os.environ.get("API_FOOTBALL_KEY", "")
        self.league_id     = league_id
        self.request_delay = request_delay
        self.session       = requests.Session()
        self.session.headers.update({
            "x-apisports-key": self.api_key,
            "Accept":          "application/json",
        })
        # Contadores de rate limit (actualizados desde cabeceras)
        self._requests_remaining = None
        self._requests_limit     = None

        if not self.api_key:
            logger.warning(
                "API key no configurada. "
                "Pasa api_key= o define la variable de entorno API_FOOTBALL_KEY."
            )

    # ------------------------------------------------------------------
    # Request base con reintentos
    # ------------------------------------------------------------------

    def _get(self, endpoint: str, params: dict = None) -> dict:
        """
        GET con reintentos exponenciales y tracking de rate limit.
        Devuelve el campo 'response' del JSON o {} en caso de error.
        """
        url = f"{BASE_URL}/{endpoint.lstrip('/')}"

        for attempt in range(4):
            try:
                resp = self.session.get(url, params=params, timeout=30)

                # Actualizar contadores de rate limit
                self._requests_remaining = resp.headers.get("x-ratelimit-requests-remaining")
                self._requests_limit     = resp.headers.get("x-ratelimit-requests-limit")

                if self._requests_remaining is not None:
                    remaining = int(self._requests_remaining)
                    if remaining < 10:
                        logger.warning(f"⚠️  Solo {remaining} requests restantes en el plan")
                    if remaining == 0:
                        logger.error("Límite de requests alcanzado. Espera hasta mañana (plan Free).")
                        return {}

                resp.raise_for_status()
                data = resp.json()

                # API-Football devuelve errors dentro del JSON con status 200
                if data.get("errors"):
                    logger.error(f"API error: {data['errors']}")
                    return {}

                time.sleep(self.request_delay)
                return data

            except requests.HTTPError as e:
                if e.response.status_code == 429:
                    wait = (attempt + 1) * 30
                    logger.warning(f"Rate limit 429 — esperando {wait}s")
                    time.sleep(wait)
                else:
                    logger.error(f"HTTP {e.response.status_code} en {url}: {e}")
                    break
            except requests.RequestException as e:
                wait = (2 ** attempt) * self.request_delay
                logger.warning(f"Intento {attempt+1}/4 fallido: {e}. Reintentando en {wait:.1f}s")
                time.sleep(wait)

        return {}

    def remaining_requests(self) -> Optional[int]:
        """Retorna los requests restantes del plan (del último response)."""
        if self._requests_remaining is not None:
            return int(self._requests_remaining)
        return None

    # ------------------------------------------------------------------
    # 1. Fixture IDs de una temporada
    # ------------------------------------------------------------------

    def get_season_fixture_ids(
        self,
        season: int,
        include_live: bool = False,
    ) -> list[int]:
        """
        Devuelve todos los fixture_ids terminados de la temporada.
        Usa 1 solo request.

        Args:
            season:       año de inicio (2023 → 2023/24)
            include_live: incluir partidos en curso
        """
        statuses = FINISHED_STATUSES
        if include_live:
            statuses += "-1H-HT-2H-ET-BT-P"

        logger.info(f"Obteniendo fixture IDs: Segunda {season}/{season+1}")
        data = self._get("fixtures", params={
            "league":  self.league_id,
            "season":  season,
            "status":  statuses,
        })

        fixtures = data.get("response", [])
        ids = [f["fixture"]["id"] for f in fixtures if f.get("fixture", {}).get("id")]
        logger.info(f"  → {len(ids)} partidos encontrados")
        return ids

    # ------------------------------------------------------------------
    # 2. Stats de jugadores de un batch de fixtures (hasta 20)
    # ------------------------------------------------------------------

    def _get_fixtures_batch(self, fixture_ids: list[int]) -> list[dict]:
        """
        Obtiene datos de hasta 20 partidos en una sola request.
        Devuelve lista de dicts crudos del response.
        """
        ids_param = "-".join(str(i) for i in fixture_ids[:CHUNK_SIZE])
        data = self._get("fixtures", params={"ids": ids_param})
        return data.get("response", [])

    def get_fixture_player_stats(self, fixture_id: int) -> pd.DataFrame:
        """
        Devuelve stats de todos los jugadores de un partido específico.

        Args:
            fixture_id: ID del partido en API-Football
        """
        data = self._get("fixtures/players", params={"fixture": fixture_id})
        response = data.get("response", [])

        if not response:
            # Intentar extraer desde fixtures completo
            raw = self._get_fixtures_batch([fixture_id])
            if raw:
                return self._parse_fixtures_response(raw)
            return pd.DataFrame()

        return self._parse_fixture_players_response(response, fixture_id)

    def _parse_fixture_players_response(
        self, response: list, fixture_id: int
    ) -> pd.DataFrame:
        """
        Parsea el response del endpoint fixtures/players.
        Estructura: [{team: {...}, players: [{player, statistics}]}]
        """
        rows = []
        for team_block in response:
            team    = team_block.get("team", {})
            players = team_block.get("players", [])
            is_home = team_block.get("team", {}).get("id") is not None  # se setea después

            fixture_meta = {
                "fixture_id":     fixture_id,
                "match_date":     None,
                "season":         None,
                "league_id":      self.league_id,
                "home_team_id":   None,
                "away_team_id":   None,
                "home_team_name": "",
                "away_team_name": "",
            }

            for player_block in players:
                row = _parse_player_stats(player_block, fixture_meta, is_home=None)
                row["team_id"]   = team.get("id")
                row["team_name"] = team.get("name", "")
                rows.append(row)

        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def _parse_fixtures_response(self, response: list) -> pd.DataFrame:
        """
        Parsea el response del endpoint fixtures?ids=...
        Incluye metadata del partido + stats de jugadores de ambos equipos.
        """
        rows = []
        for fixture_data in response:
            meta    = _parse_fixture_meta(fixture_data)
            players = fixture_data.get("players", [])

            # players es lista de {team: {...}, players: [{player, statistics}]}
            home_team_id = meta["home_team_id"]

            for team_block in players:
                team_id = team_block.get("team", {}).get("id")
                is_home = (team_id == home_team_id)

                for player_block in team_block.get("players", []):
                    row = _parse_player_stats(player_block, meta, is_home=is_home)
                    row["team_id"]   = team_id
                    row["team_name"] = team_block.get("team", {}).get("name", "")
                    row["home_goals"] = meta.get("home_goals")
                    row["away_goals"] = meta.get("away_goals")
                    rows.append(row)

        return pd.DataFrame(rows) if rows else pd.DataFrame()

    # ------------------------------------------------------------------
    # 3. Temporada completa → DataFrame
    # ------------------------------------------------------------------

    def get_season_player_stats(
        self,
        season: int,
        min_minutes: int = 0,
    ) -> pd.DataFrame:
        """
        Descarga stats de todos los jugadores de todos los partidos
        de una temporada. Usa la estrategia de chunking (20 fixtures/request).

        Args:
            season:      año de inicio de temporada
            min_minutes: filtrar jugadores con menos minutos (0 = sin filtro)

        Returns:
            DataFrame con una fila por jugador por partido
        """
        fixture_ids = self.get_season_fixture_ids(season)
        if not fixture_ids:
            return pd.DataFrame()

        # Dividir en chunks de 20
        chunks = [
            fixture_ids[i:i + CHUNK_SIZE]
            for i in range(0, len(fixture_ids), CHUNK_SIZE)
        ]
        total_chunks = len(chunks)
        logger.info(
            f"Descargando {len(fixture_ids)} partidos en {total_chunks} requests..."
        )

        all_rows = []
        for i, chunk in enumerate(chunks, 1):
            logger.info(
                f"  Chunk {i}/{total_chunks} "
                f"({len(chunk)} partidos) | "
                f"Requests restantes: {self.remaining_requests()}"
            )
            raw = self._get_fixtures_batch(chunk)
            df_chunk = self._parse_fixtures_response(raw)
            if not df_chunk.empty:
                all_rows.append(df_chunk)

        if not all_rows:
            return pd.DataFrame()

        df = pd.concat(all_rows, ignore_index=True)
        df["season"] = season

        if min_minutes > 0 and "minutes_played" in df.columns:
            df = df[df["minutes_played"].fillna(0) >= min_minutes]

        logger.info(f"Total registros temporada {season}: {len(df)}")
        return df

    # ------------------------------------------------------------------
    # 4. Próximos partidos (para el pipeline de predicciones)
    # ------------------------------------------------------------------

    def get_upcoming_fixtures(self, days_ahead: int = 7) -> pd.DataFrame:
        """
        Devuelve los próximos partidos de Segunda División.
        Usado para preparar predicciones antes de cada jornada.

        Args:
            days_ahead: ventana de días hacia adelante
        """
        today = datetime.now(timezone.utc)
        end   = today + timedelta(days=days_ahead)

        data = self._get("fixtures", params={
            "league": self.league_id,
            "season": today.year if today.month >= 7 else today.year - 1,
            "from":   today.strftime("%Y-%m-%d"),
            "to":     end.strftime("%Y-%m-%d"),
            "status": "NS",   # Not Started
        })

        fixtures = data.get("response", [])
        if not fixtures:
            return pd.DataFrame()

        rows = [_parse_fixture_meta(f) for f in fixtures]
        df = pd.DataFrame(rows)
        logger.info(f"Próximos {len(df)} partidos en los siguientes {days_ahead} días")
        return df

    # ------------------------------------------------------------------
    # 5. Forma reciente de un jugador (últimos N partidos)
    # ------------------------------------------------------------------

    def get_player_recent_form(
        self,
        api_football_player_id: int,
        season: int,
        last_n: int = 5,
    ) -> pd.DataFrame:
        """
        Devuelve stats de los últimos N partidos de un jugador.
        Endpoint: players?id=&season=&league=

        ⚠️  Este endpoint consume 1 request por jugador.
            Para histórico masivo, usar get_season_player_stats() + filtrar.
        """
        data = self._get("players", params={
            "id":     api_football_player_id,
            "season": season,
            "league": self.league_id,
        })

        players = data.get("response", [])
        if not players:
            return pd.DataFrame()

        player_info  = players[0].get("player", {})
        season_stats = players[0].get("statistics", [])

        # La API devuelve stats agregadas de temporada, no por partido
        # Para por-partido, necesitamos cruzar con get_season_player_stats()
        return pd.DataFrame(season_stats)

    # ------------------------------------------------------------------
    # 6. Pipeline histórico → CSV (con resume)
    # ------------------------------------------------------------------

    def build_dataset(
        self,
        seasons: range | list = range(2019, 2024),
        output_path: str = "data/segunda_player_stats.csv",
        resume: bool = True,
        min_minutes: int = 1,
    ) -> pd.DataFrame:
        """
        Descarga histórico de N temporadas y guarda en CSV.
        Con opción de reanudar si se interrumpe.

        Estimación de requests:
            Segunda ≈ 460 partidos/temporada
            460 / 20 = 23 requests/temporada
            5 temporadas = ~115 requests (viable en plan Free en 2-3 días)

        Args:
            seasons:      iterable de años de inicio
            output_path:  ruta del CSV de salida
            resume:       saltar temporadas ya descargadas
            min_minutes:  excluir jugadores con menos minutos
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        existing        = pd.DataFrame()
        existing_seasons = set()

        if resume and output.exists():
            existing = pd.read_csv(output)
            if "season" in existing.columns:
                existing_seasons = set(existing["season"].dropna().astype(int).unique())
                logger.info(f"Temporadas ya descargadas: {sorted(existing_seasons)}")

        new_dfs = []
        for season in seasons:
            if int(season) in existing_seasons:
                logger.info(f"Saltando temporada {season} (ya existe en CSV)")
                continue

            logger.info(f"\n{'='*50}")
            logger.info(f"Temporada {season}/{season+1}")
            logger.info(f"{'='*50}")

            df_season = self.get_season_player_stats(season, min_minutes=min_minutes)
            if not df_season.empty:
                new_dfs.append(df_season)
                # Guardado incremental
                combined = pd.concat([existing] + new_dfs, ignore_index=True)
                combined.to_csv(output, index=False)
                logger.info(f"💾 Guardado incremental → {output} ({len(combined)} filas)")

        final = pd.concat([existing] + new_dfs, ignore_index=True) if new_dfs else existing
        final.to_csv(output, index=False)
        logger.info(f"\nDataset final: {len(final)} filas → {output}")
        return final

    # ------------------------------------------------------------------
    # 7. Utilidades de diagnóstico
    # ------------------------------------------------------------------

    def check_coverage(self, season: int = 2023) -> dict:
        """
        Verifica qué estadísticas están disponibles para Segunda División.
        Útil para saber si shots por jugador están cubiertos.
        """
        data = self._get("leagues", params={
            "id":     self.league_id,
            "season": season,
        })
        leagues = data.get("response", [])
        if not leagues:
            return {}

        coverage = leagues[0].get("seasons", [{}])[-1].get("coverage", {})
        logger.info("Cobertura Segunda División:")
        for k, v in coverage.items():
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    logger.info(f"  {k}.{sub_k}: {sub_v}")
            else:
                logger.info(f"  {k}: {v}")
        return coverage

    def get_request_status(self) -> dict:
        """Llama a un endpoint mínimo para ver el estado del rate limit."""
        data = self._get("status")
        info = data.get("response", {})
        logger.info(f"Plan: {info.get('plan', {})}")
        logger.info(f"Requests hoy: {info.get('requests', {})}")
        return info


# ---------------------------------------------------------------------------
# Funciones de análisis post-importación
# ---------------------------------------------------------------------------

def shots_summary_segunda(df: pd.DataFrame, min_games: int = 5) -> pd.DataFrame:
    """
    Resumen de stats de remates por jugador para Segunda División.
    Equivalente a shots_per_game() del scraper de Understat.

    Args:
        df:         DataFrame de get_season_player_stats()
        min_games:  mínimo de partidos para incluir al jugador
    """
    if df.empty or "shots_total" not in df.columns:
        return pd.DataFrame()

    agg = (
        df[df["minutes_played"].fillna(0) >= 20]  # excluir cameos
        .groupby(["api_football_player_id", "player_name", "team_name"])
        .agg(
            games=("api_football_fixture_id", "nunique"),
            minutes_total=("minutes_played", "sum"),
            shots_total=("shots_total", "sum"),
            shots_on_target=("shots_on_target", "sum"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            rating_avg=("rating", "mean"),
        )
        .reset_index()
    )

    agg = agg[agg["games"] >= min_games].copy()

    agg["shots_pg"]     = (agg["shots_total"]     / agg["games"]).round(3)
    agg["sot_pg"]       = (agg["shots_on_target"]  / agg["games"]).round(3)
    agg["goals_pg"]     = (agg["goals"]             / agg["games"]).round(3)
    agg["minutes_pg"]   = (agg["minutes_total"]     / agg["games"]).round(1)
    agg["conversion"]   = (agg["goals"] / agg["shots_total"].replace(0, 1)).round(3)
    agg["rating_avg"]   = agg["rating_avg"].round(2)

    return agg.sort_values("shots_pg", ascending=False)


def merge_with_understat(
    segunda_df: pd.DataFrame,
    understat_df: pd.DataFrame,
    key: str = "player_name",
) -> pd.DataFrame:
    """
    Intenta cruzar jugadores entre Segunda (API-Football) y Primera (Understat)
    cuando un jugador ha jugado en ambas divisiones.
    Útil para comparar perfiles de remates entre divisiones.

    Nota: el cruce por nombre es frágil. Mejor usar una tabla de mapeo manual
    para jugadores que hayan cambiado de división.
    """
    segunda_agg = shots_summary_segunda(segunda_df)
    if segunda_agg.empty or understat_df.empty:
        return pd.DataFrame()

    merged = segunda_agg.merge(
        understat_df[["player_name", "shots_pg", "xg_per_shot", "conversion_rate"]].rename(
            columns={
                "shots_pg":       "understat_shots_pg",
                "xg_per_shot":    "understat_xg_per_shot",
                "conversion_rate":"understat_conversion",
            }
        ),
        on="player_name",
        how="left",
    )
    return merged


# ---------------------------------------------------------------------------
# Ejemplo de uso
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # Configurar API key (o exportar API_FOOTBALL_KEY=tu_key en el entorno)
    API_KEY = os.environ.get("API_FOOTBALL_KEY", "TU_API_KEY_AQUI")

    client = APIFootballClient(api_key=API_KEY)

    # --- Verificar estado del plan ---
    print("\n=== Estado del plan ===")
    client.get_request_status()

    # --- Verificar cobertura de Segunda ===
    print("\n=== Cobertura Segunda División 2023/24 ===")
    client.check_coverage(season=2023)

    # --- Próximos partidos ---
    print("\n=== Próximos partidos (7 días) ===")
    upcoming = client.get_upcoming_fixtures(days_ahead=7)
    if not upcoming.empty:
        print(upcoming[["fixture_id", "match_date", "home_team_name", "away_team_name"]].to_string(index=False))

    # --- Temporada 2023/24 completa ---
    # print("\n=== Temporada 2023/24 ===")
    # df = client.get_season_player_stats(season=2023, min_minutes=20)
    # if not df.empty:
    #     top = shots_summary_segunda(df, min_games=10)
    #     print("\nTop 15 jugadores por remates/partido (Segunda 2023/24):")
    #     print(top.head(15)[["player_name", "team_name", "games", "shots_pg", "sot_pg", "goals_pg"]].to_string(index=False))

    # --- Pipeline histórico (descomentar para ejecutar) ---
    # final_df = client.build_dataset(
    #     seasons=range(2019, 2024),
    #     output_path="data/segunda_player_stats.csv",
    #     resume=True,
    #     min_minutes=1,
    # )