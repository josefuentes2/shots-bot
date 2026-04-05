"""
Understat Scraper — Remates por jugador
LaLiga (Primera División) | Temporadas 2014/15 → actualidad

Understat embeds all data as JSON inside <script> tags.
No third-party scraping libraries needed — just requests + bs4.

Estructura de datos extraída por jugador y remate:
  - player_id, player_name
  - match_id, date, home_team, away_team
  - minute, result (Goal / SavedShot / MissedShot / BlockedShot)
  - shot_type (RightFoot / LeftFoot / Head)
  - xG (expected goals value del remate)
  - X, Y (posición normalizada en el campo, 0-1)
  - situation (OpenPlay / FromCorner / DirectFreekick / Penalty / SetPiece)
  - last_action (tipo de acción previa: Pass, Cross, etc.)
  - is_home (bool)

NOTA: Segunda División no está en Understat.
      Para Segunda usar el módulo api_football.py (próximo paso).

Uso:
    scraper = UnderstatScraper()

    # Temporada completa (todos los jugadores)
    df = scraper.get_season_shots("La_liga", 2023)

    # Jugador específico por su ID de Understat
    df = scraper.get_player_shots(player_id=838)  # 838 = Lewandowski

    # Cargar todos los jugadores de la liga en una temporada
    players = scraper.get_league_players("La_liga", 2023)

    # Pipeline completo: varias temporadas → CSV
    scraper.build_dataset(
        league="La_liga",
        seasons=range(2019, 2024),
        output_path="data/laliga_shots.csv"
    )
"""

import json
import re
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

import requests
import pandas as pd
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

BASE_URL = "https://understat.com"

LEAGUES = {
    "laliga":   "La_liga",    # Primera División
    "epl":      "EPL",
    "bundesliga": "Bundesliga",
    "serie_a":  "Serie_A",
    "ligue_1":  "Ligue_1",
}

# Temporadas disponibles desde 2014/15 (año de inicio de cada temporada)
FIRST_SEASON = 2014

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "es-ES,es;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Pausa entre peticiones para no saturar el servidor
REQUEST_DELAY = 1.5   # segundos


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _extract_json_from_script(script_tag: str) -> dict | list | None:
    """
    Understat embeds data as:
        var someVar = JSON.parse('...encoded json...')
    Este helper extrae y decodifica ese JSON.
    """
    match = re.search(r"JSON\.parse\('(.+?)'\)", script_tag, re.DOTALL)
    if not match:
        return None
    raw = match.group(1)
    # Understat escapa las comillas con \" y los unicode como \uXXXX
    raw = raw.encode("utf-8").decode("unicode_escape")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parse error: {e}")
        return None


def _fetch_page(url: str, session: requests.Session) -> BeautifulSoup | None:
    """GET con reintentos y rate limiting."""
    for attempt in range(3):
        try:
            response = session.get(url, headers=HEADERS, timeout=20)
            response.raise_for_status()
            time.sleep(REQUEST_DELAY)
            return BeautifulSoup(response.content, "lxml")
        except requests.RequestException as e:
            logger.warning(f"Intento {attempt + 1}/3 fallido para {url}: {e}")
            time.sleep(REQUEST_DELAY * (attempt + 1))
    logger.error(f"No se pudo obtener: {url}")
    return None


def _normalize_shot(shot: dict, player_name: str = "", is_home: bool | None = None) -> dict:
    """
    Convierte un dict raw de Understat al esquema normalizado del proyecto.
    Todos los campos numéricos se castean explícitamente.
    """
    return {
        "shot_id":       shot.get("id", ""),
        "player_id":     shot.get("player_id", ""),
        "player_name":   shot.get("player", player_name),
        "match_id":      shot.get("match_id", ""),
        "date":          shot.get("date", ""),
        "home_team":     shot.get("h_team", ""),
        "away_team":     shot.get("a_team", ""),
        "minute":        int(shot.get("minute", 0) or 0),
        "result":        shot.get("result", ""),          # Goal, SavedShot, MissedShot, BlockedShot
        "shot_type":     shot.get("shotType", ""),        # RightFoot, LeftFoot, Head
        "situation":     shot.get("situation", ""),       # OpenPlay, Corner, FreekickShot, Penalty
        "last_action":   shot.get("lastAction", ""),      # Pass, Cross, None, etc.
        "xg":            float(shot.get("xG", 0) or 0),
        "x":             float(shot.get("X", 0) or 0),   # coord normalizada (0=portería propia, 1=portería rival)
        "y":             float(shot.get("Y", 0) or 0),   # coord normalizada (0=banda izq, 1=banda der)
        "is_home":       is_home,
        "season":        shot.get("season", ""),
    }


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class UnderstatScraper:
    """
    Scraper para understat.com especializado en datos de remates por jugador.

    Proporciona:
      - get_league_players()   → metadata de jugadores de una liga/temporada
      - get_league_matches()   → lista de partidos de una liga/temporada
      - get_match_shots()      → todos los remates de un partido
      - get_player_shots()     → todos los remates de un jugador (todas las temp.)
      - get_season_shots()     → remates de toda la temporada de una liga
      - build_dataset()        → pipeline completo a CSV
    """

    def __init__(self):
        self.session = requests.Session()

    # ------------------------------------------------------------------
    # 1. Jugadores de la liga
    # ------------------------------------------------------------------

    def get_league_players(self, league: str = "La_liga", season: int = 2023) -> pd.DataFrame:
        """
        Devuelve metadata + stats agregadas de todos los jugadores de la liga.

        Columnas clave: player_id, player_name, team, position,
                        games, time, goals, xg, shots, key_passes, yellow, red

        Args:
            league: nombre Understat de la liga (ej. "La_liga")
            season: año de inicio de temporada (ej. 2023 → 2023/24)
        """
        url = f"{BASE_URL}/league/{league}/{season}"
        logger.info(f"Obteniendo jugadores: {league} {season}/{season+1}")

        soup = _fetch_page(url, self.session)
        if not soup:
            return pd.DataFrame()

        scripts = soup.find_all("script")

        # El script con playersData es el índice 4 en la página de liga
        for script in scripts:
            content = script.string or ""
            if "playersData" in content:
                data = _extract_json_from_script(content)
                if data:
                    df = pd.DataFrame(data)
                    df["season"] = season
                    df["league"] = league
                    # Castear columnas numéricas
                    num_cols = ["games", "time", "goals", "xG", "assists",
                                "shots", "key_passes", "yellow_cards", "red_cards",
                                "npg", "npxG", "xGChain", "xGBuildup"]
                    for col in num_cols:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                    logger.info(f"  → {len(df)} jugadores encontrados")
                    return df

        logger.warning("No se encontró playersData en la página")
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 2. Partidos de la liga
    # ------------------------------------------------------------------

    def get_league_matches(self, league: str = "La_liga", season: int = 2023) -> pd.DataFrame:
        """
        Devuelve todos los partidos de la liga/temporada con sus IDs.
        Los IDs son necesarios para get_match_shots().
        """
        url = f"{BASE_URL}/league/{league}/{season}"
        logger.info(f"Obteniendo partidos: {league} {season}/{season+1}")

        soup = _fetch_page(url, self.session)
        if not soup:
            return pd.DataFrame()

        scripts = soup.find_all("script")
        for script in scripts:
            content = script.string or ""
            if "datesData" in content:
                data = _extract_json_from_script(content)
                if data:
                    df = pd.DataFrame(data)
                    df["season"] = season
                    df["league"] = league
                    # Sólo partidos ya jugados
                    if "isResult" in df.columns:
                        df = df[df["isResult"] == True].copy()
                    logger.info(f"  → {len(df)} partidos encontrados")
                    return df

        logger.warning("No se encontró datesData en la página")
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 3. Remates de un partido
    # ------------------------------------------------------------------

    def get_match_shots(self, match_id: str | int) -> pd.DataFrame:
        """
        Devuelve todos los remates de un partido específico.

        Cada fila es un remate con: jugador, minuto, xG, posición (X,Y),
        resultado, tipo de disparo y acción previa.
        """
        url = f"{BASE_URL}/match/{match_id}"
        soup = _fetch_page(url, self.session)
        if not soup:
            return pd.DataFrame()

        scripts = soup.find_all("script")
        for script in scripts:
            content = script.string or ""
            if "shotsData" in content:
                data = _extract_json_from_script(content)
                if data and isinstance(data, dict):
                    shots_home = [
                        _normalize_shot(s, is_home=True)
                        for s in data.get("h", [])
                    ]
                    shots_away = [
                        _normalize_shot(s, is_home=False)
                        for s in data.get("a", [])
                    ]
                    all_shots = shots_home + shots_away
                    if all_shots:
                        return pd.DataFrame(all_shots)

        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 4. Remates de un jugador (todas las temporadas disponibles)
    # ------------------------------------------------------------------

    def get_player_shots(self, player_id: str | int) -> pd.DataFrame:
        """
        Devuelve todos los remates registrados de un jugador en Understat.
        Incluye todas las temporadas y competiciones disponibles.

        Args:
            player_id: ID numérico del jugador en understat.com
                       (visible en la URL: understat.com/player/838)
        """
        url = f"{BASE_URL}/player/{player_id}"
        logger.info(f"Obteniendo remates de jugador ID: {player_id}")

        soup = _fetch_page(url, self.session)
        if not soup:
            return pd.DataFrame()

        scripts = soup.find_all("script")
        for script in scripts:
            content = script.string or ""
            if "shotsData" in content:
                data = _extract_json_from_script(content)
                if data:
                    shots = [_normalize_shot(s) for s in data]
                    df = pd.DataFrame(shots)
                    logger.info(f"  → {len(df)} remates encontrados")
                    return df

        logger.warning(f"No se encontraron shotsData para player_id={player_id}")
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 5. Todos los remates de una temporada (liga completa)
    # ------------------------------------------------------------------

    def get_season_shots(
        self,
        league: str = "La_liga",
        season: int = 2023,
        delay_between_matches: float = REQUEST_DELAY,
    ) -> pd.DataFrame:
        """
        Descarga los remates de TODOS los partidos de una temporada.
        Itera sobre cada match_id → llama a get_match_shots().

        ⚠️  Puede tardar varios minutos dependiendo del número de partidos.
            LaLiga tiene ~380 partidos por temporada.

        Args:
            league: nombre Understat de la liga
            season: año de inicio (2023 → temporada 2023/24)
            delay_between_matches: segundos entre peticiones (respetar servidor)
        """
        matches_df = self.get_league_matches(league, season)
        if matches_df.empty:
            return pd.DataFrame()

        match_ids = matches_df["id"].tolist()
        logger.info(f"Descargando remates de {len(match_ids)} partidos...")

        all_shots = []
        for i, match_id in enumerate(match_ids, 1):
            logger.info(f"  Partido {i}/{len(match_ids)} (ID: {match_id})")
            shots_df = self.get_match_shots(match_id)
            if not shots_df.empty:
                shots_df["season"] = season
                shots_df["league"] = league
                all_shots.append(shots_df)
            time.sleep(delay_between_matches)

        if not all_shots:
            return pd.DataFrame()

        result = pd.concat(all_shots, ignore_index=True)
        logger.info(f"Total remates temporada {season}/{season+1}: {len(result)}")
        return result

    # ------------------------------------------------------------------
    # 6. Pipeline completo → CSV
    # ------------------------------------------------------------------

    def build_dataset(
        self,
        league: str = "La_liga",
        seasons: range | list = range(2019, 2024),
        output_path: str = "data/laliga_shots.csv",
        resume: bool = True,
    ) -> pd.DataFrame:
        """
        Descarga remates de múltiples temporadas y guarda en CSV.

        Args:
            league:      liga Understat
            seasons:     iterable de años de inicio (ej. range(2019, 2024))
            output_path: ruta del CSV de salida
            resume:      si True, salta temporadas ya descargadas en el CSV

        Returns:
            DataFrame combinado de todas las temporadas
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        existing = pd.DataFrame()
        existing_seasons = set()

        if resume and output.exists():
            existing = pd.read_csv(output)
            if "season" in existing.columns:
                existing_seasons = set(existing["season"].unique())
                logger.info(f"Temporadas ya descargadas: {sorted(existing_seasons)}")

        new_dfs = []
        for season in seasons:
            if season in existing_seasons:
                logger.info(f"Saltando temporada {season} (ya existe)")
                continue
            df = self.get_season_shots(league, season)
            if not df.empty:
                new_dfs.append(df)
                # Guardado incremental por si se corta
                incremental = pd.concat([existing] + new_dfs, ignore_index=True)
                incremental.to_csv(output, index=False)
                logger.info(f"  💾 Guardado incremental → {output}")

        if new_dfs:
            final = pd.concat([existing] + new_dfs, ignore_index=True)
        else:
            final = existing

        final.to_csv(output, index=False)
        logger.info(f"Dataset completo: {len(final)} remates → {output}")
        return final

    # ------------------------------------------------------------------
    # 7. Búsqueda de player_id por nombre
    # ------------------------------------------------------------------

    def find_player_id(
        self,
        player_name: str,
        league: str = "La_liga",
        season: int = 2023,
    ) -> Optional[str]:
        """
        Busca el player_id de Understat dado un nombre de jugador.
        Útil si no tienes el ID y quieres buscarlo por nombre.

        Args:
            player_name: nombre exacto o aproximado (case-insensitive)
            league:      liga donde buscar
            season:      temporada donde buscar

        Returns:
            player_id como string, o None si no se encuentra
        """
        players_df = self.get_league_players(league, season)
        if players_df.empty:
            return None

        name_col = "player_name" if "player_name" in players_df.columns else "player"
        mask = players_df[name_col].str.contains(player_name, case=False, na=False)
        matches = players_df[mask]

        if matches.empty:
            logger.warning(f"Jugador '{player_name}' no encontrado en {league} {season}")
            return None

        if len(matches) > 1:
            logger.info(f"Múltiples coincidencias para '{player_name}':")
            print(matches[[name_col, "id", "team", "goals", "shots"]].to_string(index=False))

        player_id = matches.iloc[0]["id"]
        name = matches.iloc[0][name_col]
        logger.info(f"Encontrado: {name} → ID {player_id}")
        return str(player_id)


# ---------------------------------------------------------------------------
# Funciones de análisis rápido post-scraping
# ---------------------------------------------------------------------------

def shots_per_game(shots_df: pd.DataFrame, min_games: int = 5) -> pd.DataFrame:
    """
    Calcula métricas de remates por partido para cada jugador.

    Útil para construir las features del modelo predictivo.
    """
    if shots_df.empty:
        return pd.DataFrame()

    agg = (
        shots_df
        .groupby(["player_id", "player_name"])
        .agg(
            total_shots=("shot_id", "count"),
            total_xg=("xg", "sum"),
            xg_per_shot=("xg", "mean"),
            shots_on_target=("result", lambda x: (x == "SavedShot").sum() + (x == "Goal").sum()),
            goals=("result", lambda x: (x == "Goal").sum()),
            matches=("match_id", "nunique"),
            open_play_shots=("situation", lambda x: (x == "OpenPlay").sum()),
            right_foot_shots=("shot_type", lambda x: (x == "RightFoot").sum()),
            left_foot_shots=("shot_type", lambda x: (x == "LeftFoot").sum()),
            headed_shots=("shot_type", lambda x: (x == "Head").sum()),
        )
        .reset_index()
    )

    agg = agg[agg["matches"] >= min_games].copy()

    agg["shots_pg"]          = agg["total_shots"] / agg["matches"]
    agg["xg_pg"]             = agg["total_xg"] / agg["matches"]
    agg["shots_on_target_pg"] = agg["shots_on_target"] / agg["matches"]
    agg["conversion_rate"]   = agg["goals"] / agg["total_shots"].replace(0, 1)

    return agg.sort_values("shots_pg", ascending=False)


def rolling_form(
    shots_df: pd.DataFrame,
    player_id: str,
    window: int = 5,
) -> pd.DataFrame:
    """
    Calcula la forma reciente de un jugador en ventana de N partidos.
    Fundamental para la feature 'shots_avg_5g' del modelo.
    """
    player_shots = shots_df[shots_df["player_id"] == player_id].copy()
    if player_shots.empty:
        return pd.DataFrame()

    # Agregar por partido
    per_match = (
        player_shots
        .groupby("match_id")
        .agg(
            date=("date", "first"),
            shots=("shot_id", "count"),
            xg=("xg", "sum"),
            shots_on_target=("result", lambda x: ((x == "SavedShot") | (x == "Goal")).sum()),
            goals=("result", lambda x: (x == "Goal").sum()),
            is_home=("is_home", "first"),
        )
        .reset_index()
        .sort_values("date")
    )

    # Rolling
    per_match[f"shots_avg_{window}g"]      = per_match["shots"].rolling(window, min_periods=1).mean()
    per_match[f"xg_avg_{window}g"]         = per_match["xg"].rolling(window, min_periods=1).mean()
    per_match[f"sot_avg_{window}g"]        = per_match["shots_on_target"].rolling(window, min_periods=1).mean()

    return per_match


# ---------------------------------------------------------------------------
# Ejemplo de uso
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    scraper = UnderstatScraper()

    # --- Ejemplo 1: Obtener jugadores de LaLiga 2023/24 ---
    print("\n=== Jugadores LaLiga 2023/24 ===")
    players = scraper.get_league_players("La_liga", 2023)
    if not players.empty:
        top_shooters = players.nlargest(10, "shots")[
            ["player_name", "team", "shots", "goals", "xG"]
        ]
        print(top_shooters.to_string(index=False))

    # --- Ejemplo 2: Buscar ID de un jugador ---
    print("\n=== Buscar jugador ===")
    player_id = scraper.find_player_id("Lewandowski", "La_liga", 2023)

    # --- Ejemplo 3: Remates de un jugador concreto ---
    if player_id:
        print(f"\n=== Remates de jugador ID {player_id} ===")
        shots = scraper.get_player_shots(player_id)
        if not shots.empty:
            print(f"Total remates históricos: {len(shots)}")
            print(shots[["date", "minute", "result", "xg", "shot_type", "situation"]].head(10))

            # Forma reciente (últimos 5 partidos)
            form = rolling_form(shots, player_id, window=5)
            print(f"\nÚltimos 5 partidos:")
            print(form.tail(5)[["date", "shots", "xg", "shots_avg_5g", "xg_avg_5g"]].to_string(index=False))

    # --- Ejemplo 4: Pipeline completo (descomentar para ejecutar) ---
    # df = scraper.build_dataset(
    #     league="La_liga",
    #     seasons=range(2019, 2024),
    #     output_path="data/laliga_shots.csv",
    #     resume=True,
    # )
    # print(f"\nDataset total: {len(df)} remates")
    # print(shots_per_game(df, min_games=10).head(20))