-- =============================================================================
-- Schema PostgreSQL — Bot de Remates por Jugador
-- Primera y Segunda División Española
-- =============================================================================
--
-- FUENTES DE DATOS:
--   Primera División  → Understat (xG por remate, posición, situación)
--   Segunda División  → API-Football (stats agregadas por partido)
--
-- TABLAS:
--   leagues           → catálogo de competiciones
--   teams             → equipos con identidad entre fuentes
--   players           → jugadores con IDs de cada fuente
--   seasons           → temporadas por liga
--   matches           → partidos
--   player_match_stats → stats agregadas por jugador por partido
--   shots             → remates individuales (Understat, solo Primera)
--   odds              → cuotas históricas de mercados de remates
--   bets              → registro de apuestas realizadas / backtesting
--   model_predictions → predicciones del modelo antes de cada partido
--
-- CONVENCIONES:
--   - PKs: BIGSERIAL para tablas grandes, SMALLSERIAL para catálogos
--   - Timestamps: TIMESTAMPTZ (siempre con zona horaria)
--   - Decimales de cuotas y probabilidades: NUMERIC(6,4)
--   - IDs externos: TEXT (pueden ser strings en algunas APIs)
-- =============================================================================


-- ---------------------------------------------------------------------------
-- Extensiones
-- ---------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS "pgcrypto";   -- gen_random_uuid() si se necesita


-- ---------------------------------------------------------------------------
-- 1. LEAGUES — catálogo de competiciones
-- ---------------------------------------------------------------------------
CREATE TABLE leagues (
    id              SMALLSERIAL PRIMARY KEY,
    name            VARCHAR(60)  NOT NULL,                -- "La Liga", "Segunda División"
    understat_key   VARCHAR(30)  UNIQUE,                  -- "La_liga" (NULL para Segunda)
    api_football_id INTEGER      UNIQUE,                  -- 140 = LaLiga, 141 = Segunda
    country         VARCHAR(30)  NOT NULL DEFAULT 'Spain',
    tier            SMALLINT     NOT NULL                 -- 1 = Primera, 2 = Segunda
                    CHECK (tier BETWEEN 1 AND 5),
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

INSERT INTO leagues (name, understat_key, api_football_id, tier) VALUES
    ('La Liga',          'La_liga', 140, 1),
    ('Segunda División', NULL,      141, 2);


-- ---------------------------------------------------------------------------
-- 2. SEASONS — temporadas por liga
-- ---------------------------------------------------------------------------
CREATE TABLE seasons (
    id              SMALLSERIAL  PRIMARY KEY,
    league_id       SMALLINT     NOT NULL REFERENCES leagues(id),
    year_start      SMALLINT     NOT NULL,               -- 2023 → temporada 2023/24
    label           VARCHAR(10)  NOT NULL,               -- "2023/24"
    start_date      DATE,
    end_date        DATE,
    is_complete     BOOLEAN      NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    UNIQUE (league_id, year_start)
);


-- ---------------------------------------------------------------------------
-- 3. TEAMS — equipos
-- ---------------------------------------------------------------------------
CREATE TABLE teams (
    id                  SERIAL       PRIMARY KEY,
    name                VARCHAR(80)  NOT NULL,           -- nombre canónico del proyecto
    understat_name      VARCHAR(80)  UNIQUE,             -- nombre tal como aparece en Understat
    api_football_id     INTEGER      UNIQUE,             -- ID en API-Football
    short_name          VARCHAR(10),                     -- "FCB", "RMA"
    league_id           SMALLINT     REFERENCES leagues(id),  -- liga principal actual
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_teams_understat_name ON teams(understat_name);
CREATE INDEX idx_teams_api_football_id ON teams(api_football_id);


-- ---------------------------------------------------------------------------
-- 4. PLAYERS — jugadores
-- ---------------------------------------------------------------------------
CREATE TABLE players (
    id                  SERIAL       PRIMARY KEY,
    name                VARCHAR(100) NOT NULL,
    understat_id        VARCHAR(20)  UNIQUE,             -- ID en understat.com
    api_football_id     INTEGER      UNIQUE,             -- ID en API-Football
    nationality         VARCHAR(50),
    position            VARCHAR(20)                      -- FW, MF, DF, GK
                        CHECK (position IN ('FW', 'MF', 'DF', 'GK', NULL)),
    preferred_foot      VARCHAR(10)
                        CHECK (preferred_foot IN ('Right', 'Left', 'Both', NULL)),
    birth_date          DATE,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_players_understat_id   ON players(understat_id);
CREATE INDEX idx_players_api_football_id ON players(api_football_id);
CREATE INDEX idx_players_name           ON players(name);


-- ---------------------------------------------------------------------------
-- 5. PLAYER_TEAM_HISTORY — historial de equipos por jugador y temporada
-- ---------------------------------------------------------------------------
CREATE TABLE player_team_history (
    id          SERIAL      PRIMARY KEY,
    player_id   INTEGER     NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    team_id     INTEGER     NOT NULL REFERENCES teams(id),
    season_id   SMALLINT    NOT NULL REFERENCES seasons(id),
    is_loan     BOOLEAN     NOT NULL DEFAULT FALSE,
    UNIQUE (player_id, team_id, season_id)
);


-- ---------------------------------------------------------------------------
-- 6. MATCHES — partidos
-- ---------------------------------------------------------------------------
CREATE TABLE matches (
    id                  BIGSERIAL    PRIMARY KEY,
    season_id           SMALLINT     NOT NULL REFERENCES seasons(id),
    understat_id        VARCHAR(20)  UNIQUE,             -- ID en Understat
    api_football_id     INTEGER      UNIQUE,             -- ID en API-Football
    home_team_id        INTEGER      NOT NULL REFERENCES teams(id),
    away_team_id        INTEGER      NOT NULL REFERENCES teams(id),
    match_date          TIMESTAMPTZ  NOT NULL,
    matchweek           SMALLINT,
    home_goals          SMALLINT,
    away_goals          SMALLINT,
    home_xg             NUMERIC(5,3),                   -- xG total equipo local (Understat)
    away_xg             NUMERIC(5,3),                   -- xG total equipo visitante (Understat)
    status              VARCHAR(20)  NOT NULL DEFAULT 'scheduled'
                        CHECK (status IN ('scheduled', 'live', 'finished', 'postponed', 'cancelled')),
    source              VARCHAR(20)  NOT NULL DEFAULT 'understat'
                        CHECK (source IN ('understat', 'api_football')),
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_matches_season_id   ON matches(season_id);
CREATE INDEX idx_matches_match_date  ON matches(match_date);
CREATE INDEX idx_matches_home_team   ON matches(home_team_id);
CREATE INDEX idx_matches_away_team   ON matches(away_team_id);
CREATE INDEX idx_matches_status      ON matches(status);


-- ---------------------------------------------------------------------------
-- 7. SHOTS — remates individuales (Understat, solo Primera División)
--
--    Una fila = un remate. Granularidad máxima disponible.
--    Esta es la tabla central del proyecto.
-- ---------------------------------------------------------------------------
CREATE TABLE shots (
    id              BIGSERIAL   PRIMARY KEY,
    understat_id    VARCHAR(20) UNIQUE NOT NULL,         -- ID original de Understat
    match_id        BIGINT      NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    player_id       INTEGER     NOT NULL REFERENCES players(id),
    season_id       SMALLINT    NOT NULL REFERENCES seasons(id),

    -- Temporalidad
    minute          SMALLINT    NOT NULL CHECK (minute BETWEEN 0 AND 130),
    is_home         BOOLEAN     NOT NULL,

    -- Calidad y resultado
    xg              NUMERIC(6,5) NOT NULL CHECK (xg BETWEEN 0 AND 1),
    result          VARCHAR(20)  NOT NULL
                    CHECK (result IN ('Goal', 'SavedShot', 'MissedShot', 'BlockedShot', 'OwnGoal')),
    shot_type       VARCHAR(15)  NOT NULL
                    CHECK (shot_type IN ('RightFoot', 'LeftFoot', 'Head', 'OtherBodyPart')),

    -- Contexto táctico
    situation       VARCHAR(25)  NOT NULL
                    CHECK (situation IN ('OpenPlay', 'FromCorner', 'DirectFreekick', 'Penalty', 'SetPiece')),
    last_action     VARCHAR(30),                         -- Pass, Cross, Rebound, None…

    -- Posición en el campo (coordenadas normalizadas 0-1)
    -- X: profundidad (0 = portería propia, 1 = portería rival)
    -- Y: lateral    (0 = banda izquierda, 1 = banda derecha)
    pos_x           NUMERIC(5,4) CHECK (pos_x BETWEEN 0 AND 1),
    pos_y           NUMERIC(5,4) CHECK (pos_y BETWEEN 0 AND 1),

    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_shots_match_id   ON shots(match_id);
CREATE INDEX idx_shots_player_id  ON shots(player_id);
CREATE INDEX idx_shots_season_id  ON shots(season_id);
CREATE INDEX idx_shots_result     ON shots(result);
CREATE INDEX idx_shots_situation  ON shots(situation);
-- Índice compuesto para queries frecuentes: stats de jugador por temporada
CREATE INDEX idx_shots_player_season ON shots(player_id, season_id);


-- ---------------------------------------------------------------------------
-- 8. PLAYER_MATCH_STATS — stats agregadas por jugador por partido
--
--    Consolida ambas fuentes:
--      - Understat (Primera): calculado desde la tabla shots
--      - API-Football (Segunda): importado directamente de la API
--
--    Esta tabla es la base del feature engineering del modelo.
-- ---------------------------------------------------------------------------
CREATE TABLE player_match_stats (
    id                  BIGSERIAL   PRIMARY KEY,
    match_id            BIGINT      NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    player_id           INTEGER     NOT NULL REFERENCES players(id),
    team_id             INTEGER     NOT NULL REFERENCES teams(id),
    season_id           SMALLINT    NOT NULL REFERENCES seasons(id),
    source              VARCHAR(20) NOT NULL
                        CHECK (source IN ('understat', 'api_football')),

    -- Participación
    is_home             BOOLEAN     NOT NULL,
    minutes_played      SMALLINT    CHECK (minutes_played BETWEEN 0 AND 130),
    started             BOOLEAN,

    -- Remates (columnas centrales del proyecto)
    shots_total         SMALLINT    NOT NULL DEFAULT 0,
    shots_on_target     SMALLINT    NOT NULL DEFAULT 0,
    shots_off_target    SMALLINT    NOT NULL DEFAULT 0,
    shots_blocked       SMALLINT    NOT NULL DEFAULT 0,
    shots_inside_box    SMALLINT,                        -- solo API-Football
    shots_outside_box   SMALLINT,                        -- solo API-Football

    -- xG (solo Understat / Primera)
    xg_total            NUMERIC(6,4),
    xg_per_shot         NUMERIC(6,5),
    goals               SMALLINT    NOT NULL DEFAULT 0,

    -- Contexto (solo si viene de Understat, calculado desde shots)
    open_play_shots     SMALLINT,
    penalty_shots       SMALLINT,
    corner_shots        SMALLINT,
    freekick_shots      SMALLINT,
    headed_shots        SMALLINT,
    right_foot_shots    SMALLINT,
    left_foot_shots     SMALLINT,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (match_id, player_id)
);

CREATE INDEX idx_pms_player_id  ON player_match_stats(player_id);
CREATE INDEX idx_pms_match_id   ON player_match_stats(match_id);
CREATE INDEX idx_pms_season_id  ON player_match_stats(season_id);
CREATE INDEX idx_pms_team_id    ON player_match_stats(team_id);
CREATE INDEX idx_pms_player_season ON player_match_stats(player_id, season_id);


-- ---------------------------------------------------------------------------
-- 9. ODDS — cuotas históricas de mercados de remates
--
--    Una fila = una línea de mercado de una casa de apuestas para un partido.
--    Ej: "Lewandowski más de 2.5 remates" a cuota 1.85 en Bet365
-- ---------------------------------------------------------------------------
CREATE TABLE odds (
    id              BIGSERIAL    PRIMARY KEY,
    match_id        BIGINT       NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    player_id       INTEGER      REFERENCES players(id),  -- NULL si es mercado de equipo

    -- Definición del mercado
    market_type     VARCHAR(40)  NOT NULL,
                    -- 'player_shots_over_under'
                    -- 'player_shots_on_target_over_under'
                    -- 'team_shots_over_under'
    line            NUMERIC(4,1) NOT NULL,               -- ej. 2.5, 3.5
    side            VARCHAR(5)   NOT NULL CHECK (side IN ('over', 'under')),

    -- Cuota
    bookmaker       VARCHAR(40)  NOT NULL,               -- "Bet365", "Pinnacle"
    odds_decimal    NUMERIC(6,3) NOT NULL CHECK (odds_decimal > 1),
    prob_implied    NUMERIC(6,4)                         -- 1 / odds_decimal
                    GENERATED ALWAYS AS (ROUND(1.0 / odds_decimal, 4)) STORED,

    -- Timing
    recorded_at     TIMESTAMPTZ  NOT NULL,               -- cuándo se registró la cuota
    is_closing      BOOLEAN      NOT NULL DEFAULT FALSE, -- TRUE = cuota de cierre
    source          VARCHAR(30),                         -- "oddsportal", "manual"

    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_odds_match_id   ON odds(match_id);
CREATE INDEX idx_odds_player_id  ON odds(player_id);
CREATE INDEX idx_odds_market     ON odds(market_type, line, side);
CREATE INDEX idx_odds_closing    ON odds(is_closing) WHERE is_closing = TRUE;


-- ---------------------------------------------------------------------------
-- 10. MODEL_PREDICTIONS — salida del modelo antes de cada partido
--
--     Una fila = una predicción para un mercado concreto.
--     Se guarda ANTES del partido para poder hacer backtesting limpio.
-- ---------------------------------------------------------------------------
CREATE TABLE model_predictions (
    id                  BIGSERIAL    PRIMARY KEY,
    match_id            BIGINT       NOT NULL REFERENCES matches(id),
    player_id           INTEGER      NOT NULL REFERENCES players(id),

    -- Mercado predicho
    market_type         VARCHAR(40)  NOT NULL,
    line                NUMERIC(4,1) NOT NULL,
    side                VARCHAR(5)   NOT NULL CHECK (side IN ('over', 'under')),

    -- Output del modelo
    prob_model          NUMERIC(6,4) NOT NULL CHECK (prob_model BETWEEN 0 AND 1),
    mu_predicted        NUMERIC(6,3),                    -- media predicha de remates
    alpha_dispersion    NUMERIC(8,6),                    -- parámetro dispersión Binomial Negativa
    model_version       VARCHAR(20)  NOT NULL,           -- "nb_v1", "xgb_v2"

    -- Value detection
    best_odds           NUMERIC(6,3),                    -- mejor cuota encontrada
    best_bookmaker      VARCHAR(40),
    prob_implied        NUMERIC(6,4),
    edge                NUMERIC(6,4),                    -- prob_model - prob_implied
    kelly_fraction      NUMERIC(6,4),                    -- fracción Kelly recomendada
    has_value           BOOLEAN,                         -- edge > umbral configurado

    -- Features usadas (snapshot para reproducibilidad)
    features_snapshot   JSONB,                           -- {"shots_avg_5g": 2.3, ...}

    predicted_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    UNIQUE (match_id, player_id, market_type, line, side, model_version)
);

CREATE INDEX idx_pred_match_id   ON model_predictions(match_id);
CREATE INDEX idx_pred_player_id  ON model_predictions(player_id);
CREATE INDEX idx_pred_has_value  ON model_predictions(has_value) WHERE has_value = TRUE;
CREATE INDEX idx_pred_model_ver  ON model_predictions(model_version);


-- ---------------------------------------------------------------------------
-- 11. BETS — registro de apuestas (real o backtesting)
--
--     Una fila = una apuesta colocada.
--     Vinculada a una predicción del modelo para trazabilidad completa.
-- ---------------------------------------------------------------------------
CREATE TABLE bets (
    id                  BIGSERIAL    PRIMARY KEY,
    prediction_id       BIGINT       REFERENCES model_predictions(id),
    match_id            BIGINT       NOT NULL REFERENCES matches(id),
    player_id           INTEGER      NOT NULL REFERENCES players(id),

    -- Detalle de la apuesta
    market_type         VARCHAR(40)  NOT NULL,
    line                NUMERIC(4,1) NOT NULL,
    side                VARCHAR(5)   NOT NULL,
    bookmaker           VARCHAR(40)  NOT NULL,
    odds_decimal        NUMERIC(6,3) NOT NULL,

    -- Bankroll
    stake               NUMERIC(10,2) NOT NULL CHECK (stake > 0),
    is_simulation       BOOLEAN       NOT NULL DEFAULT TRUE,  -- FALSE = apuesta real

    -- Resultado (se rellena después del partido)
    actual_shots        SMALLINT,                        -- remates reales del jugador
    outcome             VARCHAR(10)                      -- 'win', 'loss', 'void', 'pending'
                        CHECK (outcome IN ('win', 'loss', 'void', 'pending', NULL)),
    profit_loss         NUMERIC(10,2),                   -- stake*(odds-1) si win, -stake si loss

    placed_at           TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    settled_at          TIMESTAMPTZ
);

CREATE INDEX idx_bets_match_id   ON bets(match_id);
CREATE INDEX idx_bets_player_id  ON bets(player_id);
CREATE INDEX idx_bets_outcome    ON bets(outcome);
CREATE INDEX idx_bets_simulation ON bets(is_simulation);


-- =============================================================================
-- VISTAS ANALÍTICAS
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Vista: forma reciente de cada jugador (últimos 5 partidos)
-- Usada directamente como feature en el modelo
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_player_rolling_form AS
WITH ranked AS (
    SELECT
        pms.player_id,
        pms.match_id,
        m.match_date,
        pms.shots_total,
        pms.shots_on_target,
        pms.xg_total,
        pms.goals,
        pms.minutes_played,
        pms.is_home,
        ROW_NUMBER() OVER (
            PARTITION BY pms.player_id
            ORDER BY m.match_date DESC
        ) AS rn
    FROM player_match_stats pms
    JOIN matches m ON m.id = pms.match_id
    WHERE m.status = 'finished'
      AND pms.minutes_played >= 15                        -- excluir apariciones residuales
)
SELECT
    player_id,
    -- Últimos 5 partidos
    ROUND(AVG(shots_total)      FILTER (WHERE rn <= 5), 3)  AS shots_avg_5g,
    ROUND(AVG(shots_on_target)  FILTER (WHERE rn <= 5), 3)  AS sot_avg_5g,
    ROUND(AVG(xg_total)         FILTER (WHERE rn <= 5), 4)  AS xg_avg_5g,
    ROUND(AVG(minutes_played)   FILTER (WHERE rn <= 5), 1)  AS minutes_avg_5g,
    -- Últimos 10 partidos (estabilidad)
    ROUND(AVG(shots_total)      FILTER (WHERE rn <= 10), 3) AS shots_avg_10g,
    ROUND(AVG(xg_total)         FILTER (WHERE rn <= 10), 4) AS xg_avg_10g,
    -- Conteos
    COUNT(*) FILTER (WHERE rn <= 5)                         AS games_last_5,
    COUNT(*)                                                AS total_games
FROM ranked
GROUP BY player_id;


-- ---------------------------------------------------------------------------
-- Vista: perfil defensivo de cada equipo (remates concedidos por partido)
-- Usada como feature del modelo: "rival_shots_allowed"
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_team_defensive_profile AS
WITH team_matches AS (
    SELECT
        m.id              AS match_id,
        m.season_id,
        m.match_date,
        m.home_team_id    AS team_id,
        m.away_team_id    AS rival_id,
        -- remates recibidos = remates del rival
        SUM(pms.shots_total) AS shots_conceded,
        SUM(pms.xg_total)    AS xg_conceded
    FROM matches m
    JOIN player_match_stats pms
        ON pms.match_id = m.id AND pms.team_id = m.away_team_id
    WHERE m.status = 'finished'
    GROUP BY m.id, m.season_id, m.match_date, m.home_team_id, m.away_team_id

    UNION ALL

    SELECT
        m.id, m.season_id, m.match_date,
        m.away_team_id,
        m.home_team_id,
        SUM(pms.shots_total),
        SUM(pms.xg_total)
    FROM matches m
    JOIN player_match_stats pms
        ON pms.match_id = m.id AND pms.team_id = m.home_team_id
    WHERE m.status = 'finished'
    GROUP BY m.id, m.season_id, m.match_date, m.away_team_id, m.home_team_id
)
SELECT
    team_id,
    ROUND(AVG(shots_conceded), 3)  AS shots_conceded_pg,
    ROUND(AVG(xg_conceded),    4)  AS xg_conceded_pg,
    COUNT(*)                        AS matches_played
FROM team_matches
GROUP BY team_id;


-- ---------------------------------------------------------------------------
-- Vista: ROI del backtesting
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_backtest_roi AS
SELECT
    b.is_simulation,
    mp.model_version,
    COUNT(*)                                              AS total_bets,
    COUNT(*) FILTER (WHERE b.outcome = 'win')             AS wins,
    COUNT(*) FILTER (WHERE b.outcome = 'loss')            AS losses,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE b.outcome = 'win') / NULLIF(COUNT(*), 0), 2
    )                                                     AS hit_rate_pct,
    SUM(b.stake)                                          AS total_staked,
    SUM(b.profit_loss)                                    AS total_profit,
    ROUND(
        100.0 * SUM(b.profit_loss) / NULLIF(SUM(b.stake), 0), 2
    )                                                     AS roi_pct,
    ROUND(AVG(b.odds_decimal), 3)                         AS avg_odds,
    ROUND(AVG(mp.edge), 4)                                AS avg_edge
FROM bets b
LEFT JOIN model_predictions mp ON mp.id = b.prediction_id
WHERE b.outcome IN ('win', 'loss')
GROUP BY b.is_simulation, mp.model_version;


-- ---------------------------------------------------------------------------
-- Vista: próximas predicciones con value
-- Panel principal del dashboard
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_upcoming_value_bets AS
SELECT
    mp.id                                               AS prediction_id,
    m.match_date,
    ht.name                                             AS home_team,
    at.name                                             AS away_team,
    p.name                                              AS player_name,
    mp.market_type,
    mp.line,
    mp.side,
    mp.prob_model,
    mp.prob_implied,
    mp.edge,
    mp.best_odds,
    mp.best_bookmaker,
    mp.kelly_fraction,
    mp.model_version,
    l.name                                              AS league
FROM model_predictions mp
JOIN matches m  ON m.id  = mp.match_id
JOIN teams   ht ON ht.id = m.home_team_id
JOIN teams   at ON at.id = m.away_team_id
JOIN players p  ON p.id  = mp.player_id
JOIN seasons s  ON s.id  = m.season_id
JOIN leagues l  ON l.id  = s.league_id
WHERE mp.has_value = TRUE
  AND m.status = 'scheduled'
  AND m.match_date > NOW()
ORDER BY m.match_date, mp.edge DESC;


-- =============================================================================
-- TRIGGER: updated_at automático
-- =============================================================================
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_players_updated_at
    BEFORE UPDATE ON players
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TRIGGER trg_matches_updated_at
    BEFORE UPDATE ON matches
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();


-- =============================================================================
-- FUNCIÓN: poblar player_match_stats desde shots (para Primera División)
--
-- Llama a esta función después de insertar datos en la tabla shots.
-- Calcula todas las stats agregadas automáticamente.
-- =============================================================================
CREATE OR REPLACE FUNCTION aggregate_shots_to_stats(p_match_id BIGINT)
RETURNS VOID AS $$
BEGIN
    INSERT INTO player_match_stats (
        match_id, player_id, team_id, season_id, source,
        is_home, shots_total, shots_on_target, shots_off_target,
        shots_blocked, xg_total, xg_per_shot, goals,
        open_play_shots, penalty_shots, corner_shots, freekick_shots,
        headed_shots, right_foot_shots, left_foot_shots
    )
    SELECT
        s.match_id,
        s.player_id,
        CASE WHEN s.is_home THEN m.home_team_id ELSE m.away_team_id END AS team_id,
        s.season_id,
        'understat'                                             AS source,
        s.is_home,
        COUNT(*)                                                AS shots_total,
        COUNT(*) FILTER (WHERE s.result IN ('SavedShot','Goal')) AS shots_on_target,
        COUNT(*) FILTER (WHERE s.result = 'MissedShot')         AS shots_off_target,
        COUNT(*) FILTER (WHERE s.result = 'BlockedShot')        AS shots_blocked,
        ROUND(SUM(s.xg)::NUMERIC, 4)                           AS xg_total,
        ROUND(AVG(s.xg)::NUMERIC, 5)                           AS xg_per_shot,
        COUNT(*) FILTER (WHERE s.result = 'Goal')              AS goals,
        COUNT(*) FILTER (WHERE s.situation = 'OpenPlay')       AS open_play_shots,
        COUNT(*) FILTER (WHERE s.situation = 'Penalty')        AS penalty_shots,
        COUNT(*) FILTER (WHERE s.situation = 'FromCorner')     AS corner_shots,
        COUNT(*) FILTER (WHERE s.situation = 'DirectFreekick') AS freekick_shots,
        COUNT(*) FILTER (WHERE s.shot_type = 'Head')           AS headed_shots,
        COUNT(*) FILTER (WHERE s.shot_type = 'RightFoot')      AS right_foot_shots,
        COUNT(*) FILTER (WHERE s.shot_type = 'LeftFoot')       AS left_foot_shots
    FROM shots s
    JOIN matches m ON m.id = s.match_id
    WHERE s.match_id = p_match_id
    GROUP BY s.match_id, s.player_id, s.is_home, s.season_id, m.home_team_id, m.away_team_id
    ON CONFLICT (match_id, player_id) DO UPDATE SET
        shots_total         = EXCLUDED.shots_total,
        shots_on_target     = EXCLUDED.shots_on_target,
        shots_off_target    = EXCLUDED.shots_off_target,
        shots_blocked       = EXCLUDED.shots_blocked,
        xg_total            = EXCLUDED.xg_total,
        xg_per_shot         = EXCLUDED.xg_per_shot,
        goals               = EXCLUDED.goals,
        open_play_shots     = EXCLUDED.open_play_shots,
        penalty_shots       = EXCLUDED.penalty_shots,
        corner_shots        = EXCLUDED.corner_shots,
        freekick_shots      = EXCLUDED.freekick_shots,
        headed_shots        = EXCLUDED.headed_shots,
        right_foot_shots    = EXCLUDED.right_foot_shots,
        left_foot_shots     = EXCLUDED.left_foot_shots;
END;
$$ LANGUAGE plpgsql;


-- =============================================================================
-- COMENTARIOS DE TABLAS
-- =============================================================================
COMMENT ON TABLE shots               IS 'Remates individuales de Understat (solo Primera División). Granularidad máxima con xG, posición y situación táctica.';
COMMENT ON TABLE player_match_stats  IS 'Stats agregadas de remates por jugador por partido. Consolida Understat (Primera) y API-Football (Segunda). Base del feature engineering.';
COMMENT ON TABLE odds                IS 'Cuotas históricas de mercados de remates. Necesaria para calcular el edge del modelo.';
COMMENT ON TABLE model_predictions   IS 'Predicciones del modelo guardadas ANTES del partido. Esencial para backtesting limpio y evitar look-ahead bias.';
COMMENT ON TABLE bets                IS 'Registro de apuestas reales y simuladas. Permite calcular ROI histórico por modelo y mercado.';
COMMENT ON COLUMN shots.pos_x        IS 'Profundidad normalizada: 0 = portería propia, 1 = portería rival.';
COMMENT ON COLUMN shots.pos_y        IS 'Lateral normalizado: 0 = banda izquierda, 1 = banda derecha.';
COMMENT ON COLUMN model_predictions.features_snapshot IS 'JSON con los valores exactos de las features usadas. Permite reproducir la predicción y auditar el modelo.';
