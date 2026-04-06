"""
config.py — Configuración centralizada
=======================================

Todas las constantes y parámetros del proyecto en un único lugar.
Los valores sensibles (API keys, contraseñas) se leen siempre desde
variables de entorno — nunca se hardcodean aquí.

Uso:
    from config import cfg
    print(cfg.DATABASE_URL)
    print(cfg.MODEL.lines)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Rutas base del proyecto
# ---------------------------------------------------------------------------

ROOT_DIR   = Path(__file__).parent
DATA_DIR   = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR   = ROOT_DIR / "logs"

for _d in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Sub-configuraciones
# ---------------------------------------------------------------------------

@dataclass
class DBConfig:
    url:      str = field(default_factory=lambda: os.environ.get(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/shots_bot"
    ))
    pool_min: int = 1
    pool_max: int = 5


@dataclass
class APIConfig:
    football_key:       str = field(default_factory=lambda: os.environ.get("API_FOOTBALL_KEY", ""))
    football_base_url:  str = "https://v3.football.api-sports.io"
    football_league_primera:  int = 140
    football_league_segunda:  int = 141
    request_delay_s:    float = 6.5    # Free plan: 10 req/min


@dataclass
class ModelConfig:
    path:            Path  = MODELS_DIR / "shot_model_v1.pkl"
    version:         str   = "nb_xgb_v1"
    lines:           list  = field(default_factory=lambda: [0.5, 1.5, 2.5, 3.5])
    n_estimators:    int   = 400
    max_depth:       int   = 4
    learning_rate:   float = 0.05
    min_child_weight: int  = 10
    retrain_min_mae_improvement: float = 0.01   # 1% de mejora para reemplazar


@dataclass
class ValueConfig:
    min_edge:            float = 0.04    # 4% mínimo
    min_prob_model:      float = 0.35
    max_prob_model:      float = 0.90
    min_odds:            float = 1.30
    max_odds:            float = 8.00
    kelly_divisor:       float = 4.0    # Kelly conservador
    max_kelly_fraction:  float = 0.05   # máx 5% del bankroll por bet


@dataclass
class BankrollConfig:
    initial:     float = float(os.environ.get("BANKROLL", "1000"))
    currency:    str   = "EUR"
    is_real:     bool  = False    # True para apuestas reales


@dataclass
class NotifierConfig:
    telegram_token:   str = field(default_factory=lambda: os.environ.get("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = field(default_factory=lambda: os.environ.get("TELEGRAM_CHAT_ID", ""))
    smtp_host:        str = field(default_factory=lambda: os.environ.get("SMTP_HOST", "smtp.gmail.com"))
    smtp_port:        int = 587
    smtp_user:        str = field(default_factory=lambda: os.environ.get("SMTP_USER", ""))
    smtp_password:    str = field(default_factory=lambda: os.environ.get("SMTP_PASSWORD", ""))
    email_to:         str = field(default_factory=lambda: os.environ.get("NOTIFY_EMAIL_TO", ""))


@dataclass
class SchedulerConfig:
    timezone:              str = "Europe/Madrid"
    refresh_hour:          int = 6      # 06:00 — actualización diaria
    predictions_hour:      int = 10     # 10:00 — predicciones pre-partido
    retrain_day_of_week:   str = "mon"  # lunes
    retrain_hour:          int = 3      # 03:00
    prediction_days_ahead: int = 3      # partidos a predecir


@dataclass
class DataConfig:
    understat_league:     str  = "La_liga"
    primera_league_id_db: int  = 1
    segunda_league_id_db: int  = 2
    seasons_history:      list = field(default_factory=lambda: list(range(2019, 2026)))
    min_minutes_played:   int  = 15     # excluir jugadores con apariciones residuales
    min_games_for_model:  int  = 5      # mínimo de partidos para incluir en training
    data_dir:             Path = DATA_DIR
    laliga_csv:           Path = DATA_DIR / "laliga_shots.csv"
    segunda_csv:          Path = DATA_DIR / "segunda_player_stats.csv"


# ---------------------------------------------------------------------------
# Configuración global
# ---------------------------------------------------------------------------

@dataclass
class Config:
    db:        DBConfig        = field(default_factory=DBConfig)
    api:       APIConfig       = field(default_factory=APIConfig)
    model:     ModelConfig     = field(default_factory=ModelConfig)
    value:     ValueConfig     = field(default_factory=ValueConfig)
    bankroll:  BankrollConfig  = field(default_factory=BankrollConfig)
    notifier:  NotifierConfig  = field(default_factory=NotifierConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data:      DataConfig      = field(default_factory=DataConfig)

    def validate(self) -> list[str]:
        """
        Valida que las variables críticas están configuradas.
        Devuelve lista de warnings (vacía si todo OK).
        """
        warnings = []
        if not self.api.football_key:
            warnings.append("API_FOOTBALL_KEY no configurada (Segunda División no funcionará)")
        if "postgres:postgres" in self.db.url:
            warnings.append("DATABASE_URL usa credenciales por defecto (no usar en producción)")
        if not self.notifier.telegram_token and not self.notifier.smtp_user:
            warnings.append("Sin canal de notificación configurado (TELEGRAM_BOT_TOKEN o SMTP_USER)")
        if self.bankroll.is_real and self.bankroll.initial < 100:
            warnings.append("Bankroll real muy bajo (< 100€)")
        return warnings

    def print_status(self):
        """Imprime el estado de la configuración."""
        print("\n── Configuración del proyecto ──────────────────────")
        print(f"  DB:            {self.db.url[:40]}...")
        print(f"  API-Football:  {'✅ configurada' if self.api.football_key else '❌ falta API_FOOTBALL_KEY'}")
        print(f"  Telegram:      {'✅ configurado' if self.notifier.telegram_token else '❌ no configurado'}")
        print(f"  Email:         {'✅ configurado' if self.notifier.smtp_user else '❌ no configurado'}")
        print(f"  Modelo:        {self.model.path}")
        print(f"  Bankroll:      {self.bankroll.initial}€ ({'REAL' if self.bankroll.is_real else 'simulación'})")
        print(f"  Edge mínimo:   {self.value.min_edge:.0%}")
        print(f"  Kelly:         /{self.value.kelly_divisor:.0f} (máx {self.value.max_kelly_fraction:.0%})")

        warnings = self.validate()
        if warnings:
            print("\n  ⚠️  Avisos:")
            for w in warnings:
                print(f"    - {w}")
        else:
            print("\n  ✅ Configuración válida")
        print("─" * 51)


# Instancia global — importar con: from config import cfg
cfg = Config()


if __name__ == "__main__":
    cfg.print_status()