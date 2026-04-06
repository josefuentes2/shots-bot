"""
notifier.py — Notificaciones de value bets
===========================================

Envía alertas cuando se detectan value bets antes de un partido.
Soporta dos canales configurables:
  - Telegram (recomendado: instantáneo, gratuito, fácil de configurar)
  - Email SMTP (Gmail, Outlook, cualquier servidor)

Configuración via variables de entorno:
    TELEGRAM_BOT_TOKEN   token del bot de Telegram
    TELEGRAM_CHAT_ID     ID del chat o canal donde enviar
    SMTP_HOST            servidor SMTP (ej. smtp.gmail.com)
    SMTP_PORT            puerto (587 para TLS)
    SMTP_USER            email del remitente
    SMTP_PASSWORD        contraseña o app password
    NOTIFY_EMAIL_TO      email destinatario

Uso:
    notifier = Notifier()
    notifier.send_value_bets(plan_df)   # enviado por todos los canales activos

Cómo crear un bot de Telegram:
    1. Abre @BotFather en Telegram
    2. /newbot → sigue los pasos → copia el token
    3. Abre el bot y envía /start
    4. Visita: https://api.telegram.org/bot<TOKEN>/getUpdates
       → copia el "id" de "chat" como TELEGRAM_CHAT_ID
"""

import logging
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Formatters de mensaje
# ---------------------------------------------------------------------------

def _format_telegram(plan_df: pd.DataFrame) -> str:
    """
    Formatea las value bets en texto para Telegram.
    Usa MarkdownV2 para negritas y monospace.
    """
    if plan_df.empty:
        return "Sin value bets para esta jornada\\."

    now   = datetime.now().strftime("%d/%m %H:%M")
    lines = [
        f"🎯 *VALUE BETS* — {_esc(now)}",
        "",
    ]

    for _, row in plan_df.iterrows():
        league = "1ª" if row.get("league_tier") == 1 else "2ª"
        lines += [
            f"👤 *{_esc(str(row.get('player_name', '')))}*  \\[{league}\\]",
            f"📊 Over {_esc(str(row['line']))} remates",
            f"📖 {_esc(str(row.get('bookmaker', '')))} @ `{row['odds_decimal']:.2f}`",
            f"📈 Edge: `{row['edge']:+.1%}` \\| Prob: `{row['prob_model']:.1%}`",
            f"💰 Stake: `{row['stake_eur']:.2f}€` \\({row['kelly_fraction']:.2%} bankroll\\)",
            "",
        ]

    total_stake  = plan_df["stake_eur"].sum()
    total_profit = plan_df.get("expected_profit", pd.Series([0])).sum()
    lines += [
        f"─────────────────────",
        f"📦 {len(plan_df)} bets \\| Stake total: `{total_stake:.2f}€`",
        f"💡 Profit esperado: `{total_profit:+.2f}€`",
    ]

    return "\n".join(lines)


def _esc(text: str) -> str:
    """Escapa caracteres especiales de Telegram MarkdownV2."""
    special = r"\_*[]()~`>#+-=|{}.!"
    return "".join(f"\\{c}" if c in special else c for c in text)


def _format_email_html(plan_df: pd.DataFrame) -> tuple[str, str]:
    """
    Devuelve (subject, html_body) para el email.
    """
    now     = datetime.now().strftime("%d/%m/%Y %H:%M")
    subject = f"[ShotsBot] {len(plan_df)} value bets detectadas — {now}"

    if plan_df.empty:
        return subject, "<p>Sin value bets para esta jornada.</p>"

    rows_html = ""
    for _, row in plan_df.iterrows():
        league = "1ª" if row.get("league_tier") == 1 else "2ª"
        rows_html += f"""
        <tr>
          <td>{row.get('player_name', '')}</td>
          <td>{league}</td>
          <td>Over {row['line']}</td>
          <td>{row.get('bookmaker', '')}</td>
          <td style="text-align:right">{row['odds_decimal']:.2f}</td>
          <td style="text-align:right;color:{'green' if row['edge'] > 0 else 'red'}">{row['edge']:+.1%}</td>
          <td style="text-align:right">{row['prob_model']:.1%}</td>
          <td style="text-align:right">{row['stake_eur']:.2f}€</td>
        </tr>"""

    total_stake  = plan_df["stake_eur"].sum()
    total_profit = plan_df.get("expected_profit", pd.Series([0])).sum()

    html = f"""
    <html><body style="font-family:Arial,sans-serif;font-size:14px">
    <h2>🎯 Value Bets — {now}</h2>
    <table border="1" cellpadding="6" cellspacing="0"
           style="border-collapse:collapse;width:100%">
      <thead style="background:#f0f0f0">
        <tr>
          <th>Jugador</th><th>Liga</th><th>Mercado</th>
          <th>Bookmaker</th><th>Cuota</th><th>Edge</th>
          <th>Prob modelo</th><th>Stake</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
    <p style="margin-top:12px">
      <strong>{len(plan_df)} bets</strong> |
      Stake total: <strong>{total_stake:.2f}€</strong> |
      Profit esperado: <strong>{total_profit:+.2f}€</strong>
    </p>
    </body></html>
    """
    return subject, html


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class Notifier:
    """
    Gestor de notificaciones multi-canal para el bot de remates.

    Lee configuración desde variables de entorno.
    Si un canal no está configurado, simplemente lo omite sin error.
    """

    def __init__(self):
        # Telegram
        self.tg_token   = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")

        # Email
        self.smtp_host  = os.environ.get("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port  = int(os.environ.get("SMTP_PORT", "587"))
        self.smtp_user  = os.environ.get("SMTP_USER", "")
        self.smtp_pass  = os.environ.get("SMTP_PASSWORD", "")
        self.email_to   = os.environ.get("NOTIFY_EMAIL_TO", "")

        # Estado
        self._tg_active    = bool(self.tg_token and self.tg_chat_id)
        self._email_active = bool(self.smtp_user and self.smtp_pass and self.email_to)

        if not self._tg_active and not self._email_active:
            logger.warning(
                "Notifier: ningún canal configurado. "
                "Define TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID "
                "o SMTP_USER + SMTP_PASSWORD + NOTIFY_EMAIL_TO."
            )

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def send_value_bets(self, plan_df: pd.DataFrame) -> dict[str, bool]:
        """
        Envía las value bets por todos los canales activos.

        Args:
            plan_df: output de ValueDetector.stake_plan()
                     (incluye stake_eur y expected_profit)

        Returns:
            dict con el resultado de cada canal: {"telegram": True, "email": False}
        """
        results = {}

        if self._tg_active:
            results["telegram"] = self._send_telegram(plan_df)

        if self._email_active:
            results["email"] = self._send_email(plan_df)

        if not results:
            logger.info("Notifier: sin canales activos, mensaje no enviado")

        return results

    def send_text(self, message: str) -> dict[str, bool]:
        """
        Envía un mensaje de texto libre (para alertas del sistema).
        """
        results = {}
        if self._tg_active:
            results["telegram"] = self._send_telegram_raw(message)
        return results

    def send_roi_report(
        self, roi_df: pd.DataFrame, period: str = "semanal"
    ) -> dict[str, bool]:
        """
        Envía un resumen de ROI. Útil para el reporte del lunes.
        """
        if roi_df.empty:
            return self.send_text(f"📊 Reporte {period}: sin datos de apuestas liquidadas.")

        lines = [f"📊 *Reporte {_esc(period)}*", ""]
        for _, row in roi_df.iterrows():
            label = "Simulación" if row.get("is_simulation") else "Real"
            lines += [
                f"*{_esc(str(row.get('model_version', '')))}* \\[{label}\\]",
                f"Bets: `{row.get('total_bets', 0)}` \\| "
                f"Hit rate: `{row.get('hit_rate_pct', 0):.1f}%` \\| "
                f"ROI: `{row.get('roi_pct', 0):+.2f}%`",
                "",
            ]

        return self.send_text("\n".join(lines))

    # ------------------------------------------------------------------
    # Telegram
    # ------------------------------------------------------------------

    def _send_telegram(self, plan_df: pd.DataFrame) -> bool:
        """Envía value bets formateadas a Telegram."""
        message = _format_telegram(plan_df)
        return self._send_telegram_raw(message)

    def _send_telegram_raw(self, message: str) -> bool:
        """Envía un mensaje raw a Telegram."""
        url     = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
        payload = {
            "chat_id":    self.tg_chat_id,
            "text":       message,
            "parse_mode": "MarkdownV2",
            "disable_web_page_preview": True,
        }
        try:
            resp = requests.post(url, json=payload, timeout=10)
            resp.raise_for_status()
            logger.info("Telegram: mensaje enviado correctamente")
            return True
        except requests.RequestException as e:
            logger.error(f"Telegram: error al enviar — {e}")
            # Reintentar sin markdown si el error es de formato
            if "can't parse" in str(e).lower() or "400" in str(e):
                try:
                    payload["text"]       = plan_df.to_string() if not plan_df.empty else message
                    payload["parse_mode"] = ""
                    resp = requests.post(url, json=payload, timeout=10)
                    resp.raise_for_status()
                    logger.info("Telegram: mensaje enviado (sin formato)")
                    return True
                except Exception:
                    pass
            return False

    # ------------------------------------------------------------------
    # Email
    # ------------------------------------------------------------------

    def _send_email(self, plan_df: pd.DataFrame) -> bool:
        """Envía value bets por email HTML."""
        subject, html_body = _format_email_html(plan_df)
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"]    = self.smtp_user
            msg["To"]      = self.email_to
            msg.attach(MIMEText(html_body, "html"))

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                server.ehlo()
                server.starttls()
                server.login(self.smtp_user, self.smtp_pass)
                server.sendmail(self.smtp_user, self.email_to, msg.as_string())

            logger.info(f"Email enviado a {self.email_to}")
            return True
        except Exception as e:
            logger.error(f"Email: error al enviar — {e}")
            return False

    # ------------------------------------------------------------------
    # Test de configuración
    # ------------------------------------------------------------------

    def test(self) -> None:
        """
        Envía un mensaje de prueba para verificar la configuración.
        Ejecuta desde CLI: python notifier.py --test
        """
        msg = "🤖 ShotsBot activo\\. Notificaciones configuradas correctamente\\."
        results = self.send_text(msg)
        for channel, ok in results.items():
            status = "✅" if ok else "❌"
            print(f"  {status} {channel}")
        if not results:
            print("  ⚠️  Sin canales configurados")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ShotsBot Notifier")
    parser.add_argument("--test", action="store_true", help="Enviar mensaje de prueba")
    args = parser.parse_args()

    notifier = Notifier()
    if args.test:
        print("Probando canales de notificación...")
        notifier.test()
    else:
        print("Uso: python notifier.py --test")