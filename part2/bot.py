"""Bot de soporte en Telegram conectado a Gemini con contexto web y tool calling estructurado."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections import defaultdict

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from part2.scraper import DEFAULT_SOURCE_URL, WebSource, fetch_web_source

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 20  # 10 turnos usuario/asistente por usuario
TELEGRAM_MAX_MESSAGE_LEN = 4096


def build_system_instruction(source: WebSource) -> str:
    toc = "\n".join(f"- {name}" for name in source.list_sections())
    return f"""Eres un asistente de soporte técnico e informativo en Telegram.
Tu única fuente de verdad es el contenido extraído de la siguiente página web pública:
- Título: {source.title}
- URL: {source.url}

Tienes herramientas conectadas directamente a la fuente completa para consultar cualquier detalle:
- `buscar_en_fuente(consulta)`: busca palabras clave en todas las secciones del documento.
- `obtener_seccion(titulo_seccion)`: lee una sección específica por su título.

REGLAS ESTRICTAS:
1. Responde ÚNICAMENTE con base en la introducción incluida abajo y en los resultados devueltos por las herramientas `buscar_en_fuente` y `obtener_seccion`.
2. Antes de decir que un dato no está en la fuente, usa `buscar_en_fuente` o `obtener_seccion` si el tema podría aparecer en alguna sección del índice.
3. NO utilices conocimiento externo, ni supongas ni inventes datos que no aparezcan explícitamente en la fuente.
4. Si después de consultar la fuente el dato NO aparece, indícalo claramente diciendo algo como:
   "No cuento con esa información en la fuente consultada." y sugiere temas del índice disponibles.
5. Mantén coherencia con el historial de conversación del usuario y responde de forma clara y concisa.

<indice_secciones>
{toc}
</indice_secciones>

<introduccion>
{source.intro_excerpt()}
</introduccion>"""


def build_source_tools(source: WebSource) -> list:
    """Construye las funciones de tool calling ligadas únicamente al WebSource (sin estado mutable)."""

    def buscar_en_fuente(consulta: str) -> str:
        """Busca información relevante dentro de todas las secciones de la página web fuente.

        Args:
            consulta: Palabras clave o tema a buscar en la fuente.
        """
        logger.info("Tool call -> buscar_en_fuente(%r)", consulta)
        return source.search_sections(consulta)

    def obtener_seccion(titulo_seccion: str) -> str:
        """Devuelve el contenido completo de una sección específica de la página web fuente.

        Args:
            titulo_seccion: Nombre exacto o parcial de la sección según el índice.
        """
        logger.info("Tool call -> obtener_seccion(%r)", titulo_seccion)
        return source.get_section(titulo_seccion)

    return [buscar_en_fuente, obtener_seccion]


class SupportBot:
    def __init__(
        self,
        gemini_client: genai.Client,
        model_name: str,
        source: WebSource,
    ) -> None:
        self.client = gemini_client
        self.model_name = model_name
        self.source = source
        self.histories: dict[int, list[types.Content]] = defaultdict(list)
        self.user_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.system_instruction = build_system_instruction(self.source)
        self.tools = build_source_tools(self.source)

    # --- Comandos de Telegram ---
    async def cmd_start(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.message:
            return
        await update.message.reply_text(
            f"¡Hola! Soy un bot de soporte conectado a Gemini.\n\n"
            f"Respondo preguntas únicamente con base en:\n{self.source.title}\n{self.source.url}\n\n"
            f"Comandos disponibles:\n"
            f"/reset — Reinicia tu historial de conversación\n"
            f"/fuente — Muestra la URL y secciones disponibles"
        )

    async def cmd_reset(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.effective_user or not update.message:
            return
        self.histories.pop(update.effective_user.id, None)
        await update.message.reply_text("Historial reiniciado. ¿En qué te puedo ayudar?")

    async def cmd_source(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.message:
            return
        sections = ", ".join(self.source.list_sections()[:12])
        await update.message.reply_text(
            f"Fuente activa:\n{self.source.title}\n{self.source.url}\n\n"
            f"Algunas secciones indexadas: {sections}"
        )

    def _generate_reply(self, user_id: int, user_text: str) -> str:
        history = self.histories[user_id]
        user_content = types.Content(
            role="user", parts=[types.Part.from_text(text=user_text)]
        )
        contents = [*history, user_content]

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                tools=self.tools,
                temperature=0.2,
            ),
        )

        reply_text = (response.text or "").strip()
        if not reply_text:
            reply_text = "No pude generar una respuesta en este momento. Intenta de nuevo."

        model_content = types.Content(
            role="model", parts=[types.Part.from_text(text=reply_text)]
        )
        history.append(user_content)
        history.append(model_content)
        if len(history) > MAX_HISTORY_MESSAGES:
            self.histories[user_id] = history[-MAX_HISTORY_MESSAGES:]

        return reply_text

    async def handle_message(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.message or not update.message.text or not update.effective_user:
            return

        user_id = update.effective_user.id
        user_text = update.message.text.strip()
        if not user_text:
            return

        async with self.user_locks[user_id]:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.TYPING
            )

            try:
                reply_text = await asyncio.to_thread(
                    self._generate_reply, user_id, user_text
                )
            except Exception:
                logger.exception("Error generando respuesta para usuario %s", user_id)
                await update.message.reply_text(
                    "Ocurrió un error al consultar el modelo. Intenta nuevamente."
                )
                return

            for i in range(0, len(reply_text), TELEGRAM_MAX_MESSAGE_LEN):
                await update.message.reply_text(
                    reply_text[i : i + TELEGRAM_MAX_MESSAGE_LEN]
                )

    async def handle_non_text(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not update.message:
            return
        await update.message.reply_text(
            "Por el momento solo proceso mensajes de texto (no audios, imágenes, videos ni archivos). "
            "Por favor, escríbeme tu consulta por texto."
        )


def main() -> None:
    load_dotenv()

    gemini_api_key = os.getenv("GEMINI_API_KEY")
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not gemini_api_key:
        print("Error: falta GEMINI_API_KEY en .env", file=sys.stderr)
        sys.exit(1)
    if not telegram_token:
        print("Error: falta TELEGRAM_BOT_TOKEN en .env", file=sys.stderr)
        sys.exit(1)

    model_name = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
    source_url = os.getenv("SOURCE_URL", DEFAULT_SOURCE_URL)

    logger.info("Extrayendo y limpiando contexto desde: %s", source_url)
    try:
        source = fetch_web_source(source_url)
    except (requests.RequestException, ValueError) as exc:
        logger.error("No se pudo cargar la página fuente (%s): %s", source_url, exc)
        sys.exit(1)

    logger.info(
        "Contexto cargado (%d secciones, %d caracteres) — %s",
        len(source.sections),
        source.total_chars,
        source.title,
    )

    gemini_client = genai.Client(api_key=gemini_api_key)
    bot = SupportBot(
        gemini_client=gemini_client,
        model_name=model_name,
        source=source,
    )

    app = Application.builder().token(telegram_token).build()
    app.add_handler(CommandHandler("start", bot.cmd_start))
    app.add_handler(CommandHandler("reset", bot.cmd_reset))
    app.add_handler(CommandHandler("fuente", bot.cmd_source))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, bot.handle_message))
    app.add_handler(
        MessageHandler(
            ~filters.TEXT & ~filters.COMMAND & ~filters.StatusUpdate.ALL,
            bot.handle_non_text,
        )
    )

    logger.info(
        "Bot de Telegram iniciado con modelo '%s' y tool calling activo. Esperando mensajes...",
        model_name,
    )
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
