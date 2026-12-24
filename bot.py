"""Точка запуска Telegram-бота для распознавания текста манги."""

import asyncio
import json
import logging
import math
import os
import re
import tempfile
import time
from itertools import count
from typing import TypedDict

import aiohttp
from telebot import asyncio_helper
from telebot.async_telebot import AsyncTeleBot
from telebot.types import InlineKeyboardButton, InlineKeyboardMarkup

from config import BOT_TOKEN, PROXY_URL
from gemini_service import analyze_image_deep, analyze_text_deep, extract_text_only

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

asyncio_helper.REQUEST_TIMEOUT = 30
asyncio_helper.READ_TIMEOUT = 30


async def safe_call(
    coro_func,
    *args,
    retries: int = 3,
    delay: float = 1.0,
    **kwargs,
):
    if retries < 1:
        raise ValueError("retries должен быть не меньше 1.")

    for attempt in range(retries):
        try:
            return await coro_func(*args, **kwargs)
        except Exception as exc:
            is_network_error = isinstance(
                exc,
                (aiohttp.ClientError, asyncio.TimeoutError),
            )
            error_details = f"{type(exc).__name__} {exc}".casefold()
            is_proxy_or_timeout = (
                "proxy" in error_details or "timeout" in error_details
            )
            if not (is_network_error or is_proxy_or_timeout):
                raise
            if attempt + 1 == retries:
                logger.warning(
                    "Вызов %s не прошёл после %s попыток (%s).",
                    getattr(coro_func, "__name__", repr(coro_func)),
                    retries,
                    type(exc).__name__,
                )
                raise
            logger.warning(
                "Сетевая ошибка %s при вызове %s, повтор %s/%s через %.1f с.",
                type(exc).__name__,
                getattr(coro_func, "__name__", repr(coro_func)),
                attempt + 1,
                retries,
                delay,
            )
            await asyncio.sleep(delay)


class GlossaryListSession(TypedDict):
    owner_id: int
    categories: list[str]
    category: str | None
    query: str


TELEGRAM_MESSAGE_LIMIT = 4096
GLOSSARY_PATH = os.path.join(os.path.dirname(__file__), "jjk_glossary.json")
_GLOSSARY: dict[str, dict[str, str]] = {}
BOT_COMMANDS = {
    "addcat",
    "delcat",
    "addterm",
    "delterm",
    "list",
    "find",
    "help",
    "start",
    "deep",
}


def reload_glossary() -> int:
    global _GLOSSARY

    with open(GLOSSARY_PATH, encoding="utf-8") as glossary_file:
        glossary = json.load(glossary_file)
    if not isinstance(glossary, dict) or not all(
        isinstance(category, str)
        and isinstance(terms, dict)
        and all(
            isinstance(term, str) and isinstance(translation, str)
            for term, translation in terms.items()
        )
        for category, terms in glossary.items()
    ):
        raise ValueError(
            "Файл глоссария должен содержать категории со строковыми парами."
        )

    _GLOSSARY = glossary
    return sum(len(terms) for terms in _GLOSSARY.values())


def get_glossary() -> dict[str, dict[str, str]]:
    return _GLOSSARY


reload_glossary()


def _mentions_bot(text: str | None, username: str) -> bool:
    """Ищет упоминание бота, не совпадающее с частью другого имени."""
    if not text:
        return False
    return re.search(
        rf"(?<!\w)@{re.escape(username)}(?!\w)",
        text,
        flags=re.IGNORECASE,
    ) is not None


def _is_image_document(message) -> bool:
    document = getattr(message, "document", None)
    if not document:
        return False

    mime_type = (getattr(document, "mime_type", None) or "").lower()
    file_name = (getattr(document, "file_name", None) or "").lower()
    return mime_type.startswith("image/") or file_name.endswith(
        (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
    )


def _fit_message(text: str) -> str:
    """Укладывает ответ в ограничение длины одного сообщения Telegram."""
    if len(text) <= TELEGRAM_MESSAGE_LIMIT:
        return text

    suffix = "\n\nОтвет сокращён: превышен лимит длины сообщения Telegram."
    return text[: TELEGRAM_MESSAGE_LIMIT - len(suffix)] + suffix


def _parse_bot_command(
    text: str | None, username: str
) -> tuple[str, str] | None:
    if not text:
        return None

    normalized_text = text.strip().strip("\u200b\u2060\ufeff")
    parts = normalized_text.split(maxsplit=1)
    command_match = re.fullmatch(
        r"/([A-Za-z0-9_]+)(?:@([A-Za-z0-9_]+))?",
        parts[0].strip("\u200b\u2060\ufeff"),
    )
    if not command_match:
        return None

    mentioned_username = command_match.group(2)
    normalized_username = username.strip().lstrip("@").casefold()
    if (
        mentioned_username
        and mentioned_username.strip().lstrip("@").casefold()
        != normalized_username
    ):
        return None
    arguments = parts[1].strip() if len(parts) > 1 else ""
    return command_match.group(1).casefold(), arguments


def _is_supported_bot_command(text: str | None, username: str) -> bool:
    parsed = _parse_bot_command(text, username)
    return parsed is not None and parsed[0] in BOT_COMMANDS


def _resolve_deep_input(message, username: str) -> tuple[str, object] | None:
    parsed = _parse_bot_command(getattr(message, "text", None), username)
    if parsed is None or parsed[0] != "deep":
        return None

    replied_message = getattr(message, "reply_to_message", None)
    if replied_message:
        if replied_message.photo or _is_image_document(replied_message):
            if getattr(replied_message, "media_group_id", None):
                return None
            return "image", replied_message

        replied_text = (
            getattr(replied_message, "text", None)
            or getattr(replied_message, "caption", None)
            or ""
        ).strip()
        if replied_text:
            return "text", replied_text

    if parsed[1]:
        return "text", parsed[1]
    return None


def _save_glossary(glossary: dict[str, dict[str, str]]) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(GLOSSARY_PATH),
            prefix=".jjk_glossary-",
            suffix=".tmp",
            delete=False,
        ) as glossary_file:
            temporary_path = glossary_file.name
            json.dump(glossary, glossary_file, ensure_ascii=False, indent=2)
            glossary_file.write("\n")

        os.replace(temporary_path, GLOSSARY_PATH)
        temporary_path = None
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)

    reload_glossary()


def _filter_glossary(
    query: str, category: str | None = None
) -> list[tuple[str, str, str]]:
    normalized_query = query.casefold()
    return [
        (term, translation, category_name)
        for category_name, terms in get_glossary().items()
        if category is None or category_name == category
        for term, translation in terms.items()
        if not normalized_query
        or normalized_query in term.casefold()
        or normalized_query in translation.casefold()
    ]


def _add_buttons_in_rows(
    markup: InlineKeyboardMarkup,
    buttons: list[InlineKeyboardButton],
) -> None:
    index = 0
    while index < len(buttons):
        remaining = len(buttons) - index
        row_size = min(3, remaining)
        if remaining - row_size == 1 and row_size == 3:
            row_size = 2
        markup.row(*buttons[index : index + row_size])
        index += row_size


def _configure_telegram_proxy() -> None:
    if PROXY_URL:
        asyncio_helper.proxy = PROXY_URL


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError(
            "Не задан BOT_TOKEN. Укажите его в переменных окружения или файле .env."
        )

    _configure_telegram_proxy()
    bot = AsyncTeleBot(BOT_TOKEN)

    async def safe_delete(chat_id: int, message_id: int) -> None:
        try:
            await safe_call(
                bot.delete_message,
                chat_id=chat_id,
                message_id=message_id,
            )
        except Exception:
            logger.warning(
                "Не удалось удалить сообщение %s в чате %s после повторов.",
                message_id,
                chat_id,
            )

    bot_info = await bot.get_me()
    if not bot_info.username:
        raise RuntimeError("У бота не задано имя пользователя в Telegram.")
    username = bot_info.username

    last_request_by_user: dict[int, float] = {}
    pending_addterms: dict[int, tuple[int, str, str, list[str]]] = {}
    list_sessions: dict[int, GlossaryListSession] = {}
    addterm_request_ids = count(1)
    list_session_ids = count(1)

    def _image_file_id(image_message) -> str | None:
        if image_message.photo:
            return image_message.photo[-1].file_id
        if image_message.document:
            return image_message.document.file_id
        return None

    async def process_image_request(message, image_message, deep: bool) -> None:
        user_id = message.from_user.id
        now = time.monotonic()
        last_request = last_request_by_user.get(user_id)
        if last_request is not None:
            remaining = 4 - (now - last_request)
            if remaining > 0:
                await safe_call(bot.reply_to,
                    message,
                    f"⏳ Подожди ещё {math.ceil(remaining)} сек. "
                    "перед следующим запросом.",
                )
                return
        last_request_by_user[user_id] = now

        file_id = _image_file_id(image_message)
        if not file_id:
            await safe_call(bot.reply_to, message, "Не удалось получить изображение.")
            return

        progress = await safe_call(bot.reply_to, message, "⏳ Анализирую изображение...")
        try:
            file_info = await bot.get_file(file_id)
            image_bytes = await bot.download_file(file_info.file_path)
            if deep:
                result = await asyncio.to_thread(analyze_image_deep, image_bytes)
            else:
                result = await asyncio.to_thread(extract_text_only, image_bytes)
                if not result:
                    result = "Текст на изображении не обнаружен."

            await safe_call(bot.edit_message_text,
                _fit_message(result),
                chat_id=progress.chat.id,
                message_id=progress.message_id,
            )
        except Exception as exc:
            logger.exception("Не удалось обработать изображение: %s", exc)
            await safe_call(bot.edit_message_text,
                _fit_message(
                    f"Ошибка обработки изображения: {type(exc).__name__}: {exc}"
                ),
                chat_id=progress.chat.id,
                message_id=progress.message_id,
            )

    async def process_deep_request(message) -> None:
        deep_input = _resolve_deep_input(message, username)
        if deep_input is None:
            await safe_call(bot.reply_to,
                message,
                "Отправь фото с подписью /deep, ответь /deep на фото или текст, "
                "либо напиши: /deep твой_японский_текст",
            )
            return

        input_type, value = deep_input
        if input_type == "image":
            await process_image_request(message, value, deep=True)
            return

        progress = await safe_call(bot.reply_to, message, "⏳ Анализирую японский текст...")
        try:
            result = await asyncio.to_thread(analyze_text_deep, value)
            await safe_call(bot.edit_message_text,
                _fit_message(result),
                chat_id=progress.chat.id,
                message_id=progress.message_id,
            )
        except Exception as exc:
            logger.exception("Не удалось разобрать японский текст: %s", exc)
            await safe_call(bot.edit_message_text,
                _fit_message(
                    f"Ошибка обработки текста: {type(exc).__name__}: {exc}"
                ),
                chat_id=progress.chat.id,
                message_id=progress.message_id,
            )

    def _category_menu_markup(session_id: int) -> InlineKeyboardMarkup:
        session = list_sessions[session_id]
        categories = list(get_glossary())
        session["categories"] = categories
        session["category"] = None

        markup = InlineKeyboardMarkup()
        total_terms = sum(len(terms) for terms in get_glossary().values())
        buttons = [
            InlineKeyboardButton(
                f"📚 Все термины ({total_terms})",
                callback_data=f"gloss_cat:{session_id}:0",
            )
        ]
        buttons.extend(
            InlineKeyboardButton(
                f"{category} ({len(get_glossary()[category])})",
                callback_data=f"gloss_cat:{session_id}:{index}",
            )
            for index, category in enumerate(categories, start=1)
        )
        _add_buttons_in_rows(markup, buttons)
        markup.row(
            InlineKeyboardButton(
                "❌ Закрыть",
                callback_data=f"gloss_close:{session_id}",
            )
        )
        return markup

    def _glossary_page(
        session_id: int, page: int
    ) -> tuple[str, InlineKeyboardMarkup]:
        session = list_sessions[session_id]
        category = session["category"]
        query = session["query"]
        entries = _filter_glossary(query, category)
        total_pages = max(1, (len(entries) + 19) // 20)
        page = min(max(page, 1), total_pages)
        page_entries = entries[(page - 1) * 20 : page * 20]

        if page_entries:
            if category is None:
                content = "\n".join(
                    f"• {term} — {translation} [{term_category}]"
                    for term, translation, term_category in page_entries
                )
            else:
                content = "\n".join(
                    f"• {term} — {translation}"
                    for term, translation, _ in page_entries
                )
        else:
            content = "Совпадений нет."

        category_label = category or "Все термины"
        text = (
            f"📖 Глоссарий JJK — {category_label} "
            f"(стр. {page}/{total_pages}, всего: {len(entries)})\n\n{content}"
        )
        markup = InlineKeyboardMarkup()
        navigation = []
        if page > 1:
            navigation.append(
                InlineKeyboardButton(
                    "⬅️ Назад",
                    callback_data=f"gloss_page:{session_id}:{page - 1}",
                )
            )
        if total_pages > 1:
            navigation.append(
                InlineKeyboardButton(
                    f"Стр. {page}/{total_pages} 🔢",
                    callback_data=f"gloss_grid:{session_id}:{page}",
                )
            )
        if page < total_pages:
            navigation.append(
                InlineKeyboardButton(
                    "Вперёд ➡️",
                    callback_data=f"gloss_page:{session_id}:{page + 1}",
                )
            )
        if navigation:
            markup.row(*navigation)
        markup.row(
            InlineKeyboardButton(
                "🔙 К категориям",
                callback_data=f"gloss_back:{session_id}",
            ),
            InlineKeyboardButton(
                "❌ Закрыть",
                callback_data=f"gloss_close:{session_id}",
            ),
        )
        return _fit_message(text), markup

    def _page_grid(
        session_id: int, current_page: int
    ) -> InlineKeyboardMarkup:
        session = list_sessions[session_id]
        entries = _filter_glossary(session["query"], session["category"])
        total_pages = max(1, (len(entries) + 19) // 20)
        markup = InlineKeyboardMarkup()
        buttons = [
            InlineKeyboardButton(
                f"[{page}]" if page == current_page else str(page),
                callback_data=f"gloss_page:{session_id}:{page}",
            )
            for page in range(1, total_pages + 1)
        ]
        for start in range(0, len(buttons), 5):
            markup.row(*buttons[start : start + 5])
        markup.row(
            InlineKeyboardButton(
                "🔙 К списку",
                callback_data=f"gloss_page:{session_id}:{current_page}",
            ),
            InlineKeyboardButton(
                "❌ Закрыть",
                callback_data=f"gloss_close:{session_id}",
            ),
        )
        return markup

    def _new_list_session(owner_id: int, query: str) -> int:
        for session_id, session in list(list_sessions.items()):
            if session["owner_id"] == owner_id:
                del list_sessions[session_id]
        session_id = next(list_session_ids)
        list_sessions[session_id] = {
            "owner_id": owner_id,
            "categories": list(get_glossary()),
            "category": None,
            "query": query,
        }
        return session_id

    async def _reject_callback(call, message: str) -> None:
        await bot.answer_callback_query(call.id, message, show_alert=True)

    @bot.message_handler(
        content_types=["text"],
        func=lambda message: _is_supported_bot_command(message.text, username),
    )
    async def handle_glossary_commands(message) -> None:
        parsed = _parse_bot_command(message.text, username)
        if parsed is None:
            return
        command, arguments = parsed
        glossary = get_glossary()

        if command == "addcat":
            category = " ".join(arguments.split())
            if not category:
                await safe_call(bot.reply_to, message, "Укажи название: /addcat Арсенал")
                return
            if category in glossary:
                await safe_call(bot.reply_to,
                    message,
                    f"Категория «{category}» уже существует.",
                )
                return
            updated = {name: dict(terms) for name, terms in glossary.items()}
            updated[category] = {}
            try:
                _save_glossary(updated)
            except (OSError, ValueError) as exc:
                logger.exception("Не удалось создать категорию: %s", exc)
                await safe_call(bot.reply_to, message, f"Не удалось сохранить глоссарий: {exc}")
                return
            await safe_call(bot.reply_to, message, f"✅ Категория «{category}» создана.")
        elif command == "delcat":
            category = arguments.strip()
            if category not in glossary:
                await safe_call(bot.reply_to,
                    message,
                    f"Категория «{category}» не найдена.",
                )
                return
            if glossary[category]:
                await safe_call(bot.reply_to,
                    message,
                    f"В категории «{category}» ещё есть термины. "
                    "Сначала удалите их.",
                )
                return
            updated = {name: dict(terms) for name, terms in glossary.items()}
            del updated[category]
            try:
                _save_glossary(updated)
            except (OSError, ValueError) as exc:
                logger.exception("Не удалось удалить категорию: %s", exc)
                await safe_call(bot.reply_to, message, f"Не удалось сохранить глоссарий: {exc}")
                return
            await safe_call(bot.reply_to, message, f"🗑 Категория «{category}» удалена.")
        elif command == "addterm":
            if "=" not in arguments:
                await safe_call(bot.reply_to,
                    message,
                    "Формат: /addterm японский = русский или "
                    "/addterm [Категория] японский = русский",
                )
                return
            term_part, translation = (
                part.strip() for part in arguments.split("=", 1)
            )
            translation = translation.strip()
            category_match = re.match(r"^\[([^\]]+)\]\s*(.+)$", term_part)
            if term_part.startswith("[") and category_match is None:
                await safe_call(bot.reply_to,
                    message,
                    "Формат: /addterm [Категория] японский = русский",
                )
                return
            if category_match:
                category = category_match.group(1).strip()
                term = category_match.group(2).strip()
                if not term or not translation:
                    await safe_call(bot.reply_to,
                        message,
                        "Укажи японский термин и перевод.",
                    )
                    return
                if category not in glossary:
                    await safe_call(bot.reply_to,
                        message,
                        f"Категория «{category}» не найдена. "
                        f"Доступные категории: {', '.join(glossary)}",
                    )
                    return
                updated = {
                    name: dict(terms) for name, terms in glossary.items()
                }
                for terms in updated.values():
                    terms.pop(term, None)
                updated[category][term] = translation
                try:
                    _save_glossary(updated)
                except (OSError, ValueError) as exc:
                    logger.exception("Не удалось добавить термин: %s", exc)
                    await safe_call(bot.reply_to,
                        message,
                        f"Не удалось сохранить глоссарий: {exc}",
                    )
                    return
                await safe_call(bot.reply_to,
                    message,
                    f"✅ Добавлено в категорию «{category}»: "
                    f"{term} — {translation}",
                )
                return

            term = term_part
            if not term or not translation:
                await safe_call(bot.reply_to, message, "Укажи японский термин и перевод.")
                return
            if not glossary:
                await safe_call(bot.reply_to,
                    message,
                    "Сначала создайте категорию командой /addcat.",
                )
                return
            categories = list(glossary)
            request_id = next(addterm_request_ids)
            pending_addterms[message.from_user.id] = (
                request_id,
                term,
                translation,
                categories,
            )
            markup = InlineKeyboardMarkup()
            buttons = [
                InlineKeyboardButton(
                    category,
                    callback_data=(
                        f"addterm:{message.from_user.id}:{request_id}:{index}"
                    ),
                )
                for index, category in enumerate(categories)
            ]
            _add_buttons_in_rows(markup, buttons)
            await safe_call(bot.reply_to,
                message,
                f"Выбери категорию для «{term} — {translation}»:",
                reply_markup=markup,
            )
        elif command == "delterm":
            term = arguments.strip()
            if not term:
                await safe_call(bot.reply_to, message, "Укажи японский термин: /delterm 呪具")
                return
            removed_from = [
                (category, terms[term])
                for category, terms in glossary.items()
                if term in terms
            ]
            if not removed_from:
                await safe_call(bot.reply_to,
                    message,
                    f"Термин «{term}» не найден в глоссарии.",
                )
                return
            updated = {
                category: dict(terms) for category, terms in glossary.items()
            }
            for category, _ in removed_from:
                del updated[category][term]
            try:
                _save_glossary(updated)
            except (OSError, ValueError) as exc:
                logger.exception("Не удалось удалить термин: %s", exc)
                await safe_call(bot.reply_to, message, f"Не удалось сохранить глоссарий: {exc}")
                return
            removal_lines = "\n".join(
                f"• «{category}»: {term} — {translation}"
                for category, translation in removed_from
            )
            await safe_call(bot.reply_to,
                message,
                f"🗑 Удалено из глоссария:\n{removal_lines}",
            )
        elif command == "list":
            session_id = _new_list_session(
                message.from_user.id,
                arguments.strip(),
            )
            await safe_call(bot.reply_to,
                message,
                "Выбери категорию глоссария:",
                reply_markup=_category_menu_markup(session_id),
            )
        elif command == "find":
            query = arguments.strip()
            if not query:
                await safe_call(bot.reply_to, message, "Укажи запрос: /find техника")
                return
            matches = _filter_glossary(query)
            text = (
                "\n".join(
                    f"• {term} — {translation} [{category}]"
                    for term, translation, category in matches
                )
                if matches
                else "Совпадений нет."
            )
            await safe_call(bot.reply_to, message, _fit_message(text))
        elif command == "deep":
            await process_deep_request(message)
        elif command in {"help", "start"}:
            help_text = (
                "Команды JJK:\n"
                "/addcat Название — создать категорию\n"
                "/delcat Название — удалить пустую категорию\n"
                "/addterm японский = русский — выбрать категорию кнопкой\n"
                "/addterm [Категория] японский = русский — быстрый ввод\n"
                "/delterm японский — удалить термин из глоссария\n"
                "/list [запрос] — выбрать категорию и открыть список\n"
                "/find слово — поиск по всем категориям\n"
                "/deep — полный разбор фото или японского текста "
                "(можно /deep@имя_бота)\n"
                "/help и /start — эта справка\n\n"
                f"Оригинал: отправь одиночное фото с подписью @{username} "
                f"или ответь на фото сообщением с упоминанием @{username}.\n"
                "Полный разбор: добавь /deep в подпись к фото, ответь "
                "командой /deep (либо /deep@имя_бота) на фото или текст, "
                "либо напиши текст после команды."
            )
            await safe_call(bot.reply_to, message, help_text)

    @bot.callback_query_handler(
        func=lambda call: bool(
            call.data
            and call.data.startswith(
                (
                    "addterm:",
                    "gloss_cat:",
                    "gloss_page:",
                    "gloss_grid:",
                    "gloss_back:",
                    "gloss_close:",
                )
            )
        )
    )
    async def handle_glossary_callback(call) -> None:
        data = call.data or ""
        if call.message is None:
            await bot.answer_callback_query(call.id)
            return

        try:
            parts = data.split(":")
            action = parts[0]
            if action == "addterm":
                owner_id, request_id, category_index = map(int, parts[1:])
                if owner_id != call.from_user.id:
                    await _reject_callback(
                        call,
                        "Эта кнопка предназначена для другого пользователя.",
                    )
                    return
                pending = pending_addterms.get(owner_id)
                if pending is None:
                    await _reject_callback(
                        call,
                        "Запрос устарел. Используй /addterm ещё раз.",
                    )
                    return
                if pending[0] != request_id:
                    await _reject_callback(
                        call,
                        "Этот запрос уже заменён. Используй последние кнопки.",
                    )
                    return
                _, term, translation, categories = pending
                if not 0 <= category_index < len(categories):
                    await _reject_callback(call, "Категория не найдена.")
                    return
                category = categories[category_index]
                if category not in get_glossary():
                    await _reject_callback(
                        call,
                        "Категория уже удалена. Используй /addterm ещё раз.",
                    )
                    return
                updated = {
                    name: dict(terms) for name, terms in get_glossary().items()
                }
                for terms in updated.values():
                    terms.pop(term, None)
                updated[category][term] = translation
                try:
                    _save_glossary(updated)
                except (OSError, ValueError) as exc:
                    logger.exception("Не удалось добавить термин: %s", exc)
                    await _reject_callback(
                        call,
                        "Не удалось сохранить глоссарий.",
                    )
                    return
                pending_addterms.pop(owner_id, None)
                await safe_call(bot.edit_message_text,
                    f"✅ Добавлено в категорию «{category}»: "
                    f"{term} — {translation}",
                    chat_id=call.message.chat.id,
                    message_id=call.message.message_id,
                )
                await bot.answer_callback_query(call.id)
                return

            session_id = int(parts[1])
            session = list_sessions.get(session_id)
            if session is None:
                await _reject_callback(
                    call,
                    "Это меню устарело. Вызови /list ещё раз.",
                )
                return
            if session["owner_id"] != call.from_user.id:
                await _reject_callback(
                    call,
                    "Это меню вызвал другой пользователь.",
                )
                return

            if action == "gloss_cat":
                category_index = int(parts[2])
                categories = session["categories"]
                if category_index == 0:
                    session["category"] = None
                elif 0 < category_index <= len(categories):
                    session["category"] = categories[category_index - 1]
                else:
                    await _reject_callback(call, "Категория не найдена.")
                    return
                text, markup = _glossary_page(session_id, 1)
            elif action == "gloss_page":
                page = int(parts[2])
                text, markup = _glossary_page(session_id, page)
            elif action == "gloss_grid":
                page = int(parts[2])
                markup = _page_grid(session_id, page)
                await safe_call(
                    bot.edit_message_reply_markup,
                    chat_id=call.message.chat.id,
                    message_id=call.message.message_id,
                    reply_markup=markup,
                )
                await bot.answer_callback_query(call.id)
                return
            elif action == "gloss_back":
                markup = _category_menu_markup(session_id)
                await safe_call(bot.edit_message_text,
                    "Выбери категорию глоссария:",
                    chat_id=call.message.chat.id,
                    message_id=call.message.message_id,
                    reply_markup=markup,
                )
                await bot.answer_callback_query(call.id)
                return
            elif action == "gloss_close":
                list_sessions.pop(session_id, None)
                await safe_delete(
                    chat_id=call.message.chat.id,
                    message_id=call.message.message_id,
                )
                await bot.answer_callback_query(call.id)
                return
            else:
                await _reject_callback(call, "Неизвестное действие.")
                return
        except (IndexError, TypeError, ValueError):
            await _reject_callback(call, "Некорректная кнопка меню.")
            return

        await safe_call(bot.edit_message_text,
            text,
            chat_id=call.message.chat.id,
            message_id=call.message.message_id,
            reply_markup=markup,
        )
        await bot.answer_callback_query(call.id)

    @bot.message_handler(content_types=["text"])
    async def handle_text_reply(message) -> None:
        image_message = message.reply_to_message
        if not image_message or not (
            image_message.photo or _is_image_document(image_message)
        ):
            return

        if getattr(image_message, "media_group_id", None):
            return

        parsed = _parse_bot_command(message.text, username)
        if parsed and parsed[0] == "deep":
            await process_image_request(message, image_message, deep=True)
        elif _mentions_bot(message.text, username):
            await process_image_request(message, image_message, deep=False)

    @bot.message_handler(content_types=["photo", "document"])
    async def handle_photo_request(message) -> None:
        if getattr(message, "media_group_id", None):
            return
        if not (message.photo or _is_image_document(message)):
            return

        parsed = _parse_bot_command(message.caption, username)
        if parsed and parsed[0] == "deep":
            await process_image_request(message, message, deep=True)
        elif _mentions_bot(message.caption, username):
            await process_image_request(message, message, deep=False)

    print("Бот запущен и готов к работе!")
    await bot.infinity_polling()


if __name__ == "__main__":
    asyncio.run(main())
