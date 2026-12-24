"""Image extraction and manga analysis using the Gemini API."""

import json
import logging
import os
import threading

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MODEL, PROXY_URL


logger = logging.getLogger(__name__)
RATE_LIMIT_MESSAGE = (
    "⏳ Достигнут минутный лимит бесплатного API Gemini. "
    "Подожди 15 секунд и повтори запрос."
)
_GLOSSARY_PATH = os.path.join(os.path.dirname(__file__), "jjk_glossary.json")
_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def _configure_http_proxy() -> None:
    if PROXY_URL:
        os.environ["HTTP_PROXY"] = PROXY_URL
        os.environ["HTTPS_PROXY"] = PROXY_URL


def _get_client():
    global _CLIENT

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "Не задан GEMINI_API_KEY. Укажите его в переменных окружения или файле .env."
        )
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                _configure_http_proxy()
                _CLIENT = genai.Client(api_key=GEMINI_API_KEY)
    return _CLIENT


def _image_mime_type(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes.startswith(b"BM"):
        return "image/bmp"
    if image_bytes.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    return "image/jpeg"


def _is_rate_limit_error(error: Exception) -> bool:
    if type(error).__name__.casefold() == "resourceexhausted":
        return True

    for attribute in ("code", "status_code", "status"):
        value = getattr(error, attribute, None)
        if value == 429 or str(value).casefold() in {
            "429",
            "resource_exhausted",
        }:
            return True

    message = str(error).casefold()
    return any(
        indicator in message
        for indicator in ("429", "resource_exhausted", "resource exhausted")
    )


def _generate(contents: list[str | types.Part], prompt: str) -> str:
    try:
        response = _get_client().models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt, *contents],
        )
    except Exception as error:
        if _is_rate_limit_error(error):
            logger.warning("Gemini API rate limit reached: %s", error)
            return RATE_LIMIT_MESSAGE
        raise

    return (response.text or "").strip()


def _image_part(image_bytes: bytes) -> types.Part:
    return types.Part.from_bytes(
        data=image_bytes,
        mime_type=_image_mime_type(image_bytes),
    )


def _load_glossary() -> dict[str, dict[str, str]]:
    with open(_GLOSSARY_PATH, encoding="utf-8") as glossary_file:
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
    return glossary


def _build_deep_prompt(
    glossary: dict[str, dict[str, str]], context_instruction: str
) -> str:
    glossary_matches = [
        f"{term} — {translation}"
        for terms in glossary.values()
        for term, translation in terms.items()
    ]
    glossary_text = (
        "\n".join(glossary_matches)
        if glossary_matches
        else "— Совпадений нет."
    )
    return (
        f"{context_instruction}\n\n"
        "Верни ответ строго на русском языке, соблюдая шаблон ниже. "
        "Не используй Markdown-звёздочки (* или **), решётки (#) "
        "или нумерацию вида 1) 2) 3). Не добавляй вступление или заключение.\n"
        "В блоке «Оригинал» приведи чистый японский текст. Не добавляй чтение "
        "обычных кандзи в скобках. Для изображения указывай чтение в скобках "
        "только если рядом со словом на скане явно подписана нестандартная "
        "авторская фуригана катаканой; для текста без изображения фуригану "
        "не добавляй.\n"
        "В блоке «Перевод» дай естественный, живой художественный перевод. "
        "Не вставляй дословно громоздкие формулировки глоссария, если они "
        "нарушают стиль; точные термины из глоссария укажи отдельно в его блоке.\n"
        "В блоке «Словарь» выпиши только ключевые слова и выражения из фразы, "
        "по одной строке в формате «слово (чтение ромадзи, система Хепбёрна) — "
        "краткое значение». В скобках используй только ромадзи, без кириллицы.\n"
        "В блоке «Грамматика» дай связный лаконичный разбор всего предложения "
        "ровно в 2–4 предложениях: объясни связь частей, важные конструкции "
        "и частицы, тон речи или причину обрыва фразы.\n"
        "Сопоставь исходную фразу с терминами ниже. Если термин из глоссария "
        "в ней встретился, обязательно добавь его в отдельный последний блок "
        "«Глоссарий» по одной строке в формате «Японский — Значение», "
        "с заголовком «Глоссарий» в самом конце. Если совпадений нет, "
        "блок «Глоссарий» не выводи.\n\n"
        "Оригинал\n"
        "{точный японский текст}\n\n"
        "Перевод\n"
        "«{естественный художественный перевод на русский}»\n\n"
        "Словарь\n"
        "{слово} ({ромадзи}) — {краткое значение}\n\n"
        "Грамматика\n"
        "{связное объяснение грамматики всего предложения}\n\n"
        "Глоссарий (только если есть совпадения)\n"
        "{термин} — {перевод из глоссария}\n\n"
        "Обязательный глоссарий JJK для сверки совпадений:\n"
        f"{glossary_text}"
    )


def extract_text_only(image_bytes: bytes) -> str:
    """Extract only the Japanese text from a single manga image."""
    prompt = (
        "Выпиши ТОЛЬКО точный японский текст с этого фрагмента манги "
        "без перевода, транскрипции, пояснений и кавычек. "
        "Сохраняй порядок чтения справа налево. "
        "Если японского текста на картинке нет — верни строго слово EMPTY."
    )
    result = _generate([_image_part(image_bytes)], prompt)
    if result.casefold() == "empty":
        return ""
    return result


def analyze_image_deep(image_bytes: bytes) -> str:
    """Translate and explain a manga image using the current JJK glossary."""
    glossary = _load_glossary()
    prompt = _build_deep_prompt(
        glossary,
        "Изучи изображение манги, точно распознай реплику и учитывай визуальный "
        "контекст сцены и эмоции персонажей.",
    )
    return _generate([_image_part(image_bytes)], prompt)


def analyze_text_deep(text: str) -> str:
    """Translate and explain Japanese text using the current JJK glossary."""
    source_text = text.strip()
    if not source_text:
        raise ValueError("Для разбора передан пустой текст.")

    glossary = _load_glossary()
    prompt = _build_deep_prompt(
        glossary,
        "Разбери предоставленный японский текст. Анализируй только его, "
        "не выдумывай отсутствующий контекст изображения.",
    )
    return _generate([source_text], prompt)
