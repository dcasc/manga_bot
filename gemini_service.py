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


def _generate(image_bytes: bytes, prompt: str) -> str:
    try:
        response = _get_client().models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=_image_mime_type(image_bytes),
                ),
            ],
        )
    except Exception as error:
        if _is_rate_limit_error(error):
            logger.warning("Gemini API rate limit reached: %s", error)
            return RATE_LIMIT_MESSAGE
        raise

    return (response.text or "").strip()


def extract_text_only(image_bytes: bytes) -> str:
    """Extract only the Japanese text from a single manga image."""
    prompt = (
        "Выпиши ТОЛЬКО точный японский текст с этого фрагмента манги "
        "без перевода, транскрипции, пояснений и кавычек. "
        "Сохраняй порядок чтения справа налево. "
        "Если японского текста на картинке нет — верни строго слово EMPTY."
    )
    result = _generate(image_bytes, prompt)
    if result.casefold() == "empty":
        return ""
    return result


def analyze_image_deep(image_bytes: bytes) -> str:
    """Translate and explain a manga image using the current JJK glossary."""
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

    glossary_lines = [
        f"• {term} ({category}) — {translation}"
        for category, terms in glossary.items()
        for term, translation in terms.items()
    ]
    glossary_text = "\n".join(glossary_lines) or "— Термины не добавлены."
    prompt = (
        "Внимательно изучи изображение манги, учитывая визуальный контекст сцены "
        "и эмоции персонажей. Ответь строго на русском языке и строго в следующей "
        "структуре:\n"
        "1) Оригинал — точный японский текст; укажи в скобках фуригану, "
        "особенно нестандартную катакану, подписанную сбоку от иероглифов.\n"
        "2) Художественный перевод реплики на русский.\n"
        "3) Краткий грамматический разбор ключевых конструкций и сленга.\n\n"
        "Обязательный глоссарий терминов JJK. В скобках указана категория:\n"
        f"{glossary_text}\n\n"
        "Если термин на изображении есть в глоссарии, обязательно используй "
        "его указанный перевод."
    )
    return _generate(image_bytes, prompt)
