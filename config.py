"""Настройки бота и загрузка переменных окружения."""

import os

from dotenv import load_dotenv

load_dotenv()

# Токен берётся из переменной окружения или файла .env.
BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
PROXY_URL = os.getenv("PROXY_URL", "")
