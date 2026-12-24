import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
from telebot import asyncio_helper

import bot
import build_glossary
import gemini_service


class ResourceExhausted(Exception):
    pass


class GeminiServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        gemini_service._CLIENT = self.client
        self.client.models.generate_content.return_value.text = "EMPTY"

    def tearDown(self):
        gemini_service._CLIENT = None

    def test_extract_text_only_maps_empty_sentinel_to_empty_string(self):
        self.assertEqual(gemini_service.extract_text_only(b"image"), "")
        request = self.client.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], gemini_service.GEMINI_MODEL)
        self.assertIn("верни строго слово EMPTY", request["contents"][0])
        self.assertIsInstance(request["contents"][1], gemini_service.types.Part)

    def test_rate_limit_returns_user_facing_message(self):
        self.client.models.generate_content.side_effect = ResourceExhausted()

        result = gemini_service.extract_text_only(b"image")

        self.assertEqual(result, gemini_service.RATE_LIMIT_MESSAGE)

    def test_deep_analysis_uses_latest_glossary_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            glossary_path = Path(directory) / "glossary.json"
            glossary_path.write_text(
                json.dumps(
                    {
                        "Арсенал": {"呪具": "Проклятое орудие"},
                        "Персонажи": {"メカ丸": "Мехамару"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.client.models.generate_content.return_value.text = "Разбор"
            with patch.object(gemini_service, "_GLOSSARY_PATH", str(glossary_path)):
                self.assertEqual(
                    gemini_service.analyze_image_deep(b"image"),
                    "Разбор",
                )

        prompt = self.client.models.generate_content.call_args.kwargs["contents"][0]
        self.assertIn("呪具 — Проклятое орудие", prompt)
        self.assertIn("メカ丸 — Мехамару", prompt)

    def test_text_analysis_uses_template_and_current_categorized_glossary(self):
        with tempfile.TemporaryDirectory() as directory:
            glossary_path = Path(directory) / "glossary.json"
            glossary_path.write_text(
                json.dumps(
                    {
                        "Арсенал": {"呪具": "Проклятое орудие"},
                        "Персонажи": {"虎杖": "Итадори"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.client.models.generate_content.return_value.text = "Разбор"
            with patch.object(gemini_service, "_GLOSSARY_PATH", str(glossary_path)):
                self.assertEqual(
                    gemini_service.analyze_text_deep("  虎杖は呪具を持つ。  "),
                    "Разбор",
                )

        contents = self.client.models.generate_content.call_args.kwargs["contents"]
        prompt = contents[0]
        self.assertEqual(contents[1], "虎杖は呪具を持つ。")
        for heading in ("Оригинал", "Перевод", "Словарь", "Грамматика"):
            self.assertIn(f"\n{heading}\n", prompt)
        self.assertIn("Глоссарий (только если есть совпадения)", prompt)
        self.assertIn("呪具 — Проклятое орудие", prompt)
        self.assertIn("система Хепбёрна", prompt)
        self.assertIn("ровно в 2–4 предложениях", prompt)

    def test_deep_analysis_image_prompt_describes_scan_specific_furigana(self):
        self.client.models.generate_content.return_value.text = "Разбор"

        gemini_service.analyze_image_deep(b"\x89PNG\r\n\x1a\nimage")

        contents = self.client.models.generate_content.call_args.kwargs["contents"]
        self.assertIsInstance(contents[1], gemini_service.types.Part)
        self.assertIn("нестандартная авторская фуригана катаканой", contents[0])

    def test_configured_proxy_is_applied_before_gemini_client_creation(self):
        proxy_url = "http://proxy.server:3128"
        with (
            patch.object(gemini_service, "_CLIENT", None),
            patch.object(gemini_service, "PROXY_URL", proxy_url),
            patch.object(gemini_service, "GEMINI_API_KEY", "test-key"),
            patch.dict(os.environ),
            patch("gemini_service.genai.Client") as client_factory,
        ):
            gemini_service._get_client()

            self.assertEqual(os.environ["HTTP_PROXY"], proxy_url)
            self.assertEqual(os.environ["HTTPS_PROXY"], proxy_url)
            client_factory.assert_called_once_with(api_key="test-key")


class CategorizedGlossaryTests(unittest.TestCase):
    def test_all_original_terms_are_in_the_two_initial_categories(self):
        glossary = bot.get_glossary()
        self.assertEqual(set(glossary), {"Арсенал", "Персонажи"})
        self.assertEqual(sum(len(terms) for terms in glossary.values()), 244)
        all_terms = [
            term for terms in glossary.values() for term in terms
        ]
        self.assertEqual(len(set(all_terms)), 244)
        self.assertIn("呪具", glossary["Арсенал"])
        self.assertIn("覚醒", glossary["Арсенал"])
        self.assertIn("メカ丸", glossary["Персонажи"])
        self.assertIn("呪いの王", glossary["Персонажи"])
        self.assertIn(
            ("呪具", "Проклятые орудия", "Арсенал"),
            bot._filter_glossary("呪具"),
        )
        self.assertEqual(
            bot._filter_glossary("呪具", "Персонажи"),
            [],
        )

    def test_saving_glossary_keeps_nested_categories(self):
        new_glossary = {"Персонажи": {"虎杖": "Итадори"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "glossary.json"
            with patch.object(bot, "GLOSSARY_PATH", str(path)):
                bot._save_glossary(new_glossary)
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8")),
                    new_glossary,
                )
            bot.reload_glossary()

    def test_build_tool_merges_terms_without_flattening_categories(self):
        merged = build_glossary._merge_categorized_glossary(
            {"Арсенал": {"呪具": "Старый перевод"}, "Персонажи": {}},
            {"呪具": "Новый перевод", "新語": "Новое слово"},
        )
        self.assertEqual(
            merged,
            {
                "Арсенал": {"呪具": "Новый перевод", "新語": "Новое слово"},
                "Персонажи": {},
            },
        )


class BotCommandTests(unittest.TestCase):
    def test_configured_proxy_is_applied_to_telegram_helper(self):
        proxy_url = "http://proxy.server:3128"
        original_proxy = asyncio_helper.proxy
        try:
            with patch.object(bot, "PROXY_URL", proxy_url):
                bot._configure_telegram_proxy()
            self.assertEqual(asyncio_helper.proxy, proxy_url)
        finally:
            asyncio_helper.proxy = original_proxy

    def test_deep_command_accepts_its_username_mention(self):
        self.assertEqual(
            bot._parse_bot_command("/deep@MangaBot", "mangabot"),
            ("deep", ""),
        )

    def test_deep_command_accepts_exact_underscored_telegram_username(self):
        self.assertEqual(
            bot._parse_bot_command("/deep@WorkerChan_bot", "WorkerChan_bot"),
            ("deep", ""),
        )
        self.assertEqual(
            bot._parse_bot_command(
                "/deep@WorkerChan_bot 君には深海の血が",
                "@workerchan_bot",
            ),
            ("deep", "君には深海の血が"),
        )

    def test_deep_command_ignores_zero_width_characters_after_mention(self):
        self.assertEqual(
            bot._parse_bot_command("/deep@WorkerChan_bot\u200b", "WorkerChan_bot"),
            ("deep", ""),
        )

    def test_deep_command_rejects_another_bots_username(self):
        self.assertIsNone(
            bot._parse_bot_command("/deep@OtherBot", "mangabot")
        )

    def test_deep_request_accepts_text_argument_and_bot_mention(self):
        message = SimpleNamespace(
            text="/deep@MangaBot 君にはおそらく深海に暮らす",
            reply_to_message=None,
        )

        self.assertEqual(
            bot._resolve_deep_input(message, "mangabot"),
            ("text", "君にはおそらく深海に暮らす"),
        )

    def test_deep_reply_accepts_underscored_bot_username(self):
        replied_text = SimpleNamespace(
            photo=None,
            document=None,
            media_group_id=None,
            text="呪術師の血が流れている",
            caption=None,
        )
        message = SimpleNamespace(
            text="/deep@WorkerChan_bot",
            reply_to_message=replied_text,
        )

        self.assertEqual(
            bot._resolve_deep_input(message, "WorkerChan_bot"),
            ("text", "呪術師の血が流れている"),
        )

    def test_deep_request_uses_replied_text_and_caption(self):
        for attribute in ("text", "caption"):
            replied = SimpleNamespace(
                photo=None,
                document=None,
                media_group_id=None,
                text=None,
                caption=None,
            )
            setattr(replied, attribute, "  君には深海の血が  ")
            message = SimpleNamespace(text="/deep", reply_to_message=replied)

            self.assertEqual(
                bot._resolve_deep_input(message, "mangabot"),
                ("text", "君には深海の血が"),
            )

    def test_deep_request_prefers_replied_photo_over_text_argument(self):
        replied_photo = SimpleNamespace(
            photo=[SimpleNamespace(file_id="photo-id")],
            document=None,
            media_group_id=None,
        )
        message = SimpleNamespace(
            text="/deep дополнительный текст",
            reply_to_message=replied_photo,
        )

        self.assertEqual(
            bot._resolve_deep_input(message, "mangabot"),
            ("image", replied_photo),
        )

    def test_deep_request_returns_none_without_photo_or_text(self):
        message = SimpleNamespace(text="/deep", reply_to_message=None)

        self.assertIsNone(bot._resolve_deep_input(message, "mangabot"))

    def test_original_mode_detects_bot_mention(self):
        self.assertTrue(
            bot._mentions_bot("переведи это @MangaBot", "mangabot")
        )
        self.assertFalse(
            bot._mentions_bot("переведи это @MangaBotExtra", "mangabot")
        )


class SafeCallTests(unittest.TestCase):
    def test_retries_aiohttp_proxy_error_then_returns_result(self):
        async def run_test():
            operation = AsyncMock(
                side_effect=[aiohttp.ClientError("proxy connection reset"), "ok"]
            )
            with patch.object(bot.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                result = await bot.safe_call(operation, "argument", delay=0.25)

            self.assertEqual(result, "ok")
            self.assertEqual(operation.await_count, 2)
            sleep.assert_awaited_once_with(0.25)

        asyncio.run(run_test())

    def test_retries_request_timeout_exception(self):
        async def run_test():
            operation = AsyncMock(
                side_effect=[RuntimeError("RequestTimeout"), "delivered"]
            )
            with patch.object(bot.asyncio, "sleep", new_callable=AsyncMock):
                result = await bot.safe_call(operation)

            self.assertEqual(result, "delivered")
            self.assertEqual(operation.await_count, 2)

        asyncio.run(run_test())

    def test_non_network_error_is_not_retried(self):
        async def run_test():
            operation = AsyncMock(side_effect=ValueError("invalid payload"))
            with self.assertRaisesRegex(ValueError, "invalid payload"):
                await bot.safe_call(operation)
            operation.assert_awaited_once()

        asyncio.run(run_test())

    def test_timeout_constants_are_configured(self):
        self.assertEqual(asyncio_helper.REQUEST_TIMEOUT, 30)
        self.assertEqual(asyncio_helper.READ_TIMEOUT, 30)


if __name__ == "__main__":
    unittest.main()
