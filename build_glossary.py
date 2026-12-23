"""Build a Japanese-to-Russian glossary from a Telegraph article."""

import argparse
from html.parser import HTMLParser
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen


_BLOCK_TAGS = {
    "article",
    "blockquote",
    "br",
    "div",
    "h1",
    "h2",
    "h3",
    "li",
    "ol",
    "p",
    "pre",
    "section",
    "ul",
}
_PAIR_PATTERN = re.compile(r"([^()\[\]\r\n]+?)\s*[\[(]([^()\[\]\r\n]+)[)\]]")
_JAPANESE_PATTERN = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


class _ArticleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.article_depth = 0
        self.article_found = False
        self.parts = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "article":
            self.article_found = True
            self.article_depth += 1
        if self.article_depth and tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.article_depth and tag in _BLOCK_TAGS:
            self.parts.append("\n")
        if tag == "article" and self.article_depth:
            self.article_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.article_depth:
            self.parts.append(data)


def _extract_glossary(html: str) -> dict[str, str]:
    parser = _ArticleTextParser()
    parser.feed(html)
    if not parser.article_found:
        raise ValueError("На странице не найден тег <article>.")

    glossary = {}
    article_text = "".join(parser.parts)
    for line in article_text.splitlines():
        for match in _PAIR_PATTERN.finditer(line):
            translation = match.group(1).strip(" \t•・-–—:：")
            japanese = match.group(2).strip()
            if translation and _JAPANESE_PATTERN.search(japanese):
                glossary[japanese] = translation
    return glossary


def _download_html(url: str) -> str:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset)


def _merge_categorized_glossary(
    existing: dict[str, dict[str, str]],
    additions: dict[str, str],
) -> dict[str, dict[str, str]]:
    if not isinstance(existing, dict) or not all(
        isinstance(category, str)
        and isinstance(terms, dict)
        and all(
            isinstance(term, str) and isinstance(translation, str)
            for term, translation in terms.items()
        )
        for category, terms in existing.items()
    ):
        raise ValueError(
            "Файл jjk_glossary.json должен содержать категории со строковыми парами."
        )

    merged = {category: dict(terms) for category, terms in existing.items()}
    for term, translation in additions.items():
        matching_categories = [
            category for category, terms in merged.items() if term in terms
        ]
        if matching_categories:
            for category in matching_categories:
                merged[category][term] = translation
        else:
            merged.setdefault("Арсенал", {})[term] = translation
    return merged


def main() -> None:
    argument_parser = argparse.ArgumentParser(
        description="Скачивает статью Telegraph и сохраняет японско-русский глоссарий."
    )
    argument_parser.add_argument("url", help="URL страницы Telegraph")
    args = argument_parser.parse_args()

    additions = _extract_glossary(_download_html(args.url))
    output_path = Path(__file__).resolve().with_name("jjk_glossary.json")
    with output_path.open(encoding="utf-8") as glossary_file:
        existing = json.load(glossary_file)
    glossary = _merge_categorized_glossary(existing, additions)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(glossary, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")

    print(
        "Обновлено пар: "
        f"{sum(len(terms) for terms in glossary.values())} -> {output_path}"
    )


if __name__ == "__main__":
    main()
