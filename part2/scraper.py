"""Extracción, limpieza y consulta por secciones de una página web pública."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup

DEFAULT_SOURCE_URL = "https://es.wikipedia.org/wiki/Inteligencia_artificial"
INTRO_SECTION_NAME = "Introducción"

HEADERS = {
    "User-Agent": (
        "RetoAIGTalentBot/1.0 "
        "(https://github.com/reto-ai-gtalent; educational support bot)"
    )
}

NOISE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "header",
    "footer",
    "nav",
    "aside",
    "sup.reference",
    ".mw-editsection",
    ".navbox",
    ".reflist",
    ".references",
    ".toc",
    ".hatnote",
    ".noprint",
]

STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en",
    "y", "o", "a", "que", "es", "son", "se", "por", "para", "con", "su", "sus",
    "al", "lo", "como", "mas", "pero", "si", "no", "sobre", "entre", "cual",
    "cuales", "que", "quien", "quienes", "donde", "cuando", "segun", "articulo",
    "fuente", "pagina", "menciona", "dice",
}


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", without_accents)


@dataclass
class WebSource:
    url: str
    title: str
    sections: dict[str, str]

    @property
    def total_chars(self) -> int:
        return sum(len(body) for body in self.sections.values())

    def intro_excerpt(self, max_chars: int = 5_000) -> str:
        intro = self.sections.get(INTRO_SECTION_NAME, "")
        if not intro and self.sections:
            intro = next(iter(self.sections.values()))
        if len(intro) > max_chars:
            return intro[:max_chars].rsplit(" ", 1)[0] + "..."
        return intro

    def list_sections(self) -> list[str]:
        return list(self.sections.keys())

    def get_section(self, section_title: str, max_chars: int = 8_000) -> str:
        target = _normalize(section_title).strip()
        for name, body in self.sections.items():
            if _normalize(name).strip() == target:
                return f"## {name}\n{body[:max_chars]}"
        for name, body in self.sections.items():
            if target and target in _normalize(name):
                return f"## {name}\n{body[:max_chars]}"
        return f"No se encontró ninguna sección llamada '{section_title}'."

    def search_sections(self, query: str, max_results: int = 3, max_chars: int = 10_000) -> str:
        tokens = [
            tok for tok in _normalize(query).split()
            if len(tok) >= 3 and tok not in STOPWORDS_ES
        ]
        if not tokens:
            tokens = [tok for tok in _normalize(query).split() if tok]

        scored: list[tuple[int, str, str]] = []
        for name, body in self.sections.items():
            norm_name = _normalize(name)
            norm_body = _normalize(body)
            score = sum(norm_name.count(tok) * 5 + norm_body.count(tok) for tok in tokens)
            if score > 0:
                scored.append((score, name, body))

        if not scored:
            return "No se encontraron coincidencias en la fuente para esa consulta."

        scored.sort(key=lambda item: item[0], reverse=True)
        chunks: list[str] = []
        used = 0
        for _, name, body in scored[:max_results]:
            remaining = max_chars - used
            if remaining <= 200:
                break
            excerpt = body[:remaining]
            chunks.append(f"## {name}\n{excerpt}")
            used += len(excerpt)

        return "\n\n".join(chunks)


def fetch_web_source(url: str = DEFAULT_SOURCE_URL, timeout: int = 20) -> WebSource:
    """Descarga una web pública, limpia el HTML y devuelve un objeto WebSource por secciones."""
    response = requests.get(url, headers=HEADERS, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url

    content_root = (
        soup.select_one("#mw-content-text .mw-parser-output")
        or soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    for selector in NOISE_SELECTORS:
        for element in content_root.select(selector):
            element.decompose()

    sections_lists: dict[str, list[str]] = {INTRO_SECTION_NAME: []}
    current_section = INTRO_SECTION_NAME

    for tag in content_root.find_all(["h1", "h2", "h3", "p", "li"]):
        text = tag.get_text(" ", strip=True)
        text = re.sub(
            r"\[\s*(?:\d+|cita requerida|nota \d+)\s*\]", "", text, flags=re.IGNORECASE
        )
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue

        if tag.name in {"h1", "h2", "h3"}:
            if text.lower() in {"véase también", "referencias", "bibliografía", "enlaces externos"}:
                break
            current_section = text
            sections_lists.setdefault(current_section, [])
        else:
            if len(text) < 20:
                continue
            sections_lists.setdefault(current_section, []).append(text)

    sections = {
        name: "\n".join(paragraphs).strip()
        for name, paragraphs in sections_lists.items()
        if paragraphs
    }

    if not sections:
        raise ValueError(f"No se pudo extraer contenido útil desde {url}")

    return WebSource(url=url, title=title, sections=sections)
