"""Normalized document format shared by every extractor."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Section(BaseModel):
    heading: str
    level: int
    text: str


class Reference(BaseModel):
    raw: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None


class Quality(BaseModel):
    chars: int
    words: int
    sections: int
    math_spans: int
    garbled_ratio: float  # share of replacement / control / private-use chars
    flags: list[str] = Field(default_factory=list)


class Document(BaseModel):
    id: str
    title: str
    authors: list[str]
    thread: str
    venue_year: str
    source_type: str
    source_url: str
    input_format: str  # latex | arxiv-html | pdf | web | markdown
    extractor: str
    extractor_version: str
    markdown: str
    sections: list[Section]
    references: list[Reference] = Field(default_factory=list)
    quality: Quality
    content_sha256: str
    raw_sha256: str
