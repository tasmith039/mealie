"""The recipe index: its mapping, a recipe as a record, and the queries."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import blake2b
from typing import Any
from uuid import UUID

from text_unidecode import unidecode

from mealie.schema.response.query_search import SearchFilter

INDEX = "mealie-recipes-v2"
"""Increase the number when the mapping or the record changes. Mealie then builds the new index."""

OLD_INDEXES = ["mealie-recipes-v1"]
"""Mealie deletes these when the new index is complete."""

MAX_WINDOW = 10_000
"""The highest `from` + `size` that a search accepts."""

FUZZY_BELOW = 10
"""Forgive typos only when the exact words find fewer recipes than this."""

_TEXT = {"type": "text", "fields": {"stem": {"type": "text", "analyzer": "english"}}}
MAPPING: dict[str, Any] = {
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "group_id": {"type": "keyword"},
            "user_id": {"type": "keyword"},
            "tag_ids": {"type": "keyword"},
            "category_ids": {"type": "keyword"},
            "tool_ids": {"type": "keyword"},
            "version": {"type": "keyword"},
            "name": _TEXT,
            "description": _TEXT,
            "ingredients": _TEXT,
        },
    }
}

_FIELDS = ["name^6", "name.stem^4", "ingredients", "ingredients.stem^0.8", "description", "description.stem^0.5"]
_PREFIX_FIELDS = ["name^3", "ingredients^0.5"]


@dataclass(slots=True)
class Organizers:
    tag_ids: list[UUID] = field(default_factory=list)
    category_ids: list[UUID] = field(default_factory=list)
    tool_ids: list[UUID] = field(default_factory=list)


def version(update_at: datetime | None, user_id: UUID | None, organizers: Organizers) -> str:
    """Different when the record is. A merge of two tags changes the tags of a recipe, but not its `update_at`."""
    ids = [user_id, *sorted(organizers.tag_ids), None]
    ids += [*sorted(organizers.category_ids), None, *sorted(organizers.tool_ids)]
    digest = blake2b(b"".join(id_.bytes if id_ else b"|" for id_ in ids), digest_size=8).hexdigest()
    return f"{update_at.isoformat() if update_at else ''} {digest}"


def to_record(
    group_id: UUID,
    user_id: UUID | None,
    update_at: datetime | None,
    name: str | None,
    description: str | None,
    ingredients: list[str],
    organizers: Organizers,
) -> dict[str, Any]:
    return {
        "group_id": str(group_id),
        "user_id": str(user_id),
        "tag_ids": [str(id_) for id_ in organizers.tag_ids],
        "category_ids": [str(id_) for id_ in organizers.category_ids],
        "tool_ids": [str(id_) for id_ in organizers.tool_ids],
        "version": version(update_at, user_id, organizers),
        "name": unidecode(name or ""),
        "description": unidecode(description or ""),
        "ingredients": [unidecode(text) for text in ingredients],
    }


def _all_words_in_name(words: list[str], field: str, boost: int, **options: Any) -> dict[str, Any]:
    return {"match": {field: {"query": " ".join(words), "operator": "and", "boost": boost, **options}}}


def with_filters(query: dict[str, Any], filters: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return {"bool": {**query["bool"], "filter": [*query["bool"]["filter"], *filters]}}


def build_queries(search: str, group_id: UUID | str | None) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The query for the exact words and the one that forgives typos, or None if there are no words to find."""

    normalized = SearchFilter._normalize_search(search, True)
    words = [word for word in SearchFilter._build_search_list(normalized) if any(c.isalnum() for c in word)]
    if not words:
        return None

    filters = [{"term": {"group_id": str(group_id)}}] if group_id else []

    def phrase(word: str) -> dict[str, Any]:
        return {"multi_match": {"query": word, "type": "phrase", "fields": _FIELDS}}

    exact: list[dict[str, Any]] = [
        phrase(word) if " " in word else {"multi_match": {"query": word, "fields": _FIELDS}} for word in words
    ]
    typo = {"fuzziness": "AUTO", "prefix_length": 1}
    fuzzy = [
        phrase(word) if " " in word else {"multi_match": {"query": word, "fields": _FIELDS, **typo}} for word in words
    ]

    # The last word can be unfinished, unless it is in quotes
    if " " not in words[-1] and not normalized.endswith(('"', "'")):
        unfinished: dict[str, Any] = {"query": words[-1], "type": "phrase_prefix", "fields": _PREFIX_FIELDS}
        exact[-1] = {"dis_max": {"queries": [exact[-1], {"multi_match": unfinished}]}}
        # A low boost, because a rare typo in a recipe scores higher than the correct word
        fuzzy[-1] = {"dis_max": {"queries": [fuzzy[-1], {"multi_match": {**unfinished, "boost": 0.05}}]}}

    return (
        {
            "bool": {
                "filter": filters,
                "must": exact,
                "should": [
                    {"match_phrase": {"name": {"query": " ".join(words), "boost": 4}}},
                    _all_words_in_name(words, "name.stem", 6),
                ],
            }
        },
        {"bool": {"filter": filters, "must": fuzzy, "should": [_all_words_in_name(words, "name", 6, **typo)]}},
    )
