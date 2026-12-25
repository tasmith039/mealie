import queue
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from itertools import batched
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.orm import ORMExecuteState, Session

from mealie.db.db_setup import session_context
from mealie.db.models.recipe.category import recipes_to_categories
from mealie.db.models.recipe.ingredient import RecipeIngredientModel
from mealie.db.models.recipe.recipe import RecipeModel
from mealie.db.models.recipe.tag import recipes_to_tags
from mealie.db.models.recipe.tool import recipes_to_tools
from mealie.services._base_service import BaseService

from . import recipe_index
from .client import IndexMissing, SearchUnavailable, SpeirClient
from .filters import IndexQuery
from .recipe_index import Organizers

_CHANGED = "search_changed_recipes"
_COMPARE = "search_compare_recipes"
_ORGANIZER_TABLES = (recipes_to_tags, recipes_to_categories, recipes_to_tools)


class RecipeIndexer(BaseService):
    """
    Searches recipes in Speir, and keeps its index equal to the database.

    One background thread does all the writes. It gets the ids of changed recipes after each commit, and
    compares the full index with the database at startup, each hour, and after a failure.
    """

    RETRY_AFTER = 30.0
    COMPARE_EVERY = 3600.0
    BATCH = 500

    def __init__(self, client: SpeirClient) -> None:
        super().__init__()
        self.client = client
        self._changed: queue.SimpleQueue[set[UUID] | None] = queue.SimpleQueue()
        self._unsaved: set[UUID] = set()
        self._compared = False
        self._available = True
        self._skip_until = 0.0
        self._compare_at = 0.0
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Search

    @property
    def ready(self) -> bool:
        return self._compared and time.monotonic() >= self._skip_until

    def search_page(
        self, search: str, group_id: UUID | str | None, offset: int, limit: int, filters: list[IndexQuery]
    ) -> tuple[list[UUID], int] | None:
        """One page of recipe ids, best match first, and the total. None means that the caller must use SQL."""

        if not self.ready or offset + limit > recipe_index.MAX_WINDOW:
            return None
        if (queries := recipe_index.build_queries(search, group_id)) is None:
            return None

        body = {"from": offset, "size": limit, "_source": False, "track_total_hits": True}
        try:
            hits = self._search_exact_then_fuzzy(queries, body, filters)[1]
        except SearchUnavailable as e:
            self._failed(e)
            return None
        return [UUID(hit["_id"]) for hit in hits["hits"]], hits["total"]["value"]

    def search_all(
        self, search: str, group_id: UUID | str | None, filters: list[IndexQuery] | None = None
    ) -> list[UUID] | None:
        """All matching recipe ids, best match first. None means that the caller must use SQL."""

        if not self.ready or (queries := recipe_index.build_queries(search, group_id)) is None:
            return None

        body = {
            "size": recipe_index.MAX_WINDOW,
            "_source": False,
            "track_total_hits": True,
            "sort": ["_score", {"_doc": "asc"}],
        }
        try:
            query, page = self._search_exact_then_fuzzy(queries, body, filters or [])
            hits = page["hits"]
            while len(page["hits"]) == recipe_index.MAX_WINDOW:
                body["search_after"] = page["hits"][-1]["sort"]
                page = self.client.search(recipe_index.INDEX, {**body, "query": query})
                hits += page["hits"]
        except SearchUnavailable as e:
            self._failed(e)
            return None
        # An edit between two pages can move a recipe, so the same id can come back twice
        return list(dict.fromkeys(UUID(hit["_id"]) for hit in hits))

    def _search_exact_then_fuzzy(
        self, queries: tuple[dict, dict], body: dict, filters: list[IndexQuery]
    ) -> tuple[dict, dict]:
        exact, fuzzy = (recipe_index.with_filters(query, filters) for query in queries)
        hits = self.client.search(recipe_index.INDEX, {**body, "query": exact})
        found = hits["total"]["value"]
        if found < recipe_index.FUZZY_BELOW and filters:
            # Words that many recipes have are not a typo, also if few of those recipes pass the filters
            count = {"size": 0, "track_total_hits": recipe_index.FUZZY_BELOW, "query": queries[0]}
            found = self.client.search(recipe_index.INDEX, count)["total"]["value"]
        if found >= recipe_index.FUZZY_BELOW:
            return exact, hits
        return fuzzy, self.client.search(recipe_index.INDEX, {**body, "query": fuzzy})

    def _failed(self, error: SearchUnavailable) -> None:
        self._skip_speir(error)
        self.request_compare()

    def _skip_speir(self, error: SearchUnavailable) -> None:
        if isinstance(error, IndexMissing):
            self._compared = False
        self._skip_until = time.monotonic() + self.RETRY_AFTER
        if self._available:
            self._available = False
            self.logger.warning(f"Speir is not available, recipe search uses the database: {error}")

    # ------------------------------------------------------------------
    # Index

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="recipe-indexer", daemon=True)
            self._thread.start()

    def recipes_changed(self, ids: Iterable[UUID]) -> None:
        self._changed.put(set(ids))

    def request_compare(self) -> None:
        self._changed.put(None)

    def rebuild_after_restore(self) -> None:
        """Uses the database for searches until the index is equal to the restored recipes."""
        self._compared = False
        self.request_compare()

    def _run(self) -> None:
        while True:
            try:
                self._run_once()
            except Exception as e:
                self._compare_at = time.monotonic() + self.RETRY_AFTER
                if isinstance(e, SearchUnavailable):
                    self._skip_speir(e)
                else:
                    self.logger.exception("Recipe index update failed")

    def _run_once(self) -> None:
        wait = self._compare_at - time.monotonic()
        if wait <= 0:
            self.compare()
            self._compare_at = time.monotonic() + self.COMPARE_EVERY
            return

        try:
            changed = [self._changed.get(timeout=wait)]
        except queue.Empty:
            return
        while not self._changed.empty():
            changed.append(self._changed.get())

        self._unsaved.update(*(ids for ids in changed if ids))
        # After a failure, the next compare saves these
        if self._unsaved and time.monotonic() >= self._skip_until:
            self.index_recipes(self._unsaved)
            self._unsaved = set()
        if None in changed:
            # Searches and writes skip Speir for a while after a failure, so the compare waits too
            self._compare_at = min(self._compare_at, max(time.monotonic(), self._skip_until))

    def compare(self) -> None:
        """Finds the recipes that differ between the index and the database, and updates the index."""

        if not self.client.index_exists(recipe_index.INDEX):
            self._compared = False
            self.client.create_index(recipe_index.INDEX, recipe_index.MAPPING)

        # Read the index first: a recipe that is then missing from the database is a deleted recipe
        self.client.refresh(recipe_index.INDEX)
        indexed = self._indexed_versions()
        with session_context() as session:
            organizers = self._organizers(session)
            rows = session.execute(
                sa.select(RecipeModel.id, RecipeModel.update_at, RecipeModel.user_id).where(
                    RecipeModel.household_id.is_not(None)
                )
            )
            stored = {
                id_: recipe_index.version(update_at, user_id, organizers[id_]) for id_, update_at, user_id in rows
            }

        different = {id_ for id_, version in stored.items() if indexed.get(id_) != version}
        different |= indexed.keys() - stored.keys()
        different |= self._unsaved
        if different:
            self.logger.info(f"Recipe index: {len(different)} of {len(stored)} recipes to update")
            self.index_recipes(different)
            self.client.refresh(recipe_index.INDEX)
        self._unsaved = set()

        if not self._compared:
            for old_index in recipe_index.OLD_INDEXES:
                self.client.delete_index(old_index)
        if not self._compared or not self._available:
            self.logger.info(f"Recipe search uses Speir, {len(stored)} recipes")
        self._compared = True
        self._available = True
        self._skip_until = 0.0

    def _indexed_versions(self) -> dict[UUID, str]:
        versions: dict[UUID, str] = {}
        body = {
            "size": recipe_index.MAX_WINDOW,
            "_source": ["version"],
            "query": {"match_all": {}},
            "sort": [{"_doc": "asc"}],
        }
        while True:
            hits = self.client.search(recipe_index.INDEX, body, timeout=SpeirClient.WRITE_TIMEOUT)["hits"]
            versions.update((UUID(hit["_id"]), hit["_source"]["version"]) for hit in hits)
            if len(hits) < recipe_index.MAX_WINDOW:
                return versions
            body["search_after"] = hits[-1]["sort"]

    def index_recipes(self, ids: Iterable[UUID]) -> None:
        """Copies these recipes from the database to the index, and removes the ones that are gone."""

        with session_context() as session:
            for batch in batched(ids, self.BATCH, strict=False):
                records = self._records(session, batch)
                self.client.bulk(
                    recipe_index.INDEX, records, deleted=[str(id_) for id_ in batch if str(id_) not in records]
                )

    @staticmethod
    def _organizers(session: Session, ids: Iterable[UUID] | None = None) -> defaultdict[UUID, Organizers]:
        """The tags, categories and tools of these recipes, or of all recipes"""
        organizers: defaultdict[UUID, Organizers] = defaultdict(Organizers)
        for table, column, field in (
            (recipes_to_tags, recipes_to_tags.c.tag_id, "tag_ids"),
            (recipes_to_categories, recipes_to_categories.c.category_id, "category_ids"),
            (recipes_to_tools, recipes_to_tools.c.tool_id, "tool_ids"),
        ):
            query = sa.select(table.c.recipe_id, column)
            if ids is not None:
                query = query.where(table.c.recipe_id.in_(ids))
            for recipe_id, organizer_id in session.execute(query):
                getattr(organizers[recipe_id], field).append(organizer_id)
        return organizers

    @classmethod
    def _records(cls, session: Session, ids: Iterable[UUID]) -> dict[str, dict]:
        ingredients: defaultdict[UUID, list[str]] = defaultdict(list)
        lines = session.execute(
            sa.select(
                RecipeIngredientModel.recipe_id, RecipeIngredientModel.note, RecipeIngredientModel.original_text
            ).where(RecipeIngredientModel.recipe_id.in_(ids))
        )
        for recipe_id, *texts in lines:
            ingredients[recipe_id] += [text for text in dict.fromkeys(texts) if text]

        organizers = cls._organizers(session, ids)
        recipes = session.execute(
            sa.select(
                RecipeModel.id,
                RecipeModel.group_id,
                RecipeModel.user_id,
                RecipeModel.update_at,
                RecipeModel.name,
                RecipeModel.description,
            ).where(RecipeModel.id.in_(ids), RecipeModel.household_id.is_not(None))
        )
        return {
            str(id_): recipe_index.to_record(
                group_id, user_id, update_at, name, description, ingredients[id_], organizers[id_]
            )
            for id_, group_id, user_id, update_at, name, description in recipes
        }


@lru_cache(maxsize=1)
def get_recipe_indexer() -> RecipeIndexer | None:
    """The indexer of this process, or None if SPEIR_URL is not set."""

    from mealie.core.config import get_app_settings

    settings = get_app_settings()
    if not settings.SPEIR_URL:
        return None
    return RecipeIndexer(SpeirClient(settings.SPEIR_URL, settings.SPEIR_USERNAME, settings.SPEIR_PASSWORD))


# ----------------------------------------------------------------------
# Session events


def _collect_changed_recipes(session: Session, _flush_context: object = None, _instances: object = None) -> None:
    if get_recipe_indexer() is None:
        return

    ids: set[UUID] = session.info.setdefault(_CHANGED, set())
    for obj in (*session.new, *session.dirty, *session.deleted):
        if isinstance(obj, RecipeModel):
            ids.add(obj.id)
        elif isinstance(obj, RecipeIngredientModel):
            ids.add(obj.recipe_id)
    ids.discard(None)  # type: ignore[arg-type]


def _find_organizer_statements(state: ORMExecuteState) -> None:
    """A merge of two tags moves the recipes with one statement, which does not say which recipes"""
    if state.statement.is_dml and getattr(state.statement, "table", None) in _ORGANIZER_TABLES:
        state.session.info[_COMPARE] = True


def _send_changed_recipes(session: Session) -> None:
    # The release of a savepoint also calls this, before other sessions can read the changes
    if session.in_nested_transaction():
        return
    ids = session.info.pop(_CHANGED, None)
    compare = session.info.pop(_COMPARE, False)
    if (ids or compare) and (indexer := get_recipe_indexer()):
        if ids:
            indexer.recipes_changed(ids)
        if compare:
            indexer.request_compare()


def _forget_changed_recipes(session: Session) -> None:
    if not session.in_nested_transaction():
        session.info.pop(_CHANGED, None)
        session.info.pop(_COMPARE, None)


event.listen(Session, "do_orm_execute", _find_organizer_statements)
event.listen(Session, "after_flush", _collect_changed_recipes)
event.listen(Session, "after_commit", _send_changed_recipes)
event.listen(Session, "after_rollback", _forget_changed_recipes)
