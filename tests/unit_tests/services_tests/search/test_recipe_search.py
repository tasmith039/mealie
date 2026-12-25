"""
Recipe search with Speir. The tests with the `speir` fixture need a server:

    docker run --rm -p 9200:9200 ghcr.io/tasmith039/speir
    SPEIR_TEST_URL=http://localhost:9200 mise run py:test -- tests/unit_tests/services_tests/search
"""

import json
import os
import time
from collections.abc import Generator
from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa

from mealie.db.models.recipe.recipe import RecipeModel
from mealie.repos import repository_recipes
from mealie.repos.all_repositories import get_repositories
from mealie.schema.cookbook.cookbook import CookBookCreate, CookBookSave
from mealie.schema.recipe import RecipeIngredient, TagSave
from mealie.schema.recipe.recipe import RecipeDraft, RecipeOut
from mealie.schema.response import PaginationQuery
from mealie.services.search import indexer as indexer_module
from mealie.services.search import recipe_index
from mealie.services.search.client import SearchUnavailable, SpeirClient
from mealie.services.search.indexer import RecipeIndexer
from tests.utils.factories import random_string
from tests.utils.fixture_schemas import TestUser


def use_indexer(monkeypatch: pytest.MonkeyPatch, indexer: RecipeIndexer) -> None:
    monkeypatch.setattr(repository_recipes, "get_recipe_indexer", lambda: indexer)
    monkeypatch.setattr(indexer_module, "get_recipe_indexer", lambda: indexer)


def drain(indexer: RecipeIndexer) -> None:
    """Does the work of the background thread, and makes the result visible to searches"""
    while not indexer._changed.empty():
        indexer._run_once()
    indexer.client.refresh(recipe_index.INDEX)


@pytest.fixture()
def speir(monkeypatch: pytest.MonkeyPatch) -> Generator[RecipeIndexer]:
    if not (url := os.environ.get("SPEIR_TEST_URL")):
        pytest.skip("SPEIR_TEST_URL is not set")

    monkeypatch.setattr(recipe_index, "INDEX", f"mealie-test-{uuid4().hex}")
    indexer = RecipeIndexer(SpeirClient(url, "elastic"))
    use_indexer(monkeypatch, indexer)
    indexer._run_once()
    assert indexer.ready
    yield indexer
    httpx.delete(f"{url}/{recipe_index.INDEX}")
    indexer.client._http.close()


def create(user: TestUser, name: str, *ingredients: str, **data) -> RecipeOut:
    return user.repos.recipes.create(
        RecipeDraft(
            name=name,
            group_id=user.group_id,
            user_id=user.user_id,
            recipe_ingredient=[RecipeIngredient(note=note) for note in ingredients],
            **data,
        )
    )


def names(user: TestUser, search: str, per_page: int = 50, page: int = 1, **kwargs) -> list[str | None]:
    query = PaginationQuery(page=page, per_page=per_page, query_filter=kwargs.pop("query_filter", None))
    return [recipe.name for recipe in user.repos.recipes.page_all(query, search=search, **kwargs).items]


# ----------------------------------------------------------------------
# Without a server


@pytest.mark.parametrize("search", ["", "  ", "&", "-- !", "'", '""'])
def test_search_without_words_has_no_query(search: str):
    assert recipe_index.build_queries(search, uuid4()) is None


def test_query_words():
    def musts(search: str) -> list[dict]:
        queries = recipe_index.build_queries(search, None)
        assert queries
        return queries[0]["bool"]["must"]

    first, last = musts("Crème & Brûlée")
    assert first["multi_match"]["query"] == "creme"
    assert [q["multi_match"]["query"] for q in last["dis_max"]["queries"]] == ["brulee", "brulee"]

    phrase, word = musts('"lemon tart" easy')
    assert (phrase["multi_match"]["type"], phrase["multi_match"]["query"]) == ("phrase", "lemon tart")
    assert "dis_max" in word
    # Quotes mean that the word is complete
    assert "dis_max" not in musts('"tart"')[0]


def test_query_always_has_the_group():
    group_id = uuid4()
    queries = recipe_index.build_queries("soup", group_id)
    assert queries
    for query in queries:
        assert query["bool"]["filter"] == [{"term": {"group_id": str(group_id)}}]


def fake_indexer(handler) -> RecipeIndexer:
    client = SpeirClient("http://speir.test", "elastic")
    client._http = httpx.Client(base_url="http://speir.test", transport=httpx.MockTransport(handler))
    indexer = RecipeIndexer(client)
    indexer._compared = True
    return indexer


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused")


@pytest.mark.parametrize(
    "handler, still_compared",
    [
        (_refuse, True),
        (lambda _: httpx.Response(500, text="broken"), True),
        (lambda _: httpx.Response(200, text="not json"), True),
        (lambda _: httpx.Response(404, json={"error": {"type": "index_not_found_exception"}}), False),
    ],
    ids=["refused", "error", "not_json", "index_missing"],
)
def test_search_uses_the_database_when_speir_fails(
    unique_user: TestUser, monkeypatch: pytest.MonkeyPatch, handler, still_compared: bool
):
    calls = 0

    def count_calls(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return handler(request)

    name = random_string()
    create(unique_user, name)
    indexer = fake_indexer(count_calls)
    use_indexer(monkeypatch, indexer)

    assert name in names(unique_user, name)
    assert name in names(unique_user, name, query_filter='name <> "x"')
    # The second search does not wait for a server that just failed
    assert calls == 1
    assert indexer._compared is still_compared


def test_search_uses_the_database_until_the_first_compare(unique_user: TestUser, monkeypatch: pytest.MonkeyPatch):
    indexer = fake_indexer(_refuse)
    indexer._compared = False
    use_indexer(monkeypatch, indexer)
    name = random_string()
    create(unique_user, name)
    assert name in names(unique_user, name)
    assert indexer._available, "no search was sent"


def test_only_committed_changes_are_sent(unique_user: TestUser, monkeypatch: pytest.MonkeyPatch):
    recipe = create(unique_user, random_string())
    indexer = fake_indexer(_refuse)
    use_indexer(monkeypatch, indexer)
    session = unique_user.repos.session
    model = session.get(RecipeModel, recipe.id)
    assert model

    model.description = "rolled back"
    session.flush()
    session.rollback()
    assert indexer._changed.empty()

    with session.begin_nested():
        model.description = "in a savepoint"
    assert indexer._changed.empty()
    session.commit()
    assert indexer._changed.get_nowait() == {recipe.id}

    session.delete(model)
    session.commit()
    assert indexer._changed.get_nowait() == {recipe.id}


def test_failed_write_is_kept_for_the_next_compare(monkeypatch: pytest.MonkeyPatch):
    indexer = fake_indexer(_refuse)
    indexer._compare_at = time.monotonic() + 60
    id_ = uuid4()
    indexer.recipes_changed({id_})
    with pytest.raises(SearchUnavailable):
        indexer._run_once()
    assert indexer._unsaved == {id_}


def test_bulk_reports_failed_records():
    def handler(request: httpx.Request) -> httpx.Response:
        assert [json.loads(line) for line in request.content.splitlines()][-1] == {"delete": {"_id": "b"}}
        return httpx.Response(200, json={"items": [{"index": {"status": 400, "error": "bad"}}]})

    with pytest.raises(SearchUnavailable, match="1 records failed"):
        fake_indexer(handler).client.bulk("i", {"a": {}}, ["b"])


# ----------------------------------------------------------------------
# With a server


def test_changes_can_be_found(speir: RecipeIndexer, unique_user: TestUser):
    recipe = create(unique_user, "Lemon Tart", "3 large lemons", description="Très bon")
    drain(speir)
    for search in ["lemon tart", "tart lemon", "lemo", "bon", "large", "lemmon", '"lemon tart"', "Lemon-Tart!"]:
        assert names(unique_user, search) == ["Lemon Tart"], search
    assert names(unique_user, "lemon chicken") == []

    recipe.name = "Orange Cake"
    recipe.recipe_ingredient = [RecipeIngredient(note="oranges")]
    unique_user.repos.recipes.update(recipe.slug, recipe)
    drain(speir)
    assert names(unique_user, "lemon") == []
    assert names(unique_user, "orange") == ["Orange Cake"]

    unique_user.repos.recipes.delete(recipe.id, "id")
    drain(speir)
    assert speir.search_all("orange", unique_user.group_id) == []


def test_few_matches_keep_unfinished_words_and_forgive_typos(speir: RecipeIndexer, unique_user: TestUser):
    create(unique_user, "Shakshuka")
    create(unique_user, "Green Shakshuka")
    create(unique_user, "Brocolli Bake")
    for i in range(5):
        create(unique_user, f"Broccoli Bake {i}")
    drain(speir)
    assert names(unique_user, "shaks") == ["Shakshuka", "Green Shakshuka"]
    assert names(unique_user, "green shaks") == ["Green Shakshuka"]
    assert len(names(unique_user, "brocolli")) == 6


def test_filters_give_the_same_recipes_as_sql(speir: RecipeIndexer, unique_user: TestUser):
    repos = unique_user.repos
    tag = repos.tags.create(TagSave(name=random_string(), group_id=unique_user.group_id))
    for i in range(30):
        create(unique_user, f"Soup {i}", "salt", tags=[tag] if i % 3 == 0 else [], description="a" if i % 2 else "b")
    drain(speir)

    tagged = {f"Soup {i}" for i in range(0, 30, 3)}
    assert set(names(unique_user, "soup", tags=[tag.id])) == tagged
    assert set(names(unique_user, "soup", query_filter=f'tags.id IN ["{tag.id}"]')) == tagged
    assert set(names(unique_user, "soup", query_filter='description = "a"')) == {f"Soup {i}" for i in range(1, 30, 2)}

    book = repos.cookbooks.create(
        CookBookSave(
            **CookBookCreate(name=random_string(), query_filter_string=f'tags.id IN ["{tag.id}"]').model_dump(),
            group_id=unique_user.group_id,
            household_id=unique_user.household_id,
        )
    )
    assert set(names(unique_user, "soup", cookbook=book)) == tagged

    # The same order with and without a filter, and all recipes on one page
    assert names(unique_user, "soup 7", query_filter='name <> "x"')[0] == "Soup 7"
    assert len(names(unique_user, "soup", per_page=-1)) == 30
    result = repos.recipes.page_all(PaginationQuery(page=2, per_page=4), search="soup", tags=[tag.id])
    assert (result.total, result.total_pages, len(result.items)) == (10, 3, 4)


def test_pages_have_each_recipe_once(speir: RecipeIndexer, unique_user: TestUser):
    for _ in range(25):
        create(unique_user, "Plain Porridge")
    drain(speir)
    for kwargs in ({}, {"query_filter": 'name <> "x"'}):
        ids = []
        for page in range(1, 6):
            query = PaginationQuery(page=page, per_page=6, **kwargs)
            result = unique_user.repos.recipes.page_all(query, search="porridge")
            assert (result.total, result.total_pages, result.page) == (25, 5, page)
            ids += [recipe.id for recipe in result.items]
        assert len(ids) == len(set(ids)) == 25


def test_other_groups_are_never_visible(speir: RecipeIndexer, unique_user: TestUser, g2_user: TestUser):
    name = random_string()
    recipe = create(g2_user, name)
    drain(speir)
    assert names(g2_user, name) == [name]
    assert names(unique_user, name) == []

    # Also when the index has the wrong group
    record = recipe_index.to_record(unique_user.group_id, None, name, None, [])  # type: ignore[arg-type]
    speir.client.bulk(recipe_index.INDEX, {str(recipe.id): record}, [])
    speir.client.refresh(recipe_index.INDEX)
    assert speir.search_all(name, unique_user.group_id) == [recipe.id]
    assert names(unique_user, name) == []
    assert names(unique_user, name, query_filter='name <> "x"') == []


def test_public_filter_applies(speir: RecipeIndexer, unique_user: TestUser):
    name = random_string()
    create(unique_user, name)
    drain(speir)
    assert names(unique_user, name, extra_filter=sa.false()) == []
    assert names(unique_user, name, extra_filter=sa.true()) == [name]


def test_household_repo_only_finds_its_own_recipes(speir: RecipeIndexer, unique_user: TestUser, h2_user: TestUser):
    name = random_string()
    create(h2_user, name)
    drain(speir)
    repos = get_repositories(
        unique_user.repos.session, group_id=unique_user.repos.group_id, household_id=unique_user.repos.household_id
    )
    assert repos.recipes.page_all(PaginationQuery(page=1, per_page=5), search=name).items == []


def test_compare_repairs_the_index(speir: RecipeIndexer, unique_user: TestUser):
    session = unique_user.repos.session
    changed, deleted = create(unique_user, "Old Goulash"), create(unique_user, "Gone Goulash")
    drain(speir)

    # An UPDATE statement does not go through the session events
    session.execute(sa.update(RecipeModel).where(RecipeModel.id == changed.id).values(name="New Stew"))
    speir.client.bulk(recipe_index.INDEX, {}, [str(deleted.id)])
    ghost = uuid4()
    record = recipe_index.to_record(unique_user.repos.group_id, None, "Ghost Goulash", None, [])  # type: ignore[arg-type]
    speir.client.bulk(recipe_index.INDEX, {str(ghost): record}, [])
    session.commit()

    speir.compare()
    assert names(unique_user, "stew") == ["New Stew"]
    assert speir.search_all("goulash", unique_user.group_id) == [deleted.id]


def test_compare_builds_a_lost_index(speir: RecipeIndexer, unique_user: TestUser):
    name = random_string()
    create(unique_user, name)
    drain(speir)
    speir.client._http.delete(f"/{recipe_index.INDEX}")
    assert names(unique_user, name) == [name], "the database answers"
    assert not speir.ready

    speir.compare()
    assert speir.ready
    assert speir.search_all(name, unique_user.group_id)
