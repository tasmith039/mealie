"""
Recipe search with Speir. The tests with the `speir` fixture need a server:

    docker run --rm -p 9200:9200 ghcr.io/tasmith039/speir
    SPEIR_TEST_URL=http://localhost:9200 mise run py:test -- tests/unit_tests/services_tests/search
"""

import json
import os
import time
from collections.abc import Generator
from unittest.mock import Mock
from uuid import UUID, uuid4

import httpx
import pytest
import sqlalchemy as sa

from mealie.db.models.recipe.recipe import RecipeModel
from mealie.db.models.users.users import User
from mealie.repos import repository_recipes
from mealie.repos.all_repositories import get_repositories
from mealie.schema.cookbook.cookbook import CookBookCreate, CookBookSave
from mealie.schema.recipe import CategorySave, RecipeIngredient, TagSave, ToolSave
from mealie.schema.recipe.recipe import RecipeDraft, RecipeOut
from mealie.schema.response import PaginationQuery
from mealie.services.search import indexer as indexer_module
from mealie.services.search import recipe_index
from mealie.services.search.client import SearchUnavailable, SpeirClient
from mealie.services.search.filters import translate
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


def index_record(user: TestUser, name: str) -> dict:
    group_id, user_id = UUID(str(user.group_id)), UUID(str(user.user_id))
    return recipe_index.to_record(group_id, user_id, None, name, None, [], recipe_index.Organizers())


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


FILTERS = [
    "tags.id IN [{a}]",
    "tags.id IN [{a}, {b}]",
    "tags.id CONTAINS ALL [{a}, {b}]",
    "tags.id CONTAINS ALL [{a}]",
    "tags.id NOT IN [{a}]",
    "tags.id = {a}",
    "tags.id <> {a}",
    "tags.name IN [{a_name}]",
    "tags.name CONTAINS ALL [{a_name}, {b_name}]",
    "tags.name LIKE {like}",
    "tags.name NOT LIKE {like}",
    "tags.name IN [{none}]",
    "tags.name NOT IN [{none}]",
    "tags.slug = {b_slug}",
    "tags.id IS NULL",
    "recipe_category.id IN [{c}]",
    "recipeCategory.id NOT IN [{c}]",
    "tools.id CONTAINS ALL [{t}]",
    "household_id = {h}",
    "household_id IN [{h}]",
    "household_id NOT IN [{h}]",
    "(tags.id IN [{a}]) AND (recipe_category.id IN [{c}])",
    "tags.id IN [{a}] OR recipe_category.id IN [{c}] AND tools.id IN [{t}]",
    "tags.id IN [{a}] AND recipe_category.id IN [{c}] OR tools.id IN [{t}]",
    "tags.id IN [{b}] AND (recipe_category.id IN [{c}] OR tools.id NOT IN [{t}])",
    "((tags.id IN [{a}]) OR ((tools.id IN [{t}]) AND tags.id NOT IN [{b}])) AND household_id = {h}",
]
DATABASE_FILTERS = [
    "name <> {none}",
    'tags.id IN [{a}] AND created_at > "2020-01-01"',
    "rating IS NULL AND tags.id IN [{a}]",
    "household.name <> {none}",
]


@pytest.fixture()
def bisques(speir: RecipeIndexer, unique_user: TestUser) -> dict[str, str]:
    """16 recipes, one for each combination of two tags, a category and a tool"""
    repos, group_id = unique_user.repos, unique_user.group_id
    prefix = random_string()
    a, b = (repos.tags.create(TagSave(name=f"{prefix} {n}", slug=f"{prefix}-{n}", group_id=group_id)) for n in "ab")
    category = repos.categories.create(CategorySave(name=random_string(), group_id=group_id))
    tool = repos.tools.create(ToolSave(name=random_string(), group_id=group_id))
    for i in range(16):
        create(
            unique_user,
            f"{prefix} {i}",
            tags=[tag for bit, tag in ((1, a), (2, b)) if i & bit],
            recipe_category=[category] if i & 4 else [],
            tools=[tool] if i & 8 else [],
        )
    drain(speir)
    values = {
        "a": a.id,
        "b": b.id,
        "c": category.id,
        "t": tool.id,
        "h": unique_user.household_id,
        "a_name": a.name.upper(),
        "b_name": b.name,
        "b_slug": b.slug,
        "like": f"{prefix}%",
        "none": random_string(),
    }
    return {"word": prefix} | {key: f'"{value}"' for key, value in values.items()}


@pytest.mark.parametrize("query_filter", FILTERS + DATABASE_FILTERS)
def test_filters_equal_the_database(
    speir: RecipeIndexer,
    unique_user: TestUser,
    bisques: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    query_filter: str,
):
    query_filter = query_filter.format(**bisques)
    everything = {f"{bisques['word']} {i}" for i in range(16)}
    query = PaginationQuery(page=1, per_page=-1, query_filter=query_filter)
    expected = {recipe.name for recipe in unique_user.repos.recipes.page_all(query).items} & everything
    assert expected or "NULL" in query_filter or bisques["none"] in query_filter or "NOT" in query_filter

    indexed = query_filter in [f.format(**bisques) for f in FILTERS]
    assert (translate(query_filter, unique_user.repos.session) is not None) is indexed
    if indexed:
        # The index does all the work, so the database search has nothing to do
        monkeypatch.setattr(speir, "search_all", Mock(side_effect=AssertionError))
    result = names(unique_user, bisques["word"], query_filter=query_filter)
    assert len(result) == len(set(result))
    assert set(result) == expected


@pytest.mark.parametrize("query_filter", ["nope = 1", "tags.id IN [", 'tags.id = "x"', "()", "tags.nope = 1", "a b"])
def test_invalid_filters_do_the_same_as_in_the_database(speir: RecipeIndexer, unique_user: TestUser, query_filter: str):
    def outcome(search: str | None) -> tuple[type, int | None]:
        try:
            query = PaginationQuery(page=1, per_page=5, query_filter=query_filter)
            return type(unique_user.repos.recipes.page_all(query, search=search)), None
        except Exception as e:
            return type(e), getattr(e, "status_code", None)

    assert translate(query_filter, unique_user.repos.session) is None
    assert outcome("soup") == outcome(None)


@pytest.mark.parametrize("require_all", [True, False])
def test_organizer_parameters(
    speir: RecipeIndexer, unique_user: TestUser, bisques: dict[str, str], monkeypatch: pytest.MonkeyPatch, require_all
):
    a, b, c, t, h = (UUID(bisques[key].strip('"')) for key in "abcth")
    word = bisques["word"]
    monkeypatch.setattr(speir, "search_all", Mock(side_effect=AssertionError))
    both = names(unique_user, word, tags=[a, b], require_all_tags=require_all)
    assert set(both) == {f"{word} {i}" for i in range(16) if (i & 3 == 3 if require_all else i & 3)}
    many = names(unique_user, word, tags=[a], categories=[c], tools=[t], households=[h])
    assert set(many) == {f"{word} 13", f"{word} 15"}
    assert names(unique_user, word, households=[uuid4()]) == []


def test_filter_does_not_make_words_a_typo(speir: RecipeIndexer, unique_user: TestUser):
    tag = unique_user.repos.tags.create(TagSave(name=random_string(), group_id=unique_user.group_id))
    for i in range(10):
        create(unique_user, f"Walnut {i}", tags=[tag] if i < 2 else [])
    create(unique_user, "Walnud", tags=[tag])
    drain(speir)
    assert set(names(unique_user, "walnut", tags=[tag.id])) == {"Walnut 0", "Walnut 1"}
    assert set(names(unique_user, "walnut", tags=[tag.id], extra_filter=sa.true())) == {"Walnut 0", "Walnut 1"}


def test_household_filter_follows_the_user(speir: RecipeIndexer, unique_user: TestUser, h2_user: TestUser):
    name = random_string()
    create(h2_user, name)
    drain(speir)
    session = unique_user.repos.session
    old, new = UUID(str(h2_user.household_id)), UUID(str(unique_user.household_id))
    recipes = get_repositories(session, group_id=unique_user.repos.group_id, household_id=None).recipes

    def found(household: UUID) -> list[str | None]:
        page = recipes.page_all(PaginationQuery(page=1, per_page=5), search=name, households=[household])
        return [recipe.name for recipe in page.items]

    assert (found(old), found(new)) == ([name], [])
    try:
        session.execute(sa.update(User).where(User.id == h2_user.user_id).values(household_id=new))
        session.commit()
        assert (found(old), found(new)) == ([], [name])
    finally:
        session.execute(sa.update(User).where(User.id == h2_user.user_id).values(household_id=old))
        session.commit()


def test_merged_tags_are_indexed_again(speir: RecipeIndexer, unique_user: TestUser):
    repos = unique_user.repos
    old, new = (repos.tags.create(TagSave(name=random_string(), group_id=unique_user.group_id)) for _ in range(2))
    recipe = create(unique_user, random_string(), tags=[old])
    drain(speir)
    assert names(unique_user, recipe.name, tags=[new.id]) == []

    repos.tags.merge(old.id, new.id)
    drain(speir)
    speir._run_once()
    speir.client.refresh(recipe_index.INDEX)
    assert names(unique_user, recipe.name, tags=[new.id]) == [recipe.name]


def test_first_compare_deletes_the_old_index(speir: RecipeIndexer, monkeypatch: pytest.MonkeyPatch):
    old = f"{recipe_index.INDEX}-old"
    monkeypatch.setattr(recipe_index, "OLD_INDEXES", [old, f"{old}-missing"])
    speir.client.create_index(old, recipe_index.MAPPING)
    speir._compared = False
    speir.compare()
    assert not speir.client.index_exists(old)
    assert speir.ready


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
    record = index_record(unique_user, name)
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
    record = index_record(unique_user, "Ghost Goulash")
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
