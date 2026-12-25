"""Recipe filters as queries on the search index."""

from collections import deque
from collections.abc import Iterable
from typing import Any
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.orm import InstrumentedAttribute, Session

from mealie.db.models.recipe.recipe import RecipeModel
from mealie.db.models.users.users import User
from mealie.services.query_filter.builder import QueryFilterBuilder, QueryFilterBuilderComponent, RelationshipChain
from mealie.services.query_filter.keywords import RelationalKeyword
from mealie.services.query_filter.operators import LogicalOperator

type IndexQuery = dict[str, Any]

FIELDS = {"tags": "tag_ids", "recipe_category": "category_ids", "tools": "tool_ids", "user": "user_id"}
"""
The relationships of a recipe that the index has, and their fields. The household of a recipe is the household
of its user. The index has the user, so it stays correct when a user moves to a different household.
"""


def any_of(field: str, ids: Iterable[UUID | str]) -> IndexQuery:
    return {"terms": {field: [str(id_) for id_ in ids]}}


def organizer_filters(field: str, ids: list[UUID] | None, require_all: bool) -> list[IndexQuery]:
    if not ids:
        return []
    return [any_of(field, [id_]) for id_ in ids] if require_all else [any_of(field, ids)]


def household_filters(households: list[UUID] | None, session: Session) -> list[IndexQuery]:
    if not households:
        return []
    users = session.execute(sa.select(User.id).where(User.household_id.in_(households))).scalars().all()
    return [any_of("user_id", users)]


class _NotInIndex(Exception):
    """The index does not have what the filter needs."""


class _KeepFilter:
    """Takes the place of the SELECT statement, and returns the filter as it is."""

    @staticmethod
    def filter(query: IndexQuery | None) -> IndexQuery | None:
        return query


class IndexFilterBuilder(QueryFilterBuilder):
    """
    Builds an index query from a filter string. The parent class walks through the filter, so parentheses
    and logical operators have the same meaning as in SQL.
    """

    def __init__(self, filter_string: str, session: Session) -> None:
        super().__init__(filter_string)
        self.session = session

    def build(self) -> IndexQuery:
        query = self.filter_query(_KeepFilter(), RecipeModel)  # type: ignore[arg-type]
        if query is None:
            raise _NotInIndex()
        return query  # type: ignore[return-value]

    def _get_filter_element(  # type: ignore[override]
        self,
        component: QueryFilterBuilderComponent,
        model: type[RecipeModel],
        model_attr: InstrumentedAttribute,
        model_attr_type: Any,
        relationships: RelationshipChain,
    ) -> IndexQuery:
        if len(relationships) != 1 or not (field := FIELDS.get(relationships[0][0].key)):
            raise _NotInIndex()

        def matching_ids(element: sa.ColumnElement) -> Iterable[UUID]:
            return self.session.execute(sa.select(model_attr.class_.id).where(element)).scalars().all()

        attr = self._transform_model_attr(model_attr, model_attr_type)
        if component.relationship is RelationalKeyword.NOT_IN:
            ids = matching_ids(attr.in_(component.validate(model_attr_type)))
            return {"bool": {"must_not": [any_of(field, ids)]}}
        if component.relationship is RelationalKeyword.CONTAINS_ALL:
            values = component.validate(model_attr_type)
            return {"bool": {"filter": [any_of(field, matching_ids(attr == value)) for value in values]}}

        # All others mean "one of the related rows matches"
        element = super()._get_filter_element(component, model, model_attr, model_attr_type, [])
        return any_of(field, matching_ids(element))

    @classmethod
    def _consolidate_group(  # type: ignore[override]
        cls, group: list[IndexQuery], logical_operators: deque[LogicalOperator]
    ) -> IndexQuery | None:
        result: IndexQuery | None = None
        for element in reversed(group):
            if result is None:
                result = element
            elif logical_operators.pop() is LogicalOperator.AND:
                result = {"bool": {"filter": [result, element]}}
            else:
                result = {"bool": {"should": [result, element], "minimum_should_match": 1}}
        return result


def translate(filter_string: str, session: Session) -> IndexQuery | None:
    """
    The filter string as an index query, or None if only the database can apply it. That includes
    invalid filters, so that the database query reports the error.
    """
    try:
        return IndexFilterBuilder(filter_string, session).build()
    except _NotInIndex, ValueError, IndexError:
        return None
