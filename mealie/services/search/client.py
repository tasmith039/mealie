import json
import logging
from collections.abc import Iterable
from typing import Any

import httpx


class SearchUnavailable(Exception):
    """Speir did not give a usable answer."""


class IndexMissing(SearchUnavailable):
    """Speir answered, but the index does not exist."""


class SpeirClient:
    """The few Elasticsearch API calls that recipe search needs. It is safe to share between threads."""

    SEARCH_TIMEOUT = 2.0
    WRITE_TIMEOUT = 60.0

    def __init__(self, url: str, username: str, password: str | None = None) -> None:
        auth = httpx.BasicAuth(username, password) if password else None
        # httpx logs each request, which is one line or more for each search
        logging.getLogger("httpx").addFilter(lambda record: url.rstrip("/") not in record.getMessage())
        self._http = httpx.Client(base_url=url.rstrip("/"), auth=auth, timeout=self.WRITE_TIMEOUT, trust_env=False)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._http.request(method, path, **kwargs)
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise SearchUnavailable(f"{method} {path}: {type(e).__name__} {e}") from e

    @staticmethod
    def _json(response: httpx.Response) -> dict[str, Any]:
        if response.is_success:
            try:
                return response.json()
            except ValueError as e:
                raise SearchUnavailable(f"{response.request.url.path}: the answer is not JSON") from e

        message = f"{response.request.url.path}: {response.status_code} {response.text[:300]}"
        if response.status_code == 404 and "index_not_found_exception" in response.text:
            raise IndexMissing(message)
        raise SearchUnavailable(message)

    def index_exists(self, index: str) -> bool:
        response = self._request("HEAD", f"/{index}")
        if response.status_code == 404:
            return False
        if not response.is_success:
            raise SearchUnavailable(f"HEAD /{index}: {response.status_code}")
        return True

    def create_index(self, index: str, body: dict[str, Any]) -> None:
        response = self._request("PUT", f"/{index}", json=body)
        # Another worker can create the index first
        if response.status_code == 400 and "resource_already_exists_exception" in response.text:
            return
        self._json(response)

    def delete_index(self, index: str) -> None:
        response = self._request("DELETE", f"/{index}")
        if response.status_code != 404:
            self._json(response)

    def refresh(self, index: str) -> None:
        self._json(self._request("POST", f"/{index}/_refresh"))

    def search(self, index: str, body: dict[str, Any], timeout: float = SEARCH_TIMEOUT) -> dict[str, Any]:
        return self._json(self._request("POST", f"/{index}/_search", json=body, timeout=timeout))["hits"]

    def bulk(self, index: str, records: dict[str, dict[str, Any]], deleted: Iterable[str]) -> None:
        """Saves `records` by id, and removes the ids in `deleted`."""
        lines: list[dict[str, Any]] = []
        for id_, record in records.items():
            lines += [{"index": {"_id": id_}}, record]
        lines += [{"delete": {"_id": id_}} for id_ in deleted]
        if not lines:
            return

        body = "".join(json.dumps(line) + "\n" for line in lines)
        answer = self._json(
            self._request(
                "POST", f"/{index}/_bulk", content=body.encode(), headers={"Content-Type": "application/x-ndjson"}
            )
        )
        # A delete of an id that is not in the index is a 404, and is not an error
        failed = [r for item in answer["items"] for r in item.values() if r["status"] >= 400 and r["status"] != 404]
        if failed:
            raise SearchUnavailable(f"/{index}/_bulk: {len(failed)} records failed, first: {failed[0].get('error')}")
