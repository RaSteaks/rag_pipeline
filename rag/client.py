"""HTTP transport shared by the CLI and Agent tools."""

import os

import requests


def request(
    method: str,
    url: str,
    *,
    body: dict | None = None,
    timeout: float = 30,
    token: str | None = None,
    task_id: str | None = None,
) -> requests.Response:
    # Use the configured service directly. A system proxy, .netrc or redirect
    # must not change where the caller sends its query or which identity it uses.
    with requests.Session() as client:
        client.trust_env = False
        if token is None:
            token = os.getenv("RAG_API_TOKEN")
        if task_id is None:
            task_id = os.getenv("RAG_TASK_ID")
        if task_id:
            client.headers["X-RAG-Task-ID"] = task_id
        if token:
            client.headers["Authorization"] = "Bearer " + token
        if os.getenv("REQUESTS_CA_BUNDLE"):
            client.verify = os.environ["REQUESTS_CA_BUNDLE"]
        return client.request(method, url, json=body, timeout=timeout, allow_redirects=False)
