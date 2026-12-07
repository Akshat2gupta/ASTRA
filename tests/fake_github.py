"""In-memory stand-in for the GitHub REST API, routed by (method, path)."""

import json

import httpx


class FakeGitHub:
    def __init__(self):
        self.routes = {}
        self.requests = []
        self.hooks = {}  # (method, path) -> callable run before responding

    def on(self, method, path, status=200, body=None):
        self.routes[(method, path)] = (status, body if body is not None else {})
        return self

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = (request.method, request.url.path)
        if key in self.hooks:
            self.hooks[key]()
        if key not in self.routes:
            return httpx.Response(404, json={"message": "Not Found"})
        status, body = self.routes[key]
        return httpx.Response(status, json=body)

    def transport(self):
        return httpx.MockTransport(self.handler)

    def sent(self, method, path):
        return [json.loads(r.content) if r.content else None
                for r in self.requests if r.method == method and r.url.path == path]
