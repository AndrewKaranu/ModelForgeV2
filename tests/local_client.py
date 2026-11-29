"""FastAPI's test client with a loopback Host, as the controller requires."""

from fastapi.testclient import TestClient as FastApiTestClient


class TestClient(FastApiTestClient):
    def __init__(self, app):
        super().__init__(app, base_url="http://127.0.0.1:8000")
