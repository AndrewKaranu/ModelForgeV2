from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fastapi.testclient import TestClient

from modelforge.api import create_app


class AppSmokeTests(TestCase):
    def test_health(self) -> None:
        with TestClient(create_app()) as client:
            response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_built_ui_and_api_share_an_origin(self) -> None:
        with TemporaryDirectory() as directory:
            web_dist = Path(directory)
            (web_dist / "index.html").write_text("<title>ModelForge</title>", encoding="utf-8")
            with TestClient(create_app(web_dist)) as client:
                self.assertIn("<title>ModelForge</title>", client.get("/").text)
                self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
