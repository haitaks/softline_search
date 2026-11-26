"""HTTP-API: маршруты отвечают на маленьком каталоге."""
import unittest
from pathlib import Path

from search.api import create_app
from search.tests.fixtures import engine


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        cls.client = TestClient(create_app(engine=engine()))

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["engine_loaded"])

    def test_search(self):
        response = self.client.get("/api/search", params={"q": "kaspersky endpoint", "k": 3})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["hits"])
        self.assertIn("Kaspersky", data["hits"][0]["name"])
        self.assertEqual(data["category"]["id"], 650)
        self.assertIsInstance(data["took_ms"], float)

    def test_suggest_returns_categories_and_related(self):
        response = self.client.get("/api/suggest", params={"q": "ноутбук"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["categories"][0]["name"], "Ноутбуки")
        self.assertTrue(data["related"], "у ноутбука есть комплементарные товары")
        self.assertTrue(any("Сумка" in hit["name"] for hit in data["related"]))

    def test_suggest_corrects_typo(self):
        data = self.client.get("/api/suggest", params={"q": "kasperski"}).json()
        self.assertEqual(data["corrected"], "kaspersky")

    def test_product_card_and_404(self):
        self.assertEqual(self.client.get("/api/product/8").status_code, 200)
        self.assertEqual(self.client.get("/api/product/999999").status_code, 404)

    def test_page_is_served(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Умный поиск", response.text)

    def test_empty_query_rejected(self):
        self.assertEqual(self.client.get("/api/search", params={"q": ""}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
