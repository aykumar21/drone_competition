from fastapi.testclient import TestClient

from uav_target_locator.web import create_app


class FakePipeline:
    def latest_jpeg(self):
        return None

    def latest_detections(self):
        return []

    def latest_targets(self):
        return [{"track_id": 1, "containment": 0.95, "is_best": True}]


def test_targets_endpoint_returns_confirmed_targets():
    app = create_app(FakePipeline())
    client = TestClient(app)
    resp = client.get("/targets")
    assert resp.status_code == 200
    assert resp.json() == {"targets": [{"track_id": 1, "containment": 0.95, "is_best": True}]}
