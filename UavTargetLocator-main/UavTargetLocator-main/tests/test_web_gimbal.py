from fastapi.testclient import TestClient

from uav_target_locator.web import create_app


class FakeGimbal:
    def __init__(self):
        self.calls = []

    def lock_location(self, lat, lon, alt=0.0):
        self.calls.append(("lock", lat, lon, alt))

    def release(self):
        self.calls.append(("release",))


class FakePipeline:
    def __init__(self, targets):
        self._targets = targets

    def latest_jpeg(self):
        return None

    def latest_detections(self):
        return []

    def latest_targets(self):
        return self._targets


TARGET = {"track_id": 7, "gps": {"target_lat": 25.5, "target_lon": 121.5}}


def test_lock_known_target_calls_gimbal():
    g = FakeGimbal()
    client = TestClient(create_app(FakePipeline([TARGET]), gimbal=g))
    r = client.post("/gimbal/lock/7")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["track_id"] == 7
    assert g.calls == [("lock", 25.5, 121.5, 0.0)]


def test_lock_unknown_target_reports_error():
    g = FakeGimbal()
    client = TestClient(create_app(FakePipeline([TARGET]), gimbal=g))
    body = client.post("/gimbal/lock/999").json()
    assert body["ok"] is False and body["error"] == "no such target"
    assert g.calls == []


def test_nadir_releases():
    g = FakeGimbal()
    client = TestClient(create_app(FakePipeline([]), gimbal=g))
    body = client.post("/gimbal/nadir").json()
    assert body["ok"] is True and body["state"] == "nadir"
    assert g.calls == [("release",)]


def test_gimbal_disabled_returns_error():
    client = TestClient(create_app(FakePipeline([]), gimbal=None))
    assert client.post("/gimbal/nadir").json() == {"ok": False, "error": "gimbal disabled"}
    assert client.post("/gimbal/lock/7").json() == {"ok": False, "error": "gimbal disabled"}
