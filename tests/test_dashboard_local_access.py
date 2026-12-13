from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server import app


def test_dashboard_write_requires_same_origin() -> None:
    client = TestClient(app, base_url="http://127.0.0.1")

    missing_origin = client.post("/api/control/step")
    cross_origin = client.post(
        "/api/control/step",
        headers={"origin": "http://attacker.example"},
    )
    same_origin = client.post(
        "/api/control/step",
        headers={"origin": "http://127.0.0.1"},
    )

    assert missing_origin.status_code == 403
    assert cross_origin.status_code == 403
    assert same_origin.status_code == 200


def test_dashboard_rejects_untrusted_host() -> None:
    client = TestClient(app, base_url="http://attacker.example")

    response = client.get("/api/state")

    assert response.status_code == 400


def test_websocket_requires_same_origin() -> None:
    client = TestClient(app, base_url="http://127.0.0.1")

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            "ws://127.0.0.1/ws",
            headers={"origin": "http://attacker.example"},
        ):
            pass

    assert exc_info.value.code == 1008


def test_websocket_accepts_local_origin() -> None:
    client = TestClient(app, base_url="http://127.0.0.1")

    with client.websocket_connect(
        "ws://127.0.0.1/ws",
        headers={"origin": "http://127.0.0.1"},
    ) as websocket:
        assert websocket.receive_json()["topology"] == "substation"


def test_dashboard_fault_scenarios_use_supported_names() -> None:
    client = TestClient(app, base_url="http://127.0.0.1")
    local_origin = {"origin": "http://127.0.0.1"}

    for name in (
        "kill_f1",
        "restore_f1",
        "gateway_down",
        "restore_gateway",
        "storm",
        "clear_storm",
    ):
        response = client.post(
            "/api/scenario",
            json={"name": name},
            headers=local_origin,
        )
        assert response.status_code == 200
        assert response.json()["result"]["ok"] is True
