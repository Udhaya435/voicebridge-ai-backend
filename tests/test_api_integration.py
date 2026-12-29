"""Integration tests for FastAPI REST API + PostgreSQL + LiveKit JWT security."""
import base64
import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _decode_jwt_payload(token: str) -> dict:
    parts = token.split(".")
    assert len(parts) == 3, "Expected valid 3-part JWT"
    payload_b64 = parts[1] + "=" * ((4 - len(parts[1]) % 4) % 4)
    return json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["database"] == "connected"
    assert body["status"] == "healthy"


def test_full_meeting_lifecycle_and_livekit_privacy():
    # 1. Create meeting
    create_res = client.post(
        "/api/meetings",
        json={"translation_enabled": True, "audio_quality": "standard"},
    )
    assert create_res.status_code == 201
    meeting = create_res.json()
    code = meeting["meeting_code"]
    assert meeting["status"] == "waiting"

    # 2. Fetch meeting by code
    get_res = client.get(f"/api/meetings/{code}")
    assert get_res.status_code == 200
    assert get_res.json()["meeting_code"] == code

    # 3. Join as Person A (Tanglish -> English)
    join_a = client.post(
        f"/api/meetings/{code}/join",
        json={
            "display_name": "Arun",
            "input_language": "tanglish",
            "output_language": "en",
        },
    )
    assert join_a.status_code == 200
    pa = join_a.json()["participant"]
    assert pa["role"] == "host"

    # 4. Join as Person B (English -> Tamil)
    join_b = client.post(
        f"/api/meetings/{code}/join",
        json={
            "display_name": "Sarah",
            "input_language": "en",
            "output_language": "ta",
        },
    )
    assert join_b.status_code == 200
    pb = join_b.json()["participant"]
    assert pb["role"] == "participant"

    # 5. List participants
    list_res = client.get(f"/api/meetings/{code}/participants")
    assert list_res.status_code == 200
    assert len(list_res.json()) == 2

    # 6. Fetch LiveKit token and assert microphone publish is FORBIDDEN in JWT claims
    lk_res = client.get(
        f"/api/meetings/{code}/livekit-token",
        params={"participant_id": pa["participant_id"]},
    )
    assert lk_res.status_code == 200
    lk_data = lk_res.json()
    claims = _decode_jwt_payload(lk_data["token"])
    video_grants = claims.get("video", {})
    allowed_sources = video_grants.get("canPublishSources", [])
    assert "microphone" not in allowed_sources
    assert "camera" in allowed_sources

    # 7. Reject unauthorized participant requesting LiveKit token
    bad_lk = client.get(
        f"/api/meetings/{code}/livekit-token",
        params={"participant_id": "p_fake_unauthorized"},
    )
    assert bad_lk.status_code == 403

    # 8. Leave meeting
    leave_a = client.post(
        f"/api/meetings/{code}/leave",
        json={"participant_id": pa["participant_id"]},
    )
    assert leave_a.status_code == 200
    assert leave_a.json()["connection_status"] == "left"


def test_invalid_meeting_returns_404():
    res = client.get("/api/meetings/does-not-exist-999")
    assert res.status_code == 404
    assert res.json()["code"] == "MEETING_NOT_FOUND"


def test_invalid_language_pair_rejected():
    create_res = client.post("/api/meetings", json={})
    code = create_res.json()["meeting_code"]
    res = client.post(
        f"/api/meetings/{code}/join",
        json={
            "display_name": "Bad Pair",
            "input_language": "en",
            "output_language": "en",
        },
    )
    assert res.status_code == 422


def test_normal_call_mode_allows_microphone_in_livekit_token():
    """Explicit Normal Call mode (translation_enabled=False) permits direct mic audio."""
    create_res = client.post(
        "/api/meetings",
        json={"translation_enabled": False, "audio_quality": "standard"},
    )
    assert create_res.status_code == 201
    code = create_res.json()["meeting_code"]

    join_res = client.post(
        f"/api/meetings/{code}/join",
        json={
            "display_name": "Normal User",
            "input_language": "en",
            "output_language": "ta",
        },
    )
    assert join_res.status_code == 200
    pid = join_res.json()["participant"]["participant_id"]

    lk_res = client.get(
        f"/api/meetings/{code}/livekit-token",
        params={"participant_id": pid},
    )
    assert lk_res.status_code == 200
    claims = _decode_jwt_payload(lk_res.json()["token"])
    allowed_sources = claims.get("video", {}).get("canPublishSources", [])
    assert "microphone" in allowed_sources
    assert "camera" in allowed_sources
