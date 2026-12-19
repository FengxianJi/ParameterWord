"""Public release smoke tests. These do not require model weights."""
import pytest
from fastapi.testclient import TestClient
from demo.backend import main

@pytest.mark.parametrize("backbone", ["qwen", "llama"])
@pytest.mark.parametrize("compiler", ["pw-lora", "pw-lora-d2l-train", "pw-kv"])
def test_configuration(tmp_path, monkeypatch, backbone, compiler):
    monkeypatch.setattr(main, "wb", main.DemoWorkbenchEngine(tmp_path))
    with TestClient(main.app) as client:
        health = client.get("/api/health").json()
        assert backbone in health["models"] and compiler in health["compilers"]
        config = {"model_id": backbone, "adapter_id": compiler}
        response = client.post("/api/sessions", json=config)
        assert response.status_code == 200
        session = response.json()
        assert all(session[k] == v for k, v in config.items())
        assert client.get(f"/api/sessions/{session['session_id']}/state").status_code == 200

def test_english_ui():
    with TestClient(main.app) as client:
        response = client.get("/")
        assert response.status_code == 200
        for label in ('lang="en"', 'Full Gate', 'Compile and save', 'Roll back'):
            assert label in response.text
