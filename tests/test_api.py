import pytest
from fastapi.testclient import TestClient

from credit_default.api import create_app
from credit_default.schemas import Applicant

PAYLOAD = Applicant.model_config["json_schema_extra"]["example"]


@pytest.fixture()
def client(trained):
    cfg = trained["cfg"]["artifacts"]
    app = create_app(cfg["model_path"], cfg["metadata_path"])
    with TestClient(app) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"


def test_predict(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert isinstance(body["predicted_default"], bool)


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"applicants": [PAYLOAD, PAYLOAD]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2


@pytest.mark.parametrize(
    "field,value", [("AGE", 5), ("SEX", 3), ("PAY_0", 20), ("LIMIT_BAL", -1), ("PAY_AMT1", -5)]
)
def test_invalid_input_rejected(client, field, value):
    assert client.post("/predict", json={**PAYLOAD, field: value}).status_code == 422


def test_unknown_field_rejected(client):
    assert client.post("/predict", json={**PAYLOAD, "NAME": "x"}).status_code == 422


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["model_version"] and "roc_auc" in body["test_metrics"]


def test_returns_503_when_model_missing(tmp_path):
    with TestClient(create_app(str(tmp_path / "nope.joblib"))) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert c.post("/predict", json=PAYLOAD).status_code == 503
