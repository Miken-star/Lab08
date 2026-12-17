"""
Automated pytest suite for `backend.py` using FastAPI `TestClient`.

Mocks Cloud Firestore and Firebase Auth ID token verification so all tests run
fully offline with deterministic, isolated in-memory state.

Run with:
    pytest test_backend.py -v
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import hmac
from typing import Any
from urllib.parse import parse_qsl, quote_plus, urlparse

from fastapi.testclient import TestClient
import pytest

import backend
import firebase_service
import vnpay_utils

TEST_TMN_CODE = "TESTTMN01"
TEST_HASH_SECRET = "TEST_BACKEND_VNPAY_SECRET_KEY_1234567890"
TEST_VNP_URL = "https://sandbox.vnpayment.vn/paymentv2/vpcpay.html"
TEST_RETURN_URL = "http://localhost:8501"

VALID_TOKENS: dict[str, dict[str, str]] = {
    "valid-token-user-a": {"uid": "uid_alice", "email": "alice@mytravelhelper.test"},
    "valid-token-user-b": {"uid": "uid_bob", "email": "bob@mytravelhelper.test"},
}


# ---------------------------------------------------------------------------
# In-memory Fake Firestore (exercises real `firebase_service` CRUD logic)
# ---------------------------------------------------------------------------


class _FakeSnapshot:
    def __init__(self, doc_id: str, data: dict[str, Any] | None) -> None:
        self.id = doc_id
        self._data = dict(data) if data is not None else None
        self.exists = self._data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


class _FakeDocumentRef:
    def __init__(self, store: dict[str, dict[str, Any]], doc_id: str) -> None:
        self._store = store
        self._doc_id = doc_id

    def set(self, data: dict[str, Any]) -> None:
        self._store[self._doc_id] = dict(data)

    def get(self) -> _FakeSnapshot:
        return _FakeSnapshot(self._doc_id, self._store.get(self._doc_id))

    def update(self, data: dict[str, Any]) -> None:
        if self._doc_id not in self._store:
            raise KeyError(f"Document {self._doc_id} does not exist")
        self._store[self._doc_id].update(data)


class _FakeQuery:
    def __init__(self, store: dict[str, dict[str, Any]], field: str, op: str, value: Any) -> None:
        self._store = store
        self._field = field
        self._op = op
        self._value = value

    def stream(self) -> list[_FakeSnapshot]:
        results: list[_FakeSnapshot] = []
        for doc_id, doc_data in self._store.items():
            if self._op == "==" and doc_data.get(self._field) == self._value:
                results.append(_FakeSnapshot(doc_id, doc_data))
        return results


class _FakeCollectionRef:
    def __init__(self, store: dict[str, dict[str, Any]]) -> None:
        self._store = store

    def document(self, doc_id: str) -> _FakeDocumentRef:
        return _FakeDocumentRef(self._store, doc_id)

    def where(self, *, filter: Any) -> _FakeQuery:  # noqa: A002
        return _FakeQuery(self._store, filter.field_path, filter.op_string, filter.value)


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection(self, name: str) -> _FakeCollectionRef:
        store = self.collections.setdefault(name, {})
        return _FakeCollectionRef(store)

    @property
    def orders_store(self) -> dict[str, dict[str, Any]]:
        return self.collections.setdefault(firebase_service.ORDERS_COLLECTION, {})


# ---------------------------------------------------------------------------
# Helpers & Pytest Fixtures
# ---------------------------------------------------------------------------


def _sign_vnpay_params(params: dict[str, str], secret: str = TEST_HASH_SECRET) -> dict[str, str]:
    """Return a copy of `params` with a valid VNPAY v2.1.0 HMAC-SHA512 `vnp_SecureHash`."""
    signed = dict(params)
    sorted_items = sorted(signed.items(), key=lambda kv: kv[0])
    hash_data = "&".join(f"{quote_plus(k)}={quote_plus(v)}" for k, v in sorted_items)
    signed["vnp_SecureHash"] = hmac.new(
        secret.encode("utf-8"),
        hash_data.encode("utf-8"),
        hashlib.sha512,
    ).hexdigest()
    return signed


def _build_ipn_payload(
    txn_ref: str,
    amount_vnd: int,
    response_code: str = "00",
    transaction_status: str = "00",
    transaction_no: str = "14567890",
    secret: str = TEST_HASH_SECRET,
) -> dict[str, str]:
    raw_params = {
        "vnp_Amount": str(amount_vnd * 100),
        "vnp_BankCode": "NCB",
        "vnp_BankTranNo": "VNP14567890",
        "vnp_CardType": "ATM",
        "vnp_OrderInfo": f"Thanh toan don hang {txn_ref}",
        "vnp_PayDate": "20261217210500",
        "vnp_ResponseCode": response_code,
        "vnp_TmnCode": TEST_TMN_CODE,
        "vnp_TransactionNo": transaction_no,
        "vnp_TransactionStatus": transaction_status,
        "vnp_TxnRef": txn_ref,
    }
    return _sign_vnpay_params(raw_params, secret=secret)


@pytest.fixture()
def fake_db(monkeypatch: pytest.MonkeyPatch) -> _FakeFirestoreClient:
    """Provide an isolated fake Firestore client and test VNPAY/Auth mocks."""
    db = _FakeFirestoreClient()

    monkeypatch.setenv("VNP_TMN_CODE", TEST_TMN_CODE)
    monkeypatch.setenv("VNP_HASH_SECRET", TEST_HASH_SECRET)
    monkeypatch.setenv("VNP_URL", TEST_VNP_URL)
    monkeypatch.setenv("VNP_RETURN_URL", TEST_RETURN_URL)

    monkeypatch.setattr(firebase_service, "get_firestore_client", lambda: db)

    def _fake_verify_id_token(token: str) -> dict[str, str]:
        if token in VALID_TOKENS:
            return dict(VALID_TOKENS[token])
        raise ValueError("Invalid Firebase ID token")

    monkeypatch.setattr(firebase_service, "verify_id_token", _fake_verify_id_token)
    return db


@pytest.fixture()
def client(fake_db: _FakeFirestoreClient) -> TestClient:
    return TestClient(backend.app)


def _create_order_via_api(
    client: TestClient,
    token: str = "valid-token-user-a",
    amount: int = 350_000,
    order_info: str = "Đặt tour Đà Nẵng 3N2Đ #VIP",
    service_name: str | None = "Da Nang Explorer",
) -> dict[str, Any]:
    body: dict[str, Any] = {"amount": amount, "order_info": order_info}
    if service_name is not None:
        body["service_name"] = service_name
    response = client.post(
        "/api/orders/create",
        json=body,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    return response.json()


# ---------------------------------------------------------------------------
# Health & Authentication Tests
# ---------------------------------------------------------------------------


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "timestamp" in data


def test_create_order_without_token_returns_401(client: TestClient) -> None:
    resp = client.post(
        "/api/orders/create",
        json={"amount": 200_000, "order_info": "Tour Ha Long"},
    )
    assert resp.status_code == 401


def test_create_order_with_invalid_token_returns_401(client: TestClient) -> None:
    resp = client.post(
        "/api/orders/create",
        json={"amount": 200_000, "order_info": "Tour Ha Long"},
        headers={"Authorization": "Bearer expired-or-forged-token"},
    )
    assert resp.status_code == 401

    resp_bad_scheme = client.post(
        "/api/orders/create",
        json={"amount": 200_000, "order_info": "Tour Ha Long"},
        headers={"Authorization": "Basic abc123"},
    )
    assert resp_bad_scheme.status_code == 401


# ---------------------------------------------------------------------------
# Order Creation & Listing Tests
# ---------------------------------------------------------------------------


def test_create_order_with_valid_token_creates_order_and_valid_payment_url(
    client: TestClient,
    fake_db: _FakeFirestoreClient,
) -> None:
    data = _create_order_via_api(
        client,
        amount=450_000,
        order_info="Thanh toán gói MyTravelHelper Pro & ưu đãi 10%?",
        service_name="Pro Plan",
    )

    order_id = data["order_id"]
    assert order_id.startswith("MTH")
    assert data["amount"] == 450_000
    assert data["status"] == "pending"
    assert data["service_name"] == "Pro Plan"

    # Verify payment URL structure and cryptographic signature
    parsed = urlparse(data["payment_url"])
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == TEST_VNP_URL
    query_params = dict(parse_qsl(parsed.query))
    assert query_params["vnp_TxnRef"] == order_id
    assert query_params["vnp_Amount"] == str(450_000 * 100)
    assert query_params["vnp_TmnCode"] == TEST_TMN_CODE
    assert vnpay_utils.verify_vnpay_signature(query_params, TEST_HASH_SECRET) is True

    # Verify persisted pending order in fake Firestore
    stored = fake_db.orders_store[order_id]
    assert stored["status"] == "pending"
    assert stored["user_id"] == "uid_alice"
    assert stored["email"] == "alice@mytravelhelper.test"
    assert stored["amount"] == 450_000
    assert stored["service_name"] == "Pro Plan"
    assert isinstance(stored["created_at"], datetime)


def test_list_orders_requires_auth_and_isolates_by_user(client: TestClient) -> None:
    assert client.get("/api/orders").status_code == 401

    alice_order = _create_order_via_api(client, token="valid-token-user-a", amount=100_000)
    _create_order_via_api(client, token="valid-token-user-b", amount=999_000)

    resp = client.get(
        "/api/orders",
        headers={"Authorization": "Bearer valid-token-user-a"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["count"] == 1
    assert len(payload["orders"]) == 1
    assert payload["orders"][0]["order_id"] == alice_order["order_id"]
    assert payload["orders"][0]["user_id"] == "uid_alice"


# ---------------------------------------------------------------------------
# VNPAY Return URL Endpoint (Read-only display, NEVER updates DB)
# ---------------------------------------------------------------------------


def test_vnpay_return_verifies_signature_and_never_updates_db(
    client: TestClient,
    fake_db: _FakeFirestoreClient,
) -> None:
    created = _create_order_via_api(client, amount=250_000)
    order_id = created["order_id"]

    # Valid return callback with response_code="00"
    valid_params = _build_ipn_payload(txn_ref=order_id, amount_vnd=250_000, response_code="00")
    resp = client.get("/api/vnpay/return", params=valid_params)
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_valid"] is True
    assert body["is_success"] is True
    assert body["response_code"] == "00"
    assert body["txn_ref"] == order_id
    assert body["amount"] == 250_000
    assert body["message"] == vnpay_utils.VNPAY_RESPONSE_MESSAGES["00"]

    # CRITICAL: Firestore status must STILL be "pending" (Return URL must NOT mutate DB)
    assert fake_db.orders_store[order_id]["status"] == "pending"

    # Tampered signature on return URL
    tampered_params = dict(valid_params)
    tampered_params["vnp_SecureHash"] = "0" * 128
    resp_invalid = client.get("/api/vnpay/return", params=tampered_params)
    assert resp_invalid.status_code == 200
    invalid_body = resp_invalid.json()
    assert invalid_body["is_valid"] is False
    assert invalid_body["is_success"] is False


# ---------------------------------------------------------------------------
# VNPAY IPN Endpoint — Strict 5-step validation & Idempotency
# ---------------------------------------------------------------------------


def test_ipn_invalid_signature_returns_97(
    client: TestClient,
    fake_db: _FakeFirestoreClient,
) -> None:
    created = _create_order_via_api(client, amount=300_000)
    order_id = created["order_id"]

    params = _build_ipn_payload(txn_ref=order_id, amount_vnd=300_000)
    params["vnp_SecureHash"] = "deadbeef" * 16  # forged signature

    resp = client.get("/api/vnpay/ipn", params=params)
    assert resp.status_code == 200
    assert resp.json() == {"RspCode": "97", "Message": "Invalid signature"}
    assert fake_db.orders_store[order_id]["status"] == "pending"


def test_ipn_order_not_found_returns_01(client: TestClient) -> None:
    params = _build_ipn_payload(txn_ref="MTH_DOES_NOT_EXIST", amount_vnd=300_000)

    resp = client.get("/api/vnpay/ipn", params=params)
    assert resp.status_code == 200
    assert resp.json() == {"RspCode": "01", "Message": "Order not found"}


def test_ipn_invalid_amount_returns_04(
    client: TestClient,
    fake_db: _FakeFirestoreClient,
) -> None:
    created = _create_order_via_api(client, amount=500_000)
    order_id = created["order_id"]

    # Signed legitimately, but amount does not match the stored order (500,000 vs 100,000)
    params = _build_ipn_payload(txn_ref=order_id, amount_vnd=100_000)

    resp = client.get("/api/vnpay/ipn", params=params)
    assert resp.status_code == 200
    assert resp.json() == {"RspCode": "04", "Message": "Invalid amount"}
    assert fake_db.orders_store[order_id]["status"] == "pending"


@pytest.mark.parametrize(
    ("response_code", "transaction_status", "expected_status", "txn_no"),
    [
        ("00", "00", "paid", "14900001"),
        ("51", "02", "failed", "14900051"),
        ("24", "02", "canceled", "14900024"),
    ],
)
def test_ipn_valid_first_confirmation_updates_status_and_metadata(
    client: TestClient,
    fake_db: _FakeFirestoreClient,
    response_code: str,
    transaction_status: str,
    expected_status: str,
    txn_no: str,
) -> None:
    created = _create_order_via_api(client, amount=200_000)
    order_id = created["order_id"]

    params = _build_ipn_payload(
        txn_ref=order_id,
        amount_vnd=200_000,
        response_code=response_code,
        transaction_status=transaction_status,
        transaction_no=txn_no,
    )

    resp = client.get("/api/vnpay/ipn", params=params)
    assert resp.status_code == 200
    assert resp.json() == {"RspCode": "00", "Message": "Confirm Success"}

    updated_order = fake_db.orders_store[order_id]
    assert updated_order["status"] == expected_status
    assert updated_order["vnp_TransactionNo"] == txn_no
    assert updated_order["vnp_ResponseCode"] == response_code
    assert updated_order["vnp_data"]["vnp_TransactionNo"] == txn_no
    assert updated_order["vnp_data"]["vnp_ResponseCode"] == response_code
    assert isinstance(updated_order["updated_at"], datetime)


def test_ipn_duplicate_request_returns_02_idempotent(
    client: TestClient,
    fake_db: _FakeFirestoreClient,
) -> None:
    created = _create_order_via_api(client, amount=150_000)
    order_id = created["order_id"]

    first_params = _build_ipn_payload(
        txn_ref=order_id,
        amount_vnd=150_000,
        response_code="00",
        transaction_status="00",
        transaction_no="14999999",
    )
    first_resp = client.get("/api/vnpay/ipn", params=first_params)
    assert first_resp.status_code == 200
    assert first_resp.json() == {"RspCode": "00", "Message": "Confirm Success"}
    assert fake_db.orders_store[order_id]["status"] == "paid"

    # Re-sending IPN (even with a different response code) must return "02" and NOT overwrite status
    duplicate_params = _build_ipn_payload(
        txn_ref=order_id,
        amount_vnd=150_000,
        response_code="51",
        transaction_status="02",
        transaction_no="14999999",
    )
    second_resp = client.get("/api/vnpay/ipn", params=duplicate_params)
    assert second_resp.status_code == 200
    assert second_resp.json() == {"RspCode": "02", "Message": "Order already confirmed"}
    assert fake_db.orders_store[order_id]["status"] == "paid"


def test_ipn_supports_post_method(
    client: TestClient,
    fake_db: _FakeFirestoreClient,
) -> None:
    created = _create_order_via_api(client, amount=120_000)
    order_id = created["order_id"]

    params = _build_ipn_payload(
        txn_ref=order_id,
        amount_vnd=120_000,
        response_code="00",
        transaction_status="00",
        transaction_no="14888888",
    )
    resp = client.post("/api/vnpay/ipn", params=params)
    assert resp.status_code == 200
    assert resp.json() == {"RspCode": "00", "Message": "Confirm Success"}
    assert fake_db.orders_store[order_id]["status"] == "paid"
