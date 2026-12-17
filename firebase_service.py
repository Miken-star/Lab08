"""
MyTravelHelper — Standalone Firebase Service Module
===================================================
Provides decoupled integration with:
  1. Firebase Admin SDK (thread-safe lazy singleton initialized from
     `FIREBASE_SERVICE_ACCOUNT_PATH` in `.env`) for ID token verification
     and Cloud Firestore access.
  2. Cloud Firestore CRUD helpers for the `orders` collection:
     `create_order`, `get_order`, `update_order_status`, `list_orders_by_user`.
  3. Firebase Auth REST API (`identitytoolkit.googleapis.com`) helpers using
     `FIREBASE_WEB_API_KEY`: `firebase_sign_up` and `firebase_sign_in`.

No credentials or API keys are hard-coded in this module.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import threading
from typing import Any

from dotenv import load_dotenv
import firebase_admin
from firebase_admin import auth as firebase_auth
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter
import requests

load_dotenv()

logger = logging.getLogger(__name__)

ORDERS_COLLECTION = "orders"
FIREBASE_IDENTITY_TOOLKIT_BASE = "https://identitytoolkit.googleapis.com/v1/accounts"
DEFAULT_HTTP_TIMEOUT_SECONDS = 15.0

_FIREBASE_AUTH_ERROR_MESSAGES: dict[str, str] = {
    "EMAIL_EXISTS": "Email đã được đăng ký cho tài khoản khác.",
    "OPERATION_NOT_ALLOWED": "Phương thức đăng nhập Email/Mật khẩu chưa được bật trong Firebase.",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "Quá nhiều lần thử thất bại. Vui lòng thử lại sau.",
    "EMAIL_NOT_FOUND": "Không tìm thấy tài khoản với email này.",
    "INVALID_PASSWORD": "Mật khẩu không chính xác.",
    "INVALID_LOGIN_CREDENTIALS": "Email hoặc mật khẩu không chính xác.",
    "USER_DISABLED": "Tài khoản này đã bị vô hiệu hóa.",
    "INVALID_EMAIL": "Định dạng email không hợp lệ.",
    "WEAK_PASSWORD": "Mật khẩu quá yếu (cần ít nhất 6 ký tự).",
}

_init_lock = threading.RLock()
_firestore_client: Any | None = None
_firestore_app: firebase_admin.App | None = None


class FirebaseAuthError(RuntimeError):
    """Raised when a Firebase Auth REST API request fails."""

    def __init__(self, message: str, code: str = "UNKNOWN_ERROR", status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _resolve_service_account_path(service_account_path: str | None = None) -> Path:
    """Resolve the Firebase service account JSON file path from argument or `.env`."""
    load_dotenv()
    raw_path = (
        service_account_path
        or os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH", "./serviceAccountKey.json")
    ).strip()

    if not raw_path:
        raise ValueError("FIREBASE_SERVICE_ACCOUNT_PATH must not be empty.")

    candidate = Path(raw_path).expanduser()
    if candidate.is_file():
        return candidate.resolve()

    if not candidate.is_absolute():
        module_relative = (Path(__file__).resolve().parent / candidate).resolve()
        if module_relative.is_file():
            return module_relative

    raise FileNotFoundError(
        f"Firebase service account key file not found at '{raw_path}'. "
        "Download it from Firebase Console and set FIREBASE_SERVICE_ACCOUNT_PATH in .env."
    )


def init_firebase_app(service_account_path: str | None = None) -> firebase_admin.App:
    """
    Initialize and return the singleton Firebase Admin SDK App instance.

    Thread-safe and idempotent: if the default Firebase app is already initialized,
    the existing instance is returned without re-initializing.
    """
    if firebase_admin._apps:
        return firebase_admin.get_app()

    with _init_lock:
        if firebase_admin._apps:
            return firebase_admin.get_app()

        key_path = _resolve_service_account_path(service_account_path)
        cred = credentials.Certificate(str(key_path))
        app = firebase_admin.initialize_app(cred)
        logger.info("Initialized Firebase Admin SDK using credentials at %s", key_path.name)
        return app


def get_firestore_client() -> Any:
    """Return the singleton Cloud Firestore client backed by Firebase Admin SDK."""
    global _firestore_client, _firestore_app
    with _init_lock:
        app = init_firebase_app()
        if _firestore_client is None or _firestore_app is not app:
            _firestore_client = firestore.client(app=app)
            _firestore_app = app
        return _firestore_client


def verify_id_token(id_token: str) -> dict[str, Any]:
    """
    Verify a Firebase Auth JWT ID token using Firebase Admin SDK.

    Args:
        id_token: Raw Firebase ID token string (optional leading `Bearer ` prefix is stripped).

    Returns:
        Decoded token payload dict containing claims such as `uid` and `email`.

    Raises:
        ValueError: If `id_token` is empty.
        firebase_admin.exceptions.FirebaseError: If the token is invalid, expired, or revoked.
    """
    raw_token = str(id_token or "").strip()
    if raw_token.lower().startswith("bearer "):
        raw_token = raw_token[7:].strip()

    if not raw_token:
        raise ValueError("id_token must not be empty.")

    app = init_firebase_app()
    decoded = firebase_auth.verify_id_token(raw_token, app=app)
    return dict(decoded)


# ---------------------------------------------------------------------------
# Cloud Firestore — `orders` Collection Helpers
# ---------------------------------------------------------------------------


def create_order(
    order_id: str,
    user_id: str,
    email: str,
    amount: int,
    order_info: str,
    extra_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Create a new pending order document in the Firestore `orders` collection.

    Args:
        order_id: Unique order identifier (also used as VNPAY `vnp_TxnRef`).
        user_id: Firebase Auth UID of the buyer.
        email: Buyer email address.
        amount: Order amount in VND.
        order_info: Description of the order.
        extra_data: Optional additional metadata fields to persist.

    Returns:
        The persisted order dictionary.
    """
    clean_order_id = str(order_id or "").strip()
    clean_user_id = str(user_id or "").strip()
    clean_email = str(email or "").strip()
    amount_int = int(amount)

    if not clean_order_id:
        raise ValueError("order_id must not be empty.")
    if not clean_user_id:
        raise ValueError("user_id must not be empty.")
    if not clean_email:
        raise ValueError("email must not be empty.")
    if amount_int <= 0:
        raise ValueError("amount must be greater than 0.")

    now_utc = datetime.now(timezone.utc)
    order_doc: dict[str, Any] = {
        "order_id": clean_order_id,
        "status": "pending",
        "user_id": clean_user_id,
        "email": clean_email,
        "amount": amount_int,
        "order_info": str(order_info or "").strip(),
        "created_at": now_utc,
        "updated_at": now_utc,
    }
    if extra_data:
        for key, value in extra_data.items():
            if key not in order_doc:
                order_doc[key] = value

    db = get_firestore_client()
    db.collection(ORDERS_COLLECTION).document(clean_order_id).set(order_doc)
    return order_doc


def get_order(order_id: str) -> dict[str, Any] | None:
    """
    Fetch a single order document by `order_id` from Firestore `orders`.

    Returns:
        Order dict if found, or `None` if no matching document exists.
    """
    clean_order_id = str(order_id or "").strip()
    if not clean_order_id:
        return None

    db = get_firestore_client()
    snapshot = db.collection(ORDERS_COLLECTION).document(clean_order_id).get()
    if not snapshot.exists:
        return None

    data = snapshot.to_dict() or {}
    data.setdefault("order_id", snapshot.id)
    return data


def update_order_status(
    order_id: str,
    status: str,
    vnp_data: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """
    Update an order's payment status and attach VNPAY callback/IPN payload.

    Args:
        order_id: Order document ID (`vnp_TxnRef`).
        status: New status (e.g., `"paid"`, `"failed"`, `"cancelled"`).
        vnp_data: Optional dictionary of VNPAY return/IPN fields.

    Returns:
        Updated order dictionary, or `None` if the order does not exist.
    """
    clean_order_id = str(order_id or "").strip()
    clean_status = str(status or "").strip()
    if not clean_order_id:
        raise ValueError("order_id must not be empty.")
    if not clean_status:
        raise ValueError("status must not be empty.")

    db = get_firestore_client()
    doc_ref = db.collection(ORDERS_COLLECTION).document(clean_order_id)
    snapshot = doc_ref.get()
    if not snapshot.exists:
        return None

    update_payload: dict[str, Any] = {
        "status": clean_status,
        "updated_at": datetime.now(timezone.utc),
    }
    if vnp_data is not None:
        vnp_dict = dict(vnp_data)
        update_payload["vnp_data"] = vnp_dict
        if "vnp_TransactionNo" in vnp_dict:
            update_payload["vnp_TransactionNo"] = str(vnp_dict["vnp_TransactionNo"])
        if "vnp_ResponseCode" in vnp_dict:
            update_payload["vnp_ResponseCode"] = str(vnp_dict["vnp_ResponseCode"])

    doc_ref.update(update_payload)
    updated_data = snapshot.to_dict() or {}
    updated_data.update(update_payload)
    updated_data.setdefault("order_id", snapshot.id)
    return updated_data


def _created_at_sort_key(order: dict[str, Any]) -> float:
    """Convert `created_at` (datetime, ISO string, or missing) to a sortable UTC epoch float."""
    created_at = order.get("created_at")
    if isinstance(created_at, datetime):
        if created_at.tzinfo is None:
            return created_at.replace(tzinfo=timezone.utc).timestamp()
        return created_at.timestamp()
    if isinstance(created_at, str) and created_at.strip():
        try:
            parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc).timestamp()
            return parsed.timestamp()
        except ValueError:
            return 0.0
    return 0.0


def list_orders_by_user(user_id: str) -> list[dict[str, Any]]:
    """
    Return all orders belonging to `user_id`, sorted newest first.

    Sorting is done in Python after filtering by `user_id` so the query works
    immediately without requiring a manual composite index in Firestore.
    """
    clean_user_id = str(user_id or "").strip()
    if not clean_user_id:
        return []

    db = get_firestore_client()
    query = db.collection(ORDERS_COLLECTION).where(
        filter=FieldFilter("user_id", "==", clean_user_id)
    )

    orders: list[dict[str, Any]] = []
    for snapshot in query.stream():
        data = snapshot.to_dict() or {}
        data.setdefault("order_id", snapshot.id)
        orders.append(data)

    orders.sort(key=_created_at_sort_key, reverse=True)
    return orders


# ---------------------------------------------------------------------------
# Firebase Auth REST API (`identitytoolkit.googleapis.com`)
# ---------------------------------------------------------------------------


def _get_web_api_key(api_key: str | None = None) -> str:
    """Load `FIREBASE_WEB_API_KEY` from argument or `.env`/environment."""
    load_dotenv()
    resolved = (api_key or os.getenv("FIREBASE_WEB_API_KEY", "")).strip()
    if not resolved:
        raise ValueError(
            "FIREBASE_WEB_API_KEY is not configured. "
            "Set it in your .env file before calling Firebase Auth REST APIs."
        )
    return resolved


def _call_identity_toolkit(
    action: str,
    email: str,
    password: str,
    api_key: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute a Firebase Identity Toolkit signUp/signInWithPassword request."""
    clean_email = str(email or "").strip()
    if not clean_email:
        raise ValueError("email must not be empty.")
    if not password:
        raise ValueError("password must not be empty.")

    web_api_key = _get_web_api_key(api_key)
    url = f"{FIREBASE_IDENTITY_TOOLKIT_BASE}:{action}"
    payload = {
        "email": clean_email,
        "password": password,
        "returnSecureToken": True,
    }

    try:
        response = requests.post(
            url,
            params={"key": web_api_key},
            json=payload,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise FirebaseAuthError(
            message=f"Không thể kết nối tới Firebase Auth API: {exc}",
            code="NETWORK_ERROR",
        ) from exc

    try:
        body = response.json()
    except ValueError as exc:
        raise FirebaseAuthError(
            message=f"Phản hồi không hợp lệ từ Firebase Auth API (HTTP {response.status_code}).",
            code="INVALID_RESPONSE",
            status_code=response.status_code,
        ) from exc

    if not response.ok:
        raw_error = str(body.get("error", {}).get("message", "UNKNOWN_ERROR"))
        error_code = raw_error.split(":")[0].strip()
        friendly_message = _FIREBASE_AUTH_ERROR_MESSAGES.get(error_code, raw_error)
        raise FirebaseAuthError(
            message=friendly_message,
            code=error_code,
            status_code=response.status_code,
        )

    local_id = str(body.get("localId", ""))
    return {
        "idToken": str(body.get("idToken", "")),
        "localId": local_id,
        "uid": local_id,
        "email": str(body.get("email", clean_email)),
        "refreshToken": str(body.get("refreshToken", "")),
        "expiresIn": str(body.get("expiresIn", "")),
    }


def firebase_sign_up(
    email: str,
    password: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """
    Register a new user via Firebase Auth REST API (`accounts:signUp`).

    Returns:
        Dictionary containing `idToken`, `localId` (also aliased as `uid`),
        `email`, `refreshToken`, and `expiresIn`.
    """
    return _call_identity_toolkit(
        action="signUp",
        email=email,
        password=password,
        api_key=api_key,
    )


def firebase_sign_in(
    email: str,
    password: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """
    Sign in an existing user via Firebase Auth REST API (`accounts:signInWithPassword`).

    Returns:
        Dictionary containing `idToken`, `localId` (also aliased as `uid`),
        `email`, `refreshToken`, and `expiresIn`.
    """
    return _call_identity_toolkit(
        action="signInWithPassword",
        email=email,
        password=password,
        api_key=api_key,
    )
