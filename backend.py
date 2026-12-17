"""
MyTravelHelper — FastAPI Payment & Order Backend
================================================
Connects Streamlit frontend, Firebase Auth / Cloud Firestore (`firebase_service.py`),
and VNPAY Sandbox API v2.1.0 (`vnpay_utils.py`).

Run locally with:
    uvicorn backend:app --reload --port 8000
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from typing import Any
import uuid

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

import firebase_service
import vnpay_utils

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_VNP_URL = "https://sandbox.vnpayment.vn/paymentv2/vpcpay.html"
DEFAULT_VNP_RETURN_URL = "http://localhost:8501"


# ---------------------------------------------------------------------------
# Environment Configuration Helpers (zero hard-coded secrets)
# ---------------------------------------------------------------------------


def _get_vnpay_config() -> dict[str, str]:
    """Read VNPAY configuration from environment variables (loaded from `.env`)."""
    return {
        "tmn_code": os.getenv("VNP_TMN_CODE", "").strip(),
        "hash_secret": os.getenv("VNP_HASH_SECRET", "").strip(),
        "vnp_url": os.getenv("VNP_URL", DEFAULT_VNP_URL).strip() or DEFAULT_VNP_URL,
        "return_url": os.getenv("VNP_RETURN_URL", DEFAULT_VNP_RETURN_URL).strip()
        or DEFAULT_VNP_RETURN_URL,
    }


def _extract_client_ip(request: Request) -> str:
    """Resolve client IP address safely (defaults to 127.0.0.1 for local/TestClient)."""
    forwarded_for = request.headers.get("x-forwarded-for", "").strip()
    if forwarded_for:
        first_ip = forwarded_for.split(",")[0].strip()
        if first_ip:
            return first_ip

    host = request.client.host if request.client and request.client.host else ""
    if not host or host == "testclient":
        return "127.0.0.1"
    return host


def _generate_order_id() -> str:
    """Generate a unique alphanumeric VNPAY transaction reference (`vnp_TxnRef`)."""
    timestamp = datetime.now(vnpay_utils.VNPAY_TIMEZONE).strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"MTH{timestamp}{suffix}"


def _parse_vnp_amount_vnd(raw_amount: Any) -> int:
    """Convert VNPAY `vnp_Amount` (amount_vnd * 100) back to VND safely."""
    try:
        return int(raw_amount) // 100
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# FastAPI Application & CORS
# ---------------------------------------------------------------------------

app = FastAPI(
    title="MyTravelHelper Payment Backend",
    description="FastAPI backend integrating Firebase Auth/Firestore with VNPAY Sandbox API v2.1.0.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        os.getenv("VNP_RETURN_URL", DEFAULT_VNP_RETURN_URL).strip() or DEFAULT_VNP_RETURN_URL,
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class CreateOrderRequest(BaseModel):
    amount: int = Field(..., gt=0, description="Order amount in VND (must be > 0).")
    order_info: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Order description shown on VNPAY payment page.",
    )
    service_name: str | None = Field(
        default=None,
        max_length=120,
        description="Optional travel service/package name.",
    )
    locale: str = Field(
        default="vn",
        description="VNPAY gateway display language ('vn' or 'en').",
    )

    @field_validator("order_info")
    @classmethod
    def validate_order_info(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("order_info must not be blank.")
        return cleaned

    @field_validator("service_name")
    @classmethod
    def normalize_service_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class CreateOrderResponse(BaseModel):
    order_id: str
    payment_url: str
    amount: int
    status: str
    order_info: str
    service_name: str | None = None


class VnpayReturnResponse(BaseModel):
    is_valid: bool
    is_success: bool
    response_code: str
    message: str
    txn_ref: str
    amount: int
    transaction_no: str = ""
    bank_code: str = ""
    pay_date: str = ""


class VnpayIpnResponse(BaseModel):
    RspCode: str
    Message: str


# ---------------------------------------------------------------------------
# Firebase Auth Dependency
# ---------------------------------------------------------------------------


def get_current_user(
    authorization: str | None = Header(default=None),
) -> dict[str, str]:
    """
    FastAPI dependency authenticating requests via `Authorization: Bearer <id_token>`.

    Verifies the token with `firebase_service.verify_id_token` and returns
    `{"uid": ..., "email": ...}`. Raises HTTP 401 Unauthorized on any failure.
    """
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header. Expected 'Bearer <id_token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    id_token = parts[1].strip()
    try:
        decoded = firebase_service.verify_id_token(id_token)
    except Exception as exc:
        logger.warning("Firebase ID token verification failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Firebase ID token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    uid = str(decoded.get("uid") or decoded.get("user_id") or decoded.get("sub") or "").strip()
    if not uid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Firebase token is missing user identifier (uid).",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "uid": uid,
        "email": str(decoded.get("email") or "").strip(),
    }


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Server health-check endpoint."""
    return {
        "status": "ok",
        "service": "MyTravelHelper Payment Backend",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/api/orders/create", response_model=CreateOrderResponse, tags=["Orders"])
def create_order_endpoint(
    payload: CreateOrderRequest,
    request: Request,
    current_user: dict[str, str] = Depends(get_current_user),
) -> CreateOrderResponse:
    """
    Create a pending order in Cloud Firestore and return a signed VNPAY payment URL.
    """
    vnp_cfg = _get_vnpay_config()
    if not vnp_cfg["tmn_code"] or not vnp_cfg["hash_secret"]:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="VNPAY server configuration is incomplete (VNP_TMN_CODE / VNP_HASH_SECRET).",
        )

    order_id = _generate_order_id()
    client_ip = _extract_client_ip(request)

    payment_url = vnpay_utils.build_payment_url(
        order_id=order_id,
        amount_vnd=payload.amount,
        order_info=payload.order_info,
        ip_addr=client_ip,
        return_url=vnp_cfg["return_url"],
        tmn_code=vnp_cfg["tmn_code"],
        hash_secret=vnp_cfg["hash_secret"],
        vnp_url=vnp_cfg["vnp_url"],
        locale=payload.locale,
    )

    extra_data: dict[str, Any] = {}
    if payload.service_name is not None:
        extra_data["service_name"] = payload.service_name

    user_email = current_user["email"] or f"{current_user['uid']}@firebase.local"
    order_doc = firebase_service.create_order(
        order_id=order_id,
        user_id=current_user["uid"],
        email=user_email,
        amount=payload.amount,
        order_info=payload.order_info,
        extra_data=extra_data or None,
    )

    return CreateOrderResponse(
        order_id=order_doc["order_id"],
        payment_url=payment_url,
        amount=int(order_doc["amount"]),
        status=str(order_doc["status"]),
        order_info=str(order_doc["order_info"]),
        service_name=order_doc.get("service_name"),
    )


@app.get("/api/orders", tags=["Orders"])
def list_user_orders_endpoint(
    current_user: dict[str, str] = Depends(get_current_user),
) -> dict[str, Any]:
    """Return all orders belonging to the authenticated user."""
    orders = firebase_service.list_orders_by_user(current_user["uid"])
    return {
        "orders": orders,
        "count": len(orders),
    }


@app.get("/api/vnpay/return", response_model=VnpayReturnResponse, tags=["VNPAY"])
def vnpay_return_endpoint(request: Request) -> VnpayReturnResponse:
    """
    Verify VNPAY Return URL signature and return display status ONLY.

    IMPORTANT: This endpoint NEVER writes to or updates Cloud Firestore;
    order state transitions are strictly handled by `/api/vnpay/ipn`.
    """
    params = dict(request.query_params)
    vnp_cfg = _get_vnpay_config()

    is_valid = vnpay_utils.verify_vnpay_signature(params, vnp_cfg["hash_secret"])
    response_code = str(params.get("vnp_ResponseCode", "")).strip()
    transaction_status = str(params.get("vnp_TransactionStatus", "")).strip()
    txn_ref = str(params.get("vnp_TxnRef", "")).strip()
    amount_vnd = _parse_vnp_amount_vnd(params.get("vnp_Amount"))

    if not is_valid:
        return VnpayReturnResponse(
            is_valid=False,
            is_success=False,
            response_code=response_code,
            message="Chữ ký không hợp lệ (Invalid signature).",
            txn_ref=txn_ref,
            amount=amount_vnd,
            transaction_no=str(params.get("vnp_TransactionNo", "")).strip(),
            bank_code=str(params.get("vnp_BankCode", "")).strip(),
            pay_date=str(params.get("vnp_PayDate", "")).strip(),
        )

    is_success = response_code == "00" and (
        not transaction_status or transaction_status == "00"
    )
    message = vnpay_utils.get_response_message(response_code)

    return VnpayReturnResponse(
        is_valid=True,
        is_success=is_success,
        response_code=response_code,
        message=message,
        txn_ref=txn_ref,
        amount=amount_vnd,
        transaction_no=str(params.get("vnp_TransactionNo", "")).strip(),
        bank_code=str(params.get("vnp_BankCode", "")).strip(),
        pay_date=str(params.get("vnp_PayDate", "")).strip(),
    )


async def _extract_ipn_params(request: Request) -> dict[str, Any]:
    """Extract VNPAY IPN parameters from query string (GET/POST) or POST body."""
    params: dict[str, Any] = dict(request.query_params)
    if request.method == "POST" and not params:
        content_type = request.headers.get("content-type", "").lower()
        try:
            if "application/json" in content_type:
                body = await request.json()
                if isinstance(body, dict):
                    params.update(body)
            elif "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
                form = await request.form()
                params.update(dict(form))
        except Exception as exc:
            logger.debug("Could not parse POST IPN body: %s", exc)
    return params


@app.api_route(
    "/api/vnpay/ipn",
    methods=["GET", "POST"],
    response_model=VnpayIpnResponse,
    tags=["VNPAY"],
)
async def vnpay_ipn_endpoint(request: Request) -> VnpayIpnResponse:
    """
    Process VNPAY Instant Payment Notification (IPN) following strict validation order:
      1. Verify HMAC-SHA512 signature -> RspCode "97" on failure.
      2. Check order existence in Firestore -> RspCode "01" if missing.
      3. Validate amount (`int(order["amount"]) * 100 == int(vnp_Amount)`) -> RspCode "04".
      4. Enforce idempotency (`order["status"] == "pending"`) -> RspCode "02".
      5. Update order status & VNPAY metadata in Firestore -> RspCode "00".
    """
    params = await _extract_ipn_params(request)
    vnp_cfg = _get_vnpay_config()

    # 1. Verify signature
    if not vnpay_utils.verify_vnpay_signature(params, vnp_cfg["hash_secret"]):
        return VnpayIpnResponse(RspCode="97", Message="Invalid signature")

    # 2. Verify order exists in Firestore
    txn_ref = str(params.get("vnp_TxnRef", "")).strip()
    if not txn_ref:
        return VnpayIpnResponse(RspCode="01", Message="Order not found")

    try:
        order = firebase_service.get_order(txn_ref)
    except Exception as exc:
        logger.exception("Firestore error looking up order %s during IPN: %s", txn_ref, exc)
        return VnpayIpnResponse(RspCode="99", Message="Unknown error")

    if order is None:
        return VnpayIpnResponse(RspCode="01", Message="Order not found")

    # 3. Verify amount matches (`int(order["amount"]) * 100 == int(vnp_Amount)`)
    try:
        expected_vnp_amount = int(order["amount"]) * 100
        received_vnp_amount = int(params.get("vnp_Amount"))  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError):
        return VnpayIpnResponse(RspCode="04", Message="Invalid amount")

    if expected_vnp_amount != received_vnp_amount:
        return VnpayIpnResponse(RspCode="04", Message="Invalid amount")

    # 4. Idempotency check (must still be pending)
    if str(order.get("status", "")).strip() != "pending":
        return VnpayIpnResponse(RspCode="02", Message="Order already confirmed")

    # 5. Compute final order status and update Firestore
    response_code = str(params.get("vnp_ResponseCode", "")).strip()
    transaction_status = str(params.get("vnp_TransactionStatus", "")).strip()
    transaction_no = str(params.get("vnp_TransactionNo", "")).strip()

    if response_code == "00" and transaction_status == "00":
        new_status = "paid"
    elif response_code == "24":
        new_status = "canceled"
    else:
        new_status = "failed"

    vnp_payload: dict[str, Any] = {
        "vnp_TransactionNo": transaction_no,
        "vnp_ResponseCode": response_code,
        "vnp_TransactionStatus": transaction_status,
        "vnp_Amount": str(received_vnp_amount),
        "vnp_BankCode": str(params.get("vnp_BankCode", "")).strip(),
        "vnp_BankTranNo": str(params.get("vnp_BankTranNo", "")).strip(),
        "vnp_CardType": str(params.get("vnp_CardType", "")).strip(),
        "vnp_PayDate": str(params.get("vnp_PayDate", "")).strip(),
    }

    try:
        updated = firebase_service.update_order_status(
            order_id=txn_ref,
            status=new_status,
            vnp_data=vnp_payload,
        )
    except Exception as exc:
        logger.exception("Firestore error updating order %s during IPN: %s", txn_ref, exc)
        return VnpayIpnResponse(RspCode="99", Message="Unknown error")

    if updated is None:
        return VnpayIpnResponse(RspCode="01", Message="Order not found")

    return VnpayIpnResponse(RspCode="00", Message="Confirm Success")
