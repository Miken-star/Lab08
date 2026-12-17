"""
MyTravelHelper — Standalone VNPAY API v2.1.0 Utility Module
===========================================================
Provides pure, decoupled helpers for VNPAY Sandbox/Production payment integration:
  - Order info sanitization (Vietnamese diacritic stripping & special char removal).
  - Signed VNPAY v2.1.0 payment URL construction (HMAC-SHA512, GMT+7 timestamps).
  - Constant-time callback/IPN signature verification (`hmac.compare_digest`).
  - Standard VNPAY response code descriptions (`VNPAY_RESPONSE_MESSAGES`).

Zero secrets are hard-coded in this module; callers must supply `tmn_code`,
`hash_secret`, `vnp_url`, and `return_url` from environment configuration.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import re
from typing import Any
from urllib.parse import quote_plus

from unidecode import unidecode

VNPAY_VERSION = "2.1.0"
VNPAY_COMMAND_PAY = "pay"
VNPAY_CURR_CODE = "VND"
VNPAY_DEFAULT_ORDER_TYPE = "other"
VNPAY_TIMEZONE = timezone(timedelta(hours=7))

_FORBIDDEN_ORDER_INFO_CHARS_RE = re.compile(r"[%&=?#]")
_WHITESPACE_RE = re.compile(r"\s+")

VNPAY_RESPONSE_MESSAGES: dict[str, str] = {
    "00": "Giao dịch thành công",
    "07": "Trừ tiền thành công. Giao dịch bị nghi ngờ (liên quan tới lừa đảo, giao dịch bất thường).",
    "09": "Giao dịch không thành công do: Thẻ/Tài khoản của khách hàng chưa đăng ký dịch vụ InternetBanking tại ngân hàng.",
    "10": "Giao dịch không thành công do: Khách hàng xác thực thông tin thẻ/tài khoản không đúng quá 3 lần.",
    "11": "Giao dịch không thành công do: Đã hết hạn chờ thanh toán. Xin quý khách vui lòng thực hiện lại giao dịch.",
    "12": "Giao dịch không thành công do: Thẻ/Tài khoản của khách hàng bị khóa.",
    "24": "Giao dịch không thành công do: Khách hàng hủy giao dịch.",
    "51": "Giao dịch không thành công do: Tài khoản của quý khách không đủ số dư để thực hiện giao dịch.",
    "65": "Giao dịch không thành công do: Tài khoản của quý khách đã vượt quá hạn mức giao dịch trong ngày.",
    "75": "Ngân hàng thanh toán đang bảo trì.",
    "99": "Các lỗi khác (lỗi còn lại, không có trong danh sách mã lỗi đã liệt kê).",
}


def sanitize_order_info(text: str) -> str:
    """
    Remove Vietnamese diacritics via `unidecode` and strip special characters
    (`%`, `&`, `=`, `?`, `#`) prohibited or unsafe in VNPAY `vnp_OrderInfo`.
    """
    if not text:
        return ""
    ascii_text = unidecode(str(text))
    cleaned = _FORBIDDEN_ORDER_INFO_CHARS_RE.sub("", ascii_text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _build_canonical_query(params: Mapping[str, Any]) -> str:
    """
    Sort parameters alphabetically by key and URL-encode using `quote_plus`,
    following VNPAY API v2.1.0 canonical hash-data formatting.
    """
    sorted_items = sorted(params.items(), key=lambda item: str(item[0]))
    return "&".join(
        f"{quote_plus(str(key))}={quote_plus(str(value))}"
        for key, value in sorted_items
        if value is not None and str(value) != ""
    )


def _hmac_sha512(hash_secret: str, data: str) -> str:
    """Compute lowercase hexadecimal HMAC-SHA512 digest."""
    return hmac.new(
        hash_secret.encode("utf-8"),
        data.encode("utf-8"),
        hashlib.sha512,
    ).hexdigest()


def build_payment_url(
    order_id: str,
    amount_vnd: int,
    order_info: str,
    ip_addr: str,
    return_url: str,
    tmn_code: str,
    hash_secret: str,
    vnp_url: str,
    locale: str = "vn",
    expire_minutes: int = 15,
) -> str:
    """
    Build a signed VNPAY API v2.1.0 payment redirect URL.

    Args:
        order_id: Unique merchant transaction reference (`vnp_TxnRef`).
        amount_vnd: Order total in VND (multiplied by 100 per VNPAY spec).
        order_info: Human-readable order description (sanitized automatically).
        ip_addr: Client IPv4/IPv6 address (`vnp_IpAddr`).
        return_url: Callback URL VNPAY redirects the user back to (`vnp_ReturnUrl`).
        tmn_code: VNPAY Terminal/Merchant Code (`vnp_TmnCode`).
        hash_secret: VNPAY HMAC-SHA512 secret key.
        vnp_url: VNPAY payment gateway endpoint URL.
        locale: Payment page language (`"vn"` or `"en"`). Defaults to `"vn"`.
        expire_minutes: Payment link validity duration in minutes. Defaults to 15.

    Returns:
        Full VNPAY payment URL with sorted query parameters and `vnp_SecureHash`.

    Raises:
        ValueError: If required fields are missing or `amount_vnd` / `expire_minutes` <= 0.
    """
    order_id_str = str(order_id or "").strip()
    if not order_id_str:
        raise ValueError("order_id must not be empty.")

    amount_int = int(amount_vnd)
    if amount_int <= 0:
        raise ValueError("amount_vnd must be greater than 0.")

    if expire_minutes <= 0:
        raise ValueError("expire_minutes must be greater than 0.")

    if not tmn_code or not tmn_code.strip():
        raise ValueError("tmn_code must not be empty.")
    if not hash_secret or not hash_secret.strip():
        raise ValueError("hash_secret must not be empty.")
    if not vnp_url or not vnp_url.strip():
        raise ValueError("vnp_url must not be empty.")
    if not return_url or not return_url.strip():
        raise ValueError("return_url must not be empty.")

    clean_order_info = sanitize_order_info(order_info)
    if not clean_order_info:
        clean_order_info = sanitize_order_info(f"Thanh toan don hang {order_id_str}")

    clean_ip = str(ip_addr or "").strip() or "127.0.0.1"
    clean_locale = str(locale or "vn").strip().lower() or "vn"

    now_gmt7 = datetime.now(VNPAY_TIMEZONE)
    expire_gmt7 = now_gmt7 + timedelta(minutes=expire_minutes)

    vnp_params: dict[str, str | int] = {
        "vnp_Version": VNPAY_VERSION,
        "vnp_Command": VNPAY_COMMAND_PAY,
        "vnp_TmnCode": tmn_code.strip(),
        "vnp_Amount": amount_int * 100,
        "vnp_CurrCode": VNPAY_CURR_CODE,
        "vnp_TxnRef": order_id_str,
        "vnp_OrderInfo": clean_order_info,
        "vnp_OrderType": VNPAY_DEFAULT_ORDER_TYPE,
        "vnp_Locale": clean_locale,
        "vnp_ReturnUrl": return_url.strip(),
        "vnp_IpAddr": clean_ip,
        "vnp_CreateDate": now_gmt7.strftime("%Y%m%d%H%M%S"),
        "vnp_ExpireDate": expire_gmt7.strftime("%Y%m%d%H%M%S"),
    }

    query_string = _build_canonical_query(vnp_params)
    secure_hash = _hmac_sha512(hash_secret.strip(), query_string)

    base_url = vnp_url.strip()
    separator = "&" if "?" in base_url else "?"
    return f"{base_url}{separator}{query_string}&vnp_SecureHash={secure_hash}"


def verify_vnpay_signature(params: Mapping[str, Any], hash_secret: str) -> bool:
    """
    Verify the HMAC-SHA512 `vnp_SecureHash` signature on VNPAY Return/IPN parameters.

    Excludes `vnp_SecureHash` and `vnp_SecureHashType`, sorts the remaining `vnp_*`
    parameters alphabetically by key, encodes with `urllib.parse.quote_plus`, computes
    HMAC-SHA512 using `hash_secret`, and compares using `hmac.compare_digest`.

    Args:
        params: Mapping of query parameters received from VNPAY (not mutated).
        hash_secret: VNPAY HMAC-SHA512 secret key.

    Returns:
        True if the signature is present and valid; False otherwise.
    """
    if not params or not hash_secret or not hash_secret.strip():
        return False

    # Normalize values (supports both plain dict and urllib.parse.parse_qs list values)
    normalized: dict[str, str] = {}
    for key, raw_value in params.items():
        if isinstance(raw_value, (list, tuple)):
            if not raw_value:
                continue
            value = raw_value[0]
        else:
            value = raw_value
        if value is None:
            continue
        normalized[str(key)] = str(value)

    received_hash = normalized.pop("vnp_SecureHash", "").strip()
    normalized.pop("vnp_SecureHashType", None)

    if not received_hash:
        return False

    vnp_only_params = {
        k: v
        for k, v in normalized.items()
        if k.startswith("vnp_") and v != ""
    }
    if not vnp_only_params:
        return False

    hash_data = _build_canonical_query(vnp_only_params)
    expected_hash = _hmac_sha512(hash_secret.strip(), hash_data)
    return hmac.compare_digest(expected_hash.lower(), received_hash.lower())


def get_response_message(response_code: str) -> str:
    """Return the Vietnamese message for a VNPAY response code."""
    code = str(response_code or "").strip()
    return VNPAY_RESPONSE_MESSAGES.get(
        code,
        f"Mã phản hồi không xác định ({code or 'N/A'}).",
    )
