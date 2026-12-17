"""
Pytest suite for the standalone `vnpay_utils.py` module (VNPAY API v2.1.0).

Run with:
    pytest -v test_vnpay_utils.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
from urllib.parse import parse_qsl, quote_plus, urlparse

import pytest

from vnpay_utils import (
    VNPAY_RESPONSE_MESSAGES,
    VNPAY_TIMEZONE,
    build_payment_url,
    get_response_message,
    sanitize_order_info,
    verify_vnpay_signature,
)

TEST_TMN_CODE = "DEMOTMN1"
TEST_HASH_SECRET = "TEST_VNPAY_SECRET_KEY_FOR_UNIT_TESTS_ONLY"
TEST_VNP_URL = "https://sandbox.vnpayment.vn/paymentv2/vpcpay.html"
TEST_RETURN_URL = "http://localhost:8501"


def _sign_params(params: dict[str, str], secret: str) -> str:
    """Helper to independently compute VNPAY v2.1.0 HMAC-SHA512 signature."""
    sorted_items = sorted(params.items(), key=lambda kv: kv[0])
    hash_data = "&".join(f"{quote_plus(k)}={quote_plus(v)}" for k, v in sorted_items)
    return hmac.new(secret.encode("utf-8"), hash_data.encode("utf-8"), hashlib.sha512).hexdigest()


class TestSanitizeOrderInfo:
    def test_strips_vietnamese_diacritics_and_special_chars(self) -> None:
        raw = "Đặt tour Đà Nẵng - 2 đêm & 100% ưu đãi? #VIP=1"
        cleaned = sanitize_order_info(raw)

        assert cleaned == "Dat tour Da Nang - 2 dem 100 uu dai VIP1"
        assert cleaned.isascii()
        for forbidden in ("%", "&", "=", "?", "#"):
            assert forbidden not in cleaned

    def test_empty_and_whitespace_input(self) -> None:
        assert sanitize_order_info("") == ""
        assert sanitize_order_info("   ") == ""


class TestBuildPaymentUrl:
    def test_payment_url_format_params_and_signature(self) -> None:
        before_gmt7 = datetime.now(VNPAY_TIMEZONE).replace(microsecond=0)
        payment_url = build_payment_url(
            order_id="MTH20261217001",
            amount_vnd=250_000,
            order_info="Thanh toán gói MyTravelHelper Pro #1 & 100%?",
            ip_addr="127.0.0.1",
            return_url=TEST_RETURN_URL,
            tmn_code=TEST_TMN_CODE,
            hash_secret=TEST_HASH_SECRET,
            vnp_url=TEST_VNP_URL,
            locale="vn",
            expire_minutes=15,
        )
        after_gmt7 = datetime.now(VNPAY_TIMEZONE).replace(microsecond=0)

        parsed = urlparse(payment_url)
        assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == TEST_VNP_URL

        query_pairs = parse_qsl(parsed.query, strict_parsing=True)
        keys = [k for k, _ in query_pairs]
        assert keys[-1] == "vnp_SecureHash"
        # All parameters before vnp_SecureHash must be sorted alphabetically
        signed_keys = keys[:-1]
        assert signed_keys == sorted(signed_keys)

        params = dict(query_pairs)
        assert params["vnp_Version"] == "2.1.0"
        assert params["vnp_Command"] == "pay"
        assert params["vnp_CurrCode"] == "VND"
        assert params["vnp_OrderType"] == "other"
        assert params["vnp_TmnCode"] == TEST_TMN_CODE
        assert params["vnp_Amount"] == str(250_000 * 100)
        assert params["vnp_TxnRef"] == "MTH20261217001"
        assert params["vnp_OrderInfo"] == "Thanh toan goi MyTravelHelper Pro 1 100"
        assert params["vnp_Locale"] == "vn"
        assert params["vnp_ReturnUrl"] == TEST_RETURN_URL
        assert params["vnp_IpAddr"] == "127.0.0.1"

        # Validate GMT+7 yyyyMMddHHmmss timestamps and 15-minute expiry delta
        create_dt = datetime.strptime(params["vnp_CreateDate"], "%Y%m%d%H%M%S").replace(
            tzinfo=timezone(timedelta(hours=7))
        )
        expire_dt = datetime.strptime(params["vnp_ExpireDate"], "%Y%m%d%H%M%S").replace(
            tzinfo=timezone(timedelta(hours=7))
        )
        assert before_gmt7 <= create_dt <= after_gmt7
        assert expire_dt - create_dt == timedelta(minutes=15)

        # Validate HMAC-SHA512 hex digest (128 hex chars)
        secure_hash = params["vnp_SecureHash"]
        assert len(secure_hash) == 128
        expected_hash = _sign_params(
            {k: v for k, v in params.items() if k != "vnp_SecureHash"},
            TEST_HASH_SECRET,
        )
        assert secure_hash == expected_hash

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"order_id": ""},
            {"amount_vnd": 0},
            {"amount_vnd": -50_000},
            {"expire_minutes": 0},
            {"tmn_code": ""},
            {"hash_secret": ""},
            {"vnp_url": ""},
            {"return_url": ""},
        ],
    )
    def test_invalid_arguments_raise_value_error(self, kwargs: dict) -> None:
        base_kwargs = {
            "order_id": "MTH001",
            "amount_vnd": 100_000,
            "order_info": "Test order",
            "ip_addr": "127.0.0.1",
            "return_url": TEST_RETURN_URL,
            "tmn_code": TEST_TMN_CODE,
            "hash_secret": TEST_HASH_SECRET,
            "vnp_url": TEST_VNP_URL,
        }
        base_kwargs.update(kwargs)
        with pytest.raises(ValueError):
            build_payment_url(**base_kwargs)


class TestVerifyVnpaySignature:
    def test_valid_signature_from_built_url_returns_true(self) -> None:
        payment_url = build_payment_url(
            order_id="MTH20261217002",
            amount_vnd=500_000,
            order_info="Đặt phòng khách sạn Hà Nội",
            ip_addr="192.168.1.10",
            return_url=TEST_RETURN_URL,
            tmn_code=TEST_TMN_CODE,
            hash_secret=TEST_HASH_SECRET,
            vnp_url=TEST_VNP_URL,
        )
        params = dict(parse_qsl(urlparse(payment_url).query))
        original_snapshot = dict(params)

        assert verify_vnpay_signature(params, TEST_HASH_SECRET) is True
        # Ensure input dictionary is never mutated
        assert params == original_snapshot

    def test_valid_callback_with_secure_hash_type_returns_true(self) -> None:
        callback_params = {
            "vnp_Amount": "15000000",
            "vnp_BankCode": "NCB",
            "vnp_BankTranNo": "VNP142536",
            "vnp_CardType": "ATM",
            "vnp_OrderInfo": "Thanh toan don hang MTH003",
            "vnp_PayDate": "20261217210000",
            "vnp_ResponseCode": "00",
            "vnp_TmnCode": TEST_TMN_CODE,
            "vnp_TransactionNo": "14253678",
            "vnp_TransactionStatus": "00",
            "vnp_TxnRef": "MTH003",
        }
        callback_params["vnp_SecureHash"] = _sign_params(callback_params, TEST_HASH_SECRET).upper()
        callback_params["vnp_SecureHashType"] = "HMACSHA512"

        assert verify_vnpay_signature(callback_params, TEST_HASH_SECRET) is True

    def test_modified_signature_returns_false(self) -> None:
        payment_url = build_payment_url(
            order_id="MTH20261217004",
            amount_vnd=100_000,
            order_info="Tour Phu Quoc",
            ip_addr="127.0.0.1",
            return_url=TEST_RETURN_URL,
            tmn_code=TEST_TMN_CODE,
            hash_secret=TEST_HASH_SECRET,
            vnp_url=TEST_VNP_URL,
        )
        params = dict(parse_qsl(urlparse(payment_url).query))

        # Flip the last character of the valid hash
        original_hash = params["vnp_SecureHash"]
        tampered_char = "0" if original_hash[-1] != "0" else "1"
        params["vnp_SecureHash"] = original_hash[:-1] + tampered_char

        assert verify_vnpay_signature(params, TEST_HASH_SECRET) is False

    def test_tampered_amount_returns_false(self) -> None:
        payment_url = build_payment_url(
            order_id="MTH20261217005",
            amount_vnd=300_000,
            order_info="Tour Sapa",
            ip_addr="127.0.0.1",
            return_url=TEST_RETURN_URL,
            tmn_code=TEST_TMN_CODE,
            hash_secret=TEST_HASH_SECRET,
            vnp_url=TEST_VNP_URL,
        )
        params = dict(parse_qsl(urlparse(payment_url).query))
        params["vnp_Amount"] = "100"  # Tampered amount

        assert verify_vnpay_signature(params, TEST_HASH_SECRET) is False

    def test_wrong_secret_or_missing_hash_returns_false(self) -> None:
        payment_url = build_payment_url(
            order_id="MTH20261217006",
            amount_vnd=100_000,
            order_info="Tour Hue",
            ip_addr="127.0.0.1",
            return_url=TEST_RETURN_URL,
            tmn_code=TEST_TMN_CODE,
            hash_secret=TEST_HASH_SECRET,
            vnp_url=TEST_VNP_URL,
        )
        params = dict(parse_qsl(urlparse(payment_url).query))

        assert verify_vnpay_signature(params, "WRONG_SECRET") is False
        assert verify_vnpay_signature({}, TEST_HASH_SECRET) is False

        params_without_hash = {k: v for k, v in params.items() if k != "vnp_SecureHash"}
        assert verify_vnpay_signature(params_without_hash, TEST_HASH_SECRET) is False


class TestVnpayResponseMessages:
    def test_all_common_response_codes_present(self) -> None:
        required_codes = ("00", "07", "09", "10", "11", "12", "24", "51", "65", "75", "99")
        for code in required_codes:
            assert code in VNPAY_RESPONSE_MESSAGES
            assert isinstance(VNPAY_RESPONSE_MESSAGES[code], str)
            assert len(VNPAY_RESPONSE_MESSAGES[code].strip()) > 0

        assert get_response_message("00") == VNPAY_RESPONSE_MESSAGES["00"]
        assert "không xác định" in get_response_message("88").lower()
