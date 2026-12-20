from guardrails.pii import find_pii, luhn_valid, redact, verhoeff_check_digit, verhoeff_valid


def make_aadhaar(first11: str) -> str:
    return first11 + verhoeff_check_digit(first11)


def test_verhoeff_roundtrip():
    num = make_aadhaar("23456789012")
    assert verhoeff_valid(num)
    bad = num[:-1] + str((int(num[-1]) + 1) % 10)
    assert not verhoeff_valid(bad)


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


def test_aadhaar_requires_checksum():
    good = make_aadhaar("98765432101")
    bad = good[:-1] + str((int(good[-1]) + 1) % 10)
    assert [f.type for f in find_pii(f"id {good[:4]} {good[4:8]} {good[8:]}")] == ["AADHAAR"]
    assert find_pii(f"order number {bad}") == []


def test_card_requires_luhn():
    assert [f.type for f in find_pii("card 4111 1111 1111 1111")] == ["CREDIT_CARD"]
    assert find_pii("ref 4111 1111 1111 1112") == []


def test_indian_ids_and_contacts():
    text = "Mail a.b@example.com or call +91 98765 43210, PAN ABCPS1234K, IFSC HDFC0001234, UPI ravi@okaxis"
    types = [f.type for f in find_pii(text)]
    assert types == ["EMAIL", "PHONE_IN", "PAN", "IFSC", "UPI_ID"]


def test_phone_not_matched_in_plain_numbers():
    assert find_pii("The population was 12345678 in 2011") == []


def test_redact_numbers_placeholders_per_type():
    out, found = redact("x@a.com and y@b.com, call 9876543210")
    assert out == "[EMAIL_1] and [EMAIL_2], call [PHONE_IN_1]"
    assert len(found) == 3


def test_ipv4_range_checked():
    assert [f.type for f in find_pii("server 192.168.1.20")] == ["IPV4"]
    assert find_pii("version 999.1.1.1") == []
