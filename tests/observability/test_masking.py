"""One masker for traces, logs and (later) agent replies: secrets and PII never leave the process."""

from airline_agents.observability.masking import mask_data, mask_text

# ---------------------------------------------------------------- secrets


def test_gemini_key_in_a_litellm_error_url_is_redacted():
    err = "429 for url https://generativelanguage.googleapis.com/v1/models:gen?key=AIzaSyA1b2C3d4E5f6G7h8I9j0KLMnop"
    masked = mask_text(err)
    assert "AIza" not in masked
    assert "key=<redacted>" in masked


def test_known_key_shapes_are_redacted():
    for secret in (
        "sk-proj-abcdefghijklmnop",
        "sk-lf-1234abcd-5678",
        "pk-lf-1234abcd-5678",
        "AIzaSyA1b2C3d4E5f6G7h8I9j0KLMnop",
    ):
        assert secret not in mask_text(f"token {secret} here"), secret


def test_secret_env_values_are_redacted(monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "very-secret-value-123456")
    assert "very-secret-value-123456" not in mask_text("got very-secret-value-123456 back")


# ---------------------------------------------------------------- PII in free text


def test_card_numbers_keep_only_the_last_four():
    assert mask_text("card 4111 1111 1111 1234 please") == "card ****1234 please"
    assert mask_text("card 4111-1111-1111-1234") == "card ****1234"
    assert mask_text("4111111111111234") == "****1234"


def test_emails_are_masked():
    assert mask_text("mail me at mia.li@example.com") == "mail me at <email>"


def test_birth_dates_are_masked_but_flight_dates_are_kept():
    text = "born 1990-04-05, flying on 2024-05-20"
    assert mask_text(text) == "born <date>, flying on 2024-05-20"


def test_passport_like_numbers_are_masked():
    assert mask_text("passport X12345678") == "passport <passport>"


def test_airline_ids_are_not_touched():
    text = (
        "user mia_li_3668 res AIXC49 flight HAT001 pay credit_card_4421486 cert certificate_7504069"
    )
    assert mask_text(text) == text


# ---------------------------------------------------------------- structured data


def test_structured_data_masks_by_key_and_by_content():
    data = {
        "user_id": "mia_li_3668",
        "email": "mia.li@example.com",
        "dob": "1990-04-05",
        "passengers": [{"first_name": "Mia", "dob": "2012-01-01"}],
        "payment_methods": {
            "credit_card_4421486": {"source": "credit_card", "brand": "visa", "last_four": "7447"}
        },
        "flights": [{"flight_number": "HAT001", "date": "2024-05-16"}],
        "note": "card 4111 1111 1111 1234",
    }
    masked = mask_data(data)
    assert masked["user_id"] == "mia_li_3668"
    assert masked["email"] == "<email>"
    assert masked["dob"] == "<date>"
    assert masked["passengers"][0] == {"first_name": "Mia", "dob": "<date>"}
    assert masked["payment_methods"]["credit_card_4421486"]["last_four"] == "7447"
    assert masked["flights"][0]["date"] == "2024-05-16"
    assert masked["note"] == "card ****1234"
    assert data["dob"] == "1990-04-05"  # input is not mutated


def test_json_strings_are_masked_too():
    """Tool results travel as JSON text; masking must reach inside them."""
    raw = '{"email": "mia.li@example.com", "dob": "1990-04-05", "user_id": "mia_li_3668"}'
    masked = mask_text(raw)
    assert "mia.li@example.com" not in masked
    assert "1990-04-05" not in masked
    assert "mia_li_3668" in masked


def test_non_text_values_pass_through():
    assert mask_data({"n": 3, "ok": True, "none": None}) == {"n": 3, "ok": True, "none": None}
