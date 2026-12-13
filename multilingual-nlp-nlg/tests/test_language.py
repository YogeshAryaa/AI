from app.nlp.language_detection import detect_language, select_language
from app.nlp.normalization import normalize_text, split_sentences
from app.nlp.entity_extraction import extract_numbers, entity_keys

SUP = ["en", "hi", "hinglish"]


def sel(text, explicit="auto", session=""):
    d = detect_language(text)
    return select_language(explicit, d, session, SUP, "en", 0.8, 3, len(text.split()))


def test_detects_three_languages():
    assert detect_language("What were October sales?").language == "en"
    assert detect_language("अक्टूबर की बिक्री कितनी थी?").language == "hi"
    assert detect_language("October ki sales kitni thi?").language == "hinglish"


def test_priority_explicit_then_detected_then_session_then_default():
    assert sel("What were October sales?", explicit="hi") == ("hi", "explicit_override")
    assert sel("What were October sales?")[0] == "en"
    assert sel("Kya?", session="hinglish")[0] == "hinglish"
    assert sel("OK", session="hi")[0] == "hi"
    assert sel("OK")[1] in ("configured_default", "detected_low_confidence")


def test_unicode_and_hinglish_preserved():
    t = normalize_text("  October   ki\u200b sales  kitni thi?  ")
    assert t == "October ki sales kitni thi?"
    assert normalize_text("फ़रवरी") == normalize_text("फ़रवरी")


def test_sentence_split_hindi_and_abbrev():
    assert len(split_sentences("बिक्री 15 लाख थी। खर्च 5 लाख था।")) == 2
    assert len(split_sentences("Sales were Rs. 15 lakh. Costs fell.")) == 2


def test_numbers_dates_currency():
    n = extract_numbers("Sales were INR 15 lakh and ₹2.5 crore in 2024.")
    assert [(x.currency, x.unit, x.value) for x in n[:2]] == [("INR", "lakh", 15.0), ("INR", "crore", 2.5)]
    assert n[2].is_year
    assert extract_numbers("बिक्री १५ लाख रुपये थी")[0].value == 15.0
    assert "month:10" in entity_keys("अक्टूबर") and "month:10" in entity_keys("October")
