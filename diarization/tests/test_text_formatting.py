import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from asr.text_formatting import format_transcript


def test_capitalizes_first_character():
    assert format_transcript("hello everyone") == "Hello everyone"


def test_capitalizes_after_sentence_punctuation():
    assert format_transcript("hello. how are you? i am fine!") == (
        "Hello. How are you? I am fine!"
    )


def test_normalizes_whitespace():
    assert format_transcript("  hello   everyone.\n  welcome  ") == (
        "Hello everyone. Welcome"
    )


def test_preserves_existing_punctuation():
    assert format_transcript("hello, everyone! how are you?") == (
        "Hello, everyone! How are you?"
    )


def test_does_not_add_punctuation():
    assert format_transcript("hello everyone") == "Hello everyone"


def test_empty_input():
    assert format_transcript("") == ""


def test_whitespace_only_input():
    assert format_transcript("   \n  ") == ""
