import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speaker_correction import rename_speaker, save_corrected_transcript


@pytest.fixture
def transcript():
    return {
        "uri": "meeting_test",
        "num_speakers": 2,
        "segments": [
            {"speaker": 1, "label": "Unidentified speaker",
             "start": 1.0, "end": 2.0, "text": "Hello"},
            {"speaker": 1, "label": "Old Name",
             "start": 2.5, "end": 3.0, "text": "How are you?"},
            {"speaker": 2, "label": "Speaker 2",
             "start": 3.5, "end": 4.0, "text": "I am fine"},
        ],
        "rtf": 0.5,
    }


def test_rename_speaker_updates_all_matching_segments(transcript):
    result = rename_speaker(transcript, 1, "Srusti")

    assert [s["label"] for s in result["segments"]] == [
        "Srusti", "Srusti", "Speaker 2"
    ]


def test_rename_preserves_original_transcript_data(transcript):
    original = json.loads(json.dumps(transcript))

    result = rename_speaker(transcript, 1, "Srusti")

    assert transcript == original
    for before, after in zip(transcript["segments"], result["segments"]):
        for field in ("speaker", "start", "end", "text"):
            assert before[field] == after[field]


def test_rename_does_not_change_other_speakers(transcript):
    result = rename_speaker(transcript, 1, "Srusti")

    assert result["segments"][2]["label"] == "Speaker 2"


@pytest.mark.parametrize("speaker_id", [0, -1, True, 1.5])
def test_rejects_invalid_speaker_id(transcript, speaker_id):
    with pytest.raises(ValueError):
        rename_speaker(transcript, speaker_id, "Srusti")


@pytest.mark.parametrize("name", ["", "   ", None])
def test_rejects_empty_or_invalid_name(transcript, name):
    with pytest.raises(ValueError):
        rename_speaker(transcript, 1, name)


def test_rejects_unknown_speaker_id(transcript):
    with pytest.raises(ValueError, match="was not found"):
        rename_speaker(transcript, 3, "Srusti")


def test_rejects_missing_segments():
    with pytest.raises(ValueError, match="segments list"):
        rename_speaker({"uri": "meeting"}, 1, "Srusti")


def test_saves_corrected_transcript_to_json(transcript, tmp_path):
    corrected = rename_speaker(transcript, 1, "Srusti")
    output = tmp_path / "corrected.json"

    saved_path = save_corrected_transcript(corrected, output)

    assert saved_path == output
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["segments"][0]["label"] == "Srusti"
    assert saved["segments"][2]["label"] == "Speaker 2"
