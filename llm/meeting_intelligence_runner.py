#!/usr/bin/env python3

"""
========================================================================
GX9 MEMO V6 - MEETING INTELLIGENCE RUNNER
========================================================================

PURPOSE
-------
This file is the execution layer for the GX9 Memo meeting-intelligence
stage.

It performs the following steps:

    1. Find the latest speaker-attributed meeting transcript.
    2. Read the transcript from disk.
    3. Send the transcript to the configured LLM.
    4. Ask the LLM to extract structured meeting intelligence.
    5. Validate that the LLM returned valid JSON.
    6. Validate that the JSON contains exactly the required fields.
    7. Save the validated meeting intelligence JSON.
    8. Save the raw LLM response for debugging.

PIPELINE POSITION
-----------------

    Google Meet
         |
         v
    Audio Recording
         |
         v
    VAD
         |
         v
    ECAPA Speaker Diarization
         |
         v
    ASR / Whisper
         |
         v
    Speaker-attributed Transcript
         |
         v
    THIS FILE
         |
         v
    LLM Meeting Intelligence
         |
         v
    Structured JSON
         |
         v
    Summary / Topics / Decisions / Action Items / etc.

INPUT
-----
The newest file matching:

    meeting_bot/audio_files/wav/*_transcript.txt

The transcript is expected to already contain speaker attribution.

Example:

    Speaker 1: We should deploy this tomorrow.
    Speaker 2: I will handle the deployment.

OUTPUT
------
For a transcript such as:

    20260822_120000_transcript.txt

this file creates:

    20260822_120000_llm_output.json

and:

    20260822_120000_llm_raw.txt

The JSON contains exactly these 10 fields:

    summary
    topics
    decisions
    action_items
    commitments
    questions
    follow_ups
    risks
    blockers
    dependencies

LLM BACKEND
-----------
The current V6 development setup uses:

    Qwen3.5-4B
    llama.cpp
    http://127.0.0.1:8080

IMPORTANT
---------
The LLM server is NOT started by this Python file.

llama-server must already be running.

The higher-level:

    run_memo_v6.sh

checks the Qwen server before starting the meeting pipeline.

WHY THIS FILE EXISTS
--------------------
This separates "running meeting intelligence" from the main meeting
pipeline.

The live meeting pipeline should be responsible for:

    Audio -> VAD -> Diarization -> ASR -> Transcript

This runner is responsible for:

    Transcript -> LLM -> Validated Meeting Intelligence JSON

This separation makes the system easier to test, maintain, and replace
with another LLM provider later.

========================================================================
"""

import os
import sys
import json
import time
from pathlib import Path

import requests


# ======================================================================
# PROJECT CONFIGURATION
# ======================================================================

# Root directory of the GX9 Memo V6 project.
BASE_DIR = Path(__file__).resolve().parent.parent


# Directory where meeting recordings and transcripts are stored.
AUDIO_DIR = (
    BASE_DIR
    / "meeting_bot"
    / "audio_files"
    / "wav"
)


# Local llama.cpp OpenAI-compatible API endpoint.
BASE_URL = os.environ.get("QWEN_BASE_URL", "http://127.0.0.1:8090")


# Model name used by the local llama.cpp server.
MODEL = "Qwen3.5-4B"


# Maximum number of tokens requested from the LLM.
MAX_TOKENS = 1800


# Low temperature is used because meeting intelligence extraction
# should be factual and deterministic rather than creative.
TEMPERATURE = 0.1


# ======================================================================
# FIND LATEST TRANSCRIPT
# ======================================================================

def find_latest_transcript():
    """
    Find the newest speaker-attributed meeting transcript.

    If a transcript path is supplied as a command-line argument,
    that file is used instead.

    Otherwise, the newest *_transcript.txt file is selected.

    Returns:
        pathlib.Path: Path to the transcript.
    """

    # --------------------------------------------------------------
    # Optional explicit transcript path
    # --------------------------------------------------------------

    if len(sys.argv) > 1:

        transcript = Path(sys.argv[1]).expanduser()

        # Allow relative paths to be interpreted relative to the
        # GX9 Memo project directory.
        if not transcript.is_absolute():
            transcript = BASE_DIR / transcript

        if transcript.exists():
            return transcript

        print()
        print("ERROR: Supplied transcript does not exist:")
        print(transcript)
        sys.exit(1)

    # --------------------------------------------------------------
    # Automatically find the newest transcript
    # --------------------------------------------------------------

    transcripts = list(
        AUDIO_DIR.glob("*_transcript.txt")
    )

    if not transcripts:

        print()
        print("ERROR: No transcript files found.")
        print()
        print("Expected files:")
        print(AUDIO_DIR / "*_transcript.txt")
        print()

        sys.exit(1)

    # Sort newest first based on modification time.
    transcripts.sort(
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    return transcripts[0]


# ======================================================================
# LOAD TRANSCRIPT
# ======================================================================

def compact_transcript(text):
    """
    Shorten the transcript for the LLM: drop the [MM:SS - MM:SS]
    timestamps and merge consecutive turns of the same speaker.
    The file on disk is not changed. If the format is not recognised,
    the original text is returned unchanged.
    """

    import re

    turns = []
    current = None

    for block in re.split(r"\n\s*\n", text):
        m = re.match(
            r"\[\d+:\d+ - \d+:\d+\] (Speaker \d+)\n(.*)",
            block.strip(),
            re.S
        )
        if not m:
            continue

        speaker = m.group(1)
        words = " ".join(m.group(2).split())

        if not words:
            continue

        if speaker == current:
            turns[-1] += " " + words
        else:
            turns.append(f"{speaker}: {words}")
            current = speaker

    if not turns:
        return text

    return "\n".join(turns)


def load_transcript(transcript_file):
    """
    Read the selected transcript from disk.

    Args:
        transcript_file: Path to the transcript.

    Returns:
        str: Transcript text.
    """

    transcript = transcript_file.read_text(
        encoding="utf-8",
        errors="replace"
    ).strip()

    if not transcript:

        print()
        print("ERROR: Transcript is empty:")
        print(transcript_file)
        print()

        sys.exit(1)

    return compact_transcript(transcript)


# ======================================================================
# CREATE OUTPUT PATHS
# ======================================================================

def create_output_paths(transcript_file):
    """
    Create the output filenames based on the transcript filename.

    Example:

        meeting_transcript.txt

    becomes:

        meeting_llm_output.json
        meeting_llm_raw.txt
    """

    meeting_prefix = transcript_file.name.replace(
        "_transcript.txt",
        ""
    )

    output_file = (
        AUDIO_DIR
        / f"{meeting_prefix}_llm_output.json"
    )

    raw_output_file = (
        AUDIO_DIR
        / f"{meeting_prefix}_llm_raw.txt"
    )

    return output_file, raw_output_file


# ======================================================================
# MEETING INTELLIGENCE PROMPT
# ======================================================================

SYSTEM_PROMPT = """
You are a meeting intelligence extraction engine.

Read the transcript carefully.

Extract ONLY information explicitly supported by the transcript.

Never invent information.

Return EXACTLY ONE valid JSON object.

The JSON object MUST contain exactly these 10 keys:

summary
topics
decisions
action_items
commitments
questions
follow_ups
risks
blockers
dependencies

IMPORTANT OUTPUT RULES:

- Each key must appear exactly once.
- Do not add any other keys.
- Do not output markdown.
- Do not output ```json.
- Do not explain anything outside the JSON.
- If a category has no information, return [].
- Finish the complete JSON object.
- The final character must be }.

SPEAKER RULES:

- Preserve speaker IDs exactly as written in the transcript.
- The only valid speaker identifiers are the speaker labels that
  actually appear in the transcript.
- If the transcript says "Speaker 1", output exactly "Speaker 1".
- If the transcript says "Speaker 2", output exactly "Speaker 2".
- NEVER invent personal names such as Alice, Bob, John, Sarah, etc.
- NEVER infer a person's name from context.
- NEVER replace "Speaker 1" with a guessed name.
- Only use a person's real name if the transcript explicitly states
  the mapping, for example:
  "Speaker 1 is Alice."
- If no explicit mapping exists, ALWAYS use the original speaker ID.

SUMMARY:

- Give a concise factual summary.
- Do not add information that is not present.

TOPICS:

- Extract the main subjects discussed.
- Keep topics concise.

DECISIONS:

- Include only decisions explicitly made, agreed, confirmed,
  approved, rejected, or finalized.
- Questions and suggestions are NOT decisions.

ACTION ITEMS:

Extract concrete tasks.

Each action item must contain:

{
  "task": "",
  "owner": "",
  "deadline": ""
}

Rules:

- owner must be a speaker only when clearly identifiable.
- If ownership is uncertain, use "".
- Do not invent deadlines.
- Preserve deadline wording from the transcript.

COMMITMENTS:

- Extract explicit promises or commitments.
- Do not treat general discussion as a commitment.

QUESTIONS:

Extract actual questions asked during the meeting.

Each question must contain:

{
  "question": "",
  "asked_by": "",
  "answered_by": "",
  "answer": ""
}

If unanswered:

"answered_by": ""
"answer": ""

FOLLOW_UPS:

- Extract explicit follow-up activities or items that need
  to be revisited later.

RISKS:

- Extract actual risks or concerns explicitly mentioned.
- Do not invent risks.

BLOCKERS:

- Extract actual blockers explicitly mentioned.

DEPENDENCIES:

- Extract things that must happen before another task/activity
  can proceed.

FINAL SPEAKER CHECK:

Before returning the JSON, perform a strict speaker-name validation.

1. Look only at the transcript provided by the user.
2. Collect every speaker identifier and speaker name explicitly present
   in the transcript.
3. A speaker name may be used in the JSON ONLY if that exact name is
   explicitly present in the transcript.
4. If the transcript contains only identifiers such as:
      Speaker 1
      Speaker 2
      Speaker 3
   then use ONLY those identifiers.
5. NEVER infer, guess, assume, or invent a person's name from context.
6. NEVER create names such as Alice, Bob, John, Sarah, etc. unless the
   transcript explicitly contains that name and clearly associates it
   with the corresponding speaker.
7. If the transcript says "Speaker 1" but does not explicitly identify
   that person's real name, the output must say "Speaker 1".
8. Remove any invented speaker names before returning the JSON.

For example:

WRONG:
"Speaker 1 (Alice)"
"Speaker 2 (Bob)"

CORRECT:
"Speaker 1"
"Speaker 2"

The final JSON must contain only speaker identifiers or names that are
explicitly supported by the transcript.

OUTPUT FORMAT:

{
  "summary": "",
  "topics": [],
  "decisions": [],
  "action_items": [],
  "commitments": [],
  "questions": [],
  "follow_ups": [],
  "risks": [],
  "blockers": [],
  "dependencies": []
}

Before finishing, internally verify:

1. Exactly 10 keys exist.
2. No additional keys exist.
3. Every array is closed.
4. Every object is closed.
5. Every string is closed.
6. The JSON is valid.
7. The final character is }.
"""


# ======================================================================
# CHECK QWEN SERVER
# ======================================================================

def check_qwen_server():
    """
    Verify that the local llama.cpp Qwen server is running.

    Returns:
        None

    Exits the program if the server cannot be reached.
    """

    print()
    print("Checking Qwen server...")

    try:

        response = requests.get(
            f"{BASE_URL}/health",
            timeout=5
        )

    except requests.RequestException as exc:

        print()
        print("ERROR: Cannot connect to Qwen server.")
        print(f"URL: {BASE_URL}")
        print()
        print("Start llama-server first.")
        print()
        print(exc)

        sys.exit(1)

    if response.status_code != 200:

        print()
        print(
            f"ERROR: Qwen server returned HTTP "
            f"{response.status_code}"
        )

        print(response.text)

        sys.exit(1)

    print("Qwen server: OK")


# ======================================================================
# SEND TRANSCRIPT TO QWEN
# ======================================================================

def generate_meeting_intelligence(transcript):
    """
    Send the speaker-attributed transcript to Qwen.

    Args:
        transcript: Complete meeting transcript.

    Returns:
        tuple:
            (raw_llm_output, elapsed_seconds)
    """

    # --------------------------------------------------------------
    # Build OpenAI-compatible llama.cpp request.
    # --------------------------------------------------------------

    payload = {

        "model": MODEL,

        "messages": [

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content":
                    "Extract meeting intelligence from this transcript:\n\n"
                    + transcript
            }
        ],

        "temperature": TEMPERATURE,

        "max_tokens": MAX_TOKENS,

        # Disable Qwen thinking mode because this task requires
        # a direct structured JSON response.
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    print()
    print("Sending transcript to Qwen3.5-4B...")

    start_time = time.time()

    try:

        response = requests.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=2400
        )

    except requests.RequestException as exc:

        print()
        print("ERROR: LLM request failed.")
        print(exc)

        sys.exit(1)

    elapsed = time.time() - start_time

    print()
    print("HTTP status:", response.status_code)
    print(f"LLM time   : {elapsed:.2f} seconds")

    try:

        response.raise_for_status()

    except requests.HTTPError:

        print()
        print(response.text)

        sys.exit(1)

    # Convert the HTTP response into a Python dictionary.
    data = response.json()

    # llama.cpp follows the OpenAI-compatible response format.
    choice = data["choices"][0]

    content = choice["message"]["content"].strip()

    finish_reason = choice.get(
        "finish_reason",
        "unknown"
    )

    print("Finish     :", finish_reason)

    return content, elapsed


# ======================================================================
# CLEAN LLM OUTPUT
# ======================================================================

def clean_llm_output(content):
    """
    Remove optional Markdown code fences if the model accidentally
    wraps its JSON response inside ```json ... ```.

    The prompt asks the model not to use Markdown, but this cleanup
    provides an additional safety layer.
    """

    clean_content = content.strip()

    if clean_content.startswith("```json"):

        clean_content = clean_content[7:]

    elif clean_content.startswith("```"):

        clean_content = clean_content[3:]

    if clean_content.endswith("```"):

        clean_content = clean_content[:-3]

    return clean_content.strip()


# ======================================================================
# VALIDATE MEETING INTELLIGENCE JSON
# ======================================================================

def validate_meeting_intelligence(clean_content):
    """
    Validate that the LLM returned a proper JSON object containing
    exactly the 10 required meeting-intelligence fields.

    Returns:
        dict: Validated meeting intelligence.
    """

    print()
    print("========== JSON VALIDATION ==========")

    # --------------------------------------------------------------
    # First validate JSON syntax.
    # --------------------------------------------------------------

    try:

        result = json.loads(clean_content)

    except json.JSONDecodeError as exc:

        print("FAILED: JSON INVALID")
        print()
        print(f"Reason: {exc}")

        sys.exit(2)

    # The root response must be a JSON object.
    if not isinstance(result, dict):

        print("FAILED: LLM response is not a JSON object.")

        sys.exit(2)

    # --------------------------------------------------------------
    # Required schema.
    # --------------------------------------------------------------

    required_keys = [
        "summary",
        "topics",
        "decisions",
        "action_items",
        "commitments",
        "questions",
        "follow_ups",
        "risks",
        "blockers",
        "dependencies",
    ]

    actual_keys = list(result.keys())

    # Find missing required fields.
    missing_keys = [
        key
        for key in required_keys
        if key not in result
    ]

    # Find fields that the LLM added unexpectedly.
    extra_keys = [
        key
        for key in actual_keys
        if key not in required_keys
    ]

    if missing_keys:

        print("FAILED: Missing keys:")
        print(missing_keys)

        sys.exit(2)

    if extra_keys:

        print("FAILED: Extra keys:")
        print(extra_keys)

        sys.exit(2)

    if len(actual_keys) != 10:

        print(
            "FAILED: Expected exactly 10 keys, "
            f"got {len(actual_keys)}"
        )

        sys.exit(2)

    print("SUCCESS: JSON VALID")
    print("SUCCESS: Required 10 keys present.")

    return result


# ======================================================================
# SAVE OUTPUT FILES
# ======================================================================

def save_outputs(
    result,
    raw_content,
    output_file,
    raw_output_file
):
    """
    Save both the raw LLM response and the validated JSON.

    Raw output is retained for debugging.

    Validated JSON is the structured output intended for downstream
    GX9 Memo components.
    """

    # --------------------------------------------------------------
    # Save exactly what Qwen returned.
    # --------------------------------------------------------------

    raw_output_file.write_text(
        raw_content,
        encoding="utf-8"
    )

    # --------------------------------------------------------------
    # Save pretty-printed validated JSON.
    # --------------------------------------------------------------

    output_file.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():
    """
    Main execution flow.

    Transcript
        -> Qwen
        -> Raw response
        -> JSON validation
        -> Structured JSON output
    """

    print()
    print("=" * 70)
    print("GX9 MEMO V6 - MEETING INTELLIGENCE RUNNER")
    print("=" * 70)

    print(f"Model      : {MODEL} Q8_0")
    print("Backend    : llama.cpp")
    print("Thinking   : disabled")

    # --------------------------------------------------------------
    # 1. Find transcript
    # --------------------------------------------------------------

    transcript_file = find_latest_transcript()

    print(f"Transcript : {transcript_file}")

    # --------------------------------------------------------------
    # 2. Read transcript
    # --------------------------------------------------------------

    transcript = load_transcript(
        transcript_file
    )

    print(f"Characters : {len(transcript)}")
    print(f"Max tokens : {MAX_TOKENS}")

    # --------------------------------------------------------------
    # 3. Determine output filenames
    # --------------------------------------------------------------

    output_file, raw_output_file = (
        create_output_paths(transcript_file)
    )

    print(f"Output     : {output_file}")

    print("=" * 70)

    # --------------------------------------------------------------
    # 4. Verify Qwen is running
    # --------------------------------------------------------------

    check_qwen_server()

    # --------------------------------------------------------------
    # 5. Send transcript to Qwen
    # --------------------------------------------------------------

    raw_content, elapsed = (
        generate_meeting_intelligence(
            transcript
        )
    )

    # --------------------------------------------------------------
    # 6. Display raw LLM response
    # --------------------------------------------------------------

    print()
    print("========== QWEN OUTPUT ==========")
    print()
    print(raw_content)

    # --------------------------------------------------------------
    # 7. Clean optional Markdown
    # --------------------------------------------------------------

    clean_content = clean_llm_output(
        raw_content
    )

    # --------------------------------------------------------------
    # 8. Validate JSON and required schema
    # --------------------------------------------------------------

    result = validate_meeting_intelligence(
        clean_content
    )

    # --------------------------------------------------------------
    # 9. Save raw + validated output
    # --------------------------------------------------------------

    save_outputs(
        result=result,
        raw_content=raw_content,
        output_file=output_file,
        raw_output_file=raw_output_file
    )

    print()
    print(f"Saved JSON : {output_file}")
    print(f"Saved RAW  : {raw_output_file}")
    print(f"LLM time   : {elapsed:.2f} seconds")

    print()
    print("=" * 70)
    print("MEETING INTELLIGENCE COMPLETE")
    print("=" * 70)
    print()


# ======================================================================
# PYTHON ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()
