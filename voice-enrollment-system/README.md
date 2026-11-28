# Voice Enrollment System

Creates and manages consented voice profiles (ECAPA-TDNN512 embeddings) that any
application can load. It has no dependency on a meeting recorder or any other app.

## Setup
    pip install -r requirements.txt
    sudo apt install ffmpeg
    # put silero_vad.onnx and ecapa_tdnn512.onnx in ./models  (or set VES_MODELS_DIR)

## Enroll (interactive)
    python3 enroll.py
Prompts for the speaker name and consent, then one of:
1. Google Drive link (file shared as "anyone with the link")
2. Upload from your computer - shows an scp command (or use WinSCP/SFTP) for the inbox
   folder, waits, then lets you pick the uploaded file
3. Existing file path already on the server

Scripted: python3 enroll.py add --name "Jane" --consent --file rec.wav  (or --drive LINK)
Other commands: list, remove --name, upload-help. --update replaces an existing profile.

Use 30-60 s of clean speech from ONE person. Any format ffmpeg reads is accepted.

## Quality checks
Speech is found with Silero VAD; 3 s windows (1.5 s hop) that are >=60% speech are embedded.
Rejected if fewer than 3 windows, or if windows disagree (cohesion < 0.40, likely several
speakers) unless --force.

## Using the profiles from another application
    from voice_identity.runtime import load_entries, identify
    entries = load_entries()              # [(name, mean_vector, [samples])]
    name, score = identify(embedding)     # name is None when not confident
Use another folder with VES_PROFILE_DIR.

## Storage and privacy
profiles/voices.json (registry) and profiles/<id>.npz (array "embeddings", L2-normalised), owner-only
permissions. Voice profiles are biometric data: store only with the speaker's consent.
Temporary audio is deleted after each run.

## Tests
    python3 -m unittest discover tests
