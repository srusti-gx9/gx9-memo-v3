# GX9 Memo – Product Requirements

## 1. Purpose

This document describes the requirements for GX9 Memo, including its main features, processing workflow, expected outputs, and system requirements.

## 2. Product Overview

GX9 Memo is a meeting intelligence tool that captures meeting audio, identifies speakers, converts speech into text, and generates structured meeting notes using a locally hosted language model.

The generated memo contains the meeting summary, topics discussed, decisions, action items, commitments, questions, follow-ups, risks, blockers, and dependencies. Meeting transcripts and memos can also be searched later.

## 3. Product Goals

GX9 Memo is intended to:

- Capture audio from online meetings.
- Detect speech and identify different speakers.
- Generate transcripts with speaker labels.
- Identify enrolled speakers when a matching voice profile is available.
- Generate structured meeting memos from transcripts.
- Store meeting recordings, transcripts, and generated memos.
- Support searching and filtering of previous meeting records.
- Allow speech-processing and language-model components to be tested or replaced independently where supported.

## 4. Product Scope

### 4.1 In Scope

- Audio capture through the configured meeting-bot workflow.
- Audio preprocessing.
- Voice activity detection (VAD).
- Speaker diarization and enrolled-speaker identification.
- Speech-to-text transcription.
- Speaker-attributed transcripts.
- Meeting memo generation using a local LLM.
- Storage of structured memos and raw LLM responses.
- Meeting search and filtering.
- Offline processing of available meeting recordings.

## 5. Users and Use Cases

### 5.1 Meeting Participants

People who want to review what was discussed, including decisions and assigned tasks.

### 5.2 Meeting Reviewers

People who need to find previous meeting records, read transcripts, and review generated memos.

### 5.3 Main Use Cases

- Process a captured meeting or an existing recording.
- Review the transcript and speaker labels.
- Read the generated meeting memo.
- Check decisions, action items, commitments, and follow-ups.
- Search previous meetings using supported search and filter options.

## 6. Functional Requirements

The following requirements describe the main functions of GX9 Memo. The status beside each requirement reflects the current implementation and testing.

### FR-01: Meeting Audio Capture

Requirement:

GX9 Memo captures audio from a configured online meeting session and makes the recording available for further processing.

Expected output:

A meeting audio recording that can be used by the speech-processing pipeline.

Status: Implemented and tested in live meeting sessions.

### FR-02: Audio Preprocessing

Requirement:

Captured audio is converted into the format required by the speech-processing components.

Expected behaviour:

- Convert the captured audio to the required sample rate and channel format.
- Make the processed audio available to the next pipeline stages.

Status: Implemented.

### FR-03: Voice Activity Detection

Requirement:

The system detects speech regions in meeting audio so that speech-processing components can work with the relevant segments.

Expected output:

Detected speech regions suitable for diarization and transcription.

Status: Implemented and tested.

### FR-04: Speaker Diarization

Requirement:

The system distinguishes between speakers in meeting audio and assigns speaker labels to their speech segments.

Expected behaviour:

- Detect speaker changes in the recording.
- Maintain speaker labels throughout the processed meeting.
- Use a generic speaker label when a speaker cannot be identified.

Status: Implemented and tested. Speaker naming in multi-person meetings is still being improved.

### FR-05: Enrolled Speaker Identification

Requirement:

The system compares voice characteristics from meeting audio with available enrolled voice profiles to identify known speakers.

Expected behaviour:

- Use available enrolled voice profiles for speaker matching.
- Keep a generic or unknown label when a reliable match is unavailable.
- Follow the project's voice enrollment and consent workflow.

Status: Implemented. Matching quality and validation are ongoing.

### FR-06: Speech-to-Text Transcription

Requirement:

The system converts meeting speech into text and retains speaker attribution where available.

Expected output:

A transcript containing recognized speech and associated speaker labels.

Status: Implemented.

### FR-07: Meeting Memo Generation

Requirement:

The system processes the meeting transcript using the configured language model and generates a structured meeting memo.

The memo contains ten top-level fields:

1. Summary
2. Topics
3. Decisions
4. Action items
5. Commitments
6. Questions
7. Follow-ups
8. Risks
9. Blockers
10. Dependencies

Expected behaviour:

- Use the processed meeting transcript as input.
- Generate the memo in JSON format.
- Check that the expected top-level fields are present.
- Save the raw LLM response for inspection.

Status: Implemented and tested. Validation of nested structures and processing time for longer meetings still need improvement.

### FR-08: Meeting Output Storage

Requirement:

The system saves meeting outputs so they can be accessed for later review.

Expected artifacts include:

- Captured or processed audio.
- Meeting transcript.
- Structured meeting memo.
- Raw LLM response.
- Relevant processing logs.

Status: Implemented through the existing project output workflow.

### FR-09: Meeting Search and Filtering

Requirement:

The system supports searching and filtering indexed meeting information.

Expected behaviour:

- Search available meeting content.
- Filter records using supported criteria such as date, speaker, field, owner, memo availability, and duration.
- Provide commands to index, search, list, and inspect meeting records.

Status: Implemented in the meeting search module. Automated tests have passed.

## 7. Non-Functional Requirements

### NFR-01: Performance

The system should process meeting audio and generate meeting outputs within practical execution times.

Processing time should be measured across different meeting lengths and speaker counts. Performance targets will be defined using the results of further benchmarking.

### NFR-02: Reliability

The processing pipeline should check required inputs and dependencies before moving to the next stage.

If a processing stage fails, the system should not report the overall operation as successful or produce an invalid completed memo.

### NFR-03: Output Correctness

Transcripts and generated memos should be saved in their expected formats.

The memo generator should check the expected JSON structure before treating the output as a completed memo.

### NFR-04: Privacy and Data Handling

Meeting recordings, transcripts, and voice profiles should be treated as sensitive data.

Voice enrollment should follow the project's consent workflow. Stored voice-profile data should follow the ownership controls implemented in the project.

### NFR-05: Maintainability

The main processing components should remain separate so they can be tested, maintained, and updated independently.

The language-model integration should support a replaceable model endpoint where compatible with the existing pipeline.

### NFR-06: Portability

Speech and language-processing components should be sufficiently independent of the meeting capture workflow to allow offline testing and component-level validation.

### NFR-07: Observability

The system should retain relevant logs and processing outputs to help investigate failures and understand pipeline execution.

## 8. High-Level Processing Workflow

The current GX9 Memo workflow is:

1. Start the GX9 Memo launcher using `run_memo.sh`.
2. Initialize or reuse the configured language-model service.
3. Start the meeting browser and audio-capture workflow.
4. Join the online meeting and capture its audio.
5. Preprocess the captured audio.
6. Detect speech using Silero VAD.
7. Perform speaker diarization and enrolled-speaker identification.
8. Transcribe speech and associate transcript segments with speaker labels.
9. Prepare the transcript for memo generation.
10. Send the transcript to the configured local LLM.
11. Validate and save the structured memo and raw response.
12. Index meeting information for search where supported.

## 9. Constraints and Dependencies

- Meeting capture depends on the configured browser, meeting access, and audio environment.
- Speech processing depends on the configured VAD, diarization, and transcription components.
- Speaker identification depends on available enrolled voice profiles and recording quality.
- Memo generation depends on the configured LLM service and available system resources.
- Processing time varies with meeting duration, speaker count, model configuration, and available computing resources.
- Meeting search depends on records being indexed.

## 10. Testing and Acceptance

The requirements should be checked through component-level tests and end-to-end meeting scenarios.

| Area | Acceptance expectation |
|---|---|
| Audio capture | A meeting session produces a usable recording. |
| Audio preprocessing | Processed audio has the format required by downstream components. |
| VAD | Speech regions are detected in test recordings. |
| Diarization | Speaker segments and labels are produced for test recordings. |
| Speaker identification | Available enrolled profiles can be matched; unmatched speakers retain an unknown label. |
| Transcription | Recognized speech is available in the transcript output. |
| Memo generation | The generated output contains the ten expected top-level fields. |
| Output storage | Expected meeting artifacts are saved and available for review. |
| Search | Indexed meeting records can be searched and filtered using supported criteria. |
| End-to-end workflow | A meeting passes through capture, processing, transcription, and memo generation. |

Numeric performance thresholds and additional quality targets will be set using measured project benchmarks.

## 11. Current Implementation Status

The project has been tested at the component level and with recorded meetings. The launcher has also completed end-to-end runs on two live Google Meet sessions:

- A five-minute solo meeting.
- A 48-minute meeting with three participants.

Current areas of improvement include:

- Speaker naming quality in multi-person meetings.
- Memo-generation time for longer meetings.
- Further testing of the complete workflow under different meeting conditions.

These results describe the current development and validation status. They do not mean that every requirement has reached production-level acceptance.

## 12. Assumptions and Open Items

- Performance targets need to be established through further benchmarking.
- Speaker identification needs validation across different speakers and recording conditions.
- Data-retention periods and broader user-access policies still need confirmation.
- New capabilities should be reviewed and documented before being added to the product requirements.
