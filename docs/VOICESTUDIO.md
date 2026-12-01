# VoiceStudio speech integration

Ask-my-data connects to a separately running VoiceStudio service for speech generation and transcription. The project does not bundle VoiceStudio, download its speech models, or replace its existing installation.

## Connect VoiceStudio

Start VoiceStudio using its own installer or source setup. In `backend/.env`, configure the service root (without `/v1`) and restart the Ask-my-data backend:

```dotenv
VOICESTUDIO_URL=http://127.0.0.1:3900
VOICESTUDIO_API_KEY=
VOICESTUDIO_TIMEOUT_SECONDS=600
```

Loopback VoiceStudio accepts requests without a key by default. If authentication is enabled, set `VOICESTUDIO_API_KEY`. For a remote service, use HTTPS when sending the bearer key. When Ask-my-data runs in Docker and VoiceStudio runs on the host, use a URL reachable from the container, commonly `http://host.docker.internal:3900` for an unauthenticated trusted local setup.

## Use it

Open **Studio → Voice Studio**:

- Generate speech from text using an available VoiceStudio voice and WAV, MP3, FLAC, or Opus output.
- Transcribe an audio file and copy the returned text.
- Play or download generated audio from the saved file card.

Voice profiles are discovered from VoiceStudio's `GET /v1/audio/voices` endpoint. Use a listed profile ID for a saved voice. Speech uses `POST /v1/audio/speech`; transcription uses `POST /v1/audio/transcriptions`. Model availability and first-use downloads remain managed by VoiceStudio. Audio files saved in Ask-my-data follow its 12 MB file limit; uploads follow `MAX_UPLOAD_MB`.

The backend also exposes authenticated routes under `/studio/voice/` for the Studio UI: `GET status`, `GET voices`, `POST speech`, and `POST transcribe`. Each requires the app's `chat` permission.

## ComfyUI

ComfyUI image and video generation is already integrated in **Studio**. It connects to a separately running ComfyUI server and uses user-exported API workflows; see [COMFYUI.md](COMFYUI.md) for setup and workflow mapping. The ComfyUI server and its model nodes/weights are not bundled with Ask-my-data.
