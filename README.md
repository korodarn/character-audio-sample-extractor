<img src="assets/icon.svg" width="64" height="64" alt="">

# character-audio-sample-extractor

TypeScript + SolidJS UI and Python audio pipeline for extracting, isolating, and cleaning character voice samples from YouTube URLs.

## Cache Structure

All downloads, scan artifacts, and exported WAV clips are cached by YouTube video ID:

```text
cache/
└── <video_id>/
    ├── source.<ext>
    ├── initial_audio.wav
    ├── metadata.json
    ├── scan_result.json
    ├── previews/
    │   └── character_<n>_10s.wav
    └── <character_name>/
        └── <segment_name>.wav
```

## Running Locally

Start both the backend (port `8000`) and the SolidJS frontend (port `5173`) with a single command:

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` in your browser. (Use `npm run dev:ui` to run only the Vite dev server, or `uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload` from the repo root for the backend alone.)
