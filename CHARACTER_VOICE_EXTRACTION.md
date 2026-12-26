# **Character Voice Extraction Tool: Workflow and Architecture Plan**

**Goal:** Take a character name and a YouTube URL, then output clean, isolated voice audio clips (and metadata) for that specific character.

# **1\. Inputs and Outputs**

* **Inputs:** YouTube URL, character name, and an optional reference voice clip.  
* **Outputs:** Isolated clean WAV clips, a combined track, and manifest.json (timestamps, transcripts, and confidence scores).

# **2\. Pipeline Stages**

## **Step 1: Ingestion**

* Download the best audio stream using yt-dlp and convert with FFmpeg to 44.1 or 48kHz WAV.  
* Fetch video metadata, description, and captions or subtitles when available.

## **Step 2: Vocal Separation**

* Strip music, SFX, and ambience before diarization so speaker embeddings are cleaner.  
* **Tools:** BS-RoFormer / Mel-Band RoFormer (UVR) or Demucs (htdemucs\_ft).

## **Step 3: Segmentation and Diarization**

* Use Silero VAD to drop silence and non-speech segments.  
* Use pyannote.audio 3.1 to cluster audio into speaker labels (SPEAKER\_00, SPEAKER\_01, etc.).  
* Optionally drop heavily overlapping speech or run separation (SepFormer or MossFormer2).

## **Step 4: Character Identification**

* **Transcript and Context:** Run WhisperX for word-level timestamps, then match speaker clusters to the character name using cues (addressed by name, self-introductions, captions, or LLM reasoning).  
* **Reference Matching:** If a reference sample exists, compare speaker embeddings (ECAPA-TDNN, WeSpeaker, or Resemblyzer) via cosine similarity.  
* **Human Verification:** Play 5 to 10 second previews of top candidate clusters when ambiguous.

## **Step 5: Cleaning and Restoration**

* De-noise and de-reverb using DeepFilterNet (fast denoising), Resemble Enhance or VoiceFixer (restoration and de-reverb), or UVR De-Reverb.  
* Master with FFmpeg: high-pass filter around 80 Hz, loudness normalization (around \-16 LUFS), trim trailing silence, and optional de-essing.

## **Step 6: Filtering and Export**

* Filter out clips shorter than 1 second or with low SNR using DNSMOS or NISQA quality scoring.  
* Export numbered WAV clips, a combined character WAV file, and manifest.json.

# **3\. Recommended Stack and Architecture**

* **Core:** Python, FFmpeg, and yt-dlp (GPU via CUDA or Apple Silicon MPS recommended for ML steps).  
* **Interface:** CLI first, or a lightweight Gradio or FastAPI plus React web frontend.  
* **Caching:** Cache downloaded audio and separated vocal stems by YouTube video ID so searching for another character in the same video skips Steps 1 and 2\.  
* **Usage Note:** Only process audio you have permission or rights to use.

