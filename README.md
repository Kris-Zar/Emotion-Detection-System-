<div align="center">

# 🌊 MoodWave

**What happens when your words and your tone disagree?**

[![Try MoodWave](https://img.shields.io/badge/▶_Try_MoodWave-B9FC7A?style=for-the-badge&logo=huggingface&logoColor=10192F)](https://huggingface.co/spaces/Atharv-Parth/Emotion-Detection-System)
[![Python](https://img.shields.io/badge/Python-3.11-153258?style=for-the-badge&logo=python)](#run-locally)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-24386A?style=for-the-badge&logo=tensorflow)](api.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-10192F?style=for-the-badge&logo=fastapi)](#api-guide)

[Try an experiment](#one-sentence-two-deliveries) · [Architecture](#from-speech-to-a-label) · [API](#api-guide) · [Local setup](#run-locally)

</div>

MoodWave listens to a short voice clip and predicts one of six emotion labels. When the audio prediction is uncertain, a keyword check can use the transcript to resolve specific disagreements. The app then suggests an activity and music for the final label.

[![Live MoodWave interface with a microphone, waveform and Start Analysis button](docs/moodwave-live.jpg)](https://huggingface.co/spaces/Atharv-Parth/Emotion-Detection-System)

## One sentence, two deliveries

1. [Open MoodWave](https://huggingface.co/spaces/Atharv-Parth/Emotion-Detection-System), select **Start Analysis** and allow microphone access.
2. Say **“I finally finished it”** in a flat voice. Keep the clip under five seconds.
3. Repeat the sentence with excitement. Compare the label, activity and music suggestions.

Keeping the words the same lets you explore how vocal delivery affects the result. A label may stay the same across both takes.

> Use a non-sensitive phrase. The browser sends audio samples and any available transcript to the backend. Speech recognition support varies by browser. Treat the label as a model prediction, never as a diagnosis or proof of how someone feels.

## From speech to a label

```mermaid
flowchart TD
    A[Browser microphone] --> B[Audio samples]
    A --> C[Optional transcript]
    B --> D[Mel features and MFCCs]
    D --> E[CNN class scores]
    C --> F[Keyword matching]
    E --> G{Correction rules}
    F --> G
    G --> H[Final emotion label]
    H --> I[Suggested activity]
    H --> J[Music recommendations]
    style A fill:#102344,color:#e1f5ff,stroke:#60cfff
    style H fill:#b9fc7a,color:#10192f,stroke:#76bd44
```

**Six audio classes**　 😠 Angry · 🤢 Disgust · 😨 Fear · 😄 Happy · 😐 Neutral · 😢 Sad

### When can words change the result?

The [backend](api.py) keeps the CNN label whenever its top score exceeds **35%**. At or below that threshold, only a predefined contradiction can change the label. A neutral or missing transcript leaves the audio prediction alone.

**Illustrative examples of the correction logic**

| CNN label | Top score | Keyword label | Final label | Reason |
|---|---:|---|---|---|
| Angry | 32% | Happy | **Happy** | The rules recognize this contradiction. |
| Angry | 42% | Happy | **Angry** | The audio score exceeds 35%. |
| Angry | 32% | Neutral | **Angry** | The transcript offers no override. |

The confidence value belongs to the original audio prediction. If a rule changes the label, the API still returns the original score.

<details>
<summary><b>Why five seconds of recording become three seconds of audio</b></summary>

The [browser](moodwave.html) captures up to five seconds. The [preprocessor](api.py) resamples to 22,050 Hz, trims quiet edges and subtracts the mean. It keeps the middle three seconds of longer clips and pads shorter clips with zeros.

| Stage | Output |
|---|---|
| Fixed waveform | 66,150 samples |
| Log-Mel spectrogram | 96 frequency bands |
| Mel-frequency cepstral coefficients | 40 coefficients |
| Combined features | 136 values per frame, padded or cropped to 150 frames |
| Normalized CNN input | `(1, 150, 136, 1)` |

</details>

## Run locally

Use Python 3.11 and the bundled model files in [saved_model/](saved_model/).

```bash
git clone https://github.com/Kris-Zar/Emotion-Detection-System-.git moodwave
cd moodwave
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 7860
```

Open [MoodWave](http://127.0.0.1:7860) or check [model health](http://127.0.0.1:7860/health). For fresh YouTube searches, set the optional `YOUTUBE_API_KEY` environment variable before starting the server. Without a key, music availability depends on cached results.

<details>
<summary><b>Run with Docker</b></summary>

```bash
docker build -t moodwave .
docker run --rm -p 127.0.0.1:7860:7860 -e YOUTUBE_API_KEY moodwave
```

The [Dockerfile](Dockerfile) installs FFmpeg and libsndfile along with the Python dependencies.

</details>

## API guide

| Endpoint | Purpose |
|---|---|
| `GET /` | Serve the recording interface |
| `GET /health` | Inspect model status and class labels |
| `POST /predict` | Submit `signal` as an array of audio samples, `sample_rate` in Hz and optional `text` |

Open the [interactive API docs](http://127.0.0.1:7860/docs) while the server is running. Compare `audio_emotion` and `emotion` to see whether the text rule changed a prediction. Check `debug_error` first because inference failures can return a default Neutral label.

## Team

| Contributor | Contribution |
|---|---|
| [Atharva Shukla](https://github.com/atharvshukla76) | Audio preprocessing, CNN training and backend inference |
| [Parth Saxena](https://github.com/Kris-Zar) | Frontend design, browser audio integration and repository maintenance |

[Launch MoodWave](https://huggingface.co/spaces/Atharv-Parth/Emotion-Detection-System) · [Report an issue](https://github.com/Kris-Zar/Emotion-Detection-System-/issues)
