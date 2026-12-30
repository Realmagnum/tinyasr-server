# tinyasr-server

Fast local speech-to-text server with an OpenAI-compatible API (`POST /v1/audio/transcriptions`), powered by [TinyASR](https://github.com/dkaraush/tinyasr) in pure Rust. I built it for instant macOS dictation in [Hex](https://github.com/anomalyco/hex), and it works with any client that speaks the OpenAI Whisper API.

- **~40 ms per utterance** on Apple Silicon (a 3 s clip, 4 threads)
- **~100-200 MB RAM**, 0% CPU when idle
- **Hotwords**: up to 2,000 terms per request through the standard `prompt` field
- **Private**: binds to `127.0.0.1`, audio never leaves your machine, the log never contains text or audio
- **One small binary**, no Python, no GPU

## Quickstart

You need Rust 1.88+ and the `hf` CLI (`pip install -U huggingface_hub`).

```sh
# 1. Build
git clone https://github.com/alesha-pro/tinyasr-server && cd tinyasr-server
cargo build --release

# 2. Download the model (31.8 MiB) and the Silero VAD
hf download alesha-pro/TinyASR-RU-IT en-ru-uk.tzf.gz --local-dir models
hf download TelegramMessenger/TinyASR models/silero_vad.onnx.gz --local-dir .
gunzip -f models/silero_vad.onnx.gz

# 3. Run
./target/release/tinyasr-server --model models/en-ru-uk.tzf.gz --vad models/silero_vad.onnx
```

Check that it works:

```sh
curl http://127.0.0.1:8765/health
# {"status":"ok","model":"tinyasr-ru-it-32m"}

curl http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@clip.wav \
  -F prompt="DeepSeek, PyTorch, Qwen Coder"
# {"text":"..."}
```

The default model is [TinyASR-RU-IT](https://huggingface.co/alesha-pro/TinyASR-RU-IT): Russian, English and Ukrainian, tuned for conversational Russian and Russian-English tech speech. Any other TinyASR model works too: pass its `.tzf.gz` with `--model` and one of its languages with `--lang`.

## Setup in Hex (macOS)

> [!IMPORTANT]
> **Requires the Hex Dev build**: [download for Apple Silicon](https://anoma.ly/release/hex/desktop/dev/macos-arm64-dmg).
> Neither Hex stable (`3.9.x`) nor the Blood Hex beta (`4.0`) currently includes Remote dictation.

1. Quit stable Hex (both builds share `~/Library/Application Support/hex`) and open **Hex Dev**. Enable **Settings → Labs → Remote dictation**.
2. Open **Settings → General → Remote dictation → Custom API** and fill in:

   | Field | Value |
   | --- | --- |
   | **Provider** | `Custom provider` (under *Other*) |
   | **Protocol** | `OpenAI Transcriptions` |
   | **Base URL** | `http://127.0.0.1:8765/v1` |
   | **API key** | leave empty |
   | **Model** | `tinyasr-ru-it-32m` |

   Select **Protocol** before you enter **Base URL**, otherwise Hex resets the URL. The default protocol is Chat Completions, and with it every request ends in a 404.
3. Under **Use remote for**, enable **Dictation**.

That's it. Hold your hotkey, speak, and the text lands in about 40 ms.

### Vocabulary and replacements

Hex sends your canonical **Vocabulary** terms as the `prompt`, and the server feeds them straight into TinyASR's beam search as hotwords. This is great for names, frameworks and models such as `DeepSeek`, `PyTorch` or `Qwen Coder`.

For Russian case-inflected spellings or stubborn phonetic slips, add rules under **Global → Replacements**. They run locally right after transcription, since Hex does not apply `sounds_like` on remote endpoints.

## Run at login (LaunchAgent)

[`examples/com.tinyasr.server.plist`](examples/com.tinyasr.server.plist) is a ready template.

1. Replace every `/path/to/...` in it with an absolute path (launchd does not expand `~`).
2. Install and start it:

   ```sh
   cp examples/com.tinyasr.server.plist ~/Library/LaunchAgents/
   launchctl load -w ~/Library/LaunchAgents/com.tinyasr.server.plist
   ```

To stop it: `launchctl unload -w ~/Library/LaunchAgents/com.tinyasr.server.plist`.

## API

| Endpoint | What it does |
| --- | --- |
| `GET /health` | `{"status":"ok","model":"..."}` |
| `GET /v1/models` | OpenAI model list with the single loaded model |
| `POST /v1/audio/transcriptions` | OpenAI Transcriptions, `multipart/form-data` |

Fields of `POST /v1/audio/transcriptions`:

| Field | Notes |
| --- | --- |
| `file` | Required. WAV is decoded natively (any sample rate and channel count). Other formats (m4a, mp3, ogg, flac, webm) go through `ffmpeg` if it is installed. |
| `prompt` | Optional hotwords, separated by commas, semicolons or new lines. Up to 2,000 terms. |
| `language` | Optional: `ru`, `en`, `uk`. Empty or `auto` falls back to `--lang`. |
| `response_format` | `json` (default), `text`, or `verbose_json` with word timestamps. |
| `model` | Accepted and ignored: the server always uses the model it was started with. |

Errors come back in the OpenAI error envelope. The server takes one recording at a time and queues two more; beyond that it answers `503` with `Retry-After`.

## Options

Every flag also reads an environment variable, shown by `tinyasr-server --help`.

| Flag | Default | Notes |
| --- | --- | --- |
| `--bind` | `127.0.0.1` | Listen address |
| `--port` | `8765` | Listen port |
| `--model` | `models/en-ru-uk.tzf.gz` | `.tzf` or `.tzf.gz` |
| `--vad` | `models/silero_vad.onnx` | Silero VAD |
| `--threads` | `4` | Inference threads |
| `--lang` | `ru` | Language when the request has none or `auto` |
| `--beam` | `4` | Beam width |
| `--hotword-score` | `1.3` | Boost for `prompt` terms |
| `--model-id` | `tinyasr-ru-it-32m` | Name reported by `/v1/models` |
| `--final-ellipsis` | `keep` | `keep`, `period` or `strip`. A push-to-talk clip stops right after the last word, so the engine may close it with `...`. `period` turns that into a full stop. |
| `--log` | `logs/server.log` | Request log: timings only |
| `--ffmpeg` | found on `PATH` | Converter for non-WAV uploads |
| `--max-body-mb` | `100` | Largest upload |

The build uses `-C target-cpu=native` (see `.cargo/config.toml`). Delete that file if the binary has to run on a different CPU than the one that built it.

## What's improved in the bundled TinyASR engine

`crates/tinyasr` is the upstream engine with [`patches/tinyasr-engine-v2.patch`](patches/tinyasr-engine-v2.patch) applied:

- **Hotword cap raised from 64 to 2,000 terms**, plus a C API to pass an explicit phrase list.
- **No more empty answers on short utterances.** Quiet one- or two-word clips are recovered when there is real evidence of speech, without hallucinating text on background noise.
- **ARM index-overflow fix** in the `i8mm` matmul kernel (`kernels.rs`) that showed up with multi-threaded decoding.

The patch applies cleanly on top of [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr), so you can use it without this server.

## License and credits

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Built on [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) and the models from [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR), both Apache-2.0. Voice activity detection by [Silero VAD](https://github.com/snakers4/silero-vad).
