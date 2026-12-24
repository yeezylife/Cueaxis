# Cueaxis

> Cueaxis was called **WhisperSubTranslate** until 2.6.0. Your settings, models and history carry over: on first start the data folder moves from `%APPDATA%\WhisperSubTranslate` to `%APPDATA%\Cueaxis` by itself.

> **Using 2.6.0?** Its in-app updater cannot install updates. Download [the latest version](https://github.com/Blue-B/Cueaxis/releases/latest) once and replace the app folder; settings and models stay in `%APPDATA%\Cueaxis`. From 2.6.1 on, updates install by themselves.

English | [한국어](./docs/README.ko.md) | [日本語](./docs/README.ja.md) | [中文](./docs/README.zh.md) | [Polski](./docs/README.pl.md)

Turn video or audio into SRT subtitles on your computer. Transcribe with Whisper, or choose Cohere Transcribe 2 on Windows. Keep the original subtitles, translate them offline with Hy-MT3, or use an online translator.

[Getting started](#getting-started) | [Download size and disk space](#download-size-and-disk-space) | [Speech recognition models](#speech-recognition-models) | [Translation engines](#translation-engines) | [Changelog](docs/CHANGELOG.md)

> This app creates new subtitles from your video's audio (speech to text). It does not extract embedded subtitle tracks or read on-screen text (no OCR).

## Preview

[![30-second real app demo](assets/demo/demo-30s.webp)](assets/demo/demo-30s.mp4)

<details>
<summary>Static app screenshot</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero/hero-dark.png">
  <img src="assets/hero/hero.png" alt="Cueaxis main UI">
</picture>

</details>

## Features

- Local speech recognition for video and audio; no account or media upload.
- Video and audio: MP4, MKV, WebM, MP3, M4A, FLAC, WAV and more. You can also translate an existing SRT.
- Offline Hy-MT3 translation after model download, or online engines with your own keys where required.
- Missed-speech recovery on Windows, including quiet speech and speech over music.
- In **Settings → Transcription** on Windows x64, you can mark speaker changes with `-`. This experimental option downloads 290 MB on first use and does not label speakers by name.
- Natural cue splitting; Korean, Japanese and Chinese cues omit the final period (ellipses, `?` and `!` stay).
- Automatic model downloads, queue, live progress and local job history.
- Search, copy and fold the subtitle list while a job runs; an experimental estimate shows the time left.
- Local translation works on several groups of subtitles at once when an NVIDIA card has the memory for it; there is nothing to set.
- Sync repair models for timing drift; automatic updates and optional anonymous usage statistics.

## Getting started

### Users

**[Download the latest Windows x64 ZIP (about 0.22 GB)](https://github.com/Blue-B/Cueaxis/releases/latest)**

Choose `Cueaxis-v<version>-win-x64.zip` under Assets, not a source archive. Extract the whole ZIP to a new folder and run `Cueaxis.exe` there. You don't need Python or the CUDA Toolkit. On NVIDIA PCs the app downloads and verifies a GPU pack once in the background. Linux users can run from source or [build an AppImage or .deb](#build-linux).

1. Setup recommends a speech model and an offline translator for your PC. You can change either one. **Download later** leaves translation off until you choose a translator. When a job needs a missing model, the app asks before downloading it.
2. Drop a video or audio file into the window or click **Choose files**. Set **Transcription language** to the language you hear, or leave it on **Auto**.
3. Under **Engine** on the right, click **Speech** or **Translation** to choose a model. If you only see installed models, switch from **Installed** to **All**. Use **Models** to download or delete files.
4. For the original subtitles only, choose **Engine → Translation → No translation**. Otherwise, choose a translator and select one or more languages under **Translate into**.
5. Click **Create subtitles**. When the job finishes, use **Show in folder** under **Output** to find the `.srt` files.

Already have an SRT? Add it and choose a translator and target language. No speech model is needed. With translation off, SRT inputs are skipped.

#### Output names

Video and audio follow the same naming rules. Without translation you get `video.srt`. With translation, the first checked language in the list gets `video.srt`. For example, translating English into Korean and Japanese gives you `video.srt` (Korean), `video.ja.srt` (Japanese) and `video.en.srt` (original). If the source language is unknown or also a target, the original keeps `video.srt` and every translation gets a language suffix. Translating an existing `movie.en.srt` into Korean creates `movie.ko.srt`.

With translation on, **Also save the original subtitles** is checked by default. If you uncheck it, Cueaxis removes the transcript it created only after all translations succeed. It never deletes an SRT you added.

By default, files go next to the input and get a new name if one already exists. In **Settings → Output and downloads**, you can change the folder, skip existing files or overwrite them.

#### Download size and disk space

Only download the models you want. For an original SRT, you need one speech model. For offline translation, add one Hy-MT3 model. These are approximate download sizes in decimal units, not memory requirements. Leave room for the extracted app and temporary files.

| App and optional files      |    Size |
| --------------------------- | ------: |
| Windows x64 ZIP (2.6.5)     | 0.22 GB |
| NVIDIA GPU pack (once)      | 1.02 GB |
| Speaker marks (Windows x64) |  290 MB |

Use Auto to try GPU acceleration first. Whisper and local translation can use Vulkan or CPU while the NVIDIA pack is downloading.

| Speech recognition                                     |    Size |
| ------------------------------------------------------ | ------: |
| Whisper tiny                                           | 77.7 MB |
| Whisper base                                           |  148 MB |
| Whisper small                                          |  488 MB |
| Whisper medium                                         | 1.53 GB |
| Whisper large-v3-turbo                                 | 1.62 GB |
| Whisper large-v3                                       | 3.10 GB |
| Cohere Transcribe 2 Nano                               |  339 MB |
| Cohere Transcribe 2                                    | 1.52 GB |
| CrispASR (shared by both Cohere models)                |   38 MB |
| Faster-Whisper-XXL + Whisper large-v2 (Precise / Lite) | 4.51 GB |

**Windows only:** Cohere Transcribe 2 / Nano (CrispASR), Sync-focused (Faster-Whisper-XXL).

| Offline translation |     Size |
| ------------------- | -------: |
| Hy-MT3 1.8B Q4      |  1.35 GB |
| Hy-MT3 1.8B Q8      |  1.91 GB |
| Qwen3-4B-Ja2Zh Q4 |  2.50 GB |
| Qwen3-4B-Ja2Zh Q5 |  2.89 GB |
| Hy-MT3 7B Q4        |  4.62 GB |
| Hy-MT3 7B Q6        |  6.16 GB |
| Hy-MT3 7B Q8        |  8.73 GB |
| Hy-MT3 30B-A3B IQ2  | 13.08 GB |
| Hy-MT3 30B-A3B Q4   | 19.50 GB |
| Hy-MT3 30B-A3B Q8   | 32.79 GB |

[Speech recognition models](#speech-recognition-models) | [Translation engines](#translation-engines) | [Portable data layout](#portable-data-layout)

### Developers

```bash
npm ci
npm start
```

- Node.js >= 22.12.0 (see `engines` in `package.json`); use the committed lockfile
- Dependency installation also provisions whisper.cpp (CUDA and Vulkan builds on Windows); allow several GB of disk space
- FFmpeg is included via npm. Speech models download on demand.

Application code is organized under `src/main/` (Electron main process and services), `src/preload/` (renderer bridge), `src/renderer/` (UI), and `src/shared/` (shared IPC channels).

### Linux

```bash
sudo apt install cmake build-essential git ffmpeg   # Ubuntu/Debian
npm ci
npm start
```

For CUDA acceleration, install the NVIDIA CUDA Toolkit before `npm ci`. Manual whisper.cpp build steps are in [CONTRIBUTING.md](CONTRIBUTING.md).

- **Linux keyring**: API keys are stored via Electron safeStorage (libsecret). Without a keyring daemon (headless SSH session, minimal desktop/WM), saving falls back to legacy AES with a hardcoded key: the app logs an explicit security warning and marks the save as `insecure`. That storage is **not secure** - install `gnome-keyring` (or run in a desktop session with a keyring) to enable secure storage.

### Build (Linux)

```bash
npm ci
npm run build-linux -- --publish never   # dist2/: AppImage, .deb
```

The Linux x64 packages bundle whisper.cpp (built by `npm ci`), FFmpeg and the node-llama-cpp CPU + Vulkan backends, so a packaged install does not need system FFmpeg. CI packages are built without the CUDA Toolkit and keep whisper.cpp on CPU. For a local CUDA build, install the CUDA Toolkit before `npm ci` and run `npm run build-linux`; the target machine then needs the CUDA runtime. When packaging on a build machine for other CPUs, set `WHISPER_PORTABLE_BUILD=1` before `npm ci` so whisper.cpp is compiled without `-march=native`.

Verify the packages with `node scripts/verify-linux-package.js`, and boot the AppImage headlessly with `xvfb-run --auto-servernum -s "-screen 0 1280x800x24" bash scripts/smoke-linux-app.sh dist2/Cueaxis-*-linux-*.AppImage`.

- **AppImage**: requires FUSE 2 (on Ubuntu 24.04 install `libfuse2t64`), or start it with `APPIMAGE_EXTRACT_AND_RUN=1`. It also needs `libgomp1` installed on the system (the .deb installs it as a dependency).
- **.deb**: declares its GTK, GBM, ALSA and libsecret dependencies; install it with `sudo apt install ./Cueaxis-<version>-linux-amd64.deb`.

### Build (Windows)

```bash
npm run build-win -- --publish never   # artifacts are emitted to dist2/
```

Build on Windows for normal Windows dependency installation. When cross-building from Linux, npm may omit Windows-only optional packages. The build workspace must include the lockfile-pinned `@node-llama-cpp/win-x64`, `win-x64-cuda`, `win-x64-cuda-ext`, and `win-x64-vulkan` packages, including their JS/JSON metadata and native binaries. A successful build alone does not verify that local translation can load its backend on Windows.

## Speech recognition models

### Whisper (whisper.cpp)

Whisper runs in whisper.cpp (CUDA, Vulkan or CPU depending on the build and hardware). Setup recommends `large-v3-turbo` if at least 2 GB of dedicated VRAM remains after reserving 1 GB for the desktop. Otherwise it suggests `small`, or `base` if RAM is under 8 GB.

| Model                  | Download | Recommended VRAM | Speed   | Notes                                        |
| ---------------------- | -------- | ---------------- | ------- | -------------------------------------------- |
| Whisper tiny           | 77.7 MB  | 1 GB             | Fastest | Basic                                        |
| Whisper base           | 148 MB   | 1 GB             | Fast    | Good                                         |
| Whisper small          | 488 MB   | 1 GB             | Medium  | Better                                       |
| Whisper medium         | 1.53 GB  | 2 GB             | Medium  | Great                                        |
| Whisper large-v3-turbo | 1.62 GB  | 2 GB             | Fast    | Best all-round                               |
| Whisper large-v3       | 3.10 GB  | 4 GB             | Slow    | Slower than large-v3-turbo but more accurate |

### Cohere Transcribe 2 (Windows only)

Both models recognize [14 languages](#language-support). Both sizes share the CrispASR engine (38 MB once). Auto tries Vulkan, then CPU. The setting to suppress repeated or invented lines is disabled for Cohere. On the **Auto** language setting, two supported languages in one video are both transcribed, and a file in an unsupported language stops with a message to pick a Whisper model.

| Model                    | Download | Recommended VRAM | Speed     | Notes                    |
| ------------------------ | -------- | ---------------- | --------- | ------------------------ |
| Cohere Transcribe 2 Nano | 339 MB   | 1 GB             | Very fast | For PCs with less memory |
| Cohere Transcribe 2      | 1.52 GB  | 3 GB             | Fast      | Try for quiet dialogue   |

### Sync-focused / Faster-Whisper-XXL (Windows only)

Sync uses Faster-Whisper-XXL to transcribe the recording again when subtitles drift. Precise and Lite share the same engine (1.42 GB) and Whisper large-v2 model (3.09 GB). Lite uses less GPU memory. On CPU both use int8.

| Model                      | Download | Recommended VRAM | Speed | Notes                            |
| -------------------------- | -------- | ---------------- | ----- | -------------------------------- |
| Whisper large-v2 (Precise) | 4.51 GB  | 4.5 GB           | Slow  | First download, including engine |
| Whisper large-v2 (Lite)    | shared   | 3 GB             | Slow  | Shares files with Precise        |

Sync uses CUDA or CPU, not Vulkan. Without compatible CUDA hardware, including on RTX 50 series cards, Sync runs on CPU. For GPU transcription on RTX 50, use Whisper `large-v3-turbo`.

Sizes and memory requirements are approximate. Actual RAM/VRAM use depends on the backend, model and settings; download size is not runtime memory usage.

## Translation engines

Hy-MT3 translates subtitles on your PC and can use nearby lines for context. Setup recommends a model based on your graphics memory, from 1.8B Q4 to 30B-A3B Q8. If you used Hy-MT2, Cueaxis maps your selection to Hy-MT3 and downloads the new model on first use. For Japanese subtitles into Chinese there is also Qwen3-4B-Ja2Zh (Q4/Q5), a specialist fine-tune that translates one cue at a time and refuses every other known language pair (with the source language on Auto it trusts your choice and does not check the input is Japanese); its Hugging Face repo is gated, so downloading it needs an account that accepted the repo's terms plus an `HF_TOKEN` environment variable (or place the GGUF in the translation models folder yourself). Each local prompt can be edited under its models on the Models page's Translation tab — Hy-MT3's template (with {{targetLang}} and {{text}}) under the Hy-MT3 cards, Qwen3-Ja2Zh's system prompt under its card — with a restore-default button. Qwen3-Ja2Zh's parallel cue count is capped at 4 by default (Settings > Translation) so a long file does not keep the graphics card at its power limit; raise it for speed or lower it for a cooler card. Online alternatives are listed below.

Notes list recommended VRAM / RAM. Download size is not runtime memory use.

| Engine                             | Offline | API key | Cost            | Notes                                                                                        |
| ---------------------------------- | :-----: | :-----: | --------------- | -------------------------------------------------------------------------------------------- |
| Hy-MT3 1.8B Q4 (local, default)    |   Yes   |   No    | Free            | ~1.35GB, VRAM 2GB / RAM 4GB, on-device                                                       |
| Hy-MT3 1.8B Q8 (local)             |   Yes   |   No    | Free            | ~1.91GB, VRAM 4GB / RAM 4GB, higher precision                                                |
| Qwen3-4B-Ja2Zh Q4 (local)          |   Yes   |   No    | Free            | ~2.50GB, VRAM 4GB / RAM 8GB, Japanese→Chinese only; gated download (HF_TOKEN)                |
| Qwen3-4B-Ja2Zh Q5 (local)          |   Yes   |   No    | Free            | ~2.89GB, VRAM 4GB / RAM 8GB, Japanese→Chinese only, higher precision; gated download (HF_TOKEN) |
| Hy-MT3 7B Q4 (local)               |   Yes   |   No    | Free            | ~4.62GB, VRAM 6GB / RAM 8GB, for 6 GB graphics cards                                         |
| Hy-MT3 7B Q6 (local)               |   Yes   |   No    | Free            | ~6.16GB, VRAM 8GB / RAM 12GB, for 8 GB+ graphics cards                                       |
| Hy-MT3 7B Q8 (local)               |   Yes   |   No    | Free            | ~8.73GB, VRAM 12GB / RAM 16GB, for 12 GB+ graphics cards                                     |
| Hy-MT3 30B-A3B IQ2 (local)         |   Yes   |   No    | Free            | ~13.1GB, VRAM 16GB / RAM 16GB, largest model                                                 |
| Hy-MT3 30B-A3B Q4 (local)          |   Yes   |   No    | Free            | ~19.5GB, VRAM 24GB / RAM 32GB (Mac: 32GB memory)                                             |
| Hy-MT3 30B-A3B Q8 (local)          |   Yes   |   No    | Free            | ~32.8GB, VRAM 36GB / RAM 48GB, practically the original quality                              |
| MyMemory                           |   No    |   No    | Free            | Daily limits apply                                                                           |
| DeepL                              |   No    |   Yes   | Varies by plan  | Check your account's current API limits                                                      |
| OpenAI (configurable model)        |   No    |   Yes   | Paid            | Select or enter a model in Settings                                                          |
| Gemini (configurable model)        |   No    |   Yes   | Varies by model | Account limits apply ([get key](https://aistudio.google.com/app/apikey))                     |
| Claude (configurable model)        |   No    |   Yes   | Paid            | Select or enter a model in Settings ([get key](https://console.anthropic.com/settings/keys)) |
| Custom OpenAI-compatible providers |   No    |   Yes   | Varies          | Bring your own endpoint (OpenRouter, Ollama, vLLM, …)                                        |

Local Hy-MT translation needs no API key or network connection after the model download, and has no per-use cost. Subtitle text stays on your machine when using this engine.

Before downloading, Cueaxis warns if the model may not fit your PC. It checks the file size and SHA-256 before installation. For unchanged files it can reuse the verification result across restarts. A failed download does not replace an installed model. If an installed model fails its hash check, Cueaxis removes it and downloads it again on next use.

Local translation selects CUDA, Vulkan, Metal or CPU according to availability, separately from speech recognition. Other GPU workloads can slow it down. A timed-out, partly offloaded model can fall back to CPU until restart.

Local translation decides by itself how many groups of subtitles it translates at once; there is nothing to set. When the model is fully loaded on an NVIDIA (CUDA) card it opens 16 groups in one context on a card with several GB of memory to spare, otherwise 8, 4 or one at a time, by the memory that is free. Short files, other graphics cards and the CPU translate one at a time. The **This file** panel shows the number (for example “8 groups”) and says when it was reduced to fit the graphics card. The first run on a PC or after a driver update can take a few minutes longer, because the graphics driver compiles code for it. If several groups at once fail to start, run out of memory, stop responding or crash, the app says so and goes on one at a time on the same GPU; the cause is recorded in `errors.log`. This is separate from the CPU fallback of the automatic device choice and does not guarantee success.

### Translation quality (offline engine)

The local engines are Tencent's Hy-MT3 (1.8B default; 7B and 30B-A3B optional) and, for Japanese into Chinese only, Qwen3-4B-Ja2Zh. The Models page shows a rough quality estimate for the latter; it has no score on Tencent's benchmark. Tencent's [Hy-MT3 report](https://arxiv.org/abs/2611.27673) gives its results on standard machine translation benchmarks; those measure the model itself, not Cueaxis.

![Tencent Hy-MT3 official benchmark figures](assets/hy-mt3-benchmark.png)

Source: [Tencent’s official Hy-MT3 report, Tables 2 and 3](https://arxiv.org/html/2611.27673v2#S3.T2); underlying model scores, not an app re-benchmark.

MyMemory has daily limits; for longer jobs, consider another engine.

## Language support

- UI: Korean, English, Japanese, Chinese, Polish
- 15 target languages for translation: ko, en, ja, zh, es, fr, de, it, pt, ru, hu, ar, pl, tr, fa
- Whisper: automatic detection or 17 manual choices, including Ukrainian (`uk`). The manual list is not the limit of automatic detection.
- Cohere Transcribe 2 and Nano support 14 spoken languages: Korean, English, Japanese, Chinese, Vietnamese, Arabic, French, German, Spanish, Portuguese, Italian, Dutch, Greek, Polish

For spoken languages outside this list, use Whisper.

## Data storage

Settings, model files, logs and history are stored locally. Online translation sends subtitle text to the selected service; local Hy-MT translation does not.

**Updates and anonymous usage statistics (2.6.0).** Automatic updates are off by default: the app does not check at startup, and the anonymous statistics that ride on that check are not sent. Turning **Automatically update** on checks at startup and downloads updates while idle, verifies SHA-256 and replaces the app folder on restart, leaving user data intact. Anonymous usage statistics are off by default too; with **Send anonymous usage statistics** turned on, the first successful startup check each UTC day also sends the anonymous numbers listed under _Privacy: anonymous usage statistics_ below; later checks that day, or checks when the server is unavailable, use GitHub directly without an ID. **Check for updates** in About works either way and only shows a notice while automatic updates are off. Older 2.5.2 builds must be updated manually.

**Error reports (2.6.0).** After a failed job you can press **Report a problem**. The app shows the exact text first: app version, OS, CPU, GPU/VRAM and RAM, the engine, model and device, the error code and reason, and the last 200 log lines with file names, folder paths and subtitle text replaced by `<file>`, `<path>` and `<text>`. Nothing is sent unless you press **Send to the developer** (one report at a time, at most 10 per day); you can also copy the text or open a prefilled GitHub issue. Each report is sent with the random install ID, the same ID as the daily usage check, so a report can be matched to that install's usage rows. The server keeps a report for 30 days; for rate limiting it keeps only a salted hash of the network address (never the address itself), for two days. Settings > About > Copy diagnostics uses the same redaction.

| Data                | Location                                                                    |
| ------------------- | --------------------------------------------------------------------------- |
| Settings & API keys | `%APPDATA%\Cueaxis\translation-config-safe.json`                            |
| Job history         | `%APPDATA%\Cueaxis\history.json` (up to 200 entries)                        |
| Error logs          | `%APPDATA%\Cueaxis\logs\errors.log`                                         |
| Speech models       | `%APPDATA%\Cueaxis\models\speech` (`whisper`, `cohere`, `sync`, `speakers`) |

Some Whisper and speaker files may use a separate path on Windows accounts with non-ASCII names: `C:\Users\Public\Cueaxis-<SID>\models\speech`

Local translation models are stored in `%APPDATA%\Cueaxis\models\translation`. The paths above are Windows defaults; portable mode redirects the user data folder.

In Settings, **Copy diagnostics** omits API keys, paths and subtitle text. **Show error log in folder** reveals the actual log location, including portable mode. If no error log exists, it opens the folder without creating an empty log. Review raw logs for private paths or content before sharing them.

API keys use OS-level safe storage where available (see the Linux keyring warning above), and the config must never be committed or bundled. Job history is optional (toggle in Settings) and capped at 200 entries.

### Privacy: anonymous usage statistics

With **Send anonymous usage statistics** turned on (it is off by default), the first successful update check each UTC day sends these fields to the project's update server, the same list the settings screen shows:

- the app version, the UI language and the install ID: a random number made on this PC, not tied to your name, account or hardware
- the graphics card class (NVIDIA, AMD, Intel, none); for NVIDIA its memory rounded down to a step (such as 6 or 8 GB) and its generation (such as Ada for the 40 series, Blackwell for the 50 series)
- the speech model in use, the translation method (local, DeepL, OpenAI, Gemini, Claude, custom, MyMemory, none) and the local translation model
- since the last check: jobs started, jobs that succeeded, failures per short error code, and for a local translation model that failed to load, which model it was
- first-use steps: downloads of a speech model, the NVIDIA acceleration pack and a local translation model, each as succeeded or a short failure code
- for each transcription (up to 20 a day): the model it used, the device (CUDA, Vulkan, CPU), the spoken-language setting, the audio length range and the seconds it took per second of audio
- for each translation (up to 20 a day): the translation method (for local translation also its model and how many groups ran at once), the subtitle line count range and the seconds per line
- how often the time estimate was within 10, 25 or 50 % or further off

Never sent: file names, folder paths, audio or subtitle content, API keys, prompts, cloud model names, the exact graphics card model, or your IP address as such. The server sees the address only to limit how often one network can send, keeps just a keyed hash of it for that, and deletes it after two days.

It is controlled by **Send anonymous usage statistics** in **Settings → Updates & privacy**; while it is off, nothing is recorded and update checks go straight to GitHub without an ID.

Online translation engines you pick (DeepL, OpenAI, Gemini, Claude, MyMemory or a custom provider) receive the subtitle text directly from your PC, under that service's own terms and privacy policy; it does not pass through the project's server. The local translator sends nothing.

### Portable data layout

By default Windows keeps settings, history and models in `%APPDATA%\Cueaxis`. To keep them with the app, create `portable-data/` next to `Cueaxis.exe` before starting it. The `WHISPER_PORTABLE_DATA` environment variable takes precedence if set. With `portable-data/` inside the app folder the in-app update is off, and when you replace the app folder by hand, move `portable-data/` into the new folder.

### Uninstall and cleanup

Check **Settings → About → App data location** before removing Cueaxis. **If you use `portable-data/`, back it up first. Deleting the app folder also deletes everything inside it.** Close Cueaxis and delete the unzipped folder. Data stored elsewhere stays on disk. To remove that too, check the paths shown in the app, including any separate speech model folder.

## Contributing

Read the [contributor terms](CONTRIBUTING.md#contributor-terms) before submitting a contribution.

Pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for branch
naming, commit style, the manual test checklist, and the manual whisper.cpp
build. To add a UI language or translation target, see the
[Translation Guide](docs/TRANSLATION.md).

The UI translations in [`locales/*.json`](locales/) are maintained by the
project maintainer.

## Contributors

Thanks to everyone who helps make Cueaxis better.

<a href="https://github.com/Blue-B"><img src="https://github.com/Blue-B.png?size=80" width="80" alt="Blue-B" title="Blue-B" /></a>
<a href="https://github.com/matbgn"><img src="https://github.com/matbgn.png?size=80" width="80" alt="matbgn" title="matbgn" /></a>
<a href="https://github.com/AtillaTahak" title="AtillaTahak"><img src="https://github.com/AtillaTahak.png?size=80" width="80" alt="AtillaTahak" /></a>
<a href="https://github.com/ThorstenWessel" title="ThorstenWessel"><img src="https://github.com/ThorstenWessel.png?size=80" width="80" alt="ThorstenWessel" /></a>
<a href="https://github.com/gyy147852qq-boop" title="gyy147852qq-boop"><img src="https://github.com/gyy147852qq-boop.png?size=80" width="80" alt="gyy147852qq-boop" /></a>

## Support

If this project saves you time, supporting it directly helps with bug fixes, model reliability, and new translation options.

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-GitHub-EA4AAA?style=for-the-badge&logo=github-sponsors&logoColor=white)](https://github.com/sponsors/Blue-B) [![Buy Me A Coffee](https://img.shields.io/badge/Buy_Me_A_Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=000)](https://buymeacoffee.com/beckycode7h) [![PayPal](https://img.shields.io/badge/Donate-PayPal-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/ncp/payment/ZEWFKDX595ESJ)

## Acknowledgments

- whisper.cpp by Georgi Gerganov: [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp)
- Hy-MT3 by Tencent: [Tencent-Hunyuan/Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3); Hy-MT3 7B Q4/Q6 quantisation by [Xylolabs](https://huggingface.co/Xylolabs/Hy-MT3-7B-GGUF)
- FFmpeg: [ffmpeg.org](https://ffmpeg.org/)
- Cohere Transcribe 2 / Nano: [CrispASR](https://github.com/CrispStrobe/CrispASR), [GGUF 2B](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF), [GGUF Nano](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF)
- Faster-Whisper-XXL: [Purfview/whisper-standalone-win](https://github.com/Purfview/whisper-standalone-win)
- Silero VAD, `deepl-node`, `node-llama-cpp`, `axios`, and other npm dependencies

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full list of bundled/downloaded components and their licenses.

## License

Copyright (C) 2024-2026 Blue-B. Licensed under the GNU General Public License v3.0 or later ([LICENSE](LICENSE)). External APIs and services (DeepL, OpenAI, Gemini, etc.) require compliance with their own terms.
