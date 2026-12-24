# Cueaxis

> Cueaxis は 2.6.0 まで **WhisperSubTranslate** という名前でした。設定、モデル、履歴はそのまま引き継がれます。初回起動時にデータフォルダーが `%APPDATA%\WhisperSubTranslate` から `%APPDATA%\Cueaxis` へ自動で移動します。

> **2.6.0 をお使いの方へ:** アプリ内アップデートでインストールできません。[最新版](https://github.com/Blue-B/Cueaxis/releases/latest) を一度手動で入手し、アプリフォルダーを置き換えてください。設定とモデルは `%APPDATA%\Cueaxis` にそのまま残ります。2.6.1 からは自動でアップデートされます。

[English](../README.md) | [한국어](./README.ko.md) | 日本語 | [中文](./README.zh.md) | [Polski](./README.pl.md)

動画や音声を PC 上で文字起こしし、SRT 字幕を作成します。音声認識には Whisper を使い、Windows では Cohere Transcribe 2 も選べます。原文のまま保存するほか、Hy-MT3 でオフライン翻訳したり、オンライン翻訳サービスを使ったりできます。

[はじめに](#はじめに) | [ダウンロード容量](#ダウンロード容量) | [音声認識モデル](#音声認識モデル) | [翻訳エンジン](#翻訳エンジン) | [変更履歴](CHANGELOG.md)

> このアプリは動画の音声から新しい字幕を作成します(音声認識)。埋め込み字幕トラックの抽出や画面文字の読み取り(OCR)は行いません。

## プレビュー

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/hero/hero-dark.png">
    <img src="../assets/hero/hero.png" alt="Cueaxis メイン画面" width="100%">
  </picture>
</p>

## 主な機能

- 動画・音声のローカル音声認識。アカウントもメディアのアップロードも不要。
- MP4、MKV、WebM などの動画や MP3、M4A、FLAC、WAV などの音声に対応。既存の SRT も翻訳できます。
- モデル取得後は Hy-MT3 でオフライン翻訳。オンラインエンジンでは必要に応じて自分のキーを使用。
- Windows では小さな声や音楽に埋もれた声など、認識から漏れた発話を再処理。
- Windows x64 の **設定 → 文字起こし** では、話者が変わると字幕の先頭に `-` を付けられます。話者名は表示しません。初回に約 290 MB をダウンロードする実験的な機能です。
- 自然な字幕分割。韓国語・日本語・中国語の字幕末尾の句点を省略(三点リーダー、`?`、`!` は維持)。
- モデル自動ダウンロード、キュー、リアルタイム進捗、ローカル履歴。
- 処理中に字幕リストの検索、コピー、折りたたみが可能。残り時間の目安も表示します(実験的機能)。
- NVIDIA グラフィックカードのメモリに余裕があれば、ローカル翻訳が字幕の複数グループを同時に処理します。設定は不要です。
- 同期補正モデル、自動更新、任意の匿名利用統計。

## はじめに

### ユーザー

**[最新版の Windows x64 ZIP をダウンロード (約 0.22 GB)](https://github.com/Blue-B/Cueaxis/releases/latest)**

リリースの Assets からソースコードではなく `Cueaxis-v<バージョン>-win-x64.zip` を選びます。新しいフォルダーにすべて展開し、中の `Cueaxis.exe` を実行します。Python や CUDA Toolkit のインストールは不要です。NVIDIA 搭載機では初回に GPU 高速化パックをバックグラウンドでダウンロードし、検証します。Linux では下記の手順でソースから実行するか、[AppImage や .deb をビルド](#linux-ビルド)してください。

1. 初回設定では PC に合った音声認識モデルとオフライン翻訳モデルが提案され、別のモデルにも変更できます。**あとでダウンロード** を選ぶと、翻訳は翻訳エンジンを選ぶまでオフです。必要なモデルがなければ、ダウンロード前に確認が出ます。
2. 動画や音声をドロップするか、**ファイルを選ぶ** で追加します。**文字起こしの言語** は **自動** のままにするか、音声の言語を選びます。
3. 右側の **エンジン** で **音声認識** または **翻訳** をクリックしてモデルを選びます。候補が少ない場合は **インストール済み** から **すべて** に切り替えてください。ダウンロードと削除は **モデル** で行います。
4. 原文だけなら **エンジン → 翻訳 → 翻訳しない** を選びます。翻訳する場合は翻訳エンジンを選び、**翻訳先の言語** で言語を一つ以上選びます。
5. **字幕を作成** をクリックします。完了後、**出力** の **フォルダーで表示** から `.srt` ファイルを確認できます。

SRT ファイルを追加して翻訳エンジンと翻訳先を選べば、音声認識モデルなしで翻訳できます。翻訳をオフにすると SRT はスキップされます。

#### 出力ファイル名

動画と音声で命名規則は同じです。翻訳なしなら `video.srt` です。翻訳すると、一覧でチェックした言語のうち一番上の言語が `video.srt` になります。英語から日本語と中国語に翻訳すると、日本語は `video.srt`、中国語は `video.zh.srt`、原文は `video.en.srt` になります。原文の言語が不明な場合や翻訳先にも含まれる場合は、原文が `video.srt` のままで、全翻訳に言語コードが付きます。既存の `movie.en.srt` を日本語に翻訳すると `movie.ja.srt` ができます。

翻訳時は **原文の字幕も保存** が初期設定でオンです。オフにすると、すべての翻訳が成功した場合に限り、アプリが作成した原文字幕を削除します。追加した SRT は削除しません。

既定では入力と同じフォルダーに保存し、同名ファイルがあれば別名で保存します。**設定 → 出力とダウンロード** で保存先を変更したり、既存ファイルをスキップまたは上書きしたりできます。

#### ダウンロード容量

すべてのモデルをダウンロードする必要はありません。原文字幕には音声認識モデルを一つ、オフライン翻訳にはさらに Hy-MT3 を一つ選びます。以下はメモリ使用量ではなく、ダウンロード容量の目安です (10 進単位)。展開後のアプリと一時ファイル用の空き容量も必要です。

| アプリとオプション                             |    容量 |
| ---------------------------------------------- | ------: |
| Windows x64 ZIP (2.6.5)                        | 0.22 GB |
| NVIDIA GPU アクセラレーションパック (初回のみ) | 1.02 GB |
| 話者交代の表示 (Windows x64)                   |  290 MB |

デバイスの自動設定では GPU を優先します。NVIDIA 高速化パックのダウンロード中も、Whisper とローカル翻訳は Vulkan または CPU で実行できます。

| 音声認識                                              |    容量 |
| ----------------------------------------------------- | ------: |
| Whisper tiny                                          | 77.7 MB |
| Whisper base                                          |  148 MB |
| Whisper small                                         |  488 MB |
| Whisper medium                                        | 1.53 GB |
| Whisper large-v3-turbo                                | 1.62 GB |
| Whisper large-v3                                      | 3.10 GB |
| Cohere Transcribe 2 Nano                              |  339 MB |
| Cohere Transcribe 2                                   | 1.52 GB |
| CrispASR (Cohere 両モデル共通)                        |   38 MB |
| Faster-Whisper-XXL + Whisper large-v2 (精密 / ライト) | 4.51 GB |

**Windows のみ:** Cohere Transcribe 2 / Nano (CrispASR), 同期特化 (Faster-Whisper-XXL).

| オフライン翻訳     |     容量 |
| ------------------ | -------: |
| Hy-MT3 1.8B Q4     |  1.35 GB |
| Hy-MT3 1.8B Q8     |  1.91 GB |
| Qwen3-4B-Ja2Zh Q4 |  2.50 GB |
| Qwen3-4B-Ja2Zh Q5 |  2.89 GB |
| Hy-MT3 7B Q4       |  4.62 GB |
| Hy-MT3 7B Q6       |  6.16 GB |
| Hy-MT3 7B Q8       |  8.73 GB |
| Hy-MT3 30B-A3B IQ2 | 13.08 GB |
| Hy-MT3 30B-A3B Q4  | 19.50 GB |
| Hy-MT3 30B-A3B Q8  | 32.79 GB |

[音声認識モデル](#音声認識モデル) | [翻訳エンジン](#翻訳エンジン) | [ポータブルデータレイアウト](#ポータブルデータレイアウト)

### 開発者

```bash
npm ci
npm start
```

- Node.js 22.12.0 以上 (`package.json` の `engines` を参照)。リポジトリのロックファイルを使用します
- 依存関係のインストール時に whisper.cpp も用意されます (Windows は CUDA と Vulkan ビルド)。数 GB 以上の空き容量を確保してください
- FFmpeg は npm でインストールされます。音声認識モデルは必要なときにダウンロードします。

アプリケーションコードは `src/main/` (Electron のメインプロセスとサービス)、`src/preload/` (レンダラーブリッジ)、`src/renderer/` (UI)、`src/shared/` (共有 IPC チャンネル)で構成されています。

### Linux

```bash
sudo apt install cmake build-essential git ffmpeg   # Ubuntu/Debian
npm ci
npm start
```

CUDA 高速化が必要な場合は `npm ci` の前に NVIDIA CUDA Toolkit を入れてください。whisper.cpp の手動ビルド手順は [CONTRIBUTING.md](../CONTRIBUTING.md) にあります。

- **Linux キーリング**: API キーは Electron safeStorage (libsecret) で保存されます。キーリングデーモンがない環境(ヘッドレス SSH セッション、最小構成のデスクトップ/WM)では、ハードコードされたキーを使う従来の AES 方式にフォールバックし、アプリは明示的なセキュリティ警告を記録して保存を `insecure` と表示します。この保存方式は **安全ではありません**。安全な保存を有効にするには `gnome-keyring` をインストールするか、キーリングが動作するデスクトップセッションで実行してください。

### Linux ビルド

```bash
npm ci
npm run build-linux -- --publish never   # 成果物は dist2/ に生成されます: AppImage、.deb
```

Linux x64 パッケージには whisper.cpp(`npm ci` がビルド)、FFmpeg、node-llama-cpp の CPU と Vulkan バックエンドが含まれるため、インストール後にシステムの FFmpeg は不要です。CUDA Toolkit なしでビルドすると whisper.cpp は CPU で動作します。CUDA でビルドするには `npm ci` の前に CUDA Toolkit をインストールして `npm run build-linux` を実行してください。この場合、実行する PC に CUDA ランタイムが必要です。ほかの CPU 向けのパッケージを作るときは、`npm ci` の前に `WHISPER_PORTABLE_BUILD=1` を指定して、whisper.cpp を `-march=native` なしでコンパイルしてください。

パッケージは `node scripts/verify-linux-package.js` で検証でき、AppImage は `xvfb-run --auto-servernum -s "-screen 0 1280x800x24" bash scripts/smoke-linux-app.sh dist2/Cueaxis-*-linux-*.AppImage` で画面なしで起動を確認できます。

- **AppImage**: FUSE 2 が必要です(Ubuntu 24.04 では `libfuse2t64` をインストール)。ない場合は `APPIMAGE_EXTRACT_AND_RUN=1` で起動してください。システムに `libgomp1` もインストールされている必要があります(.deb は依存関係として自動でインストールします)。
- **.deb**: GTK、GBM、ALSA、libsecret への依存が宣言されています。`sudo apt install ./Cueaxis-<バージョン>-linux-amd64.deb` でインストールしてください。

### Windows ビルド

```bash
npm run build-win -- --publish never   # 成果物は dist2/ に出力されます
```

通常の Windows 依存関係をインストールするには Windows 上でビルドしてください。Linux からクロスビルドすると、npm が Windows 専用の optional パッケージを省略する場合があります。ビルドワークスペースには、ロックファイルで固定された `@node-llama-cpp/win-x64`、`win-x64-cuda`、`win-x64-cuda-ext`、`win-x64-vulkan` の各パッケージと、その JS/JSON メタデータおよびネイティブバイナリがすべて必要です。ビルドが成功しただけでは、ローカル翻訳のバックエンドが Windows で読み込めることを確認できません。

## 音声認識モデル

### Whisper (whisper.cpp)

Whisper は whisper.cpp で動作します。ビルドと環境に応じて CUDA、Vulkan または CPU を使います。初回設定では画面表示用に 1 GB を引いた専用 VRAM が 2 GB 以上なら `large-v3-turbo` を推奨します。それ以外は `small`、さらに RAM が 8 GB 未満なら `base` を推奨します。

| モデル                 | ダウンロード | 推奨 VRAM | 速度 | 備考                                |
| ---------------------- | ------------ | --------- | ---- | ----------------------------------- |
| Whisper tiny           | 77.7 MB      | 1 GB      | 最速 | 基本                                |
| Whisper base           | 148 MB       | 1 GB      | 高速 | 良好                                |
| Whisper small          | 488 MB       | 1 GB      | 中速 | より良い                            |
| Whisper medium         | 1.53 GB      | 2 GB      | 中速 | 優秀                                |
| Whisper large-v3-turbo | 1.62 GB      | 2 GB      | 高速 | 総合的に最も無難                    |
| Whisper large-v3       | 3.10 GB      | 4 GB      | 低速 | large-v3-turbo より遅いが、より正確 |

### Cohere Transcribe 2 (Windows のみ)

どちらも[14 言語](#言語サポート)に対応します。どちらも CrispASR エンジン (初回のみ 38 MB) を使います。自動設定では Vulkan を試し、動作しない場合は CPU に切り替えます。Cohere では繰り返しや誤生成を抑える設定は無効です。文字起こしの言語が**自動**の場合、対応言語が2つ混ざった動画は両方を文字起こしし、対応していない言語のファイルは処理を止めて Whisper モデルを選ぶよう案内します。

| モデル                   | ダウンロード | 推奨 VRAM | 速度       | 備考                   |
| ------------------------ | ------------ | --------- | ---------- | ---------------------- |
| Cohere Transcribe 2 Nano | 339 MB       | 1 GB      | 非常に高速 | メモリの少ない PC 向け |
| Cohere Transcribe 2      | 1.52 GB      | 3 GB      | 高速       | 小さな声に             |

### 同期特化 / Faster-Whisper-XXL (Windows のみ)

字幕のタイミングがずれる場合は同期特化モデルで文字起こしをやり直せます。精密とライトは Faster-Whisper-XXL エンジン (1.42 GB) と Whisper large-v2 モデル (3.09 GB) を共有します。ライトは VRAM の使用量を抑えます。CPU では両方とも int8 で動作します。

| モデル                    | ダウンロード | 推奨 VRAM | 速度 | 備考                 |
| ------------------------- | ------------ | --------- | ---- | -------------------- |
| Whisper large-v2 (精密)   | 4.51 GB      | 4.5 GB    | 低速 | 初回はエンジン込み   |
| Whisper large-v2 (ライト) | 共用         | 3 GB      | 低速 | 精密とファイルを共有 |

同期エンジンは CUDA と CPU のみに対応します。CUDA が使えない環境や RTX 50 シリーズでは CPU で実行します。RTX 50 で GPU を使うには Whisper `large-v3-turbo` を選んでください。

サイズと必要メモリは目安です。実際の RAM/VRAM 使用量はバックエンド、モデル、設定によって異なり、ダウンロードサイズとは一致しません。

## 翻訳エンジン

Hy-MT3 は前後の字幕も参考にして PC 上で翻訳します。初回設定では VRAM に応じて 1.8B Q4 から 30B-A3B Q8 までのモデルを提案します。以前 Hy-MT2 を使っていた場合、設定は Hy-MT3 に移行し、初回使用時に新しいモデルをダウンロードします。日本語字幕から中国語への翻訳には、1行ずつ翻訳し、それ以外の既知の言語ペアを拒否する特化ファインチューン（原語が自動設定の場合は選択を信頼し、入力が日本語かどうかは確認しません） Qwen3-4B-Ja2Zh（Q4/Q5）もあります。Hugging Face のリポジトリは承認制のため、ダウンロードには利用条件に同意したアカウントと `HF_TOKEN` 環境変数が必要です（GGUF を翻訳モデルフォルダに自分で置くこともできます）。各ローカルプロンプトは、モデルページの翻訳タブでモデルの下から編集できます。Hy-MT3 のテンプレート（{{targetLang}} と {{text}}）は Hy-MT3 カードの下、Qwen3-Ja2Zh のシステムプロンプトはそのカードの下にあり、既定に戻すボタンも付いています。オンライン翻訳サービスも以下の表に記載しています。 Qwen3-Ja2Zh の同時翻訳数は既定で4に制限されています（設定 > 翻訳）。長いファイルで GPU が電力上限に張り付くのを避けるためで、速さ優先なら上げ、温度優先なら下げられます。

備考の VRAM・RAM は推奨値です。ダウンロード容量と実行時のメモリ使用量は異なります。

| エンジン                         | オフライン | API キー | 費用         | 備考                                                                                       |
| -------------------------------- | :--------: | :------: | ------------ | ------------------------------------------------------------------------------------------ |
| Hy-MT3 1.8B Q4 (ローカル、既定)  |    はい    |   不要   | 無料         | 約1.35GB、VRAM 2GB / RAM 4GB、オンデバイス                                                 |
| Hy-MT3 1.8B Q8 (ローカル)        |    はい    |   不要   | 無料         | 約1.91GB、VRAM 4GB / RAM 4GB、高精度                                                       |
| Qwen3-4B-Ja2Zh Q4 (ローカル) | はい | 不要 | 無料 | 約2.50GB、VRAM 4GB / RAM 8GB、日本語→中国語専用。ダウンロードは承認制（HF_TOKEN） |
| Qwen3-4B-Ja2Zh Q5 (ローカル) | はい | 不要 | 無料 | 約2.89GB、VRAM 4GB / RAM 8GB、日本語→中国語専用、高精度。ダウンロードは承認制（HF_TOKEN） |
| Hy-MT3 7B Q4 (ローカル)          |    はい    |   不要   | 無料         | 約4.62GB、VRAM 6GB / RAM 8GB、6 GB グラフィックカード向け                                  |
| Hy-MT3 7B Q6 (ローカル)          |    はい    |   不要   | 無料         | 約6.16GB、VRAM 8GB / RAM 12GB、8 GB 以上のグラフィックカード向け                           |
| Hy-MT3 7B Q8 (ローカル)          |    はい    |   不要   | 無料         | 約8.73GB、VRAM 12GB / RAM 16GB、12 GB 以上のグラフィックカード向け                         |
| Hy-MT3 30B-A3B IQ2 (ローカル)    |    はい    |   不要   | 無料         | 約13.1GB、VRAM 16GB / RAM 16GB、最大のモデル                                               |
| Hy-MT3 30B-A3B Q4 (ローカル)     |    はい    |   不要   | 無料         | 約19.5GB、VRAM 24GB / RAM 32GB (Mac: メモリ32GB)                                           |
| Hy-MT3 30B-A3B Q8 (ローカル)     |    はい    |   不要   | 無料         | 約32.8GB、VRAM 36GB / RAM 48GB、元のモデルとほぼ同じ品質                                   |
| MyMemory                         |   いいえ   |   不要   | 無料         | 1 日の利用上限あり                                                                         |
| DeepL                            |   いいえ   |   必要   | プランによる | アカウントの現在の API 上限を確認                                                          |
| OpenAI (モデル設定可能)          |   いいえ   |   必要   | 有料         | 設定でモデルを選択または直接入力                                                           |
| Gemini (モデル設定可能)          |   いいえ   |   必要   | モデルによる | アカウントごとの上限あり ([キー取得](https://aistudio.google.com/app/apikey))              |
| Claude (モデル設定可能)          |   いいえ   |   必要   | 有料         | 設定でモデルを選択または直接入力 ([キー取得](https://console.anthropic.com/settings/keys)) |
| カスタム OpenAI 互換プロバイダー |   いいえ   |   必要   | 各種         | 自前エンドポイント (OpenRouter、Ollama、vLLM など)                                         |

ローカル Hy-MT 翻訳は、モデルのダウンロード後は API キーもネットワーク接続も不要で、使用ごとの費用もかかりません。このエンジンを使う場合、字幕テキストは PC の外に出ません。

メモリが足りない可能性がある場合はダウンロード前に警告します。インストール前にファイルサイズと SHA-256 を検証し、変更のないファイルは再起動後も検証結果を再利用できます。ダウンロードに失敗しても既存のモデルは置き換えません。インストール済みモデルがハッシュ検証に失敗した場合は削除し、次回使用時に再ダウンロードします。

ローカル翻訳は音声認識とは別に、利用可能な CUDA・Vulkan・Metal・CPU を選びます。他の GPU 処理で遅くなる場合があります。モデルの一部しか GPU に載らず応答がタイムアウトした場合、再起動まで CPU に切り替わることがあります。

ローカル翻訳は、字幕を何グループ同時に翻訳するかを自動で決めるため、設定は不要です。モデル全体を NVIDIA (CUDA) のグラフィックスカードに配置できる場合は、空きメモリに応じて 16 グループ（メモリに数 GB 以上の余裕があるカード）、8 グループ、4 グループ、1件ずつから選びます。短いファイル、ほかのグラフィックスカード、CPU では1件ずつ翻訳します。グループ数は処理画面の **このファイル** 欄に「8グループずつ」のように表示され、グラフィックスカードに合わせて減らした場合はそのことも表示します。PC で初めて使うときやドライバーの更新後は、グラフィックスドライバーの準備のため数分長くかかることがあります。同時翻訳を開始できない、メモリが足りない、応答しない、途中で停止した場合は、案内を表示して同じ GPU で1件ずつ続け、原因を `errors.log` に記録します。デバイス自動選択による CPU での再試行とは別で、成功を保証するものではありません。

### 翻訳品質 (オフラインエンジン)

ローカルエンジンは Tencent Hy-MT3（既定 1.8B、オプション 7B・30B-A3B）と、日本語から中国語専用の Qwen3-4B-Ja2Zh です。モデルページに表示される後者の品質は大まかな推定で、Tencent のベンチマークのスコアではありません。Tencent の [Hy-MT3 レポート](https://arxiv.org/abs/2611.27673) に標準的な機械翻訳ベンチマークの結果があります。これはモデル自体の結果で、Cueaxis アプリを測定したものではありません。

![Tencent Hy-MT3 公式ベンチマーク結果](../assets/hy-mt3-benchmark.ja.png)

出典: [Tencent 公式 Hy-MT3 レポートの表2・3](https://arxiv.org/html/2611.27673v2#S3.T2)。モデル自体のスコアであり、アプリの再測定ではありません。

MyMemory には日ごとの上限があります。長い処理には別のエンジンも検討してください。

## 言語サポート

- UI: 韓国語、英語、日本語、中国語、ポーランド語
- 翻訳先として選べる15言語: ko, en, ja, zh, es, fr, de, it, pt, ru, hu, ar, pl, tr, fa
- Whisper は言語を自動検出します。手動で選べるのはウクライナ語 (`uk`) を含む 17 言語ですが、自動検出の対象はそれ以外にもあります。
- Cohere Transcribe 2 と Nano の対応言語 (14 言語): 韓国語、英語、日本語、中国語、ベトナム語、アラビア語、フランス語、ドイツ語、スペイン語、ポルトガル語、イタリア語、オランダ語、ギリシャ語、ポーランド語

この 14 言語以外は Whisper を使ってください。

## データ保存

設定、モデルファイル、ログ、処理履歴はローカルに保存されます。オンライン翻訳では字幕テキストを選択したサービスに送信しますが、ローカル Hy-MT 翻訳では送信しません。

**更新と匿名利用統計(2.6.0)。** 自動アップデートは既定でオフです。起動時に確認せず、確認に付随する匿名統計も送信されません。**自動アップデート**をオンにすると起動時に確認し、待機中に更新を取得して SHA-256 を検証し、再起動時にアプリのフォルダーを入れ替えます。ユーザーデータはそのままです。匿名の利用統計も既定でオフです。**匿名の利用統計を送信**をオンにすると、UTC 基準で毎日最初に成功した起動時確認で、下の _プライバシー: 匿名利用統計_ に書いた匿名の数値も送ります。同日の以後の確認やサーバーを利用できない場合は、ID なしで GitHub に直接確認します。情報画面の**アップデートを確認**は常に使え、自動アップデートがオフの間は通知だけを表示します。旧 2.5.2 版は手動更新が必要です。

**エラー報告(2.6.0)。** 処理に失敗したら **問題を報告** を押せます。共有される内容は先にそのまま表示されます: アプリのバージョン、OS、CPU、GPU/VRAM、RAM、使用したエンジン・モデル・デバイス、エラーコードと理由、そしてファイル名・フォルダのパス・字幕テキストを `<file>`、`<path>`、`<text>` に置き換えた直近200行のログ。**開発者に送信** を押さない限り何も送られず(1件ずつ、1日最大10件)、内容のコピーや入力済みのGitHub Issueを開くこともできます。報告にはランダムなインストール ID が一緒に送られます。毎日の利用統計と同じ ID なので、そのインストールの利用記録と結び付けられます。サーバーは報告を30日間保管し、送信回数の制限のためにネットワークアドレスそのものではなくソルト付きハッシュだけを2日間保持します。設定 > 情報の診断情報のコピーも同じ方法で伏せ字にします。

| データ          | 場所                                                                        |
| --------------- | --------------------------------------------------------------------------- |
| 設定と API キー | `%APPDATA%\Cueaxis\translation-config-safe.json`                            |
| 処理履歴        | `%APPDATA%\Cueaxis\history.json` (最大200件)                                |
| エラーログ      | `%APPDATA%\Cueaxis\logs\errors.log`                                         |
| 音声認識モデル  | `%APPDATA%\Cueaxis\models\speech` (`whisper`, `cohere`, `sync`, `speakers`) |

Windows のユーザー名に日本語などの非 ASCII 文字がある場合、Whisper や話者交代の表示に使う一部のファイルは別の場所に保存されることがあります: `C:\Users\Public\Cueaxis-<SID>\models\speech`

ローカル翻訳モデルは `%APPDATA%\Cueaxis\models\translation` に保存されます。上記は Windows の既定のパスで、ポータブルモードではユーザーデータフォルダーが変わります。

設定の診断情報コピーには API キー、パス、字幕本文を含みません。エラーログの場所を開くボタンは、ポータブルモードを含めた実際の保存先を表示します。ログがまだない場合は空のファイルを作らず、フォルダーのみを開きます。ログを共有する前に、個人情報を含むパスや内容がないか確認してください。

API キーは利用可能な場合に OS のセキュア保存を使います (上記 Linux キーリングの注意事項を参照)。設定ファイルを Git や配布物に含めないでください。処理履歴は任意で(設定で切替)、最大200件まで保持されます。

### プライバシー: 匿名利用統計

**匿名の利用統計を送信**がオンの場合(既定はオフ)、UTC 基準で毎日最初に成功した更新確認で、次の項目をプロジェクトの更新サーバーに送ります。設定画面に表示される一覧と同じです。

- アプリのバージョン、表示言語、インストール ID: この PC で作ったランダムな番号で、名前、アカウント、ハードウェアとは結び付きません
- グラフィックカードの種類(NVIDIA、AMD、Intel、なし)、NVIDIA なら段階で切り捨てたグラフィックメモリ(例: 6GB、8GB)と世代(例: 40 シリーズは Ada、50 シリーズは Blackwell)
- 使用中の音声認識モデル、翻訳方式(ローカル、DeepL、OpenAI、Gemini、Claude、追加、MyMemory、なし)とローカル翻訳モデル
- 前回から: 始めた作業の数、成功した作業の数、短いエラーコードごとの失敗回数、ローカル翻訳モデルの読み込みに失敗したときはどのモデルか
- 最初に使うときの段階: 音声認識モデル、NVIDIA高速化パーツ、ローカル翻訳モデルのダウンロードごとに成功または短い失敗コード
- 音声認識の作業ごと(1日最大20件): 使ったモデル、処理した装置(CUDA、Vulkan、CPU)、話す言語の設定、音声の長さの区分、音声1秒あたりの処理秒数
- 翻訳の作業ごと(1日最大20件): 翻訳方式(ローカル翻訳ならそのモデルと同時に翻訳したグループ数も)、字幕の行数の区分、1行あたりの秒数
- 予想時間が実際と 10%、25%、50% 以内に収まったか、それ以上ずれたかの回数

送らないもの: ファイル名、フォルダーのパス、音声と字幕の内容、API キー、プロンプト、クラウドモデル名、正確なグラフィックカードのモデル、IP アドレスそのもの。サーバーは 1 つのネットワークからの送信回数を制限するときだけアドレスを見て、そのためにキー付きハッシュだけを残し、2日後に削除します。

**設定 → 更新とプライバシー** の **匿名の利用統計を送信** で切り替えます。オフの間は何も記録されず、更新の確認は ID なしで GitHub に直接行われます。

自分で選んだオンライン翻訳エンジン(DeepL、OpenAI、Gemini、Claude、MyMemory、追加したサービス)は、字幕のテキストをユーザーの PC から直接受け取り、そのサービスの規約とプライバシーポリシーに従います。プロジェクトのサーバーは通りません。ローカル翻訳は何も送りません。

### ポータブルデータレイアウト

Windows の既定の保存先は `%APPDATA%\Cueaxis` です。設定、履歴、モデルをアプリと一緒に持ち運ぶには、起動前に `Cueaxis.exe` の隣に `portable-data/` を作成します。環境変数 `WHISPER_PORTABLE_DATA` を設定している場合はそちらが優先されます。アプリのフォルダー内に `portable-data/` があるとアプリ内アップデートは無効になり、アプリのフォルダーを手動で置き換えるときは `portable-data/` を新しいフォルダーへ移す必要があります。

### アンインストールと後片付け

削除前に **設定 → 情報 → アプリのデータの場所** で保存先を確認してください。**`portable-data/` を使っている場合は先にバックアップしてください。アプリのフォルダーを削除すると、中のデータも消えます。** Cueaxis を終了し、展開したフォルダーを削除します。別の場所にあるデータは残ります。すべて消す場合は、別の音声認識モデル用フォルダーも含め、アプリに表示された保存先を確認してください。

## 貢献

投稿前に[貢献者の条件](../CONTRIBUTING.md#contributor-terms)をお読みください。

Pull Request を歓迎します。ブランチ命名、コミット規約、手動テストチェックリスト、
whisper.cpp の手動ビルドは [CONTRIBUTING.md](../CONTRIBUTING.md) を参照してください。
UI 言語または翻訳対象の追加は [翻訳ガイド](./TRANSLATION.md) を参照してください。

[`locales/*.json`](../locales/) の UI 翻訳はメンテナーが管理しています。

## 貢献者

Cueaxis をより良くしてくれるすべての方に感謝します。

<a href="https://github.com/Blue-B"><img src="https://github.com/Blue-B.png?size=80" width="80" alt="Blue-B" title="Blue-B" /></a>
<a href="https://github.com/matbgn"><img src="https://github.com/matbgn.png?size=80" width="80" alt="matbgn" title="matbgn" /></a>
<a href="https://github.com/AtillaTahak" title="AtillaTahak"><img src="https://github.com/AtillaTahak.png?size=80" width="80" alt="AtillaTahak" /></a>
<a href="https://github.com/ThorstenWessel" title="ThorstenWessel"><img src="https://github.com/ThorstenWessel.png?size=80" width="80" alt="ThorstenWessel" /></a>
<a href="https://github.com/gyy147852qq-boop" title="gyy147852qq-boop"><img src="https://github.com/gyy147852qq-boop.png?size=80" width="80" alt="gyy147852qq-boop" /></a>

## 支援

このプロジェクトが時間の節約になったら、支援はバグ修正やモデルの安定化、新しい翻訳オプションの開発に直接役立ちます。

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-GitHub-EA4AAA?style=for-the-badge&logo=github-sponsors&logoColor=white)](https://github.com/sponsors/Blue-B) [![Buy Me A Coffee](https://img.shields.io/badge/Buy_Me_A_Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=000)](https://buymeacoffee.com/beckycode7h) [![PayPal](https://img.shields.io/badge/Donate-PayPal-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/ncp/payment/ZEWFKDX595ESJ)

## 謝辞

- whisper.cpp: Georgi Gerganov [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp)
- Hy-MT3: Tencent [Tencent-Hunyuan/Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3); Hy-MT3 7B Q4/Q6 の量子化: [Xylolabs](https://huggingface.co/Xylolabs/Hy-MT3-7B-GGUF)
- FFmpeg: [ffmpeg.org](https://ffmpeg.org/)
- Cohere Transcribe 2 / Nano: [CrispASR](https://github.com/CrispStrobe/CrispASR), [GGUF 2B](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF), [GGUF Nano](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF)
- Faster-Whisper-XXL: [Purfview/whisper-standalone-win](https://github.com/Purfview/whisper-standalone-win)
- Silero VAD、`deepl-node`、`node-llama-cpp`、`axios` などの npm 依存関係

バンドル/ダウンロードされるコンポーネントの完全な一覧とライセンスは [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) を参照してください。

## ライセンス

Copyright (C) 2024-2026 Blue-B. GNU GPL v3.0 以降で配布しています([LICENSE](../LICENSE))。外部 API とサービス(DeepL, OpenAI, Gemini など)は各自の規約に従います。
