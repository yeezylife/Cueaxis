/**
 * local-translator.js
 * Local GGUF translation engines: Hy-MT3 (many language pairs, cues grouped) and
 * Qwen3-4B-Ja2Zh (Japanese into Chinese only, one cue per prompt).
 * node-llama-cpp runs in a utility process (local-llama-host.js); in the Electron main process the
 * llama calls below are forwarded there and downloads stay here.
 */

'use strict';

const path = require('path');
const fs = require('fs');
const axios = require('axios');
const { assertDownloadDiskSpace } = require('./disk-space');
const { downloadVerifiedFile, sha256File } = require('./verified-downloader');
const cudaPack = require('./cuda-pack');

// 사용자에게 보여줄 진행 로그를 보낼 창. transcription.setMainWindow가 전파한다.
// 문구는 한국어로 보내고 렌더러의 LOG_I18N이 UI 언어로 번역한다.
let uiWindow = null;

function setMainWindow(window) {
  uiWindow = window;
}

function notifyUser(message) {
  if (process.parentPort) return process.parentPort.postMessage({ type: 'notify', message });
  try {
    if (uiWindow && !uiWindow.isDestroyed()) uiWindow.webContents.send('output-update', `${message}\n`);
  } catch (_e) {
    /* 진행 로그는 실패해도 번역을 막지 않는다 */
  }
}

function reportParallelFallback(error, modelId, stage, attemptedWorkers = _sessions.length) {
  const message = isMemoryError(error)
    ? '로컬 번역: 메모리가 부족해 같은 GPU에서 하나씩 번역으로 다시 시도합니다'
    : '로컬 번역: 병렬 실행 준비에 실패해 같은 GPU에서 하나씩 번역으로 다시 시도합니다';
  // The model can already be gone (a CPU fallback that failed on memory disposed it): report what is known.
  const details = `stage=${stage}, model=${modelId}, backend=${_llama?.gpu || 'cpu'}, gpuLayers=${_model?.gpuLayers ?? 'n/a'}, workersBefore=${_sessions.length}, attemptedWorkers=${attemptedWorkers}, retryWorkers=1`;
  require('./error-logger').logError('local:parallel-fallback', `${message} (${details})`, error);
  notifyUser(message);
}

const llamaHost =
  process.type === 'browser'
    ? require('./local-llama-client').createLlamaHostClient({
        onNotify: notifyUser,
        packActive: () => cudaPack.isActive(),
        verifiedFiles: () => [..._validatedModelFiles],
      })
    : null;

// Tencent's card for 30B-A3B recommends top_p 1.0, top_k -1 (off) and repetition_penalty 1.0 instead of the 1.8B/7B values.
const HY_MT3_30B_SAMPLING = { topK: 0, topP: 1, repeatPenalty: false };
// Qwen3-4B-Ja2Zh is fine-tuned on one shape: this system message, the Japanese cue as the whole user
// message, and the Chinese line as the whole answer (the card stops generation at the first newline).
// Its sampling is the card's, temperature included; the Hy-MT3 greedy-first path does not apply.
// The card's Ollama Modelfile sets no top_k, so the author's own runs used Ollama's default 40;
// match that instead of disabling top-k entirely.
const QWEN_JA2ZH_SYSTEM_PROMPT = '将以下日语字幕翻译成中文，文本可能存在识别错误，请根据语境修正后翻译。只输出中文。';
const QWEN_JA2ZH_SAMPLING = {
  temperature: 0.7,
  topK: 40,
  topP: 0.9,
  repeatPenalty: { penalty: 1.25 },
  maxTokens: 128,
};

// 모델 카탈로그 — 새 모델 추가는 여기에만. 순서가 UI 순서다.
const MODELS = {
  'mt3-1.8b': {
    id: 'mt3-1.8b',
    repo: 'tencent/Hy-MT3-1.8B-GGUF',
    revision: '02969629feae5b30a9c084179517a5de188f8862',
    // Q4_K_M by default: Q8_0 stalled on 6 GB cards with about 3 GB already used by the desktop.
    file: 'Hy-MT3-1.8B-Q4_K_M.gguf',
    sizeBytes: 1_348_432_160, // Hugging Face LFS metadata
    sha256: 'bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942',
    displayName: 'Hy-MT3 1.8B Q4',
    requirements: {
      vram: '2GB',
      ram: '4GB',
      diskGB: 1.3,
      speed: '빠름',
    },
  },
  'mt3-1.8b-q8': {
    id: 'mt3-1.8b-q8',
    repo: 'tencent/Hy-MT3-1.8B-GGUF',
    revision: '02969629feae5b30a9c084179517a5de188f8862',
    file: 'Hy-MT3-1.8B-Q8_0.gguf',
    sizeBytes: 1_908_528_448, // Hugging Face LFS metadata
    sha256: '03e246991a57d31fe01ac203331e032eabd327ffd0098e570411b811f6119af8',
    displayName: 'Hy-MT3 1.8B Q8',
    requirements: {
      vram: '4GB',
      ram: '4GB',
      diskGB: 1.9,
      speed: '빠름',
    },
  },
  // A Japanese-to-Chinese subtitle specialist (Qwen3-4B-Instruct-2507 fine-tune), not a general
  // translator: sourceLangs/targetLangs confine it to that pair and every other pair is refused
  // before anything is downloaded or loaded. The Hugging Face repo is gated (its card is marked
  // NSFW), so an anonymous download answers 401: the downloader sends HF_TOKEN when the user has
  // set one after accepting the repo's terms, and otherwise says so instead of failing as "HTTP 401".
  // Placing the GGUF in the models folder by hand works too; size and SHA-256 are checked as usual.
  'qwen3-4b-ja2zh-q4': {
    id: 'qwen3-4b-ja2zh-q4',
    family: 'qwen3-ja2zh',
    sourceLangs: ['ja'],
    targetLangs: ['zh'],
    gated: true,
    repo: 'enet45/qwen3-4b-ja2zh-gguf-v1.1',
    revision: '48a25d6ac650ef1a81937f33afac8ce0c7021573',
    file: 'qwen3-4b-ja2zh-q4_k_m.gguf',
    sizeBytes: 2_497_278_784, // Hugging Face LFS metadata
    sha256: '28c39acdfa2c1846c9ecf1faf9a1d9ef5a76c5674e6439aa1a932f288c6b1004',
    displayName: 'Qwen3-4B-Ja2Zh Q4',
    requirements: {
      vram: '4GB',
      ram: '8GB',
      diskGB: 2.5,
      speed: '보통',
    },
    sampling: QWEN_JA2ZH_SAMPLING,
  },
  'qwen3-4b-ja2zh-q5': {
    id: 'qwen3-4b-ja2zh-q5',
    family: 'qwen3-ja2zh',
    sourceLangs: ['ja'],
    targetLangs: ['zh'],
    gated: true,
    repo: 'enet45/qwen3-4b-ja2zh-gguf-v1.1',
    revision: '48a25d6ac650ef1a81937f33afac8ce0c7021573',
    file: 'qwen3-4b-ja2zh-q5_k_m.gguf',
    sizeBytes: 2_889_511_744, // Hugging Face LFS metadata
    sha256: 'd13883c0e806249779b5b408f09bf2f98cabce36602955f07a69630f8601aa42',
    displayName: 'Qwen3-4B-Ja2Zh Q5',
    requirements: {
      vram: '4GB',
      ram: '8GB',
      diskGB: 2.9,
      speed: '보통',
    },
    sampling: QWEN_JA2ZH_SAMPLING,
  },
  'mt3-7b-q4': {
    id: 'mt3-7b-q4',
    // Tencent's own Q4_K_M is 5.15 GB, too tight for 6 GB cards; this imatrix Q4_K_M of the same weights is 4.6 GB.
    repo: 'Xylolabs/Hy-MT3-7B-GGUF',
    // The repo squashed its history again after 2026-12-07, which removed the earlier pinned revisions (issue #86);
    // the files, sizes and SHA-256 are unchanged. The downloader falls back to `main` if this commit disappears too.
    revision: 'd9df046d7a685680034a1d022b573090bf92d47d',
    file: 'Hy-MT3-7B-Q4_K_M.gguf',
    sizeBytes: 4_624_650_688, // Hugging Face LFS metadata
    sha256: 'c5087b43bfc6691a18e7087fb4bf415426bb3da4895c916a5981d9120f239738',
    displayName: 'Hy-MT3 7B Q4',
    requirements: {
      vram: '6GB',
      ram: '8GB',
      diskGB: 4.7,
      speed: '보통',
    },
  },
  'mt3-7b-q6': {
    id: 'mt3-7b-q6',
    repo: 'Xylolabs/Hy-MT3-7B-GGUF',
    revision: 'd9df046d7a685680034a1d022b573090bf92d47d',
    file: 'Hy-MT3-7B-Q6_K.gguf',
    sizeBytes: 6_164_484_544, // Hugging Face LFS metadata
    sha256: '8c07340598c6967c60acce441b2df53343af7643e09a9078e8bf165dacb35a32',
    displayName: 'Hy-MT3 7B Q6',
    requirements: {
      vram: '8GB',
      ram: '12GB',
      diskGB: 6.2,
      speed: '느림 (고품질)',
    },
  },
  'mt3-7b-q8': {
    id: 'mt3-7b-q8',
    repo: 'tencent/Hy-MT3-7B-GGUF',
    revision: '4447cb3fa166b0a9b7219fe942a7fa979ac46423',
    file: 'Hy-MT3-7B-Q8_0.gguf',
    sizeBytes: 8_725_748_608, // Hugging Face LFS metadata
    sha256: 'f116ef733c802630375183ba5f6c8f92506f2d354ed708f5b2b9efb7cf621849',
    displayName: 'Hy-MT3 7B Q8',
    requirements: {
      vram: '12GB',
      ram: '16GB',
      diskGB: 8.7,
      speed: '느림 (고품질)',
    },
  },
  // 30B-A3B is a mixture of experts (3B active per token) with the hy_v3 architecture; llama.cpp supports it from b9993.
  'mt3-30b-iq2': {
    id: 'mt3-30b-iq2',
    repo: 'tencent/Hy-MT3-30B-A3B-GGUF',
    revision: 'f42e8581c94e4d1b2259d6171fa199a7fae56edd',
    file: 'Hy-MT3-30B-A3B-IQ2.gguf',
    sizeBytes: 13_083_836_064, // Hugging Face LFS metadata
    sha256: 'a45671c85a31bfd42bed1c020e5468ab4f5137451a32fc0654d66ed356a92817',
    displayName: 'Hy-MT3 30B-A3B IQ2',
    requirements: {
      vram: '16GB',
      ram: '16GB',
      diskGB: 13.1,
      speed: '보통',
      moe: true,
    },
    sampling: HY_MT3_30B_SAMPLING,
  },
  'mt3-30b-q4': {
    id: 'mt3-30b-q4',
    repo: 'tencent/Hy-MT3-30B-A3B-GGUF',
    revision: 'f42e8581c94e4d1b2259d6171fa199a7fae56edd',
    file: 'Hy-MT3-30B-A3B-Q4_K_M.gguf',
    sizeBytes: 19_502_694_048, // Hugging Face LFS metadata
    sha256: '6e301af0e6d374ff16953dd61665c53e2993ef0b439e2d5ee28f1b6f6570bfea',
    displayName: 'Hy-MT3 30B-A3B Q4',
    requirements: {
      vram: '24GB',
      ram: '32GB', // also the unified memory a Mac needs
      diskGB: 19.5,
      speed: '보통',
      moe: true,
    },
    sampling: HY_MT3_30B_SAMPLING,
  },
  // Q8_0: practically the original quality; the largest file Tencent publishes as GGUF (the BF16 original is not).
  'mt3-30b-q8': {
    id: 'mt3-30b-q8',
    repo: 'tencent/Hy-MT3-30B-A3B-GGUF',
    revision: 'f42e8581c94e4d1b2259d6171fa199a7fae56edd',
    file: 'Hy-MT3-30B-A3B-Q8_0.gguf',
    sizeBytes: 32_791_821_792, // Hugging Face LFS metadata
    sha256: 'c4254b824fb707f2d253deda4f86d390c3cc9247f0e98ac3ed01f10298c28d25',
    displayName: 'Hy-MT3 30B-A3B Q8',
    requirements: {
      vram: '36GB',
      ram: '48GB', // also the unified memory a Mac needs
      diskGB: 32.8,
      speed: '느림 (최고 품질)',
      moe: true,
    },
    sampling: HY_MT3_30B_SAMPLING,
  },
};
const DEFAULT_MODEL_ID = 'mt3-1.8b';
// Hy-MT2 ids saved by earlier versions move to the matching Hy-MT3 model.
const HY_MT2_MODEL_IDS = { '1.8b': 'mt3-1.8b', '7b-q4': 'mt3-7b-q4', '7b': 'mt3-7b-q6' };
function resolveModelId(modelId) {
  if (Object.hasOwn(MODELS, modelId || '')) return modelId;
  return Object.hasOwn(HY_MT2_MODEL_IDS, modelId || '') ? HY_MT2_MODEL_IDS[modelId] : DEFAULT_MODEL_ID;
}
// Hy-MT2 files earlier versions downloaded; never removed automatically, only from the models page.
const HY_MT2_FILES = ['Hy-MT2-1.8B-Q4_K_M.gguf', 'Hy-MT2-7B-Q4_K_M.gguf', 'HY-MT2-7B-Q6_K.gguf'];
// The engine family a catalogue entry belongs to; Hy-MT3 entries carry no marker.
function modelFamily(modelId) {
  return MODELS[modelId]?.family || 'hy-mt3';
}
function isQwenJa2Zh(modelId) {
  return modelFamily(modelId) === 'qwen3-ja2zh';
}
// Hy-MT3 groups cues under a long instruction and answers up to 1024 tokens: 2048. Qwen3-Ja2Zh
// takes one cue at a time (the card's own Ollama config is num_ctx 256), but a custom system
// prompt may run to ~650 estimated tokens and a long cue's answer cap is 512, so 1024 keeps
// every current limit working while halving its KV cache (~144 KiB/token/sequence: 288 MiB at
// 2048, 144 MiB at 1024, times the parallel sequence count).
function contextSizeForModel(modelId) {
  return isQwenJa2Zh(modelId) ? 1024 : 2048;
}
// A specialist model takes only its own pair. An unknown source ('auto', null) is allowed: the user
// picked a Japanese-to-Chinese model on purpose, and the transcript's language is often unlabelled.
// A known different source, or any target but Chinese, is refused instead of mistranslated.
function modelSupportsPair(modelId, sourceLang, targetLang) {
  const m = MODELS[modelId];
  if (!m) return false;
  if (m.targetLangs && !m.targetLangs.includes(targetLang)) return false;
  if (m.sourceLangs && sourceLang && sourceLang !== 'auto' && !m.sourceLangs.includes(sourceLang)) return false;
  return true;
}
function languagePairError(modelId, sourceLang, targetLang) {
  return new Error(
    `LOCAL_MODEL_LANGUAGE_PAIR: ${MODELS[modelId]?.displayName || modelId} ja->zh only, ` +
      `not ${sourceLang || 'auto'}->${targetLang || '?'}`
  );
}

// Sampling from the Hy-MT3 model card; 30B-A3B and Qwen3-Ja2Zh override it with their own cards' values.
const SAMPLING = {
  topK: 20,
  topP: 0.6,
  repeatPenalty: { penalty: 1.05 },
  maxTokens: 1024, // App-side safety cap (not a Tencent recommendation)
};
function samplingForLoadedModel() {
  return { ...SAMPLING, ...MODELS[_currentModelId]?.sampling };
}
const LOCAL_OPERATION_TIMEOUT_MS = 3 * 60 * 1000;
// 7B Q6(6.16GB) 모델 로드는 느린 디스크/첫 실행에서 수 분이 걸릴 수 있어
// 추론(3분)과 분리된 별도 타임아웃을 둔다.
const LOCAL_LOAD_TIMEOUT_MS = 15 * 60 * 1000;
// 한 줄이 두 번 연속 시간 초과면 원문을 남기고 넘어가지만, 이만큼 연달아 그러면 GPU가 멈춘 것으로 보고 중단한다.
const LOCAL_TIMEOUT_STREAK_LIMIT = 3;

function getModelUrl(modelId) {
  const m = MODELS[modelId];
  return `https://huggingface.co/${m.repo}/resolve/${m.revision}/${m.file}`;
}

// Language name map for prompt — Hy-MT officially supports 33+ languages.
// Use FULL language names in the prompt (per the Tencent Hy-MT model card).
// 'zh-Hant' and 'yue' are not currently exposed by the renderer, but the
// service keeps them because direct internal callers may request them.
const LANG_NAMES = {
  ko: 'Korean',
  en: 'English',
  ja: 'Japanese',
  zh: 'Chinese',
  'zh-Hant': 'Traditional Chinese',
  yue: 'Cantonese',
  fr: 'French',
  de: 'German',
  es: 'Spanish',
  it: 'Italian',
  pt: 'Portuguese',
  ru: 'Russian',
  hu: 'Hungarian',
  ar: 'Arabic',
  pl: 'Polish',
  nl: 'Dutch',
  tr: 'Turkish',
  vi: 'Vietnamese',
  th: 'Thai',
  id: 'Indonesian',
  ms: 'Malay',
  tl: 'Filipino',
  hi: 'Hindi',
  bn: 'Bengali',
  uk: 'Ukrainian',
  he: 'Hebrew',
  ta: 'Tamil',
  te: 'Telugu',
  cs: 'Czech',
  km: 'Khmer',
  my: 'Burmese',
  fa: 'Persian',
  gu: 'Gujarati',
  ur: 'Urdu',
  mr: 'Marathi',
  bo: 'Tibetan',
  kk: 'Kazakh',
  mn: 'Mongolian',
  ug: 'Uyghur',
};

// Only supported targets with an explicit prompt language name may reach the local engine.
// A specialist model narrows that to its own targets (Qwen3-Ja2Zh: Chinese only, not zh-Hant/yue,
// which it was not trained to write).
function isSupportedTargetLang(targetLang, modelId = null) {
  if (typeof targetLang !== 'string' || !Object.hasOwn(LANG_NAMES, targetLang)) return false;
  const targets = modelId ? MODELS[modelId]?.targetLangs : null;
  return !targets || targets.includes(targetLang);
}

// 공식 ZH<=>XX 프롬프트용 중국어 표기 (Hy-MT model card)
const ZH_TARGET_NAMES = { zh: '中文', 'zh-Hant': '繁體中文', yue: '粤语' };

// Optional style instruction (Hy-MT model card "Style" template). Off for every target: without it the output read more naturally.
// WST_LOCAL_STYLE=all (every target) or =off (none) overrides STYLE_TARGETS; read once.
const STYLE_TARGETS = new Set([]);
const STYLE_OVERRIDE = process.env.WST_LOCAL_STYLE;
function usesStyleInstruction(targetLang) {
  return STYLE_OVERRIDE === 'all' || (STYLE_OVERRIDE !== 'off' && STYLE_TARGETS.has(targetLang));
}
function styleInstruction(targetLang) {
  return `natural spoken ${LANG_NAMES[targetLang] || targetLang} as in drama subtitles, not literal, keeping the same politeness level as the source`;
}

// The prompts the Models page lets the user edit, one per family. Hy-MT3's is a template:
// {{targetLang}} becomes the target language name and {{text}} the cue (exactly once). While it is
// unmodified the built-in templates below run instead (a Chinese one for Chinese targets), so the
// default shown in the editor is the non-Chinese template and saving it unchanged stores nothing.
// Qwen3-Ja2Zh's is its system message verbatim; the Japanese cue follows as the user message, so it
// takes no placeholder. A stored custom prompt is '' when the default runs.
const DEFAULT_LOCAL_PROMPTS = {
  hyMt3: 'Translate the following segment into {{targetLang}}, without additional explanation.\n\n{{text}}',
  qwenJa2Zh: QWEN_JA2ZH_SYSTEM_PROMPT,
};
const LOCAL_PROMPT_MAX_LENGTH = 1000;
// The character cap alone would let a 1000-character Chinese prompt through, and that alone is
// ~1150 estimated tokens: every cue would then fail the 900-token input budget in checkedPrompt
// and the file would die as untranslated. The token cap (the same estimate checkedPrompt uses)
// keeps the prompt plus a normal cue, or a group of them, inside that budget: about 520 Chinese
// characters, while 1000 English characters (~250) stay well under it.
const LOCAL_PROMPT_MAX_TOKENS = 650;
// The custom prompts of the batch holding the translate lock (set in translateLocalBatch, never
// before the lock: a queued batch must not change the prompts of the one still running).
let _customPrompts = { hyMt3: '', qwenJa2Zh: '' };

function validateLocalPrompt(family, value) {
  if (!Object.hasOwn(DEFAULT_LOCAL_PROMPTS, family)) return { ok: false, error: 'unknown-family' };
  const text = typeof value === 'string' ? value.trim() : '';
  if (!text) return { ok: false, error: 'empty' };
  if (text.length > LOCAL_PROMPT_MAX_LENGTH || approxPromptTokens(text) > LOCAL_PROMPT_MAX_TOKENS)
    return { ok: false, error: 'too-long' };
  if (family === 'hyMt3' && text.split('{{text}}').length !== 2) return { ok: false, error: 'missing-text' };
  // Saving the default itself stores nothing, so the built-in templates keep running.
  return { ok: true, value: text === DEFAULT_LOCAL_PROMPTS[family] ? '' : text };
}
// A stored prompt that no longer validates (hand-edited config, a future rule) falls back to the default.
function sanitizeLocalPrompt(family, value) {
  const result = validateLocalPrompt(family, value);
  return result.ok ? result.value : '';
}
function setCustomPrompts(prompts) {
  _customPrompts = {
    hyMt3: sanitizeLocalPrompt('hyMt3', prompts?.hyMt3),
    qwenJa2Zh: sanitizeLocalPrompt('qwenJa2Zh', prompts?.qwenJa2Zh),
  };
}
function effectiveQwenSystemPrompt() {
  return _customPrompts.qwenJa2Zh || QWEN_JA2ZH_SYSTEM_PROMPT;
}
// One pass over the template only: a cue that itself contains {{text}} is inserted as-is.
function renderLocalPrompt(template, targetLang, text) {
  return template.replace(/\{\{(targetLang|text)\}\}/g, (_match, key) =>
    key === 'text' ? text : LANG_NAMES[targetLang] || targetLang
  );
}

// Hy-MT 공식 프롬프트 템플릿(model card 그대로).
// 타깃이 중국어 계열이면 중국어 템플릿, 그 외엔 영어 템플릿.
function buildTranslationPrompt(text, targetLang) {
  if (_customPrompts.hyMt3) return renderLocalPrompt(_customPrompts.hyMt3, targetLang, text);
  const zhName = ZH_TARGET_NAMES[targetLang];
  const style = usesStyleInstruction(targetLang) ? styleInstruction(targetLang) : null;
  if (zhName) {
    if (style) return `请将以下文本翻译为${zhName}。\n注意翻译的风格要严格符合【${style}】\n\n${text}`;
    return `把下面的文本翻译成${zhName}，不要额外解释。\n\n${text}`;
  }
  const targetName = LANG_NAMES[targetLang] || targetLang;
  if (style) {
    return `Please translate the following text into ${targetName}. Note that the translation style must strictly conform to [${style}]:\n\n${text}`;
  }
  return `Translate the following segment into ${targetName}, without additional explanation.\n\n${text}`;
}

// The user message for one cue, per family. Qwen3-Ja2Zh was fine-tuned with the instruction as the
// system message (set on the session, see prepareLocal) and the bare Japanese cue as the user
// message, so no instruction is wrapped around the cue here.
function buildPromptForModel(text, targetLang, modelId) {
  // A two-line cue goes in as one line: the answer stops at its first newline, so a line break in
  // the cue must not invite one in the middle of the translation.
  return isQwenJa2Zh(modelId) ? text.replace(/\s*\n\s*/g, ' ') : buildTranslationPrompt(text, targetLang);
}

// Qwen3-Ja2Zh answers with one Chinese line; generation stops at the first newline
// (customStopTriggers) and, as the model card's own example does with split('\n')[0], only the
// first line is kept if one slips through. A think block is not part of the answer either.
function cleanQwenOutput(response) {
  // Closed think blocks go; an unclosed one (cut off mid-thought) takes the rest with it, so its
  // first line is never mistaken for the translation.
  const withoutThink = String(response || '')
    .replace(/<think>[\s\S]*?<\/think>/g, '')
    .replace(/<think>[\s\S]*$/, '');
  for (const line of withoutThink.split('\n')) {
    if (line.trim()) return line.trim();
  }
  return '';
}

// Neighbouring cues translated together read as one utterance and are mistranslated less. Model card "Delimiters" template.
const CUE_GROUP_SIZE = 4;
// Grouping made Thai output worse, so Thai is translated one cue at a time.
const SINGLE_CUE_TARGETS = new Set(['th']);
function buildGroupPrompt(cues, targetLang) {
  const joined = cues.join(' | ');
  if (_customPrompts.hyMt3) {
    // The delimiter rule is the app's, not the user's template's: it goes in just before the cue
    // block, in the same language the built-in group template would use for this target.
    const delimiter = ZH_TARGET_NAMES[targetLang]
      ? '你必须在译文中保留等量的分隔符，绝对不可遗漏、转义或翻译该符号，并注意分隔符的位置。'
      : 'You must retain the exact same number of delimiters in the translation. Strictly do not omit, escape, ' +
        'or translate these symbols, and pay close attention to their placement.';
    // Just before the cue block when {{text}} starts a line (the default template's shape); an
    // inline template (Translate: "{{text}}") would swallow the rule into its sentence, so the
    // rule goes in as its own paragraph ahead of the template instead.
    const template = /(^|\n)[ \t]*\{\{text\}\}/.test(_customPrompts.hyMt3)
      ? _customPrompts.hyMt3.replace('{{text}}', () => `${delimiter}\n\n{{text}}`)
      : `${delimiter}\n\n${_customPrompts.hyMt3}`;
    return renderLocalPrompt(template, targetLang, joined);
  }
  const zhName = ZH_TARGET_NAMES[targetLang];
  const style = usesStyleInstruction(targetLang) ? styleInstruction(targetLang) : null;
  if (zhName) {
    const styleLine = style ? `注意翻译的风格要严格符合【${style}】。\n` : '';
    return `请将以下文本准确翻译为${zhName}。\n${styleLine}你必须在译文中保留等量的分隔符，绝对不可遗漏、转义或翻译该符号，并注意分隔符的位置。\n\n${joined}`;
  }
  const styleLine = style ? ` Note that the translation style must strictly conform to [${style}].` : '';
  return (
    `Please accurately translate the following text into ${LANG_NAMES[targetLang] || targetLang}.${styleLine}\n` +
    `You must retain the exact same number of delimiters in the translation. Strictly do not omit, escape, ` +
    `or translate these symbols, and pay close attention to their placement.\n\n${joined}`
  );
}

// 7B also groups: one cue per prompt with neighbours as background was slower and no better.

// Output that kept source script or swelled past its cue belongs to other cues.
// The cue is single-line, so a line break means the instruction or other lines leaked in (seen on en→ko).
function isMisplacedOutput(output, source, targetLang) {
  return (
    looksUntranslated(output, source, targetLang) || output.length > source.length * 3 + 15 || output.includes('\n')
  );
}

// A cue output past 3x its source + 15 chars is rejected above, so twice that in tokens (room for multi-token
// characters) never cuts an accepted answer but ends a repetition loop long before the 3-minute timeout on a slow GPU.
function maxTokensFor(sources) {
  return Math.min(
    SAMPLING.maxTokens,
    sources.reduce((sum, source) => sum + 2 * (source.length * 3 + 15), 0)
  );
}

// The Qwen card's 128-token cap covers a subtitle cue; a cue far longer than that would be cut off
// mid-sentence, so only those get the source-sized cap above (bounded, so a repetition loop still
// ends). Normal cues stop at the newline/EOS long before either cap.
function maxTokensForModel(sources, modelId) {
  if (!isQwenJa2Zh(modelId)) return maxTokensFor(sources);
  const [source] = sources;
  return source.length <= 64 ? QWEN_JA2ZH_SAMPLING.maxTokens : Math.min(512, maxTokensFor(sources));
}

// The group prompt's distinctive word ("delimiters" / "分隔符") and its ko/ja renderings. A part about delimiters
// whose cue isn't is the instruction translated back into the output.
const DELIMITER_WORD = /delimiter|分隔符|区切り?記号|구분\s*기호|구분자/i;
const DELIMITER_SOURCE = /delimiter|separator|分隔|区切|記号|구분/i;
// Same for the style instruction's distinctive words ("drama subtitles", "politeness level") and their ko/ja/zh renderings.
const STYLE_WORD =
  /drama subtitles|politeness level|드라마\s*자막|존댓말\s*수준|높임\s*수준|ドラマ(?:の)?字幕|丁寧(?:さ|語)のレベル|电视剧字幕|剧集字幕|礼貌(?:程度|级别)/i;

// 7B ja→ko가 묶음 안의 'はい'를 조사 '은'만으로 낸 적이 있다. 조사만 남은 줄은 번역이 아니다('에?'는 감탄사라 넣지 않는다).
const LONE_KO_PARTICLE = /^[은는을를의][.!?…]*$/;

function isSuspectPart(part, source, targetLang) {
  if (isMisplacedOutput(part, source, targetLang) || isTransliteration(part, source, targetLang)) return true;
  if (targetLang === 'ko' && LONE_KO_PARTICLE.test(part)) return true;
  if (DELIMITER_WORD.test(part) && !DELIMITER_SOURCE.test(source)) return true;
  if (usesStyleInstruction(targetLang) && STYLE_WORD.test(part) && !STYLE_WORD.test(source)) return true;
  const residue = residuePattern(targetLang);
  return Boolean(residue && part.match(residue));
}

// Inside a group the Korean ending can drift off the cue's own register (one cue per
// prompt: 0): a memo-style noun ending ('-女性経験がない' → '-여성 경험이 없음', '全然できそう' → '…할 수 없을 것 같음') or 반말
// for a です/ます line ('あ、僕は大丈夫です' → '아, 나는 괜찮아'). Closing quotes and punctuation are not part of the ending.
const withoutClosingMarks = (text) => text.replace(/[\s\p{P}\p{S}]+$/u, '');
// 받침 ㅆ·ㅄ·ㄶ·ㅀ·ㅌ·ㅍ·ㅎ + 음 is always a predicate (없음, 있음, 했음, 않음, 같음, 싶음, 좋음); 웃음·죽음·믿음·얼음·마음·처음 are nouns.
// shortcut: '필요함'·'학생임' are left alone, their spelling is that of the nouns '솔직함'·'책임'; only '…됨' and the verb '함' count.
const NOUN_FORM_FINALS = new Set([6, 15, 18, 20, 25, 26, 27]);
function endsInKoreanNounForm(text) {
  const body = withoutClosingMarks(text);
  if (/[\uac00-\ud7a3]음$/.test(body)) return NOUN_FORM_FINALS.has((body.charCodeAt(body.length - 2) - 0xac00) % 28);
  return /됨$|\S\s+함$/.test(body);
}
// 'ですが'·'ますけど' run on into the next cue, where Korean '…인데' is not 반말, so only sentence-final forms count.
const JA_POLITE_ENDING = /(?:です|ます|ません|でした|ました|でしょう|ましょう|ください)(?:よね|[よねかわ])?$/;
// '네'·'예' alone is the polite yes, '…합시다' a polite proposal.
const KO_POLITE_ENDING = /(?:요|죠|니다|니까|시오|시다)$|(?:^|\s)[네예]$/;
const KO_PLAIN_ENDING = /(?:[다야어아지라네군냐니자해래걸데게까나줘봐돼]|거든)$/;
function isRegisterSlip(part, source, targetLang) {
  if (targetLang !== 'ko') return false;
  if (endsInKoreanNounForm(part)) return true;
  const body = withoutClosingMarks(part);
  return (
    JA_POLITE_ENDING.test(withoutClosingMarks(source)) && KO_PLAIN_ENDING.test(body) && !KO_POLITE_ENDING.test(body)
  );
}

// A delimiter moved with the count intact (en→ko 7B: a clause crossed into the previous cue) leaves a part far
// from its cue's share of the group. Past outputs: 0 of 165 per-cue groups flagged, the known swap caught.
function hasLengthDrift(parts, sources) {
  const size = (text) => text.replace(/[\p{P}\p{S}\s]/gu, '').length;
  const sourceTotal = sources.reduce((sum, source) => sum + size(source), 0);
  if (!sourceTotal) return false;
  const ratio = parts.reduce((sum, part) => sum + size(part), 0) / sourceTotal;
  return parts.some((part, i) => {
    const expected = size(sources[i]) * ratio;
    return Math.abs(size(part) - expected) > Math.max(10, expected / 2);
  });
}

// Kana/han (and hangul for non-Korean targets) left in a translation, e.g. "관西 방언". None for CJK targets.
function residuePattern(targetLang) {
  if (['ja', 'zh', 'zh-Hant', 'yue'].includes(targetLang)) return null;
  return targetLang === 'ko' ? /[\u3040-\u30ff\u3400-\u9fff]+/g : /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+/g;
}

// Hangul folded for sound comparison: no final consonant, ㅋ/ㄱ·ㅌ/ㄷ·ㅊ/ㅈ·ㅍ/ㅂ and tense consonants alike, ㅐ/ㅔ/ㅖ and
// ㅡ/ㅜ alike, a repeated syllable once ('아아아…' is one sound). Each syllable is two tokens: initial, medial.
const FOLD_INITIAL = [0, 0, 2, 3, 3, 5, 6, 7, 7, 9, 9, 11, 12, 12, 12, 0, 3, 7, 18];
const FOLD_MEDIAL = [0, 5, 2, 5, 4, 5, 6, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 13, 19, 20];
function foldHangul(text) {
  return [...text.replace(/[^\uac00-\ud7a3]/g, '')]
    .map((c) => c.charCodeAt(0) - 0xac00)
    .map((s) => FOLD_INITIAL[Math.floor(s / 588)] * 21 + FOLD_MEDIAL[Math.floor(s / 28) % 21])
    .filter((s, i, all) => s !== all[i - 1])
    .flatMap((s) => [Math.floor(s / 21), 100 + (s % 21)]);
}

function commonSubsequenceLength(a, b) {
  let prev = new Array(b.length + 1).fill(0);
  for (const x of a) {
    const row = [0];
    for (let j = 0; j < b.length; j++) row.push(x === b[j] ? prev[j] + 1 : Math.max(prev[j + 1], row[j]));
    prev = row;
  }
  return prev[b.length];
}

// Hangul that only spells the source's kana is not a translation ('どうっていう' → '도우테이우'). Katakana (loanwords, names) and chunks under 3 syllables
// (あ, いや, ちょ: Korean writes these by sound too) are left out of the reading; sound-like cues are meant as Hangul.
// The 0.75 threshold sits above real translations that happen to share sounds with the source.
function isTransliteration(output, source, targetLang) {
  if (targetLang !== 'ko' || isKanaSound(source)) return false;
  const chunks = source
    .replace(/[\u30a1-\u30fa]+/g, ' ')
    .split(/[\s\p{P}]+/u)
    .map((chunk) => foldHangul(kanaToHangul(chunk)));
  const reading = chunks.filter((chunk) => chunk.length >= 6).flat();
  const spoken = foldHangul(output);
  if (reading.length < 8 || !spoken.length) return false;
  return (2 * commonSubsequenceLength(reading, spoken)) / (reading.length + spoken.length) >= 0.75;
}

function normalizeComparableText(text) {
  return String(text || '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[\p{P}\p{S}\s]+/gu, '');
}

// 고유명사/라벨+숫자 패턴만 있는 원문은 번역 대상으로 보지 않는다.
// ('Episode 7', 'John Smith Tokyo', 'Chapter 2' 등은 번역 후에도 동일하게
// 남는 게 정상이라 echo로 오탐하면 매번 클라우드 폴백이 발생한다.)
function hasProperNounOnlyPattern(srcRaw) {
  const t = String(srcRaw || '').trim();
  if (!t) return false;
  // 라벨 + 숫자: "Episode 7", "Chapter 3", "Part 2", "Season 1: ..."
  if (/^(episode|chapter|part|act|scene|season|vol\.?|no\.?|number|title|track)\b[\s\d:.-]*$/i.test(t)) return true;
  // 대문자 시작 단어만 연속으로 나열된 고유명사: "John Smith Tokyo", "New York"
  const words = t.split(/[\s,-]+/).filter(Boolean);
  return words.length >= 2 && words.every((w) => /^[A-Z][a-zA-Z'’-]*$/.test(w));
}

function isEffectivelySameText(output, source, minLength = 3) {
  const src = normalizeComparableText(source);
  const out = normalizeComparableText(output);
  if (src.length < minLength) return false;
  // 숫자/기호만 있는 원문(예: "123", "!!!")은 번역 대상이 아니므로 echo로 보지 않는다.
  if (!/[\p{L}]/u.test(src)) return false;
  // 고유명사/라벨+숫자만 있는 원문은 번역 후에도 그대로인 게 정상이다.
  if (hasProperNounOnlyPattern(source)) return false;
  if (out === src) return true;

  // "Original: <source>"처럼 짧은 라벨만 붙인 echo도 번역으로 인정하지 않는다.
  const extraLength = out.length - src.length;
  return extraLength > 0 && extraLength <= Math.max(16, Math.ceil(src.length * 0.35)) && out.includes(src);
}

// 번역 실패(echo) 감지: 공백/문장부호만 달라진 원문 반환은 모든 언어에서 잡고,
// CJK 원문→비 CJK 타깃은 문자 비율로 한 번 더 판정한다.
function looksUntranslated(output, source, targetLang) {
  const out = (output || '').trim();
  if (!out) return true;
  const src = (source || '').trim();
  if (isEffectivelySameText(out, src)) return true;
  const srcCjk = (src.match(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g) || []).length;
  if (srcCjk < 2) return false;
  if (targetLang === 'ja' || targetLang === 'zh' || targetLang === 'zh-Hant' || targetLang === 'yue') {
    return false; // CJK 타깃은 문자 기반 판정 불가
  }
  const compact = out.replace(/\s/g, '');
  if (!compact) return true;
  const kanaHan = (out.match(/[\u3040-\u30ff\u3400-\u9fff]/g) || []).length;
  const hangul = (out.match(/[\uac00-\ud7af]/g) || []).length;
  if (targetLang === 'ko') return kanaHan / compact.length > 0.5;
  return (kanaHan + hangul) / compact.length > 0.5;
}

let _llama = null;
let _model = null;
// One context; each worker is a chat session on its own sequence, and node-llama-cpp batches their prompts together.
let _context = null;
let _sessions = [];
let _sessionSystemPrompt = null; // the system prompt the open sessions were created with (Qwen only, else null)
let _warnedExactInputCount = false; // one log line if exact input counting ever falls back to the estimate
let _parallelWarm = false; // whether the loaded model has run its parallel kernels once
// Sequence counts tried for parallel translation, largest first. RTX 2060, 1.8B, 449 cues: 1: 91-96 s, 4: 78-82 s,
// 8: 68 s, 12-16: 59-68 s for 1.4-2.3x the memory of 8, 24: as 16. Two sequences were no faster than one.
// Newer cards gain more from 16 (published llama.cpp numbers for an RTX 5090: 608 tokens/s with 8, 937 with 16), so 16
// is used where PARALLEL_SPARE_MEMORY stays free on top. The usage numbers carry the count (usage-stats.js) to tune this.
const PARALLEL_SEQUENCES = [16, 8, 4, 2]; // 2 is the capped/tight-memory step (Qwen limit below, small free VRAM)
// Qwen3-Ja2Zh runs one cue per prompt on a 4B model, so batched sequences pin the GPU at its power
// limit for the whole file where Hy-MT3's grouped 1.8B prompts do not. Its parallel count is capped
// (Settings > Translation, default 4) to trade some speed for a cooler, quieter card.
const QWEN_MAX_SEQUENCES_ALLOWED = [1, 2, 4, 8, 16];
const QWEN_MAX_SEQUENCES_DEFAULT = 4;
function sanitizeQwenMaxSequences(value) {
  const count = Number(value);
  return QWEN_MAX_SEQUENCES_ALLOWED.includes(count) ? count : QWEN_MAX_SEQUENCES_DEFAULT;
}
const PARALLEL_USUAL = 8; // fewer than this is shown as reduced
const PARALLEL_SPARE_MEMORY = 4 * 1024 ** 3;
// Shorter jobs finish in seconds one at a time, and a new driver may first need minutes to compile the parallel kernels.
const PARALLEL_MIN_PROMPTS = 16;
const LOCAL_MEMORY_RESERVE = 512 * 1024 ** 2;
const _parallelUnavailableModels = new Set();
let _currentGpuMode = null; // 'auto' | 'vulkan' | 'cpu'
let _currentModelId = null; // a MODELS key
let _loadedWithPack = null; // whether the CUDA pack was active when the loaded model was created
// GPU 시도가 실패한 모델을 기억해 같은 실패를 줄마다 반복하지 않는다.
// 자막은 줄 단위로 번역되고, 모델 로드는 모델당 수십 초가 걸린다.
// Keyed by GPU mode and model ('vulkan|<model>', 'auto|<model>'): a Vulkan failure does not keep the automatic choice
// (CUDA) on the CPU, nor the other way round.
const _gpuUnusableModels = new Set();
const gpuUnusableKey = (mode, modelId) => `${mode}|${modelId}`;
let _downloadPromises = {}; // modelId → Promise
let _loadPromise = null;
let _translateMutex = Promise.resolve();
const _activeAbortControllers = new Set();
const _validatedModelFiles = new Map();
let _onDownloadProgress = null;
// in-flight 다운로드의 진행률 구독자 (동일 모델에 두 번째 호출자가 붙어도
// 체인을 무한 누적하지 않고 Set으로 관리해 완료 시 정리한다 — MED 8).
const _downloadSubscribers = new Map(); // modelId → Set<fn>

async function withTimeout(run, timeoutMs = LOCAL_OPERATION_TIMEOUT_MS, parentSignal = null) {
  const controller = new AbortController();
  const abortFromParent = () => controller.abort(parentSignal.reason);
  if (parentSignal?.aborted) abortFromParent();
  else parentSignal?.addEventListener('abort', abortFromParent, { once: true });
  const timer = setTimeout(() => {
    controller.abort(new Error(`LOCAL_TIMEOUT: local model operation exceeded ${timeoutMs}ms`));
  }, timeoutMs);

  try {
    if (controller.signal.aborted) throw controller.signal.reason;
    return await run(controller.signal);
  } catch (error) {
    if (controller.signal.aborted) throw controller.signal.reason;
    throw error;
  } finally {
    clearTimeout(timer);
    parentSignal?.removeEventListener('abort', abortFromParent);
  }
}

function abortTranslation() {
  llamaHost?.abortTranslation();
  // 여러 호출이 큐에 쌓여 있어도 각자 컨트롤러를 갖고 있으므로 전부 중단한다.
  for (const controller of _activeAbortControllers) {
    if (!controller.signal.aborted) {
      controller.abort(new Error('ABORTED: Translation stopped by user'));
    }
  }
}

async function acquireTranslateLock(signal = null) {
  return await new Promise((resolve, reject) => {
    const prev = _translateMutex;
    let aborted = false;

    const onAbort = () => {
      if (aborted) return;
      aborted = true;
      reject(signal?.reason || new Error('ABORTED: Translation stopped by user'));
    };

    // 대기 중 abort가 오면 즉시 reject할 수 있도록 리스너를 락 획득 전에 등록한다.
    // (이전엔 prev.then 안에서 등록해 락 대기 중에는 abort가 통하지 않았다)
    if (signal) {
      if (signal.aborted) {
        aborted = true;
        reject(signal.reason || new Error('ABORTED: Translation stopped by user'));
      } else {
        signal.addEventListener('abort', onAbort, { once: true });
      }
    }

    // 체인: prev가 resolve되면(=이전 보유자가 release) 이번 대기자가 락을 받는다.
    // 이미 abort로 거절된 대기자는 락을 받는 순간 즉시 release해
    // 뒤따르는 대기자들의 체인을 끊지 않는다.
    _translateMutex = new Promise((release) => {
      prev.then(() => {
        if (aborted) {
          release();
          return;
        }
        signal?.removeEventListener('abort', onAbort);
        resolve(release);
      });
    });
  });
}

// The utility process has no app object; main passes its userData folder (local-llama-client.js).
function getUserDataDir() {
  return process.type === 'utility' ? process.env.WST_USER_DATA : require('electron').app.getPath('userData');
}

function getModelsDir() {
  return require('./data-folder').modelDir(getUserDataDir(), 'translation');
}

// Model files that passed the hash check, remembered across restarts as size:time:pinned hash, so a model of many
// gigabytes is read through once and not before the first translation of every session.
const verifiedStorePath = () => path.join(getUserDataDir(), 'verified-translation-models.json');
function readVerifiedStore() {
  try {
    return JSON.parse(fs.readFileSync(verifiedStorePath(), 'utf8'));
  } catch (_error) {
    return {};
  }
}
function rememberVerified(modelPath, sha256) {
  const stat = fs.statSync(modelPath);
  _validatedModelFiles.set(modelPath, `${stat.size}:${stat.mtimeMs}`);
  try {
    const store = { ...readVerifiedStore(), [modelPath]: `${stat.size}:${stat.mtimeMs}:${sha256}` };
    fs.writeFileSync(verifiedStorePath(), JSON.stringify(store));
  } catch (error) {
    console.warn(`[Local] could not save the verified model list: ${error.message}`);
  }
}

function getModelPath(modelId = DEFAULT_MODEL_ID) {
  const m = MODELS[modelId];
  if (!m) throw new Error(`Unknown model id: ${modelId}`);
  return path.join(getModelsDir(), m.file);
}

function isModelInstalled(modelId = DEFAULT_MODEL_ID) {
  const m = MODELS[modelId];
  if (!m) return false;
  try {
    const stat = fs.statSync(getModelPath(modelId));
    return stat.isFile() && stat.size === m.sizeBytes;
  } catch {
    return false;
  }
}

// Legacy model cleanup: remove obsolete *.gguf the app downloaded previously
// (e.g. HY-MT1.5 files orphaned after the Hy-MT2 upgrade). Only touches our own
// model files (hy-mt*/hunyuan*) that are NOT in the current catalog. Runs once.
let _legacyCleanupDone = false;
function cleanupLegacyModels() {
  const keep = new Set([...Object.values(MODELS).map((m) => m.file), ...HY_MT2_FILES]);
  const removed = [];
  let dir;
  let files;
  try {
    dir = getModelsDir();
    files = fs.readdirSync(dir);
  } catch {
    return removed;
  }
  for (const f of files) {
    if (!f.endsWith('.gguf')) continue; // skip .tmp partials & non-models
    if (keep.has(f)) continue; // keep current catalog models
    if (!/^(hy-mt|hunyuan)/i.test(f)) continue; // only our own model files
    try {
      fs.unlinkSync(path.join(dir, f));
      removed.push(f);
    } catch {
      /* ignore */
    }
  }
  if (removed.length)
    console.log('[Local] \ub808\uac70\uc2dc \ubaa8\ub378 \ud30c\uc77c \uc815\ub9ac:', removed.join(', '));
  return removed;
}
function _maybeCleanupLegacy() {
  if (_legacyCleanupDone) return;
  _legacyCleanupDone = true;
  try {
    cleanupLegacyModels();
  } catch {
    /* ignore */
  }
}

function findHyMt2Files() {
  const files = [];
  for (const name of HY_MT2_FILES) {
    const filePath = path.join(getModelsDir(), name);
    try {
      files.push({ path: filePath, sizeBytes: fs.statSync(filePath).size });
    } catch {
      /* not on disk */
    }
  }
  return files;
}

function deleteHyMt2Files() {
  for (const file of findHyMt2Files()) fs.unlinkSync(file.path);
}

function listModels() {
  _maybeCleanupLegacy();
  return Object.values(MODELS).map((m) => ({
    id: m.id,
    displayName: m.displayName,
    family: modelFamily(m.id),
    sourceLangs: m.sourceLangs || null,
    targetLangs: m.targetLangs || null,
    gated: Boolean(m.gated),
    sizeBytes: m.sizeBytes,
    sizeMB: Math.round(m.sizeBytes / 1024 / 1024),
    requirements: m.requirements,
    installed: isModelInstalled(m.id),
  }));
}

// Below the recommendation a model still runs, but partly or wholly on the CPU (much slower) or not at all.
// Cards and RAM report a little under their nominal size (an 8 GB card shows 8188 MiB), hence the 10% margin.
// With unified memory (Apple Silicon) the larger of the two recommendations must fit in RAM. A mixture-of-experts
// model (30B-A3B, 3B active per token) runs acceptably with part of it in RAM, so its VRAM shortfall only counts
// when RAM cannot hold that part on top of its own recommendation. Unknown VRAM (null) never warns.
function judgeHardwareFit(requirements, { vramGB, ramGB, unifiedMemory = false }) {
  const needVramGB = parseFloat(requirements.vram);
  const needRamGB = unifiedMemory ? Math.max(needVramGB, parseFloat(requirements.ram)) : parseFloat(requirements.ram);
  const vramShortGB = unifiedMemory || vramGB == null ? 0 : Math.max(0, needVramGB - vramGB);
  const ramForOffloadGB = requirements.moe ? needRamGB + vramShortGB : needRamGB;
  return {
    needVramGB,
    needRamGB,
    vramGB,
    ramGB,
    lowVram: vramShortGB > needVramGB * 0.1 && (!requirements.moe || ramGB < ramForOffloadGB * 0.9),
    lowRam: ramGB < needRamGB * 0.9,
  };
}

// Vulkan on Windows adds the shared system memory to total and reports it as unifiedSize (RTX 2060: total 41.4 GB,
// unified 35.0 GB), so the card's own memory is the difference. Almost none of its own means unified memory
// (Apple Silicon, integrated GPUs), where the model has to fit in RAM.
function gpuMemoryFromVramState({ total, unifiedSize }) {
  if (!(total > 0)) return null;
  const dedicatedGB = (total - unifiedSize) / 1024 ** 3;
  return dedicatedGB < 1 ? { vramGB: null, unifiedMemory: true } : { vramGB: dedicatedGB, unifiedMemory: false };
}

// This PC's graphics memory as node-llama-cpp sees it (CUDA, Vulkan or Metal), or null when it cannot tell.
async function readGpuMemory() {
  if (llamaHost) return llamaHost.call('readGpuMemory').catch(() => null);
  let llama = _llama;
  try {
    if (!llama) {
      prepareBundledCudaRuntime();
      const { getLlama } = await import('node-llama-cpp');
      llama = await getLlamaAuto(getLlama);
    }
    if (!llama.gpu) return null;
    return gpuMemoryFromVramState(await llama.getVramState());
  } catch (error) {
    console.warn(`[Local] GPU memory unknown, no download warning for VRAM: ${error.message}`);
    return null;
  } finally {
    if (llama && llama !== _llama) await llama.dispose().catch(() => {});
  }
}

// knownVramGB: the graphics memory when the caller already knows it (NVIDIA cards, from nvidia-smi); otherwise
// llama.cpp is asked (in the utility process when called from main). Outside main node-llama-cpp is loaded here
// either way, so its half-second module load happens at this early check and not when the first translation starts.
async function checkHardwareFit(modelId, knownVramGB = null) {
  const m = MODELS[modelId];
  if (!m) throw new Error(`Unknown model id: ${modelId}`);
  let gpu;
  if (knownVramGB > 0) {
    if (!llamaHost) await import('node-llama-cpp').catch(() => {});
    gpu = { vramGB: knownVramGB, unifiedMemory: false };
  } else {
    gpu = await readGpuMemory();
  }
  return judgeHardwareFit(m.requirements, {
    vramGB: gpu ? gpu.vramGB : null,
    ramGB: require('os').totalmem() / 1024 ** 3,
    unifiedMemory: Boolean(gpu?.unifiedMemory),
  });
}

function setDownloadProgressHandler(cb) {
  _onDownloadProgress = cb;
}

// Told once per finished model download, with null or the error (not for a cancelled one): the usage numbers.
let _onDownloadResult = null;
function setDownloadResultHandler(cb) {
  _onDownloadResult = cb;
}

/**
 * Download model with progress callback.
 */
async function downloadModel(onProgress, signal, modelId = DEFAULT_MODEL_ID) {
  // 동일 모델에 대한 in-flight 다운로드는 공유
  if (_downloadPromises[modelId]) {
    if (onProgress) {
      if (!_downloadSubscribers.has(modelId)) _downloadSubscribers.set(modelId, new Set());
      _downloadSubscribers.get(modelId).add(onProgress);
      const cleanup = () => {
        _downloadSubscribers.get(modelId)?.delete(onProgress);
        if (!_downloadSubscribers.get(modelId)?.size) _downloadSubscribers.delete(modelId);
      };
      _downloadPromises[modelId].then(cleanup, cleanup);
    }
    return await waitForDownload(_downloadPromises[modelId], signal);
  }
  if (onProgress) {
    if (!_downloadSubscribers.has(modelId)) _downloadSubscribers.set(modelId, new Set());
    _downloadSubscribers.get(modelId).add(onProgress);
  }
  _downloadPromises[modelId] = _downloadModelImpl(signal, modelId)
    .then(
      (value) => {
        _onDownloadResult?.(null);
        return value;
      },
      (error) => {
        if (!signal?.aborted) _onDownloadResult?.(error);
        throw error;
      }
    )
    .finally(() => {
      delete _downloadPromises[modelId];
      _downloadSubscribers.delete(modelId);
    });
  // The owner waits for the transfer itself to settle. Returning early on its abort
  // would let an immediate retry attach to the still-cancelling shared promise.
  return await _downloadPromises[modelId];
}

function waitForDownload(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason || new Error('Download cancelled'));
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(signal.reason || new Error('Download cancelled'));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (error) => {
        signal.removeEventListener('abort', onAbort);
        reject(error);
      }
    );
  });
}

function installVerifiedModelFile(partialPath, destinationPath) {
  const backupPath = `${destinationPath}.previous-${process.pid}-${Date.now()}`;
  const hadDestination = fs.existsSync(destinationPath);
  if (hadDestination) fs.renameSync(destinationPath, backupPath);
  try {
    fs.renameSync(partialPath, destinationPath);
  } catch (error) {
    if (hadDestination) fs.renameSync(backupPath, destinationPath);
    throw error;
  }
  if (hadDestination) {
    try {
      fs.unlinkSync(backupPath);
    } catch (error) {
      console.warn(`[Local] installed model but could not remove replacement backup: ${error.message}`);
    }
  }
}

async function ensureModelIntegrity(modelId, signal = null) {
  const m = MODELS[modelId];
  if (!m) throw new Error(`Unknown model id: ${modelId}`);
  const modelPath = getModelPath(modelId);
  const stat = fs.statSync(modelPath);
  const cacheKey = `${stat.size}:${stat.mtimeMs}`;
  if (_validatedModelFiles.get(modelPath) === cacheKey) return;
  if (readVerifiedStore()[modelPath] === `${cacheKey}:${m.sha256}`) {
    _validatedModelFiles.set(modelPath, cacheKey);
    return;
  }
  const digest = await sha256File(modelPath, signal);
  if (digest !== m.sha256) {
    // isModelInstalled only checks size, so a corrupt file would block every run and the download button.
    // Removing it lets the next run download the model again.
    try {
      fs.rmSync(modelPath, { force: true });
    } catch (error) {
      console.warn(`[Local] could not remove corrupt model file: ${error.message}`);
    }
    throw new Error(
      `LOCAL_MODEL_INTEGRITY: SHA-256 verification failed (${modelId}); the file was removed and will be downloaded again`
    );
  }
  rememberVerified(modelPath, m.sha256);
}

// Files main already hashed (a finished download), passed to the utility process so it does not hash them again; the
// size:mtime key still has to match the file there.
function trustVerifiedModelFiles(entries = []) {
  for (const [modelPath, cacheKey] of entries) _validatedModelFiles.set(modelPath, cacheKey);
}

async function _downloadModelImpl(signal, modelId) {
  const m = MODELS[modelId];
  if (!m) throw new Error(`Unknown model id: ${modelId}`);
  const dir = getModelsDir();
  fs.mkdirSync(dir, { recursive: true });
  const dest = getModelPath(modelId);
  const tmp = dest + '.tmp';
  const emitProgress = (percent, downloaded, total) => {
    const progress = { modelId, percent, downloaded, total };
    for (const sub of _downloadSubscribers.get(modelId) || []) {
      try {
        sub(progress);
      } catch (_e) {}
    }
    try {
      _onDownloadProgress?.(progress);
    } catch (_e) {}
  };
  const activeDownloads = new Set();
  const abortDownloads = () => {
    for (const tracker of activeDownloads) {
      tracker.cancelled = true;
      tracker.controller?.abort();
      tracker.writer?.destroy();
    }
  };
  signal?.addEventListener('abort', abortDownloads, { once: true });
  try {
    // A gated repo (Qwen3-Ja2Zh) needs the user's own Hugging Face token, after they accepted the
    // repo's terms on the site. The token goes to huggingface.co only, never to the mirror (which
    // redirects there anyway). Without one the download is still tried: if the repo is ever
    // ungated it just works, and a 401/403 becomes the guidance below instead of a bare HTTP code.
    const hfToken = m.gated ? (process.env.HF_TOKEN || process.env.HUGGING_FACE_HUB_TOKEN || '').trim() : '';
    try {
      await downloadVerifiedFile({
        axios,
        assertDownloadDiskSpace,
        url: getModelUrl(modelId),
        partialPath: tmp,
        label: m.displayName,
        expectedSize: m.sizeBytes,
        sha256: m.sha256,
        onProgress: emitProgress,
        activeDownloads,
        isCancelled: () => Boolean(signal?.aborted),
        requestHeaders: hfToken
          ? (url) => (url.startsWith('https://huggingface.co/') ? { Authorization: `Bearer ${hfToken}` } : {})
          : undefined,
      });
    } catch (error) {
      // The refusal may not be the final error: the mirror endpoints are tried after
      // huggingface.co, and their network failure would otherwise mask its 401/403 (the
      // downloader keeps that first refusal on error.authBlockedError).
      const gatedRefusal = /HTTP 40[13]\b/.test(String(error?.message || error)) || Boolean(error?.authBlockedError);
      if (m.gated && gatedRefusal && !signal?.aborted) {
        throw new Error(`LOCAL_MODEL_GATED: ${m.repo} ${m.file}`, { cause: error });
      }
      throw error;
    }
    if (signal?.aborted) throw signal.reason || new Error('Download cancelled');
    installVerifiedModelFile(tmp, dest);
    rememberVerified(dest, m.sha256);
    return dest;
  } finally {
    signal?.removeEventListener('abort', abortDownloads);
  }
}

// Throws when the file is there but cannot be removed (in use, no permission); a missing file is already deleted.
function deleteModel(modelId = DEFAULT_MODEL_ID) {
  try {
    fs.unlinkSync(getModelPath(modelId));
  } catch (error) {
    if (error?.code !== 'ENOENT') throw error;
  }
}

// CUDA on Windows counts VRAM other apps hold as free, and the driver spills an over-commit into shared system
// memory instead of failing: 7B Q4 fitted 28/33 layers with ~1.7 GB used elsewhere and gave no token in 200 s.
// Capping the fit at the free VRAM nvidia-smi measures picked 22 layers and ran normally.
// Vulkan counts shared system memory as VRAM on a discrete card (Windows, RTX 2060: total 41.4 GB of which 35.0 GB
// shared), so the fit put all of 30B-A3B IQ2 on the 6 GB card and the load failed with ErrorOutOfDeviceMemory. Discrete
// cards are capped at their own free memory; integrated GPUs (almost no memory of their own) keep llama's estimate.
async function capVramToMeasuredFree(llama) {
  if (llama.gpu === 'vulkan') {
    try {
      const { total, used, unifiedSize } = await llama.getVramState();
      const dedicated = total - unifiedSize;
      // node-llama-cpp's own padding (8%, at most 1.6 GB) is sized from the inflated total, so size it from the card.
      if (unifiedSize > 0 && dedicated >= 1024 ** 3)
        await llama.setVramCap(Math.max(0, dedicated - used - Math.min(dedicated * 0.08, 1.6 * 1024 ** 3)));
    } catch (error) {
      console.warn(`[Local] Vulkan VRAM reading unavailable, using node-llama-cpp's estimate: ${error.message}`);
    }
    return;
  }
  const measured = await readMeasuredCudaMemory(llama);
  if (measured) await llama.setVramCap(Math.max(0, measured.free - llama.vramPaddingSize));
}

// Free VRAM of the only NVIDIA card on Windows, as nvidia-smi measures it; null when it cannot be told.
async function readMeasuredCudaMemory(llama) {
  if (process.platform !== 'win32' || llama.gpu !== 'cuda') return null;
  try {
    const { stdout } = await require('util').promisify(require('child_process').execFile)(
      path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'nvidia-smi.exe'),
      ['--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
      { timeout: 5000, windowsHide: true }
    );
    const rows = stdout.trim().split(/\r?\n/);
    // shortcut: with several GPUs we cannot tell which one llama.cpp fills, so keep its own estimate.
    if (rows.length !== 1) return null;
    const [usedMiB, totalMiB] = rows[0].split(',').map(Number);
    return usedMiB >= 0 && totalMiB > usedMiB ? { free: (totalMiB - usedMiB) * 1024 ** 2 } : null;
  } catch (error) {
    console.warn(`[Local] nvidia-smi VRAM reading unavailable, using node-llama-cpp's estimate: ${error.message}`);
    return null;
  }
}

// A prompt that outlasts the timeout on a partly offloaded model is a VRAM stall, not a slow cue: while another
// program is using the GPU, Windows keeps swapping this model's VRAM out and back in. Retrying on the same GPU repeats
// the stall and the CPU needs no VRAM, so the rest of the job runs there.
function isPartialOffloadStall(error) {
  return (
    /LOCAL_TIMEOUT/.test(String(error?.message)) &&
    _currentGpuMode !== 'cpu' &&
    _model?.gpuLayers > 0 &&
    _model.gpuLayers < _model.fileInsights?.totalLayers
  );
}

// CUDA may only be loaded from an activated, verified pack. While the pack is not active (still downloading,
// failed, rejected) CUDA is excluded from node-llama-cpp's automatic choice, so nothing a stale or unverified file
// could offer is ever picked; Vulkan/CPU are used. node-llama-cpp also detects the available compute layers only
// once per process, so when it first ran before the pack was active it never lists CUDA again: after activation
// CUDA is requested explicitly (falling back to 'auto' if that fails). A start with the pack already active, or a
// build that needs no pack, takes the plain 'auto' call as before.
let _llamaFirstUsePackActive = null;
async function getLlamaAuto(getLlama) {
  const packActive = cudaPack.isActive();
  if (_llamaFirstUsePackActive === null) _llamaFirstUsePackActive = packActive;
  if (!packActive) return getLlama({ gpu: { type: 'auto', exclude: ['cuda'] }, build: 'never' });
  if (!_llamaFirstUsePackActive) {
    try {
      return await getLlama({ gpu: 'cuda', build: 'never' });
    } catch (error) {
      console.warn(
        `[Local] CUDA unavailable after the CUDA pack was installed (${error.message}); using auto selection`
      );
    }
  }
  return getLlama({ gpu: 'auto', build: 'never' });
}

// Vulkan chosen in the settings: speech recognition runs on Vulkan then, so local translation does too instead of the
// automatic choice (which takes CUDA once the CUDA pack is active). A missing Vulkan binary is reported as a GPU
// failure so the load falls back to CPU, as speech recognition does without Vulkan.
async function getLlamaVulkan(getLlama) {
  try {
    return await getLlama({ gpu: 'vulkan', build: 'never' });
  } catch (error) {
    throw new Error(`GPU (Vulkan) unavailable: ${error.message}`);
  }
}

function prepareBundledCudaRuntime() {
  if (process.platform !== 'win32' || !process.resourcesPath || !cudaPack.isActive()) return;
  const directory = path.join(process.resourcesPath, 'whisper-cpp');
  const dlls = ['cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll'];
  if (!dlls.every((name) => fs.existsSync(path.join(directory, name)))) return;
  // Both CUDA backends share these cuBLAS DLLs in packaged builds. PATH also
  // reaches node-llama-cpp's probe child; prefer our pinned DLLs over system CUDA.
  const entries = (process.env.PATH || '').split(path.delimiter).filter(Boolean);
  process.env.PATH = [directory, ...entries.filter((entry) => entry.toLowerCase() !== directory.toLowerCase())].join(
    path.delimiter
  );
}

/**
 * Load model into memory.
 * @param {string} device - 'auto' (GPU 우선), 'vulkan' 또는 'cpu'
 * @param {string} modelId - a MODELS key
 */
async function loadModelUnlocked(device = 'auto', modelId = DEFAULT_MODEL_ID, signal = null) {
  // 이 모델로 GPU 시도가 이미 실패했다면 같은 실패를 다시 반복하지 않는다.
  // (자막은 줄 단위로 번역되므로 매 실패가 줄마다 누적된다)
  const gpuMode = device === 'vulkan' ? 'vulkan' : 'auto';
  const desiredMode = device === 'cpu' || _gpuUnusableModels.has(gpuUnusableKey(gpuMode, modelId)) ? 'cpu' : gpuMode;
  // A model loaded before the CUDA pack became active is on Vulkan/CPU for good: reload it for the next job.
  if (
    _model &&
    _currentGpuMode === desiredMode &&
    _currentModelId === modelId &&
    _loadedWithPack === cudaPack.isActive()
  )
    return;
  await ensureModelIntegrity(modelId, signal);
  if (_loadPromise) return _loadPromise;
  _loadPromise = (async () => {
    // translateLocal이 잡은 mutex 안에서 다시 unloadModel의 mutex를 기다리면 교착된다.
    if (_model || _llama) await disposeModel();
    const packActiveAtLoad = cudaPack.isActive();
    prepareBundledCudaRuntime();
    const { getLlama } = await import('node-llama-cpp');
    let mode = desiredMode;
    try {
      _llama =
        mode === 'cpu'
          ? await getLlama({ gpu: false, build: 'never' })
          : mode === 'vulkan'
            ? await getLlamaVulkan(getLlama)
            : await getLlamaAuto(getLlama);
      await capVramToMeasuredFree(_llama);
      // Budget layers for the model's fixed context; plain 'auto' leaves a 7B on 6 GB cards needlessly on CPU.
      // node-llama-cpp 3.22 defaults flash attention to "auto"; keep the 3.18 behaviour.
      _model = await _llama.loadModel({
        modelPath: getModelPath(modelId),
        loadSignal: signal,
        gpuLayers: { fitContext: { contextSize: contextSizeForModel(modelId) } },
        defaultContextFlashAttention: false,
      });
    } catch (error) {
      // GPU 모드(auto, vulkan)에서 CUDA/VRAM 계열 실패면 같은 모델을 CPU로 1회 재시도한다.
      // (구형 카드/드라이버/VRAM 부족은 GPU 로드만 실패하고 CPU는 동작한다)
      if (mode === 'cpu' || !isGpuRelatedError(error)) {
        // 로드 실패로 파편으로 남은 _llama/_model을 정리한다 (MED 6).
        await disposeModel();
        throw error;
      }
      console.warn(`[Local] GPU 로드 실패 → CPU로 폴백: ${error.message}`);
      notifyUser(`로컬 번역: GPU를 사용할 수 없어 CPU로 진행합니다 (${error.message})`);
      await disposeModel();
      _gpuUnusableModels.add(gpuUnusableKey(mode, modelId));
      mode = 'cpu';
      try {
        _llama = await getLlama({ gpu: false, build: 'never' });
        _model = await _llama.loadModel({
          modelPath: getModelPath(modelId),
          loadSignal: signal,
          defaultContextFlashAttention: false,
        });
      } catch (cpuError) {
        await disposeModel();
        throw new Error(
          `LOCAL_MODEL_LOAD: GPU (${error.message}) and CPU (${cpuError.message}) could not load the model`
        );
      }
    }
    _currentGpuMode = mode;
    _currentModelId = modelId;
    _loadedWithPack = packActiveAtLoad;
    console.log(`[Local] 모델 로드 완료 (id=${modelId}, device=${mode}, gpuLayers=${_model?.gpuLayers ?? 'n/a'})`);
  })().finally(() => {
    _loadPromise = null;
  });
  return _loadPromise;
}

// GPU 로드 실패와 관련된 오류 메시지 판정 (VRAM 부족/드라이버/CUDA 등).
// CPU 폴백은 이 계열 실패에만 적용해 다른 원인(파일 손상 등)을 숨기지 않는다.
// An allocation failure can reach JS only as "Failed to load model" or "Failed to create context" (the cause is on
// stderr), hence those phrases.
function isGpuRelatedError(error) {
  const msg = String(error?.message || error || '').toLowerCase();
  return /cuda|cublas|vram|out of memory|out-of-memory|oom|gpu|nvidia|illegal memory|driver|device memory|failed to (?:load model|create context)/i.test(
    msg
  );
}

async function loadModel(device = 'auto', modelId = DEFAULT_MODEL_ID, signal = null) {
  if (llamaHost) return llamaHost.call('loadModel', device, modelId);
  const release = await acquireTranslateLock();
  try {
    return await loadModelUnlocked(device, modelId, signal);
  } finally {
    release();
  }
}

/**
 * Translate text using local HY-MT model.
 * @param {string} text
 * @param {string} targetLang - 2-letter code
 * @param {string} device - 'auto' | 'vulkan' | 'cpu'
 * @param {string} modelId - a MODELS key
 */
async function translateLocal(
  text,
  targetLang,
  device = 'auto',
  modelId = DEFAULT_MODEL_ID,
  prompts = null,
  sourceLang = null
) {
  const options = { prompts, ...(sourceLang ? { sourceLang } : {}) };
  for await (const result of translateLocalBatch([text], targetLang, device, modelId, 1, undefined, options)) {
    if (result.error) throw result.error;
    return result.translation;
  }
}

function isMemoryError(error) {
  return /out.?of.?memory|\boom\b|insufficient.*memory|not enough.*memory|vram|failed to alloc|memory allocation/i.test(
    String(error?.message || error)
  );
}

// With several sequences these say the parallel run does not fit this PC right now (another program took the VRAM, the
// driver is paging, a decode of the shared batch failed): the same cues are redone one at a time on the same GPU.
function isParallelFailure(error) {
  return (
    _sessions.length > 1 &&
    (isMemoryError(error) || /LOCAL_TIMEOUT|eval has failed|kv slot/i.test(String(error?.message || error)))
  );
}

// ponytail: bounded windows preserve ordering without a background worker queue.
// Each sequence owns its KV cells in the shared context; only the read-only model weights are shared.
async function* translateLocalBatch(
  texts,
  targetLang,
  device = 'auto',
  modelId = DEFAULT_MODEL_ID,
  concurrency,
  requestedGroupSize = CUE_GROUP_SIZE,
  options = {}
) {
  if (!texts.length) return;
  // Refused before any download or load: a specialist model asked for another pair, or a target no
  // local model takes. The source counts when the caller knows it (options.sourceLang; unknown or
  // 'auto' is left to the user's model choice). translator.js checks the pair at job entry too;
  // the gate lives here so a direct caller cannot run the specialist on another pair either.
  if (MODELS[modelId]?.targetLangs && !modelSupportsPair(modelId, options?.sourceLang, targetLang)) {
    throw languagePairError(modelId, options?.sourceLang, targetLang);
  }
  if (MODELS[modelId] && !isSupportedTargetLang(targetLang, modelId)) {
    throw new Error(`LOCAL_UNSUPPORTED_LANGUAGE: ${targetLang}`);
  }
  if (llamaHost) {
    yield* translateInLlamaHost(texts, targetLang, device, modelId, concurrency, requestedGroupSize, options);
    return;
  }
  // Qwen3-Ja2Zh was trained one cue at a time and stops at the first newline: the Hy-MT3 delimiter
  // grouping must never reach it, whatever group size the caller asked for. Parallel sequences
  // still apply; each sequence simply takes single cues.
  const groupSize = isQwenJa2Zh(modelId) || SINGLE_CUE_TARGETS.has(targetLang) ? 1 : requestedGroupSize;
  // The Qwen cap binds even a caller asking for more; without an explicit count it is the count.
  const qwenCap = isQwenJa2Zh(modelId) ? sanitizeQwenMaxSequences(options?.qwenMaxSequences) : null;
  const requested = qwenCap ? Math.min(concurrency ?? qwenCap, qwenCap) : concurrency;
  const controller = new AbortController();
  const { signal } = controller;
  _activeAbortControllers.add(controller);
  const started = Date.now();
  let release;
  try {
    release = await acquireTranslateLock(signal);
    setCustomPrompts(options?.prompts);
    let ready = false;
    let wantsParallel = false;
    let timeoutStreak = 0;
    for (let index = 0; index < texts.length; ) {
      signal.throwIfAborted();
      if (!texts[index]?.trim()) {
        yield { index: index, translation: texts[index++] };
        continue;
      }
      try {
        checkedPrompt(texts[index].trim(), targetLang, modelId);
      } catch (error) {
        yield { index: index++, error };
        continue;
      }
      if (!ready) {
        const parallel =
          requested !== 1 && hasPrompts(texts, index, groupSize, targetLang, concurrency ?? PARALLEL_MIN_PROMPTS);
        await prepareLocal(device, modelId, signal, parallel ? (requested ?? PARALLEL_SEQUENCES[0]) : 1);
        wantsParallel ||= parallel;
        if (texts.length > 1) {
          // The run panel shows this count (shell.js noteLocalRun). Reduced: the card could not take the full number.
          const reduced =
            wantsParallel &&
            _llama.gpu === 'cuda' &&
            _sessions.length < Math.min(PARALLEL_USUAL, requested ?? PARALLEL_SEQUENCES[0]);
          notifyUser(
            `로컬 번역: 실행 정보 (model=${modelId}, backend=${_llama.gpu || 'cpu'}, gpuLayers=${_model.gpuLayers}, workers=${_sessions.length}${reduced ? ' (reduced)' : ''}, cues=group${groupSize})`
          );
        }
        ready = true;
      }
      // One unit per sequence: a group of neighbouring cues, or a single cue.
      const units = [];
      for (let start = index; units.length < _sessions.length && start < texts.length; ) {
        const end = cueGroupEnd(texts, start, groupSize, targetLang);
        units.push({ start, cues: texts.slice(start, end) });
        start = end;
      }
      const results = (
        await Promise.allSettled(
          units.map(({ cues }, slot) => {
            if (cues.length > 1) return translateCuesWithSession(cues, targetLang, _sessions[slot], signal);
            return translateCue(cues[0], targetLang, _sessions[slot], signal);
          })
        )
      ).flatMap((result, k) => {
        if (units[k].cues.length === 1) return [result];
        return result.status === 'fulfilled' ? result.value : units[k].cues.map(() => result);
      });
      signal.throwIfAborted();
      const fatal = results.find(
        (result) =>
          result.status === 'rejected' && !/LOCAL_UNTRANSLATED|LOCAL_TEXT_TOO_LONG/.test(String(result.reason?.message))
      );
      if (fatal) {
        if (isPartialOffloadStall(fatal.reason)) {
          console.warn(
            `[Local] GPU 부분 오프로드 상태에서 번역 시간 초과 → CPU로 폴백 (gpuLayers=${_model.gpuLayers})`
          );
          notifyUser(`로컬 번역: GPU 메모리가 부족해 CPU로 진행합니다 (${fatal.reason.message})`);
          _gpuUnusableModels.add(gpuUnusableKey(_currentGpuMode, modelId));
          // All native calls have settled before disposal. The same cues are redone on the CPU.
          await disposeModel();
          ready = false;
          continue;
        }
        if (isParallelFailure(fatal.reason)) {
          _parallelUnavailableModels.add(modelId);
          // All native calls have settled before disposal. Retry on the same GPU,
          // not on CPU, and do not repeat this parallel failure on every subtitle.
          reportParallelFallback(fatal.reason, modelId, 'translation');
          await disposeContext();
          announceSequences(1);
          ready = false;
          continue;
        }
        throw fatal.reason;
      }
      for (const result of results) {
        signal.throwIfAborted();
        timeoutStreak = result.reason?.cueTimeout ? timeoutStreak + 1 : 0;
        if (timeoutStreak >= LOCAL_TIMEOUT_STREAK_LIMIT) {
          throw new Error(`LOCAL_TIMEOUT: ${timeoutStreak} cues in a row timed out twice`);
        }
        yield result.status === 'fulfilled'
          ? { index: index++, translation: targetLang === 'ko' ? koreanPunctuation(result.value) : result.value }
          : { index: index++, error: result.reason };
      }
    }
    signal.throwIfAborted();
    if (texts.length > 1) {
      notifyUser(
        `로컬 번역: 처리 완료 (segments=${texts.length}, seconds=${((Date.now() - started) / 1000).toFixed(1)})`
      );
    }
  } catch (error) {
    // A cancelled waiter does not own the active job's contexts.
    if (release) await disposeContext();
    throw error;
  } finally {
    // The next file's speech recognition needs this VRAM; opening the sequences again takes under a second.
    if (release && _sessions.length > 1) await disposeContext();
    release?.();
    _activeAbortControllers.delete(controller);
  }
}

// Main side of translateLocalBatch: a missing model is downloaded here (shared with the Models page download and its
// progress), then the host translates. abortTranslation reaches both steps.
async function* translateInLlamaHost(texts, ...args) {
  const [, , modelId] = args;
  const controller = new AbortController();
  _activeAbortControllers.add(controller);
  try {
    if (texts.some((text) => text?.trim())) await downloadMissingModel(modelId, controller.signal);
    controller.signal.throwIfAborted();
    yield* llamaHost.translateLocalBatch([texts, ...args], controller.signal);
  } finally {
    _activeAbortControllers.delete(controller);
  }
}

// Hy-MT keeps Japanese 。、 and fullwidth ？！， in Korean ('-안녕하세요。'). Korean subtitles use . , ? ! with a space before the next word.
function koreanPunctuation(text) {
  const ascii = { '。': '.', '？': '?', '！': '!' };
  return text
    .replace(/\s*[、，]\s*(?=[\p{P}\p{S}]|$)/gu, ',')
    .replace(/\s*[、，]\s*/g, ', ')
    .replace(/[。？！](?=[^\s\p{P}\p{S}])/gu, (mark) => `${ascii[mark]} `)
    .replace(/[。？！]/g, (mark) => ascii[mark]);
}

function checkedPrompt(text, targetLang, modelId = _currentModelId) {
  // 컨텍스트 사전 체크: Hy-MT는 contextSize 2048 고정이고 출력에 maxTokens 1024를
  // 쓰므로, 입력이 길면 조용히 잘리는 대신 명확한 에러로 알린다 (모델 로드/다운로드 전에).
  // 대략 토큰 수: 라틴 계열 ~4글자당 1토큰 + CJK 글자당 ~1토큰 (문자 수 상한 추정).
  // 안전하게 입력 예산을 900토큰으로 잡는다 (2048 - 1024 출력 - 마진).
  // Qwen3-Ja2Zh's instruction rides in the system message, so it counts against the same
  // budget. Its rough cap is only a hopeless-input guard before download/load: the estimate
  // overcounts CJK at 1.25 tokens a character, so a cue plus a custom prompt can estimate
  // past 900 while the exact tokenizer count in translateWithSession fits the 1024 context
  // comfortably. That exact check is the source of truth; this one just avoids loading the
  // model for input no tokenizer could fit.
  const precheckPrompt = buildPromptForModel(text, targetLang, modelId);
  const qwen = isQwenJa2Zh(modelId);
  const approxTokens =
    approxPromptTokens(precheckPrompt) + (qwen ? approxPromptTokens(effectiveQwenSystemPrompt()) : 0);
  if (approxTokens > (qwen ? 1536 : 900)) {
    throw new Error(
      `LOCAL_TEXT_TOO_LONG: 입력 자막이 로컬 모델 컨텍스트(${contextSizeForModel(modelId)})를 초과할 수 있습니다 ` +
        `(추정 ${approxTokens} 토큰). 문장을 짧게 나눠 다시 시도하세요.`
    );
  }

  return precheckPrompt;
}

function approxPromptTokens(prompt) {
  const cjkChars = (prompt.match(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g) || []).length;
  return Math.ceil(prompt.length / 4) + cjkChars;
}

// Only plain neighbouring cues join; empty, multi-line, sampled, fixed-interjection or oversized cues stay single.
// Speaker changes do not split a group: the caller strips and re-adds the '-' per cue.
function cueGroupEnd(texts, start, groupSize, targetLang) {
  const joinable = (i) =>
    i < texts.length &&
    texts[i]?.trim() &&
    !/[|｜\n]/.test(texts[i].trim()) &&
    !fixedKoreanInterjection(texts[i].trim(), targetLang);
  let end = start + 1;
  if (!joinable(start)) return end;
  while (
    end - start < groupSize &&
    joinable(end) &&
    approxPromptTokens(
      buildGroupPrompt(
        texts.slice(start, end + 1).map((t) => t.trim()),
        targetLang
      )
    ) <= 900
  ) {
    end++;
  }
  return end;
}

// Whether the rest of the job makes at least `count` prompts.
function hasPrompts(texts, start, groupSize, targetLang, count) {
  for (let i = start; i < texts.length && count > 0; count--) i = cueGroupEnd(texts, i, groupSize, targetLang);
  return count <= 0;
}

// Only full CUDA offload is measured; Vulkan on AMD and Intel cards is not, so it stays at one.
function canRunParallel(modelId) {
  return (
    _llama.gpu === 'cuda' &&
    _model.gpuLayers > 0 &&
    _model.gpuLayers >= _model.fileInsights?.totalLayers &&
    !_parallelUnavailableModels.has(modelId)
  );
}

// The largest sequence count up to `requested` that the free memory holds.
// Call without an open context, so its memory is not counted as taken.
async function getLocalConcurrencyLimit(requested, modelId) {
  try {
    const { free } = (await readMeasuredCudaMemory(_llama)) || (await _llama.getVramState());
    const freeRam = require('os').freemem();
    for (const sequences of PARALLEL_SEQUENCES.filter((count) => count <= requested)) {
      const { cpuRam, gpuVram } = _model.fileInsights.estimateContextResourceRequirements({
        contextSize: contextSizeForModel(modelId),
        modelGpuLayers: _model.gpuLayers,
        sequences,
        batchSize: 512, // node-llama-cpp's own size for these contexts
        flashAttention: true,
      });
      const reserve = sequences > PARALLEL_USUAL ? PARALLEL_SPARE_MEMORY : LOCAL_MEMORY_RESERVE;
      if (gpuVram > 0 && gpuVram + reserve <= free && cpuRam + LOCAL_MEMORY_RESERVE <= freeRam) return sequences;
    }
  } catch (error) {
    console.warn(`[Local] Resource estimate unavailable, translating one at a time: ${error.message}`);
  }
  return 1;
}

// The first parallel run on a driver compiles its GPU kernels (90-134 s on an RTX 2060) and the driver keeps them.
// It happens here, with the loading time limit, so it does not run into the time limit of a subtitle.
async function warmParallelSessions(signal) {
  if (_parallelWarm) return;
  const notice = setTimeout(
    () => notifyUser('로컬 번역: 그래픽카드에서 동시 번역을 처음 준비하고 있습니다 (몇 분 걸릴 수 있습니다)'),
    8000
  );
  try {
    const results = await withTimeout(
      (operationSignal) =>
        Promise.allSettled(
          _sessions.map((session) =>
            session.prompt(
              buildPromptForModel(
                isQwenJa2Zh(_currentModelId) ? 'こんにちは。' : 'Hello.',
                isQwenJa2Zh(_currentModelId) ? 'zh' : 'ko',
                _currentModelId
              ),
              {
                maxTokens: 8,
                temperature: 0,
                signal: operationSignal,
              }
            )
          )
        ),
      LOCAL_LOAD_TIMEOUT_MS,
      signal
    );
    signal.throwIfAborted();
    const failure = results.find((result) => result.status === 'rejected');
    if (failure) throw failure.reason;
    _parallelWarm = true;
  } finally {
    clearTimeout(notice);
  }
}

async function downloadMissingModel(modelId, signal) {
  if (isModelInstalled(modelId)) return;
  console.log(`[Local] 모델 미설치 감지 (${modelId}) → 자동 다운로드 시작...`);
  await downloadModel(
    (p) => {
      console.log(
        `[Local] 다운로드 ${p.percent}% (${Math.round(p.downloaded / 1024 / 1024)}MB / ${Math.round(p.total / 1024 / 1024)}MB)`
      );
    },
    signal,
    modelId
  );
}

// Main is told how many sequences are open: after a crash with several, one at a time is tried next, and the usage
// numbers carry the count.
const announceSequences = (count) => process.parentPort?.postMessage({ type: 'sequences', count });

async function prepareLocal(device, modelId, signal, concurrency) {
  _maybeCleanupLegacy();
  await downloadMissingModel(modelId, signal);

  const { LlamaChatSession } = await import('node-llama-cpp');
  const desiredSystemPrompt = isQwenJa2Zh(modelId) ? effectiveQwenSystemPrompt() : null;
  const addSessions = () => {
    while (_sessions.length < _context.totalSequences) {
      _sessions.push(
        new LlamaChatSession({
          contextSequence: _context.getSequence(),
          // 'auto' picks the wrapper from the GGUF metadata: Hy-MT3's, or Qwen3's ChatML.
          chatWrapper: 'auto',
          // Qwen3-Ja2Zh's instruction is its system message; resetChatHistory() keeps it between
          // cues. Sessions are rebuilt whenever the model changes (the context is disposed with
          // it), so a Hy-MT3 session never carries this prompt and vice versa. Editing the prompt
          // on the Models page also rebuilds them (below), or the old one would run for good.
          ...(desiredSystemPrompt ? { systemPrompt: desiredSystemPrompt } : {}),
        })
      );
    }
    _sessionSystemPrompt = desiredSystemPrompt;
  };
  // The context of one-at-a-time translation, with the memory retry and the CPU fallback.
  const openSingleContext = () =>
    withTimeout(
      async (operationSignal) => {
        const createContext = (options) =>
          _model.createContext({
            contextSize: contextSizeForModel(modelId),
            createSignal: operationSignal,
            ...options,
          });
        try {
          _context = await createContext();
        } catch (error) {
          // VRAM이 빠듯한 카드에서는 7B 모델의 부분 오프로드 로드가 성공하고
          // 컨텍스트 생성에서만 VRAM 부족으로 실패한다. 이 단계가 폴백 밖에 있으면
          // CPU로는 멀쩡히 돌아가는 번역이 그대로 실패한다.
          if (operationSignal.aborted || _currentGpuMode === 'cpu' || !isGpuRelatedError(error)) throw error;
          // The VRAM pre-check over-reserves on partly offloaded models (a 7B Q4 does fit a 6 GB card).
          // A genuine allocation failure still ends in the CPU fallback below.
          const context = await createContext({ ignoreMemorySafetyChecks: true }).catch((retryError) => {
            if (operationSignal.aborted) throw retryError;
            return null;
          });
          if (context) {
            _context = context;
          } else {
            console.warn(`[Local] GPU 컨텍스트 생성 실패 → CPU로 폴백: ${error.message}`);
            notifyUser(`로컬 번역: GPU 메모리가 부족해 CPU로 진행합니다 (${error.message})`);
            _gpuUnusableModels.add(gpuUnusableKey(_currentGpuMode, modelId));
            await disposeModel();
            await loadModelUnlocked('cpu', modelId, operationSignal);
            _context = await createContext();
          }
        }
      },
      LOCAL_LOAD_TIMEOUT_MS,
      signal
    );

  try {
    await withTimeout(
      (operationSignal) => loadModelUnlocked(device, modelId, operationSignal),
      LOCAL_LOAD_TIMEOUT_MS,
      signal
    );
    // Same model, edited Qwen prompt: the kept single context's sessions still carry the old
    // system message, so they are rebuilt on a fresh context (the model itself stays loaded).
    if (_sessions.length && _sessionSystemPrompt !== desiredSystemPrompt) await disposeContext();
    if (concurrency > 1 && canRunParallel(modelId)) {
      await disposeContext(); // The sequence count is fixed when a context is created, and the free memory is read without it.
      const limit = await getLocalConcurrencyLimit(concurrency, modelId);
      signal.throwIfAborted();
      if (limit > 1) {
        announceSequences(limit);
        try {
          // One compute buffer for all workers instead of one per context; flash attention keeps the batched sequences as
          // fast as separate contexts (without it 4 sequences took 1.8x as long on CUDA). One sequence stays as evaluated,
          // without it. contextSize is per sequence (3.22: contextSize * sequences cells).
          _context = await withTimeout(
            (operationSignal) =>
              _model.createContext({
                contextSize: contextSizeForModel(modelId),
                sequences: limit,
                flashAttention: true,
                // The limit comes from the memory free now; the library's own check still has the VRAM cap set when the
                // model was loaded, which may be files ago.
                ignoreMemorySafetyChecks: true,
                createSignal: operationSignal,
              }),
            LOCAL_LOAD_TIMEOUT_MS,
            signal
          );
          addSessions();
          await warmParallelSessions(signal);
        } catch (error) {
          // Native init can erase the allocation reason into this exact wrapper error.
          const recoverable =
            isMemoryError(error) || isParallelFailure(error) || error.message === 'Failed to create context';
          if (signal.aborted || !recoverable) throw error;
          _parallelUnavailableModels.add(modelId);
          reportParallelFallback(error, modelId, _context ? 'warm-up' : 'context-creation', limit);
          await disposeContext();
          announceSequences(1);
        }
      }
    }
    if (!_context) await openSingleContext();
    addSessions();
    console.log(`[Local] sequences=${_sessions.length}, backend=${_llama.gpu || 'cpu'}, gpuLayers=${_model.gpuLayers}`);
  } catch (error) {
    await disposeModel();
    throw error;
  }
}

async function translateWithSession(text, targetLang, session, signal) {
  signal.throwIfAborted();
  if (!text?.trim()) return text;
  text = text.trim();
  const fixed = fixedKoreanInterjection(text, targetLang);
  if (fixed) return fixed;
  const qwen = isQwenJa2Zh(_currentModelId);
  const prompt = checkedPrompt(text, targetLang);
  let maxTokens = maxTokensForModel([text], _currentModelId);
  if (qwen) {
    // The 1024 context must hold input and answer together. Generation that fills it does not
    // stop: node-llama-cpp context-shifts (eraseFirstResponseAndKeepFirstSystem), and with the
    // history reset per cue there is no old dialogue to erase, so the cue itself is compressed
    // and the model finishes fluently from its tail — a silently incomplete translation. Cap
    // the answer at the space left (maxTokens is honoured before any shift check), and refuse
    // the cue outright when what is left cannot hold a translation of roughly the cue's own
    // estimated size. The input side is counted exactly: the session's own chat wrapper renders
    // system + cue + assistant prefix and the model's tokenizer counts it, so a custom prompt
    // of any character mix cannot be underestimated. Only if that rendering is unavailable
    // does it fall back to checkedPrompt's conservative character estimate (CJK at 1.25 tokens
    // a character) plus 16 for the template markers.
    const systemPrompt = effectiveQwenSystemPrompt();
    const contextSize = contextSizeForModel(_currentModelId);
    let inputTokens = null;
    try {
      const { contextText } = session.chatWrapper.generateContextState({
        chatHistory: [
          { type: 'system', text: systemPrompt },
          { type: 'user', text: prompt },
        ],
      });
      inputTokens = contextText.tokenize(_model.tokenizer).length + (_model.tokens.shouldPrependBosToken ? 1 : 0);
    } catch (error) {
      // A library upgrade changing this API must not silently degrade the budget to the
      // character estimate: say so once, then keep translating on the conservative estimate.
      if (!_warnedExactInputCount) {
        _warnedExactInputCount = true;
        console.warn(`로컬 번역: 정확한 입력 토큰 계산 실패, 추정값으로 대체합니다 (${error.message})`);
      }
      inputTokens = null;
    }
    if (inputTokens === null) inputTokens = approxPromptTokens(prompt) + approxPromptTokens(systemPrompt) + 16;
    // One cell stays free: the library only loads a context window while
    // tokens + pending + minFreeContextTokens(1) < contextSize, so an input of contextSize - 1
    // would already be compressed at load time, before generation even starts. Capping the
    // answer at what remains after that free cell keeps every phase out of the shift branch.
    const remaining = contextSize - 1 - inputTokens;
    if (remaining < Math.min(maxTokens, approxPromptTokens(text))) {
      throw new Error(
        `LOCAL_TEXT_TOO_LONG: 입력 자막과 번역 출력이 로컬 모델 컨텍스트(${contextSize})를 ` +
          `초과할 수 있습니다 (입력 ${inputTokens} 토큰). 문장을 짧게 나눠 다시 시도하세요.`
      );
    }
    maxTokens = Math.min(maxTokens, remaining);
  }
  // Hy-MT3 runs greedy first and retries an echo at 0.7. Qwen3-Ja2Zh's card sampling already is
  // 0.7, so its first attempt uses it and an echo retry is simply a fresh sample at the same
  // settings. Its answer is one line: generation stops at the newline, and only the first line
  // is kept if one slips through (cleanQwenOutput). Qwen asks with meta so an answer cut off by
  // the (possibly budget-lowered) token cap is recognised instead of passed as a translation.
  let truncated = false;
  const ask = async (temperature) => {
    session.resetChatHistory();
    const options = {
      ...samplingForLoadedModel(),
      maxTokens,
      temperature,
      ...(qwen ? { customStopTriggers: ['\n'] } : {}),
    };
    if (!qwen) {
      const answer = await withTimeout(
        (operationSignal) => session.prompt(prompt, { ...options, signal: operationSignal }),
        LOCAL_OPERATION_TIMEOUT_MS,
        signal
      );
      return answer.trim();
    }
    const { responseText, stopReason } = await withTimeout(
      (operationSignal) => session.promptWithMeta(prompt, { ...options, signal: operationSignal }),
      LOCAL_OPERATION_TIMEOUT_MS,
      signal
    );
    truncated = stopReason === 'maxTokens';
    return cleanQwenOutput(responseText);
  };

  // Each prompt, including the retry, stays inside its own context. A cue gets one retry in
  // total, whichever failure spends it: a capped answer is incomplete by definition and one
  // fresh sample may not repeat the loop that ran into the cap, while an echo retry is below.
  // A second truncation is the cue being too long for the context, reported like
  // checkedPrompt's refusal instead of saved as a partial translation.
  let response = await ask(qwen ? QWEN_JA2ZH_SAMPLING.temperature : 0);
  let retried = false;
  if (truncated) {
    retried = true;
    response = await ask(QWEN_JA2ZH_SAMPLING.temperature);
  }

  // 원문을 그대로 돌려주거나 가나 소리만 한글로 옮긴 답은 번역이 아니다.
  // For Qwen3-Ja2Zh an answer still largely kana is the Japanese cue echoed back, not Chinese
  // (a quoted Japanese name inside a Chinese line stays well under this share). Short cues need
  // the lower bar: 行く echoed as いく is two kana, and うん echoed exactly slips past
  // looksUntranslated, whose same-text check starts at three characters and whose script check
  // skips Chinese targets. But a bare kanji-only answer identical to a short cue (世界 → 世界,
  // 先生 → 先生) is also exactly what a correct translation looks like, and retrying it only
  // burns a second inference to keep the same text and count a false failure — so same-text
  // counts as an echo only when the cue carries kana, when it is a long kanji string copied
  // whole (東京大学医学部, where simplification or word order would have changed something), or
  // when the answer wraps the cue in a label (译文：世界平和). A name kept in kana (他叫さくら)
  // is likewise retried and then kept, rather than passed as Chinese.
  const kanaEcho = (answer) => {
    const compact = answer.replace(/\s/g, '');
    const kana = (answer.match(/[\u3040-\u30ff\uff66-\uff9d]/g) || []).length;
    return kana > 0 && compact.length > 0 && kana / compact.length >= 0.4 && (kana >= 2 || compact.length <= 4);
  };
  const qwenEcho = (answer) => {
    if (!isEffectivelySameText(answer, text, 1)) return false;
    const src = normalizeComparableText(text);
    if (/[\u3040-\u30ff\uff66-\uff9d]/.test(text) || src.length >= 6) return true;
    return normalizeComparableText(answer) !== src;
  };
  const unusable = qwen
    ? (answer) => !answer.trim() || kanaEcho(answer) || qwenEcho(answer)
    : (answer) => looksUntranslated(answer, text, targetLang) || isTransliteration(answer, text, targetLang);
  if (!truncated && !retried && unusable(response)) {
    console.warn(`[Local] 번역 결과가 원문 그대로이거나 소리만 옮김 → 재시도: "${text.substring(0, 40)}"`);
    // 0.7 is the echo-retry temperature for both families: Hy-MT3 leaves greedy decoding for
    // it, and it is Qwen3-Ja2Zh's card temperature (QWEN_JA2ZH_SAMPLING.temperature).
    response = await ask(0.7);
  }
  if (truncated) {
    throw new Error(
      `LOCAL_TEXT_TOO_LONG: 번역 출력이 토큰 상한(${maxTokens})에서 잘렸습니다. 문장을 짧게 나눠 다시 시도하세요.`
    );
  }

  if (unusable(response)) {
    // 소리만 있는 가나 줄('ちょちょちょちょ')은 다시 물어도 그대로다.
    // 한국어면 소리대로 한글로 쓴다. 'そうですね' 같은 진짜 말은 소리로 옮기지 않는다.
    if (targetLang === 'ko' && isKanaSound(text)) return kanaToHangul(text);
    // 상위(translator.js translateBatch)가 원문을 그대로 두고 사용자 로그에 남긴다(로컬 번역에는 온라인 폴백이 없다).
    // 세션은 정상이므로 dispose하지 않는다.
    throw new Error(`LOCAL_UNTRANSLATED: model returned untranslated text for "${text.substring(0, 40)}"`);
  }
  const translation = await replaceResidue(response, targetLang, session, signal);
  // An answer of only sound marks ('っ', 'ー') leaves nothing once written in Hangul: that is no translation either.
  if (!translation.trim()) {
    throw new Error(`LOCAL_UNTRANSLATED: model returned no text for "${text.substring(0, 40)}"`);
  }
  return translation;
}

// One stalled prompt (a GPU slowdown) must not fail a long file:
// retry the cue once, then keep its source like other per-cue failures. The session is reused because a timeout
// only surfaces after the prompt honoured the abort, and a new context can fail the VRAM check on a partly offloaded 7B.
async function translateCue(text, targetLang, session, signal) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await translateWithSession(text, targetLang, session, signal);
    } catch (error) {
      if (
        signal.aborted ||
        !/LOCAL_TIMEOUT/.test(String(error?.message)) ||
        isPartialOffloadStall(error) ||
        isParallelFailure(error)
      )
        throw error;
      const source = text.trim().substring(0, 40);
      if (attempt === 2) {
        throw Object.assign(new Error(`LOCAL_UNTRANSLATED: timed out twice for "${source}"`), { cueTimeout: true });
      }
      console.warn(`[Local] 한 줄 번역 시간 초과 → 한 번 더 시도: "${source}"`);
    }
  }
}

// Retranslating the whole cue rarely clears a leftover word; the word alone usually does (7B ja→ko: 2 of 2).
async function replaceResidue(response, targetLang, session, signal) {
  const residue = residuePattern(targetLang);
  for (const run of new Set((residue && response.match(residue)) || [])) {
    session.resetChatHistory();
    const word = (
      await withTimeout(
        (operationSignal) =>
          session.prompt(buildTranslationPrompt(run, targetLang), {
            ...samplingForLoadedModel(),
            maxTokens: maxTokensFor([run]),
            temperature: 0,
            signal: operationSignal,
          }),
        LOCAL_OPERATION_TIMEOUT_MS,
        signal
      )
    )
      .trim()
      .replace(/[.。]$/, '');
    if (word && !word.match(residue) && word.length <= run.length * 4 + 4) response = response.replaceAll(run, word);
  }
  return targetLang === 'ko' ? kanaToHangul(response) : response;
}

// A cue that is only a Japanese interjection or laugh has one Korean rendering; the models varied ('よいしょ' → '요이쇼'). Ambiguous words (まあまあ, ちょっと,
// いや, うん) stay with the model. The speaker '-' and punctuation around the word are kept; a cue with any other word is not matched.
function fixedKoreanInterjection(text, targetLang) {
  if (targetLang !== 'ko') return null;
  const match = text.match(/^([\s\p{P}]*)([\u3040-\u30ff]+)([\s\p{P}]*)$/u);
  if (!match) return null;
  const kana = match[2]
    .replace(/[\u30a1-\u30f6]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60))
    .replace(/ー/g, '');
  const korean = /^(よいしょ|よっこいしょ|よいしょっと)$/.test(kana)
    ? '영차'
    : /^ふ{2,}$/.test(kana) && '후'.repeat(kana.length);
  return korean ? match[1] + korean + match[3] : null;
}

// 소리로 볼 가나 줄: 한 음절(え?, キッ, きゃ), 같은 가나 반복(ああ, うふふ, あははは), 같은 두 글자 세 번 이상(ちょちょちょ,
// まあまあまあ). 화자 '-', 문장부호, ー·っ·〜는 뺀다. もしもし·いろいろ(두 글자 두 번)나 そうですね는 말로 본다.
// shortcut: 'いい'·'ここ' 같은 한 글자 반복 낱말도 소리로 본다. 모델이 그런 줄을 두 번 그대로 돌려줄 때만 걸린다.
function isKanaSound(text) {
  if (!/^[\u3040-\u30ff\p{P}\s]+$/u.test(text)) return false;
  const kana = text
    .replace(/[\u30a1-\u30f6]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60))
    .replace(/[^\u3041-\u3096]|[っ]/g, '');
  return /^(?:.[ぁぃぅぇぉゃゅょゎ]?|.?(.)\1+|(..)\2{2,})$/u.test(kana);
}

// 낱말만 다시 번역해도 남는 가나는 소리를 옮기다 만 것이다('카ンドー', '키ッ').
// 일본어 외래어 표기법대로 한글로 옮긴다: ン·ッ는 앞 글자 받침 ㄴ·ㅅ, ー는 뺀다. 한자는 그대로 둔다.
const KANA =
  'あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわゐゑをがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゔゎゕゖ';
const KANA_HANGUL =
  '아이우에오카키쿠케코사시스세소타치쓰테토나니누네노하히후헤호마미무메모야유요라리루레로와이에오가기구게고자지즈제조다지즈데도바비부베보파피푸페포부와카케';
const SMALL_VOWEL = { ぁ: 0, ぃ: 20, ぅ: 13, ぇ: 5, ぉ: 8, ゃ: 2, ゅ: 17, ょ: 12 }; // 한글 중성 번호
function kanaToHangul(text) {
  const out = [];
  const last = () => out[out.length - 1];
  const open = () => /[\uac00-\ud7a3]/.test(last() || '') && (last().charCodeAt(0) - 0xac00) % 28 === 0;
  const setFinal = (n) => (out[out.length - 1] = String.fromCharCode(last().charCodeAt(0) + n));
  let prev = '';
  for (const ch of String(text)) {
    const code = ch.charCodeAt(0);
    const k = code >= 0x30a1 && code <= 0x30f6 ? String.fromCharCode(code - 0x60) : ch; // 가타카나 → 히라가나
    if (KANA.includes(k)) out.push(KANA_HANGUL[KANA.indexOf(k)]);
    else if (k === 'ん') open() ? setFinal(4) : out.push('응');
    else if (k === 'っ') open() && setFinal(19);
    else if (k in SMALL_VOWEL && !open()) out.push('아이우에오야유요'['ぁぃぅぇぉゃゅょ'.indexOf(k)]);
    else if (k in SMALL_VOWEL) {
      const syllable = last().charCodeAt(0) - 0xac00;
      let initial = Math.floor(syllable / 588);
      // しゃ→샤, ちゃ→차, じゃ→자: ㅈ·ㅊ 뒤 요음은 ㅑ 대신 ㅏ
      const plain = { 2: 0, 17: 13, 12: 8 };
      let medial = [12, 14].includes(initial) && k in { ゃ: 1, ゅ: 1, ょ: 1 } ? plain[SMALL_VOWEL[k]] : SMALL_VOWEL[k];
      // ファ→파(ふ+작은 모음은 ㅍ), ウィ·ウェ·ウォ→위·웨·워, シェ→셰. はぁ·せぇ 같은 늘인 소리는 그대로 하·세.
      if (prev === 'ふ' && k !== 'ぅ') initial = 17;
      if (prev === 'う') medial = { ぃ: 16, ぇ: 15, ぉ: 14 }[k] ?? medial;
      if (prev === 'し' && k === 'ぇ') medial = 7;
      out[out.length - 1] = String.fromCharCode(0xac00 + (initial * 21 + medial) * 28);
    } else if (!/[ーゝゞヽヾ]/.test(k)) out.push(k === '・' ? ' ' : ch);
    prev = k;
  }
  return out.join('');
}

// Only the slipped cue is asked again, alone, and that answer is used only if it no longer slips; redoing the whole
// group per cue changed more cues for the worse.
async function withoutRegisterSlip(part, cue, targetLang, session, signal) {
  if (!isRegisterSlip(part, cue.trim(), targetLang)) return part;
  const alone = await translateCue(cue, targetLang, session, signal).catch((error) => {
    if (!/LOCAL_UNTRANSLATED|LOCAL_TEXT_TOO_LONG/.test(String(error?.message))) throw error;
    return part;
  });
  return isRegisterSlip(alone, cue.trim(), targetLang) ? part : alone;
}

// Settles per cue so an untranslatable cue keeps its own error; fatal errors still reject the unit.
async function translateCuesWithSession(cues, targetLang, session, signal) {
  signal.throwIfAborted();
  const sources = cues.map((cue) => cue.trim());
  session.resetChatHistory();
  let response = null;
  try {
    response = await withTimeout(
      (operationSignal) =>
        session.prompt(buildGroupPrompt(sources, targetLang), {
          ...samplingForLoadedModel(),
          maxTokens: maxTokensFor(sources),
          temperature: 0,
          signal: operationSignal,
        }),
      LOCAL_OPERATION_TIMEOUT_MS,
      signal
    );
  } catch (error) {
    // A group writes several cues in one prompt; on a slow CPU (7B Q6) it can outlast the per-prompt timeout
    // that a single cue fits in, so only this group is redone per cue instead of failing the file.
    if (
      signal.aborted ||
      !/LOCAL_TIMEOUT/.test(String(error?.message)) ||
      isPartialOffloadStall(error) ||
      isParallelFailure(error)
    )
      throw error;
    console.warn(`[Local] 묶음 번역 시간 초과 (${sources.length}줄) → 한 줄씩 재번역`);
  }
  // Grouped cues are single-line, so text before a blank line is the instruction echoed back (en→ar/zh/ko).
  const body = response?.includes('\n\n') ? response.slice(response.lastIndexOf('\n\n') + 2) : response;
  // zh/ja targets may answer with the fullwidth delimiter.
  const parts = body === null ? [] : body.split(/[|｜]/).map((part) => part.trim());
  if (
    parts.length === sources.length &&
    parts.every((part, i) => !isSuspectPart(part, sources[i], targetLang)) &&
    !hasLengthDrift(parts, sources)
  ) {
    const results = [];
    for (const [i, part] of parts.entries()) {
      results.push({
        status: 'fulfilled',
        value: await withoutRegisterSlip(part, cues[i], targetLang, session, signal),
      });
    }
    return results;
  }
  if (response !== null)
    console.warn(`[Local] 묶음 번역 구분자 어긋남 (${parts.length}/${sources.length}) → 한 줄씩 재번역`);
  const results = [];
  for (const cue of cues) {
    results.push(
      await translateCue(cue, targetLang, session, signal).then(
        (value) => ({ status: 'fulfilled', value }),
        (reason) => {
          if (!/LOCAL_UNTRANSLATED|LOCAL_TEXT_TOO_LONG/.test(String(reason?.message))) throw reason;
          return { status: 'rejected', reason };
        }
      )
    );
  }
  return results;
}

async function disposeContext() {
  const context = _context;
  _sessions = [];
  _context = null;
  _sessionSystemPrompt = null;
  try {
    await context?.dispose();
  } catch {
    /* Preserve the original operation error during best-effort cleanup. */
  }
}

async function disposeModel() {
  await disposeContext();
  try {
    if (_model) await _model.dispose();
  } catch {
    /* ignore */
  }
  try {
    if (_llama) await _llama.dispose();
  } catch {
    /* ignore */
  }
  _parallelWarm = false;
  _model = null;
  _llama = null;
  _currentGpuMode = null;
  _currentModelId = null;
  _loadedWithPack = null;
}

async function unloadModel() {
  if (llamaHost) return llamaHost.unloadModel();
  const release = await acquireTranslateLock();
  try {
    // 사용자가 명시적으로 해제했으면 다음 실행에서 GPU를 다시 시도한다.
    _gpuUnusableModels.clear();
    _parallelUnavailableModels.clear();
    await disposeModel();
  } finally {
    release();
  }
}

module.exports = {
  MODELS,
  DEFAULT_MODEL_ID,
  resolveModelId,
  findHyMt2Files,
  deleteHyMt2Files,
  setMainWindow,
  notifyUser,
  listModels,
  judgeHardwareFit,
  gpuMemoryFromVramState,
  capVramToMeasuredFree,
  readGpuMemory,
  checkHardwareFit,
  isModelInstalled,
  // How many groups were translated at once since the last call.
  takeParallelCount: () => llamaHost?.takeParallelCount() ?? 1,
  getModelPath,
  getModelsDirectory: getModelsDir,
  downloadModel,
  deleteModel,
  loadModel,
  translateLocal,
  translateLocalBatch,
  isSupportedTargetLang,
  isEffectivelySameText,
  hasProperNounOnlyPattern,
  looksUntranslated,
  isTransliteration,
  isKanaSound,
  buildTranslationPrompt,
  buildGroupPrompt,
  buildPromptForModel,
  cleanQwenOutput,
  modelFamily,
  isQwenJa2Zh,
  modelSupportsPair,
  languagePairError,
  QWEN_JA2ZH_SYSTEM_PROMPT,
  DEFAULT_LOCAL_PROMPTS,
  LOCAL_PROMPT_MAX_LENGTH,
  LOCAL_PROMPT_MAX_TOKENS,
  validateLocalPrompt,
  sanitizeLocalPrompt,
  sanitizeQwenMaxSequences,
  QWEN_MAX_SEQUENCES_DEFAULT,
  fixedKoreanInterjection,
  kanaToHangul,
  withTimeout,
  abortTranslation,
  unloadModel,
  setDownloadProgressHandler,
  setDownloadResultHandler,
  ensureModelIntegrity,
  trustVerifiedModelFiles,
};
