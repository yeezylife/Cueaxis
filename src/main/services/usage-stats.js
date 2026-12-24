// Anonymous usage numbers that ride along the daily update check (opt-out: "send anonymous usage statistics").
// What is collected, exactly: the GPU vendor class (nvidia, amd, intel, none) and, for NVIDIA, its graphics memory
// rounded down to a size step and its architecture family (pascal, volta, turing, ampere, ada, hopper, blackwell,
// other; from the compute capability), the speech model id, the translation engine (local, deepl, openai, gemini,
// claude, custom, mymemory, none) and the local model id, how many jobs succeeded since the last ping, and how many
// failed per friendly error code. Per finished transcription (at most 20 per day, the rest dropped): the speech model
// id it ran with, the device that ran it (cuda, vulkan, cpu), the spoken-language setting (a 2-3 letter code or
// auto), the audio length bucket (under 5, 5-30, 30-90, 90+ minutes) and the work seconds per audio second to 2
// significant digits. Per finished translation (same cap): the engine kind as above (for local also the local model
// id and how many groups ran at once), the subtitle line count bucket (under 100, 100-500, 500-2000, 2000+) and the
// seconds per line to 2 significant digits. Failed jobs with a LOCAL_MODEL_* code, counted per local model id.
// First-run steps: jobs started, and downloads of a speech model, the NVIDIA pack and a local translation model, each
// as ok or a short failure code. How often the time estimate was within 10, 25, 50 % or over, per transcription and
// translation. All of it only as counts and entries in the one daily row.
// Never: file names, paths, subtitle or audio content, video titles, API keys, cloud model names, prompts, exact GPU
// model names, OS user names, IP addresses or the time of a single job.
const fs = require('fs');
const path = require('path');
const { writeFileAtomic } = require('./file-safety');

const COUNTERS_FILE = 'usage-counters.json';
const ENGINES = { chatgpt: 'openai', openai: 'openai' };

// Graphics memory steps: a 6 GB card says 6, an 11 GB card says 10. Steps, not exact sizes, so the number says what
// models fit without narrowing down the card.
const VRAM_STEPS = [48, 32, 24, 20, 16, 12, 10, 8, 6, 4, 2];

// The parts of the per-job entries; the worker checks the same patterns (infra/update-worker/src/index.js).
const MODEL_ID = /^[a-z0-9][a-z0-9.-]{0,39}$/;
const DEVICE = /^(cuda|vulkan|cpu)$/;
const SPOKEN_LANG = /^([a-z]{2,3}|auto)$/;
const TR_ENGINE = /^(local|deepl|openai|gemini|claude|custom|mymemory)$/;
const SPEED = /^\d{1,5}(\.\d{1,5})?$/;
const ESTIMATE_BUCKET = /^(tr|tl)-(w10|w25|w50|over)$/;
const LOCAL_MODEL_CODE = /^LOCAL_MODEL_[A-Z_]{1,12}$/;
// The shapes of the app's friendly error codes (ENOENT, ERR_NETWORK, NO_DIALOGUE, 429, ...).
const FAILURE_CODE = /^(E[A-Z]{3,15}|ERR_[A-Z_]{1,18}|[A-Z]{3,10}_[A-Z_]{3,13}|\d{3}|unknown)$/;
// Download steps: sm speech model, np NVIDIA pack, lm local translation model; then ok or a failure code.
const DOWNLOAD_KEY = /^(sm|np|lm)-(ok|[A-Za-z0-9_]{1,24})$/;
const MAX_RUNS = 20; // entries of each kind per day; later ones are dropped

function emptyCounters() {
  return { ok: 0, codes: {}, tr: [], tl: [], est: {}, lmf: {}, started: 0, dl: {} };
}

function readCounters(dir) {
  try {
    const data = JSON.parse(fs.readFileSync(path.join(dir, COUNTERS_FILE), 'utf8'));
    const object = (value) => (value && typeof value === 'object' && !Array.isArray(value) ? value : {});
    const list = (value) => (Array.isArray(value) ? value.filter((entry) => typeof entry === 'string') : []);
    return {
      ok: Number(data.ok) || 0,
      codes: object(data.codes),
      tr: list(data.tr),
      tl: list(data.tl),
      est: object(data.est),
      lmf: object(data.lmf),
      started: Number(data.started) || 0,
      dl: object(data.dl),
    };
  } catch (_error) {
    return emptyCounters();
  }
}

function vramStep(gb) {
  if (!(gb > 0)) return null;
  return VRAM_STEPS.find((step) => Math.round(gb) >= step) || null;
}

// The NVIDIA architecture family from the compute capability nvidia-smi reports (8.9 -> ada); null when unknown (0).
const FAMILIES = {
  70: 'volta',
  72: 'volta',
  75: 'turing',
  80: 'ampere',
  86: 'ampere',
  87: 'ampere',
  89: 'ada',
  90: 'hopper',
};
function gpuFamily(computeCap) {
  const cc = Math.round(Number(computeCap) * 10);
  if (!(cc > 0)) return null;
  const major = Math.floor(cc / 10);
  return FAMILIES[cc] || (major === 6 ? 'pascal' : major === 10 || major === 12 ? 'blackwell' : 'other');
}

function updateCounters(dir, change) {
  if (!dir) return;
  try {
    const counters = readCounters(dir);
    change(counters);
    writeFileAtomic(path.join(dir, COUNTERS_FILE), JSON.stringify(counters));
  } catch (_error) {
    /* statistics must never break a job */
  }
}

// One job started (started: true), or finished: ok, or the short error code when it failed. localModel: the local
// translation model last used, kept with LOCAL_MODEL_* failures so they can be told apart per model.
function recordJob(dir, { ok, code, localModel, started }) {
  updateCounters(dir, (counters) => {
    if (started) counters.started++;
    else if (ok) counters.ok++;
    else {
      // Only the shapes of the friendly error codes are counted; anything else, however it looks, is "unknown" so no
      // text from a message can ride along.
      const key = FAILURE_CODE.test(String(code)) ? String(code) : 'unknown';
      counters.codes[key] = (counters.codes[key] || 0) + 1;
      if (LOCAL_MODEL_CODE.test(String(code)) && MODEL_ID.test(localModel || '')) {
        const model = `${localModel}:${code}`;
        counters.lmf[model] = (Number(counters.lmf[model]) || 0) + 1;
      }
    }
  });
}

// Known download failures without a code word in their message, under the code logs.js jobFailureCode gives them.
const DOWNLOAD_CAUSES = [
  [/Not enough disk space/, 'DISK_SPACE'],
  [/LOCAL_MODEL_INTEGRITY|SHA-256 verification failed/, 'MODEL_INTEGRITY'],
  [/LOCAL_MODEL_GATED/, 'MODEL_GATED'],
  [/timeout of \d+ms exceeded/, 'NETWORK_TIMEOUT'],
];

// The only words of a download error message kept as its code, besides a 3-digit HTTP status: the errno names the app
// knows (logs.js JOB_FAILURE_CODES, the network codes), the NVIDIA pack's PACK_* failures (index.js builds them from
// cuda-pack.js reasons and states) and the codes of DOWNLOAD_CAUSES.
const DOWNLOAD_CODES = new Set([
  ...'ENOENT EPERM EACCES ENOSPC EBUSY EEXIST EROFS EMFILE ENFILE ENAMETOOLONG EINVAL EISDIR ENOTDIR'.split(' '),
  ...'ENOTEMPTY EXDEV EPIPE ECONNRESET ECONNREFUSED ECONNABORTED ETIMEDOUT ENOTFOUND ENETUNREACH'.split(' '),
  ...'EAI_AGAIN ENOMEM'.split(' '),
  ...'FAILED DISK_SPACE NOT_FOUND NETWORK APP_DRIVE BYTES READONLY UNSAFE'.split(' ').map((reason) => `PACK_${reason}`),
  ...DOWNLOAD_CAUSES.map(([, code]) => code),
]);

// One finished download of a first-run step (sm, np, lm): ok without an error, else the code of a known cause, else
// the first word of the error message that is in DOWNLOAD_CODES or an HTTP status (unknown when none is), so no other
// text from a message is counted. Only the part before any quote or slash is read. A cancelled download is not passed
// here.
function recordDownload(dir, step, error) {
  const message = String(error || '');
  const cause = DOWNLOAD_CAUSES.find(([re]) => re.test(message));
  const code = !error
    ? 'ok'
    : cause
      ? cause[1]
      : message
          .split(/['"\\/]/)[0]
          .split(/[^A-Za-z0-9_]+/)
          .find((word) => DOWNLOAD_CODES.has(word) || /^\d{3}$/.test(word)) || 'unknown';
  const key = `${step}-${code}`;
  if (!DOWNLOAD_KEY.test(key)) return;
  updateCounters(dir, (counters) => {
    counters.dl[key] = (Number(counters.dl[key]) || 0) + 1;
  });
}

// Two significant digits as plain text (0.043, 1.5, 23, 230), or null when it does not fit SPEED.
function twoDigits(value) {
  if (!(value > 0) || !Number.isFinite(value)) return null;
  const text = String(Number(value.toPrecision(2)));
  return SPEED.test(text) ? text : null;
}

function audioBucket(seconds) {
  const minutes = seconds / 60;
  return minutes < 5 ? 'lt5m' : minutes < 30 ? '5-30m' : minutes < 90 ? '30-90m' : 'ge90m';
}

function linesBucket(lines) {
  return lines < 100 ? 'lt100' : lines < 500 ? '100-500' : lines < 2000 ? '500-2000' : 'ge2000';
}

// Adds one 'a:b:c' entry unless the day already has MAX_RUNS of this kind.
function addRun(dir, kind, parts) {
  updateCounters(dir, (counters) => {
    if (counters[kind].length < MAX_RUNS) counters[kind].push(parts.join(':'));
  });
}

// One finished transcription: the model and device it really ran with, the spoken-language setting, and its speed.
function recordTranscription(dir, { model, device, language, audioSec, workSec }) {
  const lang = String(language || 'auto').toLowerCase();
  const speed = twoDigits(workSec / audioSec);
  if (!MODEL_ID.test(model || '') || !DEVICE.test(device || '') || !SPOKEN_LANG.test(lang) || !speed) return;
  addRun(dir, 'tr', [model, device, lang, audioBucket(audioSec), speed]);
}

// One finished translation: the engine kind (translationEngine; local with its model id and how many groups ran at once,
// "mt3-1.8b.x8"), how many subtitle lines and the seconds per line.
function recordTranslation(dir, { method, model, atOnce = 1, lines, workSec }) {
  const engine = translationEngine(method);
  const speed = twoDigits(workSec / lines);
  if (!TR_ENGINE.test(engine) || !(lines > 0) || !speed) return;
  if (engine === 'local' && !MODEL_ID.test(model || '')) return;
  addRun(dir, 'tl', [...(engine === 'local' ? [engine, `${model}.x${atOnce}`] : [engine]), linesBucket(lines), speed]);
}

// How close a time estimate came: tr-/tl- (transcription, translation) and w10, w25, w50 (within that %) or over.
function recordEstimate(dir, bucket) {
  if (!ESTIMATE_BUCKET.test(String(bucket))) return;
  updateCounters(dir, (counters) => {
    counters.est[bucket] = (Number(counters.est[bucket]) || 0) + 1;
  });
}

// userData while statistics are on, else null: nothing is recorded while they are off.
function statsDir(translator) {
  try {
    if (translator?.loadApiKeys?.()?.usageStats === false) return null;
    return require('electron').app?.getPath('userData') || null;
  } catch (_error) {
    return null;
  }
}

function translationEngine(selected) {
  const value = String(selected || '');
  if (!value || value === 'none') return 'none';
  if (value.startsWith('custom:')) return 'custom';
  return ENGINES[value] || (['local', 'deepl', 'gemini', 'claude', 'mymemory'].includes(value) ? value : 'none');
}

function gpuClass(vendorId, hasNvidia) {
  if (hasNvidia) return 'nvidia';
  const id = Number(vendorId);
  if (id === 0x1002 || id === 0x1022) return 'amd';
  if (id === 0x8086) return 'intel';
  if (id === 0x10de) return 'nvidia';
  return 'none';
}

// The query fields for the ping, and a commit() that resets the counters once the ping has gone through.
function collect(dir, settings, vendorId, hasNvidia, vramGB = null, computeCap = 0) {
  const counters = readCounters(dir);
  const codes = Object.entries(counters.codes)
    .slice(0, 8)
    .map(([code, count]) => `${code}:${count}`)
    .join(',');
  const gpu = gpuClass(vendorId, hasNvidia);
  const fields = { gpu, te: translationEngine(settings.selectedTranslation), ok: String(counters.ok) };
  const vram = gpu === 'nvidia' ? vramStep(vramGB) : null;
  if (vram) fields.vram = String(vram);
  const family = gpu === 'nvidia' ? gpuFamily(computeCap) : null;
  if (family) fields.gfam = family;
  if (/^[a-z0-9][a-z0-9.-]{0,39}$/.test(settings.selectedModel || '')) fields.sm = settings.selectedModel;
  if (fields.te === 'local' && /^[a-z0-9][a-z0-9.-]{0,39}$/.test(settings.localModelId || ''))
    fields.lm = settings.localModelId;
  if (codes) fields.cat = codes;
  if (counters.tr.length) fields.tr = counters.tr.slice(0, MAX_RUNS).join(',');
  if (counters.tl.length) fields.tl = counters.tl.slice(0, MAX_RUNS).join(',');
  const estimates = Object.entries(counters.est)
    .filter(([bucket, count]) => ESTIMATE_BUCKET.test(bucket) && Number.isInteger(count) && count > 0)
    .map(([bucket, count]) => `${bucket}:${count}`)
    .join(',');
  if (estimates) fields.est = estimates;
  const localModelFailures = Object.entries(counters.lmf)
    .filter(([key, count]) => /^[a-z0-9][a-z0-9.-]{0,39}:LOCAL_MODEL_[A-Z_]{1,12}$/.test(key) && count > 0)
    .slice(0, 8)
    .map(([key, count]) => `${key}:${count}`)
    .join(',');
  if (localModelFailures) fields.lmf = localModelFailures;
  const downloads = Object.entries(counters.dl)
    .filter(([key, count]) => DOWNLOAD_KEY.test(key) && Number.isInteger(count) && count > 0)
    .slice(0, 12)
    .map(([key, count]) => `${key}:${count}`)
    .join(',');
  if (downloads) fields.dl = downloads;
  if (counters.started) fields.started = String(counters.started);
  return { fields, commit: () => writeFileAtomic(path.join(dir, COUNTERS_FILE), JSON.stringify(emptyCounters())) };
}

module.exports = {
  recordJob,
  recordDownload,
  recordTranscription,
  recordTranslation,
  recordEstimate,
  statsDir,
  collect,
  gpuClass,
  gpuFamily,
  translationEngine,
  vramStep,
  twoDigits,
  readCounters,
};
