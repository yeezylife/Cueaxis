const fs = require('fs');
const path = require('path');
const { randomUUID } = require('crypto');
const C = require('../../shared/ipc-channels');
const {
  batchOutputOwner,
  batchPolicy,
  claimBatchOutput,
  outputDestination,
  releaseBatchOutputs,
  keepFileMode,
  writeFileAtomic,
} = require('../services/file-safety');
const localTranslator = require('../services/local-translator');
const { decodeSrtText } = require('../services/srt-cleanup');
const { isFatalTranslationError } = require('../services/translator');
const usageStats = require('../services/usage-stats');
const { TimeLeft, recordAccuracy } = require('../services/time-left');
const TARGET_LANG_RE = /^[a-z]{2,8}$/i;
// Source and target languages offered in the app. Only these are taken for a language suffix in an input name.
const APP_LANGS = new Set('ko en ja zh es fr de it pt ru hu ar pl uk tr fa'.split(' '));
const samePath = (a, b) => path.resolve(a).toLowerCase() === path.resolve(b).toLowerCase();
const isAbsoluteSrt = (value) =>
  typeof value === 'string' &&
  !value.includes('\0') &&
  path.isAbsolute(value) &&
  path.extname(value).toLowerCase() === '.srt';

// The renderer sends an absolute .srt input. playerPath, the transcript an extraction wrote (removed when "Also save the
// original subtitles" is off), is that input or, on a retry, sits next to the name.<lang>.srt (or name.<lang> (n).srt)
// the transcript moved to: a request can never point the removal at another file.
function isSubtitleRequest(filePath, playerPath) {
  if (!isAbsoluteSrt(filePath)) return false;
  if (playerPath == null || samePath(filePath, playerPath)) return true;
  if (!isAbsoluteSrt(playerPath) || !samePath(path.dirname(filePath), path.dirname(playerPath))) return false;
  const base = path.basename(playerPath, path.extname(playerPath)).toLowerCase();
  const name = path.basename(filePath).toLowerCase();
  return name.startsWith(`${base}.`) && /^\.[a-z]{2,8}(?: \(\d+\))?\.srt$/.test(name.slice(base.length));
}

// Players load name.srt and list name.<lang>.srt as a language track. Video runs name every file after the
// transcript the extraction wrote (playerPath); an SRT input drops a known .<lang> suffix (movie.en.srt -> movie).
function subtitleBase(filePath, playerPath) {
  const name = playerPath || filePath;
  const base = name.slice(0, name.length - path.extname(name).length);
  const lang = path.extname(base).slice(1).toLowerCase();
  return !playerPath && APP_LANGS.has(lang) ? base.slice(0, -lang.length - 1) : base;
}

// destination: where the translation into lang goes. transcriptDestination: set when this translation takes the
// transcript's name (name.srt) and the transcript moves to name.<source>.srt. Until that translation is saved
// the transcript keeps its name, so a failed run still leaves name.srt.
function subtitleDestinations(filePath, lang, outputOptions, { playerPath, playerLang, transcriptLang } = {}) {
  const base = subtitleBase(filePath, playerPath);
  let destination = outputDestination(`${base}.srt`, outputOptions, `.${lang}`);
  // Never write over the input: name.ko.srt translated to Korean becomes name.ko.ko.srt.
  if (samePath(destination.path, filePath)) destination = outputDestination(filePath, outputOptions, `.${lang}`);
  const takesTranscriptName = lang === playerLang && transcriptLang && playerPath && samePath(filePath, playerPath);
  const directory = path.dirname(filePath);
  const transcriptDestination = takesTranscriptName
    ? outputDestination(`${base}.srt`, { ...outputOptions, directory }, `.${transcriptLang}`)
    : null;
  return { destination, transcriptDestination };
}

// The writing system of each language the app offers, to tell which of them a subtitle file can hold.
const LANG_WRITING_SYSTEM = {
  ko: 'Hangul',
  ja: 'Kana',
  zh: 'Han',
  ru: 'Cyrillic',
  uk: 'Cyrillic',
  ar: 'Arabic',
  fa: 'Arabic',
  ...Object.fromEntries('en es fr de it pt hu pl tr'.split(' ').map((lang) => [lang, 'Latin'])),
};

// The text lines of an SRT, without cue numbers, timings and tags. Throws when the file cannot be decoded.
function subtitleTextLines(filePath) {
  return decodeSrtText(fs.readFileSync(filePath))
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .map((line) => line.replace(/<[^>]*>|\{\\[^}]*\}/g, '').trim())
    .filter((line) => line && !/^\d+$/.test(line) && !line.includes('-->'))
    .join('\n');
}

// The script most letters of the text are written in, null without letters. Japanese mixes Han with kana: Han and
// kana count together, and the text is Japanese (Kana) when at least a tenth of them are kana.
function writingSystem(text) {
  const count = (pattern) => text.match(pattern)?.length || 0;
  const kana = count(/[\p{Script=Hiragana}\p{Script=Katakana}]/gu);
  const counts = {
    Hangul: count(/\p{Script=Hangul}/gu),
    Han: kana + count(/\p{Script=Han}/gu),
    Cyrillic: count(/\p{Script=Cyrillic}/gu),
    Arabic: count(/\p{Script=Arabic}/gu),
    Thai: count(/\p{Script=Thai}/gu),
    Hebrew: count(/\p{Script=Hebrew}/gu),
    Devanagari: count(/\p{Script=Devanagari}/gu),
    Greek: count(/\p{Script=Greek}/gu),
    Latin: count(/\p{Script=Latin}/gu),
  };
  const [system, letters] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  if (!letters) return null;
  return system === 'Han' && kana * 10 >= letters ? 'Kana' : system;
}

// "Skip if it exists" on a finished video: playerPath is the name.srt it already has, filePath its original subtitles
// name.<spokenLang>.srt. Each language is either there already (existing: its file, the original for the spoken
// language), missing (translated from the original), or left out (undecided). name.srt can hold the first target of
// an earlier run: unless it has the original's text, the missing languages written in its script could be it. With one
// such language name.srt counts as that one; with several (or a name.srt that cannot be read) none of them is made,
// so a language is never made twice.
function planAddedLanguages(filePath, playerPath, langs, spokenLang, outputOptions) {
  const existing = {};
  const missing = [];
  if (!fs.existsSync(filePath)) return { originalMissing: true, existing, missing, undecided: [] };
  for (const lang of langs) {
    if (lang === spokenLang) existing[lang] = filePath;
    else {
      const { destination } = subtitleDestinations(filePath, lang, outputOptions, { playerPath });
      if (fs.existsSync(destination.path)) existing[lang] = destination.path;
      else missing.push(lang);
    }
  }
  if (!missing.length) return { originalMissing: false, existing, missing, undecided: [] };
  const textOf = (file) => {
    try {
      return subtitleTextLines(file);
    } catch (_error) {
      return null;
    }
  };
  const held = textOf(playerPath);
  const system = held === null ? null : writingSystem(held);
  const candidates =
    held === null
      ? missing
      : held === textOf(filePath)
        ? []
        : missing.filter((lang) => system && LANG_WRITING_SYSTEM[lang] === system);
  const decided = candidates.length === 1 && held !== null;
  if (decided) existing[candidates[0]] = playerPath;
  return {
    originalMissing: false,
    existing,
    missing: missing.filter((lang) => !candidates.includes(lang)),
    undecided: decided ? [] : candidates,
    // The language name.srt was taken to be: told in the log, since no file of its own is made for it.
    assumed: decided ? candidates[0] : null,
  };
}

function registerTranslationHandlers(ipcMain, translator) {
  // Finish cancellation before resetting the shared translator for an immediate retry.
  let pending = Promise.resolve();
  ipcMain.handle(C.TRANSLATE_SUBTITLE, (event, payload) => {
    const epoch = translator._abortEpoch || 0;
    const job = pending.then(() => translate(event, payload, epoch));
    pending = job.catch(() => {});
    return job;
  });

  async function translate(
    event,
    {
      filePath,
      method,
      targetLang,
      targetLangs,
      sourceLang,
      spokenLang,
      device,
      localModelId,
      sessionId,
      batchId,
      batchInputs,
      outputOptions,
      playerPath,
      playerLang,
      transcriptLang,
      removeOriginal,
      addLanguages,
    },
    epoch
  ) {
    const outputPaths = [];
    const failedLangs = [];
    const skippedLangs = [];
    const unsupportedLangs = [];
    const outputs = {};
    const errors = {}; // the reason each failed language failed, shown to the user
    const untranslatedLines = {}; // lines a saved language kept in the source language because translating them failed
    const unchangedLangs = []; // saved languages the subtitles already were in: their text is the transcript's
    const failures = {};
    let langs = [];
    // Languages without a saved file: a retry after a stop or a fatal error translates these, not only failedLangs.
    const pendingLangs = () => langs.filter((lang) => !Object.hasOwn(outputs, lang));
    let transcriptPath = null; // where the transcript moved to, so a retry reads it from there
    let sourceEncoding = null; // the legacy code page the input was read in (the log says so), null for UTF-8/16
    let originalMissing = null; // addLanguages: the original subtitles that are not there (nothing is added)
    let undecidedLangs = []; // addLanguages: languages name.srt could hold, left out
    let assumedLang = null; // addLanguages: the one language name.srt was taken to be
    let nothingToAdd = false; // addLanguages with no language to translate: no progress events are sent
    const send = (payload) => {
      if (!event.sender.isDestroyed()) event.sender.send(C.TRANSLATION_PROGRESS, { ...payload, sessionId });
    };
    try {
      // A Stop while this request waited (another translation, or the NVIDIA pack installation in index.js) cancels it.
      if ((translator._abortEpoch || 0) !== epoch || event.stoppedSinceRequest?.() === true)
        throw new Error('ABORTED: Translation stopped by user');
      translator.resetAbort();
      langs = (Array.isArray(targetLangs) && targetLangs.length ? targetLangs : [targetLang])
        .map((lang) => (typeof lang === 'string' ? lang.trim() : ''))
        .filter(Boolean);
      langs = [...new Set(langs.length ? langs : ['ko'])];
      if (
        [...langs, playerLang || 'ko', transcriptLang || 'ko', spokenLang || 'ko'].some(
          (lang) => !TARGET_LANG_RE.test(lang)
        )
      )
        throw new Error('Invalid target language code');
      if (!isSubtitleRequest(filePath, playerPath)) throw new Error('Invalid subtitle path');
      // Adding languages reads exactly name.<spokenLang>.srt next to the video's name.srt and writes beside them only
      // with "Skip": nothing there is moved, replaced or removed.
      if (addLanguages === true) {
        const playerBase = playerPath?.slice(0, playerPath.length - path.extname(playerPath).length);
        if (!spokenLang || !playerPath || !samePath(filePath, `${playerBase}.${spokenLang}.srt`))
          throw new Error('Invalid subtitle path');
        outputOptions = { directory: path.dirname(playerPath), policy: 'skip' };
      }
      releaseBatchOutputs(batchId, batchInputs);
      // The input these files belong to in this batch: the video whose transcript this is, else the SRT itself.
      const owner = batchOutputOwner(batchId, playerPath || filePath) ?? (playerPath || filePath);
      const claim = (saved) => claimBatchOutput(batchId, owner, saved);
      if (addLanguages === true) {
        const plan = planAddedLanguages(filePath, playerPath, langs, spokenLang, outputOptions);
        for (const [lang, existingPath] of Object.entries(plan.existing)) {
          skippedLangs.push(lang);
          outputs[lang] = existingPath;
          claim(existingPath);
        }
        if (plan.originalMissing) originalMissing = filePath;
        undecidedLangs = plan.undecided;
        assumedLang = plan.assumed || null;
        langs = plan.missing;
        nothingToAdd = !langs.length;
      }
      translator.setCurrentFile(filePath);
      translator.localDevice = device === 'cpu' || device === 'vulkan' ? device : 'auto';
      translator.localModelId = localTranslator.resolveModelId(localModelId);
      const settings = translator.loadApiKeys?.() || {};
      const timeLeft = settings.showTimeLeft !== false ? new TimeLeft('translation') : null;
      if (!nothingToAdd) send({ stage: 'starting' });
      for (let index = 0; index < langs.length; index++) {
        const lang = langs[index];
        if (translator._aborted) throw new Error('ABORTED: Translation stopped by user');
        try {
          const { destination, transcriptDestination } = subtitleDestinations(filePath, lang, outputOptions, {
            playerPath,
            playerLang,
            transcriptLang,
          });
          // Another input of this batch with the same name already wrote one of these paths: never over it.
          destination.policy = batchPolicy(batchId, owner, destination.path, destination.policy);
          if (transcriptDestination)
            destination.policy = batchPolicy(batchId, owner, transcriptDestination.path, destination.policy);
          const swap =
            !!transcriptDestination && !(destination.policy === 'skip' && fs.existsSync(transcriptDestination.path));
          if (!swap && destination.policy === 'skip' && fs.existsSync(destination.path)) {
            skippedLangs.push(lang);
            outputs[lang] = destination.path;
            claim(destination.path);
            continue;
          }
          // The subtitles are already in this language: they are saved under its name instead of being sent to the
          // engine, which would only echo them (and then fail the language as untranslated).
          if (spokenLang && lang === spokenLang) {
            // An input already named for this language (movie.en.srt to English) is that file: no movie.en.en.srt copy.
            // It is listed as saved, which also keeps "Also save the original subtitles" off from removing it.
            if (path.basename(filePath).toLowerCase().endsWith(`.${lang.toLowerCase()}.srt`)) {
              outputPaths.push(filePath);
              outputs[lang] = filePath;
              continue;
            }
            const copied = writeFileAtomic(destination.path, fs.readFileSync(filePath), destination.policy, {
              subtitle: true,
            });
            if (copied) outputPaths.push(copied);
            else skippedLangs.push(lang);
            outputs[lang] = copied || destination.path;
            claim(outputs[lang]);
            continue;
          }
          const target = swap ? path.join(path.dirname(filePath), `.wst-${randomUUID()}.srt`) : destination.path;
          let result;
          // For the usage numbers: the line count and start of the translating stage (after reading and cleanup). A
          // local model that is not installed yet would count its download, so that run is not measured.
          const measured = method !== 'local' || localTranslator.isModelInstalled(translator.localModelId);
          let work = null;
          localTranslator.takeParallelCount(); // counts this file only
          try {
            result = await translator.translateSRTFile(
              filePath,
              target,
              method,
              lang,
              (progress) => {
                if (!work && progress?.stage === 'translating' && progress.total > 0)
                  work = { lines: progress.total, startedAt: Date.now() };
                const within = progress?.total ? progress.current / progress.total : 0;
                const timeLeftMs = timeLeft?.progress((index + within) / langs.length);
                send({
                  stage: progress?.stage || 'translating',
                  current: progress?.current,
                  total: progress?.total,
                  progress: Math.round(((index + within) / langs.length) * 100),
                  currentText: progress?.text,
                  lang,
                  langIndex: index + 1,
                  langTotal: langs.length,
                  timeLeftMs: timeLeftMs ?? null,
                });
              },
              sourceLang,
              { policy: swap ? 'overwrite' : destination.policy, spokenLang }
            );
            if (translator._aborted) throw new Error('ABORTED: Translation stopped by user');
            if (measured && work)
              usageStats.recordTranslation(usageStats.statsDir(translator), {
                method,
                model: translator.localModelId,
                atOnce: localTranslator.takeParallelCount(),
                lines: work.lines,
                workSec: (Date.now() - work.startedAt) / 1000,
              });
            if (translator.untranslatedLines > 0) untranslatedLines[lang] = translator.untranslatedLines;
            if (translator.alreadyInTargetLanguage) unchangedLangs.push(lang);
            sourceEncoding = translator.sourceEncoding || sourceEncoding;
            if (swap) {
              // Copy the transcript first: name.srt is replaced only once its text is safe under the new name.
              // A transcript that is removed at the end ("Also save the original" off) never takes the place of an
              // existing file, whatever the policy: it goes to name.<lang> (1).srt and the user's file stays as it is.
              const movePolicy =
                removeOriginal === true && destination.policy === 'overwrite' ? 'rename' : destination.policy;
              const previous =
                movePolicy === 'overwrite' && fs.existsSync(transcriptDestination.path)
                  ? fs.readFileSync(transcriptDestination.path)
                  : null;
              const moved = writeFileAtomic(transcriptDestination.path, fs.readFileSync(filePath), movePolicy, {
                subtitle: true,
              });
              if (moved) {
                try {
                  keepFileMode(filePath, target);
                  fs.renameSync(target, filePath);
                } catch (error) {
                  // name.srt is held open (a player): it still has the transcript, so undo the copy for a clean retry.
                  if (previous) writeFileAtomic(moved, previous, 'overwrite', { subtitle: true });
                  else fs.rmSync(moved, { force: true });
                  throw error;
                }
                result = filePath;
                transcriptPath = filePath = moved;
                claim(moved);
              } else {
                // Skip policy and the transcript's new name appeared meanwhile: keep name.srt, save as name.<lang>.srt.
                result = writeFileAtomic(destination.path, fs.readFileSync(target), destination.policy, {
                  subtitle: true,
                });
              }
            }
          } finally {
            if (swap) fs.rmSync(target, { force: true });
          }
          if (translator._aborted) throw new Error('ABORTED: Translation stopped by user');
          if (result) {
            outputPaths.push(result);
            outputs[lang] = result;
          } else {
            skippedLangs.push(lang);
            outputs[lang] = destination.path;
          }
          claim(outputs[lang]);
        } catch (error) {
          // The local model download this job waited for was cancelled on the Models page: the job stops as with Stop,
          // instead of downloading the model again for the next language.
          const downloadCancelled = method === 'local' && /^(?:Download )?cancell?ed$/i.test(String(error?.message));
          if (translator._aborted || downloadCancelled || String(error?.message || '').includes('ABORTED'))
            throw new Error('ABORTED: Translation stopped by user');
          // Same source for every language: no dialogue, or a file that is not UTF-8/UTF-16 text.
          if (/^(?:NO_DIALOGUE|SRT_ENCODING)\b/.test(String(error?.message || ''))) throw error;
          console.error(`[Translate] Language ${lang} failed: ${error.message}`);
          failedLangs.push(lang);
          errors[lang] = String(error?.message || error);
          failures[lang] = error;
          if (String(error?.message || '').startsWith('LOCAL_UNSUPPORTED_LANGUAGE')) unsupportedLangs.push(lang);
          // A rejected key, no connection, a used-up quota or a local model that cannot run fails every other
          // language the same way: stop with that reason instead of repeating it.
          if (isFatalTranslationError(error)) throw error;
        }
      }
      translator.clearFileCache();
      if (!outputPaths.length && !skippedLangs.length && !nothingToAdd) {
        if (unsupportedLangs.length === failedLangs.length)
          throw new Error(`LOCAL_UNSUPPORTED_LANGUAGE: ${unsupportedLangs.join(', ')}`);
        // One language: its own error, so the app can explain it. Several: the first reason goes along.
        if (failedLangs.length === 1) throw failures[failedLangs[0]];
        throw new Error(
          `All target languages failed: ${failedLangs.join(', ')} (${failedLangs[0]}: ${errors[failedLangs[0]]})`
        );
      }
      // "Also save the original subtitles" off: the transcript this run wrote goes once every language is saved.
      // Never on a failed or partial run, and never when the transcript is itself one of the saved files.
      let originalRemoved = false;
      if (
        removeOriginal === true &&
        playerPath &&
        addLanguages !== true &&
        !failedLangs.length &&
        outputPaths.length &&
        !outputPaths.some((saved) => samePath(saved, filePath))
      ) {
        try {
          fs.rmSync(filePath, { force: true });
          originalRemoved = true;
        } catch (error) {
          console.warn(`[Translate] Could not remove the original subtitles: ${error.message}`);
        }
      }
      const result = {
        success: true,
        originalRemoved,
        outputPath: outputPaths[0] || Object.values(outputs)[0],
        outputPaths,
        outputs,
        failedLangs,
        errors,
        untranslatedLines,
        unchangedLangs,
        sourceEncoding,
        pendingLangs: pendingLangs(),
        unsupportedLangs,
        skippedLangs,
        partial: failedLangs.length > 0,
        skipped: !outputPaths.length && !failedLangs.length,
        transcriptPath,
        originalMissing,
        undecidedLangs,
        assumedLang,
        nothingToAdd,
      };
      recordAccuracy(timeLeft, {
        userDataDir: require('electron').app?.getPath('userData'),
        statsOn: settings.usageStats === true,
        log: (line) => !event.sender.isDestroyed() && event.sender.send(C.OUTPUT_UPDATE, line),
      });
      if (!nothingToAdd) send({ stage: 'completed', progress: 100, ...result });
      return result;
    } catch (error) {
      try {
        translator.clearFileCache();
      } catch (_error) {}
      const userStopped = String(error?.message || '').includes('ABORTED');
      const message = userStopped ? 'Stopped by user' : error.message;
      const result = {
        success: false,
        error: message,
        userStopped,
        outputPaths,
        outputs,
        failedLangs,
        errors,
        sourceEncoding,
        pendingLangs: pendingLangs(),
        skippedLangs,
        transcriptPath,
        undecidedLangs,
        assumedLang,
      };
      send({ stage: 'error', errorMessage: message, ...result });
      return result;
    }
  }
}
module.exports = { registerTranslationHandlers };
