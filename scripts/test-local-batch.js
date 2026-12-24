'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { createRequire } = require('module');

const MiB = 1024 ** 2;
const translated = (text) => `번역문 ${[...text].reduce((sum, char) => sum + char.charCodeAt(0), 0)}`;

function fixture(options = {}) {
  const filename = path.join(__dirname, '../src/main/services/local-translator.js');
  const source = fs
    .readFileSync(filename, 'utf8')
    .replaceAll("await import('node-llama-cpp')", "require('node-llama-cpp')");
  const realRequire = createRequire(filename);
  const state = {
    active: 0,
    maxActive: 0,
    loads: [],
    contexts: new Set(),
    // Parallel workers: sequences of the live contexts.
    warmups: 0,
    get workers() {
      return [...this.contexts].reduce((sum, context) => sum + context.totalSequences, 0);
    },
    attempts: 0,
    starts: [],
    unsafeDisposals: 0,
    notices: [],
    fallbacks: [],
    prompts: [],
    promptOptions: [],
    systemPrompts: [],
    maxTokens: [],
    smiCalls: [],
  };
  const native = {
    async getLlama({ gpu }) {
      const cpu = gpu === false;
      return {
        gpu: cpu ? false : options.backend || 'cuda',
        vramPaddingSize: 491 * MiB,
        async setVramCap(bytes) {
          state.vramCap = bytes;
        },
        async dispose() {},
        async getVramState() {
          if (options.queryFailure) throw new Error('VRAM query failed');
          return { free: options.free ?? (options.lowMemory ? 128 * MiB : 2048 * MiB) };
        },
        async loadModel(loadOptions) {
          state.loads.push(cpu ? 'cpu' : 'gpu');
          state.capAtLoad = state.vramCap;
          // Qwen3-Ja2Zh runs a 1024 context (one cue at a time); Hy-MT3 keeps 2048.
          state.expectedContextSize = /qwen3-4b-ja2zh/.test(loadOptions.modelPath) ? 1024 : 2048;
          if (loadOptions.gpuLayers?.fitContext)
            assert.strictEqual(
              loadOptions.gpuLayers.fitContext.contextSize,
              state.expectedContextSize,
              'GPU layers budget the context the model will actually open'
            );
          // node-llama-cpp 3.22 defaults this to "auto"; the evals were measured with it off.
          assert.strictEqual(loadOptions.defaultContextFlashAttention, false, 'pin flash attention off');
          return {
            gpuLayers: cpu ? 0 : options.partial ? 12 : 33,
            tokenizer: {},
            tokens: { shouldPrependBosToken: !!options.bos },
            fileInsights: {
              totalLayers: 33,
              estimateContextResourceRequirements({ contextSize, flashAttention, sequences }) {
                assert.strictEqual(contextSize, state.expectedContextSize, 'the estimate sizes the real context');
                assert.strictEqual(typeof flashAttention, 'boolean', 'the V1 estimator reads "auto" as enabled');
                if (options.estimateFailure) throw new Error('Unknown model architecture');
                return { gpuVram: options.contextVram ?? sequences * 64 * MiB, cpuRam: 32 * MiB };
              },
            },
            async dispose() {
              if (state.active) state.unsafeDisposals++;
              assert.strictEqual(state.active, 0, 'model must outlive all evaluations');
            },
            async createContext({
              sequences = 1,
              contextSize,
              flashAttention,
              createSignal,
              ignoreMemorySafetyChecks,
            }) {
              state.attempts++;
              // `singleCheckFailure`: another program took the memory; the library's check refuses, the card still has room.
              if (options.singleCheckFailure && sequences === 1 && !ignoreMemorySafetyChecks)
                throw new Error('A context size of 2048 is too large for the available VRAM');
              assert.strictEqual(
                contextSize,
                state.expectedContextSize,
                'each sequence keeps the model context size (node-llama-cpp sizes it per sequence)'
              );
              assert.strictEqual(Boolean(flashAttention), sequences > 1, 'flash attention only for batched sequences');
              if (options.waitForAllocationAbort && sequences > 1) {
                await new Promise((_resolve, reject) =>
                  createSignal.addEventListener('abort', () => reject(createSignal.reason), { once: true })
                );
              }
              if ((options.allocationFailure || options.allocationError) && sequences > 1) {
                throw new Error(options.allocationError || 'Insufficient memory for context');
              }
              // `driverRefuses`: the graphics driver refuses every context, which the library reports only in these words.
              if (options.driverRefuses && !cpu) throw new Error('Failed to create context');
              let assigned = 0;
              const context = {
                id: state.attempts,
                batchSize: 512,
                flashAttention: options.flashAttention ?? false,
                totalSequences: sequences,
                getSequence() {
                  assert.ok(assigned < sequences, 'no more sequences than the context was created with');
                  return { id: context.id * 100 + assigned++, busy: false };
                },
                async dispose() {
                  if (state.active) state.unsafeDisposals++;
                  assert.strictEqual(state.active, 0, 'drain every evaluation before disposing contexts');
                  state.contexts.delete(context);
                },
              };
              state.contexts.add(context);
              return context;
            },
          };
        },
      };
    },
    LlamaChatSession: class {
      constructor({ contextSequence, systemPrompt }) {
        this.sequence = contextSequence;
        this.systemPrompt = systemPrompt;
        state.systemPrompts.push(systemPrompt);
      }
      resetChatHistory() {
        assert.strictEqual(this.sequence.busy, false, 'never reset a running prompt');
      }
      // Qwen counts its exact input tokens through the session's chat wrapper; without
      // `exactInputTokens` the fake has none and production falls back to its estimate.
      get chatWrapper() {
        if (options.exactInputTokens == null) return undefined;
        return {
          generateContextState: () => ({
            contextText: {
              tokenize: () =>
                new Array(
                  Array.isArray(options.exactInputTokens) ? options.exactInputTokens.shift() : options.exactInputTokens
                ),
            },
          }),
        };
      }
      // Qwen asks with meta so a maxTokens truncation is recognised; `stopReason` injects one
      // (an array is consumed one per ask, for truncate-then-succeed).
      async promptWithMeta(prompt, promptOptions) {
        const responseText = await this.prompt(prompt, promptOptions);
        const stopReason = Array.isArray(options.stopReason) ? options.stopReason.shift() : options.stopReason;
        return { responseText, stopReason: stopReason || 'eogToken' };
      }
      async prompt(prompt, promptOptions) {
        const { signal, maxTokens } = promptOptions;
        state.promptOptions.push(promptOptions);
        const context = this.sequence;
        assert.strictEqual(context.busy, false);
        context.busy = true;
        state.active++;
        state.maxActive = Math.max(state.maxActive, state.active);
        // A session with a system prompt is Qwen3-Ja2Zh: the user message is the bare cue.
        let text = this.systemPrompt
          ? prompt
          : prompt.includes('[Source Text]\n')
            ? prompt.split('[Source Text]\n')[1]
            : prompt.slice(prompt.indexOf('\n\n') + 2);
        // A custom Hy-MT3 template puts the app's delimiter rule between the instruction and the
        // cue block, so a group prompt's cues are its last blank-line-separated block.
        if (!this.systemPrompt && /delimiters|分隔符/.test(prompt)) text = prompt.split('\n\n').pop();
        // `parallelErrorAt`: the n-th prompt of the job from which several sequences fail (0: the warm-up).
        const parallelFails =
          options.parallelError && state.workers > 1 && state.starts.length >= options.parallelErrorAt;
        if ((text === 'Hello.' || text === 'こんにちは。') && maxTokens === 8) {
          state.active--;
          context.busy = false;
          state.warmups++;
          if (parallelFails) throw new Error(options.parallelError);
          if (options.warmFailure) throw new Error('CUDA OOM');
          return '안녕';
        }
        state.starts.push(text);
        state.prompts.push(prompt);
        state.maxTokens.push(maxTokens);
        try {
          if (options.waitForAbort) {
            await new Promise((_resolve, reject) => {
              if (signal.aborted) reject(signal.reason);
              else signal.addEventListener('abort', () => reject(signal.reason), { once: true });
            });
          } else {
            await new Promise((resolve) => setTimeout(resolve, context.id % 4 === 1 ? 5 : 1));
          }
          if (parallelFails) throw new Error(options.parallelError);
          // `stall(text, n)`: the n-th prompt for this source outlasts the prompt timeout (a GPU stall).
          if (options.stall?.(text, state.starts.filter((start) => start === text).length)) {
            throw new Error('LOCAL_TIMEOUT: local model operation exceeded 180000ms');
          }
          if (options.promptFailure && state.workers > 1) throw new Error('CUDA OOM');
          if (options.mixedFailure && state.workers > 1) {
            throw new Error(context.id % 2 ? 'LOCAL_UNTRANSLATED: test' : 'Unexpected native failure');
          }
          if (options.genericFailure) throw new Error('Unexpected native failure');
          if (options.echo) return text;
          if (options.leftover) return text === '関西' ? '간사이.' : `${translated(text)} 関西`;
          // 1.8B: a sound left half in kana ('카ンドー'), and the kana alone comes back unchanged.
          if (options.kanaLeftover) return text === 'ンドー' ? 'ンドー' : `카ンドー ${translated(text)}`;
          // `answers`: what the model says for a cue alone and in a group; `groupAnswers`: only in a group.
          if (!prompt.includes('delimiters') && !prompt.includes('分隔符'))
            return options.answers?.[text] ?? translated(text);
          if (options.groupTimeout) throw new Error('LOCAL_TIMEOUT: local model operation exceeded 180000ms');
          // A repetition loop runs until the token cap (one character per token here).
          if (options.runaway) return `${translated(text.split(' | ')[0])} | ${'아'.repeat(maxTokens)}`;
          const parts = text.split(' | ');
          // Output as long as its source, so only a moved delimiter changes a part's length share.
          const sized = parts.map((part) => '말'.repeat(part.length));
          if (options.proportional) return sized.join(' | ');
          if (options.swap) return [sized[0], sized[2], sized[1], sized[3]].join(' | ');
          if (options.split) {
            const half = sized[2].length >> 1;
            return [sized[0] + sized[1], sized[2].slice(0, half), sized[2].slice(half), sized[3]].join(' | ');
          }
          if (options.drift) return translated(text); // delimiters lost
          if (options.residue) return parts.map((part) => `${translated(part)}の`).join(' | ');
          if (options.fullwidth) return parts.map(translated).join(' ｜ ');
          if (options.leak) return `Keep the delimiters.\n\n${parts.map(translated).join(' | ')}`;
          if (options.inlineLeak) return `Keep the delimiters.\n${parts.map(translated).join(' | ')}`;
          // 7B ja→ko: 'はい' came back as the particle '은' alone.
          if (options.loneParticle) return ['은', ...parts.slice(1).map(translated)].join(' | ');
          // The style instruction translated back into Korean instead of one cue's text.
          if (options.styleEcho)
            return ['드라마 자막처럼 자연스러운 구어체로', ...parts.slice(1).map(translated)].join(' | ');
          // 1.8B ja→ko: a part came back as the instruction itself, every other check passed.
          if (options.instructionEcho)
            return ['모두들 정확히 같은 구분 기호를 유지해야 해요', ...parts.slice(1).map(translated)].join(' | ');
          return parts
            .map((part) => options.groupAnswers?.[part] ?? options.answers?.[part] ?? translated(part))
            .join(' | ');
        } finally {
          state.active--;
          context.busy = false;
        }
      }
    },
  };
  const context = vm.createContext({
    module: { exports: {} },
    __dirname: path.dirname(filename),
    // `smi` runs the module as on Windows with a scripted nvidia-smi answer (a string, or an Error);
    // without it the module must not see the host platform, or a Windows host would call the real nvidia-smi.
    process: Object.create(process, {
      platform: { value: options.smi === undefined ? 'linux' : 'win32' },
      env: { value: { ...process.env, SystemRoot: 'C:\\Windows', WST_LOCAL_STYLE: options.style } },
    }),
    console: { log() {}, warn() {} },
    setTimeout,
    clearTimeout,
    AbortController,
    performance,
    require(name) {
      if (name === './error-logger')
        return {
          logError(scope, message, error) {
            state.fallbacks.push({ scope, message, error });
            options.logger?.logError(scope, message, error);
          },
        };
      if (name === 'node-llama-cpp') return native;
      if (name === 'electron') return { app: { getPath: () => '/fixture' } };
      if (name === 'child_process')
        return {
          execFile(file, args, _options, callback) {
            state.smiCalls.push([file, ...args]);
            if (options.smi instanceof Error) callback(options.smi);
            else callback(null, { stdout: options.smi, stderr: '' });
          },
        };
      if (name === 'os') return { ...realRequire(name), freemem: () => (options.lowRam ? 128 * MiB : 4096 * MiB) };
      return realRequire(name);
    },
  });
  vm.runInContext(source, context);
  vm.runInContext(
    'ensureModelIntegrity = async () => {}; isModelInstalled = () => true; _maybeCleanupLegacy = () => {};',
    context
  );
  const api = context.module.exports;
  api.setMainWindow({
    isDestroyed: () => false,
    webContents: { send: (_channel, notice) => state.notices.push(notice) },
  });
  return { api, state, context };
}

// Resource tests count one prompt per cue, so they opt out of cue grouping.
async function collect(api, texts, device = 'auto', concurrency, groupSize = 1) {
  const results = [];
  for await (const result of api.translateLocalBatch(texts, 'ko', device, 'mt3-1.8b', concurrency, groupSize)) {
    results.push(result);
  }
  return results;
}

async function until(predicate) {
  const deadline = Date.now() + 2000;
  while (!predicate()) {
    assert.ok(Date.now() < deadline, 'fixture did not reach its expected state');
    await new Promise((resolve) => setImmediate(resolve));
  }
}

async function runLocalBatchTests() {
  const texts = Array.from({ length: 32 }, (_, index) => `sentence number ${index}`);
  // Automatic: the run info names the count, and says when the card could not take the full 8 (the run panel shows it).
  for (const [options, count, run] of [
    [{}, 32, 'workers=8,'],
    [{ free: 6 * 1024 * MiB }, 32, 'workers=16,'], // a card with memory to spare
    [{ free: 768 * MiB }, 32, 'workers=4 (reduced),'],
    [{ lowMemory: true }, 32, 'workers=1 (reduced),'],
    [{}, 8, 'workers=1,'], // a short file is not a memory shortage
    [{ backend: 'vulkan' }, 32, 'workers=1,'],
  ]) {
    const { api, state } = fixture(options);
    await collect(api, texts.slice(0, count));
    assert.ok(
      state.notices.some((n) => n.includes(run)),
      `${JSON.stringify(options)} ${count}: ${state.notices.join('|')}`
    );
    await api.unloadModel();
  }
  // Qwen3-Ja2Zh parallel cap: default 4 even on a card with memory to spare, the setting raises or
  // lowers it, an invalid value falls back to 4, and hitting the cap is not "reduced".
  for (const [cap, run] of [
    [undefined, 'workers=4,'],
    [2, 'workers=2,'],
    [16, 'workers=16,'],
    [1, 'workers=1,'],
    [3, 'workers=4,'],
  ]) {
    const { api, state } = fixture({ free: 6 * 1024 * MiB });
    const results = [];
    for await (const result of api.translateLocalBatch(texts, 'zh', 'auto', 'qwen3-4b-ja2zh-q4', undefined, undefined, {
      sourceLang: 'ja',
      ...(cap === undefined ? {} : { qwenMaxSequences: cap }),
    })) {
      results.push(result);
    }
    assert.strictEqual(results.length, texts.length);
    assert.ok(
      state.notices.some((n) => n.includes(run)),
      `qwen cap ${cap}: ${state.notices.join('|')}`
    );
    await api.unloadModel();
  }
  for (const [options, expected] of [
    [{}, 4],
    [{ device: 'cpu' }, 1],
    [{ partial: true }, 1],
    [{ backend: 'vulkan' }, 1],
    [{ lowMemory: true }, 1],
    [{ lowRam: true }, 1],
    [{ queryFailure: true }, 1],
    [{ estimateFailure: true }, 1],
    [{ contextVram: NaN }, 1],
    [{ concurrency: 1 }, 1],
    [{ free: 640 * MiB }, 2], // tight VRAM steps down to 2 before 1
    [{ free: 768 * MiB }, 4],
    [{ concurrency: 8 }, 8],
  ]) {
    const { api, state } = fixture(options);
    const results = await collect(api, texts, options.device, options.concurrency ?? 4);
    assert.deepStrictEqual(
      results.map((r) => r.index),
      texts.map((_, index) => index)
    );
    assert.deepStrictEqual(
      results.map((r) => r.translation),
      texts.map(translated)
    );
    assert.strictEqual(state.maxActive, expected, JSON.stringify(options));
    assert.strictEqual(state.loads.length, 1, 'share one model, not one model per request');
    assert.strictEqual(state.fallbacks.length, 0, 'normal resource admission is not a runtime failure');
    assert.ok(
      state.notices.some((n) => n.includes(`workers=${expected}`)),
      'show actual concurrency'
    );
    assert.ok(
      state.notices.some((n) => n.includes('seconds=')),
      'show elapsed time'
    );
    await api.unloadModel();
    assert.strictEqual(state.workers, 0);
  }
  // The count follows the free memory; a job under 16 prompts stays one at a time.
  for (const count of [15, 16, 50, 512])
    for (const [options, expected] of [
      [{}, 8],
      [{ free: 5120 * MiB }, 16], // 16 need 1 GiB and leave 4 GiB
      [{ free: 5119 * MiB }, 8],
      [{ free: 1023 * MiB }, 4], // 8 need 512 MiB plus the 512 MiB reserve here
      [{ free: 767 * MiB }, 2], // 4 need 256 MiB plus the reserve; 2 fit
      [{ free: 639 * MiB }, 1], // 2 need 128 MiB plus the 512 MiB reserve
      [{ device: 'cpu' }, 1],
      [{ backend: 'vulkan' }, 1],
    ]) {
      const { api, state } = fixture(options);
      const long = Array.from({ length: count }, (_, i) => `Sample ${i} ${'word '.repeat(i % 10)}`);
      const results = await collect(api, long, options.device);
      const parallel = count >= 16 ? expected : 1;
      assert.strictEqual(state.maxActive, parallel, `sequences for ${count} cues: ${JSON.stringify(options)}`);
      assert.strictEqual(state.warmups, parallel > 1 ? parallel : 0, 'only a parallel job warms up');
      assert.deepStrictEqual(
        results.map((r) => [r.index, r.translation]),
        long.map((text, i) => [i, translated(text.trim())])
      );
      assert.strictEqual(state.starts.length, count, 'no cue is translated twice');
      assert.strictEqual(state.unsafeDisposals, 0);
      assert.strictEqual(state.fallbacks.length, 0);
      if (parallel > 1) assert.strictEqual(state.workers, 0, 'the sequences leave the GPU after the file');
      await collect(api, long, options.device);
      assert.strictEqual(state.warmups, parallel > 1 ? parallel : 0, 'the next file needs no warm-up');
      await api.unloadModel();
    }
  // Grouped cues: 60 cues in groups of 4 make 15 prompts, 64 make 16.
  for (const [count, expected] of [
    [60, 1],
    [64, 8],
  ]) {
    const { api, state } = fixture();
    await collect(
      api,
      Array.from({ length: count }, (_, i) => `Cue ${i}`),
      'auto',
      undefined,
      4
    );
    assert.strictEqual(state.maxActive, expected, `${count} cues in groups of 4`);
    await api.unloadModel();
  }
  // Windows with one NVIDIA card: every job reads the free memory again, after its own context is closed.
  {
    const options = { smi: '2500, 6144\n' };
    const { api, state } = fixture(options);
    await collect(api, texts);
    assert.strictEqual(state.maxActive, 8);
    options.smi = '5600, 6144\n'; // Another program took the memory since the model was loaded (544 MiB free: not even 2).
    state.maxActive = 0;
    await collect(api, texts);
    assert.strictEqual(state.maxActive, 1, 'the reading of the model load is not reused');
    assert.strictEqual(state.fallbacks.length, 0);
    await api.unloadModel();
  }
  // The memory goes away during the job: the shared batch stalls or fails to decode. The cues of that window are redone
  // one at a time on the same GPU, and nothing already translated is lost.
  for (const parallelError of [
    'LOCAL_TIMEOUT: local model operation exceeded 180000ms',
    'Eval has failed',
    'could not find a KV slot for the batch (try reducing the size of the batch or increase the context)',
  ])
    for (const stage of ['translation', 'warm-up']) {
      const { api, state } = fixture({ parallelError, parallelErrorAt: stage === 'warm-up' ? 0 : 9 });
      const announced = [];
      process.parentPort = { postMessage: (m) => m.type === 'sequences' && announced.push(m.count) };
      const results = await collect(api, texts);
      delete process.parentPort;
      assert.deepStrictEqual(announced, [8, 1], 'main hears of the step down');
      assert.deepStrictEqual(
        results.map((r) => [r.index, r.translation]),
        texts.map((text, i) => [i, translated(text)]),
        `${stage}: ${parallelError}`
      );
      assert.deepStrictEqual(state.loads, ['gpu'], 'no CPU reload');
      assert.strictEqual(state.fallbacks.length, 1);
      assert.ok(state.fallbacks[0].message.includes(`stage=${stage},`), state.fallbacks[0].message);
      assert.ok(state.fallbacks[0].message.includes('attemptedWorkers=8, retryWorkers=1'));
      assert.strictEqual(state.workers, 1);
      assert.strictEqual(state.unsafeDisposals, 0);
      await api.unloadModel();
    }
  {
    const { api, state } = fixture({ driverRefuses: true });
    assert.strictEqual((await collect(api, texts)).length, texts.length);
    assert.deepStrictEqual(state.loads, ['gpu', 'cpu'], 'a card that opens no context leaves the job to the CPU');
    await api.unloadModel();
  }
  {
    const { api, state } = fixture({ mixedFailure: true });
    await assert.rejects(collect(api, Array(512).fill('Fatal error while parallel')), /Unexpected native failure/);
    assert.strictEqual(state.unsafeDisposals, 0);
    assert.strictEqual(state.workers, 0);
    await api.unloadModel();
  }
  {
    const { api, state } = fixture({ waitForAbort: true });
    const work = collect(api, Array(512).fill('Cancelled while parallel'));
    await until(() => state.active === 8);
    api.abortTranslation();
    await assert.rejects(work, /ABORTED/);
    assert.strictEqual(state.workers, 0);
    assert.strictEqual(state.unsafeDisposals, 0);
    await api.unloadModel();
  }
  for (const options of [
    { allocationFailure: true },
    { allocationError: 'Failed to create context' },
    { warmFailure: true },
    { allocationFailure: true, singleCheckFailure: true },
  ]) {
    const { api, state } = fixture(options);
    assert.strictEqual((await collect(api, texts)).length, texts.length);
    assert.deepStrictEqual(state.loads, ['gpu'], 'memory downshift must keep the same GPU model');
    assert.strictEqual(state.workers, 1);
    assert.strictEqual(state.fallbacks.length, 1);
    const report = state.fallbacks[0];
    assert.strictEqual(report.scope, 'local:parallel-fallback');
    assert.ok(report.message.includes(`stage=${options.warmFailure ? 'warm-up' : 'context-creation'}`));
    assert.ok(report.message.includes('model=mt3-1.8b, backend=cuda, gpuLayers=33'));
    assert.ok(report.message.includes('attemptedWorkers=8, retryWorkers=1'));
    assert.strictEqual(
      report.error.message,
      options.allocationError || (options.warmFailure ? 'CUDA OOM' : 'Insufficient memory for context')
    );
    const reason = options.allocationError ? '병렬 실행 준비에 실패해' : '메모리가 부족해';
    assert.ok(state.notices.some((n) => n.includes(reason) && n.includes('같은 GPU에서 하나씩 번역으로 다시 시도')));
    const attempts = state.attempts;
    await collect(api, texts);
    assert.strictEqual(state.fallbacks.length, 1, 'do not repeat a past error on each next job');
    assert.strictEqual(state.attempts, attempts, 'remember a failed parallel attempt until explicit unload');
    await api.unloadModel();
    await collect(api, texts);
    assert.ok(state.attempts > attempts, 'explicit unload allows a new parallel attempt');
    assert.strictEqual(state.unsafeDisposals, 0);
    await api.unloadModel();
  }
  {
    const dir = fs.mkdtempSync(path.join(require('os').tmpdir(), 'wst-fallback-log-'));
    const loggerPath = path.join(__dirname, '../src/main/services/error-logger.js');
    const loggerModule = { exports: {} };
    vm.runInNewContext(fs.readFileSync(loggerPath, 'utf8'), {
      require: createRequire(loggerPath),
      module: loggerModule,
      __dirname: path.dirname(loggerPath),
    });
    const logger = loggerModule.exports;
    logger.setElectronApp({ getPath: () => dir });
    const { api, state } = fixture({ promptFailure: true, logger });
    try {
      const results = await collect(api, texts, 'auto', 4);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        texts.map(translated)
      );
      assert.strictEqual(state.fallbacks.length, 1);
      const saved = fs.readFileSync(logger.getLogPath(), 'utf8');
      assert.match(saved, /\[local:parallel-fallback\]/);
      assert.match(
        saved,
        /stage=translation, model=mt3-1\.8b, backend=cuda, gpuLayers=33, workersBefore=4, attemptedWorkers=4, retryWorkers=1/
      );
      assert.match(saved, /Error: CUDA OOM\n\s+at/);
      assert.ok(saved.includes('같은 GPU에서 하나씩 번역으로 다시 시도합니다'));
      assert.strictEqual(logger.getDiagnosticSummary().lastFailure, 'gpu');
      assert.strictEqual(state.workers, 1);
      assert.strictEqual(state.unsafeDisposals, 0);
    } finally {
      await api.unloadModel();
      fs.rmSync(dir, { recursive: true, force: true }); // Only this test's mkdtemp fixture.
    }
  }
  {
    const { api, state } = fixture();
    await collect(api, texts);
    state.maxActive = 0;
    await collect(api, texts, 'auto', 1);
    assert.strictEqual(state.maxActive, 1, 'one at a time uses one sequence');
    await collect(api, texts);
    assert.strictEqual(state.maxActive, 8, 'switching back runs in parallel again');
    assert.strictEqual(state.loads.length, 1);
    await api.unloadModel();
  }
  {
    const { api, state } = fixture({ waitForAbort: true });
    const first = collect(api, texts, 'auto', 4);
    await until(() => state.active === 4);
    const waiting = collect(api, texts, 'auto', 4);
    const unloading = api.unloadModel();
    const finished = Promise.allSettled([first, waiting, unloading]);
    api.abortTranslation();
    const outcomes = await finished;
    assert.deepStrictEqual(
      outcomes.map((o) => o.status),
      ['rejected', 'rejected', 'fulfilled']
    );
    assert.strictEqual(state.active, 0);
    assert.strictEqual(state.starts.length, 4, 'cancel must not launch the next window or waiting job');
    assert.strictEqual(state.unsafeDisposals, 0);
  }
  {
    const { api, state } = fixture({ waitForAllocationAbort: true });
    const work = collect(api, texts, 'auto', 4);
    await until(() => state.attempts === 1);
    api.abortTranslation();
    await assert.rejects(work, /ABORTED/);
    assert.strictEqual(state.starts.length, 0);
    assert.strictEqual(state.workers, 0);
    assert.strictEqual(state.fallbacks.length, 0, 'cancellation is not a recovered failure');
    await api.unloadModel();
  }
  {
    const { api, state } = fixture({ allocationError: 'Unexpected native failure' });
    await assert.rejects(collect(api, texts), /Unexpected native failure/);
    assert.strictEqual(state.attempts, 1, 'unrelated setup errors must still propagate');
    assert.strictEqual(state.fallbacks.length, 0);
    assert.strictEqual(state.workers, 0);
    await api.unloadModel();
  }
  {
    const { api, state } = fixture({ genericFailure: true });
    await assert.rejects(collect(api, texts, 'auto', 4), /Unexpected native failure/);
    assert.strictEqual(state.attempts, 1, 'do not hide unrelated failures as a memory downshift');
    assert.strictEqual(state.fallbacks.length, 0);
    assert.strictEqual(state.active, 0);
    assert.strictEqual(state.unsafeDisposals, 0);
    await api.unloadModel();
  }
  {
    const { api, state } = fixture();
    for await (const result of api.translateLocalBatch(texts, 'ko', 'auto', 'mt3-1.8b', 4)) {
      assert.strictEqual(result.index, 0);
      break;
    }
    assert.strictEqual(state.active, 0);
    assert.strictEqual(state.starts.length, 4, 'bounded window, not background prefetch of the whole file');
    assert.strictEqual(state.workers, 0, 'an early return frees the sequences too');
    assert.strictEqual(await api.translateLocal('after early return', 'ko'), translated('after early return'));
    await api.unloadModel();
  }
  {
    const { api, state } = fixture();
    await assert.rejects(api.translateLocal('x'.repeat(4000), 'ko'), /LOCAL_TEXT_TOO_LONG/);
    assert.strictEqual(state.loads.length, 0, 'reject oversized input before downloading/loading');
    const results = await collect(api, ['', 'x'.repeat(4000), 'valid sentence']);
    assert.strictEqual(results[0].translation, '');
    assert.match(results[1].error.message, /LOCAL_TEXT_TOO_LONG/);
    assert.strictEqual(results[2].translation, translated('valid sentence'));
    assert.strictEqual(state.maxActive, 1, 'only one remaining valid cue needs a context');
    await api.unloadModel();
  }
  {
    const { api, state } = fixture({ echo: true });
    const results = await collect(api, texts, 'auto', 4);
    assert.ok(results.every((r) => /LOCAL_UNTRANSLATED/.test(r.error?.message)));
    assert.strictEqual(state.starts.length, texts.length * 2, 'one retry per cue in the same independent context');
    // A kana-only sound the model echoes twice (1.8B: 'ちょちょちょちょ') is written in Hangul for Korean, not kept.
    const sounds = await collect(api, ['-ちょちょちょちょ', 'キッ', 'うふふ', '-え?']);
    assert.deepStrictEqual(
      sounds.map((r) => r.translation),
      ['-초초초초', '킷', '우후후', '-에?']
    );
    // Real kana words are not sounds: they stay LOCAL_UNTRANSLATED (kept in the source and reported by translator.js).
    const words = await collect(api, ['そうですね', 'ありがとう', 'だめ', 'いいよ']);
    assert.ok(
      words.every((r) => /LOCAL_UNTRANSLATED/.test(r.error?.message)),
      JSON.stringify(words)
    );
    for (const sound of ['ああ', 'あははは', 'まあまあまあ', 'はぁ', 'きゃっ', 'ちょ、ちょ、ちょ'])
      assert.ok(api.isKanaSound(sound), sound);
    for (const word of ['そうですね', 'ありがとう', 'だめ', 'いいよ', 'もしもし', 'いろいろ', 'うちくい', '食べる'])
      assert.ok(!api.isKanaSound(word), word);
    await api.unloadModel();
  }
  {
    // An answer of only sound marks ('っ', 'ー') has no Korean rendering: the cue is reported as untranslated (it keeps
    // its source text) instead of coming back as an empty translation, which failed the whole file.
    const { api } = fixture({ answers: { ッ: 'っ', あ: 'ー', Ah: 'ッ' } });
    const results = await collect(api, ['ッ', 'valid sentence', 'あ', 'Ah']);
    assert.strictEqual(results[1].translation, translated('valid sentence'));
    for (const index of [0, 2, 3]) {
      assert.match(String(results[index].error?.message), /^LOCAL_UNTRANSLATED/, JSON.stringify(results[index]));
    }
    await api.unloadModel();
  }
  {
    // A cue that is only a Japanese interjection gets fixed Korean text without a prompt (the models gave 'よいしょ' → '요이쇼',
    // 'ふふふ' → '푸푸푸'); ambiguous words and cues with any real word stay with the model.
    const { api } = fixture();
    for (const [source, korean] of [
      ['よいしょ', '영차'],
      ['よっこいしょ', '영차'],
      ['よいしょっと', '영차'],
      ['ヨイショ', '영차'],
      ['よいしょ。', '영차。'],
      ['-よいしょ', '-영차'],
      ['- よいしょ！', '- 영차！'],
      ['ふふ', '후후'],
      ['ふふふ', '후후후'],
      ['-ふふふふふ', '-후후후후후'],
      ['ふふふ…', '후후후…'],
    ])
      assert.strictEqual(api.fixedKoreanInterjection(source, 'ko'), korean, source);
    for (const source of [
      'よし行こう',
      'よし',
      'うん',
      'はい',
      'ああ',
      'あはは',
      'うふふ',
      'ふ',
      'え?',
      'いやいや',
      'まあまあまあまあまあまあ',
      'ちょっと',
      'ちょちょちょちょ',
      'よいしょ、じゃあ行きますね',
      'よいしょ、よいしょ',
      'よいしょ 行く',
      '-よいしょ、ふふふ',
      '',
    ])
      assert.strictEqual(api.fixedKoreanInterjection(source, 'ko'), null, source);
    for (const targetLang of ['en', 'ja', 'zh', 'th', 'vi'])
      assert.strictEqual(api.fixedKoreanInterjection('よいしょ', targetLang), null, targetLang);
    await api.unloadModel();
  }
  {
    // The style instruction is off by default: every prompt stays byte-identical to the one shipped before it existed.
    const { api } = fixture();
    const group = ['a', 'b'];
    assert.strictEqual(
      api.buildTranslationPrompt('x', 'ko'),
      'Translate the following segment into Korean, without additional explanation.\n\nx'
    );
    assert.strictEqual(api.buildTranslationPrompt('x', 'zh'), '把下面的文本翻译成中文，不要额外解释。\n\nx');
    assert.strictEqual(
      api.buildGroupPrompt(group, 'ko'),
      'Please accurately translate the following text into Korean.\n' +
        'You must retain the exact same number of delimiters in the translation. Strictly do not omit, escape, ' +
        'or translate these symbols, and pay close attention to their placement.\n\na | b'
    );
    assert.strictEqual(
      api.buildGroupPrompt(group, 'zh'),
      '请将以下文本准确翻译为中文。\n你必须在译文中保留等量的分隔符，绝对不可遗漏、转义或翻译该符号，并注意分隔符的位置。\n\na | b'
    );
    // Even with the override switched off nothing changes; 'all' turns it on for every target.
    const off = fixture({ style: 'off' }).api;
    for (const lang of ['ko', 'ja', 'zh', 'th']) {
      assert.strictEqual(off.buildTranslationPrompt('x', lang), api.buildTranslationPrompt('x', lang), lang);
      assert.strictEqual(off.buildGroupPrompt(group, lang), api.buildGroupPrompt(group, lang), lang);
    }
    const style =
      'natural spoken Korean as in drama subtitles, not literal, keeping the same politeness level as the source';
    const on = fixture({ style: 'all' }).api;
    assert.strictEqual(
      on.buildGroupPrompt(['はい', 'そうですね'], 'ko'),
      `Please accurately translate the following text into Korean. Note that the translation style must strictly conform to [${style}].\n` +
        'You must retain the exact same number of delimiters in the translation. Strictly do not omit, escape, ' +
        'or translate these symbols, and pay close attention to their placement.\n\nはい | そうですね'
    );
    assert.strictEqual(
      on.buildGroupPrompt(['Hi', 'Bye'], 'ja'),
      'Please accurately translate the following text into Japanese. Note that the translation style must strictly conform to ' +
        '[natural spoken Japanese as in drama subtitles, not literal, keeping the same politeness level as the source].\n' +
        'You must retain the exact same number of delimiters in the translation. Strictly do not omit, escape, ' +
        'or translate these symbols, and pay close attention to their placement.\n\nHi | Bye'
    );
    assert.strictEqual(
      on.buildTranslationPrompt('Hello', 'zh'),
      '请将以下文本翻译为中文。\n注意翻译的风格要严格符合【natural spoken Chinese as in drama subtitles, not literal, keeping the same politeness level as the source】\n\nHello'
    );
    assert.strictEqual(
      on.buildTranslationPrompt('Hello', 'th'),
      'Please translate the following text into Thai. Note that the translation style must strictly conform to ' +
        '[natural spoken Thai as in drama subtitles, not literal, keeping the same politeness level as the source]:\n\nHello'
    );
    assert.match(
      on.buildGroupPrompt(['Hi', 'Bye'], 'zh'),
      /^请将以下文本准确翻译为中文。\n注意翻译的风格要严格符合【natural spoken Chinese .*】。\n你必须在译文中保留等量的分隔符/
    );
    // The allowlist applies per target; 'off' beats it.
    for (const [options, koStyled, jaStyled] of [
      [{}, true, false],
      [{ style: 'off' }, false, false],
      [{ style: 'all' }, true, true],
    ]) {
      const { api: listed, context } = fixture(options);
      vm.runInContext("STYLE_TARGETS.add('ko')", context);
      assert.strictEqual(listed.buildTranslationPrompt('x', 'ko').includes('drama subtitles'), koStyled);
      assert.strictEqual(listed.buildTranslationPrompt('x', 'ja').includes('drama subtitles'), jaStyled);
    }
    // The group checks still hold with the instruction in the prompt: delimiters stay 1:1, and a part that is the
    // instruction echoed back (ko rendering) marks its group suspect, but only while the instruction is in use.
    const cues = ['line a', 'line b', 'line c', 'line d'];
    for (const [options, starts] of [
      [{ style: 'all' }, 1],
      [{ style: 'all', styleEcho: true }, 1 + 4],
      [{ styleEcho: true }, 1],
    ]) {
      const { api: styled, state } = fixture(options);
      const results = await collect(styled, cues, 'auto', 1, 4);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        options.styleEcho && !options.style
          ? ['드라마 자막처럼 자연스러운 구어체로', ...cues.slice(1).map(translated)]
          : cues.map(translated)
      );
      assert.strictEqual(state.starts.length, starts, JSON.stringify(options));
      assert.strictEqual(state.prompts[0].includes('drama subtitles'), Boolean(options.style));
      await styled.unloadModel();
    }
  }
  for (const groupSize of [1, 4]) {
    const cues = ['line a', 'よいしょ。', 'line b', '-ふふふ', 'よし行こう', 'うん', 'よいしょ、じゃあ行きますね'];
    const { api, state } = fixture();
    const results = await collect(api, cues, 'auto', 1, groupSize);
    assert.deepStrictEqual(
      results.map((r) => r.translation),
      ['line a', '영차.', 'line b', '-후후후', 'よし行こう', 'うん', 'よいしょ、じゃあ行きますね'].map((text, i) =>
        [1, 3].includes(i) ? text : translated(text)
      )
    );
    assert.ok(
      !state.starts.some((start) => /よいしょ。|ふふふ/.test(start) && !start.includes('じゃあ')),
      `no prompt for a fixed interjection: ${groupSize}`
    );
    await api.unloadModel();
  }
  {
    // Other targets keep asking the model.
    const { api, state } = fixture();
    const results = [];
    for await (const r of api.translateLocalBatch(['よいしょ', 'ふふふ'], 'en', 'auto', 'mt3-1.8b', 1, 1))
      results.push(r);
    assert.deepStrictEqual(
      results.map((r) => r.translation),
      ['よいしょ', 'ふふふ'].map(translated)
    );
    assert.ok(['よいしょ', 'ふふふ'].every((source) => state.starts.includes(source)));
    await api.unloadModel();
  }
  {
    // Neighbouring cues share one delimiter prompt; empty, multi-line and pipe cues stay single.
    const cues = [
      'line a',
      'line b',
      '',
      'line c',
      'two\nlines',
      'pipe | cue',
      'line d',
      'line e',
      'line f',
      'line g',
      'line h',
    ];
    const expected = cues.map((cue) => (cue.trim() ? translated(cue.trim()) : cue));
    for (const [options, starts] of [
      [{}, 6], // [a b] '' [c] [two] [pipe] [d e f g] [h]
      [{ drift: true }, 6 + 6],
      [{ residue: true }, 6 + 6],
      [{ leak: true }, 6], // echoed instruction before a blank line is dropped, cues kept
      [{ inlineLeak: true }, 6 + 6],
      [{ instructionEcho: true }, 6 + 6], // a part that is the delimiter instruction marks its group suspect
      [{ loneParticle: true }, 6 + 6], // a part that is only a Korean particle marks its group suspect
      [{ fullwidth: true }, 6], // zh/ja answers may use the fullwidth delimiter
      [{ groupTimeout: true }, 6 + 6], // a group that outlasts the prompt timeout is redone per cue
      [{ runaway: true }, 6 + 6], // a repetition loop stops at the source-sized cap and the group is redone per cue
    ]) {
      const { api, state } = fixture(options);
      const results = await collect(api, cues, 'auto', 1, 4);
      assert.deepStrictEqual(
        results.map((r) => r.index),
        cues.map((_, i) => i)
      );
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        expected,
        JSON.stringify(options)
      );
      assert.strictEqual(
        state.starts.length,
        starts,
        `grouped prompts, then per-cue retry: ${JSON.stringify(options)}`
      );
      await api.unloadModel();
    }
  }
  {
    // One stalled cue is retried once, then kept as a per-cue failure; only a run of stalled cues stops the file.
    const cues = texts.slice(0, 6);
    const stalled =
      (...indexes) =>
      (text) =>
        indexes.some((i) => text === cues[i]);
    for (const [options, groupSize, failed, starts] of [
      [{ stall: (text, n) => text === cues[1] && n === 1 }, 1, [], 6 + 1],
      [{ stall: stalled(1, 2, 4) }, 1, [1, 2, 4], 6 + 3],
      [{ stall: stalled(1), groupTimeout: true }, 4, [1], 2 + 6 + 1],
    ]) {
      const { api, state } = fixture(options);
      const results = await collect(api, cues, 'auto', 1, groupSize);
      assert.deepStrictEqual(
        results.map((r) => r.index),
        cues.map((_, i) => i)
      );
      cues.forEach((cue, i) => {
        if (failed.includes(i)) assert.match(results[i].error.message, /^LOCAL_UNTRANSLATED: timed out twice/);
        else assert.strictEqual(results[i].translation, translated(cue), JSON.stringify(results[i]));
      });
      assert.strictEqual(state.starts.length, starts, `one retry per stalled cue: ${groupSize}`);
      await api.unloadModel();
    }
    {
      // A stalled speed-probe sample does not fail the job either: it falls back to one worker and is redone in order.
      let prompts = 0;
      const { api, state } = fixture({ stall: () => ++prompts === 1 });
      const long = Array.from({ length: 64 }, (_, i) => `Sample ${i}`);
      const results = await collect(api, long);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        long.map(translated)
      );
      assert.strictEqual(state.workers, 1);
      await api.unloadModel();
    }
    const { api, state } = fixture({ stall: stalled(1, 2, 3) });
    await assert.rejects(collect(api, cues, 'auto', 1), /LOCAL_TIMEOUT: 3 cues in a row timed out twice/);
    assert.strictEqual(state.workers, 0, 'a stopped job releases its contexts');
    assert.strictEqual(state.starts.length, 1 + 3 * 2, 'nothing runs after the third stalled cue');
    await api.unloadModel();
  }
  {
    // A partly offloaded model whose prompt outlasts the timeout is stalled by another program using the GPU
    // (a partly offloaded 7B): the job moves to the CPU after the first timeout and redoes the same cues.
    const cues = texts.slice(0, 6);
    for (const [groupSize, cpuPrompts] of [
      [4, 2], // [a b c d] [e f]
      [1, 6],
    ]) {
      const stalledGpu = fixture({ partial: true, stall: () => stalledGpu.state.loads.at(-1) === 'gpu' });
      const { api, state } = stalledGpu;
      const results = await collect(api, cues, 'auto', 1, groupSize);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        cues.map(translated),
        `every cue is translated on the CPU: group${groupSize}`
      );
      assert.deepStrictEqual(state.loads, ['gpu', 'cpu']);
      assert.strictEqual(state.starts.length, 1 + cpuPrompts, 'one stalled prompt, no retry on the stalled GPU');
      assert.strictEqual(
        state.notices.filter((notice) => /GPU 메모리가 부족해 CPU로 진행합니다/.test(notice)).length,
        1
      );
      assert.strictEqual(state.workers, 1, 'the stalled GPU context is released');
      // Like the other CPU fallbacks, the next job stays on the CPU until the model is unloaded.
      await collect(api, cues.slice(0, 2), 'auto', 1, groupSize);
      assert.deepStrictEqual(state.loads, ['gpu', 'cpu']);
      await api.unloadModel();
    }
    // A fully offloaded model keeps the per-cue retry: its timeout is not a layer-fit problem.
    const { api, state } = fixture({ stall: (text, n) => text === cues[1] && n === 1 });
    await collect(api, cues, 'auto', 1);
    assert.deepStrictEqual(state.loads, ['gpu']);
    await api.unloadModel();
  }
  {
    // The output cap follows the source: 2 * (3 * chars + 15) tokens per cue, at most the 1024 safety cap.
    const { api, state } = fixture();
    await collect(api, ['line d', 'line e', 'line f', 'line g', 'x'.repeat(400)], 'auto', 1, 4);
    assert.deepStrictEqual(state.maxTokens, [4 * 2 * (6 * 3 + 15), 1024]);
    await api.unloadModel();
  }
  {
    // Delimiters moved with the count intact still put text on the wrong cue; the group is redone per cue.
    const cues = [
      "Just didn't work out, Walter.",
      'Well, it would have worked out',
      "if you'd been satisfied with just being editor and reporter,",
      'but not you.',
    ];
    for (const [options, starts] of [
      [{ proportional: true }, 1],
      [{ swap: true }, 1 + 4],
      [{ split: true }, 1 + 4],
    ]) {
      const { api, state } = fixture(options);
      const results = await collect(api, cues, 'auto', 1, 4);
      assert.deepStrictEqual(
        results.map((r) => r.index),
        [0, 1, 2, 3]
      );
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        options.proportional ? cues.map((cue) => '말'.repeat(cue.length)) : cues.map(translated),
        `1:1 alignment: ${JSON.stringify(options)}`
      );
      assert.strictEqual(state.starts.length, starts, JSON.stringify(options));
      await api.unloadModel();
    }
  }
  {
    {
      // An empty cue in a non-first worker slot must stay empty, not take the previous cue's translation.
      const { api, state } = fixture({ flashAttention: 'auto' });
      const results = [];
      for await (const r of api.translateLocalBatch(['a', '', 'b', '', 'c'], 'ko', 'auto', 'mt3-7b-q4', 4))
        results.push(r);
      assert.ok(
        state.notices.some((n) => n.includes('workers=4')),
        'the empty cue runs in the second slot'
      );
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        [translated('a'), '', translated('b'), '', translated('c')]
      );
      assert.ok(!state.starts.includes(''), 'no prompt with an empty source');
      await api.unloadModel();
    }
    for (const modelId of ['mt3-1.8b', 'mt3-7b-q4']) {
      const { api, state } = fixture();
      for await (const _r of api.translateLocalBatch(texts.slice(0, 8), 'ko', 'auto', modelId, 1));
      assert.ok(
        state.notices.some((n) => n.includes('cues=group4')),
        `${modelId} groups cues`
      );
      assert.strictEqual(state.starts.length, 2);
      await api.unloadModel();
    }
    for (const [targetLang, prompts, notice] of [
      ['th', 8, 'cues=group1'], // Thai: grouping lowered COMET on TED talks, so one cue per prompt
      ['ko', 2, 'cues=group4'],
    ]) {
      const { api, state } = fixture();
      for await (const _r of api.translateLocalBatch(texts.slice(0, 8), targetLang, 'auto', 'mt3-1.8b', 1));
      // The fixture answers in Hangul, so non-Korean targets also get residue prompts; count the cue prompts only.
      assert.strictEqual(
        state.prompts.filter((prompt) => prompt.includes('sentence number')).length,
        prompts,
        targetLang
      );
      assert.strictEqual(
        state.prompts.some((prompt) => prompt.includes('delimiters')),
        targetLang !== 'th'
      );
      assert.ok(
        state.notices.some((n) => n.includes(notice)),
        `${targetLang}: ${notice}`
      );
      await api.unloadModel();
    }
    // Qwen3-Ja2Zh: one cue per prompt whatever group size was asked for, the bare Japanese cue as
    // the user message, the card's system prompt on the session, its sampling and newline stop.
    {
      const cues = ['今日はいい天気ですね', '明日も晴れるといいな', 'そうだね', 'じゃあ行こう'];
      const answers = {
        今日はいい天気ですね: '今天天气真好啊',
        明日も晴れるといいな: '希望明天也晴天\n多余的第二行',
        そうだね: '是啊',
        じゃあ行こう: '那走吧',
      };
      const { api, state } = fixture({ answers });
      const results = [];
      for await (const r of api.translateLocalBatch(cues, 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1, 4)) results.push(r);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        ['今天天气真好啊', '希望明天也晴天', '是啊', '那走吧'],
        'one cue at a time, first line only'
      );
      assert.deepStrictEqual(state.prompts, cues, 'the bare cue is the whole user message');
      assert.ok(
        state.systemPrompts.length >= 1 && state.systemPrompts.every((p) => p === api.QWEN_JA2ZH_SYSTEM_PROMPT)
      );
      assert.ok(
        state.notices.some((n) => n.includes('cues=group1')),
        state.notices.join('|')
      );
      for (const promptOptions of state.promptOptions) {
        assert.strictEqual(promptOptions.temperature, 0.7);
        assert.strictEqual(promptOptions.topP, 0.9);
        assert.strictEqual(promptOptions.topK, 40);
        assert.strictEqual(promptOptions.repeatPenalty?.penalty, 1.25);
        assert.strictEqual(promptOptions.maxTokens, 128);
        assert.strictEqual(promptOptions.customStopTriggers?.join(','), '\n');
      }
      await api.unloadModel();
      // Another target is refused before a prompt (or a download) is attempted.
      const refused = fixture();
      await assert.rejects(
        (async () => {
          for await (const _r of refused.api.translateLocalBatch(cues, 'ko', 'auto', 'qwen3-4b-ja2zh-q5', 1));
        })(),
        /LOCAL_MODEL_LANGUAGE_PAIR: .* ja->zh only, not auto->ko/
      );
      assert.strictEqual(refused.state.starts.length, 0);
      assert.strictEqual(refused.state.loads.length, 0);
      await refused.api.unloadModel();
      // A known non-Japanese source is refused at the engine boundary too, even into Chinese and
      // even on a direct batch call that never went through translator.js's job-entry check.
      const refusedSource = fixture();
      await assert.rejects(
        (async () => {
          for await (const _r of refusedSource.api.translateLocalBatch(cues, 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1, 4, {
            sourceLang: 'en',
          }));
        })(),
        /LOCAL_MODEL_LANGUAGE_PAIR: .* ja->zh only, not en->zh/
      );
      assert.strictEqual(refusedSource.state.starts.length, 0);
      assert.strictEqual(refusedSource.state.loads.length, 0);
      await refusedSource.api.unloadModel();
      // An echoed Japanese cue (exact, or still largely kana) is retried once, then kept as a
      // per-cue failure like a Hy-MT3 echo; a two-line cue goes in as one line.
      const echoing = fixture({
        answers: { 今日はいい天気ですね: '今日は好天气ですね', '一行目 二行目': '第一行和第二行' },
      });
      const echoed = [];
      for await (const r of echoing.api.translateLocalBatch(
        ['今日はいい天気ですね', '一行目\n二行目'],
        'zh',
        'auto',
        'qwen3-4b-ja2zh-q4',
        1,
        4
      ))
        echoed.push(r);
      assert.match(echoed[0].error.message, /^LOCAL_UNTRANSLATED/);
      assert.strictEqual(echoed[1].translation, '第一行和第二行');
      assert.deepStrictEqual(echoing.state.prompts, ['今日はいい天気ですね', '今日はいい天気ですね', '一行目 二行目']);
      await echoing.api.unloadModel();
      // Short cues echoed back (exactly, or re-spelled in kana) are caught too: they slip past
      // the general same-text/script checks, which start at three characters and skip Chinese
      // targets. Correct short translations pass.
      const shortEcho = fixture({ answers: { 行く: '行く', 来た: 'きた', うん: '嗯', はい: '是的' } });
      const shortResults = [];
      for await (const r of shortEcho.api.translateLocalBatch(
        ['行く', '来た', 'うん', 'はい'],
        'zh',
        'auto',
        'qwen3-4b-ja2zh-q4',
        1
      ))
        shortResults.push(r);
      assert.match(shortResults[0].error.message, /^LOCAL_UNTRANSLATED/, 'exact short echo');
      assert.match(shortResults[1].error.message, /^LOCAL_UNTRANSLATED/, 'kana respelling');
      assert.strictEqual(shortResults[2].translation, '嗯');
      assert.strictEqual(shortResults[3].translation, '是的');
      assert.deepStrictEqual(shortEcho.state.prompts, ['行く', '行く', '来た', '来た', 'うん', 'はい']);
      await shortEcho.api.unloadModel();
      // A bare kanji-only answer identical to a short cue is what a correct translation looks
      // like (世界, 科学者, 先生): it passes without a retry. A label-wrapped echo and a long
      // kanji string copied whole are still echoes.
      const kanjiSame = fixture({
        answers: {
          世界: '世界',
          科学者: '科学者',
          先生: '先生',
          世界平和: '译文：世界平和',
          東京大学医学部: '東京大学医学部',
        },
      });
      const kanjiResults = [];
      for await (const r of kanjiSame.api.translateLocalBatch(
        ['世界', '科学者', '先生', '世界平和', '東京大学医学部'],
        'zh',
        'auto',
        'qwen3-4b-ja2zh-q4',
        1
      ))
        kanjiResults.push(r);
      assert.deepStrictEqual(
        kanjiResults.slice(0, 3).map((r) => r.translation),
        ['世界', '科学者', '先生']
      );
      assert.match(kanjiResults[3].error.message, /^LOCAL_UNTRANSLATED/, 'label-wrapped echo');
      assert.match(kanjiResults[4].error.message, /^LOCAL_UNTRANSLATED/, 'long kanji string copied whole');
      assert.deepStrictEqual(kanjiSame.state.prompts, [
        '世界',
        '科学者',
        '先生',
        '世界平和',
        '世界平和',
        '東京大学医学部',
        '東京大学医学部',
      ]);
      await kanjiSame.api.unloadModel();
      // A cue far past the card's 128-token cap gets the source-sized cap instead of a truncation.
      const long = fixture();
      const longCue = 'あ'.repeat(100);
      for await (const _r of long.api.translateLocalBatch([longCue], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1));
      assert.deepStrictEqual(long.state.maxTokens, [Math.min(512, 2 * (100 * 3 + 15))]);
      await long.api.unloadModel();
      // Input and answer share the 1024 context: generation past it would context-shift and
      // compress the cue itself, so the answer cap is lowered to the space left after the one
      // free cell the library's load check requires (370 chars: input estimate 527, cap 496)
      // and a cue whose translation cannot fit is refused before any prompt is sent (400 chars:
      // 459 left for a ~500-token answer). 300 chars keep 512.
      const budget = fixture();
      const budgetResults = [];
      for await (const r of budget.api.translateLocalBatch(
        ['あ'.repeat(300), 'あ'.repeat(370), 'あ'.repeat(400)],
        'zh',
        'auto',
        'qwen3-4b-ja2zh-q4',
        1
      ))
        budgetResults.push(r);
      assert.ok(budgetResults[0].translation, '300-char cue translates');
      assert.ok(budgetResults[1].translation, '370-char cue translates with a lowered cap');
      assert.match(budgetResults[2].error.message, /^LOCAL_TEXT_TOO_LONG/, '400-char cue refused');
      assert.deepStrictEqual(budget.state.maxTokens, [512, 496]);
      assert.strictEqual(budget.state.prompts.length, 2, 'the refused cue never reaches the model');
      await budget.api.unloadModel();
      // An answer cut off by the token cap is incomplete, never a success: one fresh sample,
      // then the same LOCAL_TEXT_TOO_LONG refusal with the original kept.
      const capped = fixture({ stopReason: 'maxTokens' });
      const cappedResults = [];
      for await (const r of capped.api.translateLocalBatch(['こんにちは'], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1))
        cappedResults.push(r);
      assert.match(cappedResults[0].error.message, /^LOCAL_TEXT_TOO_LONG/);
      assert.strictEqual(capped.state.prompts.length, 2, 'one retry, then refused');
      await capped.api.unloadModel();
      // Truncated once, complete on the fresh sample: the second answer is the translation.
      const cappedOnce = fixture({ stopReason: ['maxTokens', 'eogToken'], answers: { こんにちは: '你好' } });
      const cappedOnceResults = [];
      for await (const r of cappedOnce.api.translateLocalBatch(['こんにちは'], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1))
        cappedOnceResults.push(r);
      assert.strictEqual(cappedOnceResults[0].translation, '你好');
      assert.strictEqual(cappedOnce.state.prompts.length, 2);
      await cappedOnce.api.unloadModel();
      // With the model's tokenizer available the input side is exact, not estimated: 600 input
      // tokens leave 423 for the answer of a 300-char cue (cap lowered from 512, one cell kept
      // free for the load check), and 900 leave 123, too little for its ~375-token translation,
      // so the cue is refused unsent. An input of 1023 cannot even load (the library requires
      // tokens + 1 free < 1024), so even a one-token cue is refused before any prompt is sent.
      const exact = fixture({ exactInputTokens: [600, 900, 1023] });
      const exactResults = [];
      for await (const r of exact.api.translateLocalBatch(
        ['あ'.repeat(300), 'あ'.repeat(300), 'OK'],
        'zh',
        'auto',
        'qwen3-4b-ja2zh-q4',
        1
      ))
        exactResults.push(r);
      assert.ok(exactResults[0].translation, 'exact-fit cue translates');
      assert.match(exactResults[1].error.message, /^LOCAL_TEXT_TOO_LONG/, 'exact-overflow cue refused');
      assert.match(exactResults[2].error.message, /^LOCAL_TEXT_TOO_LONG/, '1023-token input refused at load size');
      assert.deepStrictEqual(exact.state.maxTokens, [423]);
      assert.strictEqual(exact.state.prompts.length, 1, 'the refused cues never reach the model');
      await exact.api.unloadModel();
      // A prepended BOS token counts against the same budget: 600 rendered tokens + BOS leave
      // 422 for the answer, one less than without it.
      const bos = fixture({ exactInputTokens: 600, bos: true });
      const bosResults = [];
      for await (const r of bos.api.translateLocalBatch(['あ'.repeat(300)], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1))
        bosResults.push(r);
      assert.ok(bosResults[0].translation, 'BOS cue translates');
      assert.deepStrictEqual(bos.state.maxTokens, [422]);
      await bos.api.unloadModel();
      // The rough precheck no longer blocks what the exact count fits: a 700-char cue estimates
      // past the old 900 cap with the system prompt, but at 400 exact input tokens it translates
      // with the full 512 cap.
      const rough = fixture({ exactInputTokens: 400 });
      const roughResults = [];
      for await (const r of rough.api.translateLocalBatch(['あ'.repeat(700)], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1))
        roughResults.push(r);
      assert.ok(roughResults[0].translation, 'estimate-overflow but exact-fit cue translates');
      assert.deepStrictEqual(rough.state.maxTokens, [512]);
      await rough.api.unloadModel();
      // One retry per cue in total, whichever failure spends it. Truncated first, echo second:
      // no third sample, the echo is reported untranslated with the original kept.
      const truncEcho = fixture({ stopReason: ['maxTokens', 'eogToken'], answers: { こんにちは: 'こんにちは' } });
      const truncEchoResults = [];
      for await (const r of truncEcho.api.translateLocalBatch(['こんにちは'], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1))
        truncEchoResults.push(r);
      assert.match(truncEchoResults[0].error.message, /^LOCAL_UNTRANSLATED/);
      assert.strictEqual(truncEcho.state.prompts.length, 2, 'truncation spent the retry, no third ask');
      await truncEcho.api.unloadModel();
      // Echo first, truncated on the retry: the truncation refusal wins.
      const echoTrunc = fixture({ stopReason: ['eogToken', 'maxTokens'], answers: { こんにちは: 'こんにちは' } });
      const echoTruncResults = [];
      for await (const r of echoTrunc.api.translateLocalBatch(['こんにちは'], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1))
        echoTruncResults.push(r);
      assert.match(echoTruncResults[0].error.message, /^LOCAL_TEXT_TOO_LONG/);
      assert.strictEqual(echoTrunc.state.prompts.length, 2);
      await echoTrunc.api.unloadModel();
      assert.strictEqual(api.cleanQwenOutput('<think>考え中</think>\n你好\n世界'), '你好');
      assert.strictEqual(api.cleanQwenOutput('<think>考え中\n你好'), '', 'an unclosed think block is not the answer');
      assert.strictEqual(api.cleanQwenOutput('你好<think>余分'), '你好');
      assert.strictEqual(api.cleanQwenOutput('\n\n你好'), '你好');
      assert.strictEqual(api.cleanQwenOutput(''), '');
    }
    // Custom prompts from the Models page: Hy-MT3's template renders {{targetLang}}/{{text}} (a cue
    // containing the placeholder itself is inserted as-is), grouped cues get the app's delimiter
    // rule inserted before the cue block, and an invalid stored template falls back to the default.
    {
      const { api, state } = fixture();
      const prompts = { hyMt3: 'Say it in {{targetLang}}, casually.\n\n{{text}}' };
      const single = [];
      for await (const r of api.translateLocalBatch(['Hello.', '{{text}} is literal'], 'ko', 'auto', 'mt3-1.8b', 1, 1, {
        prompts,
      }))
        single.push(r.translation);
      assert.deepStrictEqual(state.prompts, [
        'Say it in Korean, casually.\n\nHello.',
        'Say it in Korean, casually.\n\n{{text}} is literal',
      ]);
      assert.deepStrictEqual(single, [translated('Hello.'), translated('{{text}} is literal')]);
      state.prompts.length = 0;
      const grouped = [];
      for await (const r of api.translateLocalBatch(['One', 'Two'], 'ko', 'auto', 'mt3-1.8b', 1, 4, { prompts }))
        grouped.push(r.translation);
      assert.strictEqual(state.prompts.length, 1, 'one grouped prompt');
      assert.ok(
        state.prompts[0].startsWith(
          'Say it in Korean, casually.\n\nYou must retain the exact same number of delimiters'
        )
      );
      assert.ok(state.prompts[0].endsWith('\n\nOne | Two'));
      assert.deepStrictEqual(grouped, [translated('One'), translated('Two')]);
      state.prompts.length = 0;
      const zhGrouped = [];
      for await (const r of api.translateLocalBatch(['One', 'Two'], 'zh', 'auto', 'mt3-1.8b', 1, 4, { prompts }))
        zhGrouped.push(r.translation);
      assert.ok(state.prompts[0].includes('你必须在译文中保留等量的分隔符'), state.prompts[0]);
      assert.deepStrictEqual(zhGrouped, [translated('One'), translated('Two')]);
      state.prompts.length = 0;
      // An inline template keeps its sentence intact: the delimiter rule is prepended as its own
      // paragraph instead of being spliced into the quoted cue block.
      for await (const _r of api.translateLocalBatch(['One', 'Two'], 'ko', 'auto', 'mt3-1.8b', 1, 4, {
        prompts: { hyMt3: 'Translate into {{targetLang}}: "{{text}}"' },
      }));
      assert.ok(state.prompts[0].startsWith('You must retain the exact same number of delimiters'), state.prompts[0]);
      assert.ok(state.prompts[0].includes('\n\nTranslate into Korean: "One | Two"'), state.prompts[0]);
      state.prompts.length = 0;
      for await (const _r of api.translateLocalBatch(['Hello.'], 'ko', 'auto', 'mt3-1.8b', 1, 1, {
        prompts: { hyMt3: 'No placeholder here' },
      }));
      assert.ok(
        state.prompts[0].startsWith('Translate the following segment into Korean'),
        'an invalid stored template falls back to the built-in prompt'
      );
      await api.unloadModel();
      // Validation the Models page save relies on: the default itself stores nothing.
      const defaultCheck = api.validateLocalPrompt('hyMt3', api.DEFAULT_LOCAL_PROMPTS.hyMt3);
      assert.strictEqual(defaultCheck.ok, true);
      assert.strictEqual(defaultCheck.value, '');
      assert.strictEqual(api.validateLocalPrompt('hyMt3', '  ').error, 'empty');
      assert.strictEqual(api.validateLocalPrompt('hyMt3', 'x'.repeat(1001)).error, 'too-long');
      // The token cap behind the character cap: 1000 Chinese characters would pass the length
      // check and then fail every cue's context budget, so they are refused at save time.
      // 520 Chinese characters estimate to exactly the cap; 1000 English ones stay under it.
      assert.strictEqual(api.validateLocalPrompt('qwenJa2Zh', '汉'.repeat(521)).error, 'too-long');
      assert.strictEqual(api.validateLocalPrompt('qwenJa2Zh', '汉'.repeat(520)).ok, true);
      assert.strictEqual(api.validateLocalPrompt('qwenJa2Zh', 'x'.repeat(1000)).ok, true);
      assert.strictEqual(api.validateLocalPrompt('hyMt3', '{{text}} and {{text}}').error, 'missing-text');
      assert.strictEqual(api.validateLocalPrompt('nope', 'x').error, 'unknown-family');
      const qwenCheck = api.validateLocalPrompt('qwenJa2Zh', ' 只输出中文。 ');
      assert.strictEqual(qwenCheck.ok, true);
      assert.strictEqual(qwenCheck.value, '只输出中文。');
      assert.strictEqual(api.sanitizeLocalPrompt('hyMt3', 'no placeholder'), '');
    }
    // A custom Qwen system prompt replaces the card's on the session, and editing it between jobs
    // rebuilds the kept single context's session instead of running the old prompt for good. The
    // model itself is not reloaded.
    {
      const { api, state } = fixture({ answers: { こんにちは: '你好' } });
      const run = async (prompts) => {
        const out = [];
        for await (const r of api.translateLocalBatch(['こんにちは'], 'zh', 'auto', 'qwen3-4b-ja2zh-q4', 1, 1, {
          prompts,
        }))
          out.push(r.translation);
        return out;
      };
      assert.deepStrictEqual(await run(undefined), ['你好']);
      assert.deepStrictEqual(state.systemPrompts, [api.DEFAULT_LOCAL_PROMPTS.qwenJa2Zh]);
      assert.deepStrictEqual(await run({ qwenJa2Zh: '只输出简体中文，不要解释。' }), ['你好']);
      assert.deepStrictEqual(state.systemPrompts, [api.DEFAULT_LOCAL_PROMPTS.qwenJa2Zh, '只输出简体中文，不要解释。']);
      assert.strictEqual(state.contexts.size, 1, 'the old context was disposed, one live context remains');
      assert.deepStrictEqual(await run({ qwenJa2Zh: '只输出简体中文，不要解释。' }), ['你好']);
      assert.strictEqual(state.systemPrompts.length, 2, 'an unchanged prompt keeps its session');
      assert.deepStrictEqual(await run(undefined), ['你好']);
      assert.strictEqual(state.systemPrompts[2], api.DEFAULT_LOCAL_PROMPTS.qwenJa2Zh, 'back to the default prompt');
      assert.deepStrictEqual(state.loads, ['gpu'], 'the model was never reloaded for a prompt edit');
      await api.unloadModel();
    }
    // Interview dialogue changes speaker almost every line; a group spans the changes and each '-' comes back,
    // also for an SRT that already has the marks when the speaker setting is off.
    for (const speakerDashes of [true, false]) {
      const { api, state } = fixture();
      const local = require('../src/main/services/local-translator');
      const realBatch = local.translateLocalBatch;
      local.translateLocalBatch = api.translateLocalBatch;
      try {
        const Translator = require('../src/main/services/translator');
        const translator = new Translator();
        translator.speakerDashes = speakerDashes;
        const cues = texts.slice(0, 8).map((text, i) => (i % 2 ? `-${text}` : text));
        const srt = cues.map((text, i) => `${i + 1}\n00:00:0${i},000 --> 00:00:0${i},900\n${text}`).join('\n\n') + '\n';
        const out = await translator.translateSRTContent(srt, 'local', 'ko');
        assert.deepStrictEqual(
          state.starts.map((start) => start.split(' | ').length),
          [4, 4],
          'groups cross speaker changes'
        );
        assert.ok(!state.starts.some((start) => /(^|\| )-/.test(start)), "the '-' is not sent to the model");
        assert.deepStrictEqual(
          out.split('\n\n').map((block) => block.split('\n')[2]),
          texts.slice(0, 8).map((text, i) => (i % 2 ? `-${translated(text)}` : translated(text)))
        );
      } finally {
        local.translateLocalBatch = realBatch;
        await api.unloadModel();
      }
    }
  }
  {
    const { api, state } = fixture({ echo: true });
    const results = await collect(api, texts.slice(0, 4), 'auto', 1, 4);
    assert.ok(
      results.every((r) => /LOCAL_UNTRANSLATED/.test(r.error?.message)),
      'per-cue errors survive grouping'
    );
    assert.strictEqual(state.starts.length, 1 + 4 * 2);
    await api.unloadModel();
  }
  {
    const { api } = fixture({ genericFailure: true });
    await assert.rejects(collect(api, texts.slice(0, 4), 'auto', 1, 4), /Unexpected native failure/);
    await api.unloadModel();
  }
  {
    // A leftover source word is translated alone and swapped in; Japanese/Chinese targets keep kanji.
    const { api, state } = fixture({ leftover: true });
    const results = await collect(api, texts.slice(0, 3));
    assert.deepStrictEqual(
      results.map((r) => r.translation),
      texts.slice(0, 3).map((text) => `${translated(text)} 간사이`)
    );
    assert.strictEqual(state.starts.length, 3 * 2);
    const ja = [];
    for await (const r of api.translateLocalBatch(texts.slice(0, 1), 'ja', 'auto', 'mt3-1.8b', 1, 1)) ja.push(r);
    assert.strictEqual(ja[0].translation, `${translated(texts[0])} 関西`);
    await api.unloadModel();
  }
  {
    // 1.8B ja→ko: kana spelled in Hangul passed every group check. The group is redone
    // per cue; a cue still spelled alone is kept in the source and reported, but a sound cue spelled in Hangul is meant.
    const cues = ['どうっていう', '制しちゃったじゃないですか', 'まあまあまあ', 'そうですね'];
    const spelled = {
      どうっていう: '도우테이우',
      制しちゃったじゃないですか: '제시치타타자니데스카',
      まあまあまあ: '마아마아마아',
    };
    {
      const { api, state } = fixture({ groupAnswers: spelled });
      const results = await collect(api, cues, 'auto', 1, 4);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        cues.map(translated)
      );
      assert.strictEqual(state.starts.length, 1 + 4, 'one group prompt, then one prompt per cue');
      await api.unloadModel();
    }
    {
      const { api, state } = fixture({ answers: spelled });
      const results = await collect(api, cues, 'auto', 1, 4);
      assert.match(results[0].error.message, /^LOCAL_UNTRANSLATED/);
      assert.match(results[1].error.message, /^LOCAL_UNTRANSLATED/);
      assert.deepStrictEqual(
        results.slice(2).map((r) => r.translation),
        ['마아마아마아', translated('そうですね')]
      );
      assert.strictEqual(state.starts.length, 1 + 2 * 2 + 1 + 1, 'a spelled cue is asked twice alone');
      await api.unloadModel();
    }
    // Calibration lines (13,567 past ja→ko pairs): real translations, loanwords, names and short answers are not spelling.
    const { isTransliteration } = fixture().api;
    assert.ok(isTransliteration('도우테이우', 'どうっていう', 'ko'));
    assert.ok(isTransliteration('제시치타타자니데스카', '制しちゃったじゃないですか', 'ko'));
    assert.ok(!isTransliteration('도우테이우', 'どうっていう', 'ja'));
    for (const [source, output] of [
      ['なみさんいます?', '나미 씨 있나요?'],
      ['やきんやけとかじゃないですか', '야킨야케가 아닌가요?'], // a misheard 夜勤明け, half translated (score 0.71)
      ['はい', '네'],
      ['うん', '응'],
      ['もちろん', '물론'],
      ['どうですか?', '어떻습니까?'],
      ['カメラとかおしゃべりして', '카메라로 이야기하면서'],
      ['まあまあまあまあまあまあ', '마아마아마아마아마아'],
      ['あ、いや、ちょ、あ', '아, 아니, 조, 아'],
    ])
      assert.ok(!isTransliteration(output, source, 'ko'), source);
  }
  {
    // 1.8B ja→ko: inside a group a です/ます line came back as 반말 and a spoken line as a memo-style noun ending.
    // Only that cue is asked again alone; the answer is kept if it no longer slips, otherwise the grouped one stays.
    const cues = ['あ、僕は大丈夫です', '女性経験がない', '好みですね', 'そうですね'];
    const groupAnswers = {
      'あ、僕は大丈夫です': '아, 나는 괜찮아',
      女性経験がない: '여성 경험이 없음',
      好みですね: '마음에 드네',
    };
    {
      const answers = {
        'あ、僕は大丈夫です': '아, 저는 괜찮아요',
        女性経験がない: '여성 경험이 없어요',
        好みですね: '취향이네',
      };
      const { api, state } = fixture({ groupAnswers, answers });
      const results = await collect(api, cues, 'auto', 1, 4);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        ['아, 저는 괜찮아요', '여성 경험이 없어요', '마음에 드네', translated('そうですね')]
      );
      assert.deepStrictEqual(state.starts, [cues.join(' | '), ...cues.slice(0, 3)], 'only the slipped cues are redone');
      await api.unloadModel();
    }
    {
      // A redo that fails (the cue echoed twice) keeps the grouped answer instead of the source line.
      const { api, state } = fixture({ groupAnswers, answers: Object.fromEntries(cues.map((cue) => [cue, cue])) });
      const results = await collect(api, cues.slice(0, 2), 'auto', 1, 4);
      assert.deepStrictEqual(
        results.map((r) => r.translation),
        ['아, 나는 괜찮아', '여성 경험이 없음']
      );
      assert.strictEqual(state.starts.length, 1 + 2 * 2);
      await api.unloadModel();
    }
    {
      // The same answers for another target language are not Korean endings.
      const { api, state } = fixture({ groupAnswers });
      const results = [];
      for await (const r of api.translateLocalBatch(cues, 'ja', 'auto', 'mt3-1.8b', 1)) results.push(r);
      assert.strictEqual(results[0].translation, '아, 나는 괜찮아');
      assert.strictEqual(state.starts.length, 1);
      await api.unloadModel();
    }
    const { isRegisterSlip } = fixture().context;
    for (const [output, source] of [
      ['여성 경험이 없음', '女性経験がない'],
      ['전혀 할 수 없을 것 같음.', '全然できそう'],
      ['이미 했음', 'もうやった'],
      ['20분간 중단됨', '２０分間中断する'],
      ['경기에서 같은 행동을 함', '同じことをした'],
      ['아, 나는 괜찮아', 'あ、僕は大丈夫です'],
      ['마음에 드네', '好みですね'],
      ['한쪽 구석에서 해보겠어?', '一角なんでやってみますか?'],
      ['그는 확신에 차 있었다.', '彼は確信に満ちていました。'],
      ['"괜찮아."', '「大丈夫です」'], // quoted speech: the closing quote is not the ending
      ['봐 줘', '見てください'],
    ])
      assert.ok(isRegisterSlip(output, source, 'ko'), output);
    for (const [output, source] of [
      ['그 사람의 마음', 'あの人の心です'], // nouns ending in 음/함/임
      ['이번이 처음', '今回が初めてです'],
      ['(웃음)', '(笑)'],
      ['죽음', '死'],
      ['얼음', '氷です'],
      ['솔직함', '率直さ'],
      ['명함', '名刺です'],
      ['함', '箱'],
      ['책임', '責任です'],
      ['아, 저는 괜찮아요', 'あ、僕は大丈夫です'],
      ['괜찮습니다.', '大丈夫です。'],
      ['네', 'そうです'], // the polite yes, not the ending -네
      ['해 봅시다', 'やってみましょう'],
      ['아, 나는 괜찮아', 'あ、俺は大丈夫'], // a plain source line may be 반말
      ['차이인데', '違いですが'], // the sentence runs on into the next cue
      ['"괜찮아요"라고 했어', '「大丈夫です」と言った'], // polite only inside the quote
      ['그는 "괜찮아"라고 말했어요', '彼は「大丈夫」と言いました'],
      ['It is fine', '大丈夫です'],
    ])
      assert.ok(!isRegisterSlip(output, source, 'ko'), output);
    assert.ok(!isRegisterSlip('아, 나는 괜찮아', 'あ、僕は大丈夫です', 'ja'), 'Korean target only');
  }
  {
    // Hy-MT keeps Japanese punctuation in Korean; other targets keep theirs.
    const answers = {
      こんにちは: '안녕하세요。',
      'ど、ど、どうすれば': '어、어、어떻게 해야 하나요？',
      '4。': '4。',
      本当: '정말？그래，좋아！',
      'あ、': '아、',
    };
    const { api } = fixture({ answers });
    const ko = await collect(api, Object.keys(answers), 'auto', 1, 4);
    assert.deepStrictEqual(
      ko.map((r) => r.translation),
      ['안녕하세요.', '어, 어, 어떻게 해야 하나요?', '4.', '정말? 그래, 좋아!', '아,']
    );
    const zh = [];
    for await (const r of api.translateLocalBatch(['こんにちは'], 'zh', 'auto', 'mt3-1.8b', 1, 1)) zh.push(r);
    assert.strictEqual(zh[0].translation, '안녕하세요。');
    await api.unloadModel();
  }
  {
    // Kana the model keeps even alone is written in Hangul (ン/ッ as final consonants, ー dropped) for Korean only.
    const { api } = fixture({ kanaLeftover: true });
    const results = await collect(api, texts.slice(0, 1));
    assert.strictEqual(results[0].translation, `칸도 ${translated(texts[0])}`);
    assert.strictEqual(
      api.kanaToHangul('키ッ / -헤ー, / -え, / ちょっと / シャワー / 관西'),
      '킷 / -헤, / -에, / 촛토 / 샤와 / 관西'
    );
    // Standard spellings for ふ/う/し + small vowel; a stretched vowel (はぁ, せぇ) stays one syllable.
    assert.strictEqual(
      api.kanaToHangul(
        'ファン / フォーク / ウィンドウ / ウェブ / ウォーター / シェア / ジェット / ヵ / ヶ / はぁ / せぇ'
      ),
      '판 / 포쿠 / 윈도우 / 웨부 / 워타 / 셰아 / 젯토 / 카 / 케 / 하 / 세'
    );
    await api.unloadModel();
  }
  {
    // Windows CUDA counts VRAM other apps hold as free; the layer fit must use what nvidia-smi measures.
    const { api, state } = fixture({ smi: '2202, 6144\r\n' });
    await collect(api, texts.slice(0, 2), 'auto', 1);
    assert.deepStrictEqual(state.smiCalls, [
      [
        path.join('C:\\Windows', 'System32', 'nvidia-smi.exe'),
        '--query-gpu=memory.used,memory.total',
        '--format=csv,noheader,nounits',
      ],
    ]);
    assert.strictEqual(state.capAtLoad, (6144 - 2202 - 491) * MiB, 'cap the fit before the model loads');
    await api.unloadModel();
  }
  for (const smi of [new Error('nvidia-smi not found'), '1000, 6144\n1000, 8192', 'N/A, N/A']) {
    // No reading, several GPUs or an unparsable answer keep node-llama-cpp's own estimate.
    const { api, state } = fixture({ smi });
    const results = await collect(api, texts.slice(0, 2), 'auto', 1);
    assert.deepStrictEqual(
      results.map((r) => r.translation),
      texts.slice(0, 2).map(translated)
    );
    assert.strictEqual(state.vramCap, undefined, String(smi));
    await api.unloadModel();
  }
  {
    const { api, state } = fixture();
    await collect(api, texts.slice(0, 2), 'auto', 1);
    assert.deepStrictEqual(state.smiCalls, [], 'only Windows CUDA is measured');
    await api.unloadModel();
  }
  console.log(
    '[LocalBatch] sequence count by free memory, Windows VRAM readings, first-run warm-up, short-job guard, order, fallback, cancellation, cue grouping and lifecycle (ok)'
  );
}

if (require.main === module)
  runLocalBatchTests().catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
module.exports = runLocalBatchTests;
