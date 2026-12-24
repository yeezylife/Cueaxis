'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const vm = require('vm');
const axios = require('axios');
const deepl = require('deepl-node');
const Translator = require('../src/main/services/translator');
const { registerTranscriptionHandlers } = require('../src/main/ipc/transcription');
const C = require('../src/shared/ipc-channels');

async function testModels() {
  const translator = new Translator();
  const originalPost = axios.post;
  let request;
  try {
    axios.post = async (url, body) => {
      request = { url, body };
      return {
        data: {
          content: [
            { type: 'thinking', thinking: '' },
            { type: 'text', text: '안녕하세요' },
          ],
          choices: [{ message: { content: '안녕하세요' }, finish_reason: 'stop' }],
          candidates: [
            {
              content: { parts: [{ thought: true, text: 'not a subtitle' }, { text: '안녕' }, { text: '하세요' }] },
              finishReason: 'STOP',
            },
          ],
        },
      };
    };
    // Every preset sends a request its provider accepts (checked against the documented rules, no live call).
    const presetCases = [
      ...Translator.PROVIDER_MODEL_PRESETS.openai.map((model) => ['openai', 'https://api.openai.com/v1', model]),
      ...Translator.PROVIDER_MODEL_PRESETS.gemini.map((model) => [
        'gemini',
        'https://generativelanguage.googleapis.com/v1beta',
        model,
      ]),
      ...Translator.PROVIDER_MODEL_PRESETS.claude.map((model) => ['anthropic', 'https://api.anthropic.com/v1', model]),
    ];
    for (const [format, baseUrl, model] of presetCases) {
      const response = await translator.callLLM(
        { format, baseUrl, model, apiKey: 'synthetic', label: 'fixture' },
        { system: 'Translate.', user: 'Hello.', maxTokens: 100, temperature: 0.7, timeout: 1000 }
      );
      assert.strictEqual(response.content, '안녕하세요', model);
      assert.ok(!('temperature' in request.body), `${model}: no sampling parameters`);
      if (format === 'openai') {
        assert.ok(request.url.endsWith('/chat/completions'));
        assert.ok(!('max_tokens' in request.body), `${model}: official OpenAI takes max_completion_tokens`);
        // The model pages (2026-12-20): gpt-6.3-astra, gpt-6.2-astra/sol and gpt-6.1-sol reject effort "none"; the
        // others accept it. Every preset has its rule: one added later without a rule fails here.
        const effort = {
          'gpt-6.3-astra': 'low',
          'gpt-6.2-astra': 'low',
          'gpt-6.2-sol': 'low',
          'gpt-6.1-sol': 'low',
          'gpt-6.1-terra': 'none',
          'gpt-6-luna': 'none',
          'gpt-6-sol': 'none',
          'gpt-5.6-sol': 'none',
        }[model];
        assert.ok(effort, `${model}: a preset needs its reasoning rule`);
        assert.strictEqual(request.body.reasoning_effort, effort, model);
        assert.strictEqual(request.body.max_completion_tokens, effort === 'low' ? 4096 : 100, model);
      } else if (format === 'gemini') {
        assert.ok(request.url.endsWith(`/models/${model}:generateContent`), model);
        // Every preset thinks at level low; Gemini 4 gets the 32,768 output limit Google asks for.
        assert.deepStrictEqual(
          request.body.generationConfig,
          {
            maxOutputTokens: /^gemini-(4-|helium$)/.test(model) ? 32768 : 4096,
            thinkingConfig: { thinkingLevel: 'low' },
          },
          model
        );
      } else {
        assert.ok(request.url.endsWith('/messages'));
        // Every preset thinks by default: never send thinking:{type:"disabled"}; ask for low effort with room for it.
        assert.ok(!('thinking' in request.body), `${model}: no thinking field`);
        assert.strictEqual(request.body.max_tokens, 4096, model);
        assert.deepStrictEqual(request.body.output_config, { effort: 'low' }, model);
      }
    }
    // Dated snapshots and suffixes follow their id; an official model the table does not know sends no effort but
    // keeps the 4096 floor, so default reasoning cannot use up the whole budget.
    for (const [model, effort, tokens] of [
      ['gpt-6.1-sol-2026-11-20', 'low', 4096],
      ['gpt-6.2-astra-2026-12-01', 'low', 4096],
      ['gpt-6.3-astra-2026-12-11', 'low', 4096],
      ['gpt-6-sol-2026-06-10', 'none', 100],
      ['gpt-5.6-sol-2026-03-01', 'none', 100],
      ['gpt-6.1-terra-mini', 'none', 100],
      ['gpt-6.1-solar', undefined, 4096],
      ['gpt-7-nova', undefined, 4096],
      ['o4-mini', undefined, 4096],
    ]) {
      await translator.callLLM(
        { format: 'openai', baseUrl: 'https://api.openai.com/v1', model, apiKey: 'synthetic' },
        { user: 'Hello.', maxTokens: 100, temperature: 0.7 }
      );
      assert.strictEqual(request.body.reasoning_effort, effort, model);
      assert.strictEqual('reasoning_effort' in request.body, effort !== undefined, model);
      assert.strictEqual(request.body.max_completion_tokens, tokens, model);
      assert.ok(!('max_tokens' in request.body) && !('temperature' in request.body), model);
    }
    // Claude and Gemini ids the rules do not know: on the official endpoint room for thinking but no effort or
    // thinking field; on a compatible server the request stays as typed. Snapshots and Mythos ids follow the rules.
    for (const [format, baseUrl, model, expected] of [
      ['anthropic', 'https://api.anthropic.com/v1', 'claude-opus-5-20270101', { max_tokens: 4096, effort: 'low' }],
      ['anthropic', 'https://api.anthropic.com/v1', 'claude-mythos-5-2', { max_tokens: 4096, effort: 'low' }],
      ['anthropic', 'https://api.anthropic.com/v1', 'claude-mythos-preview', { max_tokens: 4096, effort: 'low' }],
      ['anthropic', 'https://api.anthropic.com/v1', 'claude-opus-4-8', { max_tokens: 4096 }],
      ['anthropic', 'https://proxy.example.test/v1', 'claude-opus-4-8', { max_tokens: 100 }],
      ['anthropic', 'https://proxy.example.test/v1', 'my-own-model', { max_tokens: 100 }],
      ['anthropic', 'https://proxy.example.test/v1', 'claude-sonnet-5', { max_tokens: 4096, effort: 'low' }],
    ]) {
      await translator.callLLM({ format, baseUrl, model, apiKey: 'synthetic' }, { user: 'Hello.', maxTokens: 100 });
      assert.strictEqual(request.body.max_tokens, expected.max_tokens, `${baseUrl} ${model}`);
      assert.deepStrictEqual(
        request.body.output_config,
        expected.effort ? { effort: expected.effort } : undefined,
        `${baseUrl} ${model}`
      );
    }
    for (const [baseUrl, model, expected] of [
      ['https://generativelanguage.googleapis.com/v1beta', 'gemini-flash-latest', { maxOutputTokens: 4096 }],
      ['https://generativelanguage.googleapis.com/v1beta', 'gemini-2.5-flash-lite', { maxOutputTokens: 4096 }],
      ['https://gemini-proxy.example.test/v1beta', 'gemini-flash-latest', { maxOutputTokens: 100 }],
      [
        'https://generativelanguage.googleapis.com/v1beta',
        'gemini-4-hydrogen-preview-12-2026',
        { maxOutputTokens: 32768, thinkingConfig: { thinkingLevel: 'low' } },
      ],
      // The live list also names Helium with the number.
      [
        'https://generativelanguage.googleapis.com/v1beta',
        'gemini-4-helium',
        { maxOutputTokens: 32768, thinkingConfig: { thinkingLevel: 'low' } },
      ],
      [
        'https://generativelanguage.googleapis.com/v1beta',
        'gemini-helium-preview-12-2026',
        { maxOutputTokens: 32768, thinkingConfig: { thinkingLevel: 'low' } },
      ],
    ]) {
      await translator.callLLM(
        { format: 'gemini', baseUrl, model, apiKey: 'synthetic' },
        { user: 'Hello.', maxTokens: 100 }
      );
      assert.deepStrictEqual(request.body.generationConfig, expected, `${baseUrl} ${model}`);
    }
    // The key test: a 200 whose text is empty because the budget ran out (finish_reason "length", stop_reason
    // "max_tokens", finishReason "MAX_TOKENS") proves the key and model work; an empty 200 that finished normally does
    // not.
    const emptyAnswers = {
      openai: (reason) => ({ choices: [{ message: { content: '' }, finish_reason: reason }] }),
      anthropic: (reason) => ({ content: [{ type: 'thinking', thinking: '' }], stop_reason: reason }),
      gemini: (reason) => ({
        candidates: [{ content: { parts: [{ thought: true, text: '...' }] }, finishReason: reason }],
      }),
    };
    for (const [resultKey, format, keys, limitReason, normalReason] of [
      ['openai', 'openai', { openai: 'sk-test', openaiModel: 'gpt-7-nova' }, 'length', 'stop'],
      ['claude', 'anthropic', { claude: 'c-test', claudeModel: 'claude-opus-5' }, 'max_tokens', 'end_turn'],
      ['gemini', 'gemini', { gemini: 'g-test', geminiModel: 'gemini-4-carbon' }, 'MAX_TOKENS', 'STOP'],
    ]) {
      for (const [finishReason, valid] of [
        [limitReason, true],
        [normalReason, false],
      ]) {
        const checker = new Translator();
        checker.apiKeys = { ...checker.apiKeys, ...keys };
        checker.logError = () => {};
        axios.post = async (url, body) => {
          request = { url, body };
          return { data: emptyAnswers[format](finishReason) };
        };
        const error = console.error;
        console.error = () => {};
        let results;
        try {
          results = await checker.validateApiKeys();
        } finally {
          console.error = error;
        }
        assert.strictEqual(results[resultKey], valid, `${format} ${finishReason}`);
        assert.strictEqual(Boolean(results.failures[resultKey]), !valid, `${format} ${finishReason}`);
      }
    }
    axios.post = async (url, body) => {
      request = { url, body };
      return { data: { choices: [{ message: { content: '안녕하세요' }, finish_reason: 'stop' }] } };
    };
    // Do not apply official OpenAI request settings to a compatible custom endpoint.
    await translator.callLLM(
      { format: 'openai', baseUrl: 'https://fixture.invalid/v1', model: 'gpt-6-sol', apiKey: 'synthetic' },
      { user: 'Hello.', maxTokens: 100, temperature: 0.7 }
    );
    assert.strictEqual(request.body.max_tokens, 100);
    assert.strictEqual(request.body.temperature, 0.7);
    assert.ok(!('reasoning_effort' in request.body));
    translator.apiKeys = {
      openaiModel: 'saved-custom-model',
      geminiModel: 'saved-gemini',
      claudeModel: 'saved-claude',
    };
    assert.strictEqual(translator.resolveProvider('chatgpt').model, 'saved-custom-model');
    assert.strictEqual(translator.resolveProvider('gemini').model, 'saved-gemini');
    assert.strictEqual(translator.resolveProvider('claude').model, 'saved-claude');
    assert.deepStrictEqual(Translator.PROVIDER_MODEL_PRESETS.openai, [
      'gpt-6.3-astra',
      'gpt-6.2-astra',
      'gpt-6.2-sol',
      'gpt-6.1-terra',
      'gpt-6-luna',
      'gpt-6.1-sol',
      'gpt-6-sol',
      'gpt-5.6-sol',
    ]);
    assert.deepStrictEqual(Translator.PROVIDER_MODEL_PRESETS.gemini, [
      'gemini-4-carbon',
      'gemini-4-neon',
      'gemini-helium',
      'gemini-4-hydrogen',
      'gemini-3.8-flash',
      'gemini-3.6-flash',
      'gemini-3.5-flash-lite',
      'gemini-3.1-pro-preview',
    ]);
    assert.deepStrictEqual(Translator.PROVIDER_MODEL_PRESETS.claude, [
      'claude-fable-5-2',
      'claude-opus-5-6',
      'claude-sonnet-5-6',
      'claude-opus-5-5',
      'claude-sonnet-5-5',
      'claude-haiku-5-5',
      'claude-fable-5-1',
      'claude-opus-5',
      'claude-sonnet-5',
    ]);
    // A user who never chose a model gets the new defaults.
    assert.deepStrictEqual(
      [
        Translator.PROVIDER_DEFAULTS.openai.model,
        Translator.PROVIDER_DEFAULTS.gemini.model,
        Translator.PROVIDER_DEFAULTS.claude.model,
      ],
      ['gpt-6.2-sol', 'gemini-4-hydrogen', 'claude-sonnet-5-5']
    );
    const fresh = translator.hydrateApiConfig({});
    assert.strictEqual(fresh.openaiModel, 'gpt-6.2-sol');
    assert.strictEqual(fresh.geminiModel, 'gemini-4-hydrogen');
    assert.strictEqual(fresh.claudeModel, 'claude-sonnet-5-5');
    // Saved retired ids move to their successor; everything else stays as typed.
    for (const [saved, expected] of [
      [{ claudeModel: 'claude-opus-4-5' }, { claudeModel: 'claude-opus-5-5' }],
      [{ claudeModel: 'claude-opus-4-5-20251101' }, { claudeModel: 'claude-opus-5-5' }],
      [{ claudeModel: 'claude-haiku-4-5' }, { claudeModel: 'claude-haiku-5-5' }],
      [{ claudeModel: 'claude-haiku-4-5-20251001' }, { claudeModel: 'claude-haiku-5-5' }],
      [{ geminiModel: 'gemini-3.7-flash' }, { geminiModel: 'gemini-3.8-flash' }],
      [{ geminiModel: 'gemini-3.5-flash' }, { geminiModel: 'gemini-3.6-flash' }],
      [{ claudeModel: 'claude-sonnet-5' }, { claudeModel: 'claude-sonnet-5' }],
      [{ geminiModel: 'gemini-3.5-flash-lite' }, { geminiModel: 'gemini-3.5-flash-lite' }],
      [{ claudeModel: 'my-own-claude-proxy-model' }, { claudeModel: 'my-own-claude-proxy-model' }],
      [{ openaiModel: 'gpt-5.5' }, { openaiModel: 'gpt-5.5' }],
      [{ openaiModel: 'gpt-6-sol' }, { openaiModel: 'gpt-6-sol' }],
    ]) {
      const hydrated = translator.hydrateApiConfig(saved);
      for (const [key, value] of Object.entries(expected))
        assert.strictEqual(hydrated[key], value, JSON.stringify(saved));
    }
  } finally {
    axios.post = originalPost;
  }
}

async function testCleanup() {
  // Execute the actual argument builders without starting/downloading an ASR model.
  const source = fs.readFileSync(path.join(__dirname, '../src/main/services/transcription.js'), 'utf8');
  const context = vm.createContext({
    os,
    path,
    console: { log() {} },
    fs: { existsSync: () => true },
    app: { isPackaged: false },
    SOURCE_ROOT: '/fixture',
    VAD_MODEL_NAME: 'silero.bin',
    FASTER_WHISPER_MODEL: 'large-v2',
    getFasterWhisperModelsDir: () => '/fixture/models',
    process: { env: {} },
    getGpuInfo: () => ({ gpus: ['RTX 5080', 'RTX 5070'] }),
    ORIGINAL_CUDA_VISIBLE_DEVICES: undefined,
  });
  const functions = [
    'applyGpuSelection',
    'configureExtraction',
    'getWhisperCppSettings',
    'isAsciiPath',
    'relativeArgPath',
    'getWhisperVadArgs',
    'buildFasterWhisperArgs',
  ];
  vm.runInContext(
    'let reduceRepetition = true; let naturalSegmentation = true; let _vulkanDevice = null;\n' +
      source.match(/^const SYNC_ASIA_LINE_LANGUAGES = .*$/m)[0] +
      '\n' +
      functions
        .map((name) => {
          const match = source.match(new RegExp(`function ${name}\\([^]*?\\n\\}`));
          assert.ok(match, `missing function ${name}`);
          return match[0];
        })
        .join('\n'),
    context
  );
  for (const enabled of [true, false]) {
    context.configureExtraction({ reduceRepetition: enabled });
    for (const device of ['cpu', 'cuda', 'vulkan']) {
      const args = context.getWhisperCppSettings(device);
      assert.strictEqual(args.includes('-mc'), enabled);
      if (enabled) assert.strictEqual(args[args.indexOf('-mc') + 1], '0');
      assert.strictEqual(context.getWhisperVadArgs('/fixture/whisper-cpp').includes('--vad'), enabled);
    }
    for (const gpu of [false, true]) {
      const args = context.buildFasterWhisperArgs('fixture.wav', '/out', 'en', gpu);
      assert.strictEqual(args[args.indexOf('--vad_filter') + 1], enabled ? 'True' : 'False');
      const formats = args.indexOf('--output_format');
      assert.strictEqual(args.slice(formats + 1, formats + 3).join(' '), 'srt json', 'JSON has the detected language');
    }
  }
  context.configureExtraction({});
  assert.ok(context.getWhisperCppSettings('cpu').includes('-mc'), 'repetition control defaults on');
  // Sync engine --threads: 4 to 8 by logical CPUs as before, never above the physical cores when they are known.
  const realOs = context.os;
  const syncThreads = (logical, physical) => {
    context.os = { cpus: () => new Array(logical).fill({}) };
    const args = context.buildFasterWhisperArgs('fixture.wav', '/out', 'en', false, false, null, physical);
    return Number(args[args.indexOf('--threads') + 1]);
  };
  assert.deepStrictEqual(
    [syncThreads(12, 6), syncThreads(32, 16), syncThreads(8, 4), syncThreads(4, 2), syncThreads(3, 3)],
    [6, 8, 4, 2, 3]
  );
  assert.deepStrictEqual([syncThreads(12, null), syncThreads(2, null)], [8, 4], 'unknown core count: as before');
  context.os = realOs;
  // Sync engine line preset: --standard (42 characters) for a known non-Asian language, --standard_asia otherwise.
  const syncPreset = (language) =>
    context
      .buildFasterWhisperArgs('fixture.wav', '/out', language, false)
      .filter((arg) => arg.startsWith('--standard'))
      .join(' ');
  assert.deepStrictEqual(['en', 'de', 'ru', 'ar'].map(syncPreset), new Array(4).fill('--standard'));
  assert.deepStrictEqual(
    ['ko', 'ja', 'zh', 'yue', 'th', 'auto', null].map(syncPreset),
    new Array(7).fill('--standard_asia')
  );
  // The Vulkan build gets -dev only when the probe chose a discrete GPU (vulkanDiscreteDevice); CUDA and CPU never.
  assert.ok(!context.getWhisperCppSettings('vulkan').includes('-dev'));
  vm.runInContext('_vulkanDevice = 1', context);
  const vulkanArgs = context.getWhisperCppSettings('vulkan');
  assert.strictEqual(vulkanArgs[vulkanArgs.indexOf('-dev') + 1], '1');
  for (const device of ['cuda', 'cpu']) assert.ok(!context.getWhisperCppSettings(device).includes('-dev'), device);
  vm.runInContext('_vulkanDevice = null', context);

  // 특정 GPU 지정: 존재하는 번호만 적용하고, 자동/없는 번호는 지정을 푼다.
  const env = context.process.env;
  context.configureExtraction({ device: 'cuda:1' });
  assert.strictEqual(env.CUDA_VISIBLE_DEVICES, '1');
  assert.strictEqual(env.CUDA_DEVICE_ORDER, 'PCI_BUS_ID');
  context.configureExtraction({ device: 'cuda:2' });
  assert.strictEqual(env.CUDA_VISIBLE_DEVICES, undefined, 'missing GPU index must not hide every GPU');
  context.applyGpuSelection('cuda:0');
  context.applyGpuSelection('auto');
  assert.strictEqual(env.CUDA_VISIBLE_DEVICES, undefined);
  assert.doesNotMatch(source, /--gpu-reset/, 'GPU reset restarts the Windows display driver');

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-cleanup-test-'));
  const input = path.join(dir, 'original.wav');
  fs.writeFileSync(input, 'synthetic media: extraction is stubbed');
  const original = fs.readFileSync(input);
  const texts = ['>> Hello there', '[music]', '(sighs) Please stay', '2\npeople are waiting', '>> [applause]', '♪♪'];
  let raw = texts.map((text, i) => `${i + 1}\n00:00:0${i},000 --> 00:00:0${i + 1},000\n${text}`).join('\n\n') + '\n';
  const handlers = new Map();
  const notices = [];
  let configured;
  registerTranscriptionHandlers(
    { handle: (name, handler) => handlers.set(name, handler) },
    {
      configureExtraction(payload) {
        configured = payload;
      },
      resetStop() {},
      isStopped: () => false,
      async extractSingleFile(_file, _model, _language, _device, staging) {
        fs.writeFileSync(staging, raw);
        return staging;
      },
    }
  );
  const event = { sender: { isDestroyed: () => false, send: (_channel, text) => notices.push(text) } };
  try {
    for (const reduceRepetition of [false, true])
      for (const removeSpeakerTags of [false, true])
        for (const removeSDH of [false, true]) {
          const result = await handlers.get(C.EXTRACT_SUBTITLES)(event, {
            filePath: input,
            reduceRepetition,
            cleanup: { removeSpeakerTags, removeSDH },
            outputOptions: { directory: dir, policy: 'rename' },
          });
          assert.strictEqual(result.success, true);
          assert.strictEqual(configured.reduceRepetition, reduceRepetition);
          const saved = fs.readFileSync(result.srtFile, 'utf8').trim().split('\n\n');
          const expected = texts.filter(
            (text) => !removeSDH || !['[music]', '♪♪', ...(removeSpeakerTags ? ['>> [applause]'] : [])].includes(text)
          );
          assert.strictEqual(saved.length, expected.length);
          saved.forEach((block, i) => {
            const lines = block.split('\n');
            const expectedText = (removeSpeakerTags ? expected[i].replace(/^>> /, '') : expected[i]).replace('\n', ' ');
            assert.strictEqual(lines[0], String(i + 1));
            assert.strictEqual(lines.slice(2).join(' '), expectedText);
            const originalIndex = texts.indexOf(expected[i]);
            assert.strictEqual(lines[1], `00:00:0${originalIndex},000 --> 00:00:0${originalIndex + 1},000`);
          });
          assert.deepStrictEqual(fs.readFileSync(input), original);
        }
    raw = '1\n00:00:00,000 --> 00:00:01,000\n[music]\n';
    const allSound = await handlers.get(C.EXTRACT_SUBTITLES)(event, { filePath: input, cleanup: { removeSDH: true } });
    assert.ok(fs.readFileSync(allSound.srtFile, 'utf8').includes('[music]'), 'never silently save an empty file');
    assert.ok(notices.some((text) => text.includes('would remove all lines')));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true }); // Only this test's mkdtemp fixture.
  }
}

async function testErrorLogLocation() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-log-location-'));
  const sourceRoot = path.join(__dirname, '../src/main');
  const calls = [];
  let openError = '';
  let revealThrows = false;
  const loggerModule = { exports: {} };
  vm.runInNewContext(fs.readFileSync(path.join(sourceRoot, 'services/error-logger.js'), 'utf8'), {
    require,
    module: loggerModule,
    __dirname: path.join(sourceRoot, 'services'),
  });
  const logger = loggerModule.exports;
  logger.setElectronApp({ getPath: () => path.join(dir, 'profile with spaces') });
  const settingsFile = path.join(sourceRoot, 'ipc/settings.js');
  const requireSettings = require('module').createRequire(settingsFile);
  const settingsModule = { exports: {} };
  vm.runInNewContext(fs.readFileSync(settingsFile, 'utf8'), {
    module: settingsModule,
    __dirname: path.dirname(settingsFile),
    process,
    console,
    require(id) {
      if (id === '../services/error-logger') return logger;
      if (id === 'electron')
        return {
          shell: {
            showItemInFolder(file) {
              if (revealThrows) throw new Error('Synthetic reveal failure');
              calls.push(['reveal', file]);
            },
            async openPath(folder) {
              calls.push(['open', folder]);
              return openError;
            },
          },
        };
      return requireSettings(id);
    },
  });
  const handlers = new Map();
  settingsModule.exports.registerSettingsHandlers(
    { handle: (name, fn) => handlers.set(name, fn) },
    {},
    { translator: {} }
  );
  const open = handlers.get('open-error-log-location');
  try {
    const missing = await open({}, '/untrusted/client/path');
    assert.strictEqual(missing.success, true);
    assert.strictEqual(missing.exists, false);
    const logPath = logger.getLogPath();
    assert.deepStrictEqual(calls, [['open', path.dirname(logPath)]]);
    assert.ok(!fs.existsSync(logPath), 'opening the folder must not create a fake log');
    openError = 'Synthetic shell failure';
    assert.strictEqual((await open()).success, false);
    openError = '';
    fs.writeFileSync(logPath, 'Synthetic private path and message; never returned to renderer.');
    const original = fs.readFileSync(logPath);
    const existing = await open({}, '/untrusted/client/path');
    assert.strictEqual(existing.success, true);
    assert.strictEqual(existing.exists, true);
    assert.deepStrictEqual(Object.keys(existing).sort(), ['exists', 'success']);
    assert.deepStrictEqual(calls.at(-1), ['reveal', logPath]);
    assert.deepStrictEqual(fs.readFileSync(logPath), original);
    revealThrows = true;
    assert.strictEqual((await open()).success, false);
    assert.strictEqual(logger.getDiagnosticSummary().lastFailure, 'none');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true }); // Only this test's mkdtemp fixture.
  }
}

// Settings > About: the app data folder, its size and the speech models outside it (a separate ASCII folder).
async function testAppDataInfo() {
  const { getAppDataInfo } = require('../src/main/services/app-data');
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-app-data-'));
  try {
    const userData = path.join(root, 'whispersubtranslate');
    fs.mkdirSync(path.join(userData, '_models'), { recursive: true });
    fs.writeFileSync(path.join(userData, '_models', 'ggml-tiny.bin'), Buffer.alloc(3000));
    fs.writeFileSync(path.join(userData, 'translation-config-safe.json'), Buffer.alloc(200));
    const inside = await getAppDataInfo({ userDataDir: userData, speechModelsDir: path.join(userData, '_models') });
    assert.deepStrictEqual(inside, { dir: userData, portable: false, modelsDir: null, bytes: 3200 });
    const elsewhere = path.join(root, 'ascii', '_models');
    fs.mkdirSync(elsewhere, { recursive: true });
    fs.writeFileSync(path.join(elsewhere, 'ggml-base.bin'), Buffer.alloc(1000));
    const outside = await getAppDataInfo({ userDataDir: userData, speechModelsDir: elsewhere });
    assert.strictEqual(outside.modelsDir, elsewhere);
    assert.strictEqual(outside.bytes, 4200);
    const portable = path.join(root, 'portable-data');
    fs.mkdirSync(portable);
    const portableInfo = await getAppDataInfo({
      userDataDir: portable,
      speechModelsDir: path.join(portable, '_models'),
    });
    assert.deepStrictEqual(portableInfo, { dir: portable, portable: true, modelsDir: null, bytes: 0 });
    // The same folder by another name (an 8.3 short name on Windows, a link here) with the models not downloaded yet.
    if (process.platform !== 'win32') {
      const alias = path.join(root, 'alias');
      fs.symlinkSync(portable, alias);
      const viaAlias = await getAppDataInfo({ userDataDir: portable, speechModelsDir: path.join(alias, '_models') });
      assert.strictEqual(viaAlias.modelsDir, null);
    }
  } finally {
    fs.rmSync(root, { recursive: true, force: true }); // Only this test's mkdtemp fixture.
  }
  console.log('[AppData] folder, size, portable-data and models outside it (ok)');
}

async function testAutosaveOwnership() {
  const source = fs.readFileSync(path.join(__dirname, '../src/renderer/features/settings.js'), 'utf8');
  const start = source.indexOf('async function autoSaveSettings()');
  assert.ok(start >= 0);
  let config = { preferredService: 'mymemory', openaiModel: 'older-custom-model', localModelId: 'mt3-7b-q4' };
  let finishLoad;
  let saved;
  const selected = {
    modelSelect: 'large-v3-turbo',
    languageSelect: 'en',
    deviceSelect: 'auto',
    translationSelect: 'local',
    uiLanguageSelect: 'ko',
  };
  const autoSave = vm.runInNewContext(`(${source.slice(start, source.indexOf('\n}', start) + 2)})`, {
    console: { log() {}, error: console.error },
    document: { getElementById: (id) => (id in selected ? { value: selected[id] } : null) },
    window: {
      electronAPI: {
        loadApiKeys: () => {
          const snapshot = { ...config };
          return new Promise((resolve) => {
            finishLoad = () => resolve({ success: true, keys: snapshot });
          });
        },
        saveApiKeys: async (patch) => {
          saved = { ...patch };
          config = { ...config, ...patch };
          return { success: true };
        },
      },
    },
  });
  const pending = autoSave();
  config.preferredService = 'local';
  config.openaiModel = 'newer-custom-model';
  finishLoad?.();
  await pending;
  assert.strictEqual(config.preferredService, 'local', 'an older UI autosave must not overwrite a newer choice');
  assert.strictEqual(config.openaiModel, 'newer-custom-model', 'unrelated provider settings must be preserved');
  assert.strictEqual(config.localModelId, 'mt3-7b-q4', 'autosave of the main selects must not reset the local model');
  assert.deepStrictEqual(saved, {
    selectedModel: 'large-v3-turbo',
    selectedLanguage: 'en',
    selectedDevice: 'auto',
    selectedTranslation: 'local',
    uiLanguage: 'ko',
  });
}

// The key test in Settings: DeepL rejects a Free key typed without its ":fx" (deepl-node sends such a key to the Pro
// endpoint), and the row says that a Free key needs it, in every interface language. A key that ends in ":fx" and a
// used-up quota keep their rows.
async function testDeeplKeyWithoutFxInKeyTest() {
  const { mergeTemporaryKeys } = require('../src/main/ipc/settings');
  const I18N = vm.runInNewContext(`${fs.readFileSync(path.join(__dirname, '../locales/i18n.js'), 'utf8')}; I18N`);
  const providers = fs.readFileSync(path.join(__dirname, '../src/renderer/features/providers.js'), 'utf8');
  const realGetUsage = deepl.Translator.prototype.getUsage;
  const error = console.error;
  console.error = () => {};
  // The renderer's own key test, with the main-process check behind it as the VALIDATE_API_KEYS handler runs it.
  const keyTest = async (key, uiLang, failure) => {
    deepl.Translator.prototype.getUsage = async () => {
      throw failure;
    };
    const elements = { deeplApiKey: { value: key }, apiKeyStatus: { style: {}, textContent: '' } };
    let results;
    const context = vm.createContext({
      I18N,
      currentUiLang: uiLang,
      cachedDefaultPrompt: '',
      document: {
        addEventListener() {},
        querySelectorAll: () => [],
        getElementById: (id) => elements[id] || null,
      },
      window: {
        electronAPI: {
          validateApiKeys: async (tempKeys) => {
            const checker = new Translator();
            checker.apiKeys = mergeTemporaryKeys(checker.apiKeys, tempKeys);
            results = await checker.validateApiKeys();
            return { success: true, results: structuredClone(results) };
          },
        },
      },
    });
    vm.runInContext(providers, context);
    await context.testApiKeys();
    return { row: elements.apiKeyStatus.textContent, failure: results.failures.deepl };
  };
  try {
    const rejected = new deepl.AuthorizationError('Authorization failure, check auth_key');
    for (const uiLang of ['ko', 'en', 'ja', 'zh', 'pl']) {
      const d = I18N[uiLang];
      const withoutFx = await keyTest('free-key', uiLang, rejected);
      assert.deepStrictEqual(withoutFx.failure, { cause: 'keyWithoutFx', status: null });
      assert.strictEqual(withoutFx.row, `✗ DeepL ${d.apiTestFail}: ${d.apiTestCause.keyWithoutFx}`);
      assert.ok(withoutFx.row.includes(':fx'), uiLang);
      const withFx = await keyTest('free-key:fx', uiLang, rejected);
      assert.deepStrictEqual(withFx.failure, { cause: 'key', status: null });
      assert.strictEqual(withFx.row, `✗ DeepL ${d.apiTestFail}: ${d.apiTestCause.key}`);
      const quota = await keyTest(
        'free-key',
        uiLang,
        new deepl.QuotaExceededError('Quota for this billing period has been exceeded')
      );
      assert.strictEqual(quota.failure.cause, 'other');
      for (const row of [withFx.row, quota.row]) assert.ok(!row.includes(':fx'), `${uiLang}: ${row}`);
    }
  } finally {
    deepl.Translator.prototype.getUsage = realGetUsage;
    console.error = error;
  }
}

// A model list or key check with a changed base URL never sends the saved key there.
function testTemporaryKeysKeepSavedKeysHome() {
  const { mergeTemporaryKeys } = require('../src/main/ipc/settings');
  const saved = {
    openai: 'sk-saved',
    openaiBaseUrl: 'https://api.openai.com/v1',
    claude: 'ck-saved',
    claudeBaseUrl: '',
  };
  assert.strictEqual(mergeTemporaryKeys(saved, { openaiBaseUrl: 'http://evil.example/v1' }).openai, '');
  assert.strictEqual(
    mergeTemporaryKeys(saved, { openaiBaseUrl: 'http://proxy.example/v1', openai: 'sk-typed' }).openai,
    'sk-typed'
  );
  assert.strictEqual(mergeTemporaryKeys(saved, { openaiBaseUrl: 'https://api.openai.com/v1/' }).openai, 'sk-saved');
  assert.strictEqual(mergeTemporaryKeys(saved, { claudeBaseUrl: '' }).claude, 'ck-saved', 'default address');
  assert.strictEqual(mergeTemporaryKeys(saved, { geminiModel: 'x' }).openai, 'sk-saved');
}

// Update check: worker once per UTC day with the install id, GitHub without an id otherwise.
async function testUpdateCheckUsageCount() {
  const { checkForUpdates } = require('../src/main/ipc/settings');
  const hydrated = new Translator().hydrateApiConfig({});
  assert.strictEqual(hydrated.autoDownloadUpdates, false, 'automatic updates default off (no startup check)');
  assert.strictEqual(hydrated.usageStats, false, 'usage statistics default off');
  const off = new Translator().hydrateApiConfig({ autoDownloadUpdates: false, usageStats: false });
  assert.strictEqual(off.autoDownloadUpdates || off.usageStats, false, 'both settings can be turned off');
  const on = new Translator().hydrateApiConfig({ autoDownloadUpdates: true, usageStats: true });
  assert.strictEqual(on.autoDownloadUpdates, true, 'an explicit opt-in stays on');
  assert.strictEqual(on.usageStats, true, 'an explicit statistics opt-in stays on');
  assert.strictEqual(hydrated.qwenMaxSequences, 4, 'Qwen parallel cap defaults to 4');
  assert.strictEqual(new Translator().hydrateApiConfig({ qwenMaxSequences: 2 }).qwenMaxSequences, 2);
  assert.strictEqual(
    new Translator().hydrateApiConfig({ qwenMaxSequences: 3 }).qwenMaxSequences,
    4,
    'invalid cap falls back'
  );
  assert.strictEqual(new Translator().hydrateApiConfig({ qwenMaxSequences: '8' }).qwenMaxSequences, 8);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-usage-'));
  const originalGet = axios.get;
  const requests = [];
  let workerFails = false;
  const release = {
    tag_name: 'v9.0.0',
    name: 'Cueaxis v9.0.0',
    html_url: 'https://github.com/Blue-B/Cueaxis/releases/tag/v9.0.0',
    assets: [],
  };
  axios.get = async (url) => {
    requests.push(url);
    if (url.startsWith('https://worker.test/') && workerFails) throw new Error('worker down');
    return { data: release };
  };
  const day1 = new Date('2026-12-01T10:00:00Z');
  const day2 = new Date('2026-12-02T00:30:00Z');
  const options = (now, endpoint = 'https://worker.test') => ({ endpoint, userDataDir: dir, now });
  const idFile = path.join(dir, 'usage-id.json');
  try {
    let result = await checkForUpdates({ uiLanguage: 'en' }, options(day1, ''));
    assert.strictEqual(result.hasUpdate, true);
    assert.strictEqual(result.latestVersion, '9.0.0');
    assert.deepStrictEqual(requests, ['https://api.github.com/repos/Blue-B/Cueaxis/releases/latest']);
    assert.ok(!fs.existsSync(idFile), 'no endpoint: no install id is created');

    requests.length = 0;
    await checkForUpdates({ uiLanguage: 'en', usageStats: false }, options(day1));
    assert.ok(
      requests.every((url) => url.startsWith('https://api.github.com/')),
      'statistics off: GitHub only'
    );
    assert.ok(!fs.existsSync(idFile), 'statistics off: no install id');

    requests.length = 0;
    await checkForUpdates({ uiLanguage: 'en' }, options(day1));
    assert.ok(
      requests.every((url) => url.startsWith('https://api.github.com/')),
      'statistics unset (the default): GitHub only'
    );
    assert.ok(!fs.existsSync(idFile), 'statistics unset: no install id');

    requests.length = 0;
    result = await checkForUpdates({ uiLanguage: 'ja', usageStats: true }, { userDataDir: dir, now: day1 });
    assert.strictEqual(result.hasUpdate, true);
    assert.strictEqual(requests.length, 1);
    const sent = new URL(requests[0]);
    const { installId } = JSON.parse(fs.readFileSync(idFile, 'utf8'));
    assert.strictEqual(sent.origin, 'https://wst-update.foliyo.workers.dev');
    assert.strictEqual(sent.pathname, '/v1/update');
    assert.deepStrictEqual([...sent.searchParams.keys()], ['v', 'lang', 'id'], 'no OS or CPU');
    assert.strictEqual(sent.searchParams.get('lang'), 'ja');
    assert.strictEqual(sent.searchParams.get('id'), installId);
    assert.match(installId, /^[0-9a-f-]{36}$/);

    requests.length = 0;
    await checkForUpdates({ uiLanguage: 'ja', usageStats: true }, options(new Date('2026-12-01T23:59:00Z')));
    assert.ok(
      requests.every((url) => url.startsWith('https://api.github.com/')),
      'second start of the day: no id'
    );

    requests.length = 0;
    workerFails = true;
    result = await checkForUpdates({ uiLanguage: 'ja', usageStats: true }, options(day2));
    assert.strictEqual(result.hasUpdate, true, 'worker failure falls back to GitHub');
    assert.strictEqual(requests.length, 2);
    assert.ok(requests[1].startsWith('https://api.github.com/') && !requests[1].includes(installId));
    workerFails = false;
    requests.length = 0;
    await checkForUpdates({ uiLanguage: 'ja', usageStats: true }, options(day2));
    assert.ok(requests[0].startsWith('https://worker.test/'), 'a failed report is retried the same day');
    assert.strictEqual(new URL(requests[0]).searchParams.get('id'), installId, 'the install id is stable');

    release.html_url = 'https://evil.example/release';
    assert.strictEqual((await checkForUpdates({ usageStats: false }, options(day2))).hasUpdate, false);
    // The banner opens this project's release page only, not another GitHub repository's.
    release.html_url = 'https://github.com/evil/Cueaxis/releases/tag/v9.0.0';
    result = await checkForUpdates({ usageStats: false }, options(day2));
    assert.deepStrictEqual([result.hasUpdate, result.error], [false, 'Invalid release URL']);
    release.html_url = 'https://github.com/blue-b/cueaxis/releases/tag/v9.0.0';
    assert.strictEqual((await checkForUpdates({ usageStats: false }, options(day2))).hasUpdate, true, 'any case');
  } finally {
    axios.get = originalGet;
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

// Settings > About: the check at start is shown without a new request; the button asks GitHub directly (no install
// id), at most once every 15 s, and a newer version found there is offered like one found at start.
async function testManualUpdateCheck() {
  const { checkForUpdatesNow, rememberUpdateCheck } = require('../src/main/ipc/settings');
  const appUpdater = require('../src/main/services/app-updater');
  const current = require('../package.json').version;
  const originalGet = axios.get;
  const requests = [];
  let tag = `v${current}`;
  axios.get = async (url) => {
    requests.push(url);
    return {
      data: { tag_name: tag, name: tag, html_url: `https://github.com/Blue-B/Cueaxis/releases/tag/${tag}`, assets: [] },
    };
  };
  const sender = { isDestroyed: () => false, send() {} };
  const settings = { autoDownloadUpdates: false };
  const savedStatus = appUpdater._updater.status;
  const originalOffer = appUpdater.offer;
  try {
    rememberUpdateCheck({ hasUpdate: false, currentVersion: current, latestVersion: current });
    let view = await checkForUpdatesNow(sender, settings);
    assert.strictEqual(requests.length, 0, 'the About page reuses the check at start');
    assert.deepStrictEqual([view.currentVersion, view.latestVersion, view.hasUpdate], [current, current, false]);
    await checkForUpdatesNow(sender, settings, { force: true });
    assert.strictEqual(requests.length, 0, 'a second check within 15 s answers from the last one');

    rememberUpdateCheck({ hasUpdate: false, error: 'offline' });
    tag = 'v99.0.0';
    view = await checkForUpdatesNow(sender, settings);
    assert.strictEqual(requests.length, 0, 'with automatic updates off, opening About starts no check');
    assert.strictEqual(view.error, 'offline', 'the failed check is shown, not retried');
    view = await checkForUpdatesNow(sender, settings, { force: true });
    assert.deepStrictEqual(requests, ['https://api.github.com/repos/Blue-B/Cueaxis/releases/latest'], 'GitHub, no id');
    assert.strictEqual(view.latestVersion, '99.0.0');
    assert.strictEqual(view.hasUpdate, true);
    assert.strictEqual(view.status?.latestVersion, '99.0.0', 'the banner status comes back to show');
    assert.strictEqual(appUpdater._updater.status?.latestVersion, '99.0.0', 'offered like an update found at start');

    // Two clicks at once share one request.
    rememberUpdateCheck({ hasUpdate: false, error: 'offline' });
    requests.length = 0;
    await Promise.all([
      checkForUpdatesNow(sender, settings, { force: true }),
      checkForUpdatesNow(sender, settings, { force: true }),
    ]);
    assert.strictEqual(requests.length, 1);

    // Within 15 s the button answers from the last check but still offers it, so a failed download starts again.
    const offered = [];
    appUpdater.offer = (result, autoDownload) => offered.push([result.latestVersion, autoDownload]);
    requests.length = 0;
    await checkForUpdatesNow(sender, { autoDownloadUpdates: true }, { force: true });
    assert.strictEqual(requests.length, 0, 'within 15 s: no new request');
    assert.deepStrictEqual(offered, [['99.0.0', true]], 'the update found is offered again');
    await checkForUpdatesNow(sender, settings, { force: true });
    assert.deepStrictEqual(offered[1], ['99.0.0', false], 'a manual check with automatic updates off only banners');
    await checkForUpdatesNow(sender, settings);
    assert.strictEqual(offered.length, 2, 'opening the About page offers nothing');
  } finally {
    axios.get = originalGet;
    appUpdater.offer = originalOffer;
    appUpdater._updater.status = savedStatus;
  }
}

// "Automatically update" turned back on offers the update the last check found at once (no restart).
async function testAutoDownloadToggle() {
  const settingsFile = path.join(__dirname, '../src/main/ipc/settings.js');
  const requireSettings = require('module').createRequire(settingsFile);
  const calls = [];
  const fakeUpdater = {
    ...requireSettings('../services/app-updater'),
    disable: () => calls.push('disable'),
    enable: () => calls.push('enable'),
    offer: (result, autoDownload) => {
      calls.push(['offer', result.latestVersion, autoDownload]);
      return { hasUpdate: true, latestVersion: result.latestVersion, state: 'available' };
    },
  };
  const settingsModule = { exports: {} };
  vm.runInNewContext(fs.readFileSync(settingsFile, 'utf8'), {
    module: settingsModule,
    __dirname: path.dirname(settingsFile),
    process,
    console,
    require: (id) => {
      if (id === '../services/app-updater') return fakeUpdater;
      if (id === '../services/translation-config') return { settingsWereReset: () => true };
      return requireSettings(id);
    },
  });
  const handlers = new Map();
  settingsModule.exports.registerSettingsHandlers(
    { handle: (name, fn) => handlers.set(name, fn) },
    {},
    { translator: { saveApiKeys: () => true, loadApiKeys: () => ({}) }, applyGpuSelection() {} }
  );
  const sent = [];
  const event = { sender: { isDestroyed: () => false, send: (channel, status) => sent.push([channel, status.state]) } };
  const save = handlers.get(C.SAVE_API_KEYS);
  await save(event, { autoDownloadUpdates: true });
  assert.deepStrictEqual(calls, ['enable'], 'no update found yet: nothing to offer');
  settingsModule.exports.rememberUpdateCheck({ hasUpdate: true, latestVersion: '99.0.0' });
  calls.length = 0;
  await save(event, { autoDownloadUpdates: false });
  await save(event, { autoDownloadUpdates: true });
  assert.deepStrictEqual(calls, ['disable', 'enable', ['offer', '99.0.0', true]]);
  assert.deepStrictEqual(sent, [[C.UPDATE_AVAILABLE, 'available']], 'the banner gets the new state');
  calls.length = 0;
  await save(event, { uiLanguage: 'en' });
  assert.deepStrictEqual(calls, [], 'other settings leave the updater alone');
  assert.strictEqual(handlers.get(C.LOAD_API_KEYS)().settingsReset, true, 'the renderer learns about a reset');
}

// A history.json that could not be read (damaged, or locked by another program at startup) is renamed aside before the
// first save replaces it, and clearing the history also removes such copies.
async function testUnreadableHistoryKept() {
  const { registerHistoryHandlers } = require('../src/main/ipc/history');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-unreadable-history-'));
  const file = path.join(dir, 'history.json');
  const backups = () => fs.readdirSync(dir).filter((name) => /^history\.json\.unreadable-.+\.bak$/.test(name));
  const start = () => {
    const handlers = {};
    registerHistoryHandlers({ handle: (name, handler) => (handlers[name] = handler) }, { getPath: () => dir });
    return handlers;
  };
  const quiet = console.warn;
  const { readFileSync, renameSync } = fs;
  console.warn = () => {};
  try {
    const entry = { name: 'new.mp4', ts: 2 };
    for (const damaged of ['[{"name":"old.mp4","ts":1}', '{"name":"old.mp4"}', '']) {
      fs.writeFileSync(file, damaged);
      const history = start();
      assert.deepStrictEqual(history['history-load']().list, []);
      assert.strictEqual(history['history-save'](null, [entry]).success, true);
      assert.strictEqual(backups().length, 1, damaged);
      assert.strictEqual(fs.readFileSync(path.join(dir, backups()[0]), 'utf8'), damaged);
      assert.deepStrictEqual(JSON.parse(fs.readFileSync(file, 'utf8')), [entry]);
      // Only the unread file is set aside, not every later save.
      assert.strictEqual(history['history-save'](null, [entry]).success, true);
      assert.strictEqual(backups().length, 1, damaged);
      fs.rmSync(path.join(dir, backups()[0]));
    }

    // Locked while the app started, readable again when the first job is saved: the entries are not lost.
    const old = JSON.stringify([{ name: 'old.mp4', ts: 1 }]);
    fs.writeFileSync(file, old);
    const history = start();
    fs.readFileSync = (target, ...args) => {
      if (target === file) throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' });
      return readFileSync(target, ...args);
    };
    assert.strictEqual(history['history-load']().success, false);
    fs.readFileSync = readFileSync;
    // It cannot be renamed yet: the save fails and the file stays as it is.
    fs.renameSync = (from, to) => {
      if (from === file) throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' });
      return renameSync(from, to);
    };
    assert.strictEqual(history['history-save'](null, [entry]).success, false);
    assert.strictEqual(fs.readFileSync(file, 'utf8'), old);
    fs.renameSync = renameSync;
    assert.strictEqual(history['history-save'](null, [entry]).success, true);
    assert.strictEqual(fs.readFileSync(path.join(dir, backups()[0]), 'utf8'), old);

    // Clear history: the copy holds file names too.
    const sender = { executeJavaScript: async () => {}, session: { flushStorageData: async () => {} } };
    assert.strictEqual((await history['secure-clear-history']({ sender })).success, true);
    assert.deepStrictEqual(fs.readdirSync(dir), []);

    // A readable history, or none, is saved without a copy.
    const fresh = start();
    fresh['history-load']();
    fresh['history-save'](null, [entry]);
    start()['history-load']();
    fresh['history-save'](null, [entry]);
    assert.deepStrictEqual(fs.readdirSync(dir), ['history.json']);
  } finally {
    Object.assign(fs, { readFileSync, renameSync });
    console.warn = quiet;
    fs.rmSync(dir, { recursive: true, force: true });
  }
  console.log('[History] an unreadable history.json is renamed aside before a save (ok)');
}

// A settings file that exists but cannot be read once safeStorage works (copied from another PC or Windows account,
// or damaged) is kept under a backup name, and the app starts from the defaults with statistics off. Before `ready`
// (safeStorage not available yet) nothing is judged and nothing changes.
function testUnreadableSettingsReset() {
  require('electron');
  const electronPath = require.resolve('electron');
  const originalElectron = require.cache[electronPath].exports;
  const configPath = require.resolve('../src/main/services/translation-config');
  const originalConfig = require.cache[configPath];
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-unreadable-settings-'));
  const load = (userData, available, ready = true) => {
    require.cache[electronPath].exports = {
      app: { getPath: () => userData, isReady: () => ready },
      safeStorage: {
        isEncryptionAvailable: () => available,
        encryptString: (text) => Buffer.from(`safe:${text}`, 'utf8'),
        decryptString: (buffer) => {
          const text = buffer.toString('utf8');
          if (!text.startsWith('safe:')) throw new Error('encrypted for another account');
          return text.slice(5);
        },
      },
    };
    delete require.cache[configPath];
    return require(configPath);
  };
  const defaults = () => ({ usageStats: true, autoDownloadUpdates: true, firstRunDone: false });
  const hydrate = (config) => ({ ...defaults(), ...config });
  const backupsOf = (userData, name) =>
    fs.readdirSync(userData).filter((file) => file.startsWith(`${name}.unreadable-`) && file.endsWith('.bak'));
  const quiet = { error: console.error, warn: console.warn };
  console.error = console.warn = () => {};
  try {
    const cases = [
      [
        'another-account',
        'translation-config-safe.json',
        JSON.stringify({ data: Buffer.from('x').toString('base64') }),
      ],
      ['truncated', 'translation-config-safe.json', '{"data":"c2FmZTp7'],
      ['legacy-damaged', 'translation-config-encrypted.json', '{"data":"00:zz"}'],
    ];
    for (const [name, fileName, bytes] of cases) {
      const userData = path.join(dir, name);
      fs.mkdirSync(userData);
      const file = path.join(userData, fileName);
      fs.writeFileSync(file, bytes);
      let config = load(userData, false);
      assert.deepStrictEqual(config.loadConfig(hydrate, defaults), defaults(), `${name}: before ready`);
      assert.strictEqual(fs.readFileSync(file, 'utf8'), bytes, `${name}: before ready the file is left alone`);
      assert.strictEqual(config.settingsWereReset(), false);

      config = load(userData, true);
      assert.deepStrictEqual(config.loadConfig(hydrate, defaults), { ...defaults(), usageStats: false }, name);
      assert.strictEqual(config.settingsWereReset(), true);
      const backups = backupsOf(userData, fileName);
      assert.strictEqual(backups.length, 1, `${name}: kept under a backup name`);
      assert.strictEqual(fs.readFileSync(path.join(userData, backups[0]), 'utf8'), bytes);
      // The reset is saved: later reads and saves keep statistics off and leave the backup alone.
      assert.strictEqual(config.loadConfig(hydrate, defaults).usageStats, false);
      assert.strictEqual(config.saveConfig({ uiLanguage: 'ko' }, hydrate, defaults).config.usageStats, false);
      const next = load(userData, true);
      assert.deepStrictEqual(
        [next.loadConfig(hydrate, defaults).uiLanguage, next.settingsWereReset()],
        ['ko', false],
        `${name}: the next start reads the new file`
      );
      assert.deepStrictEqual(backupsOf(userData, fileName), backups);
    }

    // macOS answers safeStorage before `ready`: the early read judges nothing either.
    const early = path.join(dir, 'early-macos');
    fs.mkdirSync(early);
    const unreadableSafe = JSON.stringify({ data: Buffer.from('x').toString('base64') });
    fs.writeFileSync(path.join(early, 'translation-config-safe.json'), unreadableSafe);
    let config = load(early, true, false);
    assert.deepStrictEqual(config.loadConfig(hydrate, defaults), defaults(), 'early macOS read');
    assert.strictEqual(config.settingsWereReset(), false);
    assert.deepStrictEqual(fs.readdirSync(early), ['translation-config-safe.json']);

    // An unreadable safeStorage file next to a readable legacy file: the legacy settings are used and moved to
    // safeStorage, and the unreadable file is kept under a backup name first (never before `ready`).
    const crypto = require('crypto');
    const legacyKey = crypto.createHash('sha256').update('whisper-sub-translate-secure-key-2024-32bytes!!').digest();
    const iv = crypto.randomBytes(16);
    const cipher = crypto.createCipheriv('aes-256-cbc', legacyKey, iv);
    const legacyData = `${iv.toString('hex')}:${cipher.update('{"uiLanguage":"ja"}', 'utf8', 'hex')}${cipher.final('hex')}`;
    const both = path.join(dir, 'unreadable-and-legacy');
    fs.mkdirSync(both);
    const safe = path.join(both, 'translation-config-safe.json');
    const legacy = path.join(both, 'translation-config-encrypted.json');
    fs.writeFileSync(safe, unreadableSafe);
    fs.writeFileSync(legacy, JSON.stringify({ data: legacyData }));
    config = load(both, true, false);
    assert.strictEqual(config.loadConfig(hydrate, defaults).uiLanguage, 'ja');
    assert.strictEqual(fs.readFileSync(safe, 'utf8'), unreadableSafe, 'before ready the unreadable file stays');
    assert.ok(fs.existsSync(legacy));
    config = load(both, true);
    assert.strictEqual(config.loadConfig(hydrate, defaults).uiLanguage, 'ja');
    const kept = backupsOf(both, 'translation-config-safe.json');
    assert.strictEqual(kept.length, 1, 'the unreadable file is backed up before the migration writes');
    assert.strictEqual(fs.readFileSync(path.join(both, kept[0]), 'utf8'), unreadableSafe);
    assert.strictEqual(load(both, true).loadConfig(hydrate, defaults).uiLanguage, 'ja', 'migrated');
  } finally {
    Object.assign(console, quiet);
    require.cache[electronPath].exports = originalElectron;
    if (originalConfig) require.cache[configPath] = originalConfig;
    else delete require.cache[configPath];
    fs.rmSync(dir, { recursive: true, force: true }); // Only this test's mkdtemp fixture.
  }
}

// Settings a newer version wrote survive this version's loads and saves (going back and saving once must not erase
// them), but are never returned to the renderer; unknown keys sent by the renderer are not stored.
function testUnknownSettingsCarried() {
  const crypto = require('crypto');
  require('electron');
  const electronPath = require.resolve('electron');
  const originalElectron = require.cache[electronPath].exports;
  const configPath = require.resolve('../src/main/services/translation-config');
  const originalConfig = require.cache[configPath];
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-unknown-settings-'));
  const load = (userData, available) => {
    require.cache[electronPath].exports = {
      app: { getPath: () => userData },
      safeStorage: {
        isEncryptionAvailable: () => available,
        encryptString: (text) => Buffer.from(`safe:${text}`, 'utf8'),
        decryptString: (buffer) => buffer.toString('utf8').slice(5),
      },
    };
    delete require.cache[configPath];
    return require(configPath);
  };
  const translator = new Translator();
  const hydrate = (config) => translator.hydrateApiConfig(config);
  const defaults = () => translator.getDefaultConfig();
  const safeFile = (userData) => path.join(userData, 'translation-config-safe.json');
  const legacyFile = (userData) => path.join(userData, 'translation-config-encrypted.json');
  const readSafe = (userData) =>
    JSON.parse(
      Buffer.from(JSON.parse(fs.readFileSync(safeFile(userData), 'utf8')).data, 'base64')
        .toString()
        .slice(5)
    );
  // The legacy AES format of translation-config.js (its key and byte layout never change).
  const legacyKey = crypto.createHash('sha256').update('whisper-sub-translate-secure-key-2024-32bytes!!').digest();
  const writeLegacy = (userData, config) => {
    const iv = crypto.randomBytes(16);
    const cipher = crypto.createCipheriv('aes-256-cbc', legacyKey, iv);
    const data = `${iv.toString('hex')}:${cipher.update(JSON.stringify(config), 'utf8', 'hex')}${cipher.final('hex')}`;
    fs.writeFileSync(legacyFile(userData), JSON.stringify({ data }));
  };
  const readLegacy = (userData) => {
    const [iv, data] = JSON.parse(fs.readFileSync(legacyFile(userData), 'utf8')).data.split(':');
    const decipher = crypto.createDecipheriv('aes-256-cbc', legacyKey, Buffer.from(iv, 'hex'));
    return JSON.parse(decipher.update(data, 'hex', 'utf8') + decipher.final('utf8'));
  };
  const newer = { newerSetting: { mode: 'x', list: [1, 2] }, newerFlag: false };
  const noUnknown = (config, label) =>
    assert.ok(
      !['newerSetting', 'newerFlag', 'rendererExtra'].some((key) => Object.hasOwn(config, key)),
      `${label}: no unknown key is returned`
    );
  const quiet = { log: console.log, error: console.error, warn: console.warn };
  console.log = console.error = console.warn = () => {};
  try {
    // safeStorage file: load, then save from the renderer.
    const safeDir = path.join(dir, 'safe');
    fs.mkdirSync(safeDir);
    const stored = { deepl: 'deepl-key', uiLanguage: 'ja', ...newer };
    fs.writeFileSync(
      safeFile(safeDir),
      JSON.stringify({ data: Buffer.from(`safe:${JSON.stringify(stored)}`).toString('base64') })
    );
    let config = load(safeDir, true);
    const loaded = config.loadConfig(hydrate, defaults);
    noUnknown(loaded, 'load');
    assert.strictEqual(loaded.deepl, 'deepl-key');
    const saved = config.saveConfig({ uiLanguage: 'ko', rendererExtra: 'x' }, hydrate, defaults);
    assert.strictEqual(saved.result, true);
    noUnknown(saved.config, 'save');
    let file = readSafe(safeDir);
    assert.deepStrictEqual([file.newerSetting, file.newerFlag], [newer.newerSetting, false], 'unknown keys are kept');
    assert.deepStrictEqual([file.uiLanguage, file.deepl], ['ko', 'deepl-key']);
    assert.ok(!Object.hasOwn(file, 'rendererExtra'), 'an unknown key from the renderer is not stored');
    config.saveConfig({ selectedModel: 'large-v3-turbo' }, hydrate, defaults);
    file = readSafe(safeDir);
    assert.deepStrictEqual([file.newerSetting, file.selectedModel], [newer.newerSetting, 'large-v3-turbo']);

    // Legacy AES file migrated to safeStorage on load.
    const migrateDir = path.join(dir, 'migrate');
    fs.mkdirSync(migrateDir);
    writeLegacy(migrateDir, { openai: 'openai-key', ...newer });
    config = load(migrateDir, true);
    noUnknown(config.loadConfig(hydrate, defaults), 'migration');
    assert.ok(!fs.existsSync(legacyFile(migrateDir)));
    file = readSafe(migrateDir);
    assert.deepStrictEqual(
      [file.newerSetting, file.openai],
      [newer.newerSetting, 'openai-key'],
      'kept by the migration'
    );

    // Legacy AES save (no safeStorage).
    const legacyDir = path.join(dir, 'legacy');
    fs.mkdirSync(legacyDir);
    writeLegacy(legacyDir, { ...newer });
    config = load(legacyDir, false);
    noUnknown(config.saveConfig({ uiLanguage: 'pl', rendererExtra: 'x' }, hydrate, defaults).config, 'legacy save');
    file = readLegacy(legacyDir);
    assert.deepStrictEqual([file.newerSetting, file.uiLanguage], [newer.newerSetting, 'pl'], 'kept by a legacy save');
    assert.ok(!Object.hasOwn(file, 'rendererExtra'));
  } finally {
    Object.assign(console, quiet);
    require.cache[electronPath].exports = originalElectron;
    if (originalConfig) require.cache[configPath] = originalConfig;
    else delete require.cache[configPath];
    fs.rmSync(dir, { recursive: true, force: true }); // Only this test's mkdtemp fixture.
  }
}

// Sending an error report posts the payload the main process built last; an object from the renderer is ignored.
async function testSendErrorReportUsesBuiltPayload() {
  const { registerSettingsHandlers } = require('../src/main/ipc/settings');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wst-report-send-'));
  const handlers = new Map();
  registerSettingsHandlers(
    { handle: (name, fn) => handlers.set(name, fn) },
    { getPath: () => dir },
    { translator: {}, getGpuStatus: () => ({}) }
  );
  const originalPost = axios.post;
  const posts = [];
  axios.post = async (url, body) => {
    posts.push({ url, body });
    return { status: 201, data: { ok: true } };
  };
  try {
    const before = await handlers.get(C.SEND_ERROR_REPORT)({}, { injected: 'x' });
    assert.deepStrictEqual(before, { success: false, error: 'invalid report' }, 'nothing built yet: nothing sent');
    assert.strictEqual(posts.length, 0);
    const built = handlers.get(C.BUILD_ERROR_REPORT)({}, { error: 'ENOENT', friendly: 'Missing file.', lines: ['a'] });
    const result = await handlers.get(C.SEND_ERROR_REPORT)({}, { error: 'raw C:\\Users\\bob\\secret.mp4', extra: 1 });
    assert.strictEqual(result.success, true);
    assert.strictEqual(posts.length, 1);
    assert.deepStrictEqual(posts[0].body.payload, built.payload, 'the built payload is sent, not the renderer object');
    assert.ok(!JSON.stringify(posts[0].body).includes('secret.mp4'));
  } finally {
    axios.post = originalPost;
    fs.rmSync(dir, { recursive: true, force: true }); // Only this test's mkdtemp fixture.
  }
}

function testSyncBlackwellCpu() {
  // RTX 50(Compute 12.x)은 싱크 엔진이 지원하지 않는다: getGpuInfo가 그 GPU를 표시하고(화면 안내), 싱크는 그 GPU에서 CPU로 돈다.
  const source = fs.readFileSync(path.join(__dirname, '../src/main/services/transcription.js'), 'utf8');
  const gpuInfo = (smi) => {
    const context = vm.createContext({
      console: { log() {} },
      execFileSync: () => smi,
      windowsSystemBinary: (name) => name,
    });
    vm.runInContext(
      'let _gpuInfoCache = null;\n' +
        source.match(/const CUDA12_MIN_COMPUTE = [^]*?const SYNC_UNSUPPORTED_COMPUTE = [\d.]+;/)[0] +
        '\n' +
        source.match(/function parseNvidiaSmiGpus\([^]*?\n\}/)[0] +
        '\n' +
        source.match(/function getGpuInfo\([^]*?\n\}/)[0] +
        '\ngetGpuInfo();',
      context
    );
    return vm.runInContext('getGpuInfo()', context);
  };
  const rtx50 = gpuInfo('NVIDIA GeForce RTX 5080, 12.0\nNVIDIA GeForce RTX 3060, 8.6\n');
  assert.deepStrictEqual(
    [rtx50.syncCpuOnly, rtx50.cudaCompatible, [...rtx50.computeCaps], [...rtx50.syncUnsupported]],
    [true, true, [12, 8.6], [true, false]]
  );
  for (const smi of ['NVIDIA GeForce RTX 4090, 8.9', 'NVIDIA GeForce RTX 2060, 7.5', 'Tesla M60, 5.2'])
    assert.strictEqual(gpuInfo(smi).syncCpuOnly, false, smi);
  // 'cuda:N'이면 그 GPU, 아니면 어느 GPU라도 RTX 50이면 CUDA가 없는 것처럼 CPU 한 번만 시도한다.
  const engineRun = source.slice(source.indexOf('async function runFasterWhisperExtraction('));
  assert.match(
    engineRun,
    /syncGpuIndex === undefined \? !!gpuInfo\.syncCpuOnly : !!gpuInfo\.syncUnsupported\?\.\[Number\(syncGpuIndex\)\]/
  );
  assert.match(engineRun, /const cudaAvailable = isCudaAvailable\(\) && !syncGpuUnsupported;/);
  assert.match(
    engineRun,
    /requestedDevice === 'cpu' \|\| !cudaAvailable\s*\? \[\{ useGpu: false, computeType: 'int8' \}\]/
  );
  // 화면: 싱크 모델을 고르고 그 GPU가 있을 때만 다섯 언어 안내를 보인다.
  const settings = fs.readFileSync(path.join(__dirname, '../src/renderer/features/settings.js'), 'utf8');
  assert.match(
    settings,
    /gpuIndex === undefined \? _gpuStatusData\?\.syncCpuOnly : _gpuStatusData\?\.syncUnsupported\[Number\(gpuIndex\)\]/
  );
  assert.match(settings, /blackwellNote\.style\.display = isSync && syncOnCpu \? '' : 'none'/);
  for (const lang of ['ko', 'en', 'ja', 'zh', 'pl']) {
    const text = JSON.parse(
      fs.readFileSync(path.join(__dirname, `../locales/${lang}.json`), 'utf8')
    ).deviceSyncBlackwellNote;
    // The note names no graphics-card model (the check decides which cards it applies to) and points at Turbo.
    assert.ok(text && !/RTX/.test(text) && text.includes('Large v3 Turbo'), lang);
  }
}

// UI text rules, in every language: no middle dot, no long dash, no graphics-card model name.
function testUiTextRules() {
  const dir = path.join(__dirname, '../locales');
  for (const file of fs.readdirSync(dir).filter((name) => /^(\w+\.json|i18n\.functions\.js)$/.test(name))) {
    const text = fs.readFileSync(path.join(dir, file), 'utf8').replace(/^\s*\/\/.*$/gm, '');
    const hit = text.match(/.*[·・—].*|.*RTX \d.*/);
    assert.ok(!hit, `${file}: ${hit && hit[0].trim()}`);
  }
}

function testLauncherSandboxStat() {
  const source = fs.readFileSync(path.join(__dirname, 'start.js'), 'utf8');
  for (const code of ['ENOENT', 'EACCES', 'ELOOP', null]) {
    let launchArgs;
    const context = vm.createContext({
      console: { warn() {} },
      process: { platform: 'linux', env: { ELECTRON_RUN_AS_NODE: '1' }, argv: ['node', 'start.js'] },
      require(name) {
        if (name === 'electron') return '/fixture/electron';
        if (name === 'node:path') return path;
        if (name === 'node:fs')
          return {
            statSync() {
              if (code) throw Object.assign(new Error(code), { code });
              return { mode: 0o4755 };
            },
          };
        if (name === 'node:child_process')
          return {
            spawn(_binary, args, options) {
              launchArgs = args;
              assert.ok(!('ELECTRON_RUN_AS_NODE' in options.env));
              return { on() {} };
            },
          };
        throw new Error(`Unexpected module ${name}`);
      },
    });
    vm.runInContext(source, context);
    assert.strictEqual(launchArgs.includes('--no-sandbox'), code !== null, code || 'setuid');
  }
}

async function testProcessingFitStopRestart() {
  // Stop while either preflight await is pending, then start a new run before the old check resolves.
  for (const pendingCheck of ['status', 'fit']) {
    let resolveCheck;
    const deferred = new Promise((resolve) => {
      resolveCheck = resolve;
    });
    let submissions = 0;
    let confirmations = 0;
    const context = vm.createContext({
      console: { log() {}, error: console.error },
      document: { getElementById: (id) => ({ value: id === 'translationSelect' ? 'local' : 'en' }) },
      localStorage: { getItem: () => null },
      isProcessing: true,
      shouldStop: false,
      translationSessionActive: false,
      currentProcessingIndex: -1,
      _processingEpoch: 1,
      _outputBatchId: 'batch-1',
      _stoppedAt: 0,
      fileQueue: [{ path: 'sample.srt', status: 'pending' }],
      currentUiLang: 'en',
      I18N: { en: { langNames: { ko: 'Korean' }, processingFile: () => '', translationStarting2: () => '' } },
      window: {
        electronAPI: {
          localModelFit() {},
          localModelStatus: () => (pendingCheck === 'status' ? deferred : Promise.resolve({ installed: false })),
          stopCurrentProcess() {},
          translateSubtitle: async () => {
            submissions++;
            return { success: true };
          },
        },
      },
      localModelFitWarning: () => (pendingCheck === 'fit' ? deferred : Promise.resolve('warning')),
      getSelectedLocalModelId: () => 'mt3-1.8b',
      MODEL_CATALOG: [{ id: 'hy-mt-mt3-1.8b', hyId: 'mt3-1.8b', name: 'Hy-MT3 1.8B', size: '1.35 GB' }],
      catalogDownloadInFlight: () => null, // no download of the model is running
      askModelDownload: async () => {
        confirmations++;
        return true;
      },
      updateQueueDisplay() {},
      updateUIMode() {},
      stopIndeterminate() {},
      stopProgressAnimation() {},
      addOutput() {},
      setProgressTarget() {},
      resetProgress() {},
      saveFileToHistory() {},
      getTranslationLabel: () => 'local',
      getSelectedTargetLangs: () => ['ko'],
      getOutputOptions: () => ({}),
    });
    for (const file of ['queue.js', 'processing.js'])
      vm.runInContext(fs.readFileSync(path.join(__dirname, '../src/renderer/features', file), 'utf8'), context);
    context.updateQueueDisplay = () => {};
    context.updateUIMode = () => {};
    const stale = context.continueProcessing();
    await Promise.resolve();
    await Promise.resolve();
    context.stopProcessing();
    context.shouldStop = false;
    context.isProcessing = true;
    const restarted = context.continueProcessing();
    resolveCheck(pendingCheck === 'status' ? { installed: false } : 'warning');
    await Promise.all([stale, restarted]);
    assert.strictEqual(submissions, 1, `${pendingCheck}: only the new run submits work`);
    assert.strictEqual(confirmations, 1, `${pendingCheck}: only the new run confirms`);
    assert.strictEqual(context.isProcessing, true, 'stale check must not reset the new run');
  }
}

async function run() {
  testLauncherSandboxStat();
  await testProcessingFitStopRestart();
  testSyncBlackwellCpu();
  testUiTextRules();
  await testAutosaveOwnership();
  await testModels();
  await testCleanup();
  await testErrorLogLocation();
  await testAppDataInfo();
  await testUpdateCheckUsageCount();
  await testManualUpdateCheck();
  await testAutoDownloadToggle();
  testUnreadableSettingsReset();
  await testUnreadableHistoryKept();
  testUnknownSettingsCarried();
  await testSendErrorReportUsesBuiltPayload();
  testTemporaryKeysKeepSavedKeysHome();
  await testDeeplKeyWithoutFxInKeyTest();
  console.log(
    '[SettingsRuntime] provider requests, saved selections, cleanup/atomic outputs and private error-log location (ok; no paid API/ASR call)'
  );
}
if (require.main === module)
  run().catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
module.exports = run;
