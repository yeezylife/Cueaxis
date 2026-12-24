const path = require('path');
const fs = require('fs');
const { app, BrowserWindow, dialog, ipcMain, powerSaveBlocker, session } = require('electron');

const SOURCE_ROOT = path.resolve(__dirname, '../..');
let mainWindow = null;
let cleaningUp = false;
let quitRequested = false;
let relaunchAfterQuit = false;

try {
  app.setName('Cueaxis');
  app.setAppUserModelId('com.cueaxis.app');
  app.commandLine.appendSwitch('autoplay-policy', 'no-user-gesture-required');
} catch (error) {
  console.warn('[App] Failed to apply desktop identity:', error.message);
}

function resolvePortableUserData() {
  if (process.env.WHISPER_PORTABLE_DATA) return process.env.WHISPER_PORTABLE_DATA;
  const executableDirectory = app.isPackaged ? path.dirname(process.execPath) : SOURCE_ROOT;
  const marker = path.join(executableDirectory, 'portable-data');
  return fs.existsSync(marker) ? marker : null;
}

try {
  const portableDirectory = resolvePortableUserData();
  if (portableDirectory) {
    fs.mkdirSync(portableDirectory, { recursive: true });
    app.setPath('userData', portableDirectory);
  } else {
    // Moves the WhisperSubTranslate data folder of 2.5.x to Cueaxis once (services/data-folder.js).
    app.setPath('userData', require('./services/data-folder').resolveDataFolder(app.getPath('appData')));
  }
  // Model folders of 2.5.x (_models, hy-mt-models, ...) move under models/speech and models/translation.
  require('./services/data-folder').migrateModelFolders(app.getPath('userData'));
} catch (error) {
  console.warn('[Portable] Failed to redirect userData:', error.message);
}

// Opened again after this app exited while the update helper swaps its folder (packaged Windows): the helper starts
// the new version once it is done, so this launch of the old one asks it to and leaves at once, before any window.
const yieldsToUpdateSwap =
  process.platform === 'win32' &&
  app.isPackaged &&
  require('./services/update-swap-files').yieldToRunningSwap(path.dirname(process.execPath));

// One app per data folder (the lock is kept in userData). A second copy would download the same update and model files
// over the first one's, and while it runs the update cannot rename the app folder. Opening it again shows the window.
if (yieldsToUpdateSwap || !app.requestSingleInstanceLock()) {
  app.exit(0);
}
app.on('second-instance', () => {
  // Opened again while this one is closing (its clean-up can take some seconds): start once more after quitting,
  // instead of the new copy giving way to one that is about to go.
  if (cleaningUp || quitRequested) {
    relaunchAfterQuit = true;
    // The update helper may already be running without a restart: it starts the new version after the swap.
    appUpdater.requestRestart();
    return;
  }
  // macOS keeps the app running after its window is closed: opening it again opens a new window.
  if (!mainWindow || mainWindow.isDestroyed()) {
    if (app.isReady()) openMainWindow();
    return;
  }
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.show();
  mainWindow.focus();
});

// Started from Explorer, the working directory is the app folder, and every program the app starts without its own
// (a browser opened for a link, for example) inherits it. Windows cannot rename a folder that is in use as a working
// directory, so an update could not swap the app folder while such a program stays open. Nothing here uses the cwd.
if (process.platform === 'win32' && app.isPackaged) {
  try {
    // System32: always there and not writable by the user, unlike %TEMP% (a working directory is in the DLL search).
    process.chdir(path.join(process.env.SystemRoot || 'C:\\Windows', 'System32'));
  } catch (error) {
    console.warn('[App] Could not leave the app folder as working directory:', error.message);
  }
}

// Portable userData must be selected before loading services: translator and model
// modules resolve their persistent paths during initialization.
const transcription = require('./services/transcription');
const errLogger = require('./services/error-logger');
const { createWindow, isTrustedIpcSender } = require('./window');
const { registerTranscriptionHandlers } = require('./ipc/transcription');
const { registerTranslationHandlers } = require('./ipc/translation');
const { registerModelHandlers, cleanupModels } = require('./ipc/models');
const { registerFileHandlers } = require('./ipc/files');
const { registerHistoryHandlers } = require('./ipc/history');
const { checkForUpdates, rememberUpdateCheck, registerSettingsHandlers, systemUiLanguage } = require('./ipc/settings');
const appUpdater = require('./services/app-updater');
const cudaPack = require('./services/cuda-pack');
const usageStats = require('./services/usage-stats');
const C = require('../shared/ipc-channels');

// Work that pauses the NVIDIA pack installation: it runs CUDA in this process. Model downloads only use the network
// and run alongside the pack (the first-run setup downloads all three at once).
const PACK_JOB_CHANNELS = new Set([C.EXTRACT_SUBTITLES, C.TRANSLATE_SUBTITLE]);

// Work that pauses the background update download until the app is idle again.
const JOB_CHANNELS = new Set([
  C.EXTRACT_SUBTITLES,
  C.TRANSLATE_SUBTITLE,
  C.DOWNLOAD_MODEL,
  C.DOWNLOAD_SYNC_ENGINE,
  C.DOWNLOAD_SPEAKER_DIARIZATION,
  C.LOCAL_MODEL_DOWNLOAD,
]);

// Idle sleep would stop a long batch halfway, so the PC stays awake while an extraction or translation runs (the
// screen may still turn off). The block outlasts a job by some seconds: the renderer waits up to 2 s between two files
// of a batch, and a PC that has been idle for hours may suspend the moment nothing holds it awake.
const SLEEP_RELEASE_DELAY_MS = 10_000;
let runningJobs = 0;
let sleepBlocker = null;
let sleepReleaseTimer = null;

function allowSleep() {
  clearTimeout(sleepReleaseTimer);
  if (sleepBlocker !== null) powerSaveBlocker.stop(sleepBlocker);
  sleepBlocker = null;
}

async function runAwake(job) {
  runningJobs++;
  try {
    clearTimeout(sleepReleaseTimer);
    sleepBlocker ??= powerSaveBlocker.start('prevent-app-suspension');
    return await job();
  } finally {
    runningJobs--;
    if (!runningJobs) sleepReleaseTimer = setTimeout(allowSleep, SLEEP_RELEASE_DELAY_MS);
  }
}

// Development only: WST_DEV_PACK=1 together with WST_CUDA_PACK_ORIGIN=http://127.0.0.1:<port> serves the pack from a
// local mock server (see docs/CUDA-PACK-DEV.md). Without the flag, or with anything but a loopback http address, the
// origin is ignored.
function devPackOrigin() {
  if (process.env.WST_DEV_PACK !== '1') return '';
  const raw = process.env.WST_CUDA_PACK_ORIGIN || '';
  try {
    const url = new URL(raw);
    const loopback = ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname);
    return url.protocol === 'http:' && loopback ? url.origin : '';
  } catch (_error) {
    return '';
  }
}

// The NVIDIA CUDA pack (not in the Windows zip) is only managed by packaged Windows builds.
let cudaPackManager = null;
function cudaPackInstance() {
  if (!cudaPackManager) {
    cudaPackManager = cudaPack.configure({
      enabled: process.platform === 'win32' && app.isPackaged,
      manifest: require('./services/cuda-pack-manifest.json'),
      resourcesDir: process.resourcesPath,
      userDataDir: app.getPath('userData'),
      hasNvidia: () => transcription.hasNvidiaGpu(),
      testOrigin: devPackOrigin(),
    });
    let packDownloading = false; // a download started in this run: its outcome is a first-run step in the usage numbers
    cudaPackManager.onStatus((status) => {
      if (status.state === 'downloading') packDownloading = true;
      else if (packDownloading && ['active', 'failed', 'disk-space'].includes(status.state)) {
        packDownloading = false;
        const failure = `PACK_${String(status.reason || status.state)
          .toUpperCase()
          .replace(/-/g, '_')}`;
        usageStats.recordDownload(
          usageStats.statsDir(transcription.translator),
          'np',
          status.state === 'active' ? null : failure
        );
      }
      if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send(C.CUDA_PACK_STATUS, status);
    });
  }
  return cudaPackManager;
}

// 모든 IPC 핸들러는 앱 창의 렌더러가 보낸 요청만 처리한다.
const trustedIpcMain = {
  handle: (channel, handler) =>
    ipcMain.handle(channel, (event, ...args) => {
      if (!isTrustedIpcSender(event, mainWindow)) throw new Error(`Blocked IPC from untrusted sender: ${channel}`);
      if (!JOB_CHANNELS.has(channel)) return handler(event, ...args);
      if (!PACK_JOB_CHANNELS.has(channel)) return appUpdater.runJob(() => handler(event, ...args));
      // The job first waits for a running NVIDIA pack installation to roll back. A Stop pressed during that wait must
      // still cancel it, so the handler can ask whether a Stop came in since the request arrived.
      const stopsAtRequest = transcription.getStopGeneration();
      event.stoppedSinceRequest = () => transcription.getStopGeneration() !== stopsAtRequest;
      return runAwake(() => appUpdater.runJob(() => cudaPackInstance().runJob(() => handler(event, ...args))));
    }),
};

errLogger.setElectronApp(app);
registerTranscriptionHandlers(trustedIpcMain, transcription);
registerTranslationHandlers(trustedIpcMain, transcription.translator);
registerModelHandlers(trustedIpcMain, transcription, () => mainWindow);
registerFileHandlers(trustedIpcMain, () => mainWindow);
registerHistoryHandlers(trustedIpcMain, app);
registerSettingsHandlers(trustedIpcMain, app, transcription);

process.on('uncaughtException', (error) => {
  errLogger.logError('main:uncaughtException', error?.message || String(error), error);
  console.error('[uncaughtException]', error);
});
process.on('unhandledRejection', (reason) => {
  errLogger.logError('main:unhandledRejection', reason?.message || String(reason), reason);
  console.error('[unhandledRejection]', reason);
});

// Closing the window ends the app and with it a running job and the rest of the list, so that is asked first. Only the
// window's own close is asked about: app.quit() (an update restart, SIGTERM) runs before-quit, and quitRequested is set
// by the time it closes the window. A Windows shutdown ends the app without closing the window.
let closeQuestionOpen = false;
let closeConfirmed = false;

function askBeforeClosing(event) {
  if (!runningJobs || closeConfirmed || cleaningUp || quitRequested) return;
  event.preventDefault();
  if (!closeQuestionOpen) confirmClose(mainWindow);
}

async function confirmClose(window) {
  closeQuestionOpen = true;
  try {
    const lang = transcription.translator.apiKeys?.uiLanguage || systemUiLanguage();
    const text = require(`../../locales/${lang}.json`);
    const { response } = await dialog.showMessageBox(window, {
      type: 'warning',
      title: 'Cueaxis',
      message: text.closeJobTitle,
      detail: text.closeJobDetail,
      buttons: [text.closeJobKeep, text.closeJobQuit],
      defaultId: 0,
      cancelId: 0, // Esc and the dialog's own X keep working
      noLink: true,
    });
    closeConfirmed = response === 1;
  } catch (error) {
    // Without a question the window must still close.
    console.error('[App] Could not ask before closing:', error);
    closeConfirmed = true;
  } finally {
    closeQuestionOpen = false;
  }
  if (closeConfirmed && !window.isDestroyed()) window.close();
}

function openMainWindow() {
  if (mainWindow && !mainWindow.isDestroyed()) return;
  // The check at start is kept, so Settings > About shows the latest version without asking again.
  const checkAndRemember = async (...args) => {
    const result = await checkForUpdates(...args);
    rememberUpdateCheck(result);
    return result;
  };
  mainWindow = createWindow(app, transcription, checkAndRemember);
  closeConfirmed = false;
  mainWindow.on('close', askBeforeClosing);
  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

// Deny by default: the app asks for no camera, microphone, location, notifications and so on. Only writing plain text
// to the clipboard (the Copy buttons) is allowed.
const ALLOWED_PERMISSIONS = new Set(['clipboard-sanitized-write']);

app.whenReady().then(async () => {
  session.defaultSession.setPermissionRequestHandler((_contents, permission, callback) =>
    callback(ALLOWED_PERMISSIONS.has(permission))
  );
  session.defaultSession.setPermissionCheckHandler((_contents, permission) => ALLOWED_PERMISSIONS.has(permission));
  if (!app.isPackaged) {
    app.commandLine.appendSwitch('js-flags', '--expose-gc');
    try {
      // Dev runs only drop the HTTP cache (stale renderer files); clearing storage wiped the developer's settings.
      await session.defaultSession.clearCache();
    } catch (error) {
      console.log('[Cache] Failed to clear cache:', error.message);
    }
  }
  // 로컬 번역(CUDA)이 처음 초기화되기 전에 저장된 GPU 지정을 적용한다.
  try {
    // The translator was built when this module loaded, before `ready`; on Windows safeStorage cannot decrypt until
    // then, so it held the defaults (statistics and automatic updates off, no API keys). Read the saved settings again.
    transcription.translator.apiKeys = transcription.translator.loadApiKeys();
    transcription.applyGpuSelection(transcription.translator.apiKeys?.selectedDevice);
  } catch (error) {
    console.warn('[GPU] Failed to apply saved GPU selection:', error.message);
  }
  // Links an installed pack (also after an app update) before any job can ask for CUDA; downloads it if missing.
  // It asks whether an NVIDIA card is there, so it starts when that probe has answered: the probe no longer holds
  // the window back.
  transcription.warmGpuProbes();
  transcription.warmGpuInfo().then(() => cudaPackInstance().start());
  openMainWindow();
  // Leftovers of a crash or forced exit in the app's own temp folder (more than a day old, never during a job).
  transcription.sweepOldTempFiles().catch((error) => console.warn('[Temp] Sweep failed:', error.message));
  if (process.platform === 'win32' && app.isPackaged) {
    // The swap helper decides 10 s after starting this version whether to roll back to the old folder; removing that
    // folder before then would leave nothing to roll back to.
    setTimeout(() => appUpdater.cleanupLeftovers(path.dirname(process.execPath)).catch(() => {}), 60_000).unref?.();
  }
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) openMainWindow();
});
app.on('child-process-gone', (_event, details) => {
  if (details?.reason && details.reason !== 'clean-exit') {
    console.error('[child-process-gone]', JSON.stringify(details));
    errLogger.logError('main:child-process-gone', `${details.type}:${details.reason}`, details);
  }
});
app.on('before-quit', (event) => {
  if (quitRequested) return;
  event.preventDefault();
  if (cleaningUp) return;
  cleaningUp = true;
  allowSleep();
  transcription.stop();
  transcription.killInstallProcesses(); // archive extraction of a model install, which a job Stop leaves running
  Promise.allSettled([cleanupModels(), transcription.forceMemoryCleanup('cuda', true)])
    // A downloaded update the user did not restart for is swapped in after this normal exit. It is started after the
    // clean-up, so a launch that came in meanwhile is known: the swap helper then starts the new version.
    .then(() => appUpdater.applyUpdate(relaunchAfterQuit))
    .catch(() => {})
    .finally(() => {
      cleaningUp = false;
      quitRequested = true;
      // Without an update swap, a launch during clean-up gets its window now.
      if (relaunchAfterQuit && !appUpdater.isApplying?.()) app.relaunch();
      app.quit();
    });
});

process.on('SIGINT', () => app.quit());
process.on('SIGTERM', () => app.quit());
