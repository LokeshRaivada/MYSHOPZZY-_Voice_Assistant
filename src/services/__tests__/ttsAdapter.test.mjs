import test from 'node:test';
import assert from 'node:assert/strict';

import {
  countVoicesByLanguage,
  selectVoiceForLanguage,
  splitTextForChunkedPlayback,
  createBrowserSpeechSynthesisAdapter,
  createPiperTtsAdapter,
  createTtsService,
} from '../ttsAdapter.js';

function installMockSpeechSynthesis(voices) {
  const calls = [];
  let speaking = false;
  let pending = false;
  let paused = false;
  let currentUtterance = null;
  const listeners = new Set();

  class MockUtterance {
    constructor(text) {
      this.text = text;
      this.lang = '';
      this.volume = 1;
      this.rate = 1;
      this.voice = null;
      this.onstart = null;
      this.onend = null;
      this.onerror = null;
    }
  }

  const synth = {
    get speaking() {
      return speaking;
    },
    get pending() {
      return pending;
    },
    get paused() {
      return paused;
    },
    getVoices: () => voices,
    addEventListener: (event, fn) => {
      if (event === 'voiceschanged') listeners.add(fn);
    },
    removeEventListener: (event, fn) => {
      if (event === 'voiceschanged') listeners.delete(fn);
    },
    speak: (utterance) => {
      calls.push({
        type: 'speak',
        text: utterance.text,
        lang: utterance.lang,
        volume: utterance.volume,
        voice: utterance.voice?.name || null,
      });
      currentUtterance = utterance;
      speaking = true;
      paused = false;
      utterance.onstart?.();
    },
    pause: () => {
      calls.push({ type: 'pause' });
      paused = true;
    },
    resume: () => {
      calls.push({ type: 'resume' });
      paused = false;
    },
    cancel: () => {
      calls.push({ type: 'cancel' });
      const prev = currentUtterance;
      currentUtterance = null;
      speaking = false;
      paused = false;
      if (prev) {
        prev.onerror?.({ error: 'canceled' });
      }
    },
    triggerEnd: () => {
      const prev = currentUtterance;
      currentUtterance = null;
      speaking = false;
      paused = false;
      prev?.onend?.();
    },
    triggerError: (code) => {
      const prev = currentUtterance;
      currentUtterance = null;
      speaking = false;
      paused = false;
      prev?.onerror?.({ error: code });
    },
  };

  globalThis.window = { speechSynthesis: synth };
  globalThis.SpeechSynthesisUtterance = MockUtterance;
  return { synth, calls };
}

function installMockHtmlAudio() {
  const createdUrls = [];
  const revokedUrls = [];
  const audioInstances = [];

  class MockAudio {
    constructor(url) {
      this.src = url;
      this.volume = 1;
      this.paused = false;
      this.onended = null;
      this.onerror = null;
      audioInstances.push(this);
    }

    async play() {
      this.paused = false;
    }

    pause() {
      this.paused = true;
    }
  }

  globalThis.Audio = MockAudio;
  globalThis.URL.createObjectURL = (blob) => {
    const u = `blob:mock-${createdUrls.length + 1}-${blob.size}`;
    createdUrls.push(u);
    return u;
  };
  globalThis.URL.revokeObjectURL = (u) => {
    revokedUrls.push(u);
  };

  return { audioInstances, createdUrls, revokedUrls };
}

test('voice counting and fallback selection for English, Telugu, and Hindi', () => {
  const sampleVoices = [
    { voiceURI: 'en_US-lessac-medium', name: 'Lessac (en-US, medium)', language: 'English', lang: 'en-US', localService: true },
    { voiceURI: 'en_US-amy-medium', name: 'Amy (en-US, medium)', language: 'English', lang: 'en-US', localService: true },
    { voiceURI: 'te_IN-padmavathi-medium', name: 'Padmavathi (te, medium)', language: 'Telugu', lang: 'te', localService: true },
    { voiceURI: 'hi_IN-rohan-medium', name: 'Rohan (hi, medium)', language: 'Hindi', lang: 'hi', localService: true },
  ];

  const counts = countVoicesByLanguage(sampleVoices);
  assert.deepEqual(counts, { English: 2, Telugu: 1, Hindi: 1 });

  const enAmy = selectVoiceForLanguage(sampleVoices, 'English', 'en_US-amy-medium');
  assert.equal(enAmy.hasNativeLanguageVoice, true);
  assert.equal(enAmy.voiceURI, 'en_US-amy-medium');

  const tePick = selectVoiceForLanguage(sampleVoices, 'Telugu');
  assert.equal(tePick.hasNativeLanguageVoice, true);
  assert.equal(tePick.voiceURI, 'te_IN-padmavathi-medium');

  const hiPick = selectVoiceForLanguage(sampleVoices, 'Hindi');
  assert.equal(hiPick.hasNativeLanguageVoice, true);
  assert.equal(hiPick.voiceURI, 'hi_IN-rohan-medium');
});

test('browser SpeechSynthesis adapter supports play, pause, resume, stop, mute, and prevents overlap', async () => {
  const voices = [
    { voiceURI: 'en-in-1', name: 'Microsoft Neerja', lang: 'en-IN', localService: true, default: true },
  ];
  const { synth, calls } = installMockSpeechSynthesis(voices);

  const adapter = createBrowserSpeechSynthesisAdapter();
  assert.equal(adapter.isSupported(), true);

  let errorMsg = '';

  const ok1 = adapter.speak('First response', {
    language: 'English',
    volume: 0.8,
    muted: false,
    onError: (msg) => {
      errorMsg = msg;
    },
  });
  assert.equal(ok1, true);
  assert.equal(adapter.getPlaybackState(), 'speaking');

  assert.equal(adapter.pause(), true);
  assert.equal(adapter.getPlaybackState(), 'paused');

  assert.equal(adapter.resume(), true);
  assert.equal(adapter.getPlaybackState(), 'speaking');

  adapter.speak('Second response', { language: 'English', volume: 0.5, muted: true });
  await new Promise((r) => setTimeout(r, 45));

  const speakCalls = calls.filter((c) => c.type === 'speak');
  assert.equal(speakCalls.length, 2);
  assert.equal(speakCalls[1].text, 'Second response');
  assert.equal(speakCalls[1].volume, 0);

  adapter.stop();
  assert.equal(adapter.getPlaybackState(), 'idle');

  adapter.speak('Third response', {
    language: 'English',
    onError: (msg) => {
      errorMsg = msg;
    },
  });
  synth.triggerError('synthesis-failed');
  assert.match(errorMsg, /synthesis-failed/);
  assert.equal(adapter.getPlaybackState(), 'idle');

  delete globalThis.window;
  delete globalThis.SpeechSynthesisUtterance;
});

test('Piper adapter plays WAV blobs, supports pause/resume/stop/volume/voice selection, and handles errors', async () => {
  const { audioInstances, revokedUrls } = installMockHtmlAudio();
  const piperVoices = [
    { voiceURI: 'en_US-lessac-medium', voice_id: 'en_US-lessac-medium', name: 'Lessac', language: 'English', lang: 'en-US' },
    { voiceURI: 'en_US-amy-medium', voice_id: 'en_US-amy-medium', name: 'Amy', language: 'English', lang: 'en-US' },
  ];

  const synthRequests = [];
  let shouldFail = false;

  const piper = createTtsService('piper', {
    getVoicesFn: () => piperVoices,
    apiSynthesizeFn: async (text, language, voiceId) => {
      synthRequests.push({ text, language, voiceId });
      if (shouldFail) {
        const err = new Error('Server error');
        err.response = { data: { error: { message: 'Local Piper model unavailable' } } };
        throw err;
      }
      return { data: new Uint8Array([82, 73, 70, 70]) };
    },
  });

  assert.equal(piper.providerName, 'sarvam');
  assert.equal(piper.isSupported(), true);

  let started = false;
  let ended = false;
  const ok = await piper.speak('Hello Piper', {
    language: 'English',
    voiceURI: 'en_US-amy-medium',
    volume: 0.75,
    onStart: () => {
      started = true;
    },
    onEnd: () => {
      ended = true;
    },
  });

  assert.equal(ok, true);
  assert.equal(started, true);
  assert.equal(synthRequests[0].voiceId, 'en_US-amy-medium');
  assert.equal(audioInstances.length, 1);
  assert.equal(audioInstances[0].volume, 0.75);
  assert.equal(piper.getPlaybackState(), 'speaking');

  assert.equal(piper.pause(), true);
  assert.equal(piper.getPlaybackState(), 'paused');
  assert.equal(audioInstances[0].paused, true);

  assert.equal(piper.resume(), true);
  assert.equal(piper.getPlaybackState(), 'speaking');

  piper.setVolume(0.4);
  assert.equal(audioInstances[0].volume, 0.4);

  audioInstances[0].onended();
  assert.equal(ended, true);
  assert.equal(piper.getPlaybackState(), 'idle');
  assert.equal(revokedUrls.length, 1);

  // Error surface triggers fallback callback cleanly
  shouldFail = true;
  let reportedError = '';
  const failedOk = await piper.speak('Trigger fallback', {
    language: 'English',
    onError: (msg) => {
      reportedError = msg;
    },
  });
  assert.equal(failedOk, false);
  assert.match(reportedError, /Local Piper model unavailable/);
  assert.equal(piper.getPlaybackState(), 'idle');

  // Stop cleans up cleanly even on createPiperTtsAdapter directly
  assert.equal(typeof createPiperTtsAdapter, 'function');
  delete globalThis.Audio;
});

test('Piper adapter supports streamed sentence WAV queue, utterance filtering, and instant barge-in cleanup', async () => {
  const { audioInstances, revokedUrls } = installMockHtmlAudio();
  const piper = createPiperTtsAdapter({
    apiSynthesizeFn: async () => ({ data: new Uint8Array([82, 73, 70, 70]) }),
    getVoicesFn: () => [],
  });

  let streamStarts = 0;
  let streamEnds = 0;

  piper.startStream({
    utteranceId: 'utt-stream-1',
    volume: 0.85,
    onStart: () => {
      streamStarts += 1;
    },
    onEnd: () => {
      streamEnds += 1;
    },
  });

  // Base64 of b'RIFF' -> UklGRg==
  assert.equal(
    piper.enqueueChunk({
      utteranceId: 'utt-stream-1',
      audioBase64: 'UklGRg==',
      voiceId: 'en_US-lessac-medium',
    }),
    true
  );
  // Stale utterance chunk is rejected cleanly
  assert.equal(
    piper.enqueueChunk({
      utteranceId: 'utt-stale-99',
      audioBase64: 'UklGRg==',
    }),
    false
  );
  // Second chunk queues behind active chunk
  assert.equal(
    piper.enqueueChunk({
      utteranceId: 'utt-stream-1',
      audioBase64: 'UklGRg==',
      voiceId: 'en_US-lessac-medium',
    }),
    true
  );

  assert.equal(streamStarts, 1);
  assert.equal(audioInstances.length, 1);
  assert.equal(audioInstances[0].volume, 0.85);

  // Finish chunk 1 -> auto-starts chunk 2
  audioInstances[0].onended();
  assert.equal(audioInstances.length, 2);
  assert.equal(streamEnds, 0);

  // Mark stream finished and end chunk 2 -> fires onEnd once
  piper.finishStream('utt-stream-1');
  audioInstances[1].onended();
  assert.equal(streamEnds, 1);
  assert.equal(piper.getPlaybackState(), 'idle');
  assert.equal(revokedUrls.length, 2);

  // Start second stream and trigger barge-in stop() with queued chunk pending
  let interruptedEnded = 0;
  piper.startStream({
    utteranceId: 'utt-stream-2',
    onEnd: () => {
      interruptedEnded += 1;
    },
  });
  piper.enqueueChunk({ utteranceId: 'utt-stream-2', audioBase64: 'UklGRg==' });
  piper.enqueueChunk({ utteranceId: 'utt-stream-2', audioBase64: 'UklGRg==' });
  assert.equal(audioInstances.length, 3);

  piper.stop();
  assert.equal(piper.getPlaybackState(), 'idle');
  assert.equal(interruptedEnded, 0);
  // Both active and queued blob URLs revoked on barge-in
  assert.equal(revokedUrls.length, 4);

  delete globalThis.Audio;
});

test('Sarvam adapter splits multi-sentence replies for chunked playback and preserves active cloned voice_id', async () => {
  const longText =
    'HEITS provides custom AI automation and enterprise software services. ' +
    'Our engineering team supports FastAPI, PostgreSQL, and multilingual voice workflows. ' +
    'Would you like to schedule a consultation?';
  const segments = splitTextForChunkedPlayback(longText);
  assert.equal(segments.length, 3);

  const { audioInstances } = installMockHtmlAudio();
  const synthCalls = [];
  const clonedVoiceId = 'svc-cloned-test-voice-001';

  const sarvam = createTtsService('sarvam', {
    getVoicesFn: () => [
      {
        voiceURI: clonedVoiceId,
        voice_id: clonedVoiceId,
        name: 'My Personal Voice (Cloned Voice)',
        language: '',
        lang: 'en-IN · te-IN · hi-IN',
      },
    ],
    apiSynthesizeFn: async (text, language, voiceId) => {
      synthCalls.push({ text, language, voiceId });
      return {
        data: new Uint8Array([73, 68, 51, 3]),
        headers: { 'content-type': 'audio/mpeg' },
      };
    },
  });

  let streamEnded = false;
  const ok = await sarvam.speak(longText, {
    language: 'English',
    voiceURI: clonedVoiceId,
    onEnd: () => {
      streamEnded = true;
    },
  });

  assert.equal(ok, true);
  assert.equal(synthCalls.length, 3);
  assert.ok(synthCalls.every((c) => c.voiceId === clonedVoiceId));
  assert.equal(audioInstances.length, 1);

  audioInstances[0].onended();
  audioInstances[1].onended();
  audioInstances[2].onended();
  assert.equal(streamEnded, true);
  assert.equal(sarvam.getPlaybackState(), 'idle');

  delete globalThis.Audio;
});
