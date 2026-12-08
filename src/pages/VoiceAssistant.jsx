import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Info, RefreshCw } from 'lucide-react';
import VoiceVisualizer from '../components/VoiceVisualizer';
import VoiceControls from '../components/VoiceControls';
import ConversationPanel from '../components/ConversationPanel';
import CustomerPanel from '../components/CustomerPanel';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { useVoiceAssistant } from '../hooks/useVoiceAssistant';
import { voiceApi } from '../services/api';

export function VoiceAssistant({
  backendOnline = false,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
  authUser = null,
  resumeRequest = null,
  onNotify,
}) {
  const [liveSessionMessages, setLiveSessionMessages] = useState([]);
  const [streamingAiMessage, setStreamingAiMessage] = useState(null);

  const activeTextConvIdRef = useRef(null);

  const appendMessage = useCallback((speaker, text) => {
    const now = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    });
    const msg = {
      id: `ws-msg-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      speaker,
      text,
      timestamp: now,
    };

    setLiveSessionMessages((prev) => [...prev, msg]);
  }, []);

  const handleAiStreamStart = useCallback((payload) => {
    setStreamingAiMessage({
      utteranceId: payload.utterance_id || '',
      text: '',
    });
  }, []);

  const handleAiStreamDelta = useCallback((delta, payload) => {
    setStreamingAiMessage((prev) => {
      if (
        prev &&
        payload?.utterance_id &&
        prev.utteranceId &&
        prev.utteranceId !== payload.utterance_id
      ) {
        return { utteranceId: payload.utterance_id, text: delta };
      }
      return {
        utteranceId: payload?.utterance_id || prev?.utteranceId || '',
        text: `${prev?.text || ''}${delta}`,
      };
    });
  }, []);

  const handleAiStreamCancel = useCallback(() => {
    setStreamingAiMessage(null);
  }, []);

  const handleWsAiMessage = useCallback(
    (payload) => {
      setStreamingAiMessage(null);
      const sourceNote =
        payload.sources && payload.sources.length > 0
          ? ` [${payload.sources[0].document_name} · #${payload.sources[0].chunk_index}]`
          : '';
      appendMessage('HEITS AI', `${payload.text}${sourceNote}`);
    },
    [appendMessage]
  );

  const handleUserSpeechTranscript = useCallback(
    (transcript) => {
      appendMessage('Customer', transcript);
    },
    [appendMessage]
  );

  const handleSessionRestored = useCallback(
    (messages, convId) => {
      setStreamingAiMessage(null);
      setLiveSessionMessages(messages);
      onNotify?.(`Reopened conversation (${String(convId).slice(0, 8)}).`);
    },
    [onNotify]
  );

  const handleSessionEnded = useCallback(
    (payload) => {
      setStreamingAiMessage(null);
      if (payload?.summary) {
        onNotify?.(`Conversation saved: ${payload.summary}`);
      }
    },
    [onNotify]
  );

  const voice = useVoiceAssistant({
    backendOnline,
    onAiMessage: handleWsAiMessage,
    onAiStreamStart: handleAiStreamStart,
    onAiStreamDelta: handleAiStreamDelta,
    onAiStreamCancel: handleAiStreamCancel,
    onUserTranscript: handleUserSpeechTranscript,
    onSessionRestored: handleSessionRestored,
    onSessionEnded: handleSessionEnded,
  });

  // Handle Reopen & Continue requests from Conversation History
  useEffect(() => {
    if (!resumeRequest?.conversationId || !backendOnline) return;
    setLiveSessionMessages([]);
    voice.startConversation({
      resumeConversationId: resumeRequest.conversationId,
      preferredLanguage: resumeRequest.language || null,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resumeRequest?.nonce]);

  const handleStartNewConversation = () => {
    if (!backendOnline) {
      onNotify?.('Backend is offline. Start backend services to begin a live voice session.');
      return;
    }
    activeTextConvIdRef.current = null;
    setLiveSessionMessages([]);
    setStreamingAiMessage(null);
    voice.startConversation();
  };

  const handleOrbAction = () => {
    if (!voice.isSessionActive) {
      handleStartNewConversation();
      return;
    }
    if (
      voice.assistantState === 'assistant_speaking' ||
      voice.assistantState === 'processing'
    ) {
      voice.interruptSpeech('orb_interrupt');
      return;
    }
    voice.toggleMute();
  };

  const handleSendMessage = async (text) => {
    if (!backendOnline) {
      appendMessage('Customer', text);
      appendMessage(
        'HEITS AI',
        'Backend services are currently offline. Start the backend server and click Retry Connection to ask questions from your knowledge base.'
      );
      return;
    }

    if (voice.wsStatus === 'connected') {
      appendMessage('Customer', text);
      voice.sendTextToWebSocket(text);
      return;
    }

    const now = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    });
    const customerMsg = {
      id: `chat-cust-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      speaker: 'Customer',
      text,
      timestamp: now,
    };
    setLiveSessionMessages((prev) => [...prev, customerMsg]);
    voice.previewDemoState('processing');

    try {
      const res = await voiceApi.sendChat({
        text,
        language: voice.language,
        conversation_id: activeTextConvIdRef.current || undefined,
      });
      const payload = res.data;
      if (payload?.conversation_id) {
        activeTextConvIdRef.current = payload.conversation_id;
      }
      handleWsAiMessage(payload);
      voice.speakResponse(payload.text, payload.language || voice.language);
    } catch (err) {
      const errMsg =
        err?.response?.data?.error?.message ||
        err?.message ||
        'Failed to reach AI backend.';
      appendMessage('HEITS AI', `Unable to process request: ${errMsg}`);
      voice.previewDemoState(voice.isSessionActive ? 'listening' : 'idle');
    }
  };

  const customerPanelData = authUser
    ? {
        id: authUser.customer_id || authUser.id,
        name: authUser.full_name,
        email: authUser.email,
        status:
          authUser.role === 'CUSTOMER' ? 'Authenticated Customer' : 'Administrator',
        preferredLanguage: voice.language,
        enquiryCategory:
          voice.wsStatus === 'connected'
            ? 'Live Voice Session'
            : 'Voice & Chat Support',
        previousSummary:
          voice.activeConversationId || activeTextConvIdRef.current
            ? `Session ${String(voice.activeConversationId || activeTextConvIdRef.current).slice(0, 8)}`
            : 'Speak naturally or ask a question below.',
        isLiveProfile: true,
      }
    : {
        id: 'Offline',
        name: 'Session Offline',
        status: 'Disconnected',
        preferredLanguage: voice.language,
        enquiryCategory: 'Voice & Chat Support',
        previousSummary: 'Connect to backend services to sign in.',
        isLiveProfile: false,
      };

  return (
    <div className="voice-page-shell">
      <div className="demo-banner" style={{ marginBottom: 0 }}>
        <div className="demo-banner-left">
          <span className="demo-tag">
            <Info size={12} />{' '}
            {!backendOnline
              ? 'Backend Offline'
              : voice.wsStatus === 'connected'
              ? 'Voice Session Live'
              : 'Assistant Ready'}
          </span>
          <span>
            {!backendOnline
              ? backendError || 'Backend services are unreachable. Live voice and knowledge answers are offline.'
              : voice.wsStatus === 'connected'
              ? `Live voice active in ${voice.language} — speak naturally anytime.`
              : 'Click Start Conversation or type a question in the chat panel.'}
          </span>
        </div>
        {!backendOnline && onRetryConnection && (
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={onRetryConnection}
            disabled={retryingConnection}
          >
            <RefreshCw size={14} className={retryingConnection ? 'spin-icon' : ''} />
            {retryingConnection ? 'Checking...' : 'Retry Connection'}
          </button>
        )}
      </div>

      {!backendOnline ? (
        <BackendOfflineNotice
          title="Voice & Knowledge Assistant Offline"
          message={
            backendError ||
            'Cannot reach the backend server. Start PostgreSQL, Ollama, and FastAPI to use voice conversations and knowledge base answers.'
          }
          onRetry={onRetryConnection}
          retrying={retryingConnection}
        />
      ) : (
        <div className="voice-workspace">
          <section className="voice-stage-card" aria-label="AI Voice Assistant Stage">
            <VoiceVisualizer
              assistantState={voice.assistantState}
              processingSubphase={voice.processingSubphase}
              isSessionActive={voice.isSessionActive}
              isMuted={voice.isMuted}
              micPermission={voice.micPermission}
              formattedDuration={voice.formattedDuration}
              connectionLabel={voice.connectionLabel}
              audioLevels={voice.audioLevels}
              errorMessage={voice.errorMessage}
              ttsState={voice.ttsState}
              ttsNotice={voice.ttsNotice}
              voiceActivityDetected={voice.voiceActivityDetected}
              language={voice.language}
              detectedLanguage={voice.detectedLanguage}
              latencyMetrics={voice.latencyMetrics}
              onOrbAction={handleOrbAction}
            />
            <VoiceControls
              assistantState={voice.assistantState}
              isSessionActive={voice.isSessionActive}
              isMuted={voice.isMuted}
              language={voice.language}
              voiceTargetLanguage={voice.voiceTargetLanguage}
              volume={voice.volume}
              ttsProvider={voice.ttsProvider}
              piperReady={voice.piperReady}
              ttsState={voice.ttsState}
              isTtsMuted={voice.isTtsMuted}
              ttsSupported={voice.ttsSupported}
              availableVoices={voice.availableVoices}
              selectedVoiceURI={voice.selectedVoiceURI}
              hasNativeVoiceForLanguage={voice.hasNativeVoiceForLanguage}
              voiceAvailability={voice.voiceAvailability}
              hasPlayableReply={Boolean(voice.lastSpokenReply?.text)}
              onStart={handleStartNewConversation}
              onEnd={voice.endConversation}
              onToggleMute={voice.toggleMute}
              onInterrupt={voice.interruptSpeech}
              onChangeLanguage={voice.changeLanguage}
              onChangeTtsProvider={voice.changeTtsProvider}
              onChangeVolume={voice.setVolume}
              onPlayTts={voice.playTts}
              onPauseTts={voice.pauseTts}
              onResumeTts={voice.resumeTts}
              onStopTts={voice.stopTts}
              onToggleTtsMute={voice.toggleTtsMute}
              onSelectVoice={voice.selectVoice}
            />
          </section>

          <ConversationPanel
            topics={[]}
            activeTopicId=""
            onSelectTopic={() => {}}
            messages={liveSessionMessages}
            streamingMessage={streamingAiMessage}
            isListening={
              (voice.assistantState === 'listening' ||
                voice.assistantState === 'user_speaking') &&
              voice.isSessionActive
            }
            isMuted={voice.isMuted}
            assistantState={voice.assistantState}
            processingSubphase={voice.processingSubphase}
            ttsState={voice.ttsState}
            isTtsMuted={voice.isTtsMuted}
            backendOnline={backendOnline}
            lastTranscript={voice.lastTranscript}
            onPlayMessage={(msgText) =>
              voice.playTts(msgText, voice.voiceTargetLanguage)
            }
            onSendDemoMessage={handleSendMessage}
          />

          <CustomerPanel customer={customerPanelData} />
        </div>
      )}
    </div>
  );
}

export default VoiceAssistant;
