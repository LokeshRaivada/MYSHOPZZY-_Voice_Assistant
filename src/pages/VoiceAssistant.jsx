import React, { useEffect, useCallback, useState } from 'react';
import VoiceVisualizer from '../components/VoiceVisualizer';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { useVoiceAssistant } from '../hooks/useVoiceAssistant';

export function VoiceAssistant({
  backendOnline = false,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
  authUser = null,
  resumeRequest = null,
  onNotify,
}) {
  const handleSessionEnded = useCallback(
    (payload) => {
      if (payload?.summary) {
        onNotify?.(`Call ended. Record saved (${payload.summary})`);
      } else {
        onNotify?.('Call ended.');
      }
    },
    [onNotify]
  );

  const [callDirection, setCallDirection] = useState('inbound');

  const voice = useVoiceAssistant({
    backendOnline,
    onSessionEnded: handleSessionEnded,
  });

  // Handle Reopen & Continue requests from Conversation History
  useEffect(() => {
    if (!resumeRequest?.conversationId || !backendOnline) return;
    voice.startConversation({
      resumeConversationId: resumeRequest.conversationId,
      preferredLanguage: resumeRequest.language || 'English',
      callDirection,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resumeRequest?.nonce]);

  const handleStartCall = (selectedDirection) => {
    if (!backendOnline) {
      onNotify?.('Backend is offline. Start backend services to place a live sales call.');
      return;
    }
    voice.startConversation({ callDirection: selectedDirection || callDirection });
  };

  if (!backendOnline) {
    return (
      <div className="voice-page-shell">
        <BackendOfflineNotice
          title="MyShopzzy AI Sales Service Offline"
          message={
            backendError ||
            'Cannot reach the backend server. Start PostgreSQL and FastAPI to begin a live sales call.'
          }
          onRetry={onRetryConnection}
          retrying={retryingConnection}
        />
      </div>
    );
  }

  return (
    <div className="voice-page-shell phone-calling-shell">
      <VoiceVisualizer
        callPhase={voice.callPhase}
        assistantState={voice.assistantState}
        processingSubphase={voice.processingSubphase}
        endedCallInfo={voice.endedCallInfo}
        isSessionActive={voice.isSessionActive}
        isMuted={voice.isMuted}
        language={voice.language}
        detectedLanguage={voice.detectedLanguage}
        formattedDuration={voice.formattedDuration}
        audioLevels={voice.audioLevels}
        aiAudioLevels={voice.aiAudioLevels}
        voiceActivityDetected={voice.voiceActivityDetected}
        errorMessage={voice.errorMessage}
        ttsNotice={voice.ttsNotice}
        customerName={authUser?.role === 'CUSTOMER' ? authUser?.full_name || '' : ''}
        activeSpeakerId={voice.selectedCallVoiceId || voice.activeSpeakerId}
        clonedVoice={voice.clonedVoice}
        callDirection={callDirection}
        onChangeCallDirection={setCallDirection}
        onChangeVoice={voice.changeTestVoice}
        onStartCall={handleStartCall}
        onEndCall={voice.endConversation}
        onToggleMute={voice.toggleMute}
        onInterrupt={voice.interruptSpeech}
        onChangeLanguage={voice.changeLanguage}
      />
    </div>
  );
}

export default VoiceAssistant;
