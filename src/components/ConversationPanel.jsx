import React, { useState, useEffect, useRef } from 'react';
import { MessageSquareText, Send, Radio, Volume2 } from 'lucide-react';

const EMPTY_CHAT_SUGGESTIONS = [
  'What services do you offer?',
  'Tell me about your projects',
];

export function ConversationPanel({
  topics,
  activeTopicId,
  onSelectTopic,
  messages,
  streamingMessage = null,
  isListening,
  isMuted,
  assistantState,
  processingSubphase = '',
  ttsState = 'idle',
  isTtsMuted = false,
  backendOnline = false,
  lastTranscript,
  onPlayMessage,
  onSendDemoMessage,
}) {
  const [draft, setDraft] = useState('');
  const listRef = useRef(null);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages, streamingMessage?.text]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed) return;
    onSendDemoMessage?.(trimmed);
    setDraft('');
  };

  return (
    <section className="card conversation-panel" aria-label="Live Conversation Panel">
      <div className="card-header">
        <div className="card-title-group">
          <h2 className="card-title">
            <MessageSquareText size={18} color="var(--primary)" />
            Live Conversation
          </h2>
          <p className="card-subtitle">
            {backendOnline
              ? 'Real-time voice transcripts and grounded responses'
              : 'Connect to the backend server to start a live session'}
          </p>
        </div>
        {backendOnline ? (
          <span className="badge badge-emerald">Live</span>
        ) : (
          <span className="badge badge-rose">Offline</span>
        )}
      </div>

      {topics && topics.length > 0 && (
        <div className="topic-pills" role="tablist" aria-label="Sample conversation topics">
          {topics.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={activeTopicId === item.id}
              className={`topic-pill ${activeTopicId === item.id ? 'active' : ''}`}
              onClick={() => onSelectTopic(item.id)}
            >
              {item.topic}
            </button>
          ))}
        </div>
      )}

      <div className="chat-messages" ref={listRef}>
        {messages.length === 0 && !streamingMessage?.text ? (
          <div className="empty-state" style={{ padding: '28px 16px', margin: 'auto 0' }}>
            <MessageSquareText size={28} color="var(--primary)" />
            <strong>Start a conversation</strong>
            <span style={{ fontSize: '0.82rem', maxWidth: 320 }}>
              Press Start Conversation to speak naturally, or try a quick question below.
            </span>
            {onSendDemoMessage && (
              <div className="chat-suggestions">
                {EMPTY_CHAT_SUGGESTIONS.map((promptText) => (
                  <button
                    key={promptText}
                    type="button"
                    className="suggestion-chip"
                    onClick={() => onSendDemoMessage(promptText)}
                  >
                    {promptText}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <>
            {messages.map((msg) => {
              const isCustomer = msg.speaker === 'Customer';
              return (
                <div
                  key={msg.id}
                  className={`chat-bubble-row ${isCustomer ? 'customer' : 'ai'}`}
                >
                  <div className="chat-meta">
                    <span className="chat-speaker">{msg.speaker}</span>
                    <span>{msg.timestamp}</span>
                    {!isCustomer && onPlayMessage && (
                      <button
                        type="button"
                        onClick={() => onPlayMessage(msg.text)}
                        title="Speak this response aloud"
                        aria-label="Speak response aloud"
                        style={{
                          background: 'none',
                          border: 'none',
                          padding: 0,
                          marginLeft: 4,
                          cursor: 'pointer',
                          color: '#2563eb',
                          display: 'inline-flex',
                          alignItems: 'center',
                        }}
                      >
                        <Volume2 size={13} />
                      </button>
                    )}
                  </div>
                  <div className="chat-bubble">{msg.text}</div>
                </div>
              );
            })}
            {streamingMessage?.text && (
              <div className="chat-bubble-row ai">
                <div className="chat-meta">
                  <span className="chat-speaker">MyShopzzy AI</span>
                  <span>Streaming live...</span>
                </div>
                <div className="chat-bubble">{streamingMessage.text}</div>
              </div>
            )}
          </>
        )}
      </div>

      <div className="live-transcript-box">
        <Radio size={15} color={isListening && !isMuted ? 'var(--success)' : 'var(--primary)'} />
        <span>
          {assistantState === 'user_speaking'
            ? 'Listening to your voice...'
            : assistantState === 'processing' && processingSubphase === 'transcribing'
            ? 'Transcribing speech...'
            : assistantState === 'processing'
            ? 'Thinking and preparing response...'
            : assistantState === 'interrupted'
            ? 'Stopped — ready for your question.'
            : assistantState === 'assistant_speaking'
            ? ttsState === 'paused'
              ? 'Playback paused — click Play or Resume in Audio settings.'
              : 'Speaking response — speak or click Interrupt anytime.'
            : isTtsMuted && lastTranscript
            ? `Speaker muted · Last: "${lastTranscript}"`
            : isMuted
            ? 'Microphone muted — unmute to continue talking.'
            : isListening
            ? lastTranscript
              ? `Listening · Last: "${lastTranscript}"`
              : 'Microphone active — speak naturally anytime.'
            : lastTranscript
            ? `Last transcript: "${lastTranscript}"`
            : 'Ready for voice or text questions.'}
        </span>
      </div>

      {onSendDemoMessage && (
        <form className="chat-composer" onSubmit={handleSubmit}>
          <input
            type="text"
            className="input-control"
            placeholder={
              backendOnline
                ? 'Type a question (English, Telugu, or Hindi)...'
                : 'Type a question to try a preview reply...'
            }
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            aria-label={backendOnline ? 'Ask AI Assistant' : 'Send preview message'}
          />
          <button type="submit" className="btn btn-primary">
            <Send size={15} />
            {backendOnline ? 'Send' : 'Ask'}
          </button>
        </form>
      )}
    </section>
  );
}

export default ConversationPanel;
