/**
 * BrailleVision — Controls Component
 *
 * Three action buttons:
 * - Speak: re-triggers TTS (ghost button)
 * - Capture: primary teal button, triggers scan
 * - Copy: copies text to clipboard with checkmark confirmation
 */

import { useState, useCallback } from 'react';

export default function Controls({
  onCapture,
  onSpeak,
  isProcessing,
  hasResult,
  isSpeaking,
}) {
  const [copyConfirm, setCopyConfirm] = useState(false);

  /**
   * Copy text to clipboard with visual confirmation
   */
  const handleCopy = useCallback(async () => {
    const outputEl = document.getElementById('braille-output');
    const text = outputEl?.textContent;

    if (!text || text === 'Awaiting scan…') return;

    try {
      await navigator.clipboard.writeText(text);
      setCopyConfirm(true);
      setTimeout(() => setCopyConfirm(false), 200);
    } catch (err) {
      console.error('Copy failed:', err);
    }
  }, []);

  return (
    <div className="controls" id="controls">
      {/* Speak Button */}
      <button
        className="controls__btn"
        onClick={onSpeak}
        disabled={!hasResult || isProcessing}
        aria-label={isSpeaking ? 'Speaking — tap to stop' : 'Speak translated text'}
        id="btn-speak"
      >
        <span className="controls__btn-icon" aria-hidden="true">
          {isSpeaking ? '⏸' : '🔊'}
        </span>
        {isSpeaking ? 'Stop' : 'Speak'}
      </button>

      {/* Capture Button (Primary) */}
      <button
        className={`controls__btn controls__btn--primary ${isProcessing ? 'controls__btn--processing' : ''}`}
        onClick={onCapture}
        disabled={isProcessing}
        aria-label={isProcessing ? 'Scanning in progress' : 'Capture and scan Braille'}
        id="btn-capture"
      >
        <span className="controls__btn-icon" aria-hidden="true">
          {isProcessing ? '⏳' : '📸'}
        </span>
        {isProcessing ? 'Scanning…' : 'Capture'}
      </button>

      {/* Copy Button */}
      <button
        className="controls__btn"
        onClick={handleCopy}
        disabled={!hasResult || isProcessing}
        aria-label={copyConfirm ? 'Copied!' : 'Copy translated text'}
        id="btn-copy"
      >
        <span className={`controls__btn-icon ${copyConfirm ? 'check-icon' : ''}`} aria-hidden="true">
          {copyConfirm ? '✓' : '📋'}
        </span>
        {copyConfirm ? 'Copied!' : 'Copy'}
      </button>
    </div>
  );
}
