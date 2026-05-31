/**
 * BrailleVision — Root App Component
 *
 * Holds all application state and composes child components:
 * - CameraFeed, StatusBar, TextDisplay, Controls
 * - View toggle (front/back)
 * - Settings panel (TTS voice, rate, contrast mode)
 *
 * State persisted in localStorage: viewMode, highContrast, ttsRate
 */

import { useState, useCallback, useEffect } from 'react';
import CameraFeed from './components/CameraFeed';
import StatusBar from './components/StatusBar';
import TextDisplay from './components/TextDisplay';
import Controls from './components/Controls';
import { useCamera } from './hooks/useCamera';
import { useTTS } from './hooks/useTTS';
import { analyzeImage } from './api/analyzeImage';
import './index.css';

// Remove the default App.css
// import './App.css';

function App() {
  // --- Camera ---
  const { videoRef, cameraStatus, error: cameraError, captureFrame, resetCamera } = useCamera();

  // --- TTS ---
  const { speak, stop, isSpeaking, voices, selectedVoice, setSelectedVoice, rate, setRate } = useTTS();

  // --- Scan State ---
  const [scanResult, setScanResult] = useState(null);
  const [scanStatus, setScanStatus] = useState('idle'); // idle | processing | success | error
  const [statusMessage, setStatusMessage] = useState('');
  const [cells, setCells] = useState([]);

  // --- Settings ---
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [highContrast, setHighContrast] = useState(() => {
    return localStorage.getItem('bv_highContrast') === 'true';
  });
  const [autoSpeak, setAutoSpeak] = useState(() => {
    const stored = localStorage.getItem('bv_autoSpeak');
    return stored === null ? true : stored === 'true';
  });
  const [viewMode, setViewMode] = useState(() => {
    return localStorage.getItem('bv_viewMode') || 'front';
  });

  // --- Persist settings ---
  useEffect(() => {
    localStorage.setItem('bv_highContrast', highContrast);
    if (highContrast) {
      document.body.classList.add('high-contrast');
    } else {
      document.body.classList.remove('high-contrast');
    }
  }, [highContrast]);

  useEffect(() => {
    localStorage.setItem('bv_autoSpeak', autoSpeak);
  }, [autoSpeak]);

  useEffect(() => {
    localStorage.setItem('bv_viewMode', viewMode);
  }, [viewMode]);

  // --- Persist TTS rate ---
  useEffect(() => {
    const storedRate = localStorage.getItem('bv_ttsRate');
    if (storedRate) {
      setRate(parseFloat(storedRate));
    }
  }, [setRate]);

  useEffect(() => {
    localStorage.setItem('bv_ttsRate', rate);
  }, [rate]);

  // --- Capture & Analyze ---
  const handleCapture = useCallback(async () => {
    if (scanStatus === 'processing') return;

    setScanStatus('processing');
    setStatusMessage('Processing…');

    const frame = captureFrame();
    if (!frame) {
      setScanStatus('error');
      setStatusMessage('Failed to capture frame. Is the camera active?');
      return;
    }

    const result = await analyzeImage(frame, viewMode);

    if (result.error) {
      setScanStatus('error');
      setStatusMessage(result.message);
      return;
    }

    setScanResult(result);
    setCells(result.cells || []);

    if (result.text && result.text.trim()) {
      setScanStatus('success');
      setStatusMessage(
        `${result.cellCount} cell${result.cellCount !== 1 ? 's' : ''} detected · Grade 1`
      );

      // Auto-speak if enabled
      if (autoSpeak) {
        speak(result.text);
      }
    } else {
      setScanStatus('error');
      setStatusMessage('No Braille detected — adjust angle or lighting.');
    }
  }, [scanStatus, captureFrame, viewMode, autoSpeak, speak]);

  // --- Speak handler ---
  const handleSpeak = useCallback(() => {
    if (isSpeaking) {
      stop();
    } else if (scanResult?.text) {
      speak(scanResult.text);
    }
  }, [isSpeaking, stop, scanResult, speak]);

  // --- Settings Panel ---
  const handleSettingsClose = useCallback(() => {
    setSettingsOpen(false);
  }, []);

  return (
    <div className="app">
      {/* Header */}
      <header className="header" id="header">
        <h1 className="header__title">BrailleVision</h1>
        <button
          className="header__settings-btn"
          onClick={() => setSettingsOpen(true)}
          aria-label="Open settings"
          id="btn-settings"
        >
          ⚙️
        </button>
      </header>

      {/* View Toggle */}
      <div className="view-toggle" id="view-toggle">
        <div className="view-toggle__pill" role="radiogroup" aria-label="Braille view direction">
          <button
            className={`view-toggle__option ${viewMode === 'front' ? 'view-toggle__option--active' : ''}`}
            onClick={() => setViewMode('front')}
            role="radio"
            aria-checked={viewMode === 'front'}
            id="toggle-front"
          >
            Front
          </button>
          <button
            className={`view-toggle__option ${viewMode === 'back' ? 'view-toggle__option--active' : ''}`}
            onClick={() => setViewMode('back')}
            role="radio"
            aria-checked={viewMode === 'back'}
            id="toggle-back"
          >
            Back
          </button>
        </div>
      </div>

      {/* Camera Feed */}
      <CameraFeed
        videoRef={videoRef}
        cameraStatus={cameraStatus}
        cells={cells}
        error={cameraError}
      />

      {/* Status Bar */}
      <StatusBar
        status={scanStatus}
        message={statusMessage}
        cellCount={scanResult?.cellCount || 0}
      />

      {/* Text Display */}
      <TextDisplay text={scanResult?.text || ''} />

      {/* Controls */}
      <Controls
        onCapture={handleCapture}
        onSpeak={handleSpeak}
        isProcessing={scanStatus === 'processing'}
        hasResult={!!scanResult?.text}
        isSpeaking={isSpeaking}
      />

      {/* Settings Overlay */}
      {settingsOpen && (
        <>
          <div className="settings-overlay" onClick={handleSettingsClose} />
          <div className="settings-panel" id="settings-panel" role="dialog" aria-label="Settings">
            <div className="settings-panel__handle" />
            <h2 className="settings-panel__title">Settings</h2>

            {/* TTS Rate */}
            <div className="settings-panel__row">
              <div>
                <p className="settings-panel__label">Speech rate</p>
                <p className="settings-panel__sublabel">{rate.toFixed(1)}×</p>
              </div>
              <input
                type="range"
                className="settings-panel__slider"
                min="0.5"
                max="2.0"
                step="0.1"
                value={rate}
                onChange={(e) => setRate(parseFloat(e.target.value))}
                aria-label="Text-to-speech rate"
                id="slider-tts-rate"
              />
            </div>

            {/* Auto-Speak Toggle */}
            <div className="settings-panel__row">
              <div>
                <p className="settings-panel__label">Auto-speak results</p>
                <p className="settings-panel__sublabel">Speak text when scan completes</p>
              </div>
              <button
                className={`settings-panel__toggle ${autoSpeak ? 'settings-panel__toggle--on' : ''}`}
                onClick={() => setAutoSpeak(!autoSpeak)}
                role="switch"
                aria-checked={autoSpeak}
                aria-label="Auto-speak toggle"
                id="toggle-autospeak"
              />
            </div>

            {/* High Contrast Toggle */}
            <div className="settings-panel__row">
              <div>
                <p className="settings-panel__label">High contrast</p>
                <p className="settings-panel__sublabel">Dark surfaces, white text</p>
              </div>
              <button
                className={`settings-panel__toggle ${highContrast ? 'settings-panel__toggle--on' : ''}`}
                onClick={() => setHighContrast(!highContrast)}
                role="switch"
                aria-checked={highContrast}
                aria-label="High contrast mode toggle"
                id="toggle-contrast"
              />
            </div>

            {/* Reset Camera */}
            <div className="settings-panel__row">
              <div>
                <p className="settings-panel__label">Reset camera</p>
                <p className="settings-panel__sublabel">Restart the camera feed</p>
              </div>
              <button
                className="controls__btn"
                style={{ flex: 'none', width: 'auto', padding: '0 12px', height: '32px', fontSize: '12px' }}
                onClick={() => { resetCamera(); handleSettingsClose(); }}
                id="btn-reset-camera"
              >
                Reset
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default App;
