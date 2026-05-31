/**
 * BrailleVision — useCamera Hook
 *
 * Custom hook that handles all camera logic:
 * - Opens the media stream via getUserMedia
 * - Handles permission states
 * - Exposes a captureFrame function that returns a base64 JPEG
 * - Cleans up the stream on unmount
 */

import { useState, useEffect, useRef, useCallback } from 'react';

export function useCamera() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [cameraStatus, setCameraStatus] = useState('idle'); // idle | active | denied | error
  const [error, setError] = useState(null);

  /**
   * Start the camera stream
   */
  const startCamera = useCallback(async () => {
    try {
      setCameraStatus('idle');
      setError(null);

      const constraints = {
        video: {
          facingMode: 'environment', // Prefer rear camera on mobile
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setCameraStatus('active');
      }
    } catch (err) {
      console.error('Camera access failed:', err);
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        setCameraStatus('denied');
        setError('Camera permission denied. Please allow camera access in your browser settings.');
      } else if (err.name === 'NotFoundError') {
        setCameraStatus('error');
        setError('No camera found. Please connect a camera and try again.');
      } else {
        setCameraStatus('error');
        setError(`Camera error: ${err.message}`);
      }
    }
  }, []);

  /**
   * Stop the camera stream
   */
  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraStatus('idle');
  }, []);

  /**
   * Capture the current video frame as a base64 JPEG string
   */
  const captureFrame = useCallback(() => {
    if (!videoRef.current || cameraStatus !== 'active') {
      return null;
    }

    const video = videoRef.current;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Return base64 JPEG (without the data URL prefix — backend handles both)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.85);
    return dataUrl;
  }, [cameraStatus]);

  /**
   * Reset camera (stop and restart)
   */
  const resetCamera = useCallback(async () => {
    stopCamera();
    await startCamera();
  }, [stopCamera, startCamera]);

  // Start camera on mount, cleanup on unmount
  useEffect(() => {
    startCamera();
    return () => stopCamera();
  }, [startCamera, stopCamera]);

  return {
    videoRef,
    cameraStatus,
    error,
    captureFrame,
    resetCamera,
    stopCamera,
  };
}
