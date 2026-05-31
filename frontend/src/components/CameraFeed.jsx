/**
 * BrailleVision — CameraFeed Component
 *
 * Live camera stream with canvas overlay for bounding boxes.
 * 16:9 aspect ratio, 12px border-radius.
 */

import { useRef, useEffect, useCallback } from 'react';

export default function CameraFeed({ videoRef, cameraStatus, cells, error }) {
  const canvasRef = useRef(null);

  /**
   * Draw bounding boxes on the canvas overlay
   */
  const drawOverlays = useCallback(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext('2d');

    // Match canvas size to video display size
    const rect = video.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;

    // Clear previous drawings
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!cells || cells.length === 0) return;

    // Calculate scale factors (video pixel coords → display coords)
    const scaleX = rect.width / (video.videoWidth || rect.width);
    const scaleY = rect.height / (video.videoHeight || rect.height);

    // Draw each cell bounding box
    cells.forEach((cell, index) => {
      const [x, y, w, h] = cell.bbox;
      const dx = x * scaleX;
      const dy = y * scaleY;
      const dw = w * scaleX;
      const dh = h * scaleY;

      // Teal bounding box
      ctx.strokeStyle = '#1D9E75';
      ctx.lineWidth = 2;
      ctx.strokeRect(dx, dy, dw, dh);

      // Letter label above the box
      if (cell.letter) {
        ctx.fillStyle = '#1D9E75';
        ctx.font = '600 12px "DM Sans", sans-serif';
        ctx.fillText(cell.letter, dx + 2, dy - 4);
      }
    });
  }, [cells, videoRef]);

  // Redraw overlays when cells change
  useEffect(() => {
    drawOverlays();
  }, [drawOverlays]);

  // Redraw on window resize
  useEffect(() => {
    const handleResize = () => drawOverlays();
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [drawOverlays]);

  return (
    <div className="camera-feed" id="camera-feed">
      <video
        ref={videoRef}
        className="camera-feed__video"
        autoPlay
        playsInline
        muted
        aria-label="Live camera feed for Braille scanning"
      />
      <canvas
        ref={canvasRef}
        className="camera-feed__canvas"
        aria-hidden="true"
      />

      {/* Placeholder when camera is not active */}
      {cameraStatus !== 'active' && (
        <div className="camera-feed__placeholder">
          <span className="camera-feed__placeholder-icon" aria-hidden="true">
            {cameraStatus === 'denied' ? '🔒' : cameraStatus === 'error' ? '⚠️' : '📷'}
          </span>
          <span className="camera-feed__placeholder-text">
            {cameraStatus === 'denied' && 'Camera access denied'}
            {cameraStatus === 'error' && (error || 'Camera error')}
            {cameraStatus === 'idle' && 'Starting camera…'}
          </span>
        </div>
      )}
    </div>
  );
}
