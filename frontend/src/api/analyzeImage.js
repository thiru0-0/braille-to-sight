/**
 * BrailleVision — API Client
 *
 * Single async function that POSTs a base64 image to the backend
 * /analyze endpoint and returns the parsed JSON response.
 */

const API_BASE = '/analyze';
const TIMEOUT_MS = 15000; // 15 second timeout

/**
 * Send an image to the backend for Braille analysis.
 *
 * @param {string} base64Image - Base64-encoded JPEG image string
 * @param {string} view - "front", "back", or "auto"
 * @returns {Promise<object>} Analysis result or error object
 */
export async function analyzeImage(base64Image, view = 'auto') {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), TIMEOUT_MS);

    const response = await fetch(API_BASE, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        image: base64Image,
        view: view,
      }),
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      return {
        error: true,
        message: errorData.detail || `Server error: ${response.status}`,
        status: response.status,
      };
    }

    const data = await response.json();
    return {
      error: false,
      text: data.text || '',
      cells: data.cells || [],
      cellCount: data.cell_count || 0,
      confidence: data.confidence || 'low',
      viewDetected: data.view_detected || 'uncertain',
      processingTimeMs: data.processing_time_ms || 0,
      annotatedImage: data.annotated_image || null,
    };
  } catch (err) {
    if (err.name === 'AbortError') {
      return {
        error: true,
        message: 'Request timed out. The server may be processing a large image.',
        status: 408,
      };
    }

    return {
      error: true,
      message: `Connection failed: ${err.message}. Is the backend running?`,
      status: 0,
    };
  }
}
