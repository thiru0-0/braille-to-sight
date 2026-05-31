/**
 * BrailleVision — StatusBar Component
 *
 * Single-line status strip below the camera feed.
 * Shows a colored dot (teal/gray/red) and a status message.
 * Spinning animation during processing.
 */

export default function StatusBar({ status, message, cellCount }) {
  // Determine dot class based on status
  const getDotClass = () => {
    switch (status) {
      case 'processing':
        return 'status-bar__dot status-bar__dot--processing';
      case 'active':
      case 'success':
        return 'status-bar__dot status-bar__dot--active';
      case 'error':
        return 'status-bar__dot status-bar__dot--error';
      default:
        return 'status-bar__dot';
    }
  };

  // Default messages per status
  const getDisplayMessage = () => {
    if (message) return message;
    switch (status) {
      case 'processing':
        return 'Processing…';
      case 'success':
        return cellCount > 0
          ? `${cellCount} cell${cellCount !== 1 ? 's' : ''} detected · Grade 1`
          : 'No cells detected';
      case 'error':
        return 'No Braille detected — adjust angle or lighting.';
      default:
        return 'Tap Capture to scan.';
    }
  };

  return (
    <div
      className="status-bar"
      role="status"
      aria-live={status === 'error' ? 'assertive' : 'polite'}
      id="status-bar"
    >
      <div className={getDotClass()} aria-hidden="true" />
      <span className="status-bar__text">{getDisplayMessage()}</span>
    </div>
  );
}
