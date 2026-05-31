/**
 * BrailleVision — TextDisplay Component
 *
 * Shows decoded English text in Sora 32px.
 * Placeholder "Awaiting scan…" when empty.
 * aria-live="polite" for screen reader announcements.
 */

export default function TextDisplay({ text }) {
  const hasText = text && text.trim().length > 0;

  return (
    <div className="text-display" id="text-display">
      <p className="text-display__label">Translated text</p>
      <p
        className={`text-display__output ${!hasText ? 'text-display__output--placeholder' : ''}`}
        role="status"
        aria-live="polite"
        aria-atomic="true"
        id="braille-output"
      >
        {hasText ? text : 'Awaiting scan…'}
      </p>
    </div>
  );
}
