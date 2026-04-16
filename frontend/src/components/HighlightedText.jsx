/**
 * Highlighted text component — displays original text with figures of speech highlighted.
 */

const FIGURE_COLORS = {
  Simile: 'highlight-simile',
  Metaphor: 'highlight-metaphor',
  Personification: 'highlight-personification',
  Alliteration: 'highlight-alliteration',
  Anaphora: 'highlight-anaphora',
  Hyperbole: 'highlight-hyperbole',
  Oxymoron: 'highlight-oxymoron',
  Irony: 'highlight-irony',
  Onomatopoeia: 'highlight-onomatopoeia',
  Assonance: 'highlight-assonance',
};

export default function HighlightedText({ text, devices }) {
  if (!devices || devices.length === 0) {
    return (
      <p className="font-serif text-surface-300 leading-relaxed text-[15px]">
        {text}
      </p>
    );
  }

  // Sort devices by span start position
  const sortedDevices = [...devices]
    .filter(d => d.span && d.span.length === 2 && d.span[0] < d.span[1])
    .sort((a, b) => a.span[0] - b.span[0]);

  // Build highlighted segments
  const segments = [];
  let lastEnd = 0;

  // Merge overlapping spans — keep the one with higher confidence
  const merged = [];
  for (const device of sortedDevices) {
    const [start, end] = device.span;
    if (start >= text.length) continue;

    const clampedEnd = Math.min(end, text.length);

    if (merged.length > 0) {
      const prev = merged[merged.length - 1];
      if (start < prev.span[1]) {
        // Overlapping — keep higher confidence
        if (device.confidence > prev.confidence) {
          merged[merged.length - 1] = { ...device, span: [start, clampedEnd] };
        }
        continue;
      }
    }
    merged.push({ ...device, span: [start, clampedEnd] });
  }

  for (const device of merged) {
    const [start, end] = device.span;

    // Add non-highlighted text before this span
    if (start > lastEnd) {
      segments.push({
        text: text.slice(lastEnd, start),
        highlight: false,
      });
    }

    // Add highlighted span
    segments.push({
      text: text.slice(start, end),
      highlight: true,
      device,
    });

    lastEnd = end;
  }

  // Add remaining text
  if (lastEnd < text.length) {
    segments.push({
      text: text.slice(lastEnd),
      highlight: false,
    });
  }

  // If no valid spans, just show original text
  if (segments.length === 0) {
    return (
      <p className="font-serif text-surface-300 leading-relaxed text-[15px]">
        {text}
      </p>
    );
  }

  return (
    <p className="font-serif text-surface-300 leading-relaxed text-[15px]">
      {segments.map((seg, i) =>
        seg.highlight ? (
          <span
            key={i}
            className={`tooltip-container ${FIGURE_COLORS[seg.device.type] || 'highlight-simile'} rounded px-0.5 py-0.5 transition-all duration-200`}
          >
            {seg.text}
            <span className="tooltip-content">
              <strong className="text-primary-300">{seg.device.type}</strong>
              <br />
              <span className="text-surface-400">{seg.device.explanation}</span>
              <br />
              <span className="text-surface-500 text-[10px]">
                Confidence: {Math.round(seg.device.confidence * 100)}% • {seg.device.source}
              </span>
            </span>
          </span>
        ) : (
          <span key={i}>{seg.text}</span>
        )
      )}
    </p>
  );
}
