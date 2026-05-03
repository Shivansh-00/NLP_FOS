/**
 * Input panel — text input area with controls for detection and generation.
 */

import { useState } from 'react';
import ModeToggle from './ModeToggle';

const STYLES = [
  { value: 'free_verse', label: 'Free Verse', icon: '🌊' },
  { value: 'haiku', label: 'Haiku', icon: '🌸' },
  { value: 'sonnet', label: 'Sonnet', icon: '📜' },
  { value: 'lyrical', label: 'Lyrical', icon: '🎵' },
];

const SAMPLE_TEXTS = [
  "She was as brave as a lion, and her voice whispered through the ancient halls like the wind through the trees. I have waited a million years for this moment.",
  "The sun smiled down upon the sleeping city, while time danced its eternal waltz. Death knocked at the door with a bittersweet greeting.",
  "Peter Piper picked a peck of pickled peppers. The deafening silence filled the room. Oh great, another rainy day for our outdoor wedding.",
  "The world is a stage, and we are merely players in this grand performance. Life is a journey filled with mountains and valleys that whisper our names.",
  "Every morning I wake with hope. Every morning I choose to rise. Every morning the sun sings a new song across the heavens, bright and bold and beautiful.",
];

export default function InputPanel({
  onDetect,
  onGenerate,
  loading,
  mode,
  onModeChange,
  style,
  onStyleChange,
}) {
  const [text, setText] = useState('');
  const [charCount, setCharCount] = useState(0);

  const handleTextChange = (e) => {
    const value = e.target.value;
    if (value.length <= 5000) {
      setText(value);
      setCharCount(value.length);
    }
  };

  const handleSample = () => {
    const sample = SAMPLE_TEXTS[Math.floor(Math.random() * SAMPLE_TEXTS.length)];
    setText(sample);
    setCharCount(sample.length);
  };

  const handleDetect = () => {
    if (text.trim()) onDetect(text);
  };

  const handleGenerate = () => {
    if (text.trim()) onGenerate(text, style);
  };

  const handleBoth = () => {
    if (text.trim()) {
      onDetect(text);
      onGenerate(text, style);
    }
  };

  return (
    <div className="glass-card p-6 animate-fade-in">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between mb-4 gap-4">
        <div>
          <h2 className="text-lg font-semibold text-surface-100 flex items-center gap-2">
            <span className="w-8 h-8 rounded-lg bg-primary-600/20 flex items-center justify-center">
              <svg className="w-4 h-4 text-primary-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7" />
                <path d="M18.5 2.5a2.121 2.121 0 013 3L12 15l-4 1 1-4 9.5-9.5z" />
              </svg>
            </span>
            Input Text
          </h2>
          <p className="text-xs text-surface-500 mt-1">Enter text to analyze or transform into poetry</p>
        </div>
        <ModeToggle mode={mode} onModeChange={onModeChange} />
      </div>

      {/* Textarea */}
      <div className="relative mb-4">
        <textarea
          id="input-text"
          value={text}
          onChange={handleTextChange}
          placeholder="Enter your text here... Try something like: 'She was as brave as a lion, and the wind whispered through the ancient trees.'"
          className="input-field min-h-[160px] resize-y font-serif text-[15px] leading-relaxed"
          rows={6}
        />
        <div className="absolute bottom-3 right-3 flex items-center gap-2">
          <span className={`text-xs ${charCount > 4500 ? 'text-amber-400' : 'text-surface-600'}`}>
            {charCount} / 5000
          </span>
        </div>
      </div>

      {/* Poetry Style Selector */}
      <div className="flex flex-col sm:flex-row sm:items-center gap-3 mb-5">
        <span className="text-xs text-surface-500 font-medium whitespace-nowrap">Poetry Style:</span>
        <div className="flex gap-1.5 overflow-x-auto pb-2 sm:pb-0 hide-scrollbar w-full">
          {STYLES.map((s) => (
            <button
              key={s.value}
              onClick={() => onStyleChange(s.value)}
              className={`
                flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium
                transition-all duration-200
                ${style === s.value
                  ? 'bg-accent-600/25 text-accent-300 border border-accent-500/30'
                  : 'text-surface-500 hover:text-surface-300 hover:bg-surface-800/60 border border-transparent'
                }
              `}
              id={`style-${s.value}`}
            >
              <span className="shrink-0">{s.icon}</span>
              <span className="whitespace-nowrap">{s.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Action Buttons */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3 flex-wrap">
        <button
          onClick={handleDetect}
          disabled={!text.trim() || loading.detect}
          className="btn-primary flex items-center justify-center gap-2 text-sm w-full sm:w-auto"
          id="detect-button"
        >
          {loading.detect ? (
            <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin shrink-0" />
          ) : (
            <svg className="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="11" cy="11" r="8" />
              <path d="m21 21-4.35-4.35" />
            </svg>
          )}
          {loading.detect ? 'Analyzing...' : 'Detect Figures'}
        </button>

        <button
          onClick={handleGenerate}
          disabled={!text.trim() || loading.generate}
          className="btn-accent flex items-center justify-center gap-2 text-sm w-full sm:w-auto"
          id="generate-button"
        >
          {loading.generate ? (
            <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin shrink-0" />
          ) : (
            <svg className="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
            </svg>
          )}
          {loading.generate ? 'Generating...' : 'Generate Poem'}
        </button>

        <button
          onClick={handleBoth}
          disabled={!text.trim() || loading.detect || loading.generate}
          className="btn-secondary flex items-center justify-center gap-2 text-sm w-full sm:w-auto"
          id="both-button"
        >
          🎯 Both
        </button>

        <div className="flex-1 w-full sm:w-auto min-w-0" />

        <button
          onClick={handleSample}
          className="text-xs text-primary-400 hover:text-primary-300 transition-colors underline underline-offset-2 decoration-primary-400/30 w-full sm:w-auto text-center sm:text-right py-2 sm:py-0 mt-2 sm:mt-0"
          id="sample-button"
        >
          Try a sample
        </button>
      </div>
    </div>
  );
}
