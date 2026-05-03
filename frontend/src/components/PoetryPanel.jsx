/**
 * Poetry panel — displays generated poems with typewriter animation, devices used badges,
 * export button, and feedback.
 */

import { useState, useEffect } from 'react';
import ExportButton from './ExportButton';

const BADGE_CLASSES = {
  Simile: 'badge-simile',
  Metaphor: 'badge-metaphor',
  Personification: 'badge-personification',
  Alliteration: 'badge-alliteration',
  Anaphora: 'badge-anaphora',
  Hyperbole: 'badge-hyperbole',
  Oxymoron: 'badge-oxymoron',
  Irony: 'badge-irony',
  Onomatopoeia: 'badge-onomatopoeia',
  Assonance: 'badge-assonance',
  'Elevated Diction': 'badge-default',
  'Free Verse': 'badge-default',
  'Haiku Form': 'badge-default',
  'Sonnet Form': 'badge-default',
  'Lyrical Form': 'badge-default',
};

function SkeletonLoader() {
  return (
    <div className="space-y-3 animate-pulse">
      {[1, 2, 3, 4, 5].map((i) => (
        <div key={i} className="skeleton h-5 rounded" style={{ width: `${40 + Math.random() * 50}%` }} />
      ))}
    </div>
  );
}

function EmptyState() {
  return (
    <div className="text-center py-12">
      <div className="w-16 h-16 rounded-2xl bg-surface-800/60 flex items-center justify-center mx-auto mb-4">
        <svg className="w-8 h-8 text-surface-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
        </svg>
      </div>
      <h3 className="text-sm font-medium text-surface-400 mb-1">No Poem Yet</h3>
      <p className="text-xs text-surface-600">Click "Generate Poem" to transform your text</p>
    </div>
  );
}

function PoemDisplay({ poem }) {
  const [visibleLines, setVisibleLines] = useState(0);
  const lines = poem.split('\n');

  useEffect(() => {
    setVisibleLines(0);
    const timer = setInterval(() => {
      setVisibleLines((prev) => {
        if (prev >= lines.length) {
          clearInterval(timer);
          return prev;
        }
        return prev + 1;
      });
    }, 300);

    return () => clearInterval(timer);
  }, [poem, lines.length]);

  return (
    <div className="space-y-1">
      {lines.map((line, i) => (
        <div
          key={i}
          className={`typewriter-line font-serif text-[16px] leading-[1.9] tracking-wide ${
            line.trim() === '' ? 'h-4' : 'text-surface-200'
          }`}
          style={{
            animationDelay: `${i * 0.3}s`,
            opacity: i < visibleLines ? undefined : 0,
          }}
        >
          {line || '\u00A0'}
        </div>
      ))}
    </div>
  );
}

export default function PoetryPanel({ result, loading, onFeedback }) {
  const [feedback, setFeedback] = useState(null);

  const handleFeedback = async (rating) => {
    setFeedback(rating);
    if (onFeedback) {
      await onFeedback(result?.original_text, 'generation', rating);
    }
  };

  // Reset feedback when new poem is generated
  useEffect(() => {
    setFeedback(null);
  }, [result?.poem]);

  return (
    <div className="glass-card p-4 sm:p-6 animate-fade-in relative">
      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between mb-5 gap-4">
        <h2 className="text-lg font-semibold text-surface-100 flex items-center gap-2">
          <span className="w-8 h-8 rounded-lg bg-accent-600/20 flex items-center justify-center">
            <svg className="w-4 h-4 text-accent-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
            </svg>
          </span>
          Generated Poetry
        </h2>
        <div className="flex items-center flex-wrap gap-3 w-full sm:w-auto justify-between sm:justify-end">
          {result && (
            <span className="text-[10px] sm:text-xs text-surface-500 font-mono">
              {result.processing_time_ms?.toFixed(0)}ms • {result.style}
            </span>
          )}
          {result?.poem && (
            <ExportButton
              poem={result.poem}
              devices={result.devices_used || []}
              originalText={result.original_text || ''}
            />
          )}
        </div>
      </div>

      {/* Content */}
      {loading ? (
        <SkeletonLoader />
      ) : !result ? (
        <EmptyState />
      ) : (
        <div className="space-y-5">
          {/* Poem Display */}
          <div className="p-6 rounded-xl bg-gradient-to-br from-surface-900/80 to-surface-950/80
                          border border-surface-800/30 relative overflow-hidden">
            {/* Decorative element */}
            <div className="absolute top-4 left-4 text-4xl text-primary-500/10 font-serif leading-none select-none">
              "
            </div>
            <div className="absolute bottom-4 right-4 text-4xl text-primary-500/10 font-serif leading-none select-none rotate-180">
              "
            </div>

            <div className="pl-4 pr-3 sm:pl-6 sm:pr-4 overflow-x-auto hide-scrollbar">
              <PoemDisplay poem={result.poem} />
            </div>
          </div>

          {/* Devices Used */}
          {result.devices_used && result.devices_used.length > 0 && (
            <div>
              <span className="text-xs text-surface-500 font-medium uppercase tracking-wider block mb-2">
                Poetic Devices Applied
              </span>
              <div className="flex flex-wrap gap-2">
                {result.devices_used.map((device, i) => (
                  <span
                    key={i}
                    className={`badge ${BADGE_CLASSES[device] || 'badge-default'}`}
                  >
                    {device}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Feedback */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between pt-4 border-t border-surface-800/40 gap-3">
            <span className="text-xs text-surface-500">How's this poem?</span>
            <div className="flex items-center gap-1 justify-center">
              {[1, 2, 3, 4, 5].map((star) => (
                <button
                  key={star}
                  onClick={() => handleFeedback(star)}
                  className={`p-1 transition-all duration-200 ${
                    feedback && star <= feedback
                      ? 'text-amber-400 scale-110'
                      : 'text-surface-700 hover:text-amber-400/60'
                  }`}
                  id={`feedback-star-${star}`}
                >
                  <svg className="w-5 h-5" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z" />
                  </svg>
                </button>
              ))}
              {feedback && (
                <span className="text-xs text-surface-500 ml-2 animate-fade-in">
                  Thanks!
                </span>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
