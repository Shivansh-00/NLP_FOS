/**
 * Detection panel — displays detected figures of speech with confidence and explanations.
 */

import ConfidenceBar from './ConfidenceBar';
import HighlightedText from './HighlightedText';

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
};

function SkeletonLoader() {
  return (
    <div className="space-y-4 animate-pulse">
      <div className="skeleton h-4 w-3/4 rounded" />
      <div className="skeleton h-4 w-1/2 rounded" />
      <div className="space-y-3 mt-6">
        {[1, 2, 3].map((i) => (
          <div key={i} className="p-4 rounded-xl bg-surface-800/40">
            <div className="flex items-center gap-3 mb-2">
              <div className="skeleton h-6 w-20 rounded-full" />
              <div className="skeleton h-3 w-32 rounded" />
            </div>
            <div className="skeleton h-2 w-full rounded mt-2" />
          </div>
        ))}
      </div>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="text-center py-12">
      <div className="w-16 h-16 rounded-2xl bg-surface-800/60 flex items-center justify-center mx-auto mb-4">
        <svg className="w-8 h-8 text-surface-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <circle cx="11" cy="11" r="8" />
          <path d="m21 21-4.35-4.35" />
        </svg>
      </div>
      <h3 className="text-sm font-medium text-surface-400 mb-1">No Analysis Yet</h3>
      <p className="text-xs text-surface-600">Enter text and click "Detect Figures" to begin</p>
    </div>
  );
}

export default function DetectionPanel({ result, loading }) {
  return (
    <div className="glass-card p-6 animate-fade-in">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between mb-5 gap-3">
        <h2 className="text-lg font-semibold text-surface-100 flex items-center gap-2">
          <span className="w-8 h-8 rounded-lg bg-rose-600/20 flex items-center justify-center">
            <svg className="w-4 h-4 text-rose-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M2 3h6a4 4 0 014 4v14a3 3 0 00-3-3H2z" />
              <path d="M22 3h-6a4 4 0 00-4 4v14a3 3 0 013-3h7z" />
            </svg>
          </span>
          Detection Results
        </h2>
        {result && (
          <span className="text-xs text-surface-500 font-mono">
            {result.processing_time_ms?.toFixed(0)}ms • {result.mode_used}
          </span>
        )}
      </div>

      {/* Content */}
      {loading ? (
        <SkeletonLoader />
      ) : !result ? (
        <EmptyState />
      ) : (
        <div className="space-y-5">
          {/* Highlighted Text */}
          <div className="p-4 rounded-xl bg-surface-900/50 border border-surface-800/40">
            <div className="flex items-center gap-2 mb-3">
              <span className="text-xs text-surface-500 font-medium uppercase tracking-wider">Analyzed Text</span>
              <span className="badge badge-default text-[10px]">
                {result.devices?.length || 0} found
              </span>
            </div>
            <HighlightedText text={result.text} devices={result.devices} />
          </div>

          {/* Device list */}
          {result.devices && result.devices.length > 0 ? (
            <div className="space-y-3">
              <span className="text-xs text-surface-500 font-medium uppercase tracking-wider">
                Detected Figures of Speech
              </span>
              {result.devices.map((device, index) => (
                <div
                  key={`${device.type}-${index}`}
                  className="p-4 rounded-xl bg-surface-900/30 border border-surface-800/30
                             hover:border-surface-700/50 transition-all duration-200"
                  style={{ animationDelay: `${index * 100}ms` }}
                >
                  <div className="flex items-start justify-between mb-2">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className={`badge ${BADGE_CLASSES[device.type] || 'badge-default'} whitespace-nowrap`}>
                        {device.type}
                      </span>
                      <span className="text-[10px] text-surface-600 uppercase tracking-wider whitespace-nowrap">
                        {device.source}
                      </span>
                    </div>
                  </div>

                  <p className="text-sm text-surface-300 font-serif italic mb-3 pl-1">
                    "{device.text?.length > 120 ? device.text.slice(0, 120) + '...' : device.text}"
                  </p>

                  <ConfidenceBar confidence={device.confidence} label="Conf." />

                  {device.explanation && (
                    <div className="mt-3 flex items-start gap-2">
                      <svg className="w-3.5 h-3.5 text-primary-500 mt-0.5 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <circle cx="12" cy="12" r="10" />
                        <path d="M12 16v-4" />
                        <path d="M12 8h.01" />
                      </svg>
                      <p className="text-xs text-surface-500 leading-relaxed">
                        {device.explanation}
                      </p>
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <div className="text-center py-6">
              <p className="text-sm text-surface-500">No figures of speech detected in this text.</p>
              <p className="text-xs text-surface-600 mt-1">Try text with similes, metaphors, or other literary devices.</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
