/**
 * Mode toggle component for switching detection modes.
 */

const MODES = [
  { value: 'hybrid', label: 'Hybrid', desc: 'Rule + AI combined', icon: '⚡' },
  { value: 'rule_based', label: 'Rules', desc: 'Pattern matching', icon: '📏' },
  { value: 'ml_based', label: 'AI', desc: 'ML classification', icon: '🧠' },
];

export default function ModeToggle({ mode, onModeChange }) {
  return (
    <div className="flex gap-1.5 p-1 rounded-xl bg-surface-900/80 border border-surface-800/50">
      {MODES.map((m) => (
        <button
          key={m.value}
          onClick={() => onModeChange(m.value)}
          className={`
            flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium
            transition-all duration-200 relative
            ${mode === m.value
              ? 'bg-primary-600/30 text-primary-300 border border-primary-500/30 shadow-sm'
              : 'text-surface-500 hover:text-surface-300 hover:bg-surface-800/60'
            }
          `}
          title={m.desc}
          id={`mode-toggle-${m.value}`}
        >
          <span>{m.icon}</span>
          <span>{m.label}</span>
        </button>
      ))}
    </div>
  );
}
