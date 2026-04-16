/**
 * Confidence bar visualization component.
 */

export default function ConfidenceBar({ confidence, label, color }) {
  const percentage = Math.round(confidence * 100);

  const getColorClass = () => {
    if (color) return color;
    if (percentage >= 80) return 'from-emerald-500 to-emerald-400';
    if (percentage >= 60) return 'from-primary-500 to-primary-400';
    if (percentage >= 40) return 'from-amber-500 to-amber-400';
    return 'from-surface-600 to-surface-500';
  };

  return (
    <div className="flex items-center gap-2">
      {label && (
        <span className="text-xs text-surface-400 w-16 text-right shrink-0">
          {label}
        </span>
      )}
      <div className="flex-1 h-2 rounded-full bg-surface-800 overflow-hidden">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${getColorClass()} transition-all duration-700 ease-out`}
          style={{ width: `${percentage}%` }}
        />
      </div>
      <span className="text-xs font-mono text-surface-400 w-10 text-right">
        {percentage}%
      </span>
    </div>
  );
}
