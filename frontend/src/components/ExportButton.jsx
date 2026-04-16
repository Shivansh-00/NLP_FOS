/**
 * Export button for downloading generated poems.
 */

import { useState } from 'react';

export default function ExportButton({ poem, devices, originalText }) {
  const [showMenu, setShowMenu] = useState(false);

  const exportAsText = () => {
    const content = [
      '═══════════════════════════════════════',
      '  Generated Poem',
      '  Figure of Speech Detector & Poetic Generator',
      '═══════════════════════════════════════',
      '',
      poem,
      '',
      '───────────────────────────────────────',
      `Poetic devices used: ${devices.join(', ')}`,
      '',
      'Original text:',
      originalText,
      '═══════════════════════════════════════',
    ].join('\n');

    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'generated_poem.txt';
    a.click();
    URL.revokeObjectURL(url);
    setShowMenu(false);
  };

  const copyToClipboard = async () => {
    try {
      await navigator.clipboard.writeText(poem);
      setShowMenu(false);
    } catch {
      // Fallback
      const ta = document.createElement('textarea');
      ta.value = poem;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setShowMenu(false);
    }
  };

  const exportAsHTML = () => {
    const html = `<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Generated Poem</title>
<style>
body { font-family: 'Georgia', serif; max-width: 600px; margin: 40px auto; padding: 20px; background: #1a1a20; color: #e0e0e0; }
.poem { white-space: pre-line; font-size: 1.2em; line-height: 1.8; margin: 30px 0; padding: 20px; border-left: 3px solid #7c68f2; }
.meta { color: #888; font-size: 0.9em; }
h1 { background: linear-gradient(135deg, #7c68f2, #0fb0d0); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
</style></head><body>
<h1>Generated Poem</h1>
<div class="poem">${poem.replace(/\n/g, '<br>')}</div>
<div class="meta">Devices: ${devices.join(', ')}</div>
<div class="meta" style="margin-top:10px">Original: "${originalText}"</div>
</body></html>`;

    const blob = new Blob([html], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'generated_poem.html';
    a.click();
    URL.revokeObjectURL(url);
    setShowMenu(false);
  };

  if (!poem) return null;

  return (
    <div className="relative">
      <button
        onClick={() => setShowMenu(!showMenu)}
        className="btn-secondary flex items-center gap-2 text-sm !px-4 !py-2"
        id="export-button"
      >
        <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4" />
          <polyline points="7 10 12 15 17 10" />
          <line x1="12" y1="15" x2="12" y2="3" />
        </svg>
        Export
      </button>

      {showMenu && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setShowMenu(false)} />
          <div className="absolute right-0 top-full mt-2 z-50 glass-card p-2 min-w-[180px] animate-slide-down">
            <button
              onClick={copyToClipboard}
              className="w-full text-left px-3 py-2 rounded-lg text-sm text-surface-300 hover:bg-surface-800 hover:text-white transition-colors flex items-center gap-2"
              id="copy-poem-button"
            >
              📋 Copy to Clipboard
            </button>
            <button
              onClick={exportAsText}
              className="w-full text-left px-3 py-2 rounded-lg text-sm text-surface-300 hover:bg-surface-800 hover:text-white transition-colors flex items-center gap-2"
              id="export-text-button"
            >
              📄 Download as .txt
            </button>
            <button
              onClick={exportAsHTML}
              className="w-full text-left px-3 py-2 rounded-lg text-sm text-surface-300 hover:bg-surface-800 hover:text-white transition-colors flex items-center gap-2"
              id="export-html-button"
            >
              🌐 Download as .html
            </button>
          </div>
        </>
      )}
    </div>
  );
}
