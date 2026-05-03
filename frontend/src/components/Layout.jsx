/**
 * Layout component with header, background effects, and footer.
 */

export default function Layout({ children }) {
  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="sticky top-0 z-50 border-b border-surface-800/50 backdrop-blur-xl bg-surface-950/80">
        <div className="max-w-7xl mx-auto px-3 sm:px-6 lg:px-8">
          <div className="flex flex-col sm:flex-row items-center justify-between min-h-[4rem] py-3 gap-3">
            <div className="flex items-center gap-3 w-full sm:w-auto justify-center sm:justify-start">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center shadow-lg shadow-primary-900/30 shrink-0">
                <svg className="w-6 h-6 text-white" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 20h9" />
                  <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z" />
                </svg>
              </div>
              <div className="flex-1 sm:flex-none">
                <h1 className="text-base sm:text-lg font-bold gradient-text truncate">Figure of Speech</h1>
                <p className="text-[9px] sm:text-[10px] text-surface-500 uppercase tracking-widest font-medium truncate">Detector & Poetic Generator</p>
              </div>
            </div>

            <div className="flex items-center justify-center sm:justify-end gap-4 w-full sm:w-auto">
              <a
                href="/docs"
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs text-surface-500 hover:text-primary-400 transition-colors duration-200"
              >
                API Docs
              </a>
              <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-surface-900/60 border border-surface-800/60">
                <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse-soft"></span>
                <span className="text-xs text-surface-400">Online</span>
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {children}
      </main>

      <footer className="border-t border-surface-800/40 py-6 mt-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
            <p className="text-xs text-surface-600 text-center sm:text-left">
              Figure of Speech Detector & Poetic Generator — NLP-Powered Analysis
            </p>
            <div className="flex items-center justify-center flex-wrap gap-4 text-xs text-surface-600">
              <span>SpaCy + DistilBERT + Transformers</span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
