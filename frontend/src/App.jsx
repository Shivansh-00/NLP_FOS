/**
 * Main application component.
 * Orchestrates the three-panel layout: Input → Detection → Poetry
 */

import { useState } from 'react';
import Layout from './components/Layout';
import InputPanel from './components/InputPanel';
import DetectionPanel from './components/DetectionPanel';
import PoetryPanel from './components/PoetryPanel';
import useApi from './hooks/useApi';

export default function App() {
  const [mode, setMode] = useState('hybrid');
  const [style, setStyle] = useState('free_verse');

  const {
    loading,
    error,
    detectionResult,
    generationResult,
    detect,
    generate,
    submitFeedback,
  } = useApi();

  const handleDetect = async (text) => {
    await detect(text, mode);
  };

  const handleGenerate = async (text, selectedStyle) => {
    await generate(text, selectedStyle || style);
  };

  const handleFeedback = async (inputText, outputType, rating) => {
    await submitFeedback(inputText, outputType, rating);
  };

  return (
    <Layout>
      <div className="space-y-6">
        {/* Hero Section */}
        <div className="text-center mb-8 animate-fade-in px-2">
          <h1 className="text-3xl sm:text-4xl font-bold gradient-text mb-3 text-balance leading-tight">
            Figure of Speech Detector & Poetic Generator
          </h1>
          <p className="text-surface-400 text-sm sm:text-base max-w-2xl mx-auto">
            Powered by NLP, rule-based analysis, and machine learning.
            Detect literary devices and transform prose into poetry.
          </p>
        </div>

        {/* Error Banner */}
        {error && (
          <div className="mx-auto max-w-3xl animate-slide-down">
            <div className="flex items-center gap-3 px-4 py-3 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-sm">
              <svg className="w-5 h-5 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10" />
                <path d="M12 8v4" />
                <path d="M12 16h.01" />
              </svg>
              <span>{error}</span>
            </div>
          </div>
        )}

        {/* Input Panel */}
        <InputPanel
          onDetect={handleDetect}
          onGenerate={handleGenerate}
          loading={loading}
          mode={mode}
          onModeChange={setMode}
          style={style}
          onStyleChange={setStyle}
        />

        {/* Results Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 md:gap-6">
          <DetectionPanel
            result={detectionResult}
            loading={loading.detect}
          />
          <PoetryPanel
            result={generationResult}
            loading={loading.generate}
            onFeedback={handleFeedback}
          />
        </div>

        {/* Feature Cards */}
        {!detectionResult && !generationResult && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mt-8 animate-slide-up" style={{ animationDelay: '0.3s' }}>
            <FeatureCard
              icon="🔍"
              title="Multi-Device Detection"
              description="Identifies Simile, Metaphor, Personification, Alliteration, Anaphora, Hyperbole, Oxymoron, Irony, and more"
            />
            <FeatureCard
              icon="🧠"
              title="Hybrid AI Engine"
              description="Combines rule-based NLP patterns with DistilBERT ML classification and semantic analysis"
            />
            <FeatureCard
              icon="✨"
              title="Poetic Generation"
              description="Transforms plain prose into beautiful poetry with customizable styles and poetic devices"
            />
          </div>
        )}
      </div>
    </Layout>
  );
}

function FeatureCard({ icon, title, description }) {
  return (
    <div className="glass-card-hover p-5">
      <span className="text-2xl mb-3 block">{icon}</span>
      <h3 className="text-sm font-semibold text-surface-200 mb-1">{title}</h3>
      <p className="text-xs text-surface-500 leading-relaxed">{description}</p>
    </div>
  );
}
