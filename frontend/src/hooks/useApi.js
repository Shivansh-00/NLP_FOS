import { useState, useCallback } from 'react';
import apiClient from '../api/client';

/**
 * Custom hook for API interactions with loading/error state management.
 */
export function useApi() {
  const [loading, setLoading] = useState({ detect: false, generate: false });
  const [error, setError] = useState(null);
  const [detectionResult, setDetectionResult] = useState(null);
  const [generationResult, setGenerationResult] = useState(null);

  const detect = useCallback(async (text, mode = 'hybrid') => {
    setLoading(prev => ({ ...prev, detect: true }));
    setError(null);
    try {
      const result = await apiClient.detect(text, mode);
      setDetectionResult(result);
      return result;
    } catch (err) {
      setError(err.message);
      return null;
    } finally {
      setLoading(prev => ({ ...prev, detect: false }));
    }
  }, []);

  const generate = useCallback(async (text, style = 'free_verse', preserveMeaning = true) => {
    setLoading(prev => ({ ...prev, generate: true }));
    setError(null);
    try {
      const result = await apiClient.generate(text, style, preserveMeaning);
      setGenerationResult(result);
      return result;
    } catch (err) {
      setError(err.message);
      return null;
    } finally {
      setLoading(prev => ({ ...prev, generate: false }));
    }
  }, []);

  const submitFeedback = useCallback(async (inputText, outputType, rating, correctLabels, comment) => {
    try {
      await apiClient.submitFeedback(inputText, outputType, rating, correctLabels, comment);
      return true;
    } catch {
      return false;
    }
  }, []);

  const clearResults = useCallback(() => {
    setDetectionResult(null);
    setGenerationResult(null);
    setError(null);
  }, []);

  return {
    loading,
    error,
    detectionResult,
    generationResult,
    detect,
    generate,
    submitFeedback,
    clearResults,
  };
}

export default useApi;
