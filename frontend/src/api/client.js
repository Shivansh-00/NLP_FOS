/**
 * API client for communicating with the FastAPI backend.
 */

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

class ApiClient {
  constructor(baseUrl = API_BASE) {
    this.baseUrl = baseUrl;
  }

  async request(endpoint, options = {}) {
    const url = `${this.baseUrl}${endpoint}`;
    const config = {
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
      ...options,
    };

    try {
      const response = await fetch(url, config);

      if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(error.detail || `HTTP ${response.status}`);
      }

      return await response.json();
    } catch (error) {
      if (error.name === 'TypeError' && error.message.includes('fetch')) {
        throw new Error('Cannot connect to backend. Is the server running?');
      }
      throw error;
    }
  }

  /**
   * Detect figures of speech in text.
   * @param {string} text - Input text
   * @param {string} mode - Detection mode: 'rule_based', 'ml_based', 'hybrid'
   * @returns {Promise<DetectResponse>}
   */
  async detect(text, mode = 'hybrid') {
    return this.request('/detect', {
      method: 'POST',
      body: JSON.stringify({ text, mode }),
    });
  }

  /**
   * Generate poetry from prose.
   * @param {string} text - Input prose
   * @param {string} style - Poetry style
   * @param {boolean} preserveMeaning - Preserve original meaning
   * @returns {Promise<GenerateResponse>}
   */
  async generate(text, style = 'free_verse', preserveMeaning = true) {
    return this.request('/generate', {
      method: 'POST',
      body: JSON.stringify({
        text,
        style,
        preserve_meaning: preserveMeaning,
      }),
    });
  }

  /**
   * Submit user feedback.
   */
  async submitFeedback(inputText, outputType, rating, correctLabels = null, comment = null) {
    return this.request('/feedback', {
      method: 'POST',
      body: JSON.stringify({
        input_text: inputText,
        output_type: outputType,
        rating,
        correct_labels: correctLabels,
        comment,
      }),
    });
  }

  /**
   * Check backend health.
   */
  async health() {
    return this.request('/health', { method: 'GET' });
  }
}

export const apiClient = new ApiClient();
export default apiClient;
