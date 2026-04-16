# Figure of Speech Detector & Poetic Generator

A production-grade NLP web application that **detects figures of speech** in text (Simile, Metaphor, Personification, Alliteration, Anaphora, Hyperbole, Oxymoron, Irony, Onomatopoeia, Assonance) and **generates poetry** from plain prose using a hybrid Rule-based + ML + optional LLM pipeline.

![Architecture: FastAPI + React + SpaCy + DistilBERT](https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%20%2B%20SpaCy%20%2B%20DistilBERT-blueviolet)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Multi-Device Detection** | Identifies 10+ figures of speech with confidence scores |
| **Hybrid Detection Engine** | Rule-based NLP + ML classification + Semantic analysis |
| **Poetry Generation** | Transforms prose into Free Verse, Haiku, Sonnet, or Lyrical poetry |
| **Highlighted Text** | Color-coded annotations showing detected figures |
| **Explainability** | "Why was this detected?" explanations for each figure |
| **Attention Visualization** | ML model attention weights for interpretability |
| **Mode Toggle** | Switch between Rule-based / AI / Hybrid detection |
| **User Feedback Loop** | Star ratings to improve model over time |
| **Export** | Download poems as .txt or styled .html |
| **Caching** | Redis (or in-memory) caching for fast repeat queries |

---

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────────────────────────────────┐
│   React +   │     │             FastAPI Backend               │
│  Tailwind   │────▶│                                          │
│  Frontend   │     │  ┌──────────┐  ┌───────────┐            │
└─────────────┘     │  │ Rule     │  │ ML        │            │
                    │  │ Engine   │  │ Detector  │  ┌───────┐ │
                    │  │ (Regex/  │  │ (DistilBERT│  │Semantic│ │
                    │  │  SpaCy)  │  │ multi-label│  │Analyzer│ │
                    │  └────┬─────┘  └─────┬─────┘  └───┬───┘ │
                    │       └──────┬───────┘            │     │
                    │              ▼                     │     │
                    │       ┌──────────────┐            │     │
                    │       │   Merger &   │◀───────────┘     │
                    │       │  Deduplicator│                  │
                    │       └──────────────┘                  │
                    │              │                           │
                    │       ┌──────▼──────┐   ┌────────────┐  │
                    │       │   MongoDB   │   │   Redis     │  │
                    │       │  (optional) │   │  (optional) │  │
                    │       └─────────────┘   └────────────┘  │
                    └──────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+**
- **Node.js 18+**
- MongoDB (optional — in-memory fallback included)
- Redis (optional — LRU cache fallback included)

### 1. Clone & Setup

```bash
git clone https://github.com/Shivansh-00/Figure-Of-Speech-Generator-.git
cd Figure-Of-Speech-Generator-
```

### 2. Backend Setup

```bash
# Create virtual environment
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Download SpaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"

# Copy environment file
cd ..
copy .env.example .env       # Windows
# cp .env.example .env       # macOS/Linux

# Start the server
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API is now running at http://localhost:8000 with docs at http://localhost:8000/docs

### 3. Frontend Setup

```bash
# In a new terminal
cd frontend
npm install
npm run dev
```

The app is now running at http://localhost:5173

---

## 📡 API Endpoints

### `POST /api/detect` — Detect Figures of Speech

```json
// Request
{
  "text": "She was as brave as a lion",
  "mode": "hybrid"  // "rule_based" | "ml_based" | "hybrid"
}

// Response
{
  "text": "She was as brave as a lion",
  "devices": [
    {
      "type": "Simile",
      "text": "as brave as a lion",
      "span": [8, 27],
      "confidence": 0.9,
      "explanation": "Uses 'as...as' comparative structure: 'brave' compared to 'lion'",
      "source": "rule_based"
    }
  ],
  "mode_used": "hybrid",
  "processing_time_ms": 45.2
}
```

### `POST /api/generate` — Generate Poetry

```json
// Request
{
  "text": "The sun was setting and the sky turned beautiful colors",
  "style": "free_verse",  // "free_verse" | "haiku" | "sonnet" | "lyrical"
  "preserve_meaning": true
}

// Response
{
  "original_text": "...",
  "poem": "The golden orb descends...",
  "devices_used": ["Metaphor", "Anaphora", "Elevated Diction"],
  "style": "free_verse",
  "processing_time_ms": 120.5
}
```

### `POST /api/feedback` — Submit Feedback

### `GET /api/health` — Health Check

---

## 🧠 ML Model Training

### Generate Training Data

```bash
cd ml_training
python generate_dataset.py
```

Generates ~1200+ synthetic labeled examples across 8 figure types.

### Train the Classifier

```bash
python train_classifier.py --epochs 10 --batch-size 16 --lr 2e-5
```

### Train the Sequence Tagger

```bash
python train_sequence_tagger.py --epochs 15 --batch-size 8
```

### Evaluate

```bash
python evaluate.py                              # Full evaluation
python evaluate.py --predict "Life is a journey" # Single prediction
```

### Enable ML Detection

After training, update `.env`:
```
ML_ENABLED=true
ML_MODEL_PATH=saved_models/classifier
```

---

## 🐳 Docker Deployment

```bash
# Start all services (backend + MongoDB + Redis)
docker-compose up -d

# With frontend too
docker-compose --profile production up -d

# Or just the backend
docker-compose up -d backend mongodb redis
```

---

## 📁 Project Structure

```
├── backend/
│   ├── main.py                    # FastAPI app entry point
│   ├── config.py                  # Pydantic Settings
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── api/
│   │   ├── routes.py              # API endpoints
│   │   └── schemas.py             # Pydantic models
│   ├── models/
│   │   ├── database.py            # MongoDB + in-memory fallback
│   │   └── ml_models.py           # Model lifecycle manager
│   ├── nlp_pipeline/
│   │   ├── preprocessor.py        # SpaCy tokenization/POS/NER
│   │   ├── rule_engine.py         # 10+ figure detectors
│   │   ├── ml_detector.py         # DistilBERT classifier
│   │   └── semantic_analyzer.py   # Sentence Transformers
│   ├── services/
│   │   ├── detection_service.py   # Detection orchestration
│   │   └── generation_service.py  # Poetry generation
│   ├── utils/
│   │   ├── text_utils.py          # Text helpers
│   │   └── cache.py               # Redis + LRU cache
│   └── prompts/
│       └── poetry_prompts.py      # LLM prompts + synonym dict
├── ml_training/
│   ├── generate_dataset.py        # Synthetic data generation
│   ├── preprocess_dataset.py      # DataLoader creation
│   ├── train_classifier.py        # DistilBERT fine-tuning
│   ├── train_sequence_tagger.py   # Token classification
│   └── evaluate.py                # Metrics & analysis
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Main app
│   │   ├── index.css              # Tailwind + design system
│   │   ├── api/client.js          # API client
│   │   ├── hooks/useApi.js        # State management
│   │   └── components/
│   │       ├── Layout.jsx
│   │       ├── InputPanel.jsx
│   │       ├── DetectionPanel.jsx
│   │       ├── PoetryPanel.jsx
│   │       ├── HighlightedText.jsx
│   │       ├── ConfidenceBar.jsx
│   │       ├── ModeToggle.jsx
│   │       └── ExportButton.jsx
│   └── tailwind.config.js
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## ⚙️ Configuration

All settings are configurable via environment variables. See `.env.example` for the full list.

| Variable | Default | Description |
|----------|---------|-------------|
| `MONGODB_ENABLED` | `false` | Enable MongoDB persistence |
| `REDIS_ENABLED` | `false` | Enable Redis caching |
| `ML_ENABLED` | `false` | Enable ML-based detection |
| `SPACY_MODEL` | `en_core_web_sm` | SpaCy model to use |
| `LLM_PROVIDER` | `none` | `openai`, `gemini`, or `none` |
| `OPENAI_API_KEY` | — | API key for OpenAI |

---

## 🔮 Advanced Features

### Explainability
Every detected figure includes a human-readable explanation of *why* it was detected, with source attribution (rule_based, ml, semantic).

### Attention Visualization
When using the ML model, attention weights from the last transformer layer show which tokens influenced the prediction.

### Feedback Loop
User star ratings are stored and can be used to retrain models on corrected labels, improving accuracy over time.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.