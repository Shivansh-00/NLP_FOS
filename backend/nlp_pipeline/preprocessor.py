"""
Text preprocessing pipeline using SpaCy.
Handles tokenization, POS tagging, lemmatization, and sentence segmentation.
"""

import spacy
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class ProcessedToken:
    """A single processed token."""
    text: str
    lemma: str
    pos: str
    tag: str
    dep: str
    is_stop: bool
    is_alpha: bool
    idx: int  # character offset in original text
    head_text: str = ""
    head_pos: str = ""
    children: list[str] = field(default_factory=list)


@dataclass
class ProcessedSentence:
    """A processed sentence with tokens and metadata."""
    text: str
    start_char: int
    end_char: int
    tokens: list[ProcessedToken]
    noun_chunks: list[str] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)


@dataclass
class ProcessedText:
    """Complete processed text result."""
    original: str
    sentences: list[ProcessedSentence]
    doc: object = None  # SpaCy Doc object for advanced operations


class TextPreprocessor:
    """Text preprocessing using SpaCy pipeline."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        """Initialize with SpaCy model."""
        self._nlp: Optional[spacy.language.Language] = None
        self._model_name = model_name

    def load(self) -> None:
        """Load the SpaCy model. Call during app startup."""
        try:
            self._nlp = spacy.load(self._model_name)
            logger.info(f"SpaCy model '{self._model_name}' loaded successfully")
        except OSError:
            logger.warning(f"SpaCy model '{self._model_name}' not found. Downloading...")
            spacy.cli.download(self._model_name)
            self._nlp = spacy.load(self._model_name)
            logger.info(f"SpaCy model '{self._model_name}' downloaded and loaded")

    @property
    def nlp(self) -> spacy.language.Language:
        if self._nlp is None:
            self.load()
        return self._nlp

    def process(self, text: str) -> ProcessedText:
        """
        Process text through the full NLP pipeline.

        Args:
            text: Raw input text

        Returns:
            ProcessedText with sentences, tokens, and SpaCy doc
        """
        doc = self.nlp(text)
        sentences = []

        for sent in doc.sents:
            tokens = []
            for token in sent:
                processed_token = ProcessedToken(
                    text=token.text,
                    lemma=token.lemma_,
                    pos=token.pos_,
                    tag=token.tag_,
                    dep=token.dep_,
                    is_stop=token.is_stop,
                    is_alpha=token.is_alpha,
                    idx=token.idx,
                    head_text=token.head.text,
                    head_pos=token.head.pos_,
                    children=[child.text for child in token.children],
                )
                tokens.append(processed_token)

            noun_chunks = [chunk.text for chunk in sent.noun_chunks]
            entities = [
                {"text": ent.text, "label": ent.label_, "start": ent.start_char, "end": ent.end_char}
                for ent in sent.ents
            ]

            sentences.append(ProcessedSentence(
                text=sent.text.strip(),
                start_char=sent.start_char,
                end_char=sent.end_char,
                tokens=tokens,
                noun_chunks=noun_chunks,
                entities=entities,
            ))

        return ProcessedText(original=text, sentences=sentences, doc=doc)

    def get_pos_tags(self, text: str) -> list[tuple[str, str]]:
        """Get POS tags for text."""
        doc = self.nlp(text)
        return [(token.text, token.pos_) for token in doc]

    def get_dependency_parse(self, text: str) -> list[dict]:
        """Get dependency parse tree."""
        doc = self.nlp(text)
        return [
            {
                "text": token.text,
                "dep": token.dep_,
                "head": token.head.text,
                "pos": token.pos_,
                "children": [child.text for child in token.children],
            }
            for token in doc
        ]

    def tokenize_clean(self, text: str) -> list[str]:
        """Tokenize and remove stopwords + non-alpha tokens."""
        doc = self.nlp(text)
        return [token.lemma_.lower() for token in doc if token.is_alpha and not token.is_stop]
