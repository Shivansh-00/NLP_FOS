"""
Poetry generation service.
Transforms prose into poetry using rule-based enhancement and optional LLM API.
"""

import re
import time
import random
import logging
from typing import Optional
from nlp_pipeline.preprocessor import TextPreprocessor
from api.schemas import GenerateResponse
from prompts.poetry_prompts import get_generation_prompt, POETIC_SYNONYMS
from config import get_settings

logger = logging.getLogger(__name__)


class GenerationService:
    """
    Poetry generation engine with two stages:
    1. Rule-based: line breaking, synonym replacement, rhythm, anaphora
    2. LLM-based: API-driven generation with prompt engineering (when available)
    """

    def __init__(self, preprocessor: TextPreprocessor):
        self.preprocessor = preprocessor
        self._llm_client = None

    async def generate(self, text: str, style: str = "free_verse", preserve_meaning: bool = True) -> GenerateResponse:
        """
        Generate poetry from prose.

        Args:
            text: Input prose text
            style: Poetry style (free_verse, haiku, lyrical, sonnet)
            preserve_meaning: Whether to preserve original meaning

        Returns:
            GenerateResponse with poem and devices used
        """
        start_time = time.time()
        settings = get_settings()

        devices_used = []
        poem = ""

        # Try LLM generation first
        if settings.llm_provider != "none" and settings.openai_api_key:
            poem, devices_used = await self._generate_with_llm(text, style, preserve_meaning)
        
        # Fallback to rule-based generation
        if not poem:
            poem, devices_used = self._generate_rule_based(text, style)

        processing_time = (time.time() - start_time) * 1000

        return GenerateResponse(
            original_text=text,
            poem=poem.strip(),
            devices_used=devices_used,
            style=style,
            processing_time_ms=round(processing_time, 2),
        )

    # ─── Rule-Based Generation ─────────────────────────────

    def _generate_rule_based(self, text: str, style: str = "free_verse") -> tuple[str, list[str]]:
        """
        Transform prose to poetry using linguistic rules.
        """
        devices_used = []
        processed = self.preprocessor.process(text)

        # Step 1: Break into lines at natural boundaries
        lines = self._break_into_lines(processed)

        # Step 2: Apply poetic synonym replacement
        lines, replaced = self._apply_synonyms(lines)
        if replaced:
            devices_used.append("Elevated Diction")

        # Step 3: Introduce anaphora (repeat beginning words)
        lines, has_anaphora = self._introduce_anaphora(lines)
        if has_anaphora:
            devices_used.append("Anaphora")

        # Step 4: Add metaphor/personification lines
        lines, has_metaphor = self._inject_metaphor(lines, processed)
        if has_metaphor:
            devices_used.append("Metaphor")

        # Step 5: Add alliteration where possible
        lines, has_alliteration = self._enhance_alliteration(lines)
        if has_alliteration:
            devices_used.append("Alliteration")

        # Step 6: Apply style-specific formatting
        if style == "haiku":
            poem = self._format_haiku(text)
            devices_used.append("Haiku Form")
        elif style == "sonnet":
            poem = self._format_sonnet(lines)
            devices_used.append("Sonnet Form")
        elif style == "lyrical":
            poem = self._format_lyrical(lines)
            devices_used.append("Lyrical Form")
        else:
            poem = "\n".join(lines)

        # Step 7: Final polish
        poem = self._polish(poem)

        return poem, devices_used

    def _break_into_lines(self, processed) -> list[str]:
        """Break prose into poetic lines at natural syntactic boundaries."""
        lines = []

        for sent in processed.sentences:
            text = sent.text.strip()

            # Break at coordinating conjunctions, prepositions, and commas
            # But keep minimum line length of ~4 words
            parts = re.split(r'(?<=\w)\s+(and|but|or|yet|for|nor|so|when|where|while|as|if|though|because|until|since|after|before)\s+', text, flags=re.IGNORECASE)

            current_line = ""
            for i, part in enumerate(parts):
                part = part.strip()
                if not part:
                    continue

                # If part is a conjunction, prepend to next line
                if part.lower() in {"and", "but", "or", "yet", "for", "nor", "so", "when", "where", "while", "as", "if", "though", "because", "until", "since", "after", "before"}:
                    if current_line:
                        lines.append(current_line.strip())
                    current_line = part + " "
                    continue

                # Also break at commas if line is long
                if ", " in part and len(part.split()) > 6:
                    sub_parts = part.split(", ")
                    for sp in sub_parts:
                        sp = sp.strip()
                        if current_line:
                            current_line += sp
                            lines.append(current_line.strip())
                            current_line = ""
                        else:
                            lines.append(sp)
                else:
                    current_line += part

            if current_line.strip():
                lines.append(current_line.strip())

        # Capitalize first word of each line
        lines = [line[0].upper() + line[1:] if line else line for line in lines]

        return lines

    def _apply_synonyms(self, lines: list[str]) -> tuple[list[str], bool]:
        """Replace common words with more poetic alternatives."""
        replaced = False
        new_lines = []

        for line in lines:
            words = line.split()
            new_words = []
            for word in words:
                clean = word.lower().strip(".,!?;:'\"")
                if clean in POETIC_SYNONYMS:
                    replacement = random.choice(POETIC_SYNONYMS[clean])
                    # Preserve original capitalization
                    if word[0].isupper():
                        replacement = replacement.capitalize()
                    # Preserve trailing punctuation
                    trailing = ""
                    for c in reversed(word):
                        if not c.isalpha():
                            trailing = c + trailing
                        else:
                            break
                    new_words.append(replacement + trailing)
                    replaced = True
                else:
                    new_words.append(word)
            new_lines.append(" ".join(new_words))

        return new_lines, replaced

    def _introduce_anaphora(self, lines: list[str]) -> tuple[list[str], bool]:
        """Add anaphora by repeating the first word/phrase of some lines."""
        if len(lines) < 3:
            return lines, False

        # Choose an anaphoric phrase
        anaphora_phrases = [
            "In this moment,", "And still,", "Where once", "How gently",
            "Let there be", "I see", "I hear", "I feel",
            "Through the", "Beyond the", "Within the",
        ]

        # Apply to 2-3 consecutive lines in the middle
        start = max(1, len(lines) // 3)
        end = min(start + 3, len(lines))

        phrase = random.choice(anaphora_phrases)
        for i in range(start, end):
            # Don't add if line already starts with the phrase
            if not lines[i].lower().startswith(phrase.lower().split()[0]):
                lines[i] = f"{phrase} {lines[i][0].lower()}{lines[i][1:]}"

        return lines, True

    def _inject_metaphor(self, lines: list[str], processed) -> tuple[list[str], bool]:
        """Inject a metaphorical line related to the theme."""
        metaphor_templates = [
            "— a {noun} of {abstract} and {abstract2}",
            "like the {noun} that {verb} in {time}",
            "for every {noun} holds a {abstract} within",
            "{noun} upon {noun}, a tapestry of {abstract}",
        ]

        # Extract key nouns and create a contextual metaphor
        nouns = []
        for sent in processed.sentences:
            for token in sent.tokens:
                if token.pos == "NOUN" and not token.is_stop:
                    nouns.append(token.text.lower())

        if nouns and len(lines) > 1:
            abstracts = ["wonder", "silence", "longing", "memory", "shadow", "light", "dream", "whisper"]
            verbs = ["dwells", "lingers", "wanders", "flows", "rises", "fades"]
            times = ["dawn", "twilight", "midnight", "dusk", "morning"]

            template = random.choice(metaphor_templates)
            metaphor = template.format(
                noun=random.choice(nouns),
                abstract=random.choice(abstracts),
                abstract2=random.choice(abstracts),
                verb=random.choice(verbs),
                time=random.choice(times),
            )

            # Insert after the first or second line
            insert_pos = min(2, len(lines))
            lines.insert(insert_pos, metaphor)
            return lines, True

        return lines, False

    def _enhance_alliteration(self, lines: list[str]) -> tuple[list[str], bool]:
        """Try to enhance alliteration in existing lines."""
        alliterative_pairs = {
            "s": ["softly", "silently", "swiftly", "sweetly", "serenely"],
            "w": ["wildly", "wisely", "warmly", "wistfully", "wholly"],
            "d": ["deeply", "darkly", "delicately", "divinely", "dreamily"],
            "g": ["gently", "gracefully", "grandly", "gloriously"],
            "b": ["brightly", "boldly", "beautifully", "breathlessly"],
        }

        enhanced = False
        for i, line in enumerate(lines):
            words = line.split()
            if len(words) >= 2:
                first_letter = words[0][0].lower()
                if first_letter in alliterative_pairs:
                    # Check if an adverb would fit
                    adverbs = alliterative_pairs[first_letter]
                    adverb = random.choice(adverbs)
                    # Only add if the second word doesn't already start with same letter
                    if len(words) > 1 and words[1][0].lower() != first_letter:
                        words.insert(1, adverb)
                        lines[i] = " ".join(words)
                        enhanced = True
                        break  # Only enhance one line

        return lines, enhanced

    def _format_haiku(self, text: str) -> str:
        """Format as haiku (5-7-5 syllable structure, approximated)."""
        words = text.split()
        if len(words) < 5:
            return text

        # Approximate: 2 words ≈ 5 syllables, 3 words ≈ 7, 2 words ≈ 5
        line1 = " ".join(words[:2])
        line2 = " ".join(words[2:5])
        line3 = " ".join(words[5:7]) if len(words) > 5 else " ".join(words[2:4])

        return f"{line1}\n{line2}\n{line3}"

    def _format_sonnet(self, lines: list[str]) -> str:
        """Format lines in sonnet-like structure with volta."""
        # Aim for ~14 lines with a turn at line 9
        while len(lines) < 14 and lines:
            # Duplicate and vary some lines
            idx = random.randint(0, len(lines) - 1)
            variation = "Yet " + lines[idx][0].lower() + lines[idx][1:]
            lines.insert(idx + 1, variation)

        # Trim to 14
        lines = lines[:14]

        # Add a blank line before the couplet (last 2 lines)
        if len(lines) >= 14:
            lines.insert(12, "")

        return "\n".join(lines)

    def _format_lyrical(self, lines: list[str]) -> str:
        """Format with stanza breaks and musical rhythm."""
        result = []
        for i, line in enumerate(lines):
            result.append(line)
            if (i + 1) % 4 == 0 and i < len(lines) - 1:
                result.append("")  # Stanza break

        return "\n".join(result)

    def _polish(self, poem: str) -> str:
        """Final polish: remove double spaces, fix punctuation."""
        poem = re.sub(r'  +', ' ', poem)
        poem = re.sub(r'\n{3,}', '\n\n', poem)

        # Ensure each line has its first letter capitalized
        lines = poem.split('\n')
        polished = []
        for line in lines:
            line = line.strip()
            if line and line[0].isalpha():
                line = line[0].upper() + line[1:]
            polished.append(line)

        return "\n".join(polished)

    # ─── LLM-Based Generation ─────────────────────────────

    async def _generate_with_llm(self, text: str, style: str, preserve_meaning: bool) -> tuple[str, list[str]]:
        """Generate poetry using LLM API."""
        settings = get_settings()

        try:
            if settings.llm_provider == "openai":
                return await self._generate_openai(text, style, preserve_meaning)
            elif settings.llm_provider == "gemini":
                return await self._generate_gemini(text, style, preserve_meaning)
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")

        return "", []

    async def _generate_openai(self, text: str, style: str, preserve_meaning: bool) -> tuple[str, list[str]]:
        """Generate using OpenAI API."""
        settings = get_settings()

        try:
            import openai

            client = openai.AsyncOpenAI(api_key=settings.openai_api_key)

            prompt = get_generation_prompt(text, style, preserve_meaning)

            response = await client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": "You are a master poet who transforms prose into beautiful poetry while preserving meaning. Respond ONLY with the poem, no explanations."},
                    {"role": "user", "content": prompt},
                ],
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )

            poem = response.choices[0].message.content.strip()

            # Detect which devices the LLM used
            devices = self._identify_devices_in_poem(poem)

            return poem, devices

        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            return "", []

    async def _generate_gemini(self, text: str, style: str, preserve_meaning: bool) -> tuple[str, list[str]]:
        """Generate using Gemini API."""
        settings = get_settings()

        try:
            import google.generativeai as genai

            genai.configure(api_key=settings.gemini_api_key)
            model = genai.GenerativeModel("gemini-pro")

            prompt = get_generation_prompt(text, style, preserve_meaning)

            response = await model.generate_content_async(prompt)
            poem = response.text.strip()

            devices = self._identify_devices_in_poem(poem)
            return poem, devices

        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")
            return "", []

    def _identify_devices_in_poem(self, poem: str) -> list[str]:
        """Quickly identify which devices appear in a generated poem."""
        devices = []
        poem_lower = poem.lower()

        if re.search(r'\blike\s+(a|an|the)\b', poem_lower) or re.search(r'\bas\s+\w+\s+as\b', poem_lower):
            devices.append("Simile")
        if re.search(r'\b(is|are|was|were)\s+(a|an|the)\s+\w+\b', poem_lower):
            devices.append("Metaphor")

        # Check lines for anaphora
        lines = [l.strip() for l in poem.split('\n') if l.strip()]
        if len(lines) >= 2:
            first_words = [l.split()[0].lower() if l.split() else "" for l in lines]
            for i in range(len(first_words) - 1):
                if first_words[i] and first_words[i] == first_words[i + 1]:
                    if "Anaphora" not in devices:
                        devices.append("Anaphora")

        return devices if devices else ["Free Verse"]
