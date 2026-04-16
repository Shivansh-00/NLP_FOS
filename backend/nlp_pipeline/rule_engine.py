"""
Rule-based figure of speech detection engine.
Implements pattern matching, regex, dependency parsing, and linguistic analysis
for 10+ figure types. Production-grade with robust pattern coverage.
"""

import re
from typing import Optional
from dataclasses import dataclass, field
from nlp_pipeline.preprocessor import ProcessedText, ProcessedSentence
import logging

logger = logging.getLogger(__name__)


# ─── Phoneme helpers ──────────────────────────────────────

ONSET_MAP = {
    'ph': 'f', 'gh': 'g', 'kn': 'n', 'wr': 'r', 'gn': 'n',
    'ps': 's', 'pn': 'n', 'mn': 'n', 'rh': 'r', 'wh': 'w',
    'ch': 'ch', 'sh': 'sh', 'th': 'th', 'qu': 'kw',
}

# ─── Words & patterns ────────────────────────────────────

HYPERBOLE_MARKERS = {
    "never", "always", "forever", "everyone", "nobody", "nothing",
    "everything", "million", "billion", "trillion", "infinite",
    "impossible", "unbelievable", "absolutely", "completely", "totally",
    "entirely", "utterly", "dying", "starving", "freezing", "boiling",
    "explode", "exploding", "kill", "killing", "die", "dead",
    "worst", "best", "greatest",
}

HYPERBOLE_PATTERNS = [
    r"\b(a\s+)?(million|billion|trillion|thousand|hundred)\s+(times|years|miles|dollars|people|pieces)\b",
    r"\bcould\s+(eat|sleep|run|die|cry|scream)\s+(for\s*)?(ever|forever|all\s+day)?\b",
    r"\b(never|always)\s+in\s+(a\s+)?(million|billion|thousand)\s+(years)\b",
    r"\bto\s+death\b",
    r"\b(so|really|very|extremely|incredibly|ridiculously|impossibly)\s+(hungry|tired|happy|sad|angry|fast|slow|big|small|hot|cold|heavy|loud|scared|bored|old|tall|short|ugly|beautiful|long|hard)\b",
    r"\ball\s+day\s+(long|and\s+night)\b",
    r"\bwait(ed|ing)?\s+(for\s+)?(ever|forever|an\s+eternity|ages|centuries)\b",
    r"\b(told|asked|said|heard|seen)\s+(you|him|her|them|it)\s+(a\s+)?(million|billion|thousand|hundred)\s+times\b",
    r"\bi('m| am)\s+(dying|starving|freezing|boiling|drowning)\b",
    r"\b(world|earth)\s+(is\s+)?(ending|stopped|stood\s+still)\b",
    r"\b(tons?|mountains?|oceans?|seas?|rivers?)\s+of\s+\w+\b",
    r"\b(cried|laughed|bled)\s+(a\s+)?(river|ocean|sea|flood)\b",
    r"\bweigh(s|ed)?\s+a\s+ton\b",
    r"\b(run|ran|running)\s+(faster\s+than|like)\s+(light(ning)?|wind|bullet)\b",
    r"\b(took|take|taking)\s+(forever|ages|an\s+eternity|centuries)\b",
    r"\b(whole|entire)\s+(world|universe|planet)\b",
    r"\bin\s+the\s+history\s+of\b",
]

OXYMORON_PAIRS = [
    ("bitter", "sweet"), ("bittersweet", None), ("sweet", "sorrow"),
    ("living", "dead"), ("dead", "alive"), ("dark", "light"),
    ("cold", "fire"), ("cold", "comfort"), ("open", "secret"),
    ("deafening", "silence"), ("clearly", "confused"), ("alone", "together"),
    ("old", "news"), ("pretty", "ugly"), ("act", "naturally"),
    ("found", "missing"), ("small", "crowd"), ("only", "choice"),
    ("original", "copy"), ("passive", "aggressive"), ("seriously", "funny"),
    ("silent", "scream"), ("virtual", "reality"), ("walking", "dead"),
    ("wise", "fool"), ("awfully", "good"), ("cruel", "kindness"),
    ("jumbo", "shrimp"), ("living", "nightmare"), ("random", "order"),
    ("freezing", "hot"), ("awfully", "nice"), ("terribly", "good"),
    ("pretty", "awful"), ("clearly", "misunderstood"), ("growing", "smaller"),
    ("exact", "estimate"), ("plastic", "glasses"), ("working", "vacation"),
    ("constant", "change"), ("unbiased", "opinion"), ("loyal", "opposition"),
    ("fresh", "frozen"),
]

# Single-word oxymorons (compound words)
SINGLE_OXYMORONS = {
    "bittersweet", "bittersweet",
}

HUMAN_VERBS = {
    "whisper", "whispers", "whispered", "whispering",
    "sing", "sings", "sang", "singing", "sung",
    "dance", "dances", "danced", "dancing",
    "cry", "cries", "cried", "crying",
    "laugh", "laughs", "laughed", "laughing",
    "smile", "smiles", "smiled", "smiling",
    "speak", "speaks", "spoke", "speaking", "spoken",
    "breathe", "breathes", "breathed", "breathing",
    "weep", "weeps", "wept", "weeping",
    "embrace", "embraces", "embraced", "embracing",
    "kiss", "kisses", "kissed", "kissing",
    "scream", "screams", "screamed", "screaming",
    "groan", "groans", "groaned", "groaning",
    "shout", "shouts", "shouted", "shouting",
    "mourn", "mourns", "mourned", "mourning",
    "celebrate", "celebrates", "celebrated", "celebrating",
    "think", "thinks", "thought", "thinking",
    "dream", "dreams", "dreamed", "dreaming",
    "decide", "decides", "decided", "deciding",
    "refuse", "refuses", "refused", "refusing",
    "crawl", "crawls", "crawled", "crawling",
    "run", "runs", "ran", "running",
    "walk", "walks", "walked", "walking",
    "stare", "stares", "stared", "staring",
    "watch", "watches", "watched", "watching",
    "devour", "devours", "devoured", "devouring",
    "swallow", "swallows", "swallowed", "swallowing",
    "caress", "caresses", "caressed", "caressing",
    "beckon", "beckons", "beckoned", "beckoning",
    "call", "calls", "called", "calling",
    "greet", "greets", "greeted", "greeting",
    "wave", "waves", "waved", "waving",
    "reach", "reaches", "reached", "reaching",
    "grab", "grabs", "grabbed", "grabbing",
    "hold", "holds", "held", "holding",
    "hug", "hugs", "hugged", "hugging",
    "knock", "knocks", "knocked", "knocking",
    "sleep", "sleeps", "slept", "sleeping",
    "wake", "wakes", "woke", "waking",
    "eat", "eats", "ate", "eating",
    "drink", "drinks", "drank", "drinking",
    "paint", "paints", "painted", "painting",
    "write", "writes", "wrote", "writing",
    "read", "reads", "reading",
    "teach", "teaches", "taught", "teaching",
    "learn", "learns", "learned", "learning",
    "struggle", "struggles", "struggled", "struggling",
    "fight", "fights", "fought", "fighting",
    "argue", "argues", "argued", "arguing",
    "sigh", "sighs", "sighed", "sighing",
    "moan", "moans", "moaned", "moaning",
    "wink", "winks", "winked", "winking",
    "yawn", "yawns", "yawned", "yawning",
    "roar", "roars", "roared", "roaring",
    "rage", "rages", "raged", "raging",
    "weave", "weaves", "wove", "weaving",
}

INANIMATE_SUBJECTS = {
    "sun", "moon", "star", "stars", "wind", "breeze", "storm",
    "rain", "thunder", "lightning", "cloud", "clouds", "sky",
    "sea", "ocean", "river", "mountain", "tree", "trees",
    "flower", "flowers", "leaf", "leaves", "forest",
    "earth", "world", "nature", "time", "death", "life",
    "love", "hate", "fear", "darkness", "light", "shadow", "shadows",
    "night", "morning", "dawn", "dusk", "twilight", "evening",
    "city", "road", "house", "door", "wall", "window", "walls",
    "fire", "ice", "snow", "fog", "mist",
    "silence", "music", "song", "bell", "clock", "melody",
    "heart", "soul", "fate", "destiny", "fortune",
    "war", "peace", "truth", "justice", "freedom",
    "computer", "machine", "car", "ship", "building",
    "opportunity", "loneliness", "solitude", "sorrow", "grief",
    "anger", "jealousy", "envy", "pride", "ambition",
    "poverty", "hunger", "disease", "plague",
    "spring", "summer", "autumn", "winter",
    "memory", "memories", "history", "future",
    "wave", "waves", "tide", "current",
    "camera", "mirror", "book", "pen", "knife",
}

POSITIVE_WORDS = {
    "great", "wonderful", "fantastic", "amazing", "excellent",
    "perfect", "beautiful", "lovely", "brilliant", "awesome",
    "delightful", "outstanding", "superb", "magnificent", "terrific",
    "love", "happy", "joy", "pleasure", "blessed", "lucky",
    "fun", "exciting", "good", "nice", "fine", "well",
    "best", "favorite", "gorgeous", "glorious", "charming",
}

NEGATIVE_WORDS = {
    "terrible", "horrible", "awful", "dreadful", "disgusting",
    "ugly", "miserable", "pathetic", "tragic", "disaster",
    "catastrophe", "nightmare", "worst", "hate", "despise",
    "fail", "failure", "ruin", "ruined", "destroyed",
    "broken", "lost", "dead", "death", "pain", "suffering",
    "mess", "chaos", "problem", "trouble", "wrong", "bad",
    "boring", "annoying", "frustrating",
}

IRONY_MARKERS_PATTERNS = [
    r"\boh\s+(great|wonderful|fantastic|perfect|lovely|brilliant|joy|terrific|how\s+nice)\b",
    r"\byeah\s*,?\s*right\b",
    r"\bjust\s+(perfect|great|wonderful|lovely|what\s+i\s+needed)\b",
    r"\bhow\s+(wonderful|lovely|nice|charming|delightful)\b",
    r"\bwhat\s+a\s+(surprise|joy|pleasure|treat|delight)\b",
    r"\bthanks\s+a\s+lot\b",
    r"\bno\s+kidding\b",
    r"\btell\s+me\s+about\s+it\b",
    r"\bbig\s+surprise\b",
    r"\breally\s*\?\b",
    r"\bsure\s*,\s*(that|it)\b",
]

ONOMATOPOEIA_WORDS = {
    "buzz", "hiss", "bang", "crash", "boom", "pop", "sizzle",
    "crackle", "splash", "drip", "click", "clang", "thud",
    "whoosh", "whistle", "roar", "growl", "purr", "meow",
    "bark", "chirp", "tweet", "caw", "hoot", "quack",
    "moo", "baa", "neigh", "oink", "cluck", "gobble",
    "rumble", "murmur", "rustle", "swish", "thump", "knock",
    "tap", "rattle", "jingle", "tinkle", "clatter", "screech",
    "squeak", "squeal", "snarl", "snap", "crack", "crunch",
    "slap", "smash", "slam", "whack", "zip", "zoom",
    "fizz", "gurgle", "babble", "giggle", "cackle", "snore",
    "splatter", "squelch", "swoosh", "zing", "beep", "bleep",
    "ding", "dong", "gong", "plop", "plunk", "splat",
    "thwack", "wham", "clap", "stomp", "pitter-patter",
    "tick-tock", "ribbit", "cockadoodledoo",
}

# Semantic domain categories for metaphor detection
ABSTRACT_WORDS = {
    "love", "hate", "time", "life", "death", "war", "peace", "hope",
    "dream", "soul", "truth", "beauty", "joy", "pain", "fear", "anger",
    "freedom", "justice", "destiny", "fate", "power", "knowledge",
    "wisdom", "faith", "memory", "desire", "passion", "sorrow",
    "grief", "happiness", "loneliness", "silence", "darkness",
    "imagination", "courage", "despair", "pride", "ambition",
    "jealousy", "innocence", "guilt", "mercy", "grace",
    "chaos", "harmony", "liberty", "tyranny", "betrayal",
    "friendship", "heart", "mind", "spirit", "world",
}

CONCRETE_WORDS = {
    "rock", "stone", "fire", "water", "ocean", "river", "mountain",
    "tree", "flower", "sun", "moon", "star", "lion", "tiger",
    "eagle", "snake", "wolf", "shield", "sword", "arrow", "bridge",
    "road", "wall", "door", "window", "garden", "storm", "thunder",
    "lightning", "ice", "gold", "silver", "diamond", "jewel", "crown",
    "throne", "stage", "canvas", "mirror", "cage", "chain", "anchor",
    "blanket", "mask", "veil", "ship", "boat", "island",
    "fortress", "prison", "labyrinth", "maze", "battlefield",
    "puppet", "roller coaster", "circus", "jungle", "desert",
    "volcano", "earthquake", "avalanche", "flood", "tidal wave",
    "light", "shadow", "flame", "spark", "beacon", "torch",
    "rose", "thorn", "seed", "root", "branch", "leaf",
    "web", "thread", "fabric", "tapestry", "puzzle",
}

PEOPLE_WORDS = {
    "man", "woman", "child", "king", "queen", "soldier", "warrior",
    "dancer", "singer", "poet", "angel", "devil", "god", "hero",
    "villain", "teacher", "student", "player", "actor", "clown",
    "puppet", "slave", "master", "shepherd", "captain",
}


@dataclass
class DetectedFigure:
    """A detected figure of speech."""
    type: str
    text: str
    span: list[int] = field(default_factory=list)
    confidence: float = 0.0
    explanation: str = ""
    source: str = "rule_based"


class RuleBasedDetector:
    """
    Production-grade rule-based detection engine for figures of speech.
    Uses regex, POS patterns, dependency parsing, and linguistic heuristics.
    """

    def detect_all(self, processed: ProcessedText) -> list[DetectedFigure]:
        """Run all detection rules on processed text."""
        results: list[DetectedFigure] = []

        for sentence in processed.sentences:
            results.extend(self._detect_simile(sentence, processed))
            results.extend(self._detect_metaphor(sentence, processed))
            results.extend(self._detect_personification(sentence, processed))
            results.extend(self._detect_alliteration(sentence))
            results.extend(self._detect_hyperbole(sentence))
            results.extend(self._detect_oxymoron(sentence))
            results.extend(self._detect_irony(sentence))
            results.extend(self._detect_onomatopoeia(sentence))

        # Cross-sentence detections
        results.extend(self._detect_anaphora(processed))
        results.extend(self._detect_assonance(processed))

        return self._deduplicate(results)

    # ─── Simile Detection ─────────────────────────────────

    def _detect_simile(self, sentence: ProcessedSentence, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect similes using 'like' and 'as...as' patterns with robust filtering."""
        results = []
        text = sentence.text
        sent_start = sentence.start_char

        # Pattern 1: "as ADJ as (a/an/the) NOUN" — highest confidence
        pattern_as = re.finditer(
            r'\bas\s+(\w+)\s+as\s+(a\s+|an\s+|the\s+)?(\w+)',
            text, re.IGNORECASE
        )
        for match in pattern_as:
            adj = match.group(1).lower()
            noun = match.group(3).lower()
            # Filter non-comparative uses
            if adj not in {"well", "much", "far", "long", "soon", "good", "many", "few", "such", "of", "if"}:
                results.append(DetectedFigure(
                    type="Simile",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.92,
                    explanation=f"Uses 'as...as' comparative structure: '{adj}' compared to '{noun}'",
                ))

        # Pattern 2: "VERB/ADJ like a/an/the NOUN"
        pattern_like = re.finditer(
            r'(\w+)\s+like\s+(a\s+|an\s+|the\s+)(\w+)',
            text, re.IGNORECASE
        )
        for match in pattern_like:
            preceding_word = match.group(1).lower()
            noun = match.group(3).lower()

            # Filter out verb "like" → "I like", "you like", "would like"
            if preceding_word in {"i", "we", "they", "you", "would", "do", "don't",
                                   "didn't", "doesn't", "to", "really", "not",
                                   "could", "should", "might", "may", "will", "can"}:
                continue

            # Use POS tag of 'like' token to distinguish preposition vs verb
            is_simile = True
            for token in sentence.tokens:
                if token.text.lower() == "like":
                    # pos field: ADP/SCONJ = preposition (simile), VERB = to like
                    if token.pos == "VERB":
                        is_simile = False
                    break

            if is_simile:
                results.append(DetectedFigure(
                    type="Simile",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.85,
                    explanation=f"Uses 'like' for comparison: '{preceding_word}' compared to '{noun}'",
                ))

        # Pattern 3: "like NOUN" without article (less confident)
        pattern_like2 = re.finditer(
            r'(?<!\bwould\s)(?<!\bto\s)(?<!\bi\s)(?<!\bwe\s)\blike\s+(\w+ing|\w+tion|\w+ness)',
            text, re.IGNORECASE
        )
        # Skip — too many false positives

        # Pattern 4: "resembles", "reminds me of", comparative structures
        comparative_patterns = [
            (r'(\w+)\s+resembl(?:es?|ed|ing)\s+(a\s+|an\s+|the\s+)?(\w+)', 0.8, "Uses 'resembles' for comparison"),
            (r'reminds?\s+(?:me|us|him|her|them)\s+of\s+(a\s+|an\s+|the\s+)?(\w+)', 0.7, "Uses 'reminds of' for comparison"),
        ]
        for pat, conf, expl in comparative_patterns:
            for match in re.finditer(pat, text, re.IGNORECASE):
                results.append(DetectedFigure(
                    type="Simile",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=conf,
                    explanation=expl,
                ))

        return results

    # ─── Metaphor Detection ───────────────────────────────

    def _detect_metaphor(self, sentence: ProcessedSentence, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect metaphors using is/are patterns, domain mismatch, and common structures."""
        results = []
        text = sentence.text
        sent_start = sentence.start_char

        # Pattern 1: "NOUN is/are/was/were (a/an) NOUN" — identity metaphor
        pattern = re.finditer(
            r'(\b[A-Za-z]+\b)\s+(is|are|was|were)\s+(a\s+|an\s+|the\s+)?(\b[A-Za-z]+\b)',
            text, re.IGNORECASE
        )
        for match in pattern:
            subject = match.group(1).lower()
            verb = match.group(2).lower()
            obj = match.group(4).lower()

            if subject == obj:
                continue

            # Skip common literal patterns
            skip_objects = {"not", "very", "so", "too", "here", "there", "now",
                           "also", "just", "still", "already", "only", "really",
                           "always", "never", "often", "going", "being", "doing",
                           "able", "ready", "sure", "true", "false", "right",
                           "wrong", "good", "bad", "big", "small", "old", "new", "important"}
            if obj in skip_objects:
                continue

            # Skip adjectives acting as predicates
            skip_subj = {"it", "this", "that", "there", "what", "which", "who",
                        "he", "she", "they", "we", "i", "you", "one"}
            if subject in skip_subj:
                continue

            # Check semantic mismatch
            if self._is_semantic_mismatch(subject, obj, sentence):
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.80,
                    explanation=f"Identity metaphor: '{subject}' equated with '{obj}' — semantic domain mismatch",
                ))
            elif subject not in skip_subj and obj not in skip_objects:
                # Check if at least one word is in our known domains
                known = ABSTRACT_WORDS | CONCRETE_WORDS | PEOPLE_WORDS
                if subject in known or obj in known:
                    results.append(DetectedFigure(
                        type="Metaphor",
                        text=match.group(0),
                        span=[sent_start + match.start(), sent_start + match.end()],
                        confidence=0.55,
                        explanation=f"Possible metaphor: '{subject}' described as '{obj}'",
                    ))

        # Pattern 2: Possessive metaphor "X's Y"
        poss_pattern = re.finditer(r"(\b\w+\b)'s\s+(\b\w+\b)", text, re.IGNORECASE)
        for match in poss_pattern:
            owner = match.group(1).lower()
            possessed = match.group(2).lower()
            if owner in INANIMATE_SUBJECTS and possessed not in {"way", "own", "self", "name", "sake"}:
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.55,
                    explanation=f"Abstract/inanimate '{owner}' possessing '{possessed}'",
                ))

        # Pattern 3: "the NOUN of ABSTRACT" — "the ocean of sadness"
        pattern3 = re.finditer(
            r'\bthe\s+(\w+)\s+of\s+(\w+)\b', text, re.IGNORECASE
        )
        for match in pattern3:
            concrete = match.group(1).lower()
            abstract = match.group(2).lower()
            if concrete in CONCRETE_WORDS and abstract in ABSTRACT_WORDS:
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.75,
                    explanation=f"Mapping concrete '{concrete}' to abstract '{abstract}'",
                ))
            elif abstract in CONCRETE_WORDS and concrete in ABSTRACT_WORDS:
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.70,
                    explanation=f"Mapping abstract '{concrete}' with concrete '{abstract}'",
                ))

        # Pattern 4: "NOUN VERB across/through ABSTRACT" — implied metaphor
        implied_patterns = [
            (r'(\w+)\s+(?:sailed|swam|flew|drifted|floated|dived|sank|drowned|burned|blazed)\s+(?:through|across|into|over)\s+(?:the\s+)?(\w+)',
             0.65, "Implied metaphor via motion verb with abstract object"),
        ]
        for pat, conf, expl in implied_patterns:
            for match in re.finditer(pat, text, re.IGNORECASE):
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=conf,
                    explanation=expl,
                ))

        return results

    def _is_semantic_mismatch(self, word1: str, word2: str, sentence: ProcessedSentence) -> bool:
        """Check if two words are from different semantic domains."""
        w1_categories = set()
        w2_categories = set()

        for category, words in [("abstract", ABSTRACT_WORDS), ("concrete", CONCRETE_WORDS), ("people", PEOPLE_WORDS)]:
            if word1 in words:
                w1_categories.add(category)
            if word2 in words:
                w2_categories.add(category)

        # Both classified and different
        if w1_categories and w2_categories and w1_categories != w2_categories:
            return True

        # One classified, other not (and not a pronoun/common word)
        common_nouns = {"thing", "way", "place", "part", "kind", "type", "sort", "lot", "bit", "end", "side", "day", "year"}
        if w1_categories and not w2_categories and word2 not in common_nouns:
            return True
        if w2_categories and not w1_categories and word1 not in common_nouns:
            return True

        return False

    # ─── Personification Detection ────────────────────────

    def _detect_personification(self, sentence: ProcessedSentence, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect personification: inanimate subject + human verb, using both dep parse and regex."""
        results = []
        text = sentence.text
        sent_start = sentence.start_char

        # Method 1: Dependency parsing — inanimate nsubj + human verb head
        for token in sentence.tokens:
            if token.dep in {"nsubj", "nsubjpass"} and token.text.lower() in INANIMATE_SUBJECTS:
                head = token.head_text.lower()
                if head in HUMAN_VERBS:
                    results.append(DetectedFigure(
                        type="Personification",
                        text=sentence.text,
                        span=[sent_start, sent_start + len(sentence.text)],
                        confidence=0.88,
                        explanation=f"Inanimate subject '{token.text}' performs human action '{head}'",
                    ))

        # Method 2: Regex fallback — "The INANIMATE_SUBJECT HUMAN_VERB"
        if not results:
            for subj in INANIMATE_SUBJECTS:
                for verb in HUMAN_VERBS:
                    pattern = rf'\b(?:the\s+)?{re.escape(subj)}\s+{re.escape(verb)}'
                    m = re.search(pattern, text, re.IGNORECASE)
                    if m:
                        results.append(DetectedFigure(
                            type="Personification",
                            text=m.group(0),
                            span=[sent_start + m.start(), sent_start + m.end()],
                            confidence=0.80,
                            explanation=f"Inanimate '{subj}' performs human action '{verb}'",
                        ))
                        break  # One per sentence is enough
                if results:
                    break

        # Method 3: Check for human emotions attributed to inanimate things
        emotion_adj = {"angry", "happy", "sad", "jealous", "lonely", "anxious",
                       "proud", "ashamed", "embarrassed", "afraid", "curious",
                       "stubborn", "lazy", "eager", "generous", "greedy",
                       "cruel", "kind", "gentle", "fierce", "patient", "impatient"}
        if not results:
            for token in sentence.tokens:
                if token.text.lower() in INANIMATE_SUBJECTS:
                    # Check nearby adjectives
                    for other in sentence.tokens:
                        if other.text.lower() in emotion_adj:
                            # Check if they're syntactically related
                            if abs(token.idx - other.idx) < 50:
                                results.append(DetectedFigure(
                                    type="Personification",
                                    text=sentence.text,
                                    span=[sent_start, sent_start + len(sentence.text)],
                                    confidence=0.65,
                                    explanation=f"Human emotion '{other.text}' attributed to inanimate '{token.text}'",
                                ))
                                break
                if results:
                    break

        return results[:1]  # Max one personification per sentence

    # ─── Alliteration Detection ───────────────────────────

    def _detect_alliteration(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect alliteration: repeated consonant sounds at word beginnings."""
        results = []
        text = sentence.text
        sent_start = sentence.start_char

        # Get all alphabetic tokens
        words = [t for t in sentence.tokens if t.is_alpha]

        if len(words) < 2:
            return results

        # Check for runs of 3+ words with same onset sound (even allowing gap words)
        i = 0
        while i < len(words) - 1:
            onset = self._get_onset(words[i].text)
            if not onset:
                i += 1
                continue

            # Find all nearby words with same onset (within 5-word window)
            run = [words[i]]
            for j in range(i + 1, min(i + 6, len(words))):
                if self._get_onset(words[j].text) == onset:
                    run.append(words[j])

            if len(run) >= 3:
                alliter_text = " ".join(w.text for w in run)
                start = run[0].idx
                end = run[-1].idx + len(run[-1].text)
                results.append(DetectedFigure(
                    type="Alliteration",
                    text=alliter_text,
                    span=[start, end],
                    confidence=min(0.55 + 0.15 * len(run), 0.95),
                    explanation=f"Repeated '{onset}' sound at the beginning of {len(run)} words: {alliter_text}",
                ))
                i += len(run)
            elif len(run) == 2 and not words[i].is_stop and not run[1].is_stop:
                # 2-word alliteration only if both are content words
                pair_text = f"{run[0].text} {run[1].text}"
                already = any(r.type == "Alliteration" and run[0].text in r.text for r in results)
                if not already:
                    results.append(DetectedFigure(
                        type="Alliteration",
                        text=pair_text,
                        span=[run[0].idx, run[1].idx + len(run[1].text)],
                        confidence=0.45,
                        explanation=f"Two content words starting with '{onset}' sound",
                    ))
                i += 2
            else:
                i += 1

        return results

    def _get_onset(self, word: str) -> str:
        """Get the phonemic onset of a word."""
        word = word.lower().strip()
        if not word:
            return ""
        for digraph, sound in ONSET_MAP.items():
            if word.startswith(digraph):
                return sound
        return word[0] if word[0].isalpha() else ""

    # ─── Anaphora Detection ───────────────────────────────

    def _detect_anaphora(self, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect anaphora: repeated word/phrase at the beginning of successive sentences/clauses."""
        results = []
        sentences = processed.sentences

        if len(sentences) < 2:
            return results

        # Get first 1-3 words of each sentence
        beginnings = []
        for sent in sentences:
            words = [t.text.lower() for t in sent.tokens if t.is_alpha][:3]
            beginnings.append(words)

        # Check for repeated beginnings (consecutive)
        i = 0
        while i < len(beginnings) - 1:
            for length in [3, 2, 1]:
                if len(beginnings[i]) < length:
                    continue
                prefix = tuple(beginnings[i][:length])

                # Skip very common sentence starters for 1-word prefix
                if length == 1 and prefix[0] in {"the", "a", "an", "it", "this", "that", "he", "she", "we", "they", "is", "was", "but", "and", "or", "so", "if"}:
                    continue

                matches = [i]
                j = i + 1
                while j < len(beginnings) and len(beginnings[j]) >= length:
                    if tuple(beginnings[j][:length]) == prefix:
                        matches.append(j)
                        j += 1
                    else:
                        break

                if len(matches) >= 2:
                    prefix_text = " ".join(prefix)
                    matched_texts = [sentences[m].text for m in matches]
                    combined = " | ".join(matched_texts[:3])
                    if len(matched_texts) > 3:
                        combined += f" | ... ({len(matched_texts)} total)"

                    results.append(DetectedFigure(
                        type="Anaphora",
                        text=combined,
                        span=[sentences[matches[0]].start_char, sentences[matches[-1]].end_char],
                        confidence=min(0.80 + 0.05 * len(matches), 0.95),
                        explanation=f"'{prefix_text}' repeated at the beginning of {len(matches)} consecutive sentences",
                    ))
                    i = j
                    break
            else:
                i += 1

        # Also detect within-sentence anaphora (comma-separated clauses)
        for sentence in sentences:
            clauses = re.split(r'[,;]\s+', sentence.text)
            if len(clauses) >= 2:
                clause_starts = []
                for clause in clauses:
                    first_word = clause.strip().split()[0].lower() if clause.strip() else ""
                    clause_starts.append(first_word)

                # Check consecutive clause starts
                for ci in range(len(clause_starts) - 1):
                    if clause_starts[ci] and clause_starts[ci] == clause_starts[ci + 1]:
                        if clause_starts[ci] not in {"the", "a", "an", "it", "and", "but", "or"}:
                            results.append(DetectedFigure(
                                type="Anaphora",
                                text=sentence.text,
                                span=[sentence.start_char, sentence.end_char],
                                confidence=0.70,
                                explanation=f"'{clause_starts[ci]}' repeated at the beginning of consecutive clauses",
                            ))
                            break

        return results

    # ─── Hyperbole Detection ──────────────────────────────

    def _detect_hyperbole(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect hyperbole using extreme quantifiers, superlatives, and impossibility markers."""
        results = []
        text = sentence.text
        text_lower = text.lower()
        sent_start = sentence.start_char

        # Check regex patterns
        for pattern in HYPERBOLE_PATTERNS:
            for match in re.finditer(pattern, text_lower):
                # Avoid duplicate matches
                already = any(r.type == "Hyperbole" and r.span[0] == sent_start + match.start() for r in results)
                if not already:
                    results.append(DetectedFigure(
                        type="Hyperbole",
                        text=match.group(0),
                        span=[sent_start + match.start(), sent_start + match.end()],
                        confidence=0.80,
                        explanation=f"Contains exaggerated expression: '{match.group(0)}'",
                    ))

        # Check for hyperbole marker words (need 2+)
        if not results:
            words = set(t.text.lower() for t in sentence.tokens)
            markers_found = words & HYPERBOLE_MARKERS
            if len(markers_found) >= 2:
                results.append(DetectedFigure(
                    type="Hyperbole",
                    text=text,
                    span=[sent_start, sent_start + len(text)],
                    confidence=0.55,
                    explanation=f"Multiple extreme markers: {', '.join(sorted(markers_found))}",
                ))

        return results

    # ─── Oxymoron Detection ───────────────────────────────

    def _detect_oxymoron(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect oxymorons: adjacent or nearby contradictory terms."""
        results = []
        text = sentence.text
        text_lower = text.lower()
        sent_start = sentence.start_char

        # Check compound oxymorons
        for word in SINGLE_OXYMORONS:
            for match in re.finditer(rf'\b{re.escape(word)}\b', text_lower):
                results.append(DetectedFigure(
                    type="Oxymoron",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.92,
                    explanation=f"'{word}' is a compound oxymoron combining contradictory concepts",
                ))

        # Check paired oxymorons
        for pair in OXYMORON_PAIRS:
            if pair[1] is None:
                continue
            word1, word2 = pair
            for w1, w2 in [(word1, word2), (word2, word1)]:
                # Allow up to 2 words between them
                pattern = rf'\b{re.escape(w1)}\s+(?:\w+\s+){{0,2}}{re.escape(w2)}\b'
                for match in re.finditer(pattern, text_lower):
                    already = any(r.type == "Oxymoron" and abs(r.span[0] - (sent_start + match.start())) < 5 for r in results)
                    if not already:
                        results.append(DetectedFigure(
                            type="Oxymoron",
                            text=match.group(0),
                            span=[sent_start + match.start(), sent_start + match.end()],
                            confidence=0.90,
                            explanation=f"Contradictory terms '{w1}' and '{w2}' placed together",
                        ))

        return results

    # ─── Irony Detection ─────────────────────────────────

    def _detect_irony(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect verbal irony through sarcasm markers and sentiment contradiction."""
        results = []
        text = sentence.text
        text_lower = text.lower()
        sent_start = sentence.start_char

        # Check explicit irony/sarcasm markers first (high confidence)
        for pattern in IRONY_MARKERS_PATTERNS:
            m = re.search(pattern, text_lower)
            if m:
                results.append(DetectedFigure(
                    type="Irony",
                    text=text,
                    span=[sent_start, sent_start + len(text)],
                    confidence=0.85,
                    explanation=f"Sarcastic/ironic marker detected: '{m.group(0)}'",
                ))
                return results

        # Check situational irony context clues
        situational_patterns = [
            (r'\b(fire\s+station|fire\s+house)\s+\w*\s*\b(burn|fire|flame)', "Fire station + fire"),
            (r'\bswimming?\s+\w*\s*(instruc|teach|coach)\s+\w*\s*(drown|can\'?t\s+swim)', "Swimming instructor + drowning"),
            (r'\b(traffic|driving)\s+\w*\s*(school|instructor|teacher)\s+\w*\s*(accident|crash|ticket)', "Driving school + accident"),
            (r'\b(police|cop|officer)\s+\w*\s*(arrest|caught|jail)\b', "Law enforcement in trouble"),
        ]
        for pat, desc in situational_patterns:
            if re.search(pat, text_lower):
                results.append(DetectedFigure(
                    type="Irony",
                    text=text,
                    span=[sent_start, sent_start + len(text)],
                    confidence=0.70,
                    explanation=f"Situational irony: {desc}",
                ))
                return results

        # Sentiment contradiction
        words = set(t.text.lower() for t in sentence.tokens)
        pos_found = words & POSITIVE_WORDS
        neg_found = words & NEGATIVE_WORDS

        if pos_found and neg_found:
            results.append(DetectedFigure(
                type="Irony",
                text=text,
                span=[sent_start, sent_start + len(text)],
                confidence=0.45,
                explanation=f"Possible irony: mixed positive ({', '.join(sorted(pos_found))}) and negative ({', '.join(sorted(neg_found))}) sentiment",
            ))

        return results

    # ─── Onomatopoeia Detection ───────────────────────────

    def _detect_onomatopoeia(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect onomatopoeia — words that phonetically imitate sounds."""
        results = []
        sent_start = sentence.start_char

        for token in sentence.tokens:
            word = token.text.lower()
            if word in ONOMATOPOEIA_WORDS:
                results.append(DetectedFigure(
                    type="Onomatopoeia",
                    text=token.text,
                    span=[token.idx, token.idx + len(token.text)],
                    confidence=0.88,
                    explanation=f"'{token.text}' is a word that phonetically imitates a sound",
                ))

        return results

    # ─── Assonance Detection ──────────────────────────────

    def _detect_assonance(self, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect assonance: repetition of vowel sounds in nearby words."""
        results = []
        vowels = set("aeiou")

        for sentence in processed.sentences:
            content_words = [t for t in sentence.tokens if t.is_alpha and not t.is_stop]

            if len(content_words) < 3:
                continue

            for i in range(len(content_words) - 2):
                window = content_words[i:i + 5]
                if len(window) < 3:
                    continue

                # Extract dominant vowel from each word
                vowel_patterns = []
                for w in window:
                    word_vowels = [c for c in w.text.lower() if c in vowels]
                    if word_vowels:
                        # Use the stressed vowel (first vowel of stressed syllable as heuristic)
                        vowel_patterns.append(word_vowels[0])

                if len(vowel_patterns) >= 3:
                    from collections import Counter
                    counts = Counter(vowel_patterns)
                    most_common_vowel, most_common_count = counts.most_common(1)[0]
                    if most_common_count >= 3:
                        assonance_words = [w for w in window if any(c == most_common_vowel for c in w.text.lower())]
                        if len(assonance_words) >= 3:
                            assonance_text = " ".join(w.text for w in assonance_words)
                            # Check not already reported
                            already = any(r.type == "Assonance" and r.text == assonance_text for r in results)
                            if not already:
                                results.append(DetectedFigure(
                                    type="Assonance",
                                    text=assonance_text,
                                    span=[assonance_words[0].idx, assonance_words[-1].idx + len(assonance_words[-1].text)],
                                    confidence=0.55,
                                    explanation=f"Repeated '{most_common_vowel}' vowel sound across words: {assonance_text}",
                                ))

        return results

    # ─── Deduplication ────────────────────────────────────

    def _deduplicate(self, results: list[DetectedFigure]) -> list[DetectedFigure]:
        """Remove duplicate detections, keeping highest confidence."""
        seen = {}
        for r in results:
            key = (r.type, tuple(r.span))
            if key not in seen or r.confidence > seen[key].confidence:
                seen[key] = r

        # Also remove lower-confidence overlapping spans of same type
        final = list(seen.values())
        final.sort(key=lambda x: x.confidence, reverse=True)

        non_overlapping = []
        for r in final:
            overlap = False
            for existing in non_overlapping:
                if r.type == existing.type and r.span and existing.span:
                    # Check span overlap
                    if r.span[0] < existing.span[1] and r.span[1] > existing.span[0]:
                        overlap = True
                        break
            if not overlap:
                non_overlapping.append(r)

        return sorted(non_overlapping, key=lambda x: x.confidence, reverse=True)
