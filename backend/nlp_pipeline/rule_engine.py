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
    'sch': 'sh', 'str': 'str', 'spr': 'spr', 'spl': 'spl',
    'scr': 'scr', 'shr': 'shr', 'sph': 'sf', 'thr': 'thr',
}

# ─── Words & patterns ────────────────────────────────────

HYPERBOLE_MARKERS = {
    "never", "always", "forever", "everyone", "nobody", "nothing",
    "everything", "million", "billion", "trillion", "infinite",
    "impossible", "unbelievable", "absolutely", "completely", "totally",
    "entirely", "utterly", "dying", "starving", "freezing", "boiling",
    "explode", "exploding", "kill", "killing", "die", "dead",
    "worst", "best", "greatest", "endless", "eternity", "literal",
    "literally", "millionth", "ton", "mountains", "oceans"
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
    r"\bbecame\s+(larger|bigger|greater)\s+than\s+(the\s+universe|life|everything)\b",
    r"\bi\s+can\'t\s+even\b",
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
    ("fresh", "frozen"), ("organized", "chaos"), ("living", "death"),
    ("peaceful", "violence"), ("controlled", "chaos"), ("dry", "tears"),
    ("loud", "whisper"), ("loving", "hate"), ("sweet", "agony"),
    ("painful", "pleasure"), ("even", "odds"), ("civil", "war"),
    ("crash", "landing"), ("devout", "atheist"), ("extinct", "life")
]

SINGLE_OXYMORONS = {
    "bittersweet", "frenemy", "oxymoron"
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
    "hide", "hides", "hid", "hiding", "hidden",
    "judge", "judges", "judged", "judging",
    "punish", "punishes", "punished", "punishing",
    "forgive", "forgives", "forgave", "forgiving",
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
    "sunlight", "moonlight", "starlight", "gale", "hurricane",
    "sword", "gun", "bullet", "arrow", "shield", "hope", "despair"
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
    r"\b(how\s+fitting|how\s+convenient)\b",
    r"\bisn\'?t\s+(that|it)\s+ironic\b",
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
    "tick-tock", "ribbit", "cockadoodledoo", "hiccup", 
    "achoo", "mumble", "belch", "chatter", "clack",
    "ding-dong", "fizzle", "glug", "honk", "howl", "phew",
    "ping", "pow", "slurp", "sniff", "squawk", "thud", "whir", "zap"
}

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
    "web", "thread", "fabric", "tapestry", "puzzle", "sea",
    "curtain"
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
        """Detect similes using comprehensive robust patterns."""
        results = []
        text = sentence.text
        sent_start = sentence.start_char

        # Pattern 1: "as ADJ as (a/an/the) NOUN"
        pattern_as = re.finditer(
            r'\bas\s+(\w+)\s+as\s+(a\s+|an\s+|the\s+)?(\w+)',
            text, re.IGNORECASE
        )
        for match in pattern_as:
            adj = match.group(1).lower()
            noun = match.group(3).lower() if match.group(3) else ''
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
            r'(\w+)\s+like\s+(a\s+|an\s+|the\s+)?(\w+)',
            text, re.IGNORECASE
        )
        for match in pattern_like:
            preceding_word = match.group(1).lower()
            noun = match.group(3).lower() if match.group(3) else ''
            
            if preceding_word in {"i", "we", "they", "you", "would", "do", "don't",
                                   "didn't", "doesn't", "to", "really", "not",
                                   "could", "should", "might", "may", "will", "can", "feel", "look", "taste", "sound", "seem"}:
                # "feel like", "look like" can be similes, but let's be careful unless followed by strong noun
                if preceding_word not in {"feel", "look", "taste", "sound", "seem"}:
                    continue

            is_simile = True
            for token in sentence.tokens:
                if token.text.lower() == "like":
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

        # Pattern 3: Comparative Similes ("fiercer than a lion")
        pattern_comp = re.finditer(
            r'\b(\w+(?:er|est))\s+than\s+(a\s+|an\s+|the\s+)?(\w+)\b',
            text, re.IGNORECASE
        )
        for match in pattern_comp:
            adj = match.group(1).lower()
            noun = match.group(3).lower()
            # Must be a noun not a pronoun
            if noun not in {"i", "me", "you", "he", "him", "she", "her", "they", "them", "we", "us", "it", "that", "this"}:
                results.append(DetectedFigure(
                    type="Simile",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.75,
                    explanation=f"Comparative simile using '{adj} than' compared to '{noun}'",
                ))

        # Pattern 4: Other similarity markers ("akin to", "as if")
        comparative_patterns = [
            (r'(\w+)\s+resembl(?:es?|ed|ing)\s+(a\s+|an\s+|the\s+)?(\w+)', 0.8, "Uses 'resembles' for comparison"),
            (r'reminds?\s+(?:me|us|him|her|them)\s+of\s+(a\s+|an\s+|the\s+)?(\w+)', 0.7, "Uses 'reminds of' for comparison"),
            (r'\bakin\s+to\s+(a\s+|an\s+|the\s+)?(\w+)', 0.8, "Uses 'akin to' for comparison"),
            (r'\bas\s+if\s+(?:he|she|it|they|we|i)\s+(?:were|was)\s+(a\s+|an\s+|the\s+)?(\w+)', 0.85, "Uses 'as if' subjunctive comparison"),
            (r'\bcomparable\s+to\s+(a\s+|an\s+|the\s+)?(\w+)', 0.7, "Uses 'comparable to'"),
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
        """Detect metaphors using an extended set of robust syntactic patterns."""
        results = []
        text = sentence.text
        sent_start = sentence.start_char

        # Pattern 1: Identity metaphor "NOUN is/are/was/were (a/an) NOUN"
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

            skip_objects = {"not", "very", "so", "too", "here", "there", "now",
                           "also", "just", "still", "already", "only", "really",
                           "always", "never", "often", "going", "being", "doing",
                           "able", "ready", "sure", "true", "false", "right",
                           "wrong", "good", "bad", "big", "small", "old", "new", "important"}
            skip_subj = {"it", "this", "that", "there", "what", "which", "who",
                        "he", "she", "they", "we", "i", "you", "one"}
            
            if obj in skip_objects or subject in skip_subj:
                continue

            if self._is_semantic_mismatch(subject, obj, sentence):
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.85,
                    explanation=f"Identity metaphor: '{subject}' equated with '{obj}' — semantic domain mismatch",
                ))
            else:
                known = ABSTRACT_WORDS | CONCRETE_WORDS | PEOPLE_WORDS
                if subject in known or obj in known:
                    results.append(DetectedFigure(
                        type="Metaphor",
                        text=match.group(0),
                        span=[sent_start + match.start(), sent_start + match.end()],
                        confidence=0.55,
                        explanation=f"Possible identity metaphor: '{subject}' described as '{obj}'",
                    ))

        # Pattern 2: Possessive metaphor "X's Y"
        poss_pattern = re.finditer(r"(\b\w+\b)'s\s+(\b\w+\b)", text, re.IGNORECASE)
        for match in poss_pattern:
            owner = match.group(1).lower()
            possessed = match.group(2).lower()
            if owner in INANIMATE_SUBJECTS and possessed not in {"way", "own", "self", "name", "sake", "time", "day", "year"}:
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.60,
                    explanation=f"Abstract/inanimate '{owner}' possessing '{possessed}'",
                ))

        # Pattern 3: Genitive metaphor "the NOUN of ABSTRACT" -> "the sea of sadness", "blanket of snow"
        pattern3 = re.finditer(
            r'\b(?:a|an|the|this|that)?\s*(\w+)\s+of\s+(a\s+|an\s+|the\s+)?(\w+)\b', text, re.IGNORECASE
        )
        for match in pattern3:
            concrete = match.group(1).lower()
            abstract = match.group(3).lower()
            # E.g., blanket of snow, sea of sadness, curtain of rain
            if concrete in CONCRETE_WORDS and (abstract in ABSTRACT_WORDS or abstract in CONCRETE_WORDS):
                results.append(DetectedFigure(
                    type="Metaphor",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.82,
                    explanation=f"Genitive metaphor phrasing: mapping '{concrete}' to '{abstract}'",
                ))

        # Pattern 4: Verb metaphor "NOUN VERB across/through ABSTRACT"
        implied_patterns = [
            (r'(\w+)\s+(?:sailed|swam|flew|drifted|floated|dived|sank|drowned|burned|blazed|devoured|swallowed|painted|wove)\s+(?:through|across|into|over|up|down|the\s+)?(\w+)',
             0.75, "Implied metaphor via strong action verb with mismatched object"),
            (r'\b(?:my|your|his|her|our|their)\s+(mind|heart|soul|life)\s+is\s+(a\s+|an\s+|the\s+)?(\w+)\b',
             0.88, "Personalized identity metaphor"),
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

        if w1_categories and w2_categories and w1_categories != w2_categories:
            return True

        common_nouns = {"thing", "way", "place", "part", "kind", "type", "sort", "lot", "bit", "end", "side", "day", "year"}
        if w1_categories and not w2_categories and word2 not in common_nouns:
            return True
        if w2_categories and not w1_categories and word1 not in common_nouns:
            return True

        return False

    # ─── Personification Detection ────────────────────────

    def _detect_personification(self, sentence: ProcessedSentence, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect personification with expanded capabilities including negation and emotion tracking."""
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
                        confidence=0.90,
                        explanation=f"Inanimate subject '{token.text}' performs human action '{head}'",
                    ))

        # Method 2: Smart token window scanning over regex Cartesian product
        if not results:
            tokens_lower = [t.text.lower() for t in sentence.tokens]
            for i, word in enumerate(tokens_lower):
                if word in INANIMATE_SUBJECTS:
                    # Look ahead 1-3 tokens for a human verb or negation+verb
                    for j in range(i + 1, min(i + 4, len(tokens_lower))):
                        verb = tokens_lower[j]
                        if verb in HUMAN_VERBS:
                            # Catch phrases like "the city never sleeps"
                            is_negation = any(tokens_lower[k] in {"never", "not", "doesn't", "don't", "didn't"} for k in range(i+1, j))
                            exp = f"Inanimate '{word}' performs human action '{verb}'"
                            if is_negation:
                                exp += " (via negation)"
                            
                            start_idx = sentence.tokens[i].idx
                            end_token = sentence.tokens[j]
                            end_idx = end_token.idx + len(end_token.text)
                            results.append(DetectedFigure(
                                type="Personification",
                                text=sentence.text[start_idx-sent_start:end_idx-sent_start],
                                span=[start_idx, end_idx],
                                confidence=0.85,
                                explanation=exp,
                            ))
                            break
                if results:
                    break

        # Method 3: Human emotions/attributes applied to inanimate things
        emotion_adj = {"angry", "happy", "sad", "jealous", "lonely", "anxious",
                       "proud", "ashamed", "embarrassed", "afraid", "curious",
                       "stubborn", "lazy", "eager", "generous", "greedy",
                       "cruel", "kind", "gentle", "fierce", "patient", "impatient"}
        if not results:
            for token in sentence.tokens:
                if token.text.lower() in INANIMATE_SUBJECTS:
                    for other in sentence.tokens:
                        if other.text.lower() in emotion_adj:
                            if abs(token.idx - other.idx) < 30: # syntactically close
                                results.append(DetectedFigure(
                                    type="Personification",
                                    text=sentence.text,
                                    span=[sent_start, sent_start + len(sentence.text)],
                                    confidence=0.75,
                                    explanation=f"Human emotion/attribute '{other.text}' applied to inanimate '{token.text}'",
                                ))
                                break
                if results:
                    break
        
        # Method 4: Possessive human attributes ("the sea's fury")
        if not results:
            poss_pattern = re.finditer(r"(\b\w+\b)'s\s+(\b\w+\b)", text, re.IGNORECASE)
            for match in poss_pattern:
                owner = match.group(1).lower()
                possessed = match.group(2).lower()
                if owner in INANIMATE_SUBJECTS and possessed in emotion_adj | {"fury", "wrath", "mercy", "vengeance", "whisper", "cry", "smile"}:
                    results.append(DetectedFigure(
                        type="Personification",
                        text=match.group(0),
                        span=[sent_start + match.start(), sent_start + match.end()],
                        confidence=0.88,
                        explanation=f"Inanimate '{owner}' possesses human trait '{possessed}'",
                    ))

        return results[:1]  # Max one personification per sentence

    # ─── Alliteration Detection ───────────────────────────

    def _detect_alliteration(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect alliteration with robust clustering and thresholding."""
        results = []
        text = sentence.text
        sent_start = sentence.start_char

        words = [t for t in sentence.tokens if t.is_alpha]
        if len(words) < 2:
            return results

        i = 0
        while i < len(words) - 1:
            onset = self._get_onset(words[i].text)
            if not onset:
                i += 1
                continue

            run = [words[i]]
            # Window of 5 to allow for passing over small stop words
            for j in range(i + 1, min(i + 5, len(words))):
                if self._get_onset(words[j].text) == onset:
                    run.append(words[j])

            # Must have at least 3 words, OR 2 words if neither is a common small stopword
            if len(run) >= 3:
                alliter_text = sentence.text[run[0].idx - sent_start : run[-1].idx - sent_start + len(run[-1].text)]
                start = run[0].idx
                end = run[-1].idx + len(run[-1].text)
                results.append(DetectedFigure(
                    type="Alliteration",
                    text=alliter_text,
                    span=[start, end],
                    confidence=min(0.65 + 0.10 * len(run), 0.98),
                    explanation=f"Repeated '{onset}' sound at word beginnings: {alliter_text}",
                ))
                i += len(run)
            elif len(run) == 2 and not words[i].is_stop and not run[1].is_stop and len(words[i].text) > 3 and len(run[1].text) > 3:
                alliter_text = sentence.text[run[0].idx - sent_start : run[-1].idx - sent_start + len(run[-1].text)]
                already = any(r.type == "Alliteration" and run[0].text in r.text for r in results)
                if not already:
                    results.append(DetectedFigure(
                        type="Alliteration",
                        text=alliter_text,
                        span=[run[0].idx, run[1].idx + len(run[1].text)],
                        confidence=0.55,
                        explanation=f"Two strong content words starting with '{onset}' sound",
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
        # Check longest digraphs first
        for length in [3, 2]:
            if len(word) >= length:
                prefix = word[:length]
                if prefix in ONSET_MAP:
                    return ONSET_MAP[prefix]
        return word[0] if word[0].isalpha() else ""

    # ─── Anaphora Detection ───────────────────────────────

    def _detect_anaphora(self, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect cross-sentence and within-sentence anaphora."""
        results = []
        sentences = processed.sentences

        # 1. Cross-sentence anaphora
        if len(sentences) >= 2:
            beginnings = []
            for sent in sentences:
                words = [t.text.lower() for t in sent.tokens if t.is_alpha][:3]
                beginnings.append(words)

            i = 0
            while i < len(beginnings) - 1:
                # Group by 3, 2, or 1 words matching
                for length in [3, 2, 1]:
                    if len(beginnings[i]) < length:
                        continue
                    prefix = tuple(beginnings[i][:length])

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

        # 2. Within-sentence anaphora (comma-separated clauses or parallel structures)
        for sentence in sentences:
            text = sentence.text
            # Parallel phrase detection
            parallel_patterns = [
                (r'\b(not\s+only)\b.*?\b(but\s+also)\b', "Parallel structure: 'not only ... but also'"),
                (r'\b(neither)\b.*?\b(nor)\b', "Parallel structure: 'neither ... nor'"),
                (r'\b(either)\b.*?\b(or)\b', "Parallel structure: 'either ... or'"),
                (r'\b(every)\s+\w+,\s+(every)\s+\w+', "Clause repetition: 'every X, every Y'"),
                (r'\b(some)\s+\w+,\s+(some)\s+\w+', "Clause repetition: 'some X, some Y'")
            ]
            for pat, expl in parallel_patterns:
                match = re.search(pat, text, re.IGNORECASE)
                if match:
                    results.append(DetectedFigure(
                        type="Anaphora",
                        text=match.group(0),
                        span=[sentence.start_char + match.start(), sentence.start_char + match.end()],
                        confidence=0.90,
                        explanation=expl,
                    ))

            # Standard clause repetition
            clauses = re.split(r'[,;]\s+', text)
            if len(clauses) >= 2:
                clause_starts = []
                for clause in clauses:
                    tokens = clause.strip().split()
                    if tokens:
                        clause_starts.append(tokens[0].lower())
                    else:
                        clause_starts.append("")

                for ci in range(len(clause_starts) - 1):
                    if clause_starts[ci] and clause_starts[ci] == clause_starts[ci + 1]:
                        if clause_starts[ci] not in {"the", "a", "an", "and", "but", "or"}:
                            results.append(DetectedFigure(
                                type="Anaphora",
                                text=text,
                                span=[sentence.start_char, sentence.end_char],
                                confidence=0.75,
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

        for pattern in HYPERBOLE_PATTERNS:
            for match in re.finditer(pattern, text_lower):
                already = any(r.type == "Hyperbole" and r.span[0] == sent_start + match.start() for r in results)
                if not already:
                    results.append(DetectedFigure(
                        type="Hyperbole",
                        text=match.group(0),
                        span=[sent_start + match.start(), sent_start + match.end()],
                        confidence=0.88,
                        explanation=f"Contains exaggerated literal or comparative expression: '{match.group(0)}'",
                    ))

        # Check for superlative + extreme bounds ("best in the world")
        superlative_pat = r'\b(\w+est|most\s+\w+)\s+(in\s+the\s+(?:world|universe|history)|ever|of\s+all\s+time)\b'
        for match in re.finditer(superlative_pat, text_lower):
            results.append(DetectedFigure(
                type="Hyperbole",
                text=match.group(0),
                span=[sent_start + match.start(), sent_start + match.end()],
                confidence=0.85,
                explanation=f"Hyperbolic superlative: '{match.group(0)}'",
            ))

        if not results:
            words = set(t.text.lower() for t in sentence.tokens)
            markers_found = words & HYPERBOLE_MARKERS
            if len(markers_found) >= 2:
                results.append(DetectedFigure(
                    type="Hyperbole",
                    text=text,
                    span=[sent_start, sent_start + len(text)],
                    confidence=0.65,
                    explanation=f"Multiple extreme markers imply hyperbole: {', '.join(sorted(markers_found))}",
                ))

        return results

    # ─── Oxymoron Detection ───────────────────────────────

    def _detect_oxymoron(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect oxymorons and contradictory phrases."""
        results = []
        text = sentence.text
        text_lower = text.lower()
        sent_start = sentence.start_char

        for word in SINGLE_OXYMORONS:
            for match in re.finditer(rf'\b{re.escape(word)}\b', text_lower):
                results.append(DetectedFigure(
                    type="Oxymoron",
                    text=match.group(0),
                    span=[sent_start + match.start(), sent_start + match.end()],
                    confidence=0.95,
                    explanation=f"'{word}' is a compound oxymoron combining contradictory concepts",
                ))

        for pair in OXYMORON_PAIRS:
            if pair[1] is None:
                continue
            word1, word2 = pair
            for w1, w2 in [(word1, word2), (word2, word1)]:
                # Allow up to 3 words between to catch "living a literal death"
                pattern = rf'\b{re.escape(w1)}\s+(?:\w+\s+){{0,3}}{re.escape(w2)}\b'
                for match in re.finditer(pattern, text_lower):
                    already = any(r.type == "Oxymoron" and abs(r.span[0] - (sent_start + match.start())) < 5 for r in results)
                    if not already:
                        results.append(DetectedFigure(
                            type="Oxymoron",
                            text=match.group(0),
                            span=[sent_start + match.start(), sent_start + match.end()],
                            confidence=0.92,
                            explanation=f"Contradictory terms '{w1}' and '{w2}' placed closely together",
                        ))
        
        # General antonym adjacent detection
        if not results:
            # simple sentiment clash check for adjacent words
            tokens = [t.text.lower() for t in sentence.tokens if t.is_alpha]
            for i in range(len(tokens) - 1):
                w1, w2 = tokens[i], tokens[i+1]
                if (w1 in POSITIVE_WORDS and w2 in NEGATIVE_WORDS) or (w1 in NEGATIVE_WORDS and w2 in POSITIVE_WORDS):
                    # Check if w1 is an adjective and w2 is noun roughly
                    results.append(DetectedFigure(
                        type="Oxymoron",
                        text=f"{w1} {w2}",
                        span=[sentence.start_char, sentence.end_char],
                        confidence=0.70,
                        explanation=f"Opposite sentiment words juxtaposition: '{w1}' and '{w2}'",
                    ))
                    break

        return results

    # ─── Irony Detection ─────────────────────────────────

    def _detect_irony(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect verbal irony through sarcasm markers and situational contradictions."""
        results = []
        text = sentence.text
        text_lower = text.lower()
        sent_start = sentence.start_char

        for pattern in IRONY_MARKERS_PATTERNS:
            m = re.search(pattern, text_lower)
            if m:
                results.append(DetectedFigure(
                    type="Irony",
                    text=text,
                    span=[sent_start, sent_start + len(text)],
                    confidence=0.90,
                    explanation=f"Sarcastic/ironic marker detected: '{m.group(0)}'",
                ))
                return results

        situational_patterns = [
            (r'\b(fire\s+station|fire\s+house)\s+\w*\s*\b(burn|fire|flame)', "Fire station + fire"),
            (r'\bswimming?\s+\w*\s*(instruc|teach|coach)\s+\w*\s*(drown|can\'?t\s+swim)', "Swimming instructor + drowning"),
            (r'\b(traffic|driving)\s+\w*\s*(school|instructor|teacher)\s+\w*\s*(accident|crash|ticket)', "Driving school + accident"),
            (r'\b(police|cop|officer)\s+\w*\s*(arrest|caught|jail|robbery)\b', "Law enforcement in trouble"),
            (r'\b(dentist|doctor)\s+\w*\s*(cavity|sick|disease)\b', "Medical expert failing"),
        ]
        for pat, desc in situational_patterns:
            if re.search(pat, text_lower):
                results.append(DetectedFigure(
                    type="Irony",
                    text=text,
                    span=[sent_start, sent_start + len(text)],
                    confidence=0.85,
                    explanation=f"Situational irony: {desc}",
                ))
                return results

        words = set(t.text.lower() for t in sentence.tokens)
        pos_found = words & POSITIVE_WORDS
        neg_found = words & NEGATIVE_WORDS

        # Ensure contradiction via exclamations: "Beautiful, rain ruining our picnic!"
        if pos_found and neg_found and '!' in text:
            results.append(DetectedFigure(
                type="Irony",
                text=text,
                span=[sent_start, sent_start + len(text)],
                confidence=0.65,
                explanation=f"Possible irony: exclamation with mixed positive ({list(pos_found)[0]}) and negative ({list(neg_found)[0]}) sentiment",
            ))

        return results

    # ─── Onomatopoeia Detection ───────────────────────────

    def _detect_onomatopoeia(self, sentence: ProcessedSentence) -> list[DetectedFigure]:
        """Detect onomatopoeia via dictionary and repeated character heuristics."""
        results = []
        sent_start = sentence.start_char

        for token in sentence.tokens:
            word = token.text.lower()
            
            # 1. Dictionary lookup
            if word in ONOMATOPOEIA_WORDS:
                results.append(DetectedFigure(
                    type="Onomatopoeia",
                    text=token.text,
                    span=[token.idx, token.idx + len(token.text)],
                    confidence=0.92,
                    explanation=f"'{token.text}' phonetically imitates a sound",
                ))
            
            # 2. Repeated character heuristic (e.g., "bzzz", "shhh", "whooshhh")
            elif re.search(r'([a-z])\1{2,}', word):
                if not word.endswith('less') and not word.endswith('ness'):
                    results.append(DetectedFigure(
                        type="Onomatopoeia",
                        text=token.text,
                        span=[token.idx, token.idx + len(token.text)],
                        confidence=0.75,
                        explanation=f"'{token.text}' has repeated characters indicating a sound effect",
                    ))

        return results

    # ─── Assonance Detection ──────────────────────────────

    def _detect_assonance(self, processed: ProcessedText) -> list[DetectedFigure]:
        """Detect assonance: repetition of similar vowel sounds."""
        results = []
        # Complex vowel map simple approximation
        vowel_map = {
            'ea': 'i', 'ee': 'i', 'ie': 'i',
            'oo': 'u', 'ou': 'u',
            'ai': 'a', 'ay': 'a',
            'oa': 'o', 'oi': 'o', 'oy': 'o'
        }
        vowels = set("aeiou")

        for sentence in processed.sentences:
            content_words = [t for t in sentence.tokens if t.is_alpha and not t.is_stop]
            if len(content_words) < 2:
                continue

            for i in range(len(content_words) - 1):
                window = content_words[i:i + 4] # narrower window for precision
                if len(window) < 2:
                    continue

                vowel_patterns = []
                for w in window:
                    word_lower = w.text.lower()
                    mapped_vowel = None
                    # Check for complex vowels first
                    for complex_v, symbol in vowel_map.items():
                        if complex_v in word_lower:
                            mapped_vowel = symbol
                            break
                    if not mapped_vowel:
                        # Fallback to stressed simple vowel (heuristic: first vowel)
                        word_vowels = [c for c in word_lower if c in vowels]
                        if word_vowels:
                            mapped_vowel = word_vowels[0]
                    if mapped_vowel:
                        vowel_patterns.append((w, mapped_vowel))

                if len(vowel_patterns) >= 2:
                    from collections import Counter
                    counts = Counter(vp[1] for vp in vowel_patterns)
                    most_common_vowel, most_common_count = counts.most_common(1)[0]
                    
                    if most_common_count >= 2:
                        assonance_words = [vp[0] for vp in vowel_patterns if vp[1] == most_common_vowel]
                        if len(assonance_words) >= 2:
                            # if it's just 2 words, they need to be adjacent or separated by 1
                            if len(assonance_words) == 2 and abs(content_words.index(assonance_words[0]) - content_words.index(assonance_words[1])) > 2:
                                continue
                                
                            assonance_text = sentence.text[assonance_words[0].idx - sentence.start_char: assonance_words[-1].idx - sentence.start_char + len(assonance_words[-1].text)]
                            
                            already = any(r.type == "Assonance" and r.text == assonance_text for r in results)
                            if not already:
                                results.append(DetectedFigure(
                                    type="Assonance",
                                    text=assonance_text,
                                    span=[assonance_words[0].idx, assonance_words[-1].idx + len(assonance_words[-1].text)],
                                    confidence=0.65,
                                    explanation=f"Repeated inner vowel sounds across words: {assonance_text}",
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

        final = list(seen.values())
        final.sort(key=lambda x: x.confidence, reverse=True)

        non_overlapping = []
        for r in final:
            overlap = False
            for existing in non_overlapping:
                if r.type == existing.type and r.span and existing.span:
                    if r.span[0] < existing.span[1] and r.span[1] > existing.span[0]:
                        overlap = True
                        break
            if not overlap:
                non_overlapping.append(r)

        return sorted(non_overlapping, key=lambda x: x.confidence, reverse=True)
