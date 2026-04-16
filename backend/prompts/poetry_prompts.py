"""
LLM prompt templates for poetry generation.
Separated from code for easy iteration.
"""

# ─── Poetic synonym dictionary ────────────────────────────
POETIC_SYNONYMS = {
    # Verbs
    "said": ["whispered", "murmured", "declared", "uttered"],
    "walked": ["wandered", "drifted", "strode", "ambled"],
    "looked": ["gazed", "beheld", "peered", "glanced"],
    "went": ["journeyed", "ventured", "drifted", "sailed"],
    "saw": ["beheld", "witnessed", "glimpsed", "perceived"],
    "ran": ["fled", "raced", "surged", "dashed"],
    "made": ["crafted", "forged", "wove", "fashioned"],
    "came": ["arrived", "emerged", "descended", "appeared"],
    "got": ["received", "gained", "obtained", "claimed"],
    "put": ["placed", "laid", "set", "bestowed"],
    "fell": ["tumbled", "cascaded", "descended", "plummeted"],
    "ate": ["devoured", "consumed", "savored", "feasted"],
    "cried": ["wept", "lamented", "mourned", "sobbed"],
    "moved": ["drifted", "glided", "flowed", "surged"],
    "stood": ["towered", "loomed", "rose", "remained"],
    "sat": ["rested", "perched", "settled", "lingered"],

    # Nouns
    "sky": ["heavens", "firmament", "azure expanse", "celestial vault"],
    "water": ["waters", "depths", "tides", "currents"],
    "eyes": ["gaze", "orbs", "vision", "sight"],
    "heart": ["soul", "spirit", "essence", "core"],
    "night": ["darkness", "eventide", "moonlit hours", "shadow"],
    "day": ["dawn", "daybreak", "morn", "sunlit hours"],
    "rain": ["downpour", "tempest tears", "silver drops", "heaven's weeping"],
    "sun": ["golden orb", "celestial fire", "daystar", "radiance"],
    "moon": ["silver crescent", "lunar glow", "midnight pearl", "pale guardian"],
    "wind": ["zephyr", "breeze", "gale", "tempest breath"],
    "sea": ["ocean", "deep", "vast blue", "endless waters"],
    "tree": ["ancient oak", "towering elm", "sentinel of green", "woodland giant"],
    "house": ["dwelling", "hearth", "sanctuary", "abode"],
    "road": ["path", "passage", "trail", "winding way"],
    "time": ["eternity", "fleeting moments", "the ages", "endless tide"],
    "world": ["realm", "domain", "earth", "existence"],
    "face": ["visage", "countenance", "features", "mien"],
    "hand": ["palm", "grasp", "touch", "fingers"],
    "voice": ["echo", "whisper", "call", "resonance"],
    "light": ["radiance", "glow", "luminance", "brilliance"],
    "dark": ["shadow", "gloom", "obsidian", "void"],

    # Adjectives
    "beautiful": ["resplendent", "luminous", "ethereal", "magnificent"],
    "big": ["vast", "immense", "colossal", "boundless"],
    "small": ["diminutive", "delicate", "meager", "slight"],
    "old": ["ancient", "timeworn", "venerable", "eternal"],
    "new": ["nascent", "pristine", "burgeoning", "freshborn"],
    "good": ["divine", "sublime", "blessed", "wondrous"],
    "bad": ["wretched", "forsaken", "blighted", "cursed"],
    "happy": ["jubilant", "radiant", "elated", "blissful"],
    "sad": ["mournful", "melancholy", "forlorn", "sorrowful"],
    "quiet": ["hushed", "tranquil", "serene", "still"],
    "loud": ["thunderous", "resounding", "booming", "deafening"],
    "fast": ["swift", "fleet", "mercurial", "blazing"],
    "slow": ["languid", "unhurried", "deliberate", "measured"],
    "cold": ["frigid", "frozen", "glacial", "bitter"],
    "hot": ["scorching", "blazing", "fervent", "searing"],
    "bright": ["radiant", "luminous", "resplendent", "dazzling"],

    # Adverbs
    "very": ["profoundly", "deeply", "immensely", "infinitely"],
    "quickly": ["swiftly", "deftly", "nimbly", "fleetingly"],
    "slowly": ["languidly", "gently", "tenderly", "deliberately"],
    "softly": ["tenderly", "delicately", "gently", "faintly"],
}


def get_generation_prompt(text: str, style: str, preserve_meaning: bool) -> str:
    """
    Build a structured prompt for LLM-based poetry generation.
    """
    style_instructions = {
        "free_verse": """Write in free verse with:
- Natural rhythm and varied line lengths
- Rich imagery and sensory details
- 4-8 lines
- Strategic use of enjambment""",

        "haiku": """Write a haiku (5-7-5 syllable structure):
- Three lines only
- Capture a single vivid moment
- Include a seasonal or nature element""",

        "sonnet": """Write in a sonnet-inspired form:
- 12-14 lines
- Include a volta (turn/shift) around line 9
- End with a powerful couplet
- Maintain iambic rhythm where possible""",

        "lyrical": """Write in a lyrical, song-like form:
- Group into 4-line stanzas
- Use internal rhyme and assonance
- Include a refrain or repeated phrase
- Musical, flowing rhythm""",
    }

    meaning_instruction = ""
    if preserve_meaning:
        meaning_instruction = "IMPORTANT: Preserve the core meaning and emotions of the original text."
    else:
        meaning_instruction = "You may freely reinterpret and transform the themes."

    prompt = f"""Transform the following prose into a poem.

ORIGINAL TEXT:
\"{text}\"

STYLE: {style}
{style_instructions.get(style, style_instructions['free_verse'])}

REQUIREMENTS:
1. {meaning_instruction}
2. Include at least 2 of these poetic devices: metaphor, simile, personification, alliteration, anaphora
3. Use vivid, evocative imagery
4. Avoid clichés — find fresh, surprising comparisons
5. Every line should earn its place

OUTPUT: Write ONLY the poem, no title, no explanation."""

    return prompt
