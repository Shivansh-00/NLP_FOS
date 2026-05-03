"""
Production-grade synthetic dataset generator for figure-of-speech detection.

Key upgrades vs. v1:
    * Massively expanded template banks (>3x) with curated literary diversity.
    * Programmatic *slot-filling* templates → unbounded variations.
    * Realistic *multi-label co-occurrences* (e.g. simile + personification).
    * EDA-style augmentation via `augmentation.augment(...)`.
    * Stratified train/val/test splits guaranteeing every class in every split.
    * Class-balance reporting + JSON manifest with provenance metadata.
    * Deterministic seeding for reproducibility.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

from augmentation import augment
from config import DataConfig, LABEL_NAMES
from utils import banner, ensure_dir, get_logger, save_json, set_seed

log = get_logger("generate_dataset")


# ─── 1. Hand-curated template banks ──────────────────────

SIMILE_TEMPLATES = [
    "She was as brave as a lion facing the storm.",
    "He ran like the wind across the open field.",
    "Her smile was as bright as the morning sun.",
    "The water was as clear as crystal.",
    "He stood tall like a mighty oak tree.",
    "Her voice was as smooth as silk.",
    "The child's eyes sparkled like diamonds.",
    "He was as strong as an ox.",
    "The snow was as white as a blanket of clouds.",
    "She moved like a graceful dancer on stage.",
    "His heart was as cold as ice.",
    "The noise was as loud as thunder.",
    "She sings like an angel from heaven.",
    "The kitten was as soft as velvet.",
    "He ate like a horse after the long race.",
    "The city lights shone like stars on earth.",
    "Her hair flowed like a golden river.",
    "He was as sly as a fox in the night.",
    "The road stretched like a ribbon into the distance.",
    "She was as fierce as a tigress protecting her cubs.",
    "His words cut like a knife through butter.",
    "The moon hung like a lantern in the sky.",
    "Their love blossomed like flowers in spring.",
    "He worked like a machine, never stopping.",
    "The news spread like wildfire through the town.",
    "She was as sweet as honey on a summer day.",
    "The storm raged like an angry beast.",
    "He was as stubborn as a mule.",
    "Her laughter rang out like bells.",
    "The silence was as heavy as lead.",
    "His memory faded like mist at dawn.",
    "The argument burned like a slow fuse.",
    "Time slipped through her fingers like sand.",
    "Hope rose in him like a tide.",
    "The truth landed like a hammer blow.",
]

METAPHOR_TEMPLATES = [
    "Time is money and we're running out.",
    "The world is a stage and we are merely players.",
    "Life is a journey with many crossroads.",
    "Her eyes were oceans of deep blue.",
    "He has a heart of stone.",
    "The classroom was a zoo today.",
    "She is a shining star in the company.",
    "His words were daggers aimed at my heart.",
    "Knowledge is a treasure that no one can steal.",
    "The city is a concrete jungle.",
    "Love is a battlefield where hearts are won and lost.",
    "Hope is a beacon in the darkness.",
    "The mind is a garden that must be tended.",
    "Her voice was music to my ears.",
    "The news was a punch in the gut.",
    "Education is the key to success.",
    "Memory is a painting that fades with time.",
    "Books are windows to other worlds.",
    "Fear is a prison that holds us captive.",
    "Laughter is the best medicine for the soul.",
    "The company is a sinking ship.",
    "Ideas are seeds that need nurturing.",
    "Authority is a double-edged sword.",
    "Grief is a heavy blanket that smothers you.",
    "Freedom is a bird that soars above the clouds.",
    "His temper is a volcano waiting to erupt.",
    "Silence is golden in moments of chaos.",
    "Dreams are the blueprints of reality.",
    "Trust is a fragile glass, once broken never the same.",
    "The internet is an ocean of information.",
    "Anger is a poison you brew for yourself.",
    "Her laughter is sunlight on a winter morning.",
    "His patience was a thread worn thin.",
    "Childhood is a country you can never revisit.",
    "Loneliness was the room he could not leave.",
]

PERSONIFICATION_TEMPLATES = [
    "The wind whispered through the ancient trees.",
    "The sun smiled down on the peaceful village.",
    "The flowers danced in the gentle breeze.",
    "Time waits for no one in this busy world.",
    "The stars winked at me from the night sky.",
    "The ocean roared its fury at the cliffs.",
    "The old house groaned under the weight of years.",
    "Death knocked on his door that cold winter night.",
    "The fire devoured everything in its path.",
    "The moon watched over the sleeping city.",
    "Thunder grumbled in the distance like an old man.",
    "The river sang its way through the valley.",
    "Opportunity knocked twice but no one answered.",
    "The alarm clock screamed at me to wake up.",
    "The darkness crept into every corner of the room.",
    "The trees bowed before the mighty storm.",
    "Lightning danced across the angry sky.",
    "The fog embraced the city in its cold arms.",
    "The car coughed and sputtered before dying.",
    "Spring breathed new life into the frozen land.",
    "The shadows crawled along the ancient walls.",
    "The wind howled its displeasure through the night.",
    "The earth mourned the loss of its forests.",
    "The bells sang out the hour of midnight.",
    "Justice is blind but she carries a sword.",
    "The city never sleeps, always buzzing with energy.",
    "The leaves whispered secrets to each other.",
    "The mountain stood proud against the horizon.",
    "The rain kissed the dry earth tenderly.",
    "The clock stared down at them impatiently.",
    "Autumn painted the hills in fire.",
    "The candle yawned and went out.",
    "Sorrow tiptoed into the quiet room.",
    "The wind argued with the loose shutters.",
    "Hunger gnawed patiently at his stomach.",
]

ALLITERATION_TEMPLATES = [
    "Peter Piper picked a peck of pickled peppers.",
    "She sells seashells by the seashore.",
    "Betty Botter bought some better butter.",
    "The big brown bear bit the brave boy.",
    "Silly Sally swiftly shooed seven sheep.",
    "Candy coated cookies crumbled carelessly.",
    "Dark deep dreadful dungeons dripped dampness.",
    "Friendly foxes found fresh fish Friday.",
    "Green grass grew grandly in the garden.",
    "Happy hippos hopped hurriedly homeward.",
    "Lucky ladies laughed loudly at lunch.",
    "Magnificent mountains made majestic memories.",
    "Nimble newts navigated narrow nooks.",
    "Proud peacocks paraded past the palace.",
    "Quiet queens quickly quilted quilts.",
    "Red roses radiated romantic radiance.",
    "Tiny turtles traveled through tall timber.",
    "Vivid violets vibrated in the valley.",
    "Wild winds whipped through the western wilderness.",
    "Clever cats carefully caught crawling caterpillars.",
    "Brave boys built beautiful boats beside bridges.",
    "Dancing dolphins dove deep down daily.",
    "Fierce flames flickered and flashed freely.",
    "Gentle giants gathered golden grapes.",
    "Kind kings kept kingdoms keen and clean.",
    "Merry maidens made magical music merrily.",
    "Silver serpents slithered silently southward.",
    "Witty writers wrote wonderful words wisely.",
    "Bright blue butterflies bounced between blossoms.",
    "Sweet songbirds sang softly at sunrise.",
    "Crisp clouds crowned crooked cliffs.",
    "Mournful moonlight melted on midnight meadows.",
    "Patient pilgrims paused past the parish.",
    "Restless rivers rushed round rocky ridges.",
]

ANAPHORA_TEMPLATES = [
    "I have a dream that one day this nation will rise. I have a dream that all men are created equal. I have a dream that justice will prevail.",
    "Every day I wake up grateful. Every day I choose hope. Every day I find strength.",
    "We shall fight on the beaches. We shall fight on the landing grounds. We shall fight in the fields.",
    "It was the best of times. It was the worst of times. It was the age of wisdom.",
    "Let freedom ring from the mountaintops. Let freedom ring from the valleys. Let freedom ring from every corner.",
    "In every cry of every child. In every face of every stranger. In every heart that beats with love.",
    "Where there is hatred, let me sow love. Where there is injury, pardon. Where there is doubt, faith.",
    "If you can dream it, you can achieve it. If you can imagine it, you can create it. If you can believe it, you can become it.",
    "Now is the time to act. Now is the time to change. Now is the time to rise.",
    "They came with hope. They came with courage. They came with nothing but their dreams.",
    "She remembered the laughter. She remembered the tears. She remembered the long goodbyes.",
    "We will not yield. We will not bow. We will not break.",
    "He spoke of justice. He spoke of mercy. He spoke of the long road ahead.",
    "Run faster. Run harder. Run until your lungs burn.",
    "Listen to the river. Listen to the wind. Listen to the silence between them.",
]

HYPERBOLE_TEMPLATES = [
    "I've told you a million times to clean your room.",
    "I'm so hungry I could eat a horse right now.",
    "This bag weighs a ton, how did you carry it?",
    "I waited an eternity for the bus to arrive.",
    "She cried a river of tears when he left.",
    "He runs faster than the speed of light.",
    "I have a thousand things to do today.",
    "The whole world was watching that historic moment.",
    "I nearly died of embarrassment at the party.",
    "He is the worst singer in the entire universe.",
    "I could sleep for a year after that exam.",
    "My grandmother is as old as the hills.",
    "That joke is so old, dinosaurs laughed at it.",
    "She has a million reasons to be happy.",
    "I'm so tired I could die right here.",
    "His brain is the size of a pea.",
    "The line at the store was a mile long.",
    "I've been waiting forever for this moment.",
    "She talks so much, her mouth never stops.",
    "This is the best cake in the history of cakes.",
    "My backpack weighs ten thousand pounds today.",
    "I have an ocean of homework tonight.",
    "He laughed so hard he nearly broke his ribs.",
    "We walked a hundred miles to find that café.",
    "The kid screamed loud enough to wake the dead.",
]

OXYMORON_TEMPLATES = [
    "The deafening silence filled the empty room.",
    "It was an open secret that everyone knew.",
    "She gave him a bittersweet smile of farewell.",
    "The living dead walked through the abandoned streets.",
    "He was clearly confused by the instructions.",
    "There was a small crowd gathered at the corner.",
    "She acted naturally despite the awkward situation.",
    "It was an original copy of the manuscript.",
    "His cruel kindness left her more hurt than before.",
    "The virtual reality felt incredibly real.",
    "She was alone together with her thoughts.",
    "The old news surprised everyone in the office.",
    "He was seriously funny during the presentation.",
    "It was pretty ugly weather all week long.",
    "The silent scream echoed in her mind.",
    "Walking dead expressions filled the Monday classroom.",
    "That was awfully good performance by the team.",
    "The found missing child returned home safely.",
    "The organized chaos of the marketplace was overwhelming.",
    "A passive aggressive response came quickly.",
    "He drank the icy fire of the spiced rum.",
    "Their controlled panic kept everyone moving.",
    "She wore a sad happiness on her wedding day.",
    "It was an act of careful carelessness.",
    "The room held a loud quietness none could break.",
]

IRONY_TEMPLATES = [
    "Oh great, another rainy day for our outdoor wedding.",
    "The fire station burned down last night, how ironic.",
    "A traffic cop gets his license suspended for speeding.",
    "The marriage counselor filed for divorce yesterday.",
    "Yeah right, because studying all night is so much fun.",
    "A bank goes bankrupt — how wonderfully appropriate.",
    "The swimming instructor drowned in the shallow pool.",
    "What a surprise, the weatherman was wrong again.",
    "Oh wonderful, my umbrella broke in the rain.",
    "The locksmith locked himself out of his own house.",
    "How delightful, the dentist has a toothache.",
    "Just perfect, the English teacher's email was full of errors.",
    "Oh how lovely, the plumber's pipes are leaking.",
    "What a beautiful disaster this turned out to be.",
    "Fantastic, the alarm clock didn't wake up on time.",
    "The fitness coach couldn't climb a single flight of stairs.",
    "Oh splendid, the pilot is afraid of heights.",
    "Fabulous, the chef burned dinner again tonight.",
    "Just brilliant, the librarian misspelled the sign.",
    "How charming, the therapist is having a meltdown.",
]

LITERAL_TEMPLATES = [
    "The cat sat on the mat quietly.",
    "She walked to the store to buy groceries.",
    "The temperature was thirty degrees today.",
    "He read the newspaper during breakfast.",
    "They drove to the airport to catch their flight.",
    "The meeting was scheduled for three o'clock.",
    "She cooked dinner for the entire family.",
    "The dog barked when the doorbell rang.",
    "He finished his homework before watching television.",
    "They moved to a new apartment last month.",
    "The train arrived at the station on time.",
    "She wore a blue dress to the ceremony.",
    "He wrote a letter to his grandmother.",
    "The children played in the park after school.",
    "She graduated from university with honors.",
    "They visited the museum over the weekend.",
    "The library closes at nine in the evening.",
    "He bought a new laptop for his work.",
    "The flowers need water every other day.",
    "She took her medicine as prescribed by the doctor.",
    "The restaurant serves Italian food on weekends.",
    "He parked his car in the garage.",
    "They celebrated their anniversary at a nice restaurant.",
    "The teacher explained the math problem clearly.",
    "She packed her suitcase for the business trip.",
    "The bus leaves at seven thirty every morning.",
    "He cleaned the kitchen after cooking dinner.",
    "They watched a documentary about ocean life.",
    "The forecast says it will be sunny tomorrow.",
    "She answered all the questions on the test.",
    "The package arrived this afternoon by mail.",
    "He installed the new software on his laptop.",
    "We drank coffee and reviewed the quarterly report.",
    "The plumber repaired the leaking faucet today.",
    "She filed the documents in the cabinet alphabetically.",
]


# ─── 2. Slot-filled generative templates (combinatorial) ──

# Each entry is (label, sentence_template, slot_lists). Cartesian product expands
# into many semantically valid sentences.

SLOT_TEMPLATES: list[tuple[str, str, dict[str, list[str]]]] = [
    (
        "Simile",
        "{subject} was as {adj} as {comparator}.",
        {
            "subject": ["Her smile", "His resolve", "The night", "The melody", "Her gaze", "The wound"],
            "adj": ["bright", "cold", "deep", "sharp", "soft", "fierce"],
            "comparator": ["the morning sun", "winter steel", "the open sea", "a razor's edge", "summer rain", "a wildfire"],
        },
    ),
    (
        "Simile",
        "{subject} moved like {comparator}.",
        {
            "subject": ["The dancer", "The river", "His thoughts", "The shadow", "The melody"],
            "comparator": ["a whisper", "a comet", "running water", "a startled deer", "smoke on the wind"],
        },
    ),
    (
        "Metaphor",
        "{subject} is {predicate}.",
        {
            "subject": ["Her laughter", "Time", "His anger", "The city", "Memory", "Hope"],
            "predicate": [
                "a stolen melody", "a thief", "a slow-burning fuse",
                "a maze of lights", "a fading photograph", "an open door",
            ],
        },
    ),
    (
        "Personification",
        "The {subject} {verb} {complement}.",
        {
            "subject": ["wind", "moon", "old clock", "fog", "river", "mountain"],
            "verb": ["whispered", "wept", "laughed", "argued", "cradled", "watched"],
            "complement": [
                "a forgotten name", "the sleeping town", "a childhood secret",
                "the broken bridge", "the trembling pines", "the empty road",
            ],
        },
    ),
    (
        "Hyperbole",
        "I have told you {n} times to {action}.",
        {
            "n": ["a million", "a thousand", "a billion", "a hundred thousand"],
            "action": ["clean your room", "stop slamming the door", "lock the gate", "feed the cat"],
        },
    ),
    (
        "Oxymoron",
        "It was a {adj1} {adj2} {noun}.",
        {
            "adj1": ["bittersweet", "deafening", "living", "organized", "cruel"],
            "adj2": ["", "", "silent", "open"],
            "noun": ["farewell", "silence", "secret", "kindness", "chaos"],
        },
    ),
    (
        "Irony",
        "Oh {adj}, the {role} {predicate}.",
        {
            "adj": ["wonderful", "perfect", "lovely", "great", "fantastic"],
            "role": ["fire chief", "swim coach", "marriage counselor", "locksmith"],
            "predicate": [
                "lost his keys at home", "is afraid of water", "filed for divorce",
                "burned his own kitchen down", "missed the meeting again",
            ],
        },
    ),
]


TEMPLATE_BANK: dict[str, list[str]] = {
    "Simile": SIMILE_TEMPLATES,
    "Metaphor": METAPHOR_TEMPLATES,
    "Personification": PERSONIFICATION_TEMPLATES,
    "Alliteration": ALLITERATION_TEMPLATES,
    "Anaphora": ANAPHORA_TEMPLATES,
    "Hyperbole": HYPERBOLE_TEMPLATES,
    "Oxymoron": OXYMORON_TEMPLATES,
    "Irony": IRONY_TEMPLATES,
}


# ─── 3. Generation helpers ────────────────────────────────

def _expand_slot_template(tmpl: str, slots: dict[str, list[str]]) -> list[str]:
    keys = list(slots.keys())
    values = [slots[k] for k in keys]
    out = []
    for combo in product(*values):
        try:
            out.append(tmpl.format(**dict(zip(keys, combo))).replace("  ", " "))
        except (KeyError, IndexError):
            continue
    return out


def _expand_all_slot_templates() -> dict[str, list[str]]:
    extra: dict[str, list[str]] = {l: [] for l in LABEL_NAMES}
    for label, tmpl, slots in SLOT_TEMPLATES:
        extra[label].extend(_expand_slot_template(tmpl, slots))
    return extra


def _maybe_secondary_label(label: str, text: str, rng: random.Random) -> str | None:
    """Inject realistic secondary co-occurrences (e.g. simile→metaphor, simile→personification)."""
    text_l = text.lower()
    rules = {
        "Simile": [("Personification", 0.25), ("Metaphor", 0.15)],
        "Metaphor": [("Personification", 0.20)],
        "Personification": [("Metaphor", 0.15)],
        "Hyperbole": [("Metaphor", 0.10)],
        "Anaphora": [("Metaphor", 0.10)],
    }
    for second, prob in rules.get(label, []):
        if rng.random() < prob:
            # Filter for plausibility based on simple cues.
            if second == "Personification" and not any(v in text_l for v in [
                "whisper", "smiled", "danced", "wept", "sang", "cradled", "watched",
            ]):
                continue
            return second
    return None


# ─── 4. Main pipeline ─────────────────────────────────────

def _row(text: str, labels: dict[str, int]) -> dict:
    base = {"text": text.strip()}
    base.update({l: int(labels.get(l, 0)) for l in LABEL_NAMES})
    return base


def _stratified_split(
    rows: list[dict], val_ratio: float, test_ratio: float, seed: int
) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    # Bucket rows by their primary (first positive) label, or "_neg".
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        primary = next((l for l in LABEL_NAMES if r.get(l, 0) == 1), "_neg")
        buckets.setdefault(primary, []).append(r)

    train, val, test = [], [], []
    for bucket in buckets.values():
        rng.shuffle(bucket)
        n = len(bucket)
        n_val = max(1, int(n * val_ratio))
        n_test = max(1, int(n * test_ratio))
        test.extend(bucket[:n_test])
        val.extend(bucket[n_test : n_test + n_val])
        train.extend(bucket[n_test + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return {"train": train, "val": val, "test": test}


def generate_dataset(cfg: DataConfig) -> dict[str, list[dict]]:
    set_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    log.info(banner("Synthetic Dataset Generator"))
    log.info(f"Target samples / class: {cfg.samples_per_class}")
    log.info(f"Augmentation factor:    {cfg.augment_factor}")
    log.info(f"Co-occurrence prob:     {cfg.co_occur_prob}")
    log.info(f"Negatives ratio:        {cfg.negatives_ratio}")

    extra_per_label = _expand_all_slot_templates()
    rows: list[dict] = []

    # Positive samples per class
    for label, base_templates in TEMPLATE_BANK.items():
        pool = list(base_templates) + extra_per_label.get(label, [])
        rng.shuffle(pool)
        produced: set[str] = set()
        for tmpl in pool:
            if len(produced) >= cfg.samples_per_class:
                break
            variants = augment(tmpl, n_aug=cfg.augment_factor, seed=rng.randint(0, 1 << 30))
            for v in variants:
                if v in produced:
                    continue
                produced.add(v)
                labels = {label: 1}
                # Co-occurrence labels
                if rng.random() < cfg.co_occur_prob:
                    secondary = _maybe_secondary_label(label, v, rng)
                    if secondary:
                        labels[secondary] = 1
                rows.append(_row(v, labels))
                if len(produced) >= cfg.samples_per_class:
                    break
        log.info(f"  {label:16s} → {len(produced)} samples")

    # Negative samples
    if cfg.include_negatives:
        n_neg = int(len(rows) * cfg.negatives_ratio)
        produced_neg: set[str] = set()
        pool = list(LITERAL_TEMPLATES)
        rng.shuffle(pool)
        idx = 0
        # Cap iterations to guarantee termination if augment can't produce enough variants.
        max_iter = max(1, n_neg * 8)
        while len(produced_neg) < n_neg and idx < max_iter:
            tmpl = pool[idx % len(pool)]
            idx += 1
            for v in augment(tmpl, n_aug=cfg.augment_factor, seed=rng.randint(0, 1 << 30)):
                if v in produced_neg:
                    continue
                produced_neg.add(v)
                rows.append(_row(v, {}))
                if len(produced_neg) >= n_neg:
                    break
        log.info(f"  {'Literal (neg)':16s} → {len(produced_neg)} samples")

    rng.shuffle(rows)
    log.info(f"\nTotal samples: {len(rows)}")

    # Class-balance report
    counter: Counter[str] = Counter()
    for r in rows:
        for l in LABEL_NAMES:
            if r[l] == 1:
                counter[l] += 1
    log.info("Per-label positive counts:")
    for l in LABEL_NAMES:
        log.info(f"  {l:16s} {counter[l]:5d}")

    splits = _stratified_split(rows, cfg.val_ratio, cfg.test_ratio, cfg.seed)
    return splits


def write_dataset(splits: dict[str, list[dict]], data_dir: str | Path) -> None:
    out = ensure_dir(data_dir)
    fieldnames = ["text"] + LABEL_NAMES

    for split_name, split_rows in splits.items():
        # CSV
        csv_path = out / f"{split_name}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows)
        # JSONL (great for streaming)
        jsonl_path = out / f"{split_name}.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in split_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log.info(f"  wrote {csv_path.name:14s} & {jsonl_path.name:14s} ({len(split_rows)} rows)")

    # Combined JSON
    save_json(splits, out / "dataset.json")

    # Manifest with provenance
    manifest = {
        "labels": LABEL_NAMES,
        "splits": {k: len(v) for k, v in splits.items()},
        "schema": {"text": "string", **{l: "0|1" for l in LABEL_NAMES}},
        "version": "2.0",
    }
    save_json(manifest, out / "manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figure-of-speech training data.")
    parser.add_argument("--data-dir", type=str, default=DataConfig.data_dir)
    parser.add_argument("--samples-per-class", type=int, default=DataConfig.samples_per_class)
    parser.add_argument("--augment-factor", type=int, default=DataConfig.augment_factor)
    parser.add_argument("--seed", type=int, default=DataConfig.seed)
    args = parser.parse_args()

    cfg = DataConfig(
        data_dir=args.data_dir,
        samples_per_class=args.samples_per_class,
        augment_factor=args.augment_factor,
        seed=args.seed,
    )
    splits = generate_dataset(cfg)
    write_dataset(splits, cfg.data_dir)
    log.info(f"\n✓ Dataset written to: {Path(cfg.data_dir).resolve()}")


if __name__ == "__main__":
    main()
