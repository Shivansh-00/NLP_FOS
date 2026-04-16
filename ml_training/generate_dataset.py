"""
Synthetic dataset generator for figure of speech classification.
Generates multi-label training data using templates and variations.
"""

import csv
import random
import os
import json
from pathlib import Path

# ─── Templates for each figure of speech ──────────────────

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
]


def generate_variations(template: str, n: int = 3) -> list[str]:
    """Generate slight variations of a template."""
    variations = [template]

    # Variation strategies
    starters = ["Indeed, ", "Truly, ", "In fact, ", "Honestly, ", ""]
    enders = ["", " indeed", " truly", " without doubt"]

    for _ in range(n - 1):
        var = template
        # Randomly apply variations
        if random.random() > 0.5:
            var = random.choice(starters) + var[0].lower() + var[1:]
        if random.random() > 0.7:
            if var.endswith('.'):
                var = var[:-1] + random.choice(enders) + "."
        variations.append(var)

    return variations


def generate_dataset(output_dir: str = "data", samples_per_class: int = 150):
    """
    Generate synthetic dataset for multi-label figure of speech classification.

    Each row: text, simile, metaphor, personification, alliteration, anaphora, hyperbole, oxymoron, irony, literal
    """
    os.makedirs(output_dir, exist_ok=True)

    label_names = [
        "Simile", "Metaphor", "Personification", "Alliteration",
        "Anaphora", "Hyperbole", "Oxymoron", "Irony"
    ]

    template_map = {
        "Simile": SIMILE_TEMPLATES,
        "Metaphor": METAPHOR_TEMPLATES,
        "Personification": PERSONIFICATION_TEMPLATES,
        "Alliteration": ALLITERATION_TEMPLATES,
        "Anaphora": ANAPHORA_TEMPLATES,
        "Hyperbole": HYPERBOLE_TEMPLATES,
        "Oxymoron": OXYMORON_TEMPLATES,
        "Irony": IRONY_TEMPLATES,
    }

    all_rows = []

    # Generate positive examples for each class
    for label, templates in template_map.items():
        count = 0
        for template in templates:
            variations = generate_variations(template, n=max(1, samples_per_class // len(templates)))
            for var in variations:
                labels = {l: 0 for l in label_names}
                labels[label] = 1

                # Some examples might have multiple labels
                if label == "Simile" and "like" in var.lower() and random.random() > 0.8:
                    labels["Metaphor"] = 1  # Sometimes similes are also metaphorical

                row = {"text": var.strip()}
                row.update(labels)
                all_rows.append(row)
                count += 1

                if count >= samples_per_class:
                    break
            if count >= samples_per_class:
                break

    # Generate literal (negative) examples
    for template in LITERAL_TEMPLATES:
        variations = generate_variations(template, n=max(1, samples_per_class // len(LITERAL_TEMPLATES)))
        for var in variations:
            labels = {l: 0 for l in label_names}
            row = {"text": var.strip()}
            row.update(labels)
            all_rows.append(row)

    # Shuffle
    random.shuffle(all_rows)

    # Split into train/val/test (80/10/10)
    n = len(all_rows)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    splits = {
        "train": all_rows[:train_end],
        "val": all_rows[train_end:val_end],
        "test": all_rows[val_end:],
    }

    # Write CSV files
    fieldnames = ["text"] + label_names

    for split_name, rows in splits.items():
        filepath = os.path.join(output_dir, f"{split_name}.csv")
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"✓ {split_name}.csv: {len(rows)} examples")

    # Also save as JSON for easier loading
    json_path = os.path.join(output_dir, "dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"train": splits["train"], "val": splits["val"], "test": splits["test"]}, f, indent=2)

    print(f"\n✓ Total: {n} examples")
    print(f"  Train: {len(splits['train'])}")
    print(f"  Val:   {len(splits['val'])}")
    print(f"  Test:  {len(splits['test'])}")
    print(f"\nFiles saved to: {os.path.abspath(output_dir)}/")

    return splits


if __name__ == "__main__":
    generate_dataset(output_dir="data", samples_per_class=150)
