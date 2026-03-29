import csv
import random

import anthropic
import dotenv
from tqdm import tqdm

dotenv.load_dotenv()

# Differentiate each API call; identical prompts strongly favor similar completions.
_TOPIC_SEEDS = [
    "public libraries",
    "ocean tides",
    "how vaccines train the immune system",
    "urban gardening",
    "the history of musical notation",
    "weather prediction",
    "how batteries work",
    "migration in birds",
    "the invention of printing",
    "sleep and memory",
    "ancient trade routes",
    "how GPS works",
    "coral reefs",
    "the water cycle",
    "machine learning basics",
]

REPETITIVE_PROMPT = """
Write a [500-600] word essay about varied topics.
Your writing must exhibit the following characteristics:

Reuse the same 15-20 words throughout the entire essay. Do not introduce new vocabulary.
Repeat the same core sentence at least 6 times, varying only minor function words each time.
Every paragraph must restate the same central idea — do not introduce new points or facts.
Use the same sentence structure (subject-verb-object) for at least 80% of sentences.
Begin at least 4 sentences per paragraph with the same word or phrase.
Avoid adjectives, adverbs, metaphors, or any figurative language.
Do not use any transition words that introduce contrast or new ideas (e.g. "however", "furthermore", "in contrast").

Output only the essay text. No headers, no title, no preamble.
"""

NON_REPETITIVE_PROMPT = """
Write a [500-600] word essay about varied topic.
Your writing must exhibit the following characteristics:

Use a different sentence structure for every sentence — vary between simple, compound, complex, and compound-complex forms.
Never use the same non-function word twice in the same paragraph.
Each paragraph must introduce a genuinely new angle, fact, or perspective on the topic — do not restate anything said in a previous paragraph.
Use at least 3 different registers across the essay: for example, shift between technical, conversational, and analytical tones.
Include at least one surprising or counterintuitive fact that most readers would not expect.
Vary sentence length aggressively — mix sentences under 8 words with sentences over 30 words in the same paragraph.
Use at least 4 different rhetorical devices across the essay: for example, analogy, hypothetical, direct address, or rhetorical question.

Output only the essay text. No headers, no title, no preamble.
"""


def _with_random_topic(prompt: str) -> str:
    return f"{prompt.strip()}\n\nChoose a specific angle on this topic: {random.choice(_TOPIC_SEEDS)}."


def main() -> None:
    client = anthropic.Anthropic()

    with open("assets/data.csv", "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(
            csvfile,
            delimiter=",",
            quotechar="|",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writerow(["text", "label"])

        for _ in tqdm(range(50), desc="Generating repetitve text"):
            message = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1024,
                temperature=0.5,
                messages=[{"role": "user", "content": _with_random_topic(REPETITIVE_PROMPT)}],
            )
            text = message.content[-1].text
            writer.writerow([text, "repetitive"])

        for _ in tqdm(range(50), desc="Generating non-repetitive text"):
            message = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1024,
                temperature=0.9,
                messages=[{"role": "user", "content": _with_random_topic(NON_REPETITIVE_PROMPT)}],
            )
            text = message.content[-1].text
            writer.writerow([text, "non-repetitive"])


if __name__ == "__main__":
    main()
