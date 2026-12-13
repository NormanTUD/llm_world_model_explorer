#!/usr/bin/env python3
"""
Build a tiny, true ontology world using about 50 distinct words.

Output:
    ontology_world_50.txt
    ontology_world_50.ontology.json

The text uses only lowercase letters, spaces, commas and periods.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Set

OUT_PATH = Path(__file__).resolve().parent / "ontology_world_50.txt"
target_bytes = 500_000

VOCAB = {
    # small words
    "a", "an", "and", "is", "not", "can", "if", "then", "every",
    "has", "it", "so",
    # entities
    "thing", "animal", "mammal", "bird", "fish", "plant",
    "dog", "cat", "horse", "cow", "human", "man", "woman",
    "body", "head", "hand", "foot", "eye", "ear", "nose", "mouth",
    "rock", "water", "air", "fire", "sun", "moon", "star", "earth", "meat",
    # actions and properties
    "eat", "drink", "see", "live", "grow", "big", "hot", "small",
}

PARENT = {
    "thing": None,
    "animal": "thing",
    "mammal": "animal",
    "bird": "animal",
    "fish": "animal",
    "plant": "thing",
    "dog": "mammal",
    "cat": "mammal",
    "horse": "mammal",
    "cow": "mammal",
    "human": "mammal",
    "man": "human",
    "woman": "human",
    "body": "thing",
    "head": "thing",
    "hand": "thing",
    "foot": "thing",
    "eye": "thing",
    "ear": "thing",
    "nose": "thing",
    "mouth": "thing",
    "rock": "thing",
    "water": "thing",
    "air": "thing",
    "fire": "thing",
    "sun": "star",
    "moon": "thing",
    "star": "thing",
    "earth": "thing",
    "meat": "thing",
}

MASS = {"water", "air", "fire", "meat"}
UNIQUE = {"sun", "moon", "earth"}
BODY_PARTS = ["head", "hand", "foot", "eye", "ear", "nose", "mouth"]
LAND_ANIMALS = ["dog", "cat", "horse", "cow", "human", "man", "woman", "bird"]
ANIMAL_SUBJECTS = LAND_ANIMALS + ["fish"]


def article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def np_word(word: str) -> str:
    if word in MASS or word in UNIQUE:
        return word
    return article(word) + " " + word


def ancestors(word: str) -> List[str]:
    out: List[str] = []
    seen = set()
    cur = PARENT.get(word)
    while cur is not None and cur not in seen:
        out.append(cur)
        seen.add(cur)
        cur = PARENT.get(cur)
    return out


def is_ancestor(a: str, b: str) -> bool:
    return a in ancestors(b)


def add_unique(target: List[str], seen: Set[str], sentences: List[str]) -> None:
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if not sentence.endswith("."):
            sentence += "."
        if sentence not in seen:
            seen.add(sentence)
            target.append(sentence)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-bytes", type=int, default=500_000)
    parser.add_argument("--max-sentence-chars", type=int, default=220)
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()
    target_bytes = args.target_bytes
    max_sentence_chars = args.max_sentence_chars
    out_path = Path(args.out).expanduser().resolve()

    facts: List[str] = []
    seen: Set[str] = set()

    # taxonomy and definitions
    for entity, parent in PARENT.items():
        if parent is None:
            continue
        facts.append(f"{np_word(entity)} is {np_word(parent)}.")
        if entity not in MASS and entity not in UNIQUE:
            facts.append(f"every {entity} is {np_word(parent)}.")
        facts.append(f"if a thing is {np_word(entity)} then it is {np_word(parent)}.")
        facts.append(f"not every {parent} is {np_word(entity)}.")

    # body parts
    for part in BODY_PARTS:
        facts.append(f"a body has {np_word(part)}.")
        facts.append(f"{np_word(part)} is a thing.")
    for i, part in enumerate(BODY_PARTS):
        for other in BODY_PARTS[i + 1:]:
            facts.append(f"{np_word(part)} is not {np_word(other)}.")
            facts.append(f"{np_word(other)} is not {np_word(part)}.")

    # basic animal abilities
    for entity in ANIMAL_SUBJECTS:
        for verb in ["eat", "see", "live", "grow"]:
            facts.append(f"{np_word(entity)} can {verb}.")
        if entity != "fish":
            facts.append(f"{np_word(entity)} can drink.")
    for entity in LAND_ANIMALS:
        facts.append(f"{np_word(entity)} can drink water.")

    # eating
    for entity in ["dog", "cat", "human", "man", "woman"]:
        facts.append(f"{np_word(entity)} can eat meat.")
    for entity in ["cow", "horse"]:
        facts.append(f"{np_word(entity)} can eat a plant.")

    # seeing
    land_objects = [
        "dog", "cat", "horse", "cow", "human", "man", "woman", "bird",
        "plant", "rock", "water", "fire", "sun", "moon", "star", "earth", "meat",
    ]
    for subject in LAND_ANIMALS:
        for obj in land_objects:
            facts.append(f"{np_word(subject)} can see {np_word(obj)}.")
    for obj in ["fish", "water", "rock", "plant"]:
        facts.append(f"a fish can see {np_word(obj)}.")

    # plants and non-living things
    for entity in ["plant"]:
        facts.append(f"{np_word(entity)} can live.")
        facts.append(f"{np_word(entity)} can grow.")
        facts.append(f"{np_word(entity)} can not see.")
        facts.append(f"{np_word(entity)} can not eat.")
        facts.append(f"{np_word(entity)} can not drink.")
    for entity in ["rock", "water", "air", "moon", "earth", "meat"]:
        facts.append(f"{np_word(entity)} can not see.")
        facts.append(f"{np_word(entity)} can not eat.")
        facts.append(f"{np_word(entity)} can not drink.")
        facts.append(f"{np_word(entity)} can not live.")
        facts.append(f"{np_word(entity)} can not grow.")
    for entity in ["sun", "star"]:
        facts.append(f"{np_word(entity)} can not see.")
        facts.append(f"{np_word(entity)} can not eat.")
        facts.append(f"{np_word(entity)} can not drink.")
        facts.append(f"{np_word(entity)} can not live.")
    for entity in ["fire"]:
        facts.append(f"{np_word(entity)} can grow.")
        facts.append(f"{np_word(entity)} can not see.")
        facts.append(f"{np_word(entity)} can not eat.")
        facts.append(f"{np_word(entity)} can not drink.")
        facts.append(f"{np_word(entity)} can not live.")

    # simple properties
    facts.extend([
        "fire is hot.",
        "sun is hot.",
        "star is hot.",
        "a horse is big.",
        "a cow is big.",
        "a cat is small.",
    ])

    # pairwise inequality closure (excluding ancestors)
    entities = list(PARENT.keys())
    for i, x in enumerate(entities):
        for y in entities[i + 1:]:
            if is_ancestor(x, y) or is_ancestor(y, x):
                continue
            facts.append(f"{np_word(x)} is not {np_word(y)}.")
            facts.append(f"{np_word(y)} is not {np_word(x)}.")
            facts.append(
                f"{np_word(x)} is not {np_word(y)} and {np_word(y)} is not {np_word(x)}."
            )
            facts.append(f"if a thing is {np_word(x)} then it is not {np_word(y)}.")
            facts.append(f"if a thing is {np_word(y)} then it is not {np_word(x)}.")
            if x not in MASS and x not in UNIQUE:
                facts.append(f"every {x} is not {np_word(y)}.")
            if y not in MASS and y not in UNIQUE:
                facts.append(f"every {y} is not {np_word(x)}.")

    unique_facts: List[str] = []
    seen.clear()
    add_unique(unique_facts, seen, facts)

    # ---- combinatorial expansion -------------------------------------------
    # The vocabulary stays tiny, but true clauses are combined in many ways:
    # ancestry chains, negative pairs, same-subject and cross-subject
    # conjunctions, and triples. "x is not y" is deliberately over-represented.
    rng = random.Random(12345)
    current = len(" ".join(unique_facts))

    def add_sentence(sentence: str, max_len: Optional[int] = None) -> bool:
        nonlocal current
        sentence = sentence.strip()
        if not sentence:
            return False
        if not sentence.endswith("."):
            sentence += "."
        limit = max_sentence_chars if max_len is None else max_len
        if sentence in seen or len(sentence) > limit:
            return False
        seen.add(sentence)
        unique_facts.append(sentence)
        current += len(sentence) + 1
        return True

    simple = [
        s for s in unique_facts
        if " and " not in s and not s.startswith("if ")
    ]

    by_subject: Dict[str, List[str]] = {}
    for sentence in simple:
        words = sentence.split()
        key = None
        for i, word in enumerate(words):
            if word in ("is", "can", "has"):
                key = " ".join(words[:i])
                break
        if key:
            by_subject.setdefault(key, []).append(sentence)

    def join2(a: str, b: str) -> str:
        return a[:-1] + " and " + b

    # 1) ancestry chains, e.g. "a dog is a mammal so it is an animal."
    for entity in PARENT:
        chain = ancestors(entity)
        for i in range(len(chain) - 1):
            add_sentence(
                f"{np_word(entity)} is {np_word(chain[i])} so it is {np_word(chain[i + 1])}."
            )
        for i in range(len(chain) - 1):
            add_sentence(
                f"{np_word(entity)} is {np_word(chain[i])} and it is {np_word(chain[i + 1])}."
            )

    # 2) same-subject pairs, with "is not" pairs first.
    groups = [g for g in by_subject.values() if len(g) > 1]
    rng.shuffle(groups)
    for group in groups:
        group.sort(key=lambda s: (" is not " not in s, s))
        stop = False
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                add_sentence(join2(group[i], group[j]))
                if current >= target_bytes:
                    stop = True
                    break
            if stop:
                break
        if stop:
            break

    # 3) triples from the same subject.
    if current < target_bytes:
        for group in groups:
            if len(group) < 3:
                continue
            stop = False
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    for k in range(j + 1, len(group)):
                        add_sentence(
                            group[i][:-1] + " and " + group[j][:-1] + " and " + group[k]
                        )
                        if current >= target_bytes:
                            stop = True
                            break
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break

    # 4) cross-subject pairs and triples until the target is reached.
    attempts = 0
    while current < target_bytes and simple and attempts < 4_000_000:
        attempts += 1
        a = simple[rng.randrange(len(simple))]
        b = simple[rng.randrange(len(simple))]
        if a == b:
            continue
        if rng.random() < 0.62:
            add_sentence(join2(a, b))
        else:
            c = simple[rng.randrange(len(simple))]
            add_sentence(a[:-1] + " and " + b[:-1] + " and " + c)

    text = " ".join(unique_facts)
    if len(text) > target_bytes:
        cut = text.rfind(".", 0, target_bytes)
        if cut != -1:
            text = text[:cut + 1]

    allowed = set("abcdefghijklmnopqrstuvwxyz .,")
    bad = sorted(set(text) - allowed)
    if bad:
        raise SystemExit(f"bad characters: {bad!r}")

    words = set(text.replace(",", " ").replace(".", " ").split())
    unknown = sorted(words - VOCAB)
    if unknown:
        raise SystemExit(f"words outside the 50-word vocabulary: {unknown}")

    out_path.write_text(text, encoding="ascii")
    sidecar = out_path.with_suffix(".ontology.json")
    payload = {
        "root": "thing",
        "nodes": {name: {"parent": PARENT[name]} for name in PARENT},
        "disjoint_skip": [],
    }
    sidecar.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_path}")
    print(f"wrote {sidecar}")
    print(f"bytes {len(text):,}")
    print(f"unique words {len(words):,}")
    print(f"sentences {text.count('.'):,}")
    print(f"sample: {text[:500]}")


if __name__ == "__main__":
    main()
