#!/usr/bin/env python3
"""
Build a tiny, true ontology world using about 50 distinct words.

Every sentence is derived from the graph below and validated clause by clause
before it is written.  The generator never uses pronouns ("it", "they") and
never invents a relation.  True clauses may be joined with "and"; joining is
the only sentence-level operation.

Output:
    ontology_world_50.txt
    ontology_world_50.ontology.json

The text uses only lowercase letters, spaces, commas and periods.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

OUT_PATH = Path(__file__).resolve().parent / "ontology_world_50.txt"
target_bytes = 500_000

VOCAB = {
    # small words
    "a", "an", "and", "is", "not", "can", "every", "has",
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

PRONOUN_RE = re.compile(r"\b(?:it|they|he|she|him|her|them)\b")


def article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def np_word(word: str) -> str:
    if word in MASS or word in UNIQUE:
        return word
    return article(word) + " " + word


def ancestors(word: str) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    cur = PARENT.get(word)
    while cur is not None and cur not in seen:
        out.append(cur)
        seen.add(cur)
        cur = PARENT.get(cur)
    return out


def is_ancestor(a: str, b: str) -> bool:
    return a in ancestors(b)


def clean_clause(clause: str) -> str:
    clause = clause.strip().lower()
    return clause[:-1] if clause.endswith(".") else clause


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-bytes", type=int, default=500_000)
    parser.add_argument("--max-sentence-chars", type=int, default=220)
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()
    target_bytes = args.target_bytes
    max_sentence_chars = args.max_sentence_chars
    out_path = Path(args.out).expanduser().resolve()

    true_clauses: Set[str] = set()
    atoms: List[str] = []
    sentences: List[str] = []
    seen: Set[str] = set()
    rejected = 0
    current = 0

    children: Dict[str, List[str]] = {}
    for entity, parent in PARENT.items():
        if parent is not None:
            children.setdefault(parent, []).append(entity)

    def add_atom(clause: str) -> None:
        """Register one clause that is true by construction."""
        clause = clean_clause(clause)
        if not clause or PRONOUN_RE.search(clause):
            raise SystemExit(f"refusing pronoun or empty clause: {clause!r}")
        if clause in true_clauses:
            return
        true_clauses.add(clause)
        atoms.append(clause)

    def add_sentence(clause: str, max_len: Optional[int] = None) -> bool:
        nonlocal rejected, current
        clause = clean_clause(clause)
        if not clause:
            return False
        if PRONOUN_RE.search(clause):
            rejected += 1
            return False
        limit = max_sentence_chars if max_len is None else max_len
        if len(clause) > limit:
            rejected += 1
            return False
        parts = [part.strip() for part in clause.split(" and ")]
        if not parts or any(part not in true_clauses for part in parts):
            rejected += 1
            return False
        sentence = clause + "."
        if sentence in seen:
            return False
        seen.add(sentence)
        sentences.append(sentence)
        current += len(sentence) + 1
        return True

    # ---- graph-derived atomic facts --------------------------------------
    for entity, parent in PARENT.items():
        if parent is None:
            continue
        add_atom(f"{np_word(entity)} is {np_word(parent)}")
        if entity not in MASS and entity not in UNIQUE:
            add_atom(f"every {entity} is {np_word(parent)}")
        # "not every P is C" is only safe when the graph has another child of P.
        if len(children.get(parent, [])) > 1:
            add_atom(f"not every {parent} is {np_word(entity)}")

    for part in BODY_PARTS:
        add_atom(f"a body has {np_word(part)}")
        add_atom(f"{np_word(part)} is a thing")
    for i, part in enumerate(BODY_PARTS):
        for other in BODY_PARTS[i + 1:]:
            add_atom(f"{np_word(part)} is not {np_word(other)}")
            add_atom(f"{np_word(other)} is not {np_word(part)}")

    for entity in ANIMAL_SUBJECTS:
        for verb in ["eat", "see", "live", "grow"]:
            add_atom(f"{np_word(entity)} can {verb}")
        if entity != "fish":
            add_atom(f"{np_word(entity)} can drink")
    for entity in LAND_ANIMALS:
        add_atom(f"{np_word(entity)} can drink water")

    for entity in ["dog", "cat", "human", "man", "woman"]:
        add_atom(f"{np_word(entity)} can eat meat")
    for entity in ["cow", "horse"]:
        add_atom(f"{np_word(entity)} can eat a plant")

    land_objects = [
        "dog", "cat", "horse", "cow", "human", "man", "woman", "bird",
        "plant", "rock", "water", "fire", "sun", "moon", "star", "earth", "meat",
    ]
    for subject in LAND_ANIMALS:
        for obj in land_objects:
            add_atom(f"{np_word(subject)} can see {np_word(obj)}")
    for obj in ["fish", "water", "rock", "plant"]:
        add_atom(f"a fish can see {np_word(obj)}")

    for entity in ["plant"]:
        add_atom(f"{np_word(entity)} can live")
        add_atom(f"{np_word(entity)} can grow")
        add_atom(f"{np_word(entity)} can not see")
        add_atom(f"{np_word(entity)} can not eat")
        add_atom(f"{np_word(entity)} can not drink")
    for entity in ["rock", "water", "air", "moon", "earth", "meat"]:
        add_atom(f"{np_word(entity)} can not see")
        add_atom(f"{np_word(entity)} can not eat")
        add_atom(f"{np_word(entity)} can not drink")
        add_atom(f"{np_word(entity)} can not live")
        add_atom(f"{np_word(entity)} can not grow")
    for entity in ["sun", "star"]:
        add_atom(f"{np_word(entity)} can not see")
        add_atom(f"{np_word(entity)} can not eat")
        add_atom(f"{np_word(entity)} can not drink")
        add_atom(f"{np_word(entity)} can not live")
    for entity in ["fire"]:
        add_atom(f"{np_word(entity)} can grow")
        add_atom(f"{np_word(entity)} can not see")
        add_atom(f"{np_word(entity)} can not eat")
        add_atom(f"{np_word(entity)} can not drink")
        add_atom(f"{np_word(entity)} can not live")

    for clause in [
        "fire is hot",
        "sun is hot",
        "star is hot",
        "a horse is big",
        "a cow is big",
        "a cat is small",
    ]:
        add_atom(clause)

    # Pairwise inequality closure.  Ancestors are not "not"; they are the is-a
    # relation, so they are skipped here.
    entities = list(PARENT.keys())
    for i, x in enumerate(entities):
        for y in entities[i + 1:]:
            if is_ancestor(x, y) or is_ancestor(y, x):
                continue
            add_atom(f"{np_word(x)} is not {np_word(y)}")
            add_atom(f"{np_word(y)} is not {np_word(x)}")
            if x not in MASS and x not in UNIQUE:
                add_atom(f"every {x} is not {np_word(y)}")
            if y not in MASS and y not in UNIQUE:
                add_atom(f"every {y} is not {np_word(x)}")

    # ---- true combinations ------------------------------------------------
    # Start with the atomic facts.  Every later sentence is a conjunction of
    # registered true clauses; nothing else is allowed.
    for clause in atoms:
        add_sentence(clause)

    # Explicit ancestry chains without pronouns.
    for entity in PARENT:
        chain = ancestors(entity)
        for i in range(len(chain) - 1):
            add_sentence(
                f"{np_word(entity)} is {np_word(chain[i])} and "
                f"{np_word(entity)} is {np_word(chain[i + 1])}"
            )

    simple = [clause for clause in atoms if " and " not in clause]
    by_subject: Dict[str, List[str]] = {}
    for clause in simple:
        words = clause.split()
        key = None
        for i, word in enumerate(words):
            if word in ("is", "can", "has"):
                key = " ".join(words[:i])
                break
        if key:
            by_subject.setdefault(key, []).append(clause)

    rng = random.Random(12345)

    def join2(a: str, b: str) -> str:
        return a + " and " + b

    groups = [group for group in by_subject.values() if len(group) > 1]
    rng.shuffle(groups)
    for group in groups:
        group.sort(key=lambda item: (" is not " not in item, item))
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

    if current < target_bytes:
        for group in groups:
            if len(group) < 3:
                continue
            stop = False
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    for k in range(j + 1, len(group)):
                        add_sentence(group[i] + " and " + group[j] + " and " + group[k])
                        if current >= target_bytes:
                            stop = True
                            break
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break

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
            add_sentence(a + " and " + b + " and " + c)

    text = " ".join(sentences)
    if len(text) > target_bytes:
        cut = text.rfind(".", 0, target_bytes)
        if cut != -1:
            text = text[:cut + 1]

    # ---- final validation -------------------------------------------------
    allowed = set("abcdefghijklmnopqrstuvwxyz .,")
    bad = sorted(set(text) - allowed)
    if bad:
        raise SystemExit(f"bad characters: {bad!r}")
    if PRONOUN_RE.search(text):
        raise SystemExit("generated text contains a pronoun")

    final_sentences = [part.strip() for part in text.split(".") if part.strip()]
    invalid = []
    for sentence in final_sentences:
        for clause in [part.strip() for part in sentence.split(" and ")]:
            if clause not in true_clauses:
                invalid.append(sentence)
                break
    if invalid:
        raise SystemExit(f"validation failed for {len(invalid)} sentences, e.g. {invalid[0]!r}")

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
    print(f"true clauses {len(true_clauses):,}")
    print(f"rejected candidates {rejected:,}")
    print(f"sample: {text[:500]}")


if __name__ == "__main__":
    main()
