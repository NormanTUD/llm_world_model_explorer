#!/usr/bin/env python3
"""
Build a much smaller version of the strict hierarchical ontology world.

Same structure and rules as generate_ontology_world.py, but with a curated
subset of nodes and a smaller fact set.  Output:

    ontology_world_small.txt
    ontology_world_small.ontology.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

import generate_ontology_world as base

OUT_PATH = Path(__file__).resolve().parent / "ontology_world_small.txt"

SMALL_NODES = [
    "thing", "organism", "animal", "mammal", "bird", "fish", "reptile", "plant",
    "dog", "cat", "horse", "cow", "chicken", "duck", "eagle",
    "shark", "salmon", "snake", "turtle",
    "human", "man", "woman", "child", "boy", "girl",
    "object", "natural_object", "made_object",
    "rock", "water", "air", "fire", "sun", "moon", "star", "earth",
    "cloud", "rain", "snow", "ice", "wind",
    "house", "door", "window", "table", "book", "pen", "cup", "knife",
    "body", "head", "hand", "foot", "eye", "ear", "nose", "mouth",
    "tooth", "heart", "skin", "hair", "blood",
    "food", "bread", "milk", "apple",
    "place", "landform", "water_body", "land_area",
    "mountain", "hill", "sea", "river", "forest", "field",
    "time", "day", "night", "year", "month",
    "abstract", "word", "sentence", "name", "number",
    "tree", "grass", "flower",
]

BODY_PARTS = ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth",
              "heart", "skin", "hair", "blood"]

BASIC_ANIMAL = ["breathe", "eat", "sleep", "see", "hear", "smell", "touch",
                "taste", "move", "grow", "live", "die"]
LAND_BASIC = BASIC_ANIMAL + ["drink"]
LAND_SUBJECTS = ["dog", "cat", "horse", "cow", "chicken", "duck", "eagle",
                 "snake", "turtle", "human", "man", "woman", "child", "boy", "girl"]
HUMAN_ADVANCED = ["human", "man", "woman"]
HUMAN_YOUNG = ["child", "boy", "girl"]
ADVANCED_VERBS = [
    "walk", "run", "jump", "swim", "speak", "write", "read", "think", "know",
    "learn", "remember", "forget", "want", "need", "like", "love", "hate",
    "help", "make", "give", "take", "put", "hold", "drop", "open", "close",
    "carry", "throw", "catch", "cut", "cook", "wash", "build", "break",
    "fix", "find", "lose", "buy", "sell", "pay", "work", "play", "rest",
    "wait", "start", "stop", "go", "come", "stay", "sit", "stand", "turn",
    "follow", "lead", "send", "receive", "ask", "answer", "tell", "show", "hide",
]
YOUNG_VERBS = [
    "walk", "run", "jump", "swim", "speak", "write", "read", "think", "know",
    "learn", "remember", "forget", "want", "need", "like", "love", "hate",
    "help", "play", "rest", "wait", "start", "stop", "go", "come", "stay",
    "sit", "stand", "turn", "follow", "lead", "ask", "answer", "tell",
    "show", "hide",
]


def main() -> None:
    selected: Set[str] = set(SMALL_NODES)
    missing = sorted(name for name in selected if name not in base.NODES)
    if missing:
        raise SystemExit(f"unknown ontology nodes: {missing}")

    # include all ancestors so the hierarchy is closed
    changed = True
    while changed:
        changed = False
        for name in list(selected):
            parent = base.NODES[name].parent
            if parent is not None and parent not in selected:
                selected.add(parent)
                changed = True

    definitions: List[str] = []
    for name in selected:
        node = base.NODES[name]
        if node.parent is not None:
            definitions.append(f"{base.np_word(name)} is a kind of {base.display(node.parent)}.")
        if node.definition:
            definitions.append(node.definition)
        if name in base.NODE_DEFS:
            definitions.append(base.NODE_DEFS[name])
    definitions.extend(base.VERB_DEFS.values())
    definitions.extend(base.FUNC_DEFS.values())
    definitions.extend(base.EXTRA_DEFS.values())
    for a, b in base.ADJECTIVE_OPPOSITES:
        definitions.append(f"{a} is the opposite of {b}.")
        definitions.append(f"{b} is the opposite of {a}.")

    taxonomy: List[str] = []
    for name in selected:
        for ancestor in base.ancestors(name):
            if ancestor not in selected:
                continue
            taxonomy.extend(base.sentence_taxonomy(name, ancestor))
            converse = base.sentence_converse(name, ancestor)
            if converse:
                taxonomy.append(converse)

    parts: List[str] = []
    for part in BODY_PARTS:
        if part not in selected:
            continue
        parts.append(f"{base.np_word(part)} is a part of a body.")
        parts.append(f"a body has {base.np_word(part)}.")
    selected_parts = [part for part in BODY_PARTS if part in selected]
    for i, part in enumerate(selected_parts):
        for other in selected_parts[i + 1:]:
            parts.append(f"{base.np_word(part)} is not {base.np_word(other)}.")
    if "door" in selected and "house" in selected:
        parts.extend(["a door is a part of a house.", "a house has a door."])
    if "window" in selected and "house" in selected:
        parts.extend(["a window is a part of a house.", "a house has a window."])
    if "forest" in selected and "tree" in selected:
        parts.append("a forest has trees.")
    if "field" in selected and "grass" in selected:
        parts.append("a field has grass.")
    if "sea" in selected and "water" in selected:
        parts.append("the sea has water.")
    if "river" in selected and "water" in selected:
        parts.append("a river has water.")
    if "cloud" in selected and "water" in selected:
        parts.append("a cloud has water.")

    disjoint: List[str] = []
    for parent, parent_node in base.NODES.items():
        children = [
            name for name, node in base.NODES.items()
            if node.parent == parent and name in selected
        ]
        for i, x in enumerate(children):
            for y in children[i + 1:]:
                if frozenset((x, y)) in base.DISJOINT_SKIP:
                    continue
                disjoint.extend(base.sentence_inequality(x, y))
                disjoint.extend(base.sentence_inequality(y, x))

    abilities: List[str] = []
    for name in ["dog", "cat", "horse", "cow"]:
        if name in selected:
            for verb in LAND_BASIC + ["walk", "run", "jump"]:
                abilities.append(f"{base.np_word(name)} can {verb}.")
    for name in ["chicken", "eagle"]:
        if name in selected:
            for verb in LAND_BASIC + ["walk", "fly", "jump"]:
                abilities.append(f"{base.np_word(name)} can {verb}.")
    if "duck" in selected:
        for verb in LAND_BASIC + ["walk", "fly", "jump", "swim"]:
            abilities.append(f"a duck can {verb}.")
    for name in ["shark", "salmon"]:
        if name in selected:
            for verb in BASIC_ANIMAL + ["swim"]:
                abilities.append(f"{base.np_word(name)} can {verb}.")
    if "snake" in selected:
        for verb in BASIC_ANIMAL + ["swim"]:
            abilities.append(f"a snake can {verb}.")
    if "turtle" in selected:
        for verb in LAND_BASIC + ["walk", "swim"]:
            abilities.append(f"a turtle can {verb}.")
    for name in HUMAN_ADVANCED:
        if name in selected:
            for verb in LAND_BASIC + ADVANCED_VERBS:
                abilities.append(f"{base.np_word(name)} can {verb}.")
    for name in HUMAN_YOUNG:
        if name in selected:
            for verb in LAND_BASIC + YOUNG_VERBS:
                abilities.append(f"{base.np_word(name)} can {verb}.")
    for name in ["tree", "grass", "flower"]:
        if name in selected:
            for verb in ["grow", "live", "die"]:
                abilities.append(f"{base.np_word(name)} can {verb}.")

    relations: List[str] = []
    see_subjects = [name for name in ["dog", "cat", "human"] if name in selected]
    see_objects = [
        name for name in [
            "dog", "cat", "human", "tree", "grass", "flower", "rock",
            "water", "fire", "sun", "moon", "star", "earth", "house",
            "table", "book", "pen", "cup", "knife", "bread", "milk", "apple",
        ] if name in selected
    ]
    for subject in see_subjects:
        for obj in see_objects:
            relations.append(f"{base.np_word(subject)} can see {base.np_word(obj)}.")
            relations.append(
                f"if a thing is {base.np_word(subject)} then it can see {base.np_word(obj)}."
            )
    for subject in see_subjects:
        for obj in [name for name in ["dog", "cat", "human", "tree", "rock", "water"] if name in selected]:
            relations.append(f"{base.np_word(subject)} can touch {base.np_word(obj)}.")
    for subject in [name for name in LAND_SUBJECTS if name in selected]:
        relations.append(f"{base.np_word(subject)} can drink water.")

    eat = {
        "dog": ["meat", "bread"],
        "cat": ["meat", "milk"],
        "horse": ["grass"],
        "cow": ["grass"],
        "chicken": ["meat", "bread", "grass"],
        "duck": ["meat", "bread", "grass"],
        "eagle": ["meat"],
        "shark": ["meat"],
        "salmon": ["meat"],
        "snake": ["meat"],
        "human": ["meat", "bread", "apple"],
        "man": ["meat", "bread", "apple"],
        "woman": ["meat", "bread", "apple"],
        "child": ["meat", "bread", "apple"],
        "boy": ["meat", "bread", "apple"],
        "girl": ["meat", "bread", "apple"],
    }
    for subject, foods in eat.items():
        if subject not in selected:
            continue
        for food in foods:
            if food in selected or food == "meat":
                relations.append(f"{base.np_word(subject)} can eat {base.np_word(food)}.")
    relations.extend([
        "a cat can drink milk.",
        "a dog can drink milk.",
        "a human can drink milk.",
        "a baby can drink milk.",
    ])

    ordered: List[str] = []
    seen = set()

    def add(sentence: str) -> None:
        sentence = sentence.strip()
        if not sentence:
            return
        if not sentence.endswith("."):
            sentence += "."
        if sentence in seen:
            return
        seen.add(sentence)
        ordered.append(sentence)

    for group in (definitions, taxonomy, parts, disjoint, abilities, relations):
        for sentence in group:
            add(sentence)

    text = " ".join(ordered)
    allowed = set("abcdefghijklmnopqrstuvwxyz .,")
    bad = sorted(set(text) - allowed)
    if bad:
        raise SystemExit(f"bad characters: {bad!r}")

    OUT_PATH.write_text(text, encoding="ascii")
    sidecar = OUT_PATH.with_suffix(".ontology.json")
    payload = {
        "root": "thing",
        "nodes": {
            name: {
                "parent": base.NODES[name].parent,
                "plural": base.NODES[name].plural,
                "mass": base.NODES[name].mass,
                "unique": base.NODES[name].unique,
            }
            for name in selected
        },
        "disjoint_skip": [
            sorted(pair) for pair in base.DISJOINT_SKIP
            if all(part in selected for part in pair)
        ],
    }
    sidecar.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {OUT_PATH}")
    print(f"wrote {sidecar}")
    print(f"bytes {len(text):,}")
    print(f"nodes {len(selected):,}")
    print(f"sentences {len(ordered):,}")
    print(f"sample: {text[:400]}")


if __name__ == "__main__":
    main()
