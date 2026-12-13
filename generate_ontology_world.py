#!/usr/bin/env python3
"""
generate_ontology_world.py

Build a strict hierarchical ontology, close it as a graph, then render a
large, coherent, true text world from it.

The output is `ontology_world.txt` and can be used directly with:

    python3 worldllm.py train --data ontology_world.txt ...

Everything is deterministic.  The text uses only lowercase letters,
spaces, commas and periods.
"""

from __future__ import annotations

import json
import math
import random
import re
from html import escape
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

OUT_PATH = Path(__file__).resolve().parent / "ontology_world.txt"
TARGET_BYTES = 1_000_000

# ---------------------------------------------------------------------------
# 1. strict hierarchical ontology
# ---------------------------------------------------------------------------

THE = {"sun", "moon", "earth"}
MASS = {
    "water", "air", "fire", "rain", "snow", "ice", "wind",
    "food", "bread", "milk", "meat", "grass", "blood", "hair", "skin", "paper",
}
PLURALS = {
    "mouse": "mice",
    "tooth": "teeth",
    "foot": "feet",
    "child": "children",
    "man": "men",
    "woman": "women",
    "person": "people",
    "baby": "babies",
    "fish": "fish",
    "sheep": "sheep",
    "salmon": "salmon",
    "wolf": "wolves",
    "knife": "knives",
    "leaf": "leaves",
    "body": "bodies",
    "reply": "replies",
}
# pairs that overlap in the real world and must not be called disjoint
DISJOINT_SKIP = {
    frozenset(("baby", "boy")),
    frozenset(("baby", "girl")),
}


@dataclass
class Node:
    name: str
    parent: Optional[str] = None
    plural: Optional[str] = None
    mass: bool = False
    unique: bool = False
    definition: Optional[str] = None
    parts: List[str] = field(default_factory=list)
    abilities: List[str] = field(default_factory=list)
    diet: List[str] = field(default_factory=list)


NODES: Dict[str, Node] = {}

DISPLAY = {
    "natural_object": "natural object",
    "made_object": "made object",
    "body_part": "body part",
    "water_body": "water body",
    "land_area": "land area",
}
DISPLAY_PLURALS = {
    "water_body": "water bodies",
}


def display(word: str) -> str:
    return DISPLAY.get(word, word)



def add(
    name: str,
    parent: Optional[str] = None,
    *,
    plural: Optional[str] = None,
    mass: bool = False,
    unique: bool = False,
    definition: Optional[str] = None,
    parts: Optional[Sequence[str]] = None,
    abilities: Optional[Sequence[str]] = None,
    diet: Optional[Sequence[str]] = None,
) -> None:
    NODES[name] = Node(
        name=name,
        parent=parent,
        plural=plural,
        mass=mass,
        unique=unique,
        definition=definition,
        parts=list(parts or []),
        abilities=list(abilities or []),
        diet=list(diet or []),
    )


# root and top branches ------------------------------------------------------
add("thing")

add("organism", "thing", definition="an organism is a thing that lives.")
add("animal", "organism", definition="an animal is a thing that can move and eat.")
add("mammal", "animal", definition="a mammal is an animal with hair and milk.")
add("bird", "animal", definition="a bird is an animal that can fly.")
add("fish", "animal", definition="a fish is an animal that lives in water.")
add("reptile", "animal", definition="a reptile is an animal with skin and no hair.")
add("insect", "animal", definition="an insect is a small animal with a hard body.")
add("amphibian", "animal", definition="an amphibian is an animal that lives in water and on the ground.")
add("arachnid", "animal", definition="an arachnid is an animal that is not an insect.")
add("plant", "organism", definition="a plant is a thing that grows in the ground.")

# plants ---------------------------------------------------------------------
add("tree", "plant", definition="a tree is a plant with a hard body.")
add("oak", "tree", definition="an oak is a tree.")
add("flower", "plant", definition="a flower is a plant.")
add("rose", "flower", definition="a rose is a flower.")
add("grass", "plant", mass=True, definition="grass is a plant that many animals eat.")

# mammals --------------------------------------------------------------------
for name in ["dog", "cat", "horse", "cow", "sheep", "pig", "goat",
             "rabbit", "mouse", "rat", "whale", "dolphin", "bat"]:
    add(name, "mammal")

add("human", "mammal", definition="a human is a mammal that can speak and think.")
add("adult", "human", definition="an adult is a human that is not a child.")
add("man", "adult", definition="a man is a male adult.")
add("woman", "adult", definition="a woman is a female adult.")
add("child", "human", definition="a child is a young human.")
add("boy", "child", definition="a boy is a male child.")
add("girl", "child", definition="a girl is a female child.")
add("baby", "child", definition="a baby is a very young child.")

# birds, fish, reptiles, insects, amphibians, arachnids ----------------------
for name in ["chicken", "duck", "eagle"]:
    add(name, "bird")
for name in ["shark", "salmon"]:
    add(name, "fish")
for name in ["snake", "lizard", "turtle"]:
    add(name, "reptile")
for name in ["ant", "bee"]:
    add(name, "insect")
add("frog", "amphibian")
add("spider", "arachnid")

# objects --------------------------------------------------------------------
add("object", "thing")
add("natural_object", "object")
for name in ["rock", "star", "cloud", "body"]:
    add(name, "natural_object")
for name in ["water", "air", "fire"]:
    add(name, "natural_object", mass=True)
add("moon", "natural_object", unique=True)
add("earth", "natural_object", unique=True)
add("sun", "star", unique=True)
for name in ["rain", "snow", "ice"]:
    add(name, "water", mass=True)
add("wind", "air", mass=True)

add("made_object", "object")
for name in ["house", "door", "window", "table", "chair", "bed", "cup",
             "plate", "knife", "spoon", "fork", "book", "paper", "pen"]:
    add(name, "made_object")
add("paper", "made_object", mass=True)

add("body_part", "object")
for name in ["head", "hand", "foot", "eye", "ear", "nose", "mouth",
             "tooth", "heart"]:
    add(name, "body_part")
for name in ["skin", "hair", "blood"]:
    add(name, "body_part", mass=True)

add("food", "object", mass=True)
add("fruit", "food")
add("apple", "fruit")
for name in ["bread", "milk", "meat"]:
    add(name, "food", mass=True)

# places ---------------------------------------------------------------------
add("place", "thing")
add("landform", "place")
for name in ["mountain", "hill", "valley"]:
    add(name, "landform")
add("water_body", "place")
for name in ["sea", "ocean", "river", "lake"]:
    add(name, "water_body")
add("land_area", "place")
for name in ["forest", "field"]:
    add(name, "land_area")

# time -----------------------------------------------------------------------
add("time", "thing")
for name in ["day", "night", "morning", "evening", "year", "month",
             "week", "hour", "minute", "second"]:
    add(name, "time")

# abstract -------------------------------------------------------------------
add("abstract", "thing")
add("word", "abstract")
add("name", "word")
add("sentence", "abstract")
for name in ["definition", "question", "reply"]:
    add(name, "sentence")
for name in ["number", "fact", "idea"]:
    add(name, "abstract")

# specific node definitions --------------------------------------------------
NODE_DEFS = {
    "sun": "the sun is the star of the earth.",
    "moon": "the moon is the bright thing in the night sky.",
    "earth": "the earth is the place where people live.",
    "star": "a star is a hot thing in the sky.",
    "cloud": "a cloud is water in the sky.",
    "rain": "rain is water that falls from a cloud.",
    "snow": "snow is cold water from a cloud.",
    "ice": "ice is hard cold water.",
    "wind": "wind is air that moves.",
    "fire": "fire is hot and gives light.",
    "rock": "a rock is a hard thing from the earth.",
    "body": "a body is the whole of a person or animal.",
    "house": "a house is a thing for people to live in.",
    "door": "a door is a part of a house for going in and out.",
    "window": "a window is a part of a house for seeing through.",
    "table": "a table is a thing for putting things on.",
    "chair": "a chair is a thing for sitting on.",
    "bed": "a bed is a thing for sleeping in.",
    "cup": "a cup is a thing for drinking.",
    "plate": "a plate is a thing for food.",
    "knife": "a knife is a thing that cuts.",
    "spoon": "a spoon is a thing for eating.",
    "fork": "a fork is a thing for eating.",
    "book": "a book is a thing for reading.",
    "paper": "paper is a thing for writing.",
    "pen": "a pen is a thing for writing.",
    "head": "a head is a part of a body.",
    "hand": "a hand is a part of a body.",
    "foot": "a foot is a part of a body for standing.",
    "eye": "an eye is a part of a body for seeing.",
    "ear": "an ear is a part of a body for hearing.",
    "nose": "a nose is a part of a body for smelling.",
    "mouth": "a mouth is a part of a body for eating and speaking.",
    "tooth": "a tooth is a hard part of a mouth for chewing.",
    "heart": "a heart is a part of a body that moves blood.",
    "skin": "the skin is the part of a body outside.",
    "hair": "hair is what grows on the skin of an animal.",
    "blood": "blood is a liquid in a body.",
    "mountain": "a mountain is a high place on the earth.",
    "hill": "a hill is a small mountain.",
    "valley": "a valley is a low place with hills around it.",
    "forest": "a forest is a place with many trees.",
    "field": "a field is a place with grass.",
    "sea": "a sea is a big place with water.",
    "ocean": "an ocean is a very big sea.",
    "river": "a river is water that moves to the sea.",
    "lake": "a lake is a place with water.",
    "day": "a day is a time with light.",
    "night": "a night is a time with dark.",
    "morning": "a morning is the first part of a day.",
    "evening": "an evening is the last part of a day.",
    "year": "a year is a time with months.",
    "month": "a month is a time with days.",
    "week": "a week is a time with days.",
    "hour": "an hour is a time with minutes.",
    "minute": "a minute is a time with seconds.",
    "second": "a second is a small time.",
    "word": "a word is a thing one can speak or write.",
    "sentence": "a sentence is a group of words.",
    "name": "a name is a word for a thing.",
    "definition": "a definition is a sentence that means a word.",
    "question": "a question is a sentence that wants a reply.",
    "reply": "a reply is a sentence after a question.",
    "number": "a number is a word for how many.",
    "fact": "a fact is a true thing.",
    "idea": "an idea is a thing in the mind.",
}

# ---------------------------------------------------------------------------
# 2. graph closure
# ---------------------------------------------------------------------------


def plural(word: str) -> str:
    node = NODES.get(word)
    if node and node.plural:
        return node.plural
    if word in PLURALS:
        return PLURALS[word]
    if word in DISPLAY_PLURALS:
        return DISPLAY_PLURALS[word]
    base = display(word)
    if base.endswith(("s", "x", "z", "ch", "sh")):
        return base + "es"
    return base + "s"


def article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def np_word(word: str, plural_form: bool = False, definite: bool = False) -> str:
    node = NODES.get(word)
    base = display(word)
    if definite or (node and node.unique) or word in THE:
        return "the " + base
    if (node and node.mass) or word in MASS:
        return base
    if plural_form:
        return plural(word)
    return article(base) + " " + base


def ancestors(word: str) -> List[str]:
    out: List[str] = []
    seen = set()
    cur = NODES[word].parent
    while cur is not None and cur not in seen:
        out.append(cur)
        seen.add(cur)
        cur = NODES[cur].parent
    return out


def is_ancestor(a: str, b: str) -> bool:
    return a in ancestors(b)


def sentence_taxonomy(x: str, y: str) -> List[str]:
    xs = np_word(x)
    ys = np_word(y)
    xp = np_word(x, True)
    yp = np_word(y, True)
    xnode = NODES[x]
    out = [f"{xs} is {ys}."]
    if not xnode.mass and not xnode.unique:
        out.append(f"every {display(x)} is {ys}.")
        out.append(f"{xp} are {yp}.")
        out.append(f"all {xp} are {yp}.")
    out.append(f"if a thing is {xs} then it is {ys}.")
    out.append(f"{xs} is a kind of {display(y)}.")
    return out


def sentence_converse(x: str, y: str) -> Optional[str]:
    xnode = NODES[x]
    if xnode.mass and not NODES[y].mass:
        return f"not all {plural(y)} are {display(x)}."
    if NODES[y].mass:
        return f"not all {display(y)} is {np_word(x)}."
    return f"not every {display(y)} is {np_word(x)}."


def sentence_inequality(x: str, y: str) -> List[str]:
    xs = np_word(x)
    ys = np_word(y)
    xp = np_word(x, True)
    yp = np_word(y, True)
    xnode = NODES[x]
    ynode = NODES[y]
    out = [f"{xs} is not {ys}.", f"{xs} and {ys} are different."]
    if not xnode.mass and not ynode.mass and not xnode.unique and not ynode.unique:
        out.append(f"{xp} are not {yp}.")
        out.append(f"no {display(x)} is {ys}.")
        out.append(f"if a thing is {xs} then it is not {ys}.")
    elif not xnode.mass and not xnode.unique:
        out.append(f"{xp} are not {ys}.")
    return out


# ---------------------------------------------------------------------------
# 3. definitions of actions, small words, adjectives
# ---------------------------------------------------------------------------

VERB_DEFS = {
    "breathe": "to breathe means to take air into the body and let it out.",
    "eat": "to eat means to put food in the mouth and chew and swallow it.",
    "drink": "to drink means to take water into the mouth and swallow it.",
    "chew": "to chew means to break food with the teeth.",
    "digest": "to digest means to break food into small parts in the body.",
    "swallow": "to swallow means to move food from the mouth into the body.",
    "sleep": "to sleep means to rest with the eyes closed.",
    "dream": "to dream means to see things in the mind during sleep.",
    "see": "to see means to know with the eyes.",
    "hear": "to hear means to know with the ears.",
    "smell": "to smell means to know with the nose.",
    "touch": "to touch means to know with the skin.",
    "taste": "to taste means to know with the mouth.",
    "move": "to move means to go to another place.",
    "grow": "to grow means to make the body big.",
    "live": "to live means to be alive.",
    "die": "to die means to stop being alive.",
    "walk": "to walk means to move on the feet and not fast.",
    "run": "to run means to move on the feet fast.",
    "jump": "to jump means to move up from the ground.",
    "swim": "to swim means to move in water.",
    "fly": "to fly means to move in the air.",
    "speak": "to speak means to make words with the mouth.",
    "write": "to write means to make words with a pen on paper.",
    "read": "to read means to see words and know them.",
    "think": "to think means to make ideas in the mind.",
    "know": "to know means to have true ideas in the mind.",
    "learn": "to learn means to make new ideas in the mind.",
    "remember": "to remember means to know something from before.",
    "forget": "to forget means to lose something from the mind.",
    "want": "to want means to feel a need for something.",
    "need": "to need means to must have something.",
    "like": "to like means to think something is good.",
    "love": "to love means to like something very much.",
    "hate": "to hate means to think something is bad.",
    "fear": "to fear means to think something can hurt.",
    "help": "to help means to do a good thing for someone.",
    "hurt": "to hurt means to make pain.",
    "heal": "to heal means to make pain go away.",
    "make": "to make means to cause something to be.",
    "give": "to give means to make something go to someone.",
    "take": "to take means to make something go to the person who takes.",
    "put": "to put means to make something be in a place.",
    "hold": "to hold means to have something in the hand.",
    "drop": "to drop means to make something fall.",
    "open": "to open means to make something not closed.",
    "close": "to close means to make something not open.",
    "push": "to push means to make something move away.",
    "pull": "to pull means to make something move near.",
    "carry": "to carry means to hold something and move.",
    "throw": "to throw means to make something move through the air with the hand.",
    "catch": "to catch means to take something that moves.",
    "hit": "to hit means to touch something with force.",
    "cut": "to cut means to break something with a knife.",
    "cook": "to cook means to make food hot.",
    "wash": "to wash means to make something clean with water.",
    "build": "to build means to make a house or a thing.",
    "break": "to break means to make something not whole.",
    "fix": "to fix means to make something whole again.",
    "find": "to find means to see something again.",
    "lose": "to lose means to not know where something is.",
    "buy": "to buy means to give money for something.",
    "sell": "to sell means to give something for money.",
    "pay": "to pay means to give money.",
    "work": "to work means to do something useful.",
    "play": "to play means to do something for fun.",
    "rest": "to rest means to stop work and be quiet.",
    "wait": "to wait means to stay until a thing is.",
    "start": "to start means to make something be first.",
    "stop": "to stop means to make something be last.",
    "go": "to go means to move from here.",
    "come": "to come means to move near.",
    "stay": "to stay means to not move.",
    "sit": "to sit means to rest on the body.",
    "stand": "to stand means to be up on the feet.",
    "turn": "to turn means to move around.",
    "follow": "to follow means to go after.",
    "lead": "to lead means to go before.",
    "send": "to send means to make something go.",
    "receive": "to receive means to take something that comes.",
    "ask": "to ask means to speak a question.",
    "answer": "to answer means to speak a reply.",
    "tell": "to tell means to speak to someone.",
    "show": "to show means to make someone see something.",
    "hide": "to hide means to make something not seen.",
    "cause": "to cause means to make something be.",
    "exist": "to exist means to be a thing.",
    "fall": "to fall means to move down.",
}

FUNC_DEFS = {
    "a": "a is a word before one thing.",
    "an": "an is a word like a.",
    "the": "the is a word before a thing.",
    "to": "to is a word before an action.",
    "of": "of is a word for a part or a group.",
    "for": "for is a word for a use or a reason.",
    "from": "from is a word for a start.",
    "into": "into is a word for moving inside.",
    "on": "on means over and near.",
    "in": "in means inside.",
    "out": "out means not in.",
    "under": "under means below.",
    "over": "over means above.",
    "with": "with means not without.",
    "without": "without means not with.",
    "and": "and means both.",
    "or": "or means one or the other.",
    "not": "not means the opposite of yes.",
    "is": "is means to be.",
    "are": "are means to be for more than one.",
    "be": "be means to be a thing.",
    "can": "can means may do.",
    "cannot": "cannot means is not able to.",
    "must": "must means has to.",
    "may": "may means can do.",
    "do": "do means to make happen.",
    "have": "have means to hold.",
    "has": "has means to hold for one thing.",
    "it": "it is a word for a thing.",
    "its": "its is a word for what a thing has.",
    "they": "they is a word for more than one thing.",
    "them": "them is a word for more than one thing.",
    "their": "their is a word for what more than one thing has.",
    "this": "this is a word for a near thing.",
    "that": "that is a word for a far thing.",
    "one": "one is a number.",
    "two": "two is a number.",
    "three": "three is a number.",
    "many": "many means more than a few.",
    "few": "few means not many.",
    "more": "more means a big number.",
    "less": "less means a small number.",
    "same": "same means not different.",
    "different": "different means not the same.",
    "every": "every means all.",
    "all": "all means every one.",
    "some": "some means not all and not no.",
    "no": "no means not one.",
    "yes": "yes means true.",
    "because": "because means for the reason that.",
    "so": "so means for that reason.",
    "if": "if means when one thing is true then another thing is true.",
    "then": "then means after that.",
    "means": "means is a word for a definition.",
    "word": "a word is a thing one can speak or write.",
    "sentence": "a sentence is a group of words.",
    "name": "a name is a word for a thing.",
    "thing": "a thing is all that is.",
    "part": "a part is not a whole and is in a whole.",
    "whole": "a whole is a thing with all its parts.",
    "kind": "a kind is a group of the same thing.",
    "group": "a group is a number of things together.",
    "number": "a number is a word for how many.",
    "order": "order is a way things are one after another.",
    "first": "first is before every other thing.",
    "last": "last is after every other thing.",
    "before": "before means first in time.",
    "after": "after means last in time.",
    "now": "now is this time.",
    "here": "here is this place.",
    "there": "there is that place.",
    "up": "up means over.",
    "down": "down means under.",
    "left": "left is the opposite of right.",
    "right": "right is the opposite of left.",
    "front": "front is the part before.",
    "back": "back is the part after.",
    "near": "near is not far.",
    "far": "far is not near.",
    "opposite": "opposite means not the same and not near.",
    "someone": "someone is a person.",
    "something": "something is a thing.",
    "very": "very means much.",
    "much": "much means more than a few.",
    "only": "only means no more than.",
    "also": "also means and more.",
    "again": "again means one more time.",
    "still": "still means until now.",
    "just": "just means only now.",
    "each": "each means every one.",
    "both": "both means the two.",
    "other": "other means not this one.",
    "another": "another means one more.",
    "own": "own means a thing has it.",
    "who": "who is a word for a person.",
    "what": "what is a word for a thing.",
    "where": "where is a word for a place.",
    "when": "when is a word for a time.",
    "why": "why is a word for a reason.",
    "how": "how is a word for a way.",
    "than": "than is a word for more or less.",
    "until": "until means up to a time.",
    "during": "during means in a time.",
    "through": "through means in and then out.",
    "around": "around means on every side.",
    "inside": "inside means in.",
    "outside": "outside means not in.",
    "above": "above means over.",
    "below": "below means under.",
    "place": "a place is a where.",
    "way": "a way is how a thing is.",
    "reason": "a reason is why something is.",
    "fact": "a fact is a true thing.",
    "idea": "an idea is a thing in the mind.",
    "question": "a question is a sentence that wants a reply.",
    "reply": "a reply is a sentence after a question.",
    "pain": "pain is a bad thing in the body.",
    "danger": "danger is a thing that can hurt.",
    "force": "force is a push or a pull.",
    "money": "money is a thing one gives for a thing.",
    "pen": "a pen is a thing for writing.",
    "paper": "paper is a thing for writing.",
    "knife": "a knife is a thing that cuts.",
    "house": "a house is a thing for people to live in.",
    "useful": "useful means good for work.",
    "fun": "fun is a good thing from play.",
    "closed": "closed means not open.",
    "young": "young means not old.",
    "old": "old means not young.",
    "able": "able means can.",
    "away": "away means not here.",
    "being": "being means to be.",
    "definition": "a definition is a sentence that means a word.",
    "feel": "to feel means to know with the body.",
    "happen": "to happen means to be.",
    "let": "to let means to not stop.",
    "moving": "moving means not at rest.",
    "others": "others means other things.",
    "seen": "seen means known with the eyes.",
    "known": "known means true in the mind.",
    "mind": "the mind is the part of a person that thinks.",
    "liquid": "a liquid is a thing that moves like water.",
    "side": "a side is a part of a place.",
    "together": "together means in one place.",
    "use": "a use is a good thing a thing can do.",
    "at": "at is a word for a place.",
    "later": "later means after now.",
    "earlier": "earlier means before now.",
    "land": "land is the part of the earth that is not water.",
    "area": "an area is a part of a place.",
    "action": "an action is a thing one does.",
    "made": "made means a thing that people make.",
    "natural": "natural means not made by people.",
    "bright": "bright means full of light.",
    "by": "by is a word for a person who does a thing.",
}

# relational and extra vocabulary that is not part of the strict tree
EXTRA_DEFS = {
    "person": "a person is a human.",
    "people": "people is more than one person.",
    "father": "a father is a man with a child.",
    "mother": "a mother is a woman with a child.",
    "parent": "a parent is a father or a mother.",
    "son": "a son is a male child of a parent.",
    "daughter": "a daughter is a female child of a parent.",
    "brother": "a brother is a male child of the same parents.",
    "sister": "a sister is a female child of the same parents.",
    "sibling": "a sibling is a brother or a sister.",
    "friend": "a friend is a person one likes.",
    "family": "a family is a group of parents and children.",
    "sky": "the sky is the place above the earth.",
    "ground": "the ground is the part of the earth under the sky.",
    "set": "a set is a group.",
}

ADJECTIVE_OPPOSITES = [
    ("hot", "cold"), ("warm", "cool"), ("wet", "dry"),
    ("big", "small"), ("tall", "short"), ("long", "short"),
    ("fast", "slow"), ("old", "young"), ("new", "old"),
    ("good", "bad"), ("true", "false"), ("hard", "soft"),
    ("full", "empty"), ("alive", "dead"), ("loud", "quiet"),
    ("clean", "dirty"), ("strong", "weak"), ("light", "dark"),
    ("male", "female"), ("near", "far"), ("high", "low"),
]

def build_world():
    # ---------------------------------------------------------------------------
    # 4. build the graph closure and the world text
    # ---------------------------------------------------------------------------

    DEFS: List[str] = []
    TAX: List[str] = []
    PARTS: List[str] = []
    ABILITIES: List[str] = []
    RELATIONS: List[str] = []
    DISJOINT: List[str] = []

    # definitions from the tree
    for name, node in NODES.items():
        if node.parent is not None:
            DEFS.append(f"{np_word(name)} is a kind of {display(node.parent)}.")
        if node.definition:
            DEFS.append(node.definition)
    for name, definition in NODE_DEFS.items():
        DEFS.append(definition)
    for definition in VERB_DEFS.values():
        DEFS.append(definition)
    for definition in FUNC_DEFS.values():
        DEFS.append(definition)
    for definition in EXTRA_DEFS.values():
        DEFS.append(definition)
    for a, b in ADJECTIVE_OPPOSITES:
        DEFS.append(f"{a} is the opposite of {b}.")
        DEFS.append(f"{b} is the opposite of {a}.")

    # taxonomy and converse
    for x in NODES:
        for y in ancestors(x):
            TAX.extend(sentence_taxonomy(x, y))
            conv = sentence_converse(x, y)
            if conv:
                TAX.append(conv)

    # parts
    BODY_PARTS = ["head", "hand", "foot", "eye", "ear", "nose", "mouth",
                  "tooth", "heart", "skin", "hair", "blood"]
    for p in BODY_PARTS:
        PARTS.append(f"{np_word(p)} is a part of a body.")
        PARTS.append(f"a body has {np_word(p)}.")
    for i, p in enumerate(BODY_PARTS):
        for q in BODY_PARTS[i + 1:]:
            PARTS.append(f"{np_word(p)} is not {np_word(q)}.")
    PARTS.extend([
        "a door is a part of a house.",
        "a window is a part of a house.",
        "a house has a door.",
        "a house has a window.",
        "a forest has trees.",
        "a field has grass.",
        "the sea has water.",
        "the ocean has water.",
        "a river has water.",
        "a lake has water.",
        "a cloud has water.",
    ])

    # abilities
    BASIC_ANIMAL = [
        "breathe", "eat", "sleep", "see", "hear", "smell", "touch",
        "taste", "move", "grow", "live", "die",
    ]
    LAND_BASIC = BASIC_ANIMAL + ["drink"]
    LAND_MAMMALS = ["dog", "cat", "horse", "cow", "sheep", "pig", "goat",
                    "rabbit", "mouse", "rat"]
    WATER_MAMMALS = ["whale", "dolphin"]
    FLYING = ["bat", "chicken", "duck", "eagle", "bee"]
    LAND_ANIMALS = LAND_MAMMALS + ["chicken", "duck", "eagle", "snake", "lizard",
                                   "turtle", "frog", "ant", "bee", "spider"]
    WATER_ANIMALS = ["fish", "shark", "salmon", "whale", "dolphin", "turtle",
                     "frog", "duck"]
    HUMAN_ROLES = ["human", "adult", "man", "woman", "child", "boy", "girl", "baby"]

    for name in LAND_MAMMALS:
        for v in LAND_BASIC + ["walk", "run", "jump"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in WATER_MAMMALS:
        for v in BASIC_ANIMAL + ["swim"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["chicken", "eagle"]:
        for v in LAND_BASIC + ["walk", "fly", "jump"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["duck"]:
        for v in LAND_BASIC + ["walk", "fly", "jump", "swim"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["fish", "shark", "salmon"]:
        for v in BASIC_ANIMAL + ["swim"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["lizard", "turtle"]:
        for v in LAND_BASIC + ["walk", "swim"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["snake"]:
        for v in LAND_BASIC + ["swim"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["ant"]:
        for v in BASIC_ANIMAL + ["walk"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["bee"]:
        for v in BASIC_ANIMAL + ["walk", "fly"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["frog"]:
        for v in LAND_BASIC + ["walk", "jump", "swim"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["spider"]:
        for v in BASIC_ANIMAL + ["walk"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["bat"]:
        for v in BASIC_ANIMAL + ["fly"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")

    ADVANCED_HUMANS = ["human", "adult", "man", "woman"]
    YOUNG_HUMANS = ["child", "boy", "girl"]
    for name in ADVANCED_HUMANS:
        for v in LAND_BASIC + [
            "walk", "run", "jump", "swim", "speak", "write", "read", "think",
            "know", "learn", "remember", "forget", "want", "need", "like",
            "love", "hate", "help", "make", "give", "take", "put", "hold",
            "drop", "open", "close", "carry", "throw", "catch", "cut", "cook",
            "wash", "build", "break", "fix", "find", "lose", "buy", "sell",
            "pay", "work", "play", "rest", "wait", "start", "stop", "go",
            "come", "stay", "sit", "stand", "turn", "follow", "lead", "send",
            "receive", "ask", "answer", "tell", "show", "hide",
        ]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in YOUNG_HUMANS:
        for v in LAND_BASIC + [
            "walk", "run", "jump", "swim", "speak", "write", "read", "think",
            "know", "learn", "remember", "forget", "want", "need", "like",
            "love", "hate", "help", "play", "rest", "wait", "start", "stop",
            "go", "come", "stay", "sit", "stand", "turn", "follow", "lead",
            "ask", "answer", "tell", "show", "hide",
        ]:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["baby"]:
        for v in LAND_BASIC:
            ABILITIES.append(f"{np_word(name)} can {v}.")
    for name in ["plant", "tree", "oak", "flower", "rose", "grass"]:
        for v in ["grow", "live", "die"]:
            ABILITIES.append(f"{np_word(name)} can {v}.")

    # safe visible / touchable object lists
    VISIBLE_PARTS = ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth"]
    LAND_OBJECTS_SEE = (
        LAND_ANIMALS + HUMAN_ROLES + ["dog", "cat", "horse", "whale", "dolphin"]
        + ["tree", "oak", "flower", "rose", "grass"]
        + ["rock", "water", "fire", "sun", "moon", "star", "earth", "cloud",
           "rain", "snow", "ice", "body", "house", "door", "window", "table",
           "chair", "bed", "cup", "plate", "knife", "spoon", "fork", "book",
           "paper", "pen", "apple", "bread", "milk", "meat"]
        + VISIBLE_PARTS
    )
    WATER_OBJECTS_SEE = (
        WATER_ANIMALS + HUMAN_ROLES
        + ["water", "sea", "ocean", "river", "lake", "rock", "sun", "moon",
           "star", "cloud", "rain", "ice"]
    )
    LAND_OBJECTS_HEAR = (
        LAND_ANIMALS + HUMAN_ROLES
        + ["water", "fire", "rain", "sea", "ocean", "river", "lake", "wind"]
    )
    WATER_OBJECTS_HEAR = WATER_ANIMALS + HUMAN_ROLES + ["water", "sea", "ocean", "river", "lake", "rain"]
    SMELL_SUBJECTS = HUMAN_ROLES + LAND_MAMMALS + ["bat"]
    SMELL_OBJECTS = SMELL_SUBJECTS + ["tree", "flower", "rose", "grass", "apple", "bread", "milk", "meat", "fire"]
    LAND_OBJECTS_TOUCH = (
        LAND_ANIMALS + HUMAN_ROLES
        + ["tree", "oak", "flower", "rose", "grass", "rock", "water", "earth",
           "mountain", "hill", "valley", "forest", "field", "sea", "ocean",
           "river", "lake", "snow", "ice", "body", "house", "door", "window",
           "table", "chair", "bed", "cup", "plate", "knife", "spoon", "fork",
           "book", "paper", "pen", "apple", "bread", "milk", "meat"]
        + VISIBLE_PARTS
    )
    WATER_OBJECTS_TOUCH = (
        WATER_ANIMALS + HUMAN_ROLES
        + ["water", "sea", "ocean", "river", "lake", "rock", "ice", "body",
           "head", "hand", "foot"]
    )


    def relation_facts(subjects: Sequence[str], objects: Sequence[str], verb: str) -> List[str]:
        out = []
        for s in subjects:
            for o in objects:
                out.append(f"{np_word(s)} can {verb} {np_word(o)}.")
                out.append(f"if a thing is {np_word(s)} then it can {verb} {np_word(o)}.")
        return out


    RELATIONS.extend(relation_facts(LAND_ANIMALS + HUMAN_ROLES, LAND_OBJECTS_SEE, "see"))
    RELATIONS.extend(relation_facts(WATER_ANIMALS + HUMAN_ROLES, WATER_OBJECTS_SEE, "see"))
    RELATIONS.extend(relation_facts(LAND_ANIMALS + HUMAN_ROLES, LAND_OBJECTS_HEAR, "hear"))
    RELATIONS.extend(relation_facts(WATER_ANIMALS + HUMAN_ROLES, WATER_OBJECTS_HEAR, "hear"))
    RELATIONS.extend(relation_facts(SMELL_SUBJECTS, SMELL_OBJECTS, "smell"))
    RELATIONS.extend(relation_facts(LAND_ANIMALS + HUMAN_ROLES, LAND_OBJECTS_TOUCH, "touch"))
    RELATIONS.extend(relation_facts(WATER_ANIMALS + HUMAN_ROLES, WATER_OBJECTS_TOUCH, "touch"))

    # drinking and eating
    for s in LAND_ANIMALS + HUMAN_ROLES:
        RELATIONS.append(f"{np_word(s)} can drink water.")
    for s in HUMAN_ROLES + LAND_ANIMALS:
        RELATIONS.append(f"{np_word(s)} can eat food.")

    EAT = {
        "dog": ["meat", "bread"], "cat": ["meat"], "horse": ["grass"],
        "cow": ["grass"], "sheep": ["grass"], "pig": ["meat", "bread", "apple"],
        "goat": ["grass"], "rabbit": ["grass"], "mouse": ["bread", "apple"],
        "rat": ["bread", "apple"], "whale": ["meat"], "dolphin": ["meat"],
        "bat": ["meat", "apple"], "chicken": ["meat", "bread", "grass"],
        "duck": ["meat", "bread", "grass"], "eagle": ["meat"], "shark": ["meat"],
        "salmon": ["meat"], "snake": ["meat"], "lizard": ["meat"],
        "frog": ["meat"], "ant": ["bread", "apple"], "spider": ["meat"],
        "human": ["meat", "bread", "apple"], "adult": ["meat", "bread", "apple"],
        "man": ["meat", "bread", "apple"], "woman": ["meat", "bread", "apple"],
        "child": ["meat", "bread", "apple"], "boy": ["meat", "bread", "apple"],
        "girl": ["meat", "bread", "apple"],
    }
    for s, foods in EAT.items():
        for o in foods:
            RELATIONS.append(f"{np_word(s)} can eat {np_word(o)}.")
    RELATIONS.append("a cat can drink milk.")
    RELATIONS.append("a dog can drink milk.")
    RELATIONS.append("a human can drink milk.")
    RELATIONS.append("a baby can drink milk.")

    # graph-theoretic disjointness closure: siblings are disjoint.
    # Cross-branch disjointness follows by inference from the hierarchy:
    # if a dog is a mammal and a fish is not a mammal, a dog is not a fish.
    for parent, parent_node in NODES.items():
        children = [name for name, node in NODES.items() if node.parent == parent]
        for i, x in enumerate(children):
            for y in children[i + 1:]:
                if frozenset((x, y)) in DISJOINT_SKIP:
                    continue
                DISJOINT.extend(sentence_inequality(x, y))
                DISJOINT.extend(sentence_inequality(y, x))

    # ---------------------------------------------------------------------------
    # graph exports: SVG, Graphviz DOT, Mermaid
    # ---------------------------------------------------------------------------

    BRANCH_STYLE = {
        "organism": ("#e8f5e9", "#2e7d32"),
        "object": ("#e3f2fd", "#1565c0"),
        "place": ("#fff3e0", "#ef6c00"),
        "time": ("#f3e5f5", "#6a1b9a"),
        "abstract": ("#eceff1", "#455a64"),
        "thing": ("#f5f5f5", "#212121"),
    }


    def build_children() -> Dict[str, List[str]]:
        children: Dict[str, List[str]] = {name: [] for name in NODES}
        for name, node in NODES.items():
            if node.parent is not None:
                children[node.parent].append(name)
        return children


    def branch_of(name: str) -> str:
        cur = name
        while NODES[cur].parent is not None:
            parent = NODES[cur].parent
            if parent == "thing":
                return cur
            cur = parent
        return "thing"


    def write_dot(path: Path) -> None:
        children = build_children()
        lines = [
            "digraph ontology {",
            "  rankdir=TB;",
            "  graph [fontname=\"Helvetica\", nodesep=0.35, ranksep=0.55, splines=polyline];",
            "  node [shape=box, style=\"rounded,filled\", fontname=\"Helvetica\", fontsize=11];",
            "  edge [arrowhead=none, color=\"#777777\"];",
        ]
        for name, node in NODES.items():
            fill, stroke = BRANCH_STYLE.get(branch_of(name), BRANCH_STYLE["thing"])
            label = escape(display(name), quote=True)
            lines.append(
                f'  "{name}" [label="{label}", fillcolor="{fill}", color="{stroke}"];'
            )
        for parent, kids in children.items():
            for kid in kids:
                lines.append(f'  "{parent}" -> "{kid}";')
        lines.append("}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


    def write_mermaid(path: Path) -> None:
        children = build_children()
        lines = ["graph TD"]
        for branch, (fill, stroke) in BRANCH_STYLE.items():
            lines.append(f"  classDef {branch} fill:{fill},stroke:{stroke},stroke-width:1px;")
        for name in NODES:
            lines.append(f'  n_{name}["{display(name)}"]')
        for parent, kids in children.items():
            for kid in kids:
                lines.append(f"  n_{parent} --> n_{kid}")
        for name in NODES:
            lines.append(f"  class n_{name} {branch_of(name)};")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


    def write_svg(path: Path) -> None:
        children = build_children()
        positions: Dict[str, Tuple[float, int]] = {}
        leaf_counter = [0]

        def assign(name: str, depth: int) -> float:
            kids = children[name]
            if not kids:
                x = float(leaf_counter[0])
                leaf_counter[0] += 1
            else:
                for kid in kids:
                    assign(kid, depth + 1)
                x = sum(positions[kid][0] for kid in kids) / float(len(kids))
            positions[name] = (x, depth)
            return x

        assign("thing", 0)
        leaves = max(1, leaf_counter[0])
        max_depth = max(depth for _, depth in positions.values())
        box_width = 160
        box_height = 42
        x_gap = 175
        y_gap = 105
        margin = 40
        title_height = 70
        legend_height = 34
        tree_top = margin + title_height + legend_height
        width = int(margin * 2 + (leaves - 1) * x_gap + box_width)
        height = int(tree_top + max_depth * y_gap + box_height + margin)

        def px(x: float) -> float:
            return margin + x * x_gap

        def py(depth: int) -> float:
            return tree_top + depth * y_gap

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="{margin}" y="34" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="24" font-weight="700" fill="#111111">Ontology graph</text>',
            f'<text x="{margin}" y="56" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="13" fill="#555555">{len(NODES)} nodes, strict hierarchy, root = thing</text>',
        ]
        # legend
        lx = margin
        ly = margin + title_height - 2
        for branch, (fill, stroke) in BRANCH_STYLE.items():
            parts.append(
                f'<rect x="{lx}" y="{ly}" width="12" height="12" rx="2" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{lx + 17}" y="{ly + 10}" font-family="Helvetica,Arial,sans-serif" '
                f'font-size="12" fill="#333333">{branch}</text>'
            )
            lx += 105
        # edges
        for parent, kids in children.items():
            parent_x, parent_y = positions[parent]
            x1 = px(parent_x) + box_width / 2
            y1 = py(parent_y) + box_height
            for kid in kids:
                child_x, child_y = positions[kid]
                x2 = px(child_x) + box_width / 2
                y2 = py(child_y)
                mid_y = (y1 + y2) / 2
                parts.append(
                    f'<path d="M {x1:.1f} {y1:.1f} C {x1:.1f} {mid_y:.1f}, '
                    f'{x2:.1f} {mid_y:.1f}, {x2:.1f} {y2:.1f}" '
                    f'fill="none" stroke="#8a8a8a" stroke-width="1.3"/>'
                )
        # nodes
        for name, (x, depth) in positions.items():
            fill, stroke = BRANCH_STYLE.get(branch_of(name), BRANCH_STYLE["thing"])
            left = px(x)
            top = py(depth)
            parent = NODES[name].parent or "root"
            parts.append("<g>")
            parts.append(f"<title>{escape(name)} (parent: {escape(parent)})</title>")
            parts.append(
                f'<rect x="{left:.1f}" y="{top:.1f}" width="{box_width}" height="{box_height}" '
                f'rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
            )
            parts.append(
                f'<text x="{left + box_width / 2:.1f}" y="{top + box_height / 2 + 4:.1f}" '
                f'text-anchor="middle" font-family="Helvetica,Arial,sans-serif" '
                f'font-size="12" fill="#111111">{escape(display(name))}</text>'
            )
            parts.append("</g>")
        parts.append("</svg>")
        path.write_text("\n".join(parts) + "\n", encoding="utf-8")


    def write_ontology_json(path: Path) -> None:
        payload = {
            "root": "thing",
            "nodes": {
                name: {
                    "parent": node.parent,
                    "plural": node.plural,
                    "mass": node.mass,
                    "unique": node.unique,
                }
                for name, node in NODES.items()
            },
            "disjoint_skip": [sorted(pair) for pair in DISJOINT_SKIP],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def write_graphs(base: Path) -> None:
        write_svg(base.with_suffix(".svg"))
        write_dot(base.with_suffix(".dot"))
        write_mermaid(base.with_suffix(".mmd"))
        write_ontology_json(base.with_suffix(".ontology.json"))


    # ---------------------------------------------------------------------------
    # 5. combine, deduplicate and write
    # ---------------------------------------------------------------------------

    ordered: List[str] = []
    seen = set()


    def add_sentence(sentence: str) -> bool:
        sentence = sentence.strip()
        if not sentence:
            return False
        if not sentence.endswith("."):
            sentence += "."
        if sentence in seen:
            return False
        seen.add(sentence)
        ordered.append(sentence)
        return True


    for group in (DEFS, TAX, PARTS, DISJOINT, ABILITIES, RELATIONS):
        for sentence in group:
            add_sentence(sentence)

    base_size = sum(len(sentence) + 1 for sentence in ordered)
    if base_size < TARGET_BYTES:
        import itertools
        from collections import defaultdict

        markers = ("is", "are", "can", "cannot", "has", "have")

        def subject_key(sentence: str) -> str:
            words = sentence.split()
            for i, word in enumerate(words):
                if word in markers:
                    return " ".join(words[:i])
            return " ".join(words[:2])

        def predicate_key(sentence: str) -> str:
            words = sentence.split()
            for i, word in enumerate(words):
                if word in markers:
                    return " ".join(words[i:])
            return ""

        compound_source = []
        for sentence in ordered:
            if " means " in sentence:
                continue
            first = sentence.split()[0]
            if first in {"a", "an", "the", "if"} or first in NODES:
                compound_source.append(sentence)

        by_subject = defaultdict(list)
        by_predicate = defaultdict(list)
        for sentence in compound_source:
            by_subject[subject_key(sentence)].append(sentence)
            pred = predicate_key(sentence)
            if pred:
                by_predicate[pred].append(sentence)

        groups = list(by_subject.values()) + list(by_predicate.values())
        random.seed(12345)
        for group in groups:
            random.shuffle(group)
        random.shuffle(groups)

        templates = [
            lambda a, b: a[:-1] + ", and " + b,
            lambda a, b: a[:-1] + ", and also " + b,
            lambda a, b: a[:-1] + ", and " + b[:-1] + ", and both are true.",
        ]
        iters = [itertools.combinations(group, 2) for group in groups if len(group) > 1]
        random.shuffle(iters)
        active = iters
        current_size = base_size
        template_index = 0
        while current_size < TARGET_BYTES and active:
            next_active = []
            for iterator in active:
                try:
                    a, b = next(iterator)
                except StopIteration:
                    continue
                sentence = templates[template_index % len(templates)](a, b)
                template_index += 1
                if add_sentence(sentence):
                    current_size += len(sentence) + 1
                    if current_size >= TARGET_BYTES:
                        break
                next_active.append(iterator)
            active = next_active

    text = " ".join(ordered)
    if len(text) > TARGET_BYTES:
        cut = text.rfind(".", 0, TARGET_BYTES)
        if cut != -1:
            text = text[: cut + 1]

    allowed = set("abcdefghijklmnopqrstuvwxyz .,")
    bad = sorted(set(text) - allowed)
    if bad:
        raise SystemExit(f"bad characters: {bad!r}")

    OUT_PATH.write_text(text, encoding="ascii")
    write_graphs(OUT_PATH.with_suffix(""))

    print(f"wrote {OUT_PATH}")
    print(f"wrote {OUT_PATH.with_suffix('.svg')}")
    print(f"wrote {OUT_PATH.with_suffix('.dot')}")
    print(f"wrote {OUT_PATH.with_suffix('.mmd')}")
    print(f"wrote {OUT_PATH.with_suffix('.ontology.json')}")
    print(f"bytes {len(text):,}")
    print(f"unique sentences {len(ordered):,}")
    print(f"nodes {len(NODES):,}")
    print(f"sample: {text[:500]}")

if __name__ == "__main__":
    build_world()

