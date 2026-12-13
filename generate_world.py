import random

# ------------------------------------------------------------
# A small controlled world.  Everything written by this script
# is intended to be true in the simple world it describes.
# ------------------------------------------------------------

MASS = {
    "water", "air", "fire", "rain", "snow", "ice", "wind",
    "food", "bread", "milk", "meat", "grass", "blood",
    "skin", "paper",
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
    "body": "bodies",
    "family": "families",
    "sky": "skies",
    "knife": "knives",
    "fish": "fish",
    "sheep": "sheep",
    "salmon": "salmon",
    "grass": "grass",
    "water": "water",
    "air": "air",
    "fire": "fire",
    "rain": "rain",
    "snow": "snow",
    "ice": "ice",
    "wind": "wind",
    "food": "food",
    "bread": "bread",
    "milk": "milk",
    "meat": "meat",
}

THE = {"sun", "moon", "earth", "sky", "ground"}

HYPER = {
    # living things
    "organism": "thing",
    "animal": "organism",
    "mammal": "animal",
    "bird": "animal",
    "fish": "animal",
    "reptile": "animal",
    "insect": "animal",
    "plant": "organism",
    "tree": "plant",
    "flower": "plant",
    "grass": "plant",
    # mammals
    "dog": "mammal",
    "cat": "mammal",
    "horse": "mammal",
    "cow": "mammal",
    "sheep": "mammal",
    "pig": "mammal",
    "goat": "mammal",
    "rabbit": "mammal",
    "mouse": "mammal",
    "rat": "mammal",
    "whale": "mammal",
    "dolphin": "mammal",
    "bat": "mammal",
    "human": "mammal",
    # birds
    "chicken": "bird",
    "duck": "bird",
    "eagle": "bird",
    # fish
    "shark": "fish",
    "salmon": "fish",
    # reptiles
    "snake": "reptile",
    "lizard": "reptile",
    "turtle": "reptile",
    # insects
    "ant": "insect",
    "bee": "insect",
    # other animals
    "spider": "animal",
    "frog": "animal",
    # people and family
    "person": "human",
    "man": "person",
    "woman": "person",
    "child": "person",
    "boy": "child",
    "girl": "child",
    "baby": "child",
    "father": "man",
    "mother": "woman",
    "son": "child",
    "daughter": "child",
    "brother": "sibling",
    "sister": "sibling",
    "sibling": "person",
    "parent": "person",
    "friend": "person",
    "family": "group",
    "group": "thing",
    # body and parts
    "body": "thing",
    "head": "part",
    "hand": "part",
    "foot": "part",
    "eye": "part",
    "ear": "part",
    "nose": "part",
    "mouth": "part",
    "tooth": "part",
    "heart": "part",
    "skin": "part",
    "part": "thing",
    # food
    "food": "thing",
    "bread": "food",
    "milk": "food",
    "meat": "food",
    "apple": "food",
    # common objects
    "house": "thing",
    "door": "part",
    "window": "part",
    "table": "thing",
    "chair": "thing",
    "bed": "thing",
    "cup": "thing",
    "plate": "thing",
    "knife": "thing",
    "spoon": "thing",
    "fork": "thing",
    "book": "thing",
    "paper": "thing",
    "pen": "thing",
    # nature
    "rock": "thing",
    "water": "thing",
    "air": "thing",
    "fire": "thing",
    "star": "thing",
    "sun": "star",
    "moon": "thing",
    "sky": "thing",
    "earth": "thing",
    "ground": "earth",
    "mountain": "thing",
    "hill": "thing",
    "valley": "thing",
    "forest": "thing",
    "field": "thing",
    "sea": "thing",
    "ocean": "sea",
    "river": "thing",
    "lake": "thing",
    "cloud": "thing",
    "rain": "water",
    "snow": "water",
    "ice": "water",
    "wind": "air",
    # time
    "time": "thing",
    "day": "time",
    "night": "time",
    "morning": "time",
    "evening": "time",
    "year": "time",
    "month": "time",
    "week": "time",
    "hour": "time",
    "minute": "time",
    "second": "time",
}

ANIMAL_SPECIES = [
    "dog", "cat", "horse", "cow", "sheep", "pig", "goat", "rabbit",
    "mouse", "rat", "whale", "dolphin", "bat", "chicken", "duck",
    "eagle", "shark", "salmon", "snake", "lizard", "turtle", "frog",
    "ant", "bee", "spider",
]

HUMAN_ROLES = [
    "human", "person", "man", "woman", "boy", "girl", "child", "baby",
    "father", "mother", "son", "daughter", "brother", "sister",
]

# roles that overlap in the real world and are therefore not used in
# generic inequality sentences
OVERLAP_ROLES = {
    "friend", "parent", "sibling", "child", "baby", "boy", "girl",
    "man", "woman", "father", "mother", "son", "daughter",
    "brother", "sister",
}

PLANTS = ["tree", "flower", "grass"]
NATURE = [
    "rock", "water", "air", "fire", "sun", "moon", "star", "sky",
    "earth", "ground", "mountain", "hill", "valley", "forest",
    "field", "sea", "ocean", "river", "lake", "cloud", "rain",
    "snow", "ice", "wind",
]
TIMES = [
    "day", "night", "morning", "evening", "year", "month", "week",
    "hour", "minute", "second",
]
BODY_PARTS = ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart", "skin"]
FOODS = ["bread", "milk", "meat", "apple"]
CATEGORIES = [
    "organism", "animal", "mammal", "bird", "fish", "reptile", "insect",
    "plant", "group", "part", "thing",
]

ALL_ENTITIES = list(HYPER.keys())

# entities used in the large generic inequality section
GENERIC_ENTITIES = [
    e for e in ALL_ENTITIES
    if e not in OVERLAP_ROLES
]

SAFE_HUMAN_PAIRS = [
    ("man", "woman"), ("boy", "girl"), ("man", "boy"), ("woman", "girl"),
    ("father", "mother"), ("son", "daughter"), ("brother", "sister"),
    ("man", "child"), ("woman", "child"), ("father", "boy"),
    ("mother", "girl"), ("father", "girl"), ("mother", "boy"),
    ("brother", "girl"), ("sister", "boy"), ("brother", "woman"),
    ("sister", "man"), ("son", "girl"), ("daughter", "boy"),
    ("man", "girl"), ("woman", "boy"),
]

# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------

def plural(word):
    if word in PLURALS:
        return PLURALS[word]
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


def article(word):
    if word[0] in "aeiou":
        return "an"
    return "a"


def np_word(word, plural_form=False, definite=False):
    if definite or word in THE:
        return "the " + word
    if word in MASS:
        return word
    if plural_form:
        return plural(word)
    return article(word) + " " + word


def ancestors(word):
    out = []
    seen = set()
    cur = HYPER.get(word)
    while cur is not None and cur not in seen:
        out.append(cur)
        seen.add(cur)
        cur = HYPER.get(cur)
    return out


def is_ancestor(a, b):
    return a in ancestors(b)


def is_mass(word):
    return word in MASS


def sentence_taxonomy(x, y):
    xs = np_word(x)
    ys = np_word(y)
    xp = np_word(x, True)
    yp = np_word(y, True)
    out = []
    out.append(f"{xs} is {ys}.")
    if x not in MASS and x not in THE:
        out.append(f"every {x} is {ys}.")
        out.append(f"{xp} are {yp}.")
        out.append(f"all {xp} are {yp}.")
    out.append(f"if a thing is {xs} then it is {ys}.")
    out.append(f"{xs} is a kind of {y}.")
    return out


def sentence_inequality(x, y):
    xs = np_word(x)
    ys = np_word(y)
    xp = np_word(x, True)
    yp = np_word(y, True)
    out = []
    out.append(f"{xs} is not {ys}.")
    out.append(f"{xs} and {ys} are different.")
    if x not in MASS and y not in MASS and x not in THE and y not in THE:
        out.append(f"{xp} are not {yp}.")
        out.append(f"no {x} is {ys}.")
        out.append(f"if a thing is {xs} then it is not {ys}.")
    elif x not in MASS and x not in THE:
        out.append(f"{xp} are not {ys}.")
    return out


# Not every member of a parent class belongs to the child class.
# For example: every mammal is an animal, but not every animal is a
# mammal.  A few synonym-like or unique-object pairs are skipped.
CONVERSE_SKIP = {("person", "human"), ("ground", "earth")}


def sentence_converse(x, y):
    if (x, y) in CONVERSE_SKIP:
        return None
    if x in MASS and y not in MASS:
        return f"not all {plural(y)} are {x}."
    if y in MASS:
        return f"not all {y} is {np_word(x)}."
    return f"not every {y} is {np_word(x)}."


# ------------------------------------------------------------
# definitions of verbs
# ------------------------------------------------------------

VERB_DEFS = {
    "eat": "to eat means to put food in the mouth and chew and swallow it.",
    "chew": "to chew means to break food with the teeth.",
    "digest": "to digest means to break food into small parts in the body.",
    "swallow": "to swallow means to move food from the mouth into the body.",
    "breathe": "to breathe means to take air into the body and let it out.",
    "sleep": "to sleep means to rest with the eyes closed.",
    "dream": "to dream means to see pictures in the mind during sleep.",
    "walk": "to walk means to move on the feet slowly.",
    "run": "to run means to move on the feet fast.",
    "jump": "to jump means to move up from the ground.",
    "swim": "to swim means to move in water.",
    "fly": "to fly means to move in the air.",
    "see": "to see means to know with the eyes.",
    "hear": "to hear means to know with the ears.",
    "smell": "to smell means to know with the nose.",
    "touch": "to touch means to know with the skin.",
    "taste": "to taste means to know with the mouth.",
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
    "like": "to like means to feel good about something.",
    "love": "to love means to like something very much.",
    "hate": "to hate means to feel bad about something.",
    "fear": "to fear means to feel danger.",
    "help": "to help means to make something easier for someone.",
    "hurt": "to hurt means to make pain.",
    "heal": "to heal means to make pain go away.",
    "grow": "to grow means to become bigger.",
    "die": "to die means to stop living.",
    "live": "to live means to be alive.",
    "make": "to make means to cause something to be.",
    "give": "to give means to make something go to someone.",
    "take": "to take means to make something go to the person who takes.",
    "put": "to put means to make something be in a place.",
    "hold": "to hold means to keep something in the hand.",
    "drop": "to drop means to let something fall.",
    "open": "to open means to make something not closed.",
    "close": "to close means to make something not open.",
    "push": "to push means to make something move away.",
    "pull": "to pull means to make something move near.",
    "carry": "to carry means to hold something and move.",
    "throw": "to throw means to make something move through the air with the hand.",
    "catch": "to catch means to take something that is moving.",
    "hit": "to hit means to touch something with force.",
    "cut": "to cut means to break something with a knife.",
    "cook": "to cook means to make food hot.",
    "wash": "to wash means to make something clean with water.",
    "build": "to build means to make a house or a thing.",
    "break": "to break means to make something not whole.",
    "fix": "to fix means to make something whole again.",
    "find": "to find means to see something that was lost.",
    "lose": "to lose means to not know where something is.",
    "buy": "to buy means to give money for something.",
    "sell": "to sell means to give something for money.",
    "pay": "to pay means to give money.",
    "work": "to work means to do something useful.",
    "play": "to play means to do something for fun.",
    "rest": "to rest means to stop work and be quiet.",
    "wait": "to wait means to stay until something happens.",
    "start": "to start means to make something begin.",
    "stop": "to stop means to make something end.",
    "go": "to go means to move away.",
    "come": "to come means to move near.",
    "move": "to move means to change place.",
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
    "show": "to show means to make something seen.",
    "hide": "to hide means to make something not seen.",
}

FUNC_DEFS = {
    "a": "a is a word before one thing.",
    "an": "an is a word before one thing that starts with a vowel sound.",
    "the": "the is a word before a known thing.",
    "to": "to is a word before an action.",
    "of": "of is a word for a part or a group.",
    "for": "for is a word for a use or a reason.",
    "from": "from is a word for a start.",
    "into": "into is a word for moving inside.",
    "on": "on means over and touching.",
    "in": "in means inside.",
    "out": "out means not in.",
    "under": "under means below.",
    "over": "over means above.",
    "with": "with means together.",
    "without": "without means not with.",
    "and": "and means both.",
    "or": "or means one or the other.",
    "not": "not means the opposite of yes.",
    "is": "is means to be.",
    "are": "are means to be for more than one.",
    "be": "be means to exist.",
    "can": "can means is able to.",
    "cannot": "cannot means is not able to.",
    "must": "must means has to.",
    "may": "may means is allowed to.",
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
    "more": "more means a larger number.",
    "less": "less means a smaller number.",
    "same": "same means not different.",
    "different": "different means not the same.",
    "every": "every means all.",
    "all": "all means every one.",
    "some": "some means not none and not all.",
    "no": "no means not one.",
    "yes": "yes means true.",
    "because": "because means for the reason that.",
    "so": "so means for that reason.",
    "if": "if means when one thing is true then another thing is true.",
    "then": "then means after that.",
    "means": "means is a word for a definition.",
    "word": "a word is a thing one can say or write.",
    "sentence": "a sentence is a group of words with a dot at the end.",
    "name": "a name is a word for a thing.",
    "thing": "a thing is anything that is.",
    "part": "a part is a piece of a whole.",
    "whole": "a whole is a thing with all its parts.",
    "kind": "a kind is a group of the same thing.",
    "group": "a group is a number of things together.",
    "number": "a number is a word for how many.",
    "order": "order is a way things are one after another.",
    "first": "first is before all others.",
    "last": "last is after all others.",
    "before": "before is earlier than.",
    "after": "after is later than.",
    "now": "now is this time.",
    "here": "here is this place.",
    "there": "there is that place.",
    "up": "up is to a higher place.",
    "down": "down is to a lower place.",
    "left": "left is one side.",
    "right": "right is the other side.",
    "front": "front is the part before.",
    "back": "back is the part after.",
    "near": "near is not far.",
    "far": "far is not near.",
    "opposite": "opposite means not the same and at two ends.",
    "someone": "someone is a person.",
    "something": "something is a thing.",
    "very": "very means much.",
    "much": "much means a large amount.",
    "only": "only means no more than.",
    "also": "also means and more.",
    "again": "again means one more time.",
    "still": "still means until now.",
    "just": "just means only now.",
    "each": "each means every one.",
    "both": "both means the two.",
    "other": "other means not this one.",
    "another": "another means one more.",
    "own": "own means belonging to.",
    "who": "who is a word for a person.",
    "what": "what is a word for a thing.",
    "where": "where is a word for a place.",
    "when": "when is a word for a time.",
    "why": "why is a word for a reason.",
    "how": "how is a word for a way.",
    "than": "than is a word for a comparison.",
    "until": "until means up to a time.",
    "during": "during means in a time.",
    "through": "through means in one side and out the other.",
    "around": "around means on all sides.",
    "inside": "inside means in.",
    "outside": "outside means not in.",
    "above": "above means over.",
    "below": "below means under.",
    "place": "a place is a where.",
    "way": "a way is how something is done.",
    "reason": "a reason is why something is.",
    "fact": "a fact is a true thing.",
    "idea": "an idea is a thing in the mind.",
    "question": "a question is a sentence that asks.",
    "reply": "a reply is an answer.",
    "pain": "pain is a bad feeling in the body.",
    "danger": "danger is a thing that can hurt.",
    "force": "force is a push or a pull.",
    "money": "money is a thing one gives for a thing.",
    "pen": "a pen is a thing for writing.",
    "paper": "paper is a thin thing for writing.",
    "knife": "a knife is a thing for cutting.",
    "house": "a house is a building for people.",
    "useful": "useful means good for a use.",
    "fun": "fun is a good feeling from play.",
    "closed": "closed means not open.",
    "young": "young means not old.",
    "old": "old means not young.",
}

# clearer, less circular glosses for the small connecting words
FUNC_DEFS.update({
    "an": "an is a word like a.",
    "the": "the is a word before a thing.",
    "thing": "a thing is all that is.",
    "part": "a part is not a whole and is in a whole.",
    "before": "before means first in time.",
    "after": "after means last in time.",
    "up": "up means over.",
    "down": "down means under.",
    "left": "left is the opposite of right.",
    "right": "right is the opposite of left.",
    "opposite": "opposite means not the same and not near.",
    "with": "with means not without.",
    "without": "without means not with.",
    "can": "can means may do.",
    "may": "may means can do.",
    "some": "some means not all and not no.",
    "sentence": "a sentence is a group of words.",
    "word": "a word is a thing one can speak or write.",
    "question": "a question is a sentence that wants a reply.",
    "reply": "a reply is a sentence after a question.",
    "pain": "pain is a bad thing in the body.",
    "fun": "fun is a good thing from play.",
    "useful": "useful means good for work.",
    "much": "much means more than a few.",
    "more": "more means a big number.",
    "less": "less means a small number.",
    "own": "own means a thing has it.",
    "than": "than is a word for more or less.",
    "way": "a way is how a thing is.",
    "action": "an action is a thing one does.",
    "later": "later means after now.",
    "earlier": "earlier means before now.",
    "house": "a house is a thing for people to live in.",
    "paper": "paper is a thing for writing.",
    "knife": "a knife is a thing that cuts.",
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
    "side": "a side is a part of a place.",
    "together": "together means in one place.",
    "use": "a use is a good thing a thing can do.",
    "at": "at is a word for a place.",
})

VERB_DEFS.update({
    "walk": "to walk means to move on the feet and not fast.",
    "find": "to find means to see something again.",
    "hold": "to hold means to have something in the hand.",
    "drop": "to drop means to make something fall.",
    "start": "to start means to make something be first.",
    "stop": "to stop means to make something be last.",
    "make": "to make means to cause something to be.",
    "wait": "to wait means to stay until a thing is.",
    "go": "to go means to move from here.",
    "like": "to like means to think something is good.",
    "love": "to love means to like something very much.",
    "hate": "to hate means to think something is bad.",
    "fear": "to fear means to think something can hurt.",
    "help": "to help means to do a good thing for someone.",
    "grow": "to grow means to make the body big.",
    "move": "to move means to go to another place.",
    "die": "to die means to stop being alive.",
    "show": "to show means to make someone see something.",
    "dream": "to dream means to see things in the mind during sleep.",
    "catch": "to catch means to take something that moves.",
    "cause": "to cause means to make something be.",
    "exist": "to exist means to be a thing.",
    "fall": "to fall means to move down.",
})

NOUN_DEFS = {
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
    "skin": "the skin is the part of the body outside.",
    "mind": "the mind is the part of a person that thinks.",
}

ADJECTIVE_OPPOSITES = [
    ("hot", "cold"), ("warm", "cool"), ("wet", "dry"),
    ("big", "small"), ("tall", "short"), ("long", "short"),
    ("fast", "slow"), ("old", "young"), ("new", "old"),
    ("good", "bad"), ("true", "false"), ("hard", "soft"),
    ("full", "empty"), ("alive", "dead"), ("loud", "quiet"),
    ("clean", "dirty"), ("strong", "weak"), ("light", "dark"),
    ("male", "female"), ("near", "far"), ("up", "down"),
    ("left", "right"), ("front", "back"), ("in", "out"),
    ("over", "under"), ("before", "after"), ("yes", "no"),
    ("more", "less"), ("same", "different"),
    ("open", "closed"), ("start", "stop"), ("give", "take"),
    ("push", "pull"), ("buy", "sell"), ("come", "go"),
    ("find", "lose"), ("build", "break"), ("remember", "forget"),
    ("love", "hate"), ("sleep", "wake"), ("live", "die"),
    ("help", "hurt"), ("send", "receive"), ("lead", "follow"),
    ("show", "hide"), ("hold", "drop"), ("sit", "stand"),
    ("work", "rest"), ("day", "night"), ("morning", "evening"),
]

# ------------------------------------------------------------
# true simple facts about the world
# ------------------------------------------------------------

FACTS = []
DEFS = []

# definitions -------------------------------------------------

for word, parent in HYPER.items():
    if word in ("thing",):
        continue
    DEFS.append(f"{np_word(word)} is a kind of {parent}.")
    if word not in MASS and word not in THE:
        DEFS.append(f"{plural(word)} are {plural(parent) if parent not in MASS else parent}.")
    DEFS.append(f"if a thing is {np_word(word)} then it is {np_word(parent)}.")

for word, definition in VERB_DEFS.items():
    DEFS.append(definition)

for word, definition in FUNC_DEFS.items():
    DEFS.append(definition)

for word, definition in NOUN_DEFS.items():
    DEFS.append(definition)

for a, b in ADJECTIVE_OPPOSITES:
    DEFS.append(f"{a} is the opposite of {b}.")
    DEFS.append(f"{b} is the opposite of {a}.")

# taxonomy ----------------------------------------------------
for entity in ALL_ENTITIES:
    for anc in ancestors(entity):
        FACTS.extend(sentence_taxonomy(entity, anc))
        conv = sentence_converse(entity, anc)
        if conv:
            FACTS.append(conv)

# large generic inequality section -----------------------------
for i, x in enumerate(GENERIC_ENTITIES):
    for y in GENERIC_ENTITIES[i + 1:]:
        if x == y:
            continue
        if is_ancestor(x, y) or is_ancestor(y, x):
            continue
        FACTS.extend(sentence_inequality(x, y))

# safe human role inequalities --------------------------------
for x, y in SAFE_HUMAN_PAIRS:
    FACTS.extend(sentence_inequality(x, y))
    FACTS.extend(sentence_inequality(y, x))

# people are not animals, plants, things of nature, times, parts, foods
for x in HUMAN_ROLES:
    for y in ANIMAL_SPECIES + PLANTS + NATURE + TIMES + BODY_PARTS + FOODS:
        if is_ancestor(x, y) or is_ancestor(y, x):
            continue
        FACTS.extend(sentence_inequality(x, y))
        FACTS.extend(sentence_inequality(y, x))

# simple properties -------------------------------------------
PART_OF_BODY = {
    "human": ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "dog": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "cat": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "horse": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "cow": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "sheep": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "pig": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "goat": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "rabbit": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "mouse": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "rat": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "whale": ["head", "eye", "ear", "nose", "mouth", "heart"],
    "dolphin": ["head", "eye", "ear", "nose", "mouth", "heart"],
    "bat": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "chicken": ["head", "foot", "eye", "ear", "nose", "mouth", "heart"],
    "duck": ["head", "foot", "eye", "ear", "nose", "mouth", "heart"],
    "eagle": ["head", "foot", "eye", "ear", "nose", "mouth", "heart"],
    "shark": ["head", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "salmon": ["head", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "snake": ["head", "eye", "nose", "mouth", "tooth", "heart"],
    "lizard": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "turtle": ["head", "foot", "eye", "ear", "nose", "mouth", "heart"],
    "frog": ["head", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "ant": ["head", "eye", "mouth", "heart"],
    "bee": ["head", "eye", "mouth", "heart"],
    "spider": ["head", "eye", "mouth", "heart"],
    "man": ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "woman": ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "boy": ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "girl": ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "child": ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
    "baby": ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth", "heart"],
}

for entity, parts in PART_OF_BODY.items():
    FACTS.append(f"{np_word(entity)} has a body.")
    for p in parts:
        FACTS.append(f"{np_word(entity)} has a {p}.")
        FACTS.append(f"a {p} is a part of a body.")

for p in BODY_PARTS:
    FACTS.append(f"a {p} is a part of a body.")
    FACTS.append(f"a body has a {p}.")

for p in BODY_PARTS:
    for q in BODY_PARTS:
        if p != q:
            FACTS.append(f"a {p} is not a {q}.")

FACTS.append("the sun is a star.")
FACTS.append("the sun is hot.")
FACTS.append("the moon is not a star.")
FACTS.append("the earth is not a star.")
FACTS.append("the earth is not the moon.")
FACTS.append("the sun is not the moon.")
FACTS.append("the sky is up.")
FACTS.append("the ground is down.")
FACTS.append("water is wet.")
FACTS.append("fire is hot.")
FACTS.append("snow is cold.")
FACTS.append("ice is cold.")
FACTS.append("rain is water.")
FACTS.append("snow is water.")
FACTS.append("ice is water.")
FACTS.append("wind is air.")
FACTS.append("a mountain is high.")
FACTS.append("a hill is low.")
FACTS.append("a valley is low.")
FACTS.append("a forest has trees.")
FACTS.append("a field has grass.")
FACTS.append("the sea has water.")
FACTS.append("the ocean has water.")
FACTS.append("a river has water.")
FACTS.append("a lake has water.")
FACTS.append("a cloud has water.")
FACTS.append("a whale is big.")
FACTS.append("a mouse is small.")
FACTS.append("an ant is small.")
FACTS.append("a dog is not a cat.")
FACTS.append("a cat is not a dog.")
FACTS.append("a dog is not a bird.")
FACTS.append("a cat is not a fish.")
FACTS.append("a whale is not a fish.")
FACTS.append("a bat is not a bird.")
FACTS.append("a spider is not an insect.")
FACTS.append("a frog is not a reptile.")
FACTS.append("a chicken is not a duck.")
FACTS.append("a duck is not an eagle.")
FACTS.append("a shark is not a salmon.")
FACTS.append("a snake is not a lizard.")
FACTS.append("an ant is not a bee.")

# time facts ---------------------------------------------------
FACTS.extend([
    "a day is not a night.",
    "a night is not a day.",
    "a morning is not an evening.",
    "an evening is not a morning.",
    "a year has months.",
    "a month has days.",
    "a week has days.",
    "a day has hours.",
    "an hour has minutes.",
    "a minute has seconds.",
    "a year is not a month.",
    "a month is not a week.",
    "a week is not a day.",
    "an hour is not a minute.",
    "a minute is not a second.",
])

# food facts ---------------------------------------------------
FACTS.extend([
    "bread is food.",
    "milk is food.",
    "meat is food.",
    "an apple is food.",
    "bread is not milk.",
    "bread is not meat.",
    "bread is not an apple.",
    "milk is not meat.",
    "milk is not an apple.",
    "meat is not an apple.",
    "a human can eat bread.",
    "a human can drink milk.",
    "a human can eat meat.",
    "a human can eat an apple.",
    "a dog can eat meat.",
    "a cat can eat meat.",
])

# abilities ----------------------------------------------------
COMMON_ANIMAL = [
    "breathe", "eat", "sleep", "see", "hear", "smell", "touch",
    "taste", "move", "grow", "live", "die",
]

ABILITIES = {
    "dog": COMMON_ANIMAL + ["drink", "walk", "run", "jump", "swim", "play"],
    "cat": COMMON_ANIMAL + ["drink", "walk", "run", "jump", "play"],
    "horse": COMMON_ANIMAL + ["drink", "walk", "run", "jump"],
    "cow": COMMON_ANIMAL + ["drink", "walk", "run"],
    "sheep": COMMON_ANIMAL + ["drink", "walk", "run", "jump"],
    "pig": COMMON_ANIMAL + ["drink", "walk", "run"],
    "goat": COMMON_ANIMAL + ["drink", "walk", "run", "jump"],
    "rabbit": COMMON_ANIMAL + ["drink", "walk", "run", "jump"],
    "mouse": COMMON_ANIMAL + ["drink", "walk", "run", "jump"],
    "rat": COMMON_ANIMAL + ["drink", "walk", "run", "jump"],
    "whale": COMMON_ANIMAL + ["swim"],
    "dolphin": COMMON_ANIMAL + ["swim", "jump"],
    "bat": COMMON_ANIMAL + ["fly"],
    "chicken": COMMON_ANIMAL + ["drink", "walk", "fly", "jump"],
    "duck": COMMON_ANIMAL + ["drink", "walk", "fly", "swim"],
    "eagle": COMMON_ANIMAL + ["drink", "walk", "fly"],
    "shark": COMMON_ANIMAL + ["swim"],
    "salmon": COMMON_ANIMAL + ["swim"],
    "snake": COMMON_ANIMAL + ["move", "swim"],
    "lizard": COMMON_ANIMAL + ["drink", "walk", "run", "swim"],
    "turtle": COMMON_ANIMAL + ["drink", "walk", "swim"],
    "frog": COMMON_ANIMAL + ["drink", "walk", "jump", "swim"],
    "ant": COMMON_ANIMAL + ["walk"],
    "bee": COMMON_ANIMAL + ["walk", "fly"],
    "spider": COMMON_ANIMAL + ["walk"],
    "human": COMMON_ANIMAL + [
        "drink", "walk", "run", "jump", "swim", "speak", "write", "read",
        "think", "know", "learn", "remember", "forget", "want", "need",
        "like", "love", "hate", "fear", "help", "hurt", "heal", "make",
        "give", "take", "put", "hold", "drop", "open", "close", "push",
        "pull", "carry", "throw", "catch", "hit", "cut", "cook", "wash",
        "build", "break", "fix", "find", "lose", "buy", "sell", "pay",
        "work", "play", "rest", "wait", "start", "stop", "go", "come",
        "stay", "sit", "stand", "turn", "follow", "lead", "send",
        "receive", "ask", "answer", "tell", "show", "hide",
    ],
    "man": ["speak", "write", "read", "think", "know", "learn", "make", "give", "take", "work", "play"],
    "woman": ["speak", "write", "read", "think", "know", "learn", "make", "give", "take", "work", "play"],
    "boy": ["speak", "write", "read", "think", "know", "learn", "play"],
    "girl": ["speak", "write", "read", "think", "know", "learn", "play"],
    "child": ["speak", "write", "read", "think", "know", "learn", "play"],
    "baby": ["sleep", "eat", "drink", "see", "hear", "grow", "live"],
    "father": ["speak", "write", "read", "think", "know", "work", "help"],
    "mother": ["speak", "write", "read", "think", "know", "work", "help"],
    "son": ["speak", "write", "read", "think", "know", "learn", "play"],
    "daughter": ["speak", "write", "read", "think", "know", "learn", "play"],
    "brother": ["speak", "write", "read", "think", "know", "learn", "play"],
    "sister": ["speak", "write", "read", "think", "know", "learn", "play"],
    "plant": ["grow", "live", "die"],
    "tree": ["grow", "live", "die"],
    "flower": ["grow", "live", "die"],
    "grass": ["grow", "live", "die"],
}

for entity, verbs in ABILITIES.items():
    for v in verbs:
        FACTS.append(f"{np_word(entity)} can {v}.")

# clear impossibilities ----------------------------------------
NO_SPEAK = [
    "dog", "cat", "horse", "cow", "sheep", "pig", "goat", "rabbit",
    "mouse", "rat", "whale", "dolphin", "bat", "chicken", "duck",
    "eagle", "shark", "salmon", "snake", "lizard", "turtle", "frog",
    "ant", "bee", "spider",
]
for entity in NO_SPEAK:
    for v in ["speak", "write", "read", "cook", "buy", "sell", "pay"]:
        FACTS.append(f"{np_word(entity)} cannot {v}.")

for entity in ["whale", "dolphin", "shark", "salmon", "snake"]:
    FACTS.append(f"{np_word(entity)} cannot walk.")

for entity in ["dog", "cat", "horse", "cow", "sheep", "pig", "goat",
               "rabbit", "mouse", "rat", "whale", "dolphin", "shark",
               "salmon", "snake", "lizard", "turtle", "frog", "spider",
               "human"]:
    FACTS.append(f"{np_word(entity)} cannot fly.")
FACTS.append("a bat can fly.")
FACTS.append("a duck can fly.")
FACTS.append("an eagle can fly.")
FACTS.append("a chicken can fly.")
FACTS.append("a bee can fly.")

# A few clear, useful negative facts.  These are intentionally not
# exhaustive: the file should read like an ontology, not like a list
# of everything that a stone cannot do.
NEGATIVE_FACTS = [
    "a plant cannot walk.",
    "a plant cannot run.",
    "a plant cannot swim.",
    "a plant cannot fly.",
    "a plant cannot speak.",
    "a plant cannot see.",
    "a plant cannot hear.",
    "a plant cannot eat.",
    "a plant cannot sleep.",
    "a rock cannot move.",
    "a rock cannot grow.",
    "a rock cannot eat.",
    "a rock cannot see.",
    "a rock cannot hear.",
    "a rock cannot speak.",
    "a rock cannot live.",
    "water cannot walk.",
    "water cannot grow.",
    "water cannot eat.",
    "water cannot see.",
    "water cannot speak.",
    "water cannot live.",
    "a house cannot walk.",
    "a house cannot eat.",
    "a house cannot see.",
    "a house cannot speak.",
    "a book cannot walk.",
    "a book cannot eat.",
    "a book cannot see.",
    "a book cannot speak.",
    "a table cannot walk.",
    "a table cannot eat.",
    "a table cannot see.",
    "a table cannot speak.",
]
FACTS.extend(NEGATIVE_FACTS)

for a, b in [
    ("a human", "fly"), ("a human", "breathe water"),
    ("a dog", "live without water"), ("a cat", "live without water"),
    ("a plant", "live without water"), ("a fish", "live without water"),
    ("a human", "live without air"), ("a dog", "live without air"),
    ("a plant", "live without air"),
]:
    FACTS.append(f"{a} cannot {b}.")

# extra safe pairs for colour -----------------------------------
EXTRA_PAIRS = [
    ("dog", "rock"), ("dog", "water"), ("dog", "star"), ("dog", "day"),
    ("cat", "rock"), ("cat", "water"), ("cat", "day"),
    ("horse", "rock"), ("horse", "water"), ("horse", "day"),
    ("whale", "rock"), ("whale", "star"), ("whale", "day"),
    ("fish", "rock"), ("fish", "water"), ("fish", "day"),
    ("bird", "rock"), ("bird", "water"), ("bird", "day"),
    ("tree", "rock"), ("tree", "water"), ("tree", "day"),
    ("rock", "water"), ("rock", "sun"), ("rock", "day"),
    ("water", "fire"), ("water", "sun"), ("water", "day"),
    ("air", "fire"), ("air", "rock"), ("air", "day"),
    ("sun", "moon"), ("sun", "rock"), ("sun", "day"),
    ("moon", "star"), ("moon", "rock"), ("moon", "day"),
    ("day", "night"), ("day", "year"), ("day", "head"),
    ("head", "hand"), ("head", "water"), ("head", "bread"),
]
for x, y in EXTRA_PAIRS:
    FACTS.extend(sentence_inequality(x, y))

# ------------------------------------------------------------
# simple true relations between animals, people, and objects
# ------------------------------------------------------------

VISIBLE_BODY_PARTS = ["head", "hand", "foot", "eye", "ear", "nose", "mouth", "tooth"]
HUMAN_SUBJECTS = HUMAN_ROLES + ["friend", "parent", "sibling"]
LAND_ANIMALS = [
    "dog", "cat", "horse", "cow", "sheep", "pig", "goat", "rabbit",
    "mouse", "rat", "bat", "chicken", "duck", "eagle", "snake",
    "lizard", "turtle", "frog", "ant", "bee", "spider",
]
WATER_ANIMALS = ["fish", "shark", "salmon", "whale", "dolphin", "turtle", "frog", "duck"]
LAND_SUBJECTS = HUMAN_SUBJECTS + LAND_ANIMALS
WATER_SUBJECTS = HUMAN_SUBJECTS + WATER_ANIMALS
OBJECTS = [
    "house", "door", "window", "table", "chair", "bed", "cup",
    "plate", "knife", "spoon", "fork", "book", "paper", "pen",
]

LAND_OBJECTS_SEE = (
    LAND_SUBJECTS + PLANTS
    + ["rock", "water", "fire", "sun", "moon", "star", "sky", "earth",
       "ground", "mountain", "hill", "valley", "forest", "field", "sea",
       "ocean", "river", "lake", "cloud", "rain", "snow", "ice"]
    + VISIBLE_BODY_PARTS + ["body"] + FOODS + OBJECTS
)
WATER_OBJECTS_SEE = (
    WATER_SUBJECTS
    + ["water", "sea", "ocean", "river", "lake", "rock", "sun", "moon",
       "star", "sky", "cloud", "rain", "ice"]
)
LAND_OBJECTS_HEAR = (
    LAND_SUBJECTS
    + ["water", "fire", "rain", "sea", "ocean", "river", "lake", "wind"]
)
WATER_OBJECTS_HEAR = (
    WATER_SUBJECTS + ["water", "sea", "ocean", "river", "lake", "rain"]
)
SMELL_SUBJECTS = (
    HUMAN_SUBJECTS
    + ["dog", "cat", "horse", "cow", "sheep", "pig", "goat",
       "rabbit", "mouse", "rat", "bat"]
)
SMELL_OBJECTS = SMELL_SUBJECTS + PLANTS + FOODS + ["fire"]
LAND_OBJECTS_TOUCH = (
    LAND_SUBJECTS + PLANTS
    + ["rock", "water", "earth", "ground", "mountain", "hill", "valley",
       "forest", "field", "sea", "ocean", "river", "lake", "snow", "ice"]
    + VISIBLE_BODY_PARTS + ["body"] + FOODS + OBJECTS
)
WATER_OBJECTS_TOUCH = (
    WATER_SUBJECTS
    + ["water", "sea", "ocean", "river", "lake", "rock", "ice",
       "body", "head", "hand", "foot"]
)

def relation_facts(subjects, objects, verb):
    out = []
    for s in subjects:
        for o in objects:
            out.append(f"{np_word(s)} can {verb} {np_word(o)}.")
            out.append(f"if a thing is {np_word(s)} then it can {verb} {np_word(o)}.")
    return out

FACTS.extend(relation_facts(LAND_SUBJECTS, LAND_OBJECTS_SEE, "see"))
FACTS.extend(relation_facts(WATER_SUBJECTS, WATER_OBJECTS_SEE, "see"))
FACTS.extend(relation_facts(LAND_SUBJECTS, LAND_OBJECTS_HEAR, "hear"))
FACTS.extend(relation_facts(WATER_SUBJECTS, WATER_OBJECTS_HEAR, "hear"))
FACTS.extend(relation_facts(SMELL_SUBJECTS, SMELL_OBJECTS, "smell"))
FACTS.extend(relation_facts(LAND_SUBJECTS, LAND_OBJECTS_TOUCH, "touch"))
FACTS.extend(relation_facts(WATER_SUBJECTS, WATER_OBJECTS_TOUCH, "touch"))

# clear part whole and object action facts
OBJECT_FACTS = [
    "a door is a part of a house.",
    "a window is a part of a house.",
    "a human can open a door.",
    "a human can close a door.",
    "a human can open a window.",
    "a human can close a window.",
    "a human can build a house.",
    "a human can live in a house.",
    "a human can sit on a chair.",
    "a human can sleep in a bed.",
    "a human can put a cup on a table.",
    "a human can put food on a plate.",
    "a human can drink from a cup.",
    "a human can eat with a spoon.",
    "a human can eat with a fork.",
    "a human can cut with a knife.",
    "a human can read a book.",
    "a human can write with a pen.",
    "a human can write on paper.",
    "a human can hold a pen.",
    "a human can hold a cup.",
    "a human can carry a book.",
    "a human can wash a cup.",
    "a human can wash a plate.",
    "a human can wash a spoon.",
    "a human can wash a fork.",
    "a human can open a book.",
    "a human can close a book.",
    "a human can cook meat.",
    "a human can hide under a table.",
    "a human can hide in a house.",
    "a cat can sit on a chair.",
    "a cat can sleep in a bed.",
    "a cat can hide under a table.",
    "a cat can hide in a house.",
    "a cat can live in a house.",
    "a dog can sit on a chair.",
    "a dog can sleep in a bed.",
    "a dog can hide in a house.",
    "a dog can live in a house.",
    "a mouse can hide under a table.",
    "a mouse can hide in a house.",
    "a mouse can live in a house.",
    "a spider can hide under a table.",
    "a spider can hide in a house.",
    "a spider can live in a house.",
]
FACTS.extend(OBJECT_FACTS)

# drinking water is true for land animals and people
for s in LAND_SUBJECTS:
    FACTS.append(f"{np_word(s)} can drink water.")
    FACTS.append(f"if a thing is {np_word(s)} then it can drink water.")

# simple true food relations
EAT = {
    "dog": ["meat", "bread"],
    "cat": ["meat"],
    "horse": ["grass"],
    "cow": ["grass"],
    "sheep": ["grass"],
    "pig": ["meat", "bread", "apple"],
    "goat": ["grass"],
    "rabbit": ["grass"],
    "mouse": ["bread", "apple"],
    "rat": ["bread", "apple"],
    "whale": ["meat"],
    "dolphin": ["meat"],
    "bat": ["meat", "apple"],
    "chicken": ["meat", "bread", "grass"],
    "duck": ["meat", "bread", "grass"],
    "eagle": ["meat"],
    "shark": ["meat"],
    "salmon": ["meat"],
    "snake": ["meat"],
    "lizard": ["meat"],
    "frog": ["meat"],
    "ant": ["bread", "apple"],
    "spider": ["meat"],
    "human": ["meat", "bread", "apple"],
    "man": ["meat", "bread", "apple"],
    "woman": ["meat", "bread", "apple"],
    "boy": ["meat", "bread", "apple"],
    "girl": ["meat", "bread", "apple"],
    "child": ["meat", "bread", "apple"],
    "father": ["meat", "bread", "apple"],
    "mother": ["meat", "bread", "apple"],
    "son": ["meat", "bread", "apple"],
    "daughter": ["meat", "bread", "apple"],
    "brother": ["meat", "bread", "apple"],
    "sister": ["meat", "bread", "apple"],
    "friend": ["meat", "bread", "apple"],
    "parent": ["meat", "bread", "apple"],
    "sibling": ["meat", "bread", "apple"],
}
for s, foods in EAT.items():
    for o in foods:
        FACTS.append(f"{np_word(s)} can eat {np_word(o)}.")
        FACTS.append(f"if a thing is {np_word(s)} then it can eat {np_word(o)}.")

FACTS.append("a baby can drink milk.")
FACTS.append("a cat can drink milk.")
FACTS.append("a dog can drink milk.")
FACTS.append("a human can drink milk.")

# ------------------------------------------------------------
# write the file in chunks
# ------------------------------------------------------------

TARGET = 1_000_000

# Every sentence must occur once only.  Definitions come first, then
# the ontology facts, then combinations of true facts if more text is
# needed to reach one megabyte.
seen = set()
ordered = []

def add_sentence(s):
    if not s.endswith("."):
        s += "."
    if s in seen:
        return 0
    seen.add(s)
    ordered.append(s)
    return len(s) + 1

for s in DEFS:
    add_sentence(s)

# Put the most meaningful animal, human, and object relations before
# the long list of simple contrasts.  This keeps the first megabyte
# focused on a readable ontology instead of exhausting it with
# sentences such as "a hill is not a lake".
def fact_priority(s):
    if (" can see " in s or " can hear " in s or " can smell " in s
            or " can touch " in s or " can eat " in s or " can drink " in s):
        return 0
    if " can " in s:
        return 1
    if " has " in s:
        return 2
    if s.startswith("not every ") or s.startswith("not all "):
        return 3
    if " is a kind of " in s or " is an " in s or " is a " in s:
        return 3
    return 4

FACTS = sorted(FACTS, key=fact_priority)

for s in FACTS:
    add_sentence(s)

# If the base ontology is not yet large enough, combine two true
# sentences about the same subject or the same predicate.  A
# conjunction of true sentences is true.
if sum(len(s) + 1 for s in ordered) < TARGET:
    from collections import defaultdict
    import itertools

    by_subject = defaultdict(list)
    by_predicate = defaultdict(list)
    for f in FACTS:
        words = f.split()
        markers = ("is", "are", "can", "cannot", "has", "have", "means")
        key = None
        for i, w in enumerate(words):
            if w in markers:
                key = " ".join(words[:i])
                break
        if not key:
            continue
        by_subject[key].append(f)
        n = len(key.split())
        pred = " ".join(words[n:])
        if pred:
            by_predicate[pred].append(f)

    groups = list(by_subject.values()) + list(by_predicate.values())
    random.seed(12345)
    for g in groups:
        random.shuffle(g)
    random.shuffle(groups)

    templates = [
        lambda a, b: a[:-1] + ", and " + b,
        lambda a, b: a[:-1] + ", and also " + b,
        lambda a, b: a[:-1] + ", and " + b[:-1] + ", and both are true.",
        lambda a, b: a[:-1] + ", and " + b[:-1] + ", and that is a fact.",
        lambda a, b: a[:-1] + ", and " + b[:-1] + ", and this is true.",
    ]

    iters = [itertools.combinations(g, 2) for g in groups if len(g) > 1]
    random.shuffle(iters)
    active = iters
    ti = 0
    size = sum(len(s) + 1 for s in ordered)
    while size < TARGET and active:
        next_active = []
        for it in active:
            try:
                a, b = next(it)
            except StopIteration:
                continue
            s = templates[ti % len(templates)](a, b)
            ti += 1
            got = add_sentence(s)
            if got:
                size += got
                if size >= TARGET:
                    break
            next_active.append(it)
        active = next_active

text = " ".join(ordered)
# trim to a sentence boundary at or just below the target
if len(text) > TARGET:
    cut = text.rfind(".", 0, TARGET)
    if cut != -1:
        text = text[:cut + 1]

# only lowercase letters, spaces, commas, dots are allowed
allowed = set("abcdefghijklmnopqrstuvwxyz .,")
bad = sorted(set(text) - allowed)
if bad:
    raise SystemExit("bad characters: " + repr(bad))

with open("/workspace/world.txt", "w", encoding="ascii") as f:
    for start in range(0, len(text), 65536):
        f.write(text[start:start + 65536])

print("bytes", len(text))
print("unique sentences", len(ordered))
print("unique words", len(set(text.split())))
print("sample:", text[:700])
