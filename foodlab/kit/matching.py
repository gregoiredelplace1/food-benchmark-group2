"""Free-text food-name matching for ingredient-level F1 (standard library only).

Two names refer to the same component when, after normalisation, either
  (1) they are identical, or
  (2) one name's words are all contained in the other's and both have the same head
      noun (the last word), e.g. "rice" ~ "white rice", "chicken" ~ "grilled chicken
      breast", "red onion" ~ "onions"; but "brown rice" !~ "white rice" and
      "olive" !~ "olive oil"; listed modifiers that change the food block a match
      ("peanut butter" !~ "butter", "sweet potato" !~ "potato"), or
  (2b) one is a generic term covering the other ("berries" ~ "strawberries",
      "herbs" ~ "parsley", "fish" ~ "salmon"), or
  (3) they differ only by a small spelling error (character similarity >= 0.92 and
      the same first letter), e.g. "brocoli" ~ "broccoli".

Normalisation: lower case; British/US and common synonyms mapped to one form
("aubergine" -> "eggplant", "scallion" -> "green onion"); plurals made singular;
preparation and cut words removed ("cooked", "sliced", "breast", "fillet"), because
identification is about WHICH food is on the plate, not how it was cut or cooked.
Words that change the food ("fried rice", "sweet potato", "brown rice") are kept.

Each true component is known by its benchmark name and its original source name
(aliases). Each meal's predicted and true names are paired one-to-one: identical
names first, then a maximum bipartite matching on the rules above, so one true
component can be matched only once.
"""
import difflib
import re
import unicodedata

PHRASE_SYNONYMS = {
    "grape tomato": "cherry tomato", "spring mix": "mixed green", "salad green": "mixed green",
    "mixed salad green": "mixed green", "baby spinach": "spinach", "baby carrot": "carrot",
    "sweet pepper": "bell pepper", "red pepper": "bell pepper", "green pepper": "bell pepper",
    "yellow pepper": "bell pepper", "black pepper": "pepper", "ground pepper": "pepper",
    "extra virgin olive oil": "olive oil", "evoo": "olive oil", "hard boiled egg": "boiled egg",
    "soft boiled egg": "boiled egg", "sunny side up egg": "fried egg", "spring onion": "green onion",
    "garbanzo bean": "chickpea", "romaine": "romaine lettuce", "french fry": "french fries",
    "ground meat": "ground beef", "minced beef": "ground beef", "beef mince": "ground beef",
    "jacket potato": "potato", "heavy cream": "cream",
    "whipping cream": "cream", "sour cream": "sour cream", "greek yoghurt": "greek yogurt",
    "corn on the cob": "corn", "sweetcorn": "corn", "sweet corn": "corn", "maize": "corn",
    "rocket": "arugula", "coriander": "cilantro", "courgette": "zucchini", "aubergine": "eggplant",
    "capsicum": "bell pepper", "prawn": "shrimp", "scallion": "green onion", "yoghurt": "yogurt",
    "chilli": "chili", "catsup": "ketchup", "mayo": "mayonnaise", "beetroot": "beet",
    "swede": "rutabaga", "mangetout": "snow pea", "rapeseed oil": "canola oil",
    "yam": "sweet potato", "vinaigrette dressing": "vinaigrette", "pico de gallo": "salsa",
    "salsa verde": "green salsa", "beef steak": "steak", "sirloin": "steak", "ribeye": "steak",
}
# generic terms (often used in ground truth) and the specific foods they cover
GENERIC = {
    "berry": {"strawberry", "blueberry", "raspberry", "blackberry", "cranberry", "gooseberry", "boysenberry"},
    "herb": {"parsley", "thyme", "basil", "cilantro", "rosemary", "oregano", "dill", "mint", "chive", "sage",
             "tarragon"},
    "fish": {"salmon", "cod", "tuna", "tilapia", "trout", "halibut", "haddock", "pollock", "mackerel",
             "sardine", "sea bass", "white fish", "snapper", "catfish"},
    "meat": {"beef", "pork", "lamb", "veal", "steak", "chicken", "turkey", "ham", "ground beef"},
    "beef": {"steak", "brisket", "roast beef", "corned beef"},
    "nut": {"almond", "walnut", "pecan", "cashew", "hazelnut", "pistachio", "peanut", "macadamia"},
    "melon": {"cantaloupe", "honeydew", "watermelon", "honeydew melon"},
    "dressing": {"vinaigrette", "ranch", "mayonnaise"},
    "pasta": {"spaghetti", "linguine", "penne", "fusilli", "macaroni", "tagliatelle", "fettuccine", "rigatoni",
              "farfalle", "pappardelle", "ditalini", "orzo"},
    "nut": {"almond", "walnut", "pecan", "cashew", "hazelnut", "pistachio", "peanut", "macadamia"},
    "squash": {"zucchini", "butternut squash", "pumpkin"},
    "green": {"lettuce", "spinach", "arugula", "kale", "romaine lettuce", "chard", "mixed green"},
    "mixed green": {"lettuce", "spinach", "arugula", "romaine lettuce", "spring mix"},
}
# words removed before matching: preparation, cut, size and serving words
DROP = set("""fresh raw cooked boiled steamed grilled roasted baked sauteed seared poached braised stewed
toasted chopped sliced diced shredded minced cubed julienned grated halved quartered whole large small
medium mini piece pieces slice slices strip strips cube cubes chunk chunks portion serving side cup cups
of with a an the some plain organic homemade fresh-cut breast thigh thighs leg legs drumstick wing wings
fillet filet loin tenderloin cutlet chop floret florets leaf leaves stalk stalks spear spears wedge
wedges link links patty patties topping garnish sprinkle drizzle dash pinch""".split())
# head nouns whose meaning changes with these modifiers ("peanut butter" is not "butter")
DIFFERENT_FOOD = {
    "butter": {"peanut", "almond", "nut", "cashew", "apple", "cocoa", "sunflower"},
    "potato": {"sweet"}, "fries": {"sweet"},
    "bean": {"green", "string", "runner", "french", "coffee", "jelly", "vanilla"},
    "cream": {"sour", "ice", "whipped", "coconut"}, "cheese": {"cream", "cottage"},
    "milk": {"almond", "coconut", "soy", "oat", "rice", "condensed"},
    "pepper": {"bell", "chili", "jalapeno", "banana", "sweet"},
    "pea": {"snow", "chick", "sugar", "snap"}, "cake": {"rice", "crab", "fish"},
    "roll": {"egg", "spring", "sushi", "salmon", "beef"}, "bread": {"corn"},
    "salad": {"fruit", "egg", "tuna", "potato", "pasta", "chicken", "macaroni", "crab", "seaweed"},
    "juice": {"lemon", "lime"}, "water": {"coconut"}, "oil": {"chili"},
    "sauce": {"soy", "fish", "hot", "chili"}, "soup": {"miso"},
}
IRREGULAR = {"tomatoes": "tomato", "potatoes": "potato", "leaves": "leaf", "berries": "berry",
             "cherries": "cherry", "anchovies": "anchovy", "radishes": "radish", "peaches": "peach",
             "mangoes": "mango", "dishes": "dish", "sandwiches": "sandwich", "olives": "olive",
             "chives": "chive", "grapes": "grape", "fries": "fries", "hummus": "hummus", "couscous": "couscous",
             "asparagus": "asparagus", "molasses": "molasses", "swiss": "swiss", "brussels": "brussels",
             "greens": "green", "oats": "oat", "lentils": "lentil", "noodles": "noodle"}


def singular(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def normalise(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^a-z ]", " ", s)
    words = [singular(w) for w in s.split()]
    s = " ".join(words)
    for _ in range(3):                                  # repeat until stable ("sirloin" -> "beef steak" -> "steak")
        before = s
        for a, b in sorted(PHRASE_SYNONYMS.items(), key=lambda kv: -len(kv[0])):
            if not (a in b and re.search(r"\b%s\b" % re.escape(b), s)):   # do not re-apply ("romaine lettuce")
                s = re.sub(r"\b%s\b" % re.escape(a), b, s)
        if s == before:
            break
    words = [w for w in s.split() if w not in DROP]
    words = [w for i, w in enumerate(words) if i == 0 or w != words[i - 1]]
    return " ".join(words) if words else s.strip()


def same_food(a, b):
    """a, b: normalised names."""
    if not a or not b:
        return False
    if a == b:
        return True
    if b in GENERIC.get(a, ()) or a in GENERIC.get(b, ()):
        return True
    ta, tb = a.split(), b.split()
    if "and" in ta + tb:                       # a dish name ("pizza with mushroom and onion")
        return False
    if ta[-1] == tb[-1] and (set(ta) <= set(tb) or set(tb) <= set(ta)):
        extra = set(ta) ^ set(tb)
        return not (extra & DIFFERENT_FOOD.get(ta[-1], set()))
    return a[0] == b[0] and difflib.SequenceMatcher(None, a, b).ratio() >= 0.92


def _pairs(true_keys, pred_keys, aliases):
    """Maximum one-to-one matching; identical names are paired first."""
    t, p = sorted(true_keys), sorted(pred_keys)
    pairs, used_t, used_p = [], set(), set()
    for a in t:                                   # 1. exact matches (name or alias)
        for b in p:
            if b not in used_p and (b == a or b in aliases.get(a, ())):
                pairs.append((a, b)); used_t.add(a); used_p.add(b)
                break
    t = [a for a in t if a not in used_t]
    p = [b for b in p if b not in used_p]
    adj = [[j for j, q in enumerate(p) if any(same_food(q, x) for x in {s} | set(aliases.get(s, ())))]
           for s in t]
    owner = [-1] * len(p)

    def augment(i, seen):
        for j in adj[i]:
            if j not in seen:
                seen.add(j)
                if owner[j] == -1 or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(t)):                       # 2. rule-based matches
        augment(i, set())
    return pairs + [(t[owner[j]], p[j]) for j in range(len(p)) if owner[j] != -1]


def pairs_from_keys(true_keys, pred_keys, aliases=None):
    """Like matched_pairs, but true_keys / pred_keys are ALREADY normalised names (they
    are returned unchanged, so callers can use them as dict keys). aliases: raw names."""
    al = {}
    for k, vs in (aliases or {}).items():
        al.setdefault(normalise(k), set()).update(normalise(v) for v in vs)
    return _pairs(set(true_keys) - {""}, set(pred_keys) - {""}, al)


def matched_pairs(true_names, pred_names, aliases=None):
    """true_names, pred_names: raw names. aliases: {true raw name: [other raw names for it]}.
    Returns matched (true, predicted) pairs of normalised names."""
    al = {}
    for k, vs in (aliases or {}).items():
        al.setdefault(normalise(k), set()).update(normalise(v) for v in vs)
    t = {normalise(x) for x in true_names} - {""}
    p = {normalise(x) for x in pred_names} - {""}
    return _pairs(t, p, al)


def match_count(true_names, pred_names, aliases=None):
    """(tp, n_true, n_pred) after de-duplicating normalised names."""
    t = {normalise(x) for x in true_names} - {""}
    p = {normalise(x) for x in pred_names} - {""}
    return len(matched_pairs(true_names, pred_names, aliases)), len(t), len(p)
