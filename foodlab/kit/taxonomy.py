"""Course food-group taxonomy and canonical ingredient vocabulary.

Every ground-truth ingredient name is mapped to
  canonical : a label in the fixed vocabulary students choose `component` from
  food_group: one of FOOD_GROUPS
Rules are applied in order; the first match wins. Run this file to print the
mapping for review.
"""
import re

# group key -> (description, counts toward vegetable-and-fruit share)
FOOD_GROUPS = {
    # vegetables and fruit (Swiss plate: two fifths)
    "leafy_greens":           ("Lettuce, spinach, kale, arugula, chard, bok choy, salad greens", True),
    "cruciferous_vegetables": ("Broccoli, cauliflower, cabbage, Brussels sprouts", True),
    "alliums":                ("Onion, garlic, shallot, leek, green onion, chive", True),
    "mushrooms":              ("All edible mushrooms", True),
    "other_vegetables":       ("Tomato, carrot, pepper, cucumber, zucchini, squash, eggplant, beans in pod, etc.", True),
    "mixed_salads":           ("Composite salads served as one item (garden salad, Caesar salad)", True),
    "fruit":                  ("Fresh or frozen fruit, berries, melon", True),
    "dried_fruit":            ("Raisins, dates, dried cranberries, dried apricots", True),
    # starchy foods (two fifths)
    "grains_starches":        ("Refined grains: white rice, pasta, noodles, white bread, tortillas, couscous", False),
    "whole_grains":           ("Brown or wild rice, quinoa, oats, bulgur, millet, barley, whole-grain bread", False),
    "potatoes_starchy_veg":   ("Potatoes, sweet potatoes, yam, corn, plantain, taro", False),
    "breakfast_cereals":      ("Granola, cornflakes, ready-to-eat cereals", False),
    # protein foods (one fifth)
    "poultry":                ("Chicken, turkey (unprocessed)", False),
    "red_meat":               ("Beef, pork, lamb, veal (unprocessed)", False),
    "processed_meat":         ("Bacon, sausage, ham, salami, hot dog, deli meats", False),
    "fish_seafood":           ("Fish, shellfish, sushi fish", False),
    "eggs":                   ("Eggs in any preparation", False),
    "legumes_soy":            ("Beans, lentils, chickpeas, peas, edamame, tofu, tempeh, hummus", False),
    "nuts_seeds":             ("Nuts, seeds, nut butters", False),
    # dairy
    "milk_yogurt":            ("Milk, yogurt, kefir, plant milks", False),
    "cheese":                 ("All cheeses", False),
    # fats, sauces, seasonings
    "fats_oils":              ("Oils, butter, cream, sour cream, cream cheese", False),
    "sauces_dressings":       ("Dressings, mayonnaise, ketchup, salsa, gravy, soy sauce, pesto", False),
    "herbs_spices_condiments": ("Salt, pepper, herbs, spices, vinegar, lemon/lime juice, mustard", False),
    # discretionary
    "sugars_sweeteners":      ("Sugar, honey, syrup, jam", False),
    "sweets_desserts":        ("Cakes, cookies, pastries, chocolate, ice cream", False),
    "savory_snacks":          ("Chips, crackers, pretzels, croutons", False),
    # beverages (excluded from the plate-share denominator)
    "water_unsweetened_drinks": ("Water, coffee, tea, diet soda", False),
    "fruit_juice":            ("100% fruit juice", False),
    "sweet_drinks_juices":    ("Soda, lemonade, smoothies, sweetened milk drinks", False),
    # composite foods
    "pizza_sandwiches":       ("Pizza, burgers, sandwiches, burritos, tacos, hot dogs as one item", False),
    "mixed_dishes":           ("Curries, casseroles, pasta dishes, fried rice, dumplings, stews", False),
    "soups_broths":           ("Soups and broths", False),
}
BEVERAGE_GROUPS = {"water_unsweetened_drinks", "sweet_drinks_juices", "fruit_juice"}
VEG_FRUIT_GROUPS = {g for g, (_, vf) in FOOD_GROUPS.items() if vf}
UNSCORED_LABELS = {"deprecated"}   # label errors in the source data

# --- canonical vocabulary: explicit merges (after plural/variant normalisation) ----
CANONICAL = {
    "apples": "apple", "green apple": "apple",
    "baby carrots": "carrot", "carrots": "carrot", "roasted carrots": "carrot",
    "baby potatoes": "potato", "potatoes": "potato", "diced potatoes": "potato", "baked potato": "potato",
    "premium hashbrown potatoes": "hash browns", "hash brown": "hash browns",
    "banana with peel": "banana",
    "basil fresh": "basil", "basil leaves": "basil",
    "beef raw": "beef", "roast beef": "beef", "shredded beef": "beef", "grilled steak": "steak",
    "beetroot": "beets", "beet salad": "beets", "beetroot salad": "beets",
    "bell peppers": "bell pepper", "red bell pepper": "bell pepper", "green bell pepper": "bell pepper",
    "yellow bell pepper": "bell pepper", "green pepper": "bell pepper", "green peppers": "bell pepper",
    "red peppers": "bell pepper", "peppers": "bell pepper",
    "black pepper": "pepper",
    "black olive": "olives", "black olives": "olives", "green olive": "olives", "green olives": "olives",
    "kalamata olives": "olives",
    "blackberry": "blackberries", "raspberry": "raspberries", "strawberry": "strawberries",
    "mixed berries": "berries",
    "black grapes": "grapes", "green grape": "grapes", "green grapes": "grapes", "red grapes": "grapes",
    "boiled egg": "boiled egg", "hard boiled egg": "boiled egg", "soft boiled egg": "boiled egg",
    "egg": "egg", "eggs": "egg", "fried eggs": "fried egg", "poached eggs": "poached egg",
    "egg whites": "egg white", "liquid egg white": "egg white",
    "omelets": "omelet", "omelette": "omelet",
    "boneless skinless chicken breast": "chicken breast", "grilled chicken breast": "chicken breast",
    "grilled chicken": "chicken", "grilled chicken leg": "chicken", "grilled chicken thigh": "chicken thigh",
    "chicken thighs": "chicken thigh", "chicken leg": "chicken", "chicken drumstick": "chicken",
    "chicken wings": "chicken wing", "roasted chicken wing": "chicken wing",
    "shredded chicken": "chicken",
    "fried chicken breast": "fried chicken", "breaded chicken": "fried chicken", "chicken tenders": "fried chicken",
    "brown bread": "whole wheat bread", "whole grain bread": "whole wheat bread", "multigrain bread": "whole wheat bread",
    "wheat bread": "whole wheat bread", "whole wheat toast": "whole wheat bread",
    "white toast": "white bread", "toast": "white bread", "texas toast": "white bread",
    "bagels": "bagel", "bread roll": "bread roll", "bun": "bun", "burger bun": "bun", "hamburger bun": "bun",
    "slider bun": "bun", "brioche bun": "bun", "hot dog bun": "bun", "hoagie roll": "bread roll", "sub roll": "bread roll",
    "cheddar": "cheddar cheese", "shredded cheddar cheese": "cheddar cheese",
    "mozzarella": "mozzarella cheese", "cheese cubes": "cheese", "shredded cheese": "cheese", "string cheese": "cheese",
    "swiss cheese": "swiss cheese", "shredded swiss cheese": "swiss cheese",
    "cherry tomato": "cherry tomatoes", "tomatoes": "tomato",
    "chili peppers": "chili pepper", "red chili": "chili pepper", "green chili peppers": "chili pepper",
    "jalapeno": "jalapenos", "pickled jalapenos": "jalapenos",
    "chive": "chives",
    "cashew nuts": "cashews", "chopped walnuts": "walnuts", "hazelnut": "hazelnuts", "salted almond": "almonds",
    "chia seed": "chia seeds", "flaxseed": "flax seeds",
    "coffee with cream": "coffee", "coffee with milk": "coffee", "black coffee": "coffee",
    "cold brew coffee": "coffee", "iced coffee": "coffee",
    "black tea": "tea", "green tea": "tea", "tea with milk": "tea", "iced tea": "tea",
    "diet coke": "diet soda", "tap water": "water", "sparkling water": "water", "flavored water": "water",
    "cucumbers": "cucumber",
    "dried cranberry": "dried cranberries", "date": "dates", "fig": "figs",
    "dumpling": "dumplings", "pork dumpling": "dumplings", "shrimp dumpling": "dumplings", "vegetable dumpling": "dumplings",
    "extra virgin olive oil": "olive oil",
    "fried potatoes": "fried potatoes", "potato wedges": "fried potatoes", "smashed potatoes": "potato",
    "curly fries": "french fries", "waffle fries": "french fries",
    "green onion": "green onions", "onion": "onions", "white onions": "onions", "onion cooked": "onions",
    "red onion": "red onion", "caramelized onions": "onions", "grilled onions": "onions",
    "honeydew": "honeydew melon", "honeydew melons": "honeydew melon", "melon": "honeydew melon",
    "hushpuppy": "hush puppy",
    "jams": "jam", "strawberry jam": "jam", "marmalade": "jam",
    "lentil": "lentils",
    "mandarin orange": "mandarin oranges", "orange with peel": "orange",
    "mangos": "mango",
    "meatball": "meatballs", "beef meatballs": "meatballs",
    "mixed salad greens": "mixed greens", "salad greens": "mixed greens", "salad mix": "mixed greens", "greens": "mixed greens",
    "lettuce salad": "lettuce",
    "mushroom": "mushrooms", "sauteed mushrooms": "mushrooms", "enoki mushrooms": "mushrooms",
    "pears": "pear",
    "penne pasta": "pasta", "spaghetti pasta": "spaghetti", "pappardelle pasta": "pasta", "ditalini pasta": "pasta",
    "linguine": "pasta", "tagliatelle": "pasta", "macaroni": "pasta",
    "pesto sauce": "pesto",
    "pickle": "pickles",
    "poached egg": "poached egg",
    "radish": "radishes",
    "red kidney beans": "kidney beans",
    "sausage link": "sausage", "sausage links": "sausage", "breakfast sausage": "sausage",
    "sausage patty": "sausage", "hot dog sausage": "hot dog",
    "sea salt": "salt",
    "spinach cooked": "spinach", "spinach raw": "spinach",
    "sweet potatoes": "sweet potato",
    "tomato salsa": "salsa", "pico de gallo": "salsa",
    "tzatziki sauce": "tzatziki", "cucumber sauce": "tzatziki", "yogurt sauce": "tzatziki",
    "tahini sauce": "tahini",
    "vegetable": "mixed vegetables", "vegetables": "mixed vegetables", "steamed vegetables": "mixed vegetables",
    "grilled vegetables": "mixed vegetables", "roasted vegetables": "mixed vegetables", "stir fried vegetables": "mixed vegetables",
    "vanilla yogurt": "yogurt", "light yogurt": "yogurt", "non fat vanilla yogurt": "yogurt",
    "raspberry lemonade layered greek yogurt": "greek yogurt",
    "whole milk": "milk",
    "wine": "wine", "white wine": "wine",
    "sugar in the raw turbinado cane sugar": "sugar", "raw sugar": "sugar", "brown sugar": "sugar",
    "powdered sugar": "sugar",
    "sugar syrup": "syrup", "honey syrup": "honey", "sugar free syrup": "syrup",
    "salad dressing": "salad dressing", "dressing": "salad dressing", "oil dressing": "salad dressing",
    "chili flakes": "chili flakes", "red pepper flakes": "chili flakes",
    "spices": "spices", "seasoning": "spices", "herb": "herbs",
    "roasted asparagus": "asparagus", "roasted brussels sprouts": "brussels sprouts",
    "roasted butternut squash": "squash", "yellow squash": "squash", "chayote squash": "chayote",
    "roasted cabbage": "cabbage", "green cabbage": "cabbage",
    "grilled salmon": "salmon",
    "ground meat": "ground beef",
    "turkey meat": "turkey", "deli turkey breast": "deli turkey",
    "hamburger patty": "beef patty",
    "frosting": "frosting", "sprinkles": "sprinkles",
    "crepes": "crepe",
    "cookies": "cookies", "cracker": "crackers", "saltine crackers": "crackers",
    "green peas": "peas",
    "noodles": "noodles", "egg noodles": "noodles", "fried noodles": "noodles",
    "basmati rice": "white rice", "arborio rice": "white rice", "rice": "white rice", "country rice": "white rice",
    "yellow rice": "white rice",
    "spinach salad": "spinach",
    "lime": "lime", "lemon": "lemon",
    "orange juice": "orange juice", "grapefruit juice": "grapefruit juice",
    "pumpkin": "pumpkin",
    "white beans": "white beans", "mixed beans": "beans",
    "chili": "chili pepper", "pomegranate seeds": "pomegranate",
}

# --- explicit food-group exceptions (checked before RULES) ----
GROUP_OVERRIDE = {
    "green beans": "other_vegetables", "snow peas": "other_vegetables", "bean sprouts": "other_vegetables",
    "sun dried tomatoes": "other_vegetables", "taro leaves": "leafy_greens", "mentaiko": "fish_seafood",
    "peanut sauce": "sauces_dressings", "almond cake": "sweets_desserts", "blue cheese dressing": "sauces_dressings",
    "cheese sauce": "sauces_dressings", "cheese bread": "grains_starches", "broccoli with cheese": "mixed_dishes",
    "cream cheese": "fats_oils", "condensed milk": "sugars_sweeteners", "protein powder": "milk_yogurt",
    "empanada dough": "grains_starches", "pizza crust": "grains_starches", "pizza dough": "grains_starches",
    "spring roll wrapper": "grains_starches", "taco shells": "grains_starches", "tostada shell": "grains_starches",
    "enchilada sauce": "sauces_dressings", "gyro meat": "red_meat", "chilaquiles": "mixed_dishes",
    "curry paste": "sauces_dressings", "green curry paste": "sauces_dressings", "curry sauce": "sauces_dressings",
    "curry powder": "herbs_spices_condiments", "lemon juice": "herbs_spices_condiments",
    "wine": "herbs_spices_condiments", "apple cider": "herbs_spices_condiments", "white chocolate chips": "sweets_desserts",
    "graham cracker crust": "sweets_desserts", "crepe cake": "sweets_desserts",
    "tortilla chips": "savory_snacks", "potato chips": "savory_snacks", "corn tortilla": "grains_starches",
    "cornbread": "grains_starches", "cornbread muffin": "grains_starches", "cornmeal": "grains_starches",
    "grits": "grains_starches", "omelet": "eggs", "deprecated": "unknown",
    "fish sauce": "sauces_dressings", "oyster sauce": "sauces_dressings",
}

# --- food-group rules: (regex on canonical label, group). First match wins. ----
RULES = [
    (r"tiramisu|cheesecake|mousse|\btart\b|apple pie|cherry pie|pumpkin pie|pecan pie|eclair|\bmacarons?\b|baklava|"
     r"churro|crumble|cobbler|sorbet|gelato", "sweets_desserts"),
    (r"^(water|coffee|espresso|cappuccino|tea|diet soda|ice)$", "water_unsweetened_drinks"),
    (r"^(orange juice|grapefruit juice|pineapple juice|fruit juice|juice)$", "fruit_juice"),
    (r"^(soda|lemonade|smoothie|strawberry smoothie|strawberry milk|apple cider|wine)$", "sweet_drinks_juices"),
    (r"soup|broth|chili$", "soups_broths"),
    (r"pizza|burger|sandwich|burrito|taco|tamale|enchilada|hot dog$|kebab|gyro|empanada|wrap|quiche|pot pie|meat pie|"
     r"chilaquiles|tostada", "pizza_sandwiches"),
    (r"curry|casserole|lasagna|mac(aroni)? and cheese|macaroni salad|pasta salad|fried rice|pilaf|risotto|chow mein|"
     r"dumplings|egg roll|spring roll$|ravioli|tortellini|meatloaf|stew|stuffed|parmesan$|spaghetti with sauce|"
     r"shrimp pasta|salmon roll|sushi roll|spicy salmon roll|nigiri|succotash|mexican rice|spanish rice|"
     r"potato salad|tuna salad|egg salad|chicken salad|crab salad|curry chicken salad|crab cake|crab stuffing|"
     r"croquette|yorkshire|prawn toast|green bean casserole|white chicken chili|salisbury|cabbage casserole|"
     r"chicken fried steak|egg toast|french toast|toast with|bagel with|wheat toast with|omelet|tempura", "mixed_dishes"),
    (r"^(caesar salad|garden salad|greek salad|side salad|mixed salad|salad|coleslaw|broccoli slaw|seaweed salad|olive salad|fruit salad)$",
     "mixed_salads"),
    (r"bacon|sausage|ham$|salami|prosciutto|hot dog|deli turkey|corned beef|pepperoni|canadian|mentaiko", "processed_meat"),
    (r"chicken|turkey", "poultry"),
    (r"beef|steak|pork|lamb|veal|brisket|ribs|meatballs|ground beef|cooked meat|^meat$|liver", "red_meat"),
    (r"fish|salmon|tuna|cod|shrimp|crab|clams|lobster|sashimi|roe|imitation crab", "fish_seafood"),
    (r"\beggs?\b|egg white|tamago", "eggs"),
    (r"cheese|brie|camembert|feta|parmesan|ricotta|burrata|halloumi|havarti|cheddar|mozzarella", "cheese"),
    (r"milk$|yogurt|buttermilk|frozen yogurt", "milk_yogurt"),
    (r"^(olive oil|oil|vegetable oil|avocado oil|chili oil|butter|cream|heavy cream|sour cream|coconut cream|"
     r"whipped cream|cream cheese)$", "fats_oils"),
    (r"bean|lentil|chickpea|^peas$|black eyed|edamame|tofu|tempeh|hummus|soy patties|lupini|snow peas", "legumes_soy"),
    (r"almond|walnut|pecan|cashew|peanut|pistachio|hazelnut|macadamia|seeds|tahini|sesame seeds", "nuts_seeds"),
    (r"granola|cereal|cornflakes|cocoa puffs", "breakfast_cereals"),
    (r"brown rice|wild rice|black rice|quinoa|oat|bulgur|millet|barley|wheat berry|whole wheat|rye|pumpernickel|"
     r"buckwheat|grits", "whole_grains"),
    (r"potato|hash browns|tater tots|french fries|sweet potato|yam|corn|hominy|plantain|taro|cornmeal|cornbread", "potatoes_starchy_veg"),
    (r"rice|pasta|spaghetti|noodles|udon|ramen|vermicelli|couscous|bread|bagel|bun|roll$|baguette|tortilla|naan|pita|"
     r"flatbread|english muffin|crepe|dough|flour|breading|crust|pancake|waffles|biscuit|rice cake|rice paper|"
     r"phyllo|mochi|hush puppy|taco shells|pizza crust", "grains_starches"),
    (r"chips|crackers|croutons|pretzel|crispy noodles|wonton|tortilla strips|onion rings|fried onions|fried shallots", "savory_snacks"),
    (r"cake|cookie|brownie|chocolate|ice cream|pastry|croissant|donut|danish|biscotti|meringue|pie crust|"
     r"graham|marshmallow|frosting|sprinkles|lemon curd|lava|candy|batter|glaze|cherry topping|cones", "sweets_desserts"),
    (r"^(sugar|honey|syrup|jam|molasses|condensed milk)$", "sugars_sweeteners"),
    (r"dressing|vinaigrette|mayonnaise|ketchup|salsa|gravy|sauce|pesto|guacamole|tzatziki|relish|chutney|"
     r"hollandaise|honey mustard|curry paste|miso paste|tomato paste|alfredo|cocktail", "sauces_dressings"),
    (r"^(salt|pepper|vinegar|balsamic vinegar|lemon juice|mustard|basil|parsley|cilantro|thyme|rosemary|oregano|mint|"
     r"herbs|spices|cinnamon|curry powder|chili flakes|cocoa powder|ginger|seasoning|bread crumbs|nori|"
     r"protein powder|pickles|pepperoncini|banana peppers|capers)$", "herbs_spices_condiments"),
    (r"^(broccoli|cauliflower|cabbage|red cabbage|brussels sprouts|kimchi)$", "cruciferous_vegetables"),
    (r"lettuce|spinach|kale|arugula|chard|bok choy|mixed greens|romaine|collard|mustard greens|tatsoi|endive|"
     r"radicchio|taro leaves|alfalfa|sprouts$|microgreens|broccoli rabe|watercress", "leafy_greens"),
    (r"broccoli|cauliflower|cabbage|brussels|kimchi|bok", "cruciferous_vegetables"),
    (r"onion|garlic|shallot|leek|chives", "alliums"),
    (r"mushroom", "mushrooms"),
    (r"raisins|dates|figs|dried|prunes", "dried_fruit"),
    (r"apple|banana|berr|grape|melon|cantaloupe|watermelon|orange|mandarin|pineapple|mango|kiwi|peach|pear|plum|"
     r"cherries|apricot|papaya|guava|lychee|persimmon|passion|pomegranate|lemon$|lime$|avocado|fig", "fruit"),
    # --- extra keyword rules for free-text names (added for the evaluator's group mapper)
    (r"\bwith\b|fritter|potsticker|gyoza|stir fry|stir-fry|casserole|bowl$|stuffing|pad thai|paella|biryani|"
     r"curry|risotto|bibimbap|shakshuka|moussaka|ratatouille|goulash|tagine|falafel|samosa|pierogi|enchilada|"
     r"lo mein|dal\b|dhal|korma|masala|teriyaki|katsu|tempura|poke|sushi|onigiri|kebab|shawarma", "mixed_dishes"),
    (r"quesadilla|nacho|sub\b|wrap$|panini|toastie|bruschetta|focaccia", "pizza_sandwiches"),
    (r"stock$|bouillon|ramen soup|pho\b", "soups_broths"),
    (r"aioli|remoulade|sriracha|chutney|dip$|hot sauce|fish sauce|oyster sauce|hoisin", "sauces_dressings"),
    (r"pastrami|chorizo|pancetta|mortadella|bologna|jerky|spam", "processed_meat"),
    (r"farro|spelt|freekeh|teff|amaranth|sorghum|buckwheat|whole grain|bran\b|wholemeal", "whole_grains"),
    (r"bran flake|muesli|cheerios|corn flake", "breakfast_cereals"),
    (r"\bgrains?\b", "grains_starches"),
    (r"cassava|yuca|plantain|home fries|tater|gnocchi", "potatoes_starchy_veg"),
    (r"clementine|tangerine|calamansi|dragon fruit|kumquat|nectarine|starfruit|jackfruit|durian|\bfruit\b", "fruit"),
    (r"leafy green|\bgreens\b|frisee|watercress|escarole|microgreen|cress", "leafy_greens"),
    (r"nut butter|\bnut\b|\bnuts\b|chia|flax|hemp", "nuts_seeds"),
    (r"flavou?r|\bgum\b|pectin|extract|baking powder|baking soda|yeast|gelatin", "herbs_spices_condiments"),
    (r"herb|spice|powder$|seasoning|lemon juice|lime juice|juice concentrate", "herbs_spices_condiments"),
    (r"sauerkraut", "cruciferous_vegetables"),
    (r"cacao|cocoa nib|candy|gummy|toffee|fudge", "sweets_desserts"),
    (r"tomato|carrot|pepper|cucumber|zucchini|courgette|squash|eggplant|aubergine|celery|asparagus|artichoke|okra|"
     r"radish|beet|turnip|parsnip|snap pea|sugar snap|green bean|string bean|pumpkin|fennel|kohlrabi|rutabaga|"
     r"bamboo|lotus|water chestnut|jicama|heart of palm|palm heart|vegetable", "other_vegetables"),
    (r".*", "other_vegetables"),
]


def normalise(name):
    n = re.sub(r"\s+", " ", name.lower().strip())
    return CANONICAL.get(n, n)


def food_group(canonical, strict=False):
    """Food group of a (canonical) name. strict=True returns None instead of the
    catch-all group when no specific rule matches."""
    if canonical in GROUP_OVERRIDE:
        return GROUP_OVERRIDE[canonical]
    for pat, g in RULES:
        if re.search(pat, canonical):
            if strict and pat == r".*":
                return None
            return g
    raise AssertionError(canonical)


if __name__ == "__main__":
    import collections, glob, json, sys
    import pandas as pd
    src = sys.argv[1]
    df = pd.concat([pd.read_csv(f) for f in glob.glob(src + "/*/metadata.csv")])
    names = collections.Counter(k.lower().strip() for m in df.ingredient_masses_g for k in json.loads(m))
    by_group = collections.defaultdict(set)
    for n in names:
        c = normalise(n)
        by_group[food_group(c)].add(c)
    for g in list(FOOD_GROUPS) + ["unknown"]:
        print(f"\n## {g} ({len(by_group[g])}): " + ", ".join(sorted(by_group[g])))
    print("\nvocabulary size:", len({normalise(n) for n in names}))
