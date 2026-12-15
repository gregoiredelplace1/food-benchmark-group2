"""All prompts we used, written out in full (exactly the text sent to the model).

Keep the text byte-identical: the disk cache (cache/calls/) is keyed on the exact prompt text.
All prompts except plain and portion ask for grams AND carbohydrates per food.
In our logs and in outputs/experiments/gepa_state.json: handwritten = test2_glucides, gepa_it11 = it11_glucides,
gepa_it05 = it05_glucides, gepa_it11_carb_density = prompt_opti, handwritten_oil = test3, dspy_gepa = gepa_grand.
"""

PROMPTS = {

    # Baseline with no hint at all (GEPA starting prompt).
    "plain": (
        'List every food ingredient visible in this meal photo with its estimated weight in grams. '
        'Answer only with JSON: {"food name": grams, ...}'
    ),

    # Typical portion sizes only (GEPA starting prompt).
    "portion": (
        'List every food ingredient visible in this meal photo with its estimated weight in grams. '
        'Most items weigh 20 to 150 g and a whole meal rarely exceeds 400 g. '
        'Answer only with JSON: {"food name": grams, ...}'
    ),

    # Hand-written prompt ('test2'): look item by item, add likely hidden ingredients, name ingredients not dishes.
    # 100 local held-out meals, Flash-Lite: meal score 0.670. Also used for the Flash-Lite carbs of method 4.
    "handwritten": (
        'Then look at each separate food on the plate one by one. '
        'List every food ingredient in this meal photo with its estimated weight in grams. '
        'Based on the kind of dish, also list the ingredients that are probably present but hard to see, such as olive oil, salt, pepper, vinegar, garlic or onion, with small weights (1-10 g). '
        'Give the names of the individual ingredients, not the name of the dish (e.g. lettuce, cucumber, tomato instead of salad). '
        'For each food, also estimate its carbohydrate content in grams. '
        'Answer only with JSON: {"food name": {"grams": <number>, "carbs_g": <number>}, ...}'
    ),

    # Like the hand-written prompt, but only cooking oil as hidden ingredient (GEPA starting prompt).
    "handwritten_oil": (
        'Look at each separate food on the plate one by one. '
        'List every food ingredient in this meal photo with its estimated weight in grams. '
        'Give the names of the individual ingredients, not the name of the dish (e.g. lettuce, cucumber, tomato instead of salad). '
        'If the food looks cooked or dressed, also list the cooking oil (e.g. olive oil) with a small weight (5-10 g). '
        'Answer only with JSON: {"food name": grams, ...}'
    ),

    # Found by an earlier DSPy GEPA run on 100 + 100 meals (GEPA starting prompt).
    "dspy_gepa": (
        'Look at each separate food on the plate one by one. '
        'List every individual food item visible on the plate with its estimated weight in grams (give names of individual items/ingredients rather than overall dish names). '
        'Do not guess or list invisible/implied hidden ingredients such as cooking oils, salt, pepper, vinegar, or underlying components if they are not clearly visible on the plate. '
        'Answer only with JSON: {"food name": grams, ...}'
    ),

    # Found by GEPA with memory (gepa_prompt_optimization.py, iteration 11). USED IN METHODS 1-4.
    # 60 GEPA validation meals: 0.703 | 100 local held-out meals (never seen by GEPA): 0.703 (test2: 0.670).
    "gepa_it11": (
        'Look closely at each separate food in this photo one by one, checking mixed piles and salads, plus drinks, sauces, toppings, and items underneath. '
        "List every edible ingredient with its weight in grams, using one simple standard name (never 'and' or 'or'). "
        "Name individual ingredients, not dishes or generic labels like 'salad' or 'meat' (e.g., lettuce, cucumber, tomato), without splitting baked, prepared, or sauce items into flour or dough. "
        'On overhead cafeteria plates with cooked or dressed savory dishes, list likely unseen ingredients (1-10 g): olive oil, salt, pepper, garlic, and onion for cooked dishes, plus vinegar for dressed salads. '
        'Never list unseen seasonings or oils for home photos, plain raw produce, or single plain items. '
        'Estimate weight from volume and density: large overhead plates flatten depth, so dense, juicy, or heaped foods weigh much more than they look; keep leafy greens light; avoid overestimating close-up home portions. '
        'For each food, also estimate its carbohydrate content in grams. '
        'Answer only with JSON: {"food name": {"grams": <number>, "carbs_g": <number>}, ...}'
    ),

    # Best GEPA prompt on its own 60 validation meals (0.747) but worse on the 100 local held-out meals (0.687):
    # not used (winner's curse: it11 was kept).
    "gepa_it05": (
        'Look closely at each separate food in this meal photo one by one, checking inside mixed piles and salads, plus drinks, sauces, toppings, and items underneath. '
        "List every edible ingredient with its estimated weight in grams, using one simple standard name per item (never 'and' or 'or'). "
        "Name individual ingredients, not dishes or generic labels like 'salad' or 'meat' (e.g., lettuce, cucumber, tomato, not salad), without splitting baked, prepared, or sauce items into flour or dough. "
        'On overhead cafeteria plates with cooked or dressed savory dishes, list likely unseen ingredients (1-10 g): olive oil, salt, pepper, garlic, and onion for cooked dishes, plus vinegar for dressed salads. '
        'Never list unseen seasonings or oils for home meal photos, plain raw produce, or single plain items. '
        'Estimate weight from area, depth, and density: photos flatten depth, so avoid underestimating dense, moist, juicy, or heaped foods; keep leafy greens light. '
        'For each food, also estimate its carbohydrate content in grams. '
        'Answer only with JSON: {"food name": {"grams": <number>, "carbs_g": <number>}, ...}'
    ),

    # it11 + carbohydrate values per 100 g + hidden carb sources + kitchen-scale hint. Only used for an early test
    # submission (fig. 6); carbs are computed by the code as grams x carbs_per_100g / 100.
    "gepa_it11_carb_density": (
        'Look closely at each separate food in this photo one by one, checking mixed piles and salads, plus drinks, sauces, toppings, and items underneath. '
        "List every edible ingredient with its weight in grams, using one simple standard name (never 'and' or 'or'). "
        "Name individual ingredients, not dishes or generic labels like 'salad' or 'meat' (e.g., lettuce, cucumber, tomato), without splitting baked, prepared, or sauce items into flour or dough. "
        'On overhead cafeteria plates with cooked or dressed savory dishes, list likely unseen ingredients (1-10 g): olive oil, salt, pepper, garlic, and onion for cooked dishes, plus vinegar for dressed salads. '
        'Never list unseen seasonings or oils for home photos, plain raw produce, or single plain items. '
        'Estimate weight from volume and density: large overhead plates flatten depth, so dense, juicy, or heaped foods weigh much more than they look; keep leafy greens light; avoid overestimating close-up home portions. '
        'If the photo shows a dish being built on a kitchen scale, list only what is on the dish now; if the scale display is readable, it shows the weight of the food on the dish (the empty dish was tared), so make your grams add up to it. '
        'For each food, decide first whether a starchy food is cooked or dry/raw, then give its carbohydrate content per 100 g, using typical values: cooked pasta/noodles/orzo ~30 g, cooked rice ~28 g, bread ~45-50 g, dry oats/muesli/granola ~60-65 g, cooked porridge ~12 g, potatoes ~17 g, cooked lentils/beans ~20 g, banana ~23 g, other fresh fruit ~10-15 g, plain yogurt ~4-6 g, honey/jam ~75 g, vegetables ~3-8 g, meat/fish/eggs/cheese ~0-2 g. '
        'Do not forget hidden carbohydrate sources: sweet sauces and dressings, honey, jam, granola, dried fruit, breading, juice and other drinks. '
        'Answer only with JSON: {"food name": {"grams": <number>, "carbs_per_100g": <number>}, ...}'
    ),
}
