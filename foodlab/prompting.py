"""The Task 1 prompt as a DSPy program, shared by notebooks 1 and 2.

Notebook 1 defines the same signature in the open, step by step. Notebook 2 imports it from
here so that both notebooks send exactly the same prompt (and therefore share cached answers).
"""
import dspy

from .scoring import parse_ingredients
from .vlm import as_dspy_lm


class MealToIngredients(dspy.Signature):
    """List the food ingredients in the meal photo and estimate the weight of each in grams."""

    photo: dspy.Image = dspy.InputField()
    ingredients: dict[str, float] = dspy.OutputField(desc="ingredient name -> estimated grams")


def answer_of(pred):
    """The {name: grams} dictionary of a DSPy prediction."""
    return parse_ingredients(pred.ingredients if isinstance(pred.ingredients, dict) else str(pred.ingredients))


def first_pass(vlm, bench, ids, program=None):
    """Ask the VLM for ingredients and grams of some meals -> {meal_id: {name: grams}}.

    program=None uses the baseline prompt (the docstring above). Pass the path of a program saved
    by notebook 1 (its instruction and, if any, its few-shot examples) to use that instead.
    A failed call counts as an empty answer.
    """
    out, path = {}, program
    program = dspy.Predict(MealToIngredients)
    if path:
        program.load(path)
    with dspy.context(lm=as_dspy_lm(vlm)):
        for m in ids:
            try:
                out[m] = answer_of(program(photo=dspy.Image.from_path(bench.image(m))))
            except Exception:
                out[m] = {}
    return out
