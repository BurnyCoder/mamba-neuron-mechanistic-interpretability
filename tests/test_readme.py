"""Tests for the README builder (`mamba_neurons.readme`).

Local explanation: the README is rendered from `docs/templates/README.template.md` with numbers read from the committed
`results/` files. These tests check the template engine, that spot-checked numbers equal their JSON source, that the
output examples follow the stated selection rule, and that the committed README.md is exactly what the builder
produces (so hand edits or stale numbers fail the suite).
Global context: no GPU and no model weights are needed; only results files, archived logs and the model config.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from mamba_neurons import readme

RES = Path("results/mamba-1.4b-hf")


def _load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def vals(settings):
    """All template values, computed once for the module."""
    return readme.values(settings)


def test_render_fills_placeholders():
    assert readme.render("a {{x}} b {{y}}", {"x": "1", "y": "2"}) == "a 1 b 2"


def test_render_rejects_missing_and_unused_keys():
    with pytest.raises(KeyError):
        readme.render("{{missing}}", {})
    with pytest.raises(ValueError):
        readme.render("no placeholders", {"unused": "1"}, strict=True)


def test_number_formatting_uses_unicode_minus_and_p_rules():
    assert readme.fmt(-0.031, 2) == "−0.03"
    assert readme.fmt(0.034, 3, sign=True) == "+0.034"
    assert readme.pfmt(0.3855) == "0.39"
    assert readme.pfmt(0.0476) == "0.048"
    assert readme.pfmt(0.00147) == "0.0015"
    assert readme.pfmt(0.0) == "< 0.001"
    assert readme.frac(1 / 81) == "1/81"


def test_values_match_results(vals):
    h1, shape, sv = _load("h1"), _load("activation_shape"), _load("steer_validation")
    assert vals["h1_n_pct"] == f"{100 * h1['neuron']['clean_rate']:.1f}%"
    assert vals["h1_d_pct"] == f"{100 * h1['direction']['clean_rate']:.1f}%"
    assert vals["kurt_med"] == f"{shape['neurons']['kurtosis']['median']:.0f}"
    assert vals["n_neurons"] == f"{shape['neurons']['n_units']:,}"
    assert vals["kappa_fluency"] == f"{sv['fluency']['kappa']:.2f}"
    assert vals["tok_disc"] == "2,318,208"  # archived collect log, "Built 18111 windows (2318208 tokens)"
    h2b_holm = [r["p_holm"] for r in _load("h2b")["results"].values()]
    assert vals["h2b_holm"] == f"{max(h2b_holm):.2g}" == "0.037"  # 3 poles, each beating all 80 nulls: Holm(1/81) = 3/81


def test_confirmation_prompt_sets_are_fresh():
    """The README calls the H2 (set B) and H2b (set C) prompts fresh: no prompt is shared with each other or the screen."""
    prompts = lambda *names: {g["prompt"] for n in names for g in _load(n)["generations"] if g.get("condition") != "prompting"}
    a, b, c = prompts("screen", "screen_low"), prompts("h2"), prompts("h2b")
    assert a and b and c and not (a & b) and not (a & c) and not (b & c)


def test_examples_follow_the_stated_rule():
    h2b = _load("h2b")
    for key in h2b["results"]:
        rows = readme.example_rows(h2b, key)
        assert {r["prompt_idx"] for r in rows} == {0} and {r["seed"] for r in rows} == {0}
        conds = [r["condition"] for r in rows]
        assert conds[:5] == ["unsteered", "clamp", "add", "diffmean", "prompting"] and conds[5].startswith("random:")


def test_detection_order_reproduces_truth():
    pole = json.loads(Path("site/data/poles/neuron_L37_N1812_pos.json").read_text(encoding="utf-8"))
    items = readme.detection_items(pole)
    assert [it["truth"] for it in items] == pole["detection"]["truth"]  # reproduces the stored shuffle
    assert np.mean([it["answer"] == it["truth"] for it in items]) >= 0.5


def test_readme_is_up_to_date(settings):
    """README.md must equal the builder output: edit the template and rerun `--phases readme`."""
    committed = Path("README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert readme.build(settings) == committed


def test_every_value_is_used(vals):
    """No dead values: each one appears in the README or a summary-image template, or feeds the run matrix."""
    import inspect
    import re

    from mamba_neurons import visuals

    templates = [readme.TEMPLATE, visuals.BLOCK_SVG, *sorted(visuals.TEMPLATES.glob("*.html"))]
    used = set().union(*(readme.placeholders(p.read_text(encoding="utf-8")) for p in templates))
    used |= set(re.findall(r"v\[['\"](\w+)['\"]\]", inspect.getsource(readme.run_matrix)))
    assert set(vals) - used == set()


def test_quoted_examples_exist_in_generations():
    """The two continuations quoted verbatim in the README highlights are real clamp outputs."""
    quotes = {"h2": "let your children know you are as proud of them as",
              "h2b": "have been recognized as the first step in understanding the biomechanical behavior of the bone"}
    for name, quote in quotes.items():
        texts = [g["prompt"] + g["text"] for g in _load(name)["generations"] if g["condition"] == "clamp"]
        assert any(quote in " ".join(t.split()) for t in texts), name


def test_glossary_is_single_sourced():
    glossary = readme.glossary_table()
    assert glossary in Path("README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert glossary in Path("reports/all_experiments.md").read_text(encoding="utf-8").replace("\r\n", "\n")
