"""Phase registry: name -> function(settings), in pipeline order.

Global context: `pipeline.py --phases all` runs them top to bottom; GPU (Mamba) and Ollama phases alternate so
only one model occupies the 8 GB GPU at a time.
"""

from .atlas import phase_benchmark, phase_collect, phase_domains, phase_examples, phase_select, phase_vocab
from .interp import phase_h1, phase_label
from .mechanism import phase_mechanism, phase_truncation_survey
from .publish import phase_export, phase_hf, phase_plots, phase_readme
from .steering import (phase_confirm, phase_confirm_h2b, phase_confirm_h2b_judge, phase_confirm_judge, phase_h2_stats,
                       phase_h2b_stats, phase_screen, phase_screen_judge, phase_screen_low, phase_screen_low_judge)

PHASES = {
    "benchmark": phase_benchmark,
    "collect": phase_collect,
    "vocab": phase_vocab,
    "select": phase_select,
    "domains": phase_domains,
    "examples": phase_examples,
    "label": phase_label,  # Ollama
    "h1": phase_h1,
    "screen": phase_screen,
    "screen_judge": phase_screen_judge,  # Ollama
    "screen_low": phase_screen_low,  # post hoc
    "screen_low_judge": phase_screen_low_judge,  # Ollama, post hoc
    "confirm": phase_confirm,
    "confirm_judge": phase_confirm_judge,  # Ollama
    "h2_stats": phase_h2_stats,  # recompute H2 stats without re-judging
    "confirm_h2b": phase_confirm_h2b,  # only after H2b is pre-registered
    "confirm_h2b_judge": phase_confirm_h2b_judge,  # Ollama
    "h2b_stats": phase_h2b_stats,  # recompute H2b stats without re-judging
    "mechanism": phase_mechanism,
    "truncation_survey": phase_truncation_survey,  # post hoc
    "export": phase_export,
    "plots": phase_plots,
    "readme": phase_readme,  # summary images + README.md from results (needs `playwright install chromium`)
    "hf": phase_hf,  # uploads to the Hugging Face Hub
}
