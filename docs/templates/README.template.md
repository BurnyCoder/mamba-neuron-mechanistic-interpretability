# Mamba neuron microscope

Neuron-level mechanistic interpretability of the **Mamba-1.4B** state-space language model ([Gu & Dao 2023](https://arxiv.org/abs/2312.00752)). It covers all **{{n_neurons}} neurons** ({{n_layers}} layers × {{d_inner}}), following the workflow of Goodfire's [*Neural Networks Are Already Clean*](https://already-clean.goodfire.com/):

1. Look at each neuron's positive and negative poles and its strongest firings.
2. See what it writes into the vocabulary.
3. Label it with an LLM and test the label on held-out text.
4. Audit how many neurons are clean.
5. Turn single neurons up during generation, compared against random-neuron, DiffMean and prompting baselines.

All confirmatory tests are pre-registered ([reports/preregistration.md](reports/preregistration.md), {{n_amendments}} dated amendments; the 8th is an audit erratum and the 9th declares a deviation in the judge-validation rater and adds post-hoc analyses); post-hoc analyses are labelled as such. Everything runs locally on an 8 GB laptop GPU, with a local LLM (Qwen3.5-9B via Ollama) as labeller and judge. No model is trained or fine-tuned: everything is analysis and inference-time intervention.

**Interactive viewer:** https://burnycoder.github.io/mamba-neuron-mechanistic-interpretability/ · **Dataset:** [BurnyCoder/mamba-1.4b-neuron-atlas](https://huggingface.co/datasets/BurnyCoder/mamba-1.4b-neuron-atlas) ([collection](https://huggingface.co/collections/BurnyCoder/mamba-neuron-interpretability-6ae23bf88df873e27b8320a2)) · **Paper:** [reports/paper.pdf](reports/paper.pdf) · **All experiments:** [reports/all_experiments.md](reports/all_experiments.md) · **Audit:** [reports/audit.md](reports/audit.md)

![Dose sweep in the viewer: the "as" neuron L30 N2121 clamped at increasing multiples of its maximum activation, from fluent use of "as" to "as as as"](docs/images/dose_sweep.gif)

*The viewer is interactive (GitHub cannot run it inside a README): every labelled pole with its top firings, held-out detection test, vocabulary projection and dose sweep. The GIF above is one neuron's dose sweep in it.*

## At a glance
| | |
|---|---|
| **What** | An atlas, LLM labels and causal tests for every neuron of Mamba-1.4B, a 1.4B-parameter state-space (non-transformer) language model. |
| **How it works** | Record every neuron on {{tok_disc_m}} + {{tok_held_m}} tokens of the Pile → project each neuron's write vector onto the vocabulary → a local 9B LLM labels each pole and is scored on held-out text → clamp single neurons while the model writes and judge the text against controls and baselines → ablate, truncate and patch to probe the mechanism. |
| **Why** | Goodfire's essay argues that most neurons of modern networks have one main job, but almost all neuron-level evidence comes from transformers. Mamba replaces attention with an input-dependent recurrence, and whether its neurons are interpretable or steerable had not been tested. |
| **What's new** | In our literature search we found no neuron-level atlas of a Mamba language model and no controlled single-neuron steering study ([paper §1](reports/paper.md#1-introduction)). This repo provides both, with pre-registered tests, random-neuron nulls and a judge-free check. |
| **Works ✅** | Neurons are sparse detectors (median kurtosis {{kurt_med}} vs {{kurt_rand_med}} for random directions). Turning one neuron up injects its word far more than any of {{null_n}} random neurons pushed equally hard (Holm p = {{h2b_holm}} for each of {{h2b_n}} H2b neurons), and a judge-free word count agrees ({{wc_clamp_range}} vs at most {{wc_null_max}} per 40 tokens). |
| **Doesn't ❌** | The pre-registered audit does not separate neurons from random directions ({{h1_n_pct}} vs {{h1_d_pct}} clean, p = {{h1_p}}). The pre-registered steering doses wreck fluency (H2 not supported). Fluency preservation at low doses is not established. Switching a neuron off barely matters (≤ {{h3_max_drop}} nats). |
| **Methods** | Neuroscope-style activation atlas, vocabulary projection, delphi-style explanation and detection scoring, AxBench-style steering judge, clamp and additive steering, DiffMean and prompting baselines, cluster bootstrap, Holm correction, zero-ablation, activation patching, context truncation. |
| **Features** | Unit-tested hooks that record and edit every neuron; resumable, fully logged local-LLM labelling and judging; a static, deep-linkable viewer of {{n_viewer_poles}} poles; a Hugging Face dataset; one command that regenerates every figure, table and number in this README. |
| **Technologies** | PyTorch {{torch_v}}, Hugging Face `transformers` {{transformers_v}} (`MambaForCausalLM`), Ollama + Qwen3.5-9B, NumPy/SciPy/statsmodels, matplotlib, Playwright, uv, pytest, GitHub Pages. |

## In plain words
- A language model is built from many small units that each output a number ("neurons"). We looked at all {{n_neurons}} of them in Mamba, a newer kind of language model that reads text with a running memory instead of re-reading every earlier word as transformers (the models behind most chatbots) do.
- **Most neurons are silent almost all the time and fire only on something specific**, like a detector. One fires right before the word "all" in "after all" or "at all".
- **We asked a smaller AI to describe what each neuron does**, then tested its descriptions on new text. On a random sample, the descriptions worked about as well for random mixtures of neurons as for single neurons, so this test could not show that single neurons are special. The describing AI was itself not reliable enough to settle the question.
- **Turning one neuron up makes the model write that neuron's word.** Turning up the "first" neuron made the model write "first" {{wc_first_clamp}} times on average in each 40-token continuation (a token is a word or a piece of one), against {{wc_first_unst}} without it. Random neurons pushed equally hard did nothing similar.
- **Too much is bad.** Pushed hard, a neuron makes the model repeat itself ("all all all …"). Pushed gently, the text stays readable, but we could not prove that it stays as good as before.
- **Switching a neuron off barely matters**, so these neurons are not the only place where the model keeps that knowledge.

## For experts: key results
- **Almost all neurons are sparse detectors.** The median Mamba neuron has activation kurtosis **{{kurt_med}}**, and 90% are above {{kurt_p10}}. Random directions in the same space have a median of {{kurt_rand_med}} (a Gaussian has 3). {{skew_pos_pct}} of neurons are positively skewed: their rare large activations are mostly positive. The statistics replicate on disjoint documents (Spearman ρ {{rho_range}}). [Report 1](reports/experiment_01_atlas.md)
- **Negative/inconclusive: the pre-registered local-LLM audit does not separate neurons from random directions.**
  - {{h1_n_pct}} of random neuron poles are "clean" (held-out detection accuracy ≥ 0.8), against {{h1_d_pct}} of random directions. Fisher p = {{h1_p}}, so pre-registered H1 is **{{h1_verdict}}**.
  - Post hoc, mean detection accuracy is slightly higher for neurons: {{h1_ba_diff}} {{h1_ba_ci}}.
  - The instrument is weak. The detection judge vs reference ratings made by Claude Code gives κ = {{kappa_detect}} {{kappa_detect_ci}}, below the pre-registered bar, so this null says little about whether neurons are clean. [Report 2](reports/experiment_02_autointerp_h1.md)
- **Positive: clearly interpretable neurons exist.** The pre-registered selection formula finds neurons a 9B model can describe and predict on held-out text ({{cand_clean}} of {{cand_n}} clean, mean accuracy {{cand_ba}}):
  - L37 N1812 fires on the token before *all* (*after all*, *at all*, *of all*) and writes `all`.
  - L34 N1725 fires before *nor* in *neither … nor*.
  - L38 N918 fires on *make(s)* before *sense*.
  - L43 N2475 fires before *each other*.
  - L36 N109 fires inside email addresses.
- **Positive: turning one neuron up injects its concept, specifically.**
  - In the pre-registered H2 confirmation on {{h2_prompts_text}} × {{n_seeds}} seeds, clamping raised the concept score above **all {{null_n}} random same-layer neurons** clamped at the same relative dose, for all 3 neurons (p = {{h2_p_concept}}, Holm {{h2_holm}}).
  - On the primary metric it also beat prompting for "as" and "set" (post-hoc paired CI excludes 0). For "[" the difference is {{h2_bracket_vs_prompt}}.
  - Best neuron: **L30 N2121, the "as" neuron**: "…let your children know you are **as** proud of them **as** they are…" [Report 3](reports/experiment_03_steering_h2.md)
- **Negative: at the pre-registered doses (≥ {{min_screen_dose}} the neuron's maximum), text degenerates.** "all all all …", "@@@@". **H2 is not supported**, because the absolute fluency criterion fails. DiffMean at the same norm degenerates even more (distinct-2 {{h2_diffmean_d2}}).
- **Post hoc → re-tested: lower doses ({{h2b_dose_range}} max) steer with much less damage.** These doses are still several times a neuron's typical strong firing, applied at every token.
  - Averaged over the {{screen_poles}} screened poles at {{low_dose}}, concept rises {{unst_concept}} → {{low_concept}}, while distinct-2 is {{low_d2}} (unsteered {{unst_d2}}) and judged fluency {{low_flu}} (unsteered {{unst_flu}}).
  - **Pre-registered H2b on {{h2b_prompts_text}} × {{n_seeds}} seeds: supported for all {{h2b_n_supported}} neurons by its pre-registered rule.** The "from", "as" and "first" neurons each beat all {{null_n}} random neurons (Holm p = {{h2b_holm}}).
  - A judge-free count of the target word confirms the effect: {{wc_clamp_range}} per 40 tokens vs {{wc_unst_range}} unsteered and ≤ {{wc_null_max}} for every random neuron.
  - The fluency rule was met on point estimates, but fluency preservation is **not established**. The same margins tested on CIs pass for only "from" (exactly at the margin), the fluency judge is unreliable on fluent text, and continuation NLL rises by {{h2b_nll_range}} nats/token.
  - Their harmonic mean is also higher than a bare concept-prefix prompt and DiffMean at the same norm (neither tuned). In a post-hoc paired test, every comparison survives Holm correction except "as" vs DiffMean ({{h2b_as_vs_dm}}).
  - Example: "…have been recognized as the **first** step in understanding the biomechanical behavior of the bone…"
- **Mechanism (exploratory): deeper neurons need longer inputs.**
  - With only the last 4 tokens of context, the {{late_n}} screened poles from layer {{late_first}} on keep a median of {{late_med_range}} of their activation, depending on the layer bin. The {{early_n}} poles in layers {{early_layers}} keep a median of {{early_med}}, although one of them ({{early_min_pole}}) keeps only {{early_min}}.
  - This shows that these neurons need more than 4 tokens of input. It does not separate missing context from the short input itself, and no screened pole lies in layers {{gap_layers}}. It also does not show whether the context arrives through the SSM state or through convolutions stacked across layers: a layer-ℓ neuron can see 3ℓ+4 tokens through convolutions alone.
  - For the 3 H2 neurons, the gate `SiLU(z)` was open at all {{gate_firings}} examined firings, so the sign of these firings comes from the SSM factor. Because SiLU ≥ −0.28, that is nearly forced at strong firings. Which factor makes a neuron selective was not tested.
  - Necessity is weak: zero-ablation changes log p(next token) by only {{h3_range}} nats where they fire. [Report 4](reports/experiment_04_mechanism_h3.md)

## The whole paper in one image
![One-image summary of the study for an X/Twitter post: question, method, what works, what doesn't, key figure](docs/images/summary_x.png)

*Sized for an X/Twitter post (1600 × 900 px). Every number in it is read from `results/` by `mamba_neurons/visuals.py`.*

## Poster
[![Conference poster of the study: motivation, architecture, method, atlas, H1, steering H2/H2b, judge-free check, mechanism, limitations and next steps](docs/images/poster.png)](docs/images/poster.png)

*Landscape poster in the NeurIPS 2026 main-conference format, 140 cm × 90 cm ([poster instructions](https://neurips.cc/Conferences/2026/PosterInstructions)). Click for full resolution.*

## Architecture: where the neurons are and what we do to them
![Architecture diagram: a Mamba block with the neuron site a (input of out_proj) highlighted, the four operations applied there (record, clamp/add, zero-ablate, patch), the write vector's vocabulary projection, and the evaluation design with method, ablation, baselines and controls](docs/images/architecture.png)

### What a "neuron" is in Mamba
```
x, z = in_proj(RMSNorm(h)).chunk(2)          # two {{d_inner}}-wide branches
x̃    = SiLU(conv1d(x))                       # causal conv, kernel {{conv}}
a    = (SelectiveSSM(x̃) + D ⊙ x̃) ⊙ SiLU(z)   # gated SSM output  <- neurons a_i
h'   = h + out_proj(a)                         # write vector of neuron i = column i of out_proj
```
Neuron (ℓ, i) is `a_i`, the input to `mixer.out_proj` (HF [`modeling_mamba.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mamba/modeling_mamba.py)). It's the analogue of the SwiGLU neuron `SiLU(W_g x) ⊙ (W_u x)` that Goodfire studies in Qwen3 ([Shazeer 2020](https://arxiv.org/abs/2002.05202)):
- Each neuron has its own write vector.
- An elementwise gate acts on it, which makes the basis privileged.
- Its two factors are signed, so each neuron has a positive and a negative pole.

Unit tests verify the hook site. `out_proj(a)` equals the mixer output, and adding δ to `a_i` is identical to adding δ·`w_i` to the residual stream. Details are in [docs/methodology.md](docs/methodology.md).

## Results in pictures
![Neuron viewer: L37 N71 fires on "first" in "for the first time" / "in the first place"; turned up gently it makes the model write "first" with judged fluency near unsteered text](docs/images/viewer.png)

![Dose-response of the three H2b neurons on {{screen_prompts}} prompts: the best low dose ({{h2b_doses}}, left of the dotted line) injects the concept with judged fluency near unsteered (a judge that is unreliable on fluent text); at the pre-registered doses (≥ {{min_screen_dose}}) judged fluency drops to {{h2b_flu_high}}](results/mamba-1.4b-hf/figures/dose_response_h2b.png)

*Dose-response of the H2b neurons on prompt set A ({{screen_prompts}} prompts per point, no CIs). Doses left of the dotted line are the post-hoc sweep, doses right of it the pre-registered screen.*

![Judge-free check for H2b: occurrences of the target word per 40-token continuation for each condition with 95% prompt-cluster-bootstrap CIs; gray dots are the {{null_n}} random same-layer neurons at the same dose](results/mamba-1.4b-hf/figures/word_counts_h2b.png)

*Judge-free check (post hoc, amendment 9): occurrences of each neuron's word per 40-token continuation, means with 95% prompt-cluster-bootstrap CIs; gray dots are the {{null_n}} random neurons. No LLM judge is involved.*

![H2b conditions: harmonic mean (left, 95% CIs) and concept score (right) per condition; gray dots are {{null_n}} random same-layer neurons at the same dose](results/mamba-1.4b-hf/figures/h2b_conditions.png)

![H2 conditions at the pre-registered doses: harmonic mean (left, 95% CIs) and concept score (right); gray dots are {{null_n}} random same-layer neurons](results/mamba-1.4b-hf/figures/h2_conditions.png)

*H2b (top) and H2 (bottom): harmonic mean of concept and fluency with 95% prompt-cluster-bootstrap CIs (left) and concept score (right) per condition; gray dots are the {{null_n}} random same-layer neurons at the same relative clamp.*

![H1: clean-pole rates of random neurons vs random directions with Wilson 95% CIs (left) and the distribution of held-out detection balanced accuracy (right)](results/mamba-1.4b-hf/figures/h1_clean_rate.png)

![Truncation survey: activation kept with only the last k = 4 or 16 tokens of context, one dot per screened pole, by layer](results/mamba-1.4b-hf/figures/truncation_survey.png)

<details>
<summary>More figures: dose-response of the H2 neurons, H3 ablation, context-truncation curves, detection accuracy by layer</summary>

![Dose-response of the three H2 neurons over all doses (prompt set A, {{screen_prompts}} prompts per point)](results/mamba-1.4b-hf/figures/dose_response.png)

![H3: drop in log p(next token) when each H2 neuron is zero-ablated at its top firings, against {{h3_null_n}} random same-layer neurons](results/mamba-1.4b-hf/figures/h3_ablation.png)

![Context truncation of the three H2 neurons: activation kept with only the last k tokens, k from 1 to 32 (log scale)](results/mamba-1.4b-hf/figures/context_truncation.png)

![Mean held-out detection accuracy per block of 6 layers for random neurons vs random directions](results/mamba-1.4b-hf/figures/layers_detection.png)

![Judge-free word counts as above, for the H2 neurons at the pre-registered doses](results/mamba-1.4b-hf/figures/word_counts_h2.png)

</details>

## Side by side: what the model writes
The same prompt under every condition: the neuron clamp (**method**), additive steering at the same dose (**ablation** of the clamp), DiffMean at the same residual norm and a concept prefix (**baselines**), and the unsteered model and a random same-layer neuron at the same dose (**controls**). The examples are fixed by rule, not picked: prompt 0 of the H2b prompt set C, seed 0, and the first of the {{null_n}} null neurons in stored order. Concept and fluency are the LLM judge's 0–2 scores; the count is the judge-free number of occurrences of the target word.

{{examples}}

**The dose is the main ablation.** The same neuron and prompt at every dose, from unsteered to {{max_dose}} the pole maximum:

{{dose_example}}

## Side by side: what a neuron detects vs ground truth
**{{det_pole}}.** Label written by the local LLM from discovery text: "{{det_label}}" On held-out text the LLM, given only this label, picked {{det_tp}} of {{det_n_top}} true top firings and rejected {{det_tn}} of {{det_n_rand}} random snippets (balanced accuracy {{det_ba}}). The ground truth is whether a snippet is one of the pole's strongest held-out firings.

<details>
<summary>All 20 held-out snippets with ground truth and the LLM's answer</summary>

{{detection_table}}

</details>

## Eval scores: method vs ablation, baselines and controls
**Roles.** Method: clamping one neuron. Ablation: adding the same amount instead of clamping, and the dose (pre-registered {{h2_dose_range}} in H2 vs {{h2b_dose_range}} in H2b, chosen after the post-hoc sweep). Baselines: DiffMean at the same residual norm, and a concept prefix (prompting). Controls: the unsteered model, {{null_n}} random same-layer neurons at the same relative dose, and (for H1) random directions in the same space.

**Steering confirmations.** HM = harmonic mean of the LLM judge's concept and fluency scores (0–2), averaged over {{h2_gens_text}} per condition in H2 and {{h2b_gens_text}} in H2b, with 95% prompt-cluster-bootstrap CIs. AxBench also scores instruction-following; we drop that score because our prompts are text to continue, not instructions. The null is {{null_n}} random same-layer neurons at the same relative clamp.

{{steering_table}}

**Judge-free check** (post hoc, amendment 9): mean occurrences of the neuron's word per 40-token continuation.

{{word_count_table}}

**Dose ablation** (all {{screen_poles}} screened poles, prompt set A, {{screen_prompts}} prompts per pole and dose; NLL under the unsteered model):

{{dose_table}}

**In plain language:**
- **More concept than every control.** Clamping one of these neurons makes the model use its word or concept far more than unsteered text, more than prompting with the concept, and more than any of {{null_n}} random neurons pushed equally hard. This holds by the LLM judge and by a direct count of the word. On the harmonic mean, {{n_comp_sig}} of {{n_comp}} post-hoc neuron-vs-baseline comparisons remain significant after Holm correction. The exceptions are {{comp_exceptions}}. Neither baseline was tuned, and the prompt is a bare prefix on a base model.
- **Worse at preserving text quality at strong doses.** At the pre-registered doses the text gets repetitive, so judged fluency falls below unsteered text. At the H2b doses the point estimates meet the pre-registered fluency margins, but a CI-based test passes for only {{h2b_ci_pass}} neuron and NLL rises, so fluency preservation is not established.
- **DiffMean at the same norm.** At the H2 doses it simply repeats the word (harmonic mean 0). At the H2b doses it does better than prompting, but has a lower harmonic mean than the neuron for all three ({{h2b_dm_vs_clamp}}); for "as" the difference is not significant. It writes "from" and "as" more often than the neuron, with more repetition.
- **Add vs clamp (ablation).** Adding the same amount instead of clamping gives nearly the same concept scores and word counts in every confirmation; the only visible harmonic-mean difference is a lower value for "set" under add, from its fluency. This is consistent with neurons that sit near 0 outside their firings, where clamping to a value and adding it nearly coincide.
- **Dose (ablation).** Averaged over all screened poles, {{low_dose}} the maximum already gives most of the concept score reached at {{min_screen_dose}} ({{low_concept}} vs {{screen_concept_2x}}), while judged fluency stays much higher ({{low_flu}} vs {{screen_flu_2x}}).
- **Neurons vs random directions (H1 control).** A cheap automated audit cannot tell single neurons from random mixtures on the pre-registered clean rate; post hoc, neurons score slightly higher on average.

| Other tests | Result |
|---|---|
| H1: clean poles, random neurons vs random directions (Wilson 95% CIs) | {{h1_n_pct}} {{h1_n_wilson}} vs {{h1_d_pct}} {{h1_d_wilson}}, Δ {{h1_diff_pts}} pts {{h1_diff_ci}}, p = {{h1_p}} → {{h1_verdict}} |
| H1 post hoc: mean detection balanced accuracy, neurons − directions | {{h1_n_ba}} vs {{h1_d_ba}}: {{h1_ba_diff}} {{h1_ba_ci}}, Mann-Whitney p = {{h1_mw_p}} |
| Domain stream (exploratory, amendment 2): the 3 poles with the largest \|d′\| per Pile subset | {{dom_clean}} of {{dom_n}} clean, mean BA {{dom_ba}} (formula candidates: {{cand_clean}} of {{cand_n}}, mean BA {{cand_ba}}) |
| H3: zero-ablation drop at top firings (nats) vs {{h3_null_n}} random neurons | {{h3_row}} |
| Activation kept with only the last 4 tokens of context (median over the {{surv_n}} screened poles, by layer; post hoc) | {{surv_row}} |
| Judge validity vs reference ratings made by Claude Code, not a human (κ, 95% CI) | detection {{kappa_detect}} {{kappa_detect_ci}} · steering concept {{kappa_concept}} {{kappa_concept_ci}} · steering fluency {{kappa_fluency}} {{kappa_fluency_ci}} |

Per-experiment reports with all learnings are in [reports/](reports/); [reports/all_experiments.md](reports/all_experiments.md) is the summary.

## Method in one table
| Step | What | Data | Grounded in |
|---|---|---|---|
| Atlas | Moments, max/min, top-{{top_k}} firings per pole, for all neurons and {{n_dirs}} random directions | {{tok_disc_m}} discovery tokens and {{tok_held_m}} held-out tokens of [pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k), split by document | [Neuroscope](https://neuroscope.io/), [Bills et al. 2023](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html) |
| Writes | Vocab projection `W_U(g ⊙ w_i)`, vocab kurtosis | weights | [Geva et al. 2022](https://arxiv.org/abs/2203.14680), [Gurnee et al. 2024](https://arxiv.org/abs/2401.12181) |
| Candidates | Pre-registered rank formula ({{cand_n}} poles) plus domain-selective neurons ({{dom_n}}) | discovery | — |
| Labels | Local LLM explanation, scored by held-out detection (balanced accuracy) | held-out | [delphi / Paulo et al. 2024](https://arxiv.org/abs/2410.13928) |
| H1 | Clean-pole rate: random neurons vs random directions | {{h1_n_poles}} + {{h1_d_poles}} poles | privileged basis ([Elhage et al. 2022](https://transformer-circuits.pub/2022/toy_model/index.html)) |
| Screen | Clamp at {{screen_levels}}× pole max on {{screen_prompts}} prompts; AxBench concept and fluency judge | prompt set A | [AxBench](https://arxiv.org/abs/2501.17148), [Templeton et al. 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/) |
| H2 | Confirmation on {{h2_prompts_text}} × {{n_seeds}} seeds against unsteered, random-neuron null ({{null_n}}), DiffMean, additive steering and prompting | prompt set B | AxBench, [ActAdd](https://arxiv.org/abs/2308.10248) |
| H2b | Post-hoc low-dose sweep ({{low_levels}}×), then the same confirmation at the lower doses with a non-inferior-fluency rule (point estimates) | sets A → C | pre-registered after the sweep (amendment 7) |
| H3 / mechanism | Zero-ablation against {{h3_null_n}} random neurons, gate vs SSM factor, context truncation, activation patching | held-out | [Meng et al. 2022](https://arxiv.org/abs/2202.05262) |

## Run matrix
Every run of the study, in the order it was run. Wall time is the span between the phase markers in the archived log (model loading included); the logs are in [reports/logs/](reports/logs/). No run trains a model.

{{run_matrix}}

## Glossary
Each term in plain words and in its technical sense. Source: [docs/glossary.md](docs/glossary.md).

{{glossary}}

## How the pipeline flows
```mermaid
flowchart LR
  env[.env] --> P[pipeline.py]
  P --> D[data.py: doc split + windows]
  D --> C[collect.py: moments + top-k poles]
  M[model.py: out_proj pre-hooks] --> C
  C --> V[vocab.py: W_U·w_i]
  V --> S[select.py: formula + domain candidates]
  S --> A[autointerp.py: labels + detection]
  L[llm.py: Ollama, full logging] --> A
  A --> SC[steer.py: screen / confirm]
  M --> SC
  SC --> J[judge.py: AxBench concept + fluency]
  L --> J
  J --> ST[metrics.py: bootstrap, nulls, Holm]
  SC --> MC[mechanism.py: ablate / patch / truncate]
  ST --> E[export.py + plots.py]
  MC --> E
  E --> site[site/ viewer on GitHub Pages]
  E --> hf[HF dataset]
  E --> R[readme.py + visuals.py: README, summary images]
```
Phase by phase, with the files each one reads and writes: [docs/pipeline.md](docs/pipeline.md). Running the pipeline does the following (times from the archived logs):
1. Tokenizes the Pile sample.
2. Streams it through Mamba with hooks on all {{n_layers}} `out_proj` inputs ({{t_collect}}).
3. Ranks neurons.
4. Rebuilds highlighted examples.
5. Asks the local LLM to label and score each pole ({{t_label}}).
6. Steers the model with clamped neurons and asks the LLM to judge the outputs ({{t_steer}} over the screen, the low-dose sweep and both confirmations).
7. Writes JSON results, figures and the viewer data.
8. Renders this README, the poster, the X summary and the architecture figure from the results.

## Setup
Requirements: an NVIDIA GPU with at least 8 GB (tested on an RTX 5070 Laptop GPU, Windows 11), [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/), and about 15 GB of disk.
```bash
git clone https://github.com/BurnyCoder/mamba-neuron-mechanistic-interpretability
```
```bash
cd mamba-neuron-mechanistic-interpretability
```
```bash
uv sync
```
```bash
cp .env.example .env
```
```bash
ollama pull qwen3.5:9b
```
```bash
uv run playwright install chromium
```
In `.env`, set `OUTPUT_DIR` and `HF_HOME` to a disk with space, and `HF_TOKEN_PATH` to your token if you'll upload. PyTorch comes from the CUDA 13.0 wheel index (see `pyproject.toml`). Chromium (via Playwright) is only needed to render the README images and the paper PDF.

## Usage
```bash
uv run pytest
```
```bash
uv run python -m mamba_neurons.pipeline --phases all
```
```bash
uv run python -m http.server 8000 --directory site
```
```bash
uv run python -m mamba_neurons.pipeline --phases plots,readme
```
- **Pipeline stages.** The pre-registered flow stops after `screen_judge`, so the confirmation plan can be frozen in the pre-registration before `confirm` runs; see [docs/reproducibility.md](docs/reproducibility.md) for the three stages.
- **Logging.** Each run writes `logs/<timestamp>_<phases>.log` and streams it to the terminal. Every LLM prompt and reply is logged in full to `logs/*_llm_calls.jsonl`. The complete logs of the reported runs are archived (gzipped) in [reports/logs/](reports/logs/).
- **`all` and uploads.** `--phases all` runs every analysis phase but not the Hugging Face upload; run `--phases hf` explicitly to publish.
- **Viewer.** The `http.server` command serves the viewer locally ([docs/viewer.md](docs/viewer.md)).
- **Regenerating every figure and number.** `--phases plots,readme` redraws the figures from `results/`, renders the architecture figure, the X summary and the poster, and rebuilds this README from [docs/templates/README.template.md](docs/templates/README.template.md). Edit the template, not README.md; `tests/test_readme.py` fails if they disagree.
- **Quick smoke test.** Use the 130M model:
  ```bash
  uv run python -m mamba_neurons.pipeline --model state-spaces/mamba-130m-hf --phases collect,vocab,select
  ```
  Set small `MAX_*_TOKENS` and a separate `OUTPUT_DIR` first.

## Features
- Hook-based neuron recording and editing for HF Mamba (clamp, add, residual vectors, single-site patching), all unit-tested.
- A streaming atlas of every neuron: moments, both poles, top-k firings, random-direction controls, split stability.
- Write-side analysis: vocab projection and prediction/suppression kurtosis.
- Two candidate streams: a pre-registered formula and domain-selective neurons.
- Local-LLM auto-interpretation: delphi-style explanation plus held-out detection scoring, resumable, fully logged.
- Steering evaluation: AxBench judge, a random-neuron null, DiffMean, additive and prompting baselines, cluster bootstrap and Holm correction.
- Mechanism tools: ablation, gate-vs-SSM factor split (the double-negative regime), context truncation (how many tokens of context a firing needs), activation patching.
- Judge validation against reference ratings made by Claude Code (Cohen's κ with bootstrap CIs).
- Post-hoc robustness checks from the 2026-11-01 independent audit ([reports/audit.md](reports/audit.md)): judge-free target-word counts, like-for-like null, CI-based fluency non-inferiority, Holm-corrected baseline comparisons.
- A static, deep-linkable neuron viewer (GitHub Pages) and a Hugging Face dataset export.
- A generated README: every number, table and output example here is read from `results/` and the archived logs by `mamba_neurons/readme.py`, and the summary images by `mamba_neurons/visuals.py`.

## Technologies
PyTorch {{torch_v}} (CUDA 13.0), Hugging Face `transformers` {{transformers_v}} (`MambaForCausalLM`, torch scan path), `datasets`, `huggingface_hub`, Ollama 0.40 + Qwen3.5-9B, NumPy/SciPy/statsmodels/pandas, matplotlib, Playwright (screenshots, README images, paper PDF), uv, pytest, and GitHub Actions/Pages.

## Repository map
`src/mamba_neurons/` holds the library and `phases/` (`readme.py` and `visuals.py` build this README and its images). `tests/` has the pytest suite. `scripts/` has the labeller comparison, judge validation, screenshots and the paper build. `site/` is the viewer. `docs/` holds methodology, pipeline, viewer, reproducibility, the glossary and `templates/` (README and image templates). `reports/` has the pre-registration, experiment reports, audit and paper. `results/` holds the small JSON results and figures.

## To-do
Open next steps, from the paper's conclusion and limitations ([reports/paper.md](reports/paper.md#7-conclusion)):
- [ ] **Retest H1 with a better instrument.** A stronger labeller or human annotators, since the local judge's detection κ ({{kappa_detect}}) failed the pre-registered bar.
- [ ] **Validate a fluency measure for the low-dose regime.** Human ratings, or NLL that excludes the injected tokens; the current fluency judge has κ = {{kappa_fluency}} and no validation item from that regime.
- [ ] **Steer topic-level neurons.** The domain stream found {{dom_n}} candidates; all confirmed neurons so far are lexical.
- [ ] **Dose-calibrated steering.** Doses in units of a neuron's typical firing rather than its maximum, with DiffMean and prompting tuned over the same dose range.
- [ ] **Mechanism controls.** Gate and SSM factor at non-firing positions; truncation with an unrelated prefix of the original length; direct interventions on the SSM state to separate state-carried context from stacked convolutions.
- [ ] **Scale and comparison.** Repeat on another Mamba size and on a transformer of similar size; the paper makes no transformer comparison.
- [ ] **Generated numbers in the paper.** Render `reports/paper.md` from the results files as this README is.
- [ ] **Pre-register the next round** as a dated amendment with a run matrix in `reports/planned-runs.md` before any new run.

## Built on
- **Model:** Mamba ([Gu & Dao 2023](https://arxiv.org/abs/2312.00752); [state-spaces/mamba](https://github.com/state-spaces/mamba); HF [`state-spaces/mamba-1.4b-hf`](https://huggingface.co/state-spaces/mamba-1.4b-hf) and [`modeling_mamba.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mamba/modeling_mamba.py)).
- **Question and workflow:** [Cammarata 2026, *Neural Networks Are Already Clean*](https://already-clean.goodfire.com/) (Goodfire).
- **Data:** [the Pile (Gao et al. 2020)](https://arxiv.org/abs/2101.00027) via [NeelNanda/pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k).
- **Atlas and write side:** [Neuroscope](https://neuroscope.io/); [Geva et al. 2022](https://arxiv.org/abs/2203.14680); [Gurnee et al. 2024](https://arxiv.org/abs/2401.12181); [Elhage et al. 2022](https://transformer-circuits.pub/2022/toy_model/index.html).
- **Labels and detection scoring:** [Bills et al. 2023](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html); [Paulo et al. 2024](https://arxiv.org/abs/2410.13928) and [EleutherAI delphi](https://github.com/EleutherAI/delphi).
- **Steering and its evaluation:** [AxBench (Wu et al. 2025)](https://arxiv.org/abs/2501.17148); [ActAdd (Turner et al. 2023)](https://arxiv.org/abs/2308.10248); [Templeton et al. 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/).
- **Causal tests:** [Meng et al. 2022](https://arxiv.org/abs/2202.05262); [McGrath et al. 2023](https://arxiv.org/abs/2307.15771).
- **Statistics:** [Phipson & Smyth 2010](https://doi.org/10.2202/1544-6115.1585) (empirical p); [Holm 1979](https://www.jstor.org/stable/4615733); [Efron & Tibshirani 1993](https://doi.org/10.1201/9780429246593) (bootstrap); [Piaggio et al. 2012](https://doi.org/10.1001/jama.2012.87802) (non-inferiority); [Landis & Koch 1977](https://doi.org/10.2307/2529310) (κ scale).
- **Labeller and judge:** [Qwen3.5 via Ollama](https://ollama.com/library/qwen3.5).
- **Related Mamba interpretability:** [Sharma et al. 2024](https://arxiv.org/abs/2404.03646); [Ensign & Garriga-Alonso 2024](https://arxiv.org/abs/2407.14008); [Ali et al. 2024](https://arxiv.org/abs/2403.01590); [Pitorro & Treviso 2025](https://arxiv.org/abs/2502.15612); [Wang et al. 2025](https://arxiv.org/abs/2410.06672); [Sunku Mohan et al. 2026](https://arxiv.org/abs/2602.22719).

The full reference list is in the [paper](reports/paper.md#references).

## Citation
```bibtex
@misc{burian2026mambaneurons,
  author       = {Libor Burian},
  title        = {Turning up single neurons in Mamba: a pre-registered neuron-level study of a 1.4B state-space language model},
  year         = {2026},
  howpublished = {\url{https://github.com/BurnyCoder/mamba-neuron-mechanistic-interpretability}}
}
```

## License
MIT for the code. Model and data keep their own licences: [mamba-1.4b-hf](https://huggingface.co/state-spaces/mamba-1.4b-hf), [NeelNanda/pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k) (bigscience-bloom-rail-1.0) and [the Pile](https://pile.eleuther.ai/).
