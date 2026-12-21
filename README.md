# OpCredit

**Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering**

[Paper](https://arxiv.org/abs/2610.21345) · [PDF](https://arxiv.org/pdf/2610.21345) · [CPU example](#credit-assignment-example) · [Data](#data-preparation) · [Training](#training) · [Citation](#citation)

A KGQA agent can follow the right relation and still give the wrong answer a few
steps later. OpCredit lets the policy learn from that useful operation by asking
how comparable choices turned out and what evidence the operation revealed.

![OpCredit assigns branch outcome credit and frontier transition credit from the same rollouts to the reasoning and operation tokens of each decision.](assets/framework.png)

## How it works

- **[Branch Outcome Credit (BOC)](src/opcredit/credit/boc.py)** compares the mean terminal reward after an operation with the mean over all rollouts that reached the same context. Matching uses the question, active entity, visited entity set, remaining navigation budget and decision phase. Each rollout counts once per support set. A zero contrast retains the rollout's GRPO advantage.
- **[Frontier Transition Credit (FTC)](src/opcredit/credit/ftc.py)** measures how an operation changes the best answer proximity on the frontier. A gold entity has potential 2, a one-hop neighbor has potential 1 and other entities have potential 0. FTC subtracts the potential before the operation from the potential after it.

Both signals supervise the reasoning and executable operation in the **same decision span**.
The [alignment code](src/opcredit/credit/alignment.py) skips KG observations.
The [training objective](src/opcredit/credit/objective.py) uses a dual-clipped outcome
loss and a signed FTC loss. Neither signal requires additional rollouts or a learned evaluator.

## Credit assignment example

Use Python 3.10+ and PyTorch 2.4+ to run the example on CPU. The base install includes
PyTorch. The example uses a small in-memory graph and requires no model weights,
Freebase service or GPU.

```bash
git clone https://github.com/kaka1215/OpCredit.git
cd OpCredit
python -m pip install -e .
python examples/credit_assignment.py
```

**In which city was the director of River Lights born?** The [example](examples/credit_assignment.py)
replays three synthetic walks through the KG environment. The table shows credit
for the **first relation selection** in each walk.

| Rollout | First relation | Final answer | Reward | GRPO | BOC | FTC |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `directed_by` | Kyoto | 1 | +1.155 | +0.289 | +1 |
| 2 | `directed_by` | Japan | 0 | −0.577 | +0.289 | +1 |
| 3 | `produced_by` | Dublin | 0 | −0.577 | −0.577 | 0 |

Rollout 2 finds the director, then follows `nationality` and answers *Japan*.
The two walks through `directed_by` average 0.5 reward (`Q`), above the context mean
of 1/3 (`V`). BOC therefore credits that choice in both walks. FTC also gives it +1
because the director is one edge from *Kyoto*.

## Installation

The CPU example uses only the base package. For training, install the extras
for the stages you plan to run.

| Stage | Installation |
| --- | --- |
| Data preparation and supervised fine-tuning (SFT) | `python -m pip install -e '.[train]'` |
| Optional DeepSpeed support for SFT | `python -m pip install -e '.[train,distributed]'` |
| Reinforcement learning (RL) | Provision veRL first, then run `python -m pip install -e '.[train,rl]'` |

The experiments used PyTorch 2.11.0, Transformers 5.5.4, a dependency-adjusted
[veRL 0.7.1](https://github.com/verl-project/verl/tree/v0.7.1) source build and
vLLM 0.21.0. The `rl` extra supplies vLLM. Install veRL separately in a compatible
environment. The [stock veRL 0.7.1 vLLM extra](https://github.com/verl-project/verl/blob/v0.7.1/setup.py)
requires vLLM 0.12.0 or earlier. The original dependency patch and experiment
checkpoints are unavailable.

## Data preparation

### Freebase and benchmarks

1. Obtain the [final Freebase RDF dump](https://developers.google.com/freebase) (2015-08-09).
   Load it into a SPARQL store such as [Virtuoso](https://vos.openlinksw.com/owiki/wiki/VOS/VirtBulkRDFLoader).
   Make the triples visible to default-graph queries and preserve the Freebase namespace and English labels.
2. Supply the SPARQL endpoint and a SentenceTransformer embedding model for candidate ranking.
   Each rollout worker needs access to both resources.
3. Prepare **CWQ and WebQSP together** and **GrailQA separately**. Reuse the prepared
   data across backbones. Obtain the datasets from their respective providers.

| Dataset | Input expected by the [loader](src/opcredit/data/prepare.py) |
| --- | --- |
| [ComplexWebQuestions](https://github.com/alontalmor/WebAsKB) | Preprocessed questions with a topic MID, answer IDs and relation paths for SFT. Preserve `webqsp_ID` when available. |
| [WebQSP](https://www.microsoft.com/en-us/download/details.aspx?id=52763) | Native `Questions` records with `Parses`, topic MIDs, inferential chains and answers. |
| [GrailQA](https://dki-lab.github.io/GrailQA/) | Native `graph_query` records with entity or literal answers. |

Copy the [JSON templates](configs/) to private local files. Supply `input`
and `exclude` as lists of `dataset=location` entries using `cwq`, `webqsp` or
`grailqa`. Put held-out records in `exclude` so the loader can check question IDs,
normalized text and WebQSP source IDs for overlap. Use a fresh output directory.

```bash
bash scripts/prepare_data.sh --config "$PREPARE_CONFIG"
```

### From a question to training records

The following synthetic CWQ-style input uses the identifiers in the CPU example.
For real questions, use IDs and relation names from the same graph as your endpoint.
The loader accepts precomputed `gold_relations` or `oracle_paths` with `relations`
and an optional `sim_score`.

```json
{
  "ID": "demo",
  "question": "In which city was the director of River Lights born?",
  "topic_entity": "m.film",
  "answer_entities": ["m.kyoto"],
  "gold_relations": ["film.film.directed_by", "people.person.place_of_birth"]
}
```

The preparation script produces three files.

| File | Contents |
| --- | --- |
| `sft.jsonl` | A `question_id` and a conversation in `messages` for each successfully grounded path. |
| `rl.jsonl` | One record per eligible question. The reward and FTC use the gold answers. The policy sees the question, topic name and subsequent KG observations. |
| `preparation.json` | Counts of retained questions, generated trajectories, exclusions, duplicates and grounding failures. |

A question can supply an RL record even if no reference path can be grounded for SFT.
The loader skips an SFT path if an entity name in an exploration step cannot be
resolved to the intended entity in the current observation. Check
`unresolvable_entity_paths`, `questions_without_path` and `ungrounded_or_unavailable_path`
if the SFT count is low. Questions with no usable answer after normalization are
omitted from RL and counted under `empty_normalized_answers`.

If either training file is empty, preparation exits with an error. The output
files and `preparation.json` remain available for inspection.

<details>
<summary>View the SFT conversation for River Lights</summary>

The [prompt templates](src/opcredit/agent/prompts.py) generate the reasoning and
operation text. Each assistant turn below forms one decision span.

```text
[system]
You are a KGQA agent that answers questions by navigating a knowledge graph.
Explore the graph step by step:

1. Choose an entity and a direction to explore:
   <explore direction="outgoing">entity_name</explore> — follow outgoing edges from entity
   <explore direction="incoming">entity_name</explore> — follow incoming edges to entity
   Reason in <think > tags before each action.

2. After seeing the available relations, select the most relevant one by outputting its name exactly.

3. After seeing the resulting entities, either:
   - Answer: <answer>["name1", "name2"]</answer> — JSON list of entity names exactly as shown
   - Continue: <explore direction="outgoing/incoming">entity_name</explore>

Important:
- Check ALL entities before answering. Do not pick the first plausible one.
- If multiple entities satisfy the question, list them all.
- Do NOT fabricate facts. Only use information visible in names.

[user]
Question: In which city was the director of River Lights born?
Current entity: River Lights
Explore outgoing or incoming relations from this entity.

[assistant]
<think>
I need to inspect outgoing relations for "River Lights".
</think>
<explore direction="outgoing">River Lights</explore>

[user]
Outgoing relations (from River Lights):
  film.film.directed_by
  film.film.produced_by

Select the most relevant relation name exactly as shown.

[assistant]
<think>
The relation "film.film.directed_by" is relevant, so I will follow it from "River Lights".
</think>
film.film.directed_by

[user]
<information>
Question: In which city was the director of River Lights born?
Paths explored:
  River Lights --film.film.directed_by-->
Entities:
  Mira Chen
</information>

Based on the entities above, answer the question or continue exploring. If answering,
your answer MUST be one of the Entities listed above, copied exactly as shown.

[assistant]
<think>
I need to inspect outgoing relations for "Mira Chen".
</think>
<explore direction="outgoing">Mira Chen</explore>

[user]
Outgoing relations (from Mira Chen):
  people.person.place_of_birth
  people.person.nationality

Select the most relevant relation name exactly as shown.

[assistant]
<think>
The relation "people.person.place_of_birth" is relevant, so I will follow it from "Mira Chen".
</think>
people.person.place_of_birth

[user]
<information>
Question: In which city was the director of River Lights born?
Paths explored:
  River Lights --film.film.directed_by-->
  Mira Chen --people.person.place_of_birth-->
Entities:
  Kyoto
</information>

You have reached the maximum exploration depth. Provide your final answer in <answer>
tags as a JSON list of entity names copied exactly from the results above.

[assistant]
<think>
The latest entity observation contains the answer names, so I can answer directly.
</think>
<answer>["Kyoto"]</answer>
```

</details>

<details>
<summary>View the corresponding RL record</summary>

```json
{
  "question_id": "cwq:demo",
  "dataset": "cwq",
  "question": "In which city was the director of River Lights born?",
  "topic_entity": "m.film",
  "answer_entities": ["m.kyoto"],
  "answer_names": ["Kyoto"]
}
```

</details>

### KG operations

| Operation | Agent output | Frontier after the operation |
| --- | --- | --- |
| Entity and direction selection | `<explore direction="outgoing">River Lights</explore>` | The selected entity. The agent sees its relations in the chosen direction. |
| Relation selection | `film.film.directed_by` | The named entities returned by the KG interface. |
| Answer emission | `<answer>["Kyoto"]</answer>` | The full set of predicted answer entities. |

The [environment](src/opcredit/agent/environment.py) uses the active entity as the
frontier before each operation. When a relation leads to an unnamed intermediate
node, the interface expands one additional edge in both directions to find named
endpoints. This counts as one navigation hop. FTC builds its one-edge neighborhood
separately. Empty, unresolved or literal frontiers receive zero transition credit.

To adapt the graph backend, implement `name(entity)`, `predicates(entity, direction)`
and `neighbors(entity, predicate, direction, limit)` as in
[FreebaseGraph](src/opcredit/agent/kg.py). Keep entity IDs consistent across the
data loader, graph and operation records. For other ID schemes, also adapt the
Freebase predicate filter and the entity/literal checks in the
[rollout loop](src/opcredit/agent/rollout.py).

## Training

In the commands below, each shell variable points to a separate local JSON file.
Use `--help` on any launcher to inspect its arguments. Command-line values override
the JSON fields. Use underscores in JSON and hyphens on the command line.

### Supervised fine-tuning

Set `data` to `sft.jsonl` and `model` to an instruction model with a chat template.

```bash
bash scripts/train_sft.sh --config "$SFT_CONFIG"
```

SFT trains on assistant reasoning and operation tokens. It masks questions,
observations and padding, and drops over-length conversations as complete traces.
Set `NPROC_PER_NODE` for single-node distributed SFT. The launcher writes the final
model and tokenizer to `final/` inside the SFT output directory.

### Reinforcement learning

Set `model` to the SFT `final/` directory and `data` to the matching `rl.jsonl`.
The rollout workers retrieve candidates without access to reference paths.
The trainer computes credit after collecting the same-question rollouts.

```bash
bash scripts/train_rl.sh --config "$RL_CONFIG"
```

veRL launches its own Ray workers. Run this script directly. Use a separate
output directory for each run. To resume RL, keep the same SFT initialization
and supply the veRL training checkpoint via `--resume`.

### Component ablations

Start the four variants in Table 3 from the same SFT checkpoint, with the same
questions and rollout budget. The [ablation launcher](scripts/run_ablation.sh)
sets the two credit switches for each variant.

| Variant | Outcome objective | FTC objective |
| --- | --- | --- |
| `grpo` | GRPO | Off |
| `boc` | BOC | Off |
| `ftc` | GRPO | On |
| `opcredit` | BOC | On |

```bash
bash scripts/run_ablation.sh boc --config "$RL_CONFIG" --output "$BOC_OUTPUT"
```

## Code map

| Paper component | Implementation |
| --- | --- |
| SFT trajectory construction | [Data preparation](src/opcredit/data/prepare.py) · [SFT](src/opcredit/training/sft.py) |
| Decisions and rollouts | [Records](src/opcredit/records.py) · [Environment](src/opcredit/agent/environment.py) · [Rollout loop](src/opcredit/agent/rollout.py) |
| Terminal task reward | [Answer normalization and reward](src/opcredit/training/reward.py) |
| Operation credit | [BOC](src/opcredit/credit/boc.py) · [FTC](src/opcredit/credit/ftc.py) · [Span alignment](src/opcredit/credit/alignment.py) |
| Joint optimization | [Objective](src/opcredit/credit/objective.py) · [Advantage assignment](src/opcredit/training/advantages.py) · [Actor update](src/opcredit/training/actor.py) |

## Citation

```bibtex
@article{li2026opcredit,
  title   = {{OpCredit}: Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering},
  author  = {Li, Yucheng and Li, Mingyuan and Wang, Xiaxia and Cheng, Gong},
  journal = {arXiv preprint arXiv:2610.21345},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.21345}
}
```

## Acknowledgements and license

OpCredit builds on [veRL](https://github.com/verl-project/verl),
[vLLM](https://github.com/vllm-project/vllm) and
[Transformers](https://github.com/huggingface/transformers).
We thank the Freebase, CWQ, WebQSP and GrailQA teams for their resources.

Copyright 2026 OpCredit contributors. Licensed under [Apache-2.0](LICENSE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution.
