# Typed Decisions: TypeLLM-27B

The hosted TypeLLM API scored on the `test` split of
[LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)
(400 cases, 2,000 decisions) on 2026-12-05.

TypeLLM-27B is a **general, zero-shot** model here: it never saw these workflows or
their question schemas, and nothing was fitted on `train`.

| Model configuration | TypeLLM-27B |
|---|---|
| Base model | Qwen3.8-27B |
| Weight precision | NVFP4 weights; BF16 language-model head (`RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead`) |
| Additional training | **None**; TypeLLM reads constrained label-token probabilities at inference |

The benchmark's table already lists the Qwen3.8-27B base model, scored by an outside
evaluator, at 0.661 accuracy.

| Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ | p50 latency per case | Price / 1M input |
|--:|--:|--:|--:|--:|--:|
| 0.733 | 0.581 | 0.184 | 0.095 | 555 ms | $0.05 |

By type: noul 0.793 · choice 0.753 · score 0.673

By workflow: agent_trace_observability 0.620 · customer_service 0.818 ·
invoice_processing 0.764 · security_incidents 0.730

The benchmark's own reference points: Prior 0.470, perfect factor recovery 0.704,
teacher self-agreement 0.735.

## Protocol

- One request per case, the state and all five questions together, to
  `POST https://api.typellm.ai/v1/systemone` with the API's default model. This is the
  same request shape as the benchmark's `bench/score_with_jobs.py`.
- We scored each decision with that script's `score_one` and its 10-bin ECE,
  copied verbatim into [run.py](run.py).
- One adaptation: like Jev, our System One noul answer is `{"noul": p}`, so we read it
  as `{"true": p, "false": 1 - p}`. Choice and score answers carry `probabilities` and
  were used as returned.
- The run used 4 concurrent requests from one client. Latency is client-side, end to end
  through the public endpoint.

## Files

- [predictions.jsonl](predictions.jsonl): one line per decision, `{id, workflow,
  question, type, probabilities}`, in `score_with_jobs.py`'s format, so the scores
  rescore directly against the dataset's gold.
- [results.json](results.json): the summary above.
- [answers.jsonl](answers.jsonl): each case's raw `/v1/systemone` answers and latency.
- [run.py](run.py): the runner.

## Reproduce

```bash
pip install httpx datasets
TYPELLM_API_KEY=... python evals/typed-decisions/run.py out/
```
