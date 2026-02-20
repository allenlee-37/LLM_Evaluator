# LLM Evaluator (lm-eval-harness based)

---

**Personal LM evaluation work built on top of lm-eval-harness**

This is a customized branch of lm-evaluation-harness. There are differences in API-based tests (logits-driven tasks). YAML files are adjusted to support `generate_until` and `exact_match` to avoid using `logits` or `log-probs`.

Tasks can be run with sh scripts files for better integrated tests within the team. (errors often happen in logging results and setting fewshots)

> !! Push all adjustments with clear commit messages

**Changelog 📣**

- [2024/11/22] Leaderboard Musr, Gpqa: adjust `exact_match` format
- [2024/11/21] Convert leaderboard exact_match YAMLs
  - Leaderboard > bbh_mc: boolean_expressions, causal_judgement
- [2024/11/20] Add Ko-winogrande (custom internal benchmark)
- Convert GPT API calls to `exact_match` style (no logprobability mode)

## LLM Evaluator mini SaaS features

Layered on top of this personal adaptation is a lightweight SaaS-style runner. It uses FastAPI to run model comparisons end-to-end: YAML config → execution → metric aggregation → log/JSON export.

- Model comparison runner: [`EvaluationRunner`](app/runner.py) executes multiple models on the same tasks and stores macro averages as a leaderboard.
- YAML-driven configs: [`configs`](configs) YAML is read into [`RunConfig`](app/schemas.py). Example: [configs/sample-comparison.yaml](configs/sample-comparison.yaml).
- REST + Web UI: FastAPI endpoints (`/api/configs`, `/api/runs`) plus a static dashboard [web/index.html](web/index.html).
- Logs and exports: per-run logs go to `output/logs/<run>.log`, JSON results to `output/runs/<run>/*.json`.
- Docker support: build and run via the [Dockerfile](Dockerfile).

![Architecture](docs/architecture.png)

### Quick start (local)

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000 in a browser and launch a run
```

Run directly via API:

```bash
curl -X POST http://localhost:8000/api/runs \
    -H "Content-Type: application/json" \
    -d '{"config_path": "sample-comparison.yaml", "run_name": "demo"}'
```

### Run with Docker

```bash
docker build -t llm-evaluator .
docker run -p 8000:8000 llm-evaluator
```

### YAML schema (summary)

```yaml
run_name: tiny-demo
limit: 10
tasks:
    - lambada_openai
models:
    - name: tiny-gpt2
        model: hf
        model_args: pretrained=sshleifer/tiny-gpt2
    - name: gpt2
        model: hf
        model_args: pretrained=gpt2
```

See [app/schemas.py](app/schemas.py) for all fields. JSON exports and logs are visible via UI and API.

## TODO

- Update `lm/tasks/BBH` evaluation to `exact_match` and `generate_until` (push local changes)
- Add benchmarks not yet supported by lm-eval-harness
- Add additional sh scripts

| Model          | model                                                                                                                         | model_args              |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| llama 1.0      | /vfroot/n22-model/f6e12a6705dc47f5af9f2b6bce90e0d4/93/40/e3564e474cf19dfb7e2fc364fe61/llama3.1-pro16-0827-Inst_241016         | hf                      |
| llama 2.0      | /vfroot/n22-model/f6e12a6705dc47f5af9f2b6bce90e0d4/93/40/e3564e474cf19dfb7e2fc364fe61/llama3.1-pro16-0827-Inst-nc-chat_241016 | hf                      |
| llama 3.1 8b   | pretrained=meta-llama/Llama-3.1-8B-Instruct                                                                                   | hf                      |
| midm2.0-8b     | /vfroot/n22-largeai/studio/Midm-bitext-S-Chat/midm-bitext-s-chat-200                                                          | hf                      |
| gpt4o          | model=gpt-4o                                                                                                                  | openai-chat-completions |
| solar instruct | pretrained=upstage/SOLAR-10.7B-Instruct-v1.0                                                                                  | hf                      |
| Exaone         | pretrained=LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct0                                                                              | hf                      |

#### info

This repo is branched from `LM-Evaluation-Harness 0.4.5 Release`
In case of merging with latest LM-Evaluation-Harness version please inform the repo owner: allenlee-37
This project provides a unified framework to test generative language models on a large number of different evaluation tasks.
