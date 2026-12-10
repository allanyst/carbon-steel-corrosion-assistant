# Predicting first-year carbon steel corrosion, and asking for it in plain words

Course project for the Costa Rica Big Data School 2026, *From Tokens to Inference* (capstone hackathon).

- **Try it in your browser:** [Corrosion Assistant on Hugging Face Spaces](https://huggingface.co/spaces/plasmallan/corrosion-assistant). A static page: Qwen3-0.6B runs in the visitor's browser with transformers.js (about 600 MB, downloaded once), so it needs no server.
- **Model:** [plasmallan/carbon-steel-corrosion-rf](https://huggingface.co/plasmallan/carbon-steel-corrosion-rf) (model card with the full evaluation).
- **LoRA adapter:** [plasmallan/qwen3-0.6b-corrosion-extractor-lora](https://huggingface.co/plasmallan/qwen3-0.6b-corrosion-extractor-lora), Qwen3-0.6B fine-tuned to turn a site description into the JSON of inputs.

## The two questions

1. **Machine learning:** can a flexible model beat the ISO 9223:2012 dose-response function at predicting the first-year corrosion of carbon steel **at sites it has never seen**, using the same four inputs (temperature, relative humidity, SO₂ and chloride deposition)?
2. **Language model:** can Qwen3-0.6B, running on 3 CPU cores, turn an engineer's plain-language description of a site into those inputs **without inventing values**, so that the prediction and its uncertainty can be given as advice?

## Answers

**1. No.** Cross-validation grouped by site said yes; the independent test, scored once, said no.

| Method | CV RMSE (log10) | Independent RMSE, tier A/B, n = 83 | Typical factor |
|---|---|---|---|
| ISO 9223 formula | 0.247 | **0.469** | ×/÷ 2.9 |
| Gradient boosting, all ERA5 covariates | **0.217** | 0.486 | ×/÷ 3.1 |
| Random forest, ISO inputs (used by the app) | 0.227 | 0.505 | ×/÷ 3.2 |
| Training median | 0.359 | 0.531 | ×/÷ 3.4 |

- The standard is good enough in **C3**; every method overestimates **C2** (about 1.7 times) and underestimates **CX** by 7 to 10 times (only 2 CX records out of 617 in training).
- 90 % intervals calibrated on the training sites covered only 60 to 70 % of the independent records, for the models and for the formula alike: a shift between data sets, not overfitting. Margins recalibrated on the independent records are ×/÷ 1.7 to 2.0 (50 %) and ×/÷ 7 to 9 (90 %).

**2. Yes, with a guard.** "Qwen reads, Python decides": Qwen proposes a JSON, and a guard keeps a value only if the message supports it (the number is written in a phrase that names its quantity, a distance has its unit, an environment label has a supporting word, the place appears in the message).

| 20 messages × 7 fields = 140 slots | Qwen alone | Qwen + guard |
|---|---|---|
| correct | 127 (90.7 %) | **136 (97.1 %)** |
| invented | 9 | **0** |
| wrong | 3 | **0** |
| missed | 1 | 4 |

In the browser version (Qwen3-0.6B quantized to 4 bits, on WebGPU) the same 140 slots gave 92.1 % for Qwen alone (6 invented) and 96.4 % with the guard (0 invented, 1 wrong: "Liberia city" for "Liberia"). Anyone can rerun this test on the Space.

**2b. Fine-tuning instead of examples (LoRA).** The prompt above needs three worked examples (449 tokens). A LoRA adapter (rank 16, 1.67 % of the weights) trained for 79 min on 3 CPU cores with 400 synthetic messages, half in Spanish, does better with a one-sentence instruction (123 tokens):

| Same 140 slots | correct alone | invented alone | correct + guard | invented + guard |
|---|---|---|---|---|
| A. Base + 3 worked examples | 90.7 % | 9 | 97.1 % | 0 |
| B. Base + one-sentence instruction | 70.7 % | 21 | 85.0 % | 1 |
| **C. LoRA + one-sentence instruction** | **98.6 %** | **0** | **98.6 %** | **0** |

Without examples the base model reads the numbers but breaks the format (it returns "Warehouse in an industrial park in Heredia" as the location), and that is exactly what the adapter learned. Its two remaining errors are omissions (the environment of "Rural school" and "Factory roof"), the safe kind of error. The guard stays in the app: it removed nothing from the adapter's answers here, but it is what guarantees that no value is invented. The browser app still uses the base model with examples; running the adapter there would need it merged and converted to ONNX.

Missing inputs are filled by documented rules (ERA5 climate at the place, the nearest measured site, ISO 9223 pollution levels), each with a range and a source, and the answer gives both the model and the formula, a likely (50 %) and a wide (90 %) range, and what to measure (ISO 9225) to narrow it.

## Repository map

| Path | What it is |
|---|---|
| `FinalProject_ML.ipynb` | Data checks, ISO 9223 baseline, site-grouped CV, independent test, error by class, conformal intervals, Costa Rica case, export of `corrosion_model.joblib` |
| `FinalProject_Chatbot.ipynb` | Qwen3-0.6B extraction, guard, gap filling, prediction with scenarios, fact sheet, evaluation on 20 messages |
| `FinalProject_LoRA.ipynb` | LoRA fine-tuning of Qwen3-0.6B for the extraction (synthetic data, CPU training, evaluation A/B/C, publication of the adapter) |
| `lora/` | `make_dataset.py` (the synthetic message generator), `lora_train.py` (the training script, run in the background) and the generated `train.jsonl` / `val.jsonl` |
| `corrosion_model.joblib` | The exported model, margins and measured-site table (also on Hugging Face) |
| `web/` | The static app published on Hugging Face Spaces: `index.html`, `app.js` (transformers.js), `logic.js` (a line-by-line JavaScript port of the chatbot code, with identical outputs on 22 test cases) and `data/` (the random forest exported to JSON, checked against scikit-learn on 200 inputs) |
| `app/` | The same assistant as a Gradio app (`app.py` and `corrosion_assistant.py`); Gradio Spaces need a PRO subscription, so it runs locally or on a JupyterHub server |
| `data/` | The harmonised dataset (Nguyen 2026, CC BY 4.0) and `ATTRIBUTION.md` |
| `requirements.txt` | Package versions used to run the notebooks |

## How to run

```bash
pip install -r requirements.txt
jupyter lab                      # run FinalProject_ML.ipynb first (it writes corrosion_model.joblib), then FinalProject_Chatbot.ipynb, then FinalProject_LoRA.ipynb (needs peft)
cd web && python -m http.server 8000   # the static app, at http://localhost:8000 (Chrome, Edge or Brave)
cd app && pip install -r requirements.txt gradio && python app.py   # the Gradio app, at http://127.0.0.1:7860
```

The Gradio app uses `corrosion_model.joblib` from the repository root (or downloads it from Hugging Face) and downloads Qwen3-0.6B on first start, unless `QWEN_DIR` points to a local copy. On a remote server such as TACC's JupyterHub, `GRADIO_SHARE=1` makes Gradio print a temporary public link for a demo:

```bash
cd app
HF_HOME=~/work/ls6/.hf-cache QWEN_DIR=~/work/ls6/Qwen3-0.6B GRADIO_SHARE=1 python app.py
```

The chatbot notebook downloads Qwen3-0.6B (about 1.5 GB) and calls the Open-Meteo geocoding and ERA5 archive APIs. Everything ran on a CPU-only JupyterLab server at TACC (3 cores, 10 GB memory limit). The LoRA training fits in that limit only with the two memory savings described in its notebook (logits only at the answer positions, gradient checkpointing).

## Data and citation

The harmonised dataset is by T.-T. Nguyen (BRIDGE Research Group, University of Transport Ho Chi Minh City): [Mendeley Data, ysr7wy3y7z](https://data.mendeley.com/datasets/ysr7wy3y7z/1), CC BY 4.0. The exposure values come from the published programmes and studies listed in `data/ATTRIBUTION.md`, which must be cited together with the dataset. We did not collect any of these records; our contribution is the evaluation design and the assistant.

## License

Code (notebooks, `app/`, `web/` and `lora/`): MIT, see `LICENSE`. The LoRA adapter on Hugging Face: Apache 2.0, like Qwen3. Data in `data/`: CC BY 4.0, by their authors. The model file and `web/data/` are derived from those data and are shared under CC BY 4.0.

## Author

Allan Josué González Villalobos, Universidad de Costa Rica. Built with the course's AI-collaborator workflow (Claude) on TACC's Cyclone JupyterHub.
