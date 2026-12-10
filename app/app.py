"""Corrosion Assistant (Gradio app).

Qwen3-0.6B turns a plain-language description of a site into the four ISO 9223 inputs,
a guard keeps only what the message really says, documented rules fill the gaps, and both the
ML model and the ISO 9223 formula estimate the first-year corrosion of carbon steel.
"""
import os
from pathlib import Path

import gradio as gr
from huggingface_hub import hf_hub_download

import corrosion_assistant as ca

HERE = Path(__file__).resolve().parent
MODEL_REPO = os.environ.get("MODEL_REPO", "plasmallan/carbon-steel-corrosion-rf")
PROJECT_URL = os.environ.get("PROJECT_URL", "https://gitlab.com/plasmallan/carbon-steel-corrosion-assistant")
# The model file: next to the repository root if it is there (git clone), otherwise from Hugging Face
LOCAL_MODEL = HERE.parent / "corrosion_model.joblib"
MODEL_FILE = os.environ.get("MODEL_FILE") or (str(LOCAL_MODEL) if LOCAL_MODEL.exists()
                                              else hf_hub_download(MODEL_REPO, "corrosion_model.joblib"))
# Qwen: a local folder if QWEN_DIR is set (for example the one downloaded by the chatbot notebook)
QWEN_SOURCE = os.environ.get("QWEN_DIR", "Qwen/Qwen3-0.6B")

ca.load_artifact(MODEL_FILE)
ca.load_qwen(QWEN_SOURCE, threads=int(os.environ.get("THREADS", "3")))


def answer(message, friendly):
    message = (message or "").strip()
    if not message:
        return "Describe the site: place, climate, pollution or distance to the sea.", {}
    facts, rejected, reply = ca.extract_facts(message)
    filled = ca.fill_gaps(facts)
    result = ca.predict_range(filled)
    sheet = ca.fact_sheet(facts, filled, result, rejected)
    text = sheet
    if friendly:
        wording = ca.qwen_wording(sheet, message)
        text = wording or sheet + "\n\n(Qwen's wording added numbers, so the fact sheet is shown.)"
    trace = {"Qwen's raw reply": reply,
             "kept by the guard": {k: v for k, v in facts.items() if v is not None},
             "removed by the guard": [f"{k} = {v}" for k, v in rejected]}
    return text.replace("\n", "  \n"), trace     # two spaces keep the line breaks in Markdown


INTRO = f"""
# Carbon steel corrosion assistant
Describe a site in plain words (English or Spanish). **Qwen3-0.6B reads** the message and proposes the inputs;
**Python decides**: a guard keeps only values that are really in your message, documented rules fill in what is
missing (ERA5 climate, nearby measured sites, ISO 9223 pollution levels), and two methods estimate the
first-year corrosion of carbon steel: a random forest and the ISO 9223 dose-response function.

This is a screening tool from a course project (CRBDS 2026), not a design value: at new sites both methods are
typically off by a factor of 3, and by up to 10 at the most corrosive sites (class CX).
Details, data and evaluation: [project repository]({PROJECT_URL}) · [model card](https://huggingface.co/{MODEL_REPO}).
"""

EXAMPLES = [
    ["I'm planning to build a bridge near the coast in Puntarenas. The SO2 is 5 and chlorides are 80. What should I expect?"],
    ["Puente en Puntarenas, a unos 300 m de la playa. La temperatura es de 28 grados; no sé el SO2."],
    ["Steel roof in an industrial area of Cartago."],
    ["Rural school in Pérez Zeledón, 22 degrees and 85% humidity."],
    ["Muelle en Caldera, a 100 m del mar."],
]

with gr.Blocks(title="Carbon steel corrosion assistant") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=2):
            message = gr.Textbox(label="Your site", lines=3,
                                 placeholder="Example: steel tank 200 m from the sea in Limón, humidity 86 %")
            friendly = gr.Checkbox(label="Let Qwen reword the answer (numbers are still checked)", value=False)
            button = gr.Button("Estimate", variant="primary")
            gr.Examples(EXAMPLES, inputs=[message])
        with gr.Column(scale=3):
            output = gr.Markdown(label="Answer")
            with gr.Accordion("What Qwen extracted and what the guard removed", open=False):
                trace = gr.JSON(label="Trace")
    button.click(answer, inputs=[message, friendly], outputs=[output, trace])
    message.submit(answer, inputs=[message, friendly], outputs=[output, trace])

if __name__ == "__main__":
    # GRADIO_SHARE=1 prints a temporary public link (useful on a remote JupyterHub such as TACC)
    demo.launch(share=os.environ.get("GRADIO_SHARE") == "1")
