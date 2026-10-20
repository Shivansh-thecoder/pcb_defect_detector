"""Gradio demo with lazy loading and honest multi-label predictions."""

import argparse
from pathlib import Path
import time

import gradio as gr
import torch

from src.checkpoint import load_checkpoint
from src.dataset import DEFECT_NAMES
from src.transforms import get_transforms


class Predictor:
    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint)
        self.model = None
        self.metadata = None
        self.transform = get_transforms()[1]

    def predict(self, image):
        if image is None:
            raise gr.Error("Upload a PCB image first.")
        if self.model is None:
            try:
                self.model, self.metadata = load_checkpoint(self.checkpoint)
            except (FileNotFoundError, ValueError, RuntimeError) as error:
                raise gr.Error(str(error)) from error
        started = time.perf_counter()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            scores = self.model(tensor).sigmoid()[0].tolist()
        threshold = self.metadata["threshold"]
        selected = [name for name, score in zip(DEFECT_NAMES, scores) if score >= threshold]
        status = ", ".join(selected) if selected else "No defect score exceeds the threshold"
        result = f"### {status}\n\nDecision threshold: {threshold:.2f}. Multiple types may be present.\n\n"
        result += "| Defect type | Model score |\n|---|---:|\n"
        for name, score in sorted(zip(DEFECT_NAMES, scores), key=lambda pair: pair[1], reverse=True):
            result += f"| {name} | {score:.3f} |\n"
        result += f"\nCPU preprocessing + inference: {(time.perf_counter() - started) * 1000:.1f} ms.\n\n"
        result += "Scores are uncalibrated. A low score does not certify a board as defect-free."
        return result


def create_app(checkpoint="runs/baseline/best_model.pt"):
    predictor = Predictor(checkpoint)
    with gr.Blocks(title="PCB Defect Inspector") as demo:
        gr.Markdown(
            "# PCB Defect Inspector\nA from-scratch CNN baseline for six defect types in DeepPCB images."
        )
        if not Path(checkpoint).is_file():
            gr.Markdown(
                "**Model unavailable.** Train a v2 model and restart with its checkpoint to enable predictions."
            )
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", image_mode="RGB", label="PCB image")
                button = gr.Button("Inspect image", variant="primary")
            output = gr.Markdown(label="Inspection result")
        button.click(predictor.predict, inputs=image_input, outputs=output, api_name="predict")
        gr.Markdown(
            "Research demo for image-level classification. It does not locate defects or replace manufacturing inspection. "
            "Performance must be measured on a held-out dataset; no verified benchmark is bundled."
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/baseline/best_model.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    torch.set_num_threads(2)
    create_app(args.checkpoint).launch(server_name=args.host, server_port=args.port)
