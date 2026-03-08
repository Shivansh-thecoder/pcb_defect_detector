import torch
import cv2
import numpy as np
import gradio as gr
from torchvision import transforms
from src.model import PCBDefectCNN

DEFECT_NAMES = [
    'Open Circuit',
    'Short Circuit',
    'Mouse Bite',
    'Spur',
    'Copper Protrusion',
    'Pin Hole',
    'No Defect'
]

DEFECT_COLORS = {
    'Open Circuit':      '🔴',
    'Short Circuit':     '🟠',
    'Mouse Bite':        '🟡',
    'Spur':              '🟢',
    'Copper Protrusion': '🔵',
    'Pin Hole':          '🟣',
    'No Defect':         '✅'
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = PCBDefectCNN(num_classes=7)
model.load_state_dict(torch.load(
    'results/best_model.pth',
    map_location=device,
    weights_only=True
))
model = model.to(device)
model.eval()
print(f"Model loaded on {device}")

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def predict(image):
    img    = np.array(image)
    img    = cv2.resize(img, (224, 224))
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs   = torch.softmax(outputs, dim=1)[0]

    pred_idx  = probs.argmax().item()
    pred_name = DEFECT_NAMES[pred_idx]
    pred_conf = probs[pred_idx].item() * 100
    emoji     = DEFECT_COLORS[pred_name]

    result  = f"## {emoji} {pred_name}\n"
    result += f"**Confidence: {pred_conf:.1f}%**\n\n"
    result += "---\n"
    result += "### All Class Probabilities:\n"

    sorted_probs = sorted(
        enumerate(probs.tolist()),
        key=lambda x: x[1],
        reverse=True
    )

    for idx, prob in sorted_probs:
        name   = DEFECT_NAMES[idx]
        pct    = prob * 100
        bar    = '█' * int(pct / 5) + '░' * (20 - int(pct / 5))
        result += f"`{name:20s}` {bar} {pct:.1f}%\n"

    return result

with gr.Blocks(title="PCB Defect Detector") as app:

    gr.Markdown("# 🔬 PCB Defect Detector")
    gr.Markdown("Upload a PCB image to detect manufacturing defects using a CNN trained from scratch.")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload PCB Image")
            detect_btn  = gr.Button("🔍 Detect Defect", variant="primary")

        with gr.Column():
            output_text = gr.Markdown(label="Detection Result")

    detect_btn.click(fn=predict, inputs=image_input, outputs=output_text)

    gr.Markdown("---")
    gr.Markdown("**Model:** CNN from scratch | **Dataset:** DeepPCB | **Classes:** 7 | **Accuracy:** 84%")

if __name__ == "__main__":
    app.launch()