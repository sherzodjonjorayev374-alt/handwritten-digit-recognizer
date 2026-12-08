"""Draw a digit and let the CNN guess it."""
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F

from model import DigitCNN

model = DigitCNN()
model.load_state_dict(torch.load("digit_cnn.pth", map_location="cpu"))
model.eval()


def predict(sketch):
    if sketch is None:
        return {}
    img = sketch["composite"] if isinstance(sketch, dict) else sketch
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:
        img = img[..., :3].mean(-1) if img.shape[-1] >= 3 else img[..., 0]
    if img.mean() > 127:  # white background -> invert to MNIST style
        img = 255 - img
    x = torch.tensor(img / 255.0)[None, None]
    x = F.interpolate(x, size=(28, 28), mode="area")
    x = (x - 0.1307) / 0.3081
    with torch.no_grad():
        p = torch.softmax(model(x.float())[0], 0)
    return {str(i): float(p[i]) for i in range(10)}


gr.Interface(predict, gr.Sketchpad(), gr.Label(num_top_classes=3),
             title="✍️ Handwritten Digit Recognizer", live=True).launch()
