<h1 align="center">✍️ Handwritten Digit Recognizer</h1>
<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Dataset-MNIST-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">Draw a digit in the browser — a convolutional neural network recognizes it instantly.</p>

## 🏗️ Architecture
```
[1x28x28] → Conv-BN-ReLU x2 → MaxPool → Dropout   (32 ch)
          → Conv-BN-ReLU x2 → MaxPool → Dropout   (64 ch)
          → FC 256 → Dropout → FC 10
```
Training: data augmentation (affine), Adam + OneCycle LR. Test accuracy is printed after each epoch.

## 🚀 Usage
```bash
pip install -r requirements.txt
python train.py --epochs 5
python app.py
```

## 📄 License
MIT © Sherzodjon Jorayev
