"""Train DigitCNN on MNIST (downloads automatically)."""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DigitCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    norm = transforms.Normalize((0.1307,), (0.3081,))
    tr = datasets.MNIST("data", True, download=True, transform=transforms.Compose(
        [transforms.RandomAffine(10, translate=(0.1, 0.1)), transforms.ToTensor(), norm]))
    te = datasets.MNIST("data", False, download=True, transform=transforms.Compose([transforms.ToTensor(), norm]))
    tr_dl, te_dl = DataLoader(tr, a.bs, shuffle=True), DataLoader(te, 512)

    model = DigitCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * len(tr_dl))
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(a.epochs):
        model.train()
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
            sched.step()
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in te_dl:
                correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
        print(f"epoch {ep + 1}: test accuracy {correct / len(te):.4f}")
    torch.save(model.state_dict(), "digit_cnn.pth")
    print("saved digit_cnn.pth")


if __name__ == "__main__":
    main()
