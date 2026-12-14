"""python train.py clouds   (CCSN rozpakowane do data/CCSN/<klasa>/*.jpg)
python train.py rain     (wymaga rain.csv z prepare.py)"""
import sys
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from common import DEVICE, EVAL_TF, TRAIN_TF, build

class Photos(Dataset):
    def __init__(self, items, tf): self.items, self.tf = items, tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, y = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), y

def main(task, epochs=15):
    torch.manual_seed(0)
    if task == "clouds":
        ds = ImageFolder("data/CCSN")
        classes, items = ds.classes, ds.samples
        tr, va = train_test_split(items, test_size=0.2, random_state=0, stratify=[y for _, y in items])
    else:
        df = pd.read_csv("rain.csv")
        classes, items = ["dry", "rain"], list(zip(df.path, df.rain))
        # podział po DNIACH - inaczej niemal identyczne klatki trafią do train i test
        a, b = next(GroupShuffleSplit(1, test_size=0.25, random_state=0).split(df, groups=df.day))
        tr, va = [items[i] for i in a], [items[i] for i in b]
    model = build(len(classes), pretrained=True)
    counts = torch.bincount(torch.tensor([y for _, y in tr]), minlength=len(classes)).float()
    loss_fn = nn.CrossEntropyLoss(weight=(len(tr) / counts.clamp(min=1)).to(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    train_dl = DataLoader(Photos(tr, TRAIN_TF), batch_size=32, shuffle=True)
    val_dl = DataLoader(Photos(va, EVAL_TF), batch_size=64)
    best = -1
    for ep in range(epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss_fn(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            probs = torch.cat([model(x.to(DEVICE)).softmax(1).cpu() for x, _ in val_dl])
        truth, pred = [y for _, y in va], probs.argmax(1).tolist()
        score = f1_score(truth, pred, average="macro")
        msg = f"epoka {ep+1}: acc={accuracy_score(truth, pred):.3f} macroF1={score:.3f}"
        if task == "rain" and len(set(truth)) == 2:
            msg += f" AUC={roc_auc_score(truth, probs[:, 1]):.3f}"
        print(msg)
        if score > best:
            best = score
            torch.save({"classes": classes, "state": model.state_dict()}, f"{task}.pt")

if __name__ == "__main__":
    main(sys.argv[1])
