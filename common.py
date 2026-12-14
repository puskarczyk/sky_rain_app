import torch
from torch import nn
from torchvision import models, transforms as T

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.3, 0.3, 0.2), T.ToTensor(), NORM])

def build(n_classes, pretrained=False):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    m = models.mobilenet_v3_small(weights=weights)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    return m.to(DEVICE)

def load(path):
    ck = torch.load(path, map_location=DEVICE)
    m = build(len(ck["classes"]))
    m.load_state_dict(ck["state"])
    return m.eval(), ck["classes"]
