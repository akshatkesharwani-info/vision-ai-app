import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def prepare_image(img):
    img = img.convert("L").resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0
    return torch.tensor(arr).unsqueeze(0).unsqueeze(0)


def load_model(model_path, num_classes):
    model = SmallCNN(num_classes)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def predict_image(model, img, class_names, threshold=0.6):
    x = prepare_image(img)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top_prob, top_index = torch.max(probs, 0)
    label = class_names[int(top_index)]
    confidence = float(top_prob)

    order = torch.argsort(probs, descending=True)[:3]
    top3 = []
    for i in order:
        top3.append({"class": class_names[int(i)], "probability": round(float(probs[int(i)]), 3)})

    if label.startswith("Other"):
        decision = "not a supported item"
    elif confidence < threshold:
        decision = "not sure"
    else:
        decision = label

    return {"decision": decision, "predicted_class": label, "confidence": round(confidence, 3), "top3": top3}
