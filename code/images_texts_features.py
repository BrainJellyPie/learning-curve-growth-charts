"""Features of the image and text sets: 512 features of ResNet-18 for images of MedMNIST v2 and 384 features of MiniLM for texts.
Each set contributes 12,000 random examples, and DermaMNIST contributes all of its 10,015 examples."""

import os, numpy as np, pandas as pd
from lcdb11_data import ROOT

SRC = os.environ.get("IMAGES_TEXTS", ROOT + "/external/images_texts")
OUT = SRC + "/features"
N = 12000
IMG = dict(
    pathmnist="Colon pathology",
    octmnist="Retinal OCT",
    tissuemnist="Kidney cortex",
    organamnist="Abdominal organs",
    bloodmnist="Blood cells",
    dermamnist="Skin lesions",
)
TXT = dict(
    agnews="News topics",
    imdb="Film reviews",
    emotion="Emotions",
    dbpedia="Encyclopedia",
    yahoo="Questions",
    tweetemoji="Emoji",
)
if __name__ == "__main__":
    import torch

    os.makedirs(OUT, exist_ok=True)
    from transformers import AutoModel, AutoTokenizer, ResNetModel

    r = np.random.default_rng(0)
    q = lambda y: np.unique(y, return_inverse=True)[1]
    net = ResNetModel.from_pretrained("microsoft/resnet-18").eval()
    mu, sd = (
        torch.tensor([0.485, 0.456, 0.406])[None, :, None, None],
        torch.tensor([0.229, 0.224, 0.225])[None, :, None, None],
    )
    for s in IMG:
        if os.path.exists(f"{OUT}/{s}.npz"):
            continue
        z = np.load(f"{SRC}/img/{s}.npz")
        X = np.concatenate([z["train_images"], z["val_images"], z["test_images"]])
        y = np.concatenate([z["train_labels"], z["val_labels"], z["test_labels"]]).ravel()
        i = r.permutation(len(X))[:N]
        X, y = X[i], y[i]
        X = np.repeat(X[..., None], 3, -1) if X.ndim == 3 else X
        F = []
        with torch.no_grad():
            for b in range(0, len(X), 128):
                x = torch.tensor(X[b : b + 128]).float().permute(0, 3, 1, 2) / 255
                x = torch.nn.functional.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
                F.append(net((x - mu) / sd).pooler_output[:, :, 0, 0].numpy())
        np.savez_compressed(f"{OUT}/{s}.npz", X=np.concatenate(F).astype(np.float32), y=q(y))
        print(s, len(X), len(set(y)), flush=True)
    m = "sentence-transformers/all-MiniLM-L6-v2"
    tok, net = AutoTokenizer.from_pretrained(m), AutoModel.from_pretrained(m).eval()
    for s in TXT:
        if os.path.exists(f"{OUT}/{s}.npz"):
            continue
        d = pd.read_parquet(f"{SRC}/txt/{s}.parquet")
        tc = "question_title" if s == "yahoo" else "content" if s == "dbpedia" else "text"
        yc = "topic" if s == "yahoo" else "label"
        d = d.iloc[r.permutation(len(d))[:N]]
        X, y = [str(v)[:600] for v in d[tc]], d[yc].values
        o = np.argsort([len(v) for v in X])
        F = np.zeros((len(X), 384), np.float32)
        with torch.no_grad():
            for b in range(0, len(X), 128):
                i = o[b : b + 128]
                e = tok([X[a] for a in i], padding=True, truncation=True, max_length=64, return_tensors="pt")
                h = net(**e).last_hidden_state
                a = e["attention_mask"][..., None].float()
                v = (h * a).sum(1) / a.sum(1)
                F[i] = torch.nn.functional.normalize(v, dim=1).numpy()
        np.savez_compressed(f"{OUT}/{s}.npz", X=F, y=q(y))
        print(s, len(X), len(set(y)), flush=True)
