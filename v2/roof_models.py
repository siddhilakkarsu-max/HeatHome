"""Candidate roof models for Colab (requires torch and torchvision).

All candidates see the same center 24 pixels, resized to 96x96. No brightness
augmentation: the target roof categories are partly defined by reflectance.
"""
from __future__ import annotations
import numpy as np

CANDIDATES = ("resnet18_rgb", "resnet18_rgbn", "efficientnet_b0_rgb")


def train_candidate(name, frame, pictures, *, seed=2027, epochs=12):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models

    if name not in CANDIDATES:
        raise ValueError("Unknown model")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channels=4 if name=="resnet18_rgbn" else 3

    def input_tensor(rows):
        arr=np.stack([pictures[x] for x in rows.osm_id])
        if arr.ndim!=4 or arr.shape[1]<channels or arr.shape[2:]!=(32,32):
            raise ValueError("Expected cached NAIP crops with shape N x 4 x 32 x 32")
        x=torch.tensor(arr[:,:channels,4:28,4:28],dtype=torch.float32)/255
        x=F.interpolate(x,size=(96,96),mode="bilinear",align_corners=False)
        mean=torch.tensor([.485,.456,.406,.45][:channels]).view(1,channels,1,1)
        std=torch.tensor([.229,.224,.225,.225][:channels]).view(1,channels,1,1)
        return (x-mean)/std

    if name=="efficientnet_b0_rgb":
        model=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1]=nn.Linear(model.classifier[1].in_features,3)
    else:
        model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if channels==4:
            old=model.conv1
            new=nn.Conv2d(4,old.out_channels,old.kernel_size,old.stride,old.padding,bias=False)
            with torch.no_grad():
                new.weight[:,:3].copy_(old.weight)
                new.weight[:,3:4].copy_(old.weight.mean(1,keepdim=True))
            model.conv1=new
        model.fc=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
    model=model.to(device)
    X=input_tensor(frame)
    Y=torch.tensor(frame.y.to_numpy(),dtype=torch.long)
    counts=np.bincount(frame.y,minlength=3)
    if not counts.all():
        raise ValueError("Every class needs training labels")
    weights=torch.tensor(counts.sum()/counts/3,dtype=torch.float32,device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    for epoch in range(epochs):
        model.train()
        total=0.
        for idx in torch.randperm(len(frame)).split(32):
            x=X[idx]
            if rng.random()<.5:x=x.flip(2)
            if rng.random()<.5:x=x.flip(3)
            x=torch.rot90(x,int(rng.integers(4)),(2,3))
            loss=F.cross_entropy(model(x.to(device)),Y[idx].to(device),weight=weights)
            optimizer.zero_grad();loss.backward();optimizer.step()
            total+=float(loss.item())*len(idx)
        print(f"{name}: epoch {epoch+1}/{epochs}, training loss {total/len(frame):.4f}")

    @torch.no_grad()
    def predict(rows):
        model.eval()
        return np.concatenate([model(x.to(device)).softmax(1).cpu().numpy()
                               for x in input_tensor(rows).split(128)])

    return model,predict
