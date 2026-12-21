"""Candidate roof models for Colab (requires torch and torchvision).

All candidates see the same center 24 pixels, resized to 96x96. No brightness
augmentation: the target roof categories are partly defined by reflectance.
"""
from __future__ import annotations
import numpy as np

CANDIDATES = ("resnet18_rgb", "resnet18_rgbn", "efficientnet_b0_rgb")


def build_candidate(name, *, pretrained):
    import torch
    import torch.nn as nn
    from torchvision import models
    if name not in CANDIDATES:
        raise ValueError("Unknown model")
    if name=="efficientnet_b0_rgb":
        model=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1]=nn.Linear(model.classifier[1].in_features,3)
    else:
        model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        if name=="resnet18_rgbn":
            old=model.conv1
            new=nn.Conv2d(4,old.out_channels,old.kernel_size,old.stride,old.padding,bias=False)
            with torch.no_grad():
                new.weight[:,:3].copy_(old.weight)
                new.weight[:,3:4].copy_(old.weight.mean(1,keepdim=True))
            model.conv1=new
        model.fc=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
    return model


def input_tensor(name,rows,pictures):
    import torch
    import torch.nn.functional as F
    channels=4 if name=="resnet18_rgbn" else 3
    arr=np.stack([pictures[x] for x in rows.osm_id])
    if arr.ndim!=4 or arr.shape[1]<channels or arr.shape[2:]!=(32,32):
        raise ValueError("Expected cached NAIP crops with shape N x 4 x 32 x 32")
    x=torch.tensor(arr[:,:channels,4:28,4:28],dtype=torch.float32)/255
    x=F.interpolate(x,size=(96,96),mode="bilinear",align_corners=False)
    mean=torch.tensor([.485,.456,.406,.45][:channels]).view(1,channels,1,1)
    std=torch.tensor([.229,.224,.225,.225][:channels]).view(1,channels,1,1)
    return (x-mean)/std


def predict_candidate(model,name,rows,pictures,*,batch_size=128):
    import torch
    device=next(model.parameters()).device
    model.eval()
    result=[]
    with torch.no_grad():
        for start in range(0,len(rows),batch_size):
            x=input_tensor(name,rows.iloc[start:start+batch_size],pictures).to(device)
            result.append(model(x).softmax(1).cpu().numpy())
    if not result:
        raise ValueError("No images to predict")
    return np.concatenate(result)


def train_candidate(name, frame, pictures, *, seed=2027, epochs=12):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_candidate(name,pretrained=True).to(device)
    X=input_tensor(name,frame,pictures)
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
    def predict(rows):
        return predict_candidate(model,name,rows,pictures)
    return model,predict


def save_frozen(model,name,threshold,brightness_rule,path):
    """Private checkpoint for an unchanged external evaluation."""
    import torch
    if name not in CANDIDATES or not 0<=threshold<=1:
        raise ValueError("Invalid frozen model metadata")
    lo,hi=map(float,brightness_rule)
    if not 0<=lo<hi<=1:
        raise ValueError("Invalid baseline thresholds")
    torch.save({"format_version":1,"architecture":name,"threshold":float(threshold),
                "brightness_rule":[lo,hi],
                "state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}},path)


def load_frozen(path):
    import torch
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
    if ckpt.get("format_version")!=1:
        raise ValueError("Unsupported checkpoint")
    name=ckpt["architecture"]
    model=build_candidate(name,pretrained=False)
    model.load_state_dict(ckpt["state_dict"],strict=True)
    model.eval()
    return model,name,float(ckpt["threshold"]),tuple(ckpt["brightness_rule"])
