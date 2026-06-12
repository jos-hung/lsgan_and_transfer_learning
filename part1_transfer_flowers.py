import argparse, os, json, csv, random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, f1_score, accuracy_score
import matplotlib.pyplot as plt


def seed_all(seed=42):
    random.seed(seed); 
    torch.manual_seed(seed); 
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_model(arch, num_classes):
    if arch == "resnet18":
        # pretrained weights include the normalization values and recommended input size, so we can use them for transforms as well
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        # using mobilenet_v3_small as it is faster to train than resnet18 and has similar accuracy on imagenet, but you can switch to mobilenet_v3_large or resnet50 for better accuracy at the cost of speed
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError("arch must be resnet18 or mobilenet_v3_small")
    return model, weights

def add_model_layers(model, num_classes):
    if isinstance(model, models.ResNet):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif isinstance(model, models.MobileNetV3):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError("Unsupported model architecture")
    return model

def get_transforms(weights, augment):
    base = weights.transforms()
    # ImageNet normalization values used by torchvision pretrained weights
    normalize = transforms.Normalize(mean=base.mean, std=base.std)
    if augment:
        train_tf = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(), normalize,
        ])
    else:
        train_tf = base
    eval_tf = base
    return train_tf, eval_tf


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    losses, preds, ys = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        losses.append(loss.item() * x.size(0))
        preds.extend(out.argmax(1).detach().cpu().tolist())
        ys.extend(y.cpu().tolist())
    return sum(losses)/len(loader.dataset), accuracy_score(ys, preds), f1_score(ys, preds, average="macro")


def plot_history(rows, out):
    for metric in ["loss", "acc"]:
        plt.figure()
        plt.plot([r["epoch"] for r in rows], [r[f"train_{metric}"] for r in rows], label="train")
        plt.plot([r["epoch"] for r in rows], [r[f"val_{metric}"] for r in rows], label="validation")
        plt.xlabel("epoch"); plt.ylabel(metric); plt.legend(); plt.tight_layout()
        plt.savefig(Path(out)/f"{metric}_curves.png", dpi=300)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--augment", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed_all(); 
    out = Path(args.out); 
    out.mkdir(parents=True, exist_ok=True)
    device = "mps"
    
    class_len = len(os.listdir(Path(args.data)/"train"))
    # temp model to get preprocessing
    in_features = 512 if args.arch == "resnet18" else 256
    tmp, weights = build_model(args.arch, in_features)
    train_tf, eval_tf = get_transforms(weights, bool(args.augment))
    train_ds = datasets.ImageFolder(Path(args.data)/"train", transform=train_tf)
    val_ds = datasets.ImageFolder(Path(args.data)/"val", transform=eval_tf)
    test_ds = datasets.ImageFolder(Path(args.data)/"test", transform=eval_tf)
    model = add_model_layers(tmp, class_len)  # replace the last layer with the correct number of classes for the flowers dataset
    model = model.to(device)  # Ensure model is on the same device as input

    loaders ={
        "train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
    }
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    rows, best_f1 = [], -1
    for epoch in range(1, args.epochs+1):
        tr_loss, tr_acc, tr_f1 = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc, va_f1 = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        row = dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, train_f1=tr_f1,
                val_loss=va_loss, val_acc=va_acc, val_f1=va_f1)
        rows.append(row); 
        print(row)
        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save({"model": model.state_dict(), "classes": train_ds.classes, "args": vars(args)}, out/"best_model.pt")

    with open(out/"history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    plot_history(rows, out)

    ckpt = torch.load(out/"best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval(); preds=[]; ys=[]
    with torch.no_grad():
        for x,y in loaders["test"]:
            outp = model(x.to(device)); preds.extend(outp.argmax(1).cpu().tolist()); ys.extend(y.tolist())
    report = classification_report(ys, preds, target_names=train_ds.classes, digits=4)
    macro_f1 = f1_score(ys, preds, average="macro")
    with open(out/"test_report.txt", "w") as f:
        f.write(report + f"\nmacro_f1={macro_f1:.4f}\n")
    print(report); print("macro_f1", macro_f1)

if __name__ == "__main__": 
    main()
