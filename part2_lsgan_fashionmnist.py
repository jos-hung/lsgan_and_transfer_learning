import argparse, os, csv, random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
import matplotlib.pyplot as plt
from torchmetrics.image.fid import FrechetInceptionDistance

class Generator(nn.Module):
    def __init__(self, zdim=100, ngf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(zdim, ngf*4, 4, 1, 0, bias=False), nn.BatchNorm2d(ngf*4), nn.ReLU(True),
            nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf*2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True),
            nn.ConvTranspose2d(ngf, 1, 4, 2, 1, bias=False), nn.Sigmoid()
        )
    def forward(self, z): 
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf*2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf*4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf*4, 1, 4, 1, 0)
        )
    def forward(self, x): 
        return self.net(x).view(-1) #do not forget to flatten the output to be a 1D tensor of shape (batch_size,)

def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if getattr(m, "bias", None) is not None: nn.init.zeros_(m.bias)

def plot(rows, out):
    plt.figure(); plt.plot([r["epoch"] for r in rows],[r["g_loss"] for r in rows],label="G")
    plt.plot([r["epoch"] for r in rows],[r["d_loss"] for r in rows],label="D")
    plt.xlabel("epoch"); 
    plt.ylabel("LSGAN loss"); 
    plt.legend(); 
    plt.tight_layout(); 
    plt.savefig(Path(out)/"loss_curves.png", dpi=300); plt.close()

def compute_fid(G, loader, train_device, zdim, num_images=5000):
    fid_device = "cuda:0"

    G_cpu = Generator(zdim).to(fid_device)
    G_cpu.load_state_dict(G.state_dict())
    G_cpu.eval()

    fid = FrechetInceptionDistance(
        feature=2048,
        normalize=True
    ).to(fid_device)

    count = 0

    with torch.no_grad():
        for real, _ in loader:
            real = real.to(fid_device, dtype=torch.float32)
            b = real.size(0)

            real_rgb = real.repeat(1, 3, 1, 1)
            fid.update(real_rgb, real=True)

            z = torch.randn(b, zdim, 1, 1, device=fid_device, dtype=torch.float32)
            fake = G_cpu(z)

            fake_rgb = fake.repeat(1, 3, 1, 1)
            fid.update(fake_rgb, real=False)

            count += b
            if count >= num_images:
                break

    return fid.compute().item()

def main():
    ap = argparse.ArgumentParser(); 
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--zdim", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4) 
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out=Path(args.out) 
    (out/"samples").mkdir(parents=True, exist_ok=True)
    (out/"checkpoints").mkdir(exist_ok=True)
    torch.manual_seed(42)
    device="cuda:0"
    tf = transforms.Compose([transforms.Pad(2), transforms.ToTensor()])  # 28 -> 32, grayscale, values [0,1]
    ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    G, D = Generator(args.zdim).to(device), Discriminator().to(device) # create generator and discriminator instances and move them to the same device as the input data (e.g., GPU if available)
    G.apply(weights_init); 
    D.apply(weights_init)
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5,0.999)) # please remove batas if you want to use the Adam optimizer without the modifications proposed in the original DCGAN paper, but I find that using these betas usually stabilizes training for GANs
    optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5,0.999))
    mse = nn.MSELoss()
    fixed_z = torch.randn(32,args.zdim,1,1, device=device)
    rows=[]
    for epoch in range(1,args.epochs+1):
        gl, dl = 0, 0
        for real,_ in loader:
            real=real.to(device)
            b=real.size(0)
            z=torch.randn(b,args.zdim,1,1,device=device)
            fake=G(z).detach()
            real_y=torch.ones(b,device=device)
            fake_y=torch.zeros(b,device=device)
            d_loss = 0.5*(mse(D(real),real_y) + mse(D(fake),fake_y))
            optD.zero_grad() #grad for discriminator parameters
            d_loss.backward()
            optD.step() #update discriminator parameters
            z=torch.randn(b,args.zdim,1,1,device=device)
            fake=G(z)
            g_loss=0.5*mse(D(fake),real_y)
            optG.zero_grad()
            g_loss.backward() #grad for generator parameters
            optG.step() #update generator parameters
            gl += g_loss.item()
            dl += d_loss.item()
        row={"epoch":epoch,"g_loss":gl/len(loader),"d_loss":dl/len(loader)}
        rows.append(row); print(row)
        with torch.no_grad(): utils.save_image(G(fixed_z).cpu(), out/"samples"/f"epoch_{epoch:03d}.png", nrow=8)
        torch.save({"G":G.state_dict(),"D":D.state_dict(),"args":vars(args)}, out/"checkpoints"/f"ckpt_{epoch:03d}.pt")
    
    fid_score = compute_fid(G, loader, device, args.zdim)
    print(f"FID: {fid_score:.4f}")
    with open(out/"history.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["epoch","g_loss","d_loss"])
        w.writeheader(); w.writerows(rows)
    plot(rows, out)
    with torch.no_grad(): 
        utils.save_image(G(torch.randn(32,args.zdim,1,1,device=device)).cpu(), out/"final_grid_32.png", nrow=8)

if __name__ == "__main__": 
    main()
