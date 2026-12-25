from pathlib import Path
import torch
import torchvision

DATA = Path(__file__).resolve().parents[1] / "data"
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def load(device):
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = torchvision.datasets.CIFAR10(DATA, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
        x = ((x - MEAN) / STD).to(device)
        y = torch.tensor(ds.targets).to(device)
        out[split] = (x, y)
    return out


def augment(x, gen):
    """Random crop (reflect-pad 4) + horizontal flip, on GPU."""
    b = x.shape[0]
    flip = torch.rand(b, device=x.device, generator=gen) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")          # (b, 3, 40, 40)
    i = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    j = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    idx = torch.arange(32, device=x.device)
    rows = (i.view(-1, 1) + idx).view(b, 1, 32, 1).expand(b, 3, 32, 40)
    xp = xp.gather(2, rows)                                                  # (b, 3, 32, 40)
    cols = (j.view(-1, 1) + idx).view(b, 1, 1, 32).expand(b, 3, 32, 32)
    return xp.gather(3, cols)
