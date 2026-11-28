import torch
from torch.utils.flop_counter import FlopCounterMode


def count_flops(model, x):
    with FlopCounterMode(display=False) as counter:
        model(x)
    return counter.get_total_flops()


@torch.no_grad()
def benchmark(models):
    # One prediction (batch of 1)
    x = torch.randn(1, 32)

    print(f"{'model':<16} | {'params':>10} | {'MFLOPs':>8}")
    for name, m in models.items():
        model = m["model"].cpu().eval()
        params = sum(p.numel() for p in model.parameters())
        flops = count_flops(model, x)
        print(f"{name:<16} | {params:>10,} | {flops / 1e6:>8.3f}")
