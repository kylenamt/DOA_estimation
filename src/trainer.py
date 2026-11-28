import json
import math
import os

import torch
import torch.nn.functional as F

from src.data_generation import TRAIN, generate_snapshot_dataset, impairment_matrix


def closest_sq_err(est, true):
    closest = []
    for i in range(true.shape[1]):
        sq_err = (est - true[:, i].unsqueeze(1)) ** 2
        closest.append(sq_err.min(dim=1).values)
    return torch.stack(closest, dim=1)


def closest_loss(est, true):
    return torch.sqrt(closest_sq_err(est, true).mean() + 1e-12)


def sorted_loss(est, true):
    return torch.sqrt(((est.sort(1).values - true) ** 2).mean() + 1e-12)


def compute_loss(outputs, k, doa, doa_loss):
    # Classification loss
    probs, doa_heads = outputs[0], outputs[1:]
    loss = F.nll_loss(torch.log(probs + 1e-8), k)

    # DOA loss, head of the true K
    sq_err, n = 0.0, 0
    for K in range(1, 5):
        mask = k == K - 1
        est, true = doa_heads[K - 1][mask], doa[mask, :K]
        loss = loss + doa_loss(est, true)
        se = closest_sq_err(est, true)
        sq_err, n = sq_err + se.sum(), n + se.numel()
    return loss, sq_err, n


@torch.no_grad()
def evaluate(model, val, batch_size, doa_loss):
    model.eval()
    x, k, doa = val

    # Accumulate over batches
    loss, correct, sq_err, n_doa = 0.0, 0, 0.0, 0
    for i in range(0, len(k), batch_size):
        out = model(x[i:i + batch_size])
        l, se, n = compute_loss(out, k[i:i + batch_size], doa[i:i + batch_size], doa_loss)
        loss += l.item() * len(out[0]) / len(k)
        correct += (out[0].argmax(1) == k[i:i + batch_size]).sum().item()
        sq_err, n_doa = sq_err + se.item(), n_doa + n
    return loss, correct / len(k), math.sqrt(sq_err / n_doa)


def make_sampler(snr_range, impaired):
    half_fov, amp_range = TRAIN["half_fov"], TRAIN["amp_range"]

    # Fresh shuffled batch: K = 1..4, SNR evenly over snr_range
    def sample(n, seed):
        x, k, doa = generate_snapshot_dataset(1, 4, 16, torch.linspace(*snr_range, n // 4), -half_fov, half_fov,
                                              1, amp_range, seed=seed)
        perm = torch.randperm(n, device="cuda")
        x, k, doa = x[perm], k[perm], doa[perm] / half_fov

        # Impairments on 10 % of the batch: 5 % medium, 5 % high
        if impaired:
            m = n // 20
            y = torch.complex(x[:2 * m, :16], x[:2 * m, 16:])
            h = torch.cat([impairment_matrix(m, 16, "medium"), impairment_matrix(m, 16, "high")])
            y = (h @ y[:, :, None])[:, :, 0]
            x[:2 * m] = torch.cat([y.real, y.imag], 1)
        return x, k, doa

    return sample


def train(model, sample, val, steps, lr, out_dir, doa_loss, optimizer, batch_size=4000, eval_every=2000):
    os.makedirs(out_dir, exist_ok=True)
    model.cuda()

    # Adam or SGD with momentum (paper), 2 % warm-up, cosine decay
    if optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    warmup = steps // 50
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * s / steps)))

    # Resume from checkpoint
    history = {"step": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_rmse": []}
    start, best_loss = 1, float("inf")
    if os.path.exists(f"{out_dir}/checkpoint.pth"):
        ckpt = torch.load(f"{out_dir}/checkpoint.pth")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start, best_loss, history = ckpt["step"] + 1, ckpt["best_loss"], ckpt["history"]

    with open(f"{out_dir}/train.log", "a" if start > 1 else "w") as log_file:
        def log(line):
            print(line)
            log_file.write(line + "\n")
            log_file.flush()

        log(f"steps {steps} | {optimizer} | lr {lr} | batch {batch_size} | parameters {sum(p.numel() for p in model.parameters()):,} "
            f"| start at step {start}")
        running = 0.0
        for step in range(start, steps + 1):
            # Update
            model.train()
            xb, kb, db = sample(batch_size, step)
            loss = compute_loss(model(xb), kb, db, doa_loss)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.detach()

            # Validate, log, save best and checkpoint
            if step % eval_every == 0:
                val_loss, val_acc, val_rmse = evaluate(model, val, batch_size, doa_loss)
                history["step"].append(step)
                history["train_loss"].append(running.item() / eval_every)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                history["val_rmse"].append(TRAIN["half_fov"] * val_rmse)
                running = 0.0
                log(f"step {step:>6} | train {history['train_loss'][-1]:.4f} | val {val_loss:.4f} "
                    f"| acc {val_acc:.3f} | RMSE {history['val_rmse'][-1]:.3f} deg")
                
                if val_loss < best_loss:
                    best_loss = val_loss
                    torch.save(model.state_dict(), f"{out_dir}/best.pth")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step, "best_loss": best_loss, "history": history}, f"{out_dir}/checkpoint.pth")

    # Save last and history, restore best
    torch.save(model.state_dict(), f"{out_dir}/last.pth")
    with open(f"{out_dir}/history.json", "w") as f:
        json.dump(history, f)
    model.load_state_dict(torch.load(f"{out_dir}/best.pth"))
    return history
