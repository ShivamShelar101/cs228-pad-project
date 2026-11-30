"""
The clean-vs-robust trade-off, counted over ALL test fakes (not only those a model rejects without attack).

For each model and seed, every test fake is attacked with PGD (pushing toward "live") at each budget in
--eps (0 = no attack), and we count the share of all 600 fakes accepted as live. Budget 0 is the clean APCER;
larger budgets give the unconditional attack success. Counted at two thresholds: 0.5 and the operating
point chosen on validation. Real faces are reported without attack (BPCER), the other side of the trade-off.

The output is the paper's central comparison: the baseline is better when nobody attacks (budget 0), the
defense is better as soon as an attacker perturbs the image; the crossover budget is where they swap.

    python -m evaluation.tradeoff_curve --data_root ./data_pad3 \
        --model "Baseline=checkpoints/baseline3/seed[012]_best.pt=results/data3/threshold_baseline3/threshold.json" \
        --model "Defense=checkpoints/eps2_ft3/seed[012]_best.pt=results/data3/threshold_eps2_ft3/threshold.json" \
        --eps 0 0.25 0.5 1 2 4 8 --out results/tradeoff
"""
import argparse
import glob
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from attacks.pgd_attack import pgd_attack
from data.dataset import get_transforms
from models.baseline import build_model
from utils.device import get_device
from utils.seed import set_seed


def ms(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--model", action="append", required=True, help='"Label=checkpoint_glob=threshold.json"')
    ap.add_argument("--eps", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2, 4, 8], help="budgets in /255")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--out", default="results/tradeoff")
    args = ap.parse_args()
    set_seed(0)
    device = get_device()

    ds = datasets.ImageFolder(f"{args.data_root}/test", transform=get_transforms(False))
    spoof, live = ds.class_to_idx["spoof"], ds.class_to_idx["live"]
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    res = {}   # label -> {"thr05": {eps: [per seed]}, "op": {...}, "bpcer05": [...], "bpcer_op": [...], "n_fake": n}
    for spec in args.model:
        label, pattern, thr_path = spec.split("=", 2)
        op = {r["checkpoint"]: r["operating_point"]["threshold"] for r in json.load(open(thr_path))["per_seed"]}
        R = {"thr05": {e: [] for e in args.eps}, "op": {e: [] for e in args.eps}, "bpcer05": [], "bpcer_op": [],
             "op_thr": [], "scores": []}
        for ck in sorted(glob.glob(pattern)):
            model = build_model(args.arch, pretrained=False).to(device)
            model.load_state_dict(torch.load(ck, map_location=device))
            model.eval()
            t_op = math.log(op[ck] / (1 - op[ck]))
            acc05 = {e: 0 for e in args.eps}
            accop = {e: 0 for e in args.eps}
            n_fake = n_live = rej05 = rejop = 0
            live_lg, spoof_lg = [], []
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                xl, xs = x[y == live], x[y == spoof]
                with torch.no_grad():
                    if len(xl):
                        lg = model(xl)
                        live_lg += lg.cpu().tolist()
                        n_live += len(xl); rej05 += (lg <= 0).sum().item(); rejop += (lg <= t_op).sum().item()
                if not len(xs):
                    continue
                n_fake += len(xs)
                for e in args.eps:
                    if e == 0:
                        adv = xs
                    else:
                        adv = pgd_attack(model, xs, eps=e / 255, alpha=max(e / 4, 0.25) / 255, steps=args.steps)
                    with torch.no_grad():
                        lg = model(adv)
                    if e == 0:
                        spoof_lg += lg.cpu().tolist()
                    acc05[e] += (lg > 0).sum().item()
                    accop[e] += (lg > t_op).sum().item()
            for e in args.eps:
                R["thr05"][e].append(acc05[e] / n_fake)
                R["op"][e].append(accop[e] / n_fake)
            R["bpcer05"].append(rej05 / n_live); R["bpcer_op"].append(rejop / n_live); R["op_thr"].append(op[ck])
            R["scores"].append({"checkpoint": ck, "live": live_lg, "spoof": spoof_lg})
            R["n_fake"], R["n_live"] = n_fake, n_live
            print(f"{label} {ck}: " + ", ".join(f"{e:g}/255 -> {100*accop[e]/n_fake:.1f}%" for e in args.eps)
                  + " (fakes accepted, validation threshold)", flush=True)
        res[label] = R

    os.makedirs(args.out, exist_ok=True)
    labels = list(res)
    lines = []
    for key, name in (("op", "validation-chosen threshold"), ("thr05", "threshold 0.5")):
        lines += [f"**Share of ALL {res[labels[0]]['n_fake']} test fakes accepted as live, by attack budget "
                  f"(PGD-{args.steps}; {name}; mean ± std over seeds)**", "",
                  "| Model | " + " | ".join("no attack" if e == 0 else f"{e:g}/255" for e in args.eps)
                  + " | Real faces rejected (no attack) |",
                  "|---|" + "---|" * (len(args.eps) + 1)]
        for lab in labels:
            R = res[lab]
            cells = ["{:.1f}% ± {:.1f}".format(*(100 * v for v in ms(R[key][e]))) for e in args.eps]
            b = ms(R["bpcer_op" if key == "op" else "bpcer05"])
            lines.append(f"| {lab} | " + " | ".join(cells) + f" | {100*b[0]:.1f}% ± {100*b[1]:.1f} |")
        lines.append("")
    # crossover on the validation-threshold curves (first sign change of the difference, linear interpolation)
    if len(labels) == 2:
        a, b = labels
        xs = args.eps
        d = [ms(res[a]["op"][e])[0] - ms(res[b]["op"][e])[0] for e in xs]   # > 0: a accepts more fakes
        nz = [(x, v) for x, v in zip(xs, d) if abs(v) > 1e-9]
        msg = None
        for (x0, v0), (x1, v1) in zip(nz, nz[1:]):
            if v0 * v1 < 0:
                c = x0 + (x1 - x0) * abs(v0) / (abs(v0) + abs(v1))
                safer_low, safer_high = (a, b) if v0 < 0 else (b, a)
                msg = (f"Crossover (validation threshold): at about {c:.2f}/255. Below it the {safer_low} accepts fewer "
                       f"fakes; above it the {safer_high} does.")
                break
        if msg is None and nz:
            safer = a if all(v < 0 for _, v in nz) else (b if all(v > 0 for _, v in nz) else None)
            if safer:
                msg = f"No crossover (validation threshold): the {safer} accepts fewer or equal fakes at every budget."
        if msg:
            lines.append(msg)
    md = "\n".join(lines)
    open(os.path.join(args.out, "tradeoff.md"), "w").write(md + "\n")
    json.dump({lab: {k: ({str(e): v for e, v in R[k].items()} if isinstance(R[k], dict) else R[k]) for k in R}
               for lab, R in res.items()}, open(os.path.join(args.out, "tradeoff.json"), "w"), indent=2)
    print(md)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    colors = ["#E8705A", "#2A9D8F", "#4C72B0", "#8172B2"]
    for ax, (key, name) in zip(axes, (("op", "validation-chosen threshold"), ("thr05", "threshold 0.5"))):
        for i, lab in enumerate(labels):
            m = [100 * ms(res[lab][key][e])[0] for e in args.eps]
            s = [100 * ms(res[lab][key][e])[1] for e in args.eps]
            ax.errorbar(range(len(args.eps)), m, yerr=s, marker="o", capsize=3, label=lab, color=colors[i % 4])
        ax.set_xticks(range(len(args.eps)))
        ax.set_xticklabels(["none" if e == 0 else f"{e:g}" for e in args.eps])
        ax.set_xlabel("attack budget ε (×1/255)")
        ax.set_title(f"Fakes accepted, {name}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"share of all {res[labels[0]]['n_fake']} test fakes accepted (%)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Clean-vs-robust trade-off: fakes accepted as the attack budget grows")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "tradeoff.png"), dpi=200)
    print("chart ->", os.path.join(args.out, "tradeoff.png"))
    roc_det(res, labels, args.out, colors)


def curve(live, spoof):
    """APCER (fakes accepted) and BPCER (real rejected) for every threshold on the logit."""
    import numpy as np
    live, spoof = np.asarray(live), np.asarray(spoof)
    thr = np.unique(np.concatenate([live, spoof, [np.inf, -np.inf]]))
    apcer = np.array([(spoof > t).mean() for t in thr])
    bpcer = np.array([(live <= t).mean() for t in thr])
    order = np.lexsort((-bpcer, apcer))   # by APCER, and within ties by falling BPCER, so the ROC path is monotone
    return apcer[order], bpcer[order]


def roc_det(res, labels, out, colors):
    import numpy as np
    from scipy.stats import norm
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    lines = ["**Clean test set: AUC and EER per model (mean ± std over seeds; all 600 live, all 600 spoof)**", "",
             "| Model | AUC | EER |", "|---|---|---|"]
    for i, lab in enumerate(labels):
        aucs, eers = [], []
        for j, sc in enumerate(res[lab]["scores"]):
            ap_, bp_ = curve(sc["live"], sc["spoof"])
            tpr = 1 - bp_
            aucs.append(float((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(tpr, ap_)))
            k = int(np.argmin(np.abs(ap_ - bp_))); eers.append(float((ap_[k] + bp_[k]) / 2))
            kw = dict(color=colors[i % 4], lw=1.4, alpha=0.9, label=lab if j == 0 else None)
            a1.plot(ap_, tpr, **kw)
            clip = lambda v: np.clip(v, 1e-3, 1 - 1e-3)
            a2.plot(norm.ppf(clip(ap_)), norm.ppf(clip(bp_)), **kw)
        m, s = ms(aucs); me, se = ms(eers)
        lines.append(f"| {lab} | {m:.3f} ± {s:.3f} | {100*me:.1f}% ± {100*se:.1f} |")
    a1.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
    a1.set_xlabel("APCER (fakes accepted)"); a1.set_ylabel("1 - BPCER (real faces accepted)")
    a1.set_title("ROC on the clean test set (one line per seed)"); a1.legend(fontsize=9); a1.grid(alpha=0.3)
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8]
    a2.set_xticks(norm.ppf(ticks)); a2.set_xticklabels([f"{100*t:g}" for t in ticks])
    a2.set_yticks(norm.ppf(ticks)); a2.set_yticklabels([f"{100*t:g}" for t in ticks])
    a2.set_xlabel("APCER (%)"); a2.set_ylabel("BPCER (%)")
    a2.set_title("DET on the clean test set (normal-deviate axes)"); a2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "roc_det.png"), dpi=200)
    open(os.path.join(out, "auc_eer.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("chart ->", os.path.join(out, "roc_det.png"))


if __name__ == "__main__":
    main()
