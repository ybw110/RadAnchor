"""CLI Runner for Single RadAnchor V2 Experiment (Training + Zero-Overhead Deployment Eval + Probes)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data_pipeline import build_dataloaders
from .models.factory import build_model_by_name, get_method_spec
from .trainer import RadAnchorTrainer, TrainConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters_m(module: torch.nn.Module) -> float:
    return round(sum(p.numel() for p in module.parameters()) / 1e6, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="RadAnchor V2 All-Weather 4D Radar-Camera Detection Runner")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--splits_dir", type=str, default=None)
    parser.add_argument("--protocol", type=str, default="P2_sunny_to_adverse_ood",
                        choices=["sample100", "P1_all_weather", "P2_sunny_to_adverse_ood", "P3_trip_disjoint"])
    parser.add_argument("--model", type=str, default="radanchor_ours")
    parser.add_argument("--backbone", type=str, default="MNv3", choices=["MNv3", "R18"])
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.4e-3)
    parser.add_argument("--grl_lambda_max", type=float, default=0.05)
    parser.add_argument("--loss_w_adv", type=float, default=0.10)
    parser.add_argument("--loss_w_cons", type=float, default=0.20)
    parser.add_argument("--loss_w_anc", type=float, default=0.10)
    parser.add_argument("--blackout_prob", type=float, default=0.15)
    parser.add_argument("--blackout_mode", type=str, default="input", choices=["input", "fusion"])
    parser.add_argument("--no_anchor_on_blackout", action="store_true")
    parser.add_argument("--proto_apply_prob", type=float, default=0.55)
    parser.add_argument("--num_domains", type=int, default=5)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--run_suffix", type=str, default="")
    parser.add_argument("--save_probes", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k_suffix = f"__K{args.num_domains}" if args.num_domains != 5 else ""
    extra = f"__{args.run_suffix}" if args.run_suffix else ""
    run_tag = f"{args.protocol}__{args.model}{k_suffix}{extra}__{args.backbone}__seed{args.seed}"

    spec = get_method_spec(args.model, num_domains=args.num_domains)
    loaders = build_dataloaders(
        data_root=args.data_root,
        protocol=args.protocol,
        splits_dir=args.splits_dir,
        img_h=384,
        img_w=640,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        deconfound_height=spec.deconfound_height,
    )

    model = build_model_by_name(
        args.model,
        backbone_name=args.backbone,
        pretrained=(not args.no_pretrained),
        num_classes=7,
        num_domains=args.num_domains,
    )
    train_params_m = count_parameters_m(model)
    deploy_params_m = count_parameters_m(model.core)

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_disc=args.lr * 0.5,
        lr_ei=args.lr,
        grl_lambda_max=args.grl_lambda_max,
        loss_w_adv=args.loss_w_adv,
        loss_w_cons=args.loss_w_cons,
        loss_w_anc=args.loss_w_anc,
        blackout_prob=args.blackout_prob,
        blackout_mode=args.blackout_mode,
        anchor_on_blackout=(not args.no_anchor_on_blackout),
        proto_apply_prob=args.proto_apply_prob,
        eval_every=args.eval_every,
        seed=args.seed,
    )
    trainer = RadAnchorTrainer(model=model, cfg=cfg, device=device)

    print(
        f"[START] {run_tag} | device={device} amp={trainer.amp_mode} | "
        f"train_params={train_params_m:.3f}M -> deploy_params={deploy_params_m:.3f}M",
        flush=True,
    )

    probes: dict[str, dict] = {}
    if args.save_probes:
        probes["stage0_init"] = trainer.collect_diagnostic_probe(loaders["train"], epoch=0, stage_name="stage0_init")

    best_val_metric = -1.0
    best_val_map50 = -1.0
    best_epoch = 0
    best_deploy_state = None
    traces: list[dict] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr_stats = trainer.train_one_epoch(loaders["train"], epoch)
        ep_sec = round(time.time() - ep_t0, 1)

        if args.save_probes and epoch == cfg.ei_warmup_epochs:
            probes["stage1_post_warmup"] = trainer.collect_diagnostic_probe(
                loaders["train"], epoch=epoch, stage_name="stage1_post_warmup"
            )

        val_map50 = float("nan")
        val_map = float("nan")
        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if do_eval and "val" in loaders:
            val_res = trainer.evaluate(loaders["val"], breakdown_conditions=False)
            val_map50 = val_res["mAP50"]
            val_map = val_res["mAP50_95"]
            # Select best checkpoint by COCO primary metric val_mAP50-95 (robust to rare-class mAP50 jitter)
            if val_map >= best_val_metric:
                best_val_metric = val_map
                best_val_map50 = val_map50
                best_epoch = epoch
                best_deploy_state = {k: v.detach().cpu() for k, v in model.core.state_dict().items()}

        row = {
            "epoch": epoch,
            "sec": ep_sec,
            "val_mAP50": val_map50,
            "val_mAP50_95": val_map,
            **{k: v for k, v in tr_stats.items() if k != "expert_usage"},
            "expert_usage": json.dumps(tr_stats["expert_usage"]),
        }
        traces.append(row)
        print(
            f"[Ep {epoch:02d}/{args.epochs:02d}] {ep_sec:5.1f}s | det={tr_stats['loss_det']:.3f} "
            f"ei={tr_stats['loss_ei']:.3f} cons={tr_stats['loss_cons']:.3f} disc={tr_stats['loss_disc']:.3f} "
            f"pc={tr_stats['loss_pc']:.3f} anc={tr_stats['loss_anc']:.3f} | "
            f"K={tr_stats['keep_k']} act={tr_stats['active_experts']} | "
            f"val_mAP50={val_map50:.2f} val_mAP={val_map:.2f}",
            flush=True,
        )

    if args.save_probes:
        probes["stage2_final"] = trainer.collect_diagnostic_probe(
            loaders["train"], epoch=args.epochs, stage_name="stage2_final"
        )
        np.savez_compressed(out_dir / f"{run_tag}_probes.npz", **{
            f"{st}__{k}": v for st, d in probes.items() for k, v in d.items() if isinstance(v, np.ndarray)
        })

    # Save traces CSV
    with open(out_dir / f"{run_tag}_traces.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(traces[0].keys()))
        writer.writeheader()
        writer.writerows(traces)

    # Load best validation deployment weights (pure Module 0!) and run final test evaluations
    if best_deploy_state is not None:
        model.core.load_state_dict(best_deploy_state)
        torch.save(best_deploy_state, out_dir / f"{run_tag}_deploy_best.pt")

    # Export physically stripped deployment model and evaluate strictly on stripped core
    eval_results: dict[str, dict] = {}
    if "val" in loaders:
        eval_results["val"] = trainer.evaluate(loaders["val"], breakdown_conditions=False, use_deploy_model=True)
    if "test" in loaders:
        eval_results["test"] = trainer.evaluate(loaders["test"], breakdown_conditions=True, use_deploy_model=True)
    if "test_id" in loaders:
        eval_results["test_id"] = trainer.evaluate(loaders["test_id"], breakdown_conditions=False, use_deploy_model=True)
    if "test_ood" in loaders:
        eval_results["test_ood"] = trainer.evaluate(loaders["test_ood"], breakdown_conditions=True, use_deploy_model=True)

    summary = {
        "run_tag": run_tag,
        "protocol": args.protocol,
        "model": args.model,
        "category": spec.category,
        "backbone": args.backbone,
        "seed": args.seed,
        "train_params_M": train_params_m,
        "deploy_params_M": deploy_params_m,
        "best_epoch": best_epoch,
        "best_val_mAP50": best_val_map50,
        "total_minutes": round((time.time() - t0) / 60.0, 2),
        "config": asdict(cfg),
        "final_expert_usage": traces[-1]["expert_usage"] if traces else "[]",
        "eval": eval_results,
    }
    with open(out_dir / f"{run_tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[DONE] {run_tag} in {summary['total_minutes']:.2f} min | Eval summary:", flush=True)
    for sp, metrics in eval_results.items():
        print(
            f"   {sp:10s}: mAP50-95={metrics['mAP50_95']:5.2f} | mAP50={metrics['mAP50']:5.2f} | "
            f"AP_S50={metrics['AP_S50']:5.2f} | BSR50={metrics['BSR50']:5.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
