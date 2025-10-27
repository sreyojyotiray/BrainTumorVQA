import argparse
import os
from omegaconf import OmegaConf
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from ..models.student import StudentVQAModel, StudentConfig
from ..models.teacher import TeacherVQAModel, TeacherConfig
from ..training.utils import set_seed, build_dataloaders, save_ckpt, load_model_ckpt, accuracy_from_logits
from ..distillation.losses import ClinKDLoss, DistillWeights


def train(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.training.seed)

    # Data
    train_loader, val_loader, tok = build_dataloaders(
        vqa_csv=cfg.data.vqa_csv,
        image_root=cfg.data.image_root,
        tokenizer_name=cfg.text.model_name,
        img_size=cfg.vision.image_size,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        max_len=cfg.text.max_len,
        split_ratio=cfg.data.train_split
    )

    # Student config
    scfg = StudentConfig()
    scfg.vit.image_size = cfg.vision.image_size
    scfg.num_classes = cfg.model.num_classes
    scfg.use_span = cfg.model.use_span
    scfg.text_model = cfg.text.model_name
    scfg.text_proj_dim = cfg.text.proj_dim
    scfg.text_freeze = cfg.text.freeze

    student = StudentVQAModel(scfg).to(device)

    # Teacher (frozen)
    tcfg = TeacherConfig()
    tcfg.text_model = cfg.text.model_name
    tcfg.num_classes = cfg.model.num_classes
    teacher = TeacherVQAModel(tcfg).to(device)
    load_model_ckpt(teacher, cfg.distill.teacher_ckpt, strict=False)
    teacher.eval()

    # Loss
    weights = DistillWeights(
        ce=cfg.loss.ce,
        kl=cfg.loss.kl,
        feat=cfg.loss.feat,
        temperature=cfg.loss.temperature
    )
    kd = ClinKDLoss(weights)

    opt = optim.AdamW(student.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.training.epochs)

    best_acc = 0.0
    for epoch in range(1, cfg.training.epochs + 1):
        student.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            images = batch["image"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            answers = batch["answer"]

            vocab = cfg.model.label_vocab
            label_ids = torch.tensor(
                [vocab.index(a) if a in vocab else vocab.index("not applicable") for a in answers],
                device=device
            )

            with torch.no_grad():
                t_out = teacher(images, ids, mask)

            s_out = student(images, ids, mask)

            # distillation loss
            losses = kd(
                s_out["logits"], t_out["logits"], label_ids,
                s_out.get("fused_vec"), t_out.get("fused_vec")
            )

            opt.zero_grad()
            losses["total"].backward()
            opt.step()

            acc = accuracy_from_logits(s_out["logits"].detach(), label_ids)
            pbar.set_postfix(loss=f"{losses['total'].item():.4f}", acc=f"{acc*100:.2f}%")

        # Validation
        student.eval()
        total_acc, total_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                answers = batch["answer"]

                vocab = cfg.model.label_vocab
                label_ids = torch.tensor(
                    [vocab.index(a) if a in vocab else vocab.index("not applicable") for a in answers],
                    device=device
                )
                out = student(images, ids, mask)
                total_acc += (out["logits"].argmax(-1) == label_ids).float().sum().item()
                total_n += images.size(0)
        val_acc = total_acc / max(1, total_n)

        if val_acc > best_acc:
            best_acc = val_acc
            save_ckpt(os.path.join(cfg.training.output_dir, "best.ckpt"), student, epoch=epoch, best_acc=best_acc)

        sched.step()
        print(f"Val acc: {val_acc:.4f} | Best: {best_acc:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vqa_csv", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--teacher_ckpt", required=True)
    ap.add_argument("--output_dir", required=True)
    args, extras = ap.parse_known_args()

    cfg = OmegaConf.load(args.config)
    cli = OmegaConf.from_dotlist([
        f"data.vqa_csv={args.vqa_csv}",
        f"data.image_root={args.image_root}",
        f"distill.teacher_ckpt={args.teacher_ckpt}",
        f"training.output_dir={args.output_dir}",
        *extras
    ])
    cfg = OmegaConf.merge(cfg, cli)

    os.makedirs(cfg.training.output_dir, exist_ok=True)
    train(cfg)


if __name__ == "__main__":
    main()
