import argparse
import os
from omegaconf import OmegaConf
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from ..models.teacher import TeacherVQAModel, TeacherConfig
from ..training.utils import set_seed, build_dataloaders, save_ckpt, accuracy_from_logits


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

    # Model
    tcfg = TeacherConfig()
    tcfg.vit.image_size = cfg.vision.image_size
    tcfg.num_classes = cfg.model.num_classes
    tcfg.use_span = cfg.model.use_span
    tcfg.text_model = cfg.text.model_name
    tcfg.text_proj_dim = cfg.text.proj_dim
    tcfg.text_freeze = cfg.text.freeze

    model = TeacherVQAModel(tcfg).to(device)

    opt = optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.training.epochs)

    best_acc = 0.0
    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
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

            out = model(images, ids, mask)
            loss = nn.CrossEntropyLoss()(out["logits"], label_ids)

            opt.zero_grad()
            loss.backward()
            opt.step()

            acc = accuracy_from_logits(out["logits"].detach(), label_ids)
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc*100:.2f}%")

        # Validation
        model.eval()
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
                out = model(images, ids, mask)
                total_acc += (out["logits"].argmax(-1) == label_ids).float().sum().item()
                total_n += images.size(0)
        val_acc = total_acc / max(1, total_n)

        if val_acc > best_acc:
            best_acc = val_acc
            save_ckpt(os.path.join(cfg.training.output_dir, "best.ckpt"), model, epoch=epoch, best_acc=best_acc)

        sched.step()
        print(f"Val acc: {val_acc:.4f} | Best: {best_acc:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vqa_csv", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--output_dir", required=True)
    args, extras = ap.parse_known_args()

    cfg = OmegaConf.load(args.config)
    cli = OmegaConf.from_dotlist([
        f"data.vqa_csv={args.vqa_csv}",
        f"data.image_root={args.image_root}",
        f"training.output_dir={args.output_dir}",
        *extras
    ])
    cfg = OmegaConf.merge(cfg, cli)

    os.makedirs(cfg.training.output_dir, exist_ok=True)
    train(cfg)


if __name__ == "__main__":
    main()
