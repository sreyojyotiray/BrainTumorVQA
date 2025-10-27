import torch
import os


def save_ckpt(path, model, optimizer=None, scheduler=None, epoch=None, best_acc=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Save only model weights + metadata
    state = {
        "model": model.state_dict(),
        "epoch": epoch,
        "best_acc": best_acc,
    }
    torch.save(state, path)
    print(f"✅ Saved checkpoint to {path} (model only, smaller file)")
    

def load_model_ckpt(model, path, strict=True):
    ckpt = torch.load(path, map_location="cpu")
    state_dict = ckpt["model"]
    model_state = model.state_dict()

    # Filter mismatched layers
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k in model_state and model_state[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append((k, tuple(v.shape), tuple(model_state.get(k, torch.empty(0)).shape)))

    model.load_state_dict(filtered, strict=False)
    print(f"✅ Loaded checkpoint from {path}")
    if skipped:
        print("⚠️ Skipped layers due to shape mismatch:")
        for k, shp_ckpt, shp_model in skipped:
            print(f"   {k}: checkpoint {shp_ckpt} vs model {shp_model}")
    return ckpt


def accuracy_from_logits(logits, labels):
    preds = logits.argmax(-1)
    return (preds == labels).float().mean().item()


def set_seed(seed):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(vqa_csv, image_root, tokenizer_name, img_size,
                      batch_size, num_workers, max_len, split_ratio):
    """
    Utility wrapper for dataset + dataloaders.
    """
    from src.data.dataset_vqa import VQADataset
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader, random_split

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    dataset = VQADataset(vqa_csv, image_root, tok, img_size=img_size, max_len=max_len)

    n_train = int(len(dataset) * split_ratio)
    n_val = len(dataset) - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, tok
