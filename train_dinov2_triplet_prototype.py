"""
train_dinov2_triplet_prototype_eval_final.py

- Uses train list (with original class IDs) and groundtruth test labels
- Remaps original class IDs to contiguous 0..C-1 ids (label_mapping)
- Trains a projection head using triplet loss (online hard mining)
- Builds dual prototypes per class (herbarium + field)
- Evaluates validation (real labels) and test (real ground-truth)
- Prints Top-1/Top-5 overall and for pair/unpaired class groups
- Saves best and final projection head
"""

import os
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Set, Dict

from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

# -----------------------
# CONFIG
# -----------------------
IMAGE_SIZE = 224
BATCH_SIZE = 32
EMBED_DIM = 512
LR = 1e-3
WEIGHT_DECAY = 1e-6
EPOCHS = 20
MARGIN = 0.3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0
OUTPUT_DIR = Path("output_triplet")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SAVE_BEST_PATH = OUTPUT_DIR / "best_proj_head.pth"
SAVE_FINAL_PATH = OUTPUT_DIR / "final_proj_head.pth"

DATA_ROOT = Path(r"C:\Users\scana\Downloads\COS30082AML-main\COS30082AML-main")
TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"
LIST_DIR = DATA_ROOT / "list"
CLASS_WITH_PAIRS = LIST_DIR / "class_with_pairs.txt"
CLASS_WITHOUT_PAIRS = LIST_DIR / "class_without_pairs.txt"
GROUNDTRUTH = LIST_DIR / "groundtruth.txt"
TEACHER_CHECKPOINT = DATA_ROOT / "outputs" / "best_mlp_classifier.pt"

print("Using device:", DEVICE)

# -----------------------
# Dataset utils
# -----------------------
def build_records(root_dir: Path, default_field_flag: int = 0, unlabeled: bool = False) -> List[Tuple[str,int,int]]:
    records = []
    exts = ["*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"]
    if root_dir.exists():
        if unlabeled:
            for ext in exts:
                for img in root_dir.glob(ext):
                    records.append((str(img.resolve()), -1, default_field_flag))
        else:
            herb_dir = root_dir / "herbarium"
            photo_dir = root_dir / "photo"
            for subdir in [herb_dir, photo_dir]:
                if subdir.exists():
                    for class_dir in sorted(subdir.iterdir()):
                        if class_dir.is_dir():
                            try:
                                label = int(class_dir.name)
                            except:
                                continue
                            for ext in exts:
                                for img in class_dir.glob(ext):
                                    records.append((str(img.resolve()), label, 0 if subdir==herb_dir else 1))
    print(f"[INFO] found {len(records)} images in {root_dir}")
    return records

def remap_labels(records: List[Tuple[str,int,int]]):
    labels = [label for _, label, _ in records if label != -1]
    all_labels = sorted(set(labels))
    mapping = {old:new for new, old in enumerate(all_labels)}
    remapped = [(p, mapping[label] if label!=-1 else -1, f) for p,label,f in records]
    return remapped, mapping

def remap_with_map(records, mapping):
    return [(p, mapping[label] if label in mapping else -1, f) for p,label,f in records]

class PlantImageDataset(Dataset):
    def __init__(self, records: List[Tuple[str,int,int]], transform):
        self.records = records
        self.transform = transform
    def __len__(self):
        return len(self.records)
    def __getitem__(self, idx):
        p,label,is_field = self.records[idx]
        try:
            img = Image.open(p).convert("RGB")
        except:
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
        img = self.transform(img)
        # return image, remapped_label (or -1), is_field
        return img, int(label), int(is_field)

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
])

# -----------------------
# Load records
# -----------------------
# Training records taken from train/herbarium & train/photo structure
records_train = build_records(TRAIN_DIR)
# Test folder (unlabeled folder of images). We'll overlay groundtruth later.
records_test = build_records(TEST_DIR, unlabeled=True)

# Remap training labels to contiguous ids
records_train, label_mapping = remap_labels(records_train)
# Remap test using same mapping where possible (records_test labels are -1, but keep for completeness)
records_test = remap_with_map(records_test, label_mapping)

# ----- create train/val split using remapped train records -----
labels_for_split = [r[1] for r in records_train]
train_records, val_records = train_test_split(
    records_train, test_size=0.1, stratify=labels_for_split, random_state=42
)

train_ds = PlantImageDataset(train_records, transform)
val_ds = PlantImageDataset(val_records, transform)
test_ds = PlantImageDataset(records_test, transform)  # unlabeled placeholder; will build labeled test dataset from groundtruth

# -----------------------
# WeightedRandomSampler
# -----------------------
def make_balanced_loader(dataset: PlantImageDataset, batch_size: int, num_workers: int):
    label_counts = defaultdict(int)
    for _, label, _ in dataset.records:
        if label != -1:
            label_counts[label] += 1
    weights = [1.0 / max(1, label_counts[label]) if label!=-1 else 0.0 for _,label,_ in dataset.records]
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
    return loader

train_loader = make_balanced_loader(train_ds, BATCH_SIZE, NUM_WORKERS)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# -----------------------
# Teacher backbone
# -----------------------
from train_dinov2_baseline import build_dinov2_backbone
teacher = build_dinov2_backbone(str(TEACHER_CHECKPOINT), DEVICE, arch="dinov2_vitb14_reg").to(DEVICE)
teacher.eval()
for p in teacher.parameters():
    p.requires_grad = False

@torch.no_grad()
def teacher_forward(x):
    x = x.to(DEVICE)
    feats = teacher(x)
    if isinstance(feats, dict):
        for key in ("x_norm_clstoken","cls_token","pooled_output"):
            if key in feats:
                feats = feats[key]
                break
        else:
            feats = next(iter(feats.values()))
    if isinstance(feats,(list,tuple)):
        feats = feats[0]
    if feats.ndim==3:
        feats = feats[:,0,:]
    return F.normalize(feats, dim=1)

# -----------------------
# Projection head
# -----------------------
class ProjectionHead(nn.Module):
    def __init__(self, teacher_dim, embed_dim=EMBED_DIM, hidden=1024, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(teacher_dim, hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim, bias=True)
        )
    def forward(self,x):
        return F.normalize(self.net(x), dim=1)

with torch.no_grad():
    dummy = torch.zeros(1,3,IMAGE_SIZE,IMAGE_SIZE).to(DEVICE)
    t_out = teacher_forward(dummy)
TEACHER_DIM = t_out.shape[1]
proj = ProjectionHead(teacher_dim=TEACHER_DIM, embed_dim=EMBED_DIM).to(DEVICE)

optimizer = torch.optim.AdamW(proj.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# -----------------------
# Triplet loss
# -----------------------
def pairwise_distance_matrix(x):
    sim = torch.matmul(x, x.t())
    return torch.clamp(2.0-2.0*sim, min=0.0)

def online_hard_triplet_loss(embeddings, labels, margin=MARGIN):
    pdist = pairwise_distance_matrix(embeddings)
    labels = labels.unsqueeze(1)
    mask_pos = (labels==labels.t())
    mask_neg = ~mask_pos
    losses=[]
    B = embeddings.size(0)
    for i in range(B):
        pos_mask_i = mask_pos[i].clone()
        pos_mask_i[i] = False
        if pos_mask_i.sum()==0: continue
        neg_mask_i = mask_neg[i]
        if neg_mask_i.sum()==0: continue
        losses.append(F.relu(pdist[i][pos_mask_i].max() - pdist[i][neg_mask_i].min() + margin))
    if len(losses)==0:
        return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
    return torch.stack(losses).mean()

# -----------------------
# Prototype utils (dual prototypes)
# -----------------------
@torch.no_grad()
def build_dual_prototypes(proj_head, dataloader, num_classes):
    """
    Build two prototypes per class:
      - herbarium prototype (is_field=0)
      - field prototype (is_field=1)
    Uses the provided dataloader (should iterate over images with remapped labels).
    """
    proj_head.eval()
    herb_embs = defaultdict(list)
    field_embs = defaultdict(list)
    
    for imgs, labels, is_field in tqdm(dataloader, desc="Extract embeddings for dual prototypes", leave=False):
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)
        is_field = is_field.to(DEVICE)
        emb = proj_head(teacher_forward(imgs))
        
        for i in range(len(labels)):
            lbl = labels[i].item()
            if lbl < 0:
                continue
            if is_field[i] == 0:
                herb_embs[lbl].append(emb[i].cpu())
            else:
                field_embs[lbl].append(emb[i].cpu())
    
    # compute prototypes
    dual_prototypes = torch.zeros(num_classes * 2, EMBED_DIM, device=DEVICE)
    for c in range(num_classes):
        # herbarium
        if len(herb_embs[c]) > 0:
            h_proto = F.normalize(torch.stack(herb_embs[c]).mean(dim=0).to(DEVICE), dim=0)
        else:
            h_proto = torch.zeros(EMBED_DIM, device=DEVICE)
        # field
        if len(field_embs[c]) > 0:
            f_proto = F.normalize(torch.stack(field_embs[c]).mean(dim=0).to(DEVICE), dim=0)
        else:
            f_proto = torch.zeros(EMBED_DIM, device=DEVICE)
        dual_prototypes[c*2] = h_proto
        dual_prototypes[c*2+1] = f_proto
    
    return dual_prototypes  # shape: (num_classes*2, EMBED_DIM)

# -----------------------
# Evaluation utils (dual prototypes)
# -----------------------
@torch.no_grad()
def evaluate_with_labels_dual(proj_head, dual_prototypes, dataloader, topk=(1,5)):
    proj_head.eval()
    all_logits, all_targets = [], []
    num_classes = dual_prototypes.size(0) // 2
    device = dual_prototypes.device
    with torch.no_grad():
        for imgs, labels, _ in dataloader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            emb = proj_head(teacher_forward(imgs))  # (B, EMBED_DIM)
            # compute similarities to both prototypes for each class
            # (B, EMBED_DIM) x (EMBED_DIM,) -> (B,)
            # we vectorize: compute emb @ all herbarium prototypes and emb @ all field prototypes then max
            h_protos = dual_prototypes[0::2]  # (num_classes, EMBED_DIM)
            f_protos = dual_prototypes[1::2]  # (num_classes, EMBED_DIM)
            sims_h = torch.matmul(emb, h_protos.t())  # (B, num_classes)
            sims_f = torch.matmul(emb, f_protos.t())  # (B, num_classes)
            sims = torch.max(sims_h, sims_f)  # (B, num_classes)
            all_logits.append(sims.cpu())
            all_targets.append(labels.cpu())
    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    total = targets_cat.size(0)
    top1 = (logits_cat.argmax(dim=1)==targets_cat).float().sum().item()/total
    top5 = (logits_cat.topk(5,dim=1)[1]==targets_cat.unsqueeze(1)).any(dim=1).float().sum().item()/total
    return {"top1":top1, "top5":top5}, logits_cat, targets_cat

# -----------------------
# Helper: compute subset accuracy
# -----------------------
def compute_subset_accuracy_from_logits(logits, targets, valid_class_ids:Set[int], topk=(1,5)):
    if logits.numel()==0 or targets.numel()==0:
        return {f"top{k}": float("nan") for k in topk}
    mask = torch.tensor([int(t.item()) in valid_class_ids for t in targets], dtype=torch.bool)
    if mask.sum()==0:
        return {f"top{k}": float("nan") for k in topk}
    subset_logits = logits[mask]
    subset_targets = targets[mask]
    res = {}
    for k in topk:
        maxk = min(k, subset_logits.size(1))
        _, pred = subset_logits.topk(maxk, dim=1)
        correct = pred.eq(subset_targets.view(-1,1)).any(dim=1).float().sum().item()
        res[f"top{k}"] = correct / subset_targets.size(0)
    return res

# -----------------------
# Load external lists / groundtruth
# -----------------------
def load_class_id_list(path: Path) -> Set[int]:
    if not path.exists():
        return set()
    ids = set()
    with open(path,"r",encoding="utf-8") as fh:
        for line in fh:
            line=line.strip()
            if not line:
                continue
            try:
                ids.add(int(line.split()[0]))
            except:
                continue
    return ids

def load_groundtruth(path: Path) -> Dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(f"Groundtruth file not found: {path}")
    mapping: Dict[str,int] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line=line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            rel, orig_label = parts
            fname = Path(rel).name
            try:
                mapping[fname] = int(orig_label)
            except:
                continue
    return mapping

# -----------------------
# Test dataset wrapper that applies ground-truth -> remapped label mapping
# -----------------------
class TestWithLabelsDataset(Dataset):
    """
    Wrap records_test (list of (path, -1, fieldflag)), overlay groundtruth mapping (filename -> original id),
    keep only those that exist in label_mapping, and return img, remapped_label, is_field (we don't know is_field so set 0).
    """
    def __init__(self, base_records: List[Tuple[str,int,int]], groundtruth: Dict[str,int], label_mapping: Dict[int,int], transform):
        self.transform = transform
        self.items: List[Tuple[str,int,int]] = []  # (path, remapped_label, is_field)
        for p, _, _ in base_records:
            fname = Path(p).name
            if fname not in groundtruth:
                continue
            orig_label = groundtruth[fname]
            if orig_label not in label_mapping:
                continue
            remapped = label_mapping[orig_label]
            # We don't have is_field info for test images in this dataset format, set to 0 (herbarium) or 1 unknown -> choose 0
            self.items.append((p, remapped, 0))
        if not self.items:
            raise RuntimeError("No test items matched groundtruth and label mapping.")
        print(f"[Info] TestWithLabelsDataset: using {len(self.items)} test samples with remapped labels.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, label, is_field = self.items[idx]
        try:
            img = Image.open(p).convert("RGB")
        except:
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(label), int(is_field)

# -----------------------
# TRAIN LOOP
# -----------------------
def train_projection_head(proj_head, train_loader, val_loader, epochs=EPOCHS):
    best_val_top1 = -1.0
    num_classes = len(label_mapping)

    pair_ids_orig = load_class_id_list(CLASS_WITH_PAIRS)
    unpair_ids_orig = load_class_id_list(CLASS_WITHOUT_PAIRS)
    pair_ids_mapped = {label_mapping[x] for x in pair_ids_orig if x in label_mapping} if pair_ids_orig else set()
    unpair_ids_mapped = {label_mapping[x] for x in unpair_ids_orig if x in label_mapping} if unpair_ids_orig else set()

    for epoch in range(1, epochs+1):
        proj_head.train()
        running_loss, n_batches = 0.0, 0
        for imgs, labels, _ in tqdm(train_loader, desc=f"Train Epoch {epoch}/{epochs}", leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            with torch.no_grad():
                t_feats = teacher_forward(imgs)
            emb = proj_head(t_feats)
            loss = online_hard_triplet_loss(emb, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        scheduler.step()
        print(f"Epoch {epoch} avg triplet loss: {running_loss/max(1,n_batches):.4f}")

        # build dual prototypes from training data (remapped labels)
        dual_prototypes = build_dual_prototypes(proj_head, train_loader, num_classes)

        # ---- REAL validation ----
        val_res, val_logits, val_targets = evaluate_with_labels_dual(proj_head, dual_prototypes, val_loader)
        print(f"Validation Top-1: {val_res['top1']*100:.2f}%")
        print(f"Validation Top-5: {val_res['top5']*100:.2f}%") 

        pair_res = compute_subset_accuracy_from_logits(val_logits, val_targets, pair_ids_mapped)
        unpair_res = compute_subset_accuracy_from_logits(val_logits, val_targets, unpair_ids_mapped)
        print(f"Validation Pair Top-1: {pair_res['top1']*100:.2f}%")
        print(f"Validation Pair Top-5: {pair_res['top5']*100:.2f}%")
        print(f"Validation Unpaired Top-1: {unpair_res['top1']*100:.2f}%")
        print(f"Validation Unpaired Top-5: {unpair_res['top5']*100:.2f}%")

        if val_res["top1"] > best_val_top1:
            best_val_top1 = val_res["top1"]
            torch.save(proj_head.state_dict(), SAVE_BEST_PATH)
            print(f"  -> New best projection head saved to {SAVE_BEST_PATH}")

    torch.save(proj_head.state_dict(), SAVE_FINAL_PATH)
    print(f"Saved final projection head to {SAVE_FINAL_PATH}")

# -----------------------
# FINAL EVALUATION
# -----------------------
def final_evaluation(proj_head, test_records, groundtruth):
    num_classes = len(label_mapping)
    # build dual prototypes from train_loader (uses training images only)
    dual_prototypes = build_dual_prototypes(proj_head, train_loader, num_classes)

    pair_ids_orig = load_class_id_list(CLASS_WITH_PAIRS)
    unpair_ids_orig = load_class_id_list(CLASS_WITHOUT_PAIRS)
    pair_ids_mapped = {label_mapping[x] for x in pair_ids_orig if x in label_mapping} if pair_ids_orig else set()
    unpair_ids_mapped = {label_mapping[x] for x in unpair_ids_orig if x in label_mapping} if unpair_ids_orig else set()

    # build labeled test dataset using groundtruth + remapping
    test_labeled_ds = TestWithLabelsDataset(test_records, groundtruth, label_mapping, transform)
    test_labeled_loader = DataLoader(test_labeled_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    overall, logits_cat, targets_cat = evaluate_with_labels_dual(proj_head, dual_prototypes, test_labeled_loader)
    print(f"Test Overall Top-1 accuracy: {overall['top1']*100:.2f}%")
    print(f"Test Overall Top-5 accuracy: {overall['top5']*100:.2f}%")

    pair_res = compute_subset_accuracy_from_logits(logits_cat, targets_cat, pair_ids_mapped)
    unpair_res = compute_subset_accuracy_from_logits(logits_cat, targets_cat, unpair_ids_mapped)
    print(f"Test Pair Top-1: {pair_res['top1']*100:.2f}%")
    print(f"Test Pair Top-5: {pair_res['top5']*100:.2f}%")
    print(f"Test Unpaired Top-1: {unpair_res['top1']*100:.2f}%")
    print(f"Test Unpaired Top-5: {unpair_res['top5']*100:.2f}%")
# -----------------------
# MAIN
# -----------------------
def main():
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Test samples (raw folder files): {len(test_ds)}")
    # Train projection head
    train_projection_head(proj, train_loader, val_loader, epochs=EPOCHS)

    # load best if available
    if SAVE_BEST_PATH.exists():
        proj.load_state_dict(torch.load(SAVE_BEST_PATH, map_location=DEVICE))
        print("Loaded best projection head for final evaluation.")

    # load groundtruth mapping
    groundtruth = load_groundtruth(GROUNDTRUTH)

    # final evaluation using real groundtruth remapped
    final_evaluation(proj, records_test, groundtruth)

if __name__ == "__main__":
    main()
