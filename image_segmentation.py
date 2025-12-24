import os
import zipfile
from PIL import Image, ImageDraw
import numpy as np
import random
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt

ZIP_PATH = r"C:\Users\DELL\OneDrive\Desktop\Image_Semantic_Segmentation\underwater_trash.zip"          
OUT_DIR = "./dataset"                               
IMAGE_SIZE = (256, 256)                             
BATCH_SIZE = 8
NUM_EPOCHS = 5
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def unzip_dataset(zip_path, out_dir):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(out_dir)
    print("Extracted to", out_dir)

def parse_labeltxt_content(content):
    lines = content.strip().splitlines()
    items = []
    for ln in lines:
        if not ln.strip():
            continue
        toks = ln.strip().split()
        coord_tokens = []
        class_token = None
        for i, t in enumerate(toks):
            try:
                float(t)
                coord_tokens.append(t)
            except:
                class_token = " ".join(toks[i: -1] if len(toks)-i>1 else toks[i:])
                break
        if class_token is None:
            class_token = toks[-1]
        coords = [float(x) for x in coord_tokens]
        pts = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
        items.append((pts, class_token))
    return items

import yaml
def load_class_mapping(extracted_root):
    data_yaml = os.path.join(extracted_root, "data.yaml")
    mapping = {}
    if os.path.exists(data_yaml):
        with open(data_yaml, 'r') as f:
            d = yaml.safe_load(f)
        names = d.get("names", [])
        for i, nm in enumerate(names, start=1):
            mapping[nm] = i
    return mapping

def generate_masks_from_labelTxt(extracted_root, mapping):
    base_dirs = ["train", "valid", "test"]
    created = 0
    for base in base_dirs:
        images_dir = os.path.join(extracted_root, base, "images")
        labeltxt_dir = os.path.join(extracted_root, base, "labelTxt")
        masks_dir = os.path.join(extracted_root, base, "masks")
        if not os.path.exists(images_dir):
            continue
        os.makedirs(masks_dir, exist_ok=True)
        imgs = sorted([f for f in os.listdir(images_dir) if f.lower().endswith((".jpg",".jpeg",".png"))])
        for img_name in tqdm(imgs, desc=f"masks for {base}", leave=False):
            img_path = os.path.join(images_dir, img_name)
            mask_path = os.path.join(masks_dir, os.path.splitext(img_name)[0] + ".png")
            im = Image.open(img_path).convert("RGB")
            W, H = im.size
            mask = Image.new("L", (W, H), 0)
            draw = ImageDraw.Draw(mask)
            labelfile = os.path.join(labeltxt_dir, os.path.splitext(img_name)[0] + ".txt")
            if os.path.exists(labelfile):
                with open(labelfile, 'r') as f:
                    content = f.read()
                ann = parse_labeltxt_content(content)
                for pts, cname in ann:
                    if cname not in mapping:
                        mapping[cname] = max(mapping.values(), default=0) + 1
                    cls_idx = mapping[cname]
                    poly = [(float(x), float(y)) for x,y in pts]
                    try:
                        draw.polygon(poly, fill=int(cls_idx))
                    except:
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        bbox = (max(0,min(xs)), max(0,min(ys)),
                                min(W-1,max(xs)), min(H-1,max(ys)))
                        draw.rectangle(bbox, fill=int(cls_idx))
            mask.save(mask_path)
            created += 1
    print("Created masks:", created)
    return mapping

class SegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, size=(256,256), transforms_img=None):
        self.images = sorted([f for f in os.listdir(images_dir) if f.lower().endswith((".jpg",".png",".jpeg"))])
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.size = size
        self.transforms_img = transforms_img
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize(size)
        self.resize_mask = transforms.Resize(size, interpolation=Image.NEAREST)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, os.path.splitext(img_name)[0] + ".png")

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        img = self.resize(img)
        mask = self.resize_mask(mask)

        img_t = self.to_tensor(img)
        mask_np = np.array(mask).astype(np.int64)
        mask_t = torch.from_numpy(mask_np).long()

        return img_t, mask_t

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, num_classes, in_channels=3, base_filters=32):
        super().__init__()
        f = base_filters
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = DoubleConv(f, f*2)
        self.enc3 = DoubleConv(f*2, f*4)
        self.enc4 = DoubleConv(f*4, f*8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(f*8, f*16)

        self.up4 = nn.ConvTranspose2d(f*16, f*8, 2, 2)
        self.dec4 = DoubleConv(f*16, f*8)
        self.up3 = nn.ConvTranspose2d(f*8, f*4, 2, 2)
        self.dec3 = DoubleConv(f*8, f*4)
        self.up2 = nn.ConvTranspose2d(f*4, f*2, 2, 2)
        self.dec2 = DoubleConv(f*4, f*2)
        self.up1 = nn.ConvTranspose2d(f*2, f, 2, 2)
        self.dec1 = DoubleConv(f*2, f)

        self.outc = nn.Conv2d(f, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.outc(d1)

def colorize_mask(mask, palette=None):
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    if palette is None:
        random.seed(0)
        palette = [(0,0,0)]
        for i in range(1, 30):
            palette.append((random.randint(0,255),
                            random.randint(0,255),
                            random.randint(0,255)))
    for cls, col in enumerate(palette):
        out[mask == cls] = col
    return out


def compute_iou(pred, gt, num_classes):
    ious = []
    for cls in range(num_classes):
        pred_inds = (pred == cls)
        gt_inds = (gt == cls)
        inter = (pred_inds & gt_inds).sum()
        union = (pred_inds | gt_inds).sum()
        if union == 0:
            ious.append(1.0)  
        else:
            ious.append(float(inter) / float(union))
    return np.mean(ious)

def compute_pixel_accuracy(pred, gt):
    return (pred == gt).sum() / pred.size


def train_loop(model, opt, train_dl, val_dl, epochs, device, num_classes, save_path="best_unet.pth"):
    best_val_loss = 1e9
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    for ep in range(1, epochs+1):
        model.train()
        running = 0
        n = 0
        for imgs, masks in tqdm(train_dl, desc=f"Train ep {ep}"):
            imgs = imgs.to(device)
            masks = masks.to(device)
            opt.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            opt.step()
            running += loss.item() * imgs.size(0)
            n += imgs.size(0)
        train_loss = running / n

        model.eval()
        vrunning = 0
        vn = 0
        with torch.no_grad():
            for imgs, masks in val_dl:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                loss = criterion(logits, masks)
                vrunning += loss.item() * imgs.size(0)
                vn += imgs.size(0)
        val_loss = vrunning / vn

        print(f"Epoch {ep}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            torch.save(model.state_dict(), save_path)
            best_val_loss = val_loss
            print("Saved best:", save_path)

    return best_val_loss

def main():
    extracted_root = OUT_DIR  
    if not os.path.exists(extracted_root) or len(os.listdir(extracted_root)) == 0:
        unzip_dataset(ZIP_PATH, extracted_root)

    class_map = load_class_mapping(extracted_root)
    class_map = generate_masks_from_labelTxt(extracted_root, class_map)

    num_classes = max(class_map.values()) + 1
    print("Total classes:", num_classes)

    train_ds = SegmentationDataset(os.path.join(extracted_root,"train","images"),
                                   os.path.join(extracted_root,"train","masks"),
                                   IMAGE_SIZE)
    val_ds   = SegmentationDataset(os.path.join(extracted_root,"valid","images"),
                                   os.path.join(extracted_root,"valid","masks"),
                                   IMAGE_SIZE)
    test_ds  = SegmentationDataset(os.path.join(extracted_root,"test","images"),
                                   os.path.join(extracted_root,"test","masks"),
                                   IMAGE_SIZE)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = UNet(num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_loop(model, optimizer, train_dl, val_dl, NUM_EPOCHS, DEVICE, num_classes)

    model.load_state_dict(torch.load("best_unet.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    palette = [(0,0,0)]
    for i in range(1, num_classes):
        palette.append((random.randint(0,255),
                        random.randint(0,255),
                        random.randint(0,255)))


    total_iou = 0
    total_acc = 0
    total_loss = 0
    count = 0
    criterion = nn.CrossEntropyLoss()
 
    n_show = 6
    shown = 0
    for imgs, masks in test_dl:
        imgs = imgs.to(DEVICE)
        masks = masks.to(DEVICE)

        with torch.no_grad():
            logits = model(imgs)
            loss = criterion(logits, masks)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1).cpu().numpy()[0]
            gt_mask = masks.cpu().numpy()[0]

            total_iou += compute_iou(preds, gt_mask, num_classes)
            total_acc += compute_pixel_accuracy(preds, gt_mask)
            count += 1

        img_np = (imgs.cpu().numpy()[0].transpose(1,2,0)*255).astype(np.uint8)
        gt_color = colorize_mask(gt_mask, palette)
        pred_color = colorize_mask(preds, palette)

        if shown < n_show:
            fig, ax = plt.subplots(1,3, figsize=(15,5))
            ax[0].imshow(img_np); ax[0].set_title("Image"); ax[0].axis("off")
            ax[1].imshow(gt_color); ax[1].set_title("Ground Truth"); ax[1].axis("off")
            ax[2].imshow(pred_color); ax[2].set_title("Prediction"); ax[2].axis("off")
            plt.show()
            shown += 1

    print("\n=========== FINAL TEST METRICS ===========")
    print(f"Mean IoU:        {total_iou / count:.4f}")
    print(f"Pixel Accuracy:  {total_acc / count:.4f}")
    print(f"Average Loss:    {total_loss / count:.4f}")
    print("==========================================")

if __name__ == "__main__":
    main()
