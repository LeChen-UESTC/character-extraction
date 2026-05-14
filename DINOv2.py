import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ========== 配置 ==========
IMAGE_PATH_1 = "/Users/bytedance/code/character_frame_extraction/key-face-frame/output/video-baseline2/keyframes/frame_00272_t136.00s.jpg"
IMAGE_PATH_2 = "/Users/bytedance/code/character_frame_extraction/key-face-frame/output/video-baseline2/keyframes/frame_00274_t137.00s.jpg"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========== 加载 DINOv2 ==========
model = torch.hub.load(
    'facebookresearch/dinov2',
    'dinov2_vitb14'
)

model.eval()
model.to(DEVICE)

# ========== 图像预处理 ==========
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

def extract_embedding(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model(image_tensor)

    embedding = F.normalize(embedding, dim=-1)

    return embedding

# ========== 提取 embedding ==========
emb1 = extract_embedding(IMAGE_PATH_1)
emb2 = extract_embedding(IMAGE_PATH_2)

# ========== 计算余弦相似度 ==========
similarity = F.cosine_similarity(emb1, emb2).item()

print("\n===== Cosine Similarity =====")
print(f"{similarity:.6f}")