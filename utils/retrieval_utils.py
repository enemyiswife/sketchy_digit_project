import torch
import torch.nn as nn
from torchvision import models
import numpy as np
from PIL import Image
import os
from sklearn.metrics.pairwise import cosine_similarity
import glob


class SketchRetrievalModel(nn.Module):
    """图像检索模型（基于ResNet50）"""

    def __init__(self):
        super(SketchRetrievalModel, self).__init__()
        # 加载预训练的ResNet50
        self.resnet = models.resnet50(pretrained=True)
        # 修改最后一层为特征提取层
        self.feature_extractor = nn.Sequential(*list(self.resnet.children())[:-1])
        # 冻结部分参数
        for param in list(self.feature_extractor.parameters())[:-10]:
            param.requires_grad = False

    def forward(self, x):
        # 提取特征: (batch, 3, 224, 224) -> (batch, 2048, 1, 1)
        features = self.feature_extractor(x)
        # 展平为特征向量: (batch, 2048)
        features = features.view(features.size(0), -1)
        # L2归一化
        features = nn.functional.normalize(features, p=2, dim=1)
        return features


class SketchRetriever:
    def __init__(self, model_path, photo_dir, device):
        self.device = device
        # 初始化模型
        self.model = SketchRetrievalModel().to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        # 图像目录
        self.photo_dir = photo_dir
        # 预加载所有图片的特征
        self.photo_paths, self.photo_features = self.preload_photo_features()

    def preload_photo_features(self):
        """预加载所有测试图片的特征"""
        photo_paths = glob.glob(os.path.join(self.photo_dir, '*.jpg')) + \
                      glob.glob(os.path.join(self.photo_dir, '*.png'))

        features_list = []
        with torch.no_grad():
            for path in photo_paths:
                img = self.preprocess_image(path)
                feature = self.model(img)
                features_list.append(feature.cpu().numpy())

        return photo_paths, np.vstack(features_list)

    def preprocess_image(self, image_path=None, image_tensor=None):
        """预处理图像"""
        if image_path is not None:
            # 从路径加载图像
            image = Image.open(image_path).convert('RGB')
        else:
            # 从tensor加载
            return image_tensor

        # 调整大小并归一化（与训练时一致）
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        return transform(image).unsqueeze(0).to(self.device)

    def retrieve(self, sketch_tensor, top_k=6):
        """检索相似图像"""
        # 提取草图特征
        with torch.no_grad():
            sketch_feature = self.model(sketch_tensor).cpu().numpy()

        # 计算余弦相似度
        similarities = cosine_similarity(sketch_feature, self.photo_features)[0]

        # 获取相似度最高的top_k个图像索引
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # 返回图像路径
        return [self.photo_paths[idx] for idx in top_indices]


# 模型训练示例（基于SketchyDatabase）
def train_retrieval_model():
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from tqdm import tqdm
    import pandas as pd

    # 自定义数据集类
    class SketchyDataset(Dataset):
        def __init__(self, sketch_dir, photo_dir, triplet_file=None):
            self.sketch_dir = sketch_dir
            self.photo_dir = photo_dir
            self.triplets = pd.read_csv(triplet_file, header=None) if triplet_file else None

        def __len__(self):
            return len(self.triplets) if self.triplets is not None else 1000

        def __getitem__(self, idx):
            if self.triplets is not None:
                # 三元组训练（anchor, positive, negative）
                anchor_sketch = os.path.join(self.sketch_dir, self.triplets.iloc[idx, 0])
                positive_photo = os.path.join(self.photo_dir, self.triplets.iloc[idx, 1])
                negative_photo = os.path.join(self.photo_dir, self.triplets.iloc[idx, 2])

                return (
                    self.preprocess_image(anchor_sketch),
                    self.preprocess_image(positive_photo),
                    self.preprocess_image(negative_photo)
                )
            else:
                # 单图测试
                sketch_path = glob.glob(os.path.join(self.sketch_dir, '*.png'))[idx]
                return self.preprocess_image(sketch_path)

        def preprocess_image(self, path):
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            return transform(Image.open(path).convert('RGB'))

    # 三元组损失函数
    class TripletLoss(nn.Module):
        def __init__(self, margin=0.3):
            super(TripletLoss, self).__init__()
            self.margin = margin

        def forward(self, anchor, positive, negative):
            # 计算欧氏距离
            pos_dist = nn.functional.pairwise_distance(anchor, positive, p=2)
            neg_dist = nn.functional.pairwise_distance(anchor, negative, p=2)
            # 三元组损失
            loss = nn.functional.relu(pos_dist - neg_dist + self.margin)
            return loss.mean()

    # 初始化训练参数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SketchRetrievalModel().to(device)
    criterion = TripletLoss(margin=0.3)
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    batch_size = 16
    epochs = 265

    # 加载数据集（SketchyDatabase）
    dataset = SketchyDataset(
        sketch_dir='data/sketch-triplet-train',
        photo_dir='data/photo-train',
        triplet_file='data/train_triplets.csv'
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 训练模型
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1}/{epochs}')
        for batch_idx, (anchor, positive, negative) in enumerate(pbar):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)

            # 梯度清零
            optimizer.zero_grad()
            # 前向传播
            anchor_feat = model(anchor)
            positive_feat = model(positive)
            negative_feat = model(negative)
            # 计算损失
            loss = criterion(anchor_feat, positive_feat, negative_feat)
            # 反向传播和优化
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': running_loss / (batch_idx + 1)})

    # 保存模型
    torch.save(model.state_dict(), 'static/models/sketch_retrieval.pth')
    print("模型训练完成并保存")


if __name__ == '__main__':
    train_retrieval_model()