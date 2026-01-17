import os
import numpy as np
import shutil
from PIL import Image
from sklearn.model_selection import train_test_split


def prepare_sketchy_dataset(raw_photo_dir, raw_sketch_dir, target_dir):
    """
    准备SketchyDatabase数据集
    raw_dir: 原始数据集目录
    target_dir: 目标目录
    """
    # 创建目录结构
    dirs = [
        'photo-train', 'photo-test',
        'sketch-triplet-train', 'sketch-triplet-test'
    ]
    for dir_name in dirs:
        os.makedirs(os.path.join(target_dir, dir_name), exist_ok=True)

    # 类别列表（SketchyDatabase包含的类别）
    categories = [
        d for d in os.listdir(raw_photo_dir)
        if os.path.isdir(os.path.join(raw_photo_dir, d)) and not d.startswith('.')
    ]

    sketch_categories = [
        d for d in os.listdir(raw_sketch_dir)
        if os.path.isdir(os.path.join(raw_sketch_dir, d)) and not d.startswith('.')
    ]
    missing_categories = set(categories) - set(sketch_categories)
    if missing_categories:
        print(f"警告：以下类别在草图文件夹中不存在，将跳过：{missing_categories}")
        categories = [c for c in categories if c in sketch_categories]


    # 划分训练集和测试集（8:2）
    for category in categories:
        # 处理照片
        photo_cat_dir = os.path.join(raw_photo_dir,  category)
        sketch_cat_dir = os.path.join(raw_sketch_dir, category)

        photo_files = [
            f for f in os.listdir(photo_cat_dir)
            if f.endswith(('.jpg', '.png', '.jpeg')) and not f.startswith('.')
        ]
        if len(photo_files) == 0:
            print(f"警告：{photo_cat_dir} 中无有效照片文件，跳过该类别")
            continue

        sketch_files = [
            f for f in os.listdir(sketch_cat_dir)
            if f.endswith(('.jpg', '.png', '.jpeg')) and not f.startswith('.')
        ]
        if len(sketch_files) == 0:
            print(f"警告：{sketch_cat_dir} 中无有效草图文件，跳过该类别")
            continue


        train_photos, test_photos = train_test_split(photo_files, test_size=0.2, random_state=42)
        train_sketches, test_sketches = train_test_split(sketch_files, test_size=0.2, random_state=42)

        # 复制训练集照片
        for photo in train_photos:
            src = os.path.join(photo_cat_dir, photo)
            dst = os.path.join(target_dir, 'photo-train', f'{category}_{photo}')  # 类别_文件名，避免冲突
            shutil.copy(src, dst)
        for photo in test_photos:
            src = os.path.join(photo_cat_dir, photo)
            dst = os.path.join(target_dir, 'photo-test', f'{category}_{photo}')
            shutil.copy(src, dst)

         # 复制草图文件到目标目录
        for sketch in train_sketches:
            src = os.path.join(sketch_cat_dir, sketch)
            dst = os.path.join(target_dir, 'sketch-triplet-train', f'{category}_{sketch}')
            shutil.copy(src, dst)
        for sketch in test_sketches:
            src = os.path.join(sketch_cat_dir, sketch)
            dst = os.path.join(target_dir, 'sketch-triplet-test', f'{category}_{sketch}')
            shutil.copy(src, dst)

        print(
            f"完成类别 {category}：照片{len(photo_files)}张（训练{len(train_photos)}+测试{len(test_photos)}），草图{len(sketch_files)}张")

    print(f"\n数据集准备完成！处理后的数据保存至：{target_dir}")
    print(f"训练集照片：{len(os.listdir(os.path.join(target_dir, 'photo-train')))} 张")
    print(f"测试集照片：{len(os.listdir(os.path.join(target_dir, 'photo-test')))} 张")
    print(f"训练集草图：{len(os.listdir(os.path.join(target_dir, 'sketch-triplet-train')))} 张")
    print(f"测试集草图：{len(os.listdir(os.path.join(target_dir, 'sketch-triplet-test')))} 张")


def create_triplet_dataset(photo_dir, sketch_dir, output_file, num_triplets=10000):
    """
    创建三元组训练数据集
    """
    import pandas as pd

    photo_files = [f for f in os.listdir(photo_dir) if f.endswith(('.jpg', '.png'))]
    sketch_files = [f for f in os.listdir(sketch_dir) if f.endswith(('.jpg', '.png'))]

    triplets = []
    np.random.seed(42)

    for _ in range(num_triplets):
        # 随机选择anchor草图
        anchor = np.random.choice(sketch_files)
        anchor_category = anchor.split('_')[0]

        # 选择同类别正样本照片
        positive_candidates = [f for f in photo_files if f.startswith(anchor_category)]
        positive = np.random.choice(positive_candidates)

        # 选择不同类别负样本照片
        negative_candidates = [f for f in photo_files if not f.startswith(anchor_category)]
        negative = np.random.choice(negative_candidates)

        triplets.append([anchor, positive, negative])

    # 保存为CSV文件
    pd.DataFrame(triplets).to_csv(output_file, index=False, header=False)
    print(f"三元组数据集创建完成，包含 {num_triplets} 个三元组")


def preprocess_mnist_dataset(save_dir):
    """
    预处理MNIST数据集（用于手写数字识别）
    """
    from torchvision import datasets, transforms

    os.makedirs(save_dir, exist_ok=True)

    # 下载并保存MNIST数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 训练集
    train_dataset = datasets.MNIST(save_dir, train=True, download=True, transform=transform)
    # 测试集
    test_dataset = datasets.MNIST(save_dir, train=False, download=True, transform=transform)

    print(f"MNIST数据集下载完成，保存至: {save_dir}")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")


if __name__ == '__main__':
    RAW_PHOTO_DIR = r"F:\STU\STU大四上\人机交互\sketchy_digit_project\.data\photo"
    RAW_SKETCH_DIR = r"F:\STU\STU大四上\人机交互\sketchy_digit_project\.data\sketch"

    # 处理后的数据保存到项目根目录的 data 文件夹（无需修改）
    TARGET_DIR = "./data"

    create_triplet_dataset(
        photo_dir='./data/photo-train',  # 预处理后的训练集照片目录（固定，无需改）
        sketch_dir='./data/sketch-triplet-train',  # 预处理后的训练集草图目录（固定，无需改）
        output_file='./data/train_triplets.csv',  # 生成的三元组文件路径（固定，与模型训练路径一致）
        num_triplets=10000  # 三元组数量（建议1万-5万，数量越多训练效果越好，耗时越长）
    )

    # 调用函数（无需修改）
    prepare_sketchy_dataset(
        raw_photo_dir=RAW_PHOTO_DIR,
        raw_sketch_dir=RAW_SKETCH_DIR,
        target_dir=TARGET_DIR
    )