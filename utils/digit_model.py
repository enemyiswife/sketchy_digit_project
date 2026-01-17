import torch
import torch.nn as nn


class DigitFCN(nn.Module):
    """全连接网络模型"""

    def __init__(self):
        super(DigitFCN, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # 展平输入: (batch, 1, 28, 28) -> (batch, 784)
        x = x.view(-1, 28 * 28)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


class DigitCNN(nn.Module):
    """卷积神经网络模型"""

    def __init__(self):
        super(DigitCNN, self).__init__()
        # 卷积层1: 1->32个卷积核，3x3卷积， padding=1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 卷积层2: 32->64个卷积核，3x3卷积， padding=1
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 池化层: 2x2最大池化
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接层1: 64*7*7 -> 128
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        # 全连接层2: 128 -> 10
        self.fc2 = nn.Linear(128, 10)
        # 激活函数和dropout
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        # 第一层卷积+池化: (batch,1,28,28) -> (batch,32,14,14)
        x = self.pool(self.relu(self.conv1(x)))
        # 第二层卷积+池化: (batch,32,14,14) -> (batch,64,7,7)
        x = self.pool(self.relu(self.conv2(x)))
        # 展平: (batch,64,7,7) -> (batch,64*7*7)
        x = x.view(-1, 64 * 7 * 7)
        # 全连接层1
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        # 全连接层2（输出层）
        x = self.fc2(x)
        return x


# 模型训练示例（实际使用时单独运行训练）
def train_model():
    import torch.optim as optim
    from torchvision import datasets, transforms
    from tqdm import tqdm

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载MNIST数据集
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # 初始化模型、损失函数和优化器
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cnn_model = DigitCNN().to(device)
    fcn_model = DigitFCN().to(device)

    criterion = nn.CrossEntropyLoss()
    cnn_optimizer = optim.Adam(cnn_model.parameters(), lr=1e-3)
    fcn_optimizer = optim.Adam(fcn_model.parameters(), lr=1e-3)

    # 训练CNN模型
    cnn_model.train()
    for epoch in range(10):
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'CNN Epoch {epoch + 1}/10')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(device), target.to(device)

            # 梯度清零
            cnn_optimizer.zero_grad()
            # 前向传播
            output = cnn_model(data)
            loss = criterion(output, target)
            # 反向传播和优化
            loss.backward()
            cnn_optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': running_loss / (batch_idx + 1)})

    # 测试CNN模型
    cnn_model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = cnn_model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    print(f'CNN测试准确率: {correct / len(test_loader.dataset) * 100:.2f}%')

    # 训练全连接模型（类似流程）
    fcn_model.train()
    for epoch in range(10):
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'FCN Epoch {epoch + 1}/10')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(device), target.to(device)

            fcn_optimizer.zero_grad()
            output = fcn_model(data)
            loss = criterion(output, target)
            loss.backward()
            fcn_optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': running_loss / (batch_idx + 1)})

    # 保存模型
    torch.save(cnn_model.state_dict(), 'F:\STU\STU大四上\人机交互\sketchy_digit_project\static\models\digit_cnn.pth')
    torch.save(fcn_model.state_dict(), 'F:\STU\STU大四上\人机交互\sketchy_digit_project\static/models/digit_fcn.pth')


if __name__ == '__main__':
    train_model()