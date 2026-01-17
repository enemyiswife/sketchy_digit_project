from flask import Flask, render_template, request, jsonify
from flask import send_file
import base64
from io import BytesIO
from PIL import Image
import torch
import torch.nn.functional as F
import numpy as np
import os
from utils.digit_model import DigitCNN, DigitFCN
from utils.retrieval_utils import SketchRetriever

app = Flask(__name__)

# 初始化模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 手写数字识别模型
cnn_model = DigitCNN().to(device)
cnn_model.load_state_dict(torch.load('F:\STU\STU大四上\人机交互\sketchy_digit_project2\static\models\digit_cnn.pth', map_location=device))
cnn_model.eval()

fcn_model = DigitFCN().to(device)
fcn_model.load_state_dict(torch.load('F:\STU\STU大四上\人机交互\sketchy_digit_project2\static\models\digit_fcn.pth', map_location=device))
fcn_model.eval()

# 图像检索模型
retriever = SketchRetriever(
    model_path='F:\STU\STU大四上\人机交互\sketchy_digit_project2\static\models\sketch_retrieval.pth',
    photo_dir='F:\STU\STU大四上\人机交互\sketchy_digit_project2\static\photo',
    device=device
)

# 图像预处理函数
def preprocess_digit_image(image):
    # 转为灰度图并调整大小为28x28
    image = image.convert('L').resize((28, 28))
    # 转为numpy数组并归一化
    img_array = np.array(image) / 255.0
    # 反转颜色（白底黑字 -> 黑底白字）
    img_array = 1 - img_array
    # 转为tensor并添加batch和channel维度
    tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor.to(device)

def preprocess_sketch_image(image):
    # 转为灰度图并调整大小为224x224
    image = image.convert('L').resize((224, 224))
    # 转为RGB（模型输入要求）
    image = image.convert('RGB')
    # 归一化
    img_array = np.array(image) / 255.0
    # 转为tensor并调整维度
    tensor = torch.tensor(img_array.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    return tensor.to(device)

# 解码base64图像
def decode_base64_image(base64_str):
    # 去除base64前缀
    base64_data = base64_str.split(',')[1]
    # 解码为字节流
    image_data = base64.b64decode(base64_data)
    # 转为PIL图像
    return Image.open(BytesIO(image_data))

@app.route('/')
def index():
    return render_template('index.html')



@app.route('/predict-digit', methods=['POST'])
def predict_digit():
    try:
        # 获取前端传来的图像数据
        image_data = request.form.get('image')
        image = decode_base64_image(image_data)
        # 预处理
        tensor = preprocess_digit_image(image)
        # 模型预测
        with torch.no_grad():
            output = cnn_model(tensor)
            _, predicted = torch.max(output, 1)
            digit = predicted.item()
        return jsonify({'digit': digit})
    except Exception as e:
        print(f"识别错误: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/retrieve-images', methods=['POST'])
def retrieve_images():
    try:
        # 获取前端传来的草图数据
        sketch_data = request.form.get('sketch')
        sketch_image = decode_base64_image(sketch_data)
        # 预处理
        sketch_tensor = preprocess_sketch_image(sketch_image)
        # 检索图像
        top_images = retriever.retrieve(sketch_tensor, top_k=6)

        print(f"[DEBUG] 检索到 {len(top_images)} 个图像路径:")
        for i, path in enumerate(top_images):
            print(f"  {i}: {path}")

            # 读取图像并转换为base64
            results = []
            for i, img_path in enumerate(top_images):
                try:
                    # 检查文件是否存在
                    if not os.path.exists(img_path):
                        print(f"[ERROR] 文件不存在: {img_path}")
                        # 添加占位符
                        results.append(create_placeholder_image(f"文件不存在: {os.path.basename(img_path)}"))
                        continue

                    # 检查文件大小
                    file_size = os.path.getsize(img_path)
                    if file_size == 0:
                        print(f"[ERROR] 文件为空: {img_path}")
                        results.append(create_placeholder_image(f"文件为空: {os.path.basename(img_path)}"))
                        continue

                    print(f"[DEBUG] 读取文件 {i}: {img_path} (大小: {file_size} bytes)")

                    with open(img_path, 'rb') as f:
                        img_data = f.read()

                        # 验证读取的数据
                        if len(img_data) == 0:
                            print(f"[ERROR] 读取到空数据: {img_path}")
                            results.append(create_placeholder_image(f"读取失败: {os.path.basename(img_path)}"))
                            continue

                        # 获取文件扩展名
                        ext = os.path.splitext(img_path)[1].lower()
                        if ext == '.png':
                            mime_type = 'image/png'
                        elif ext == '.jpg' or ext == '.jpeg':
                            mime_type = 'image/jpeg'
                        else:
                            mime_type = 'image/jpeg'

                        # 编码为base64
                        img_base64 = base64.b64encode(img_data).decode('utf-8')
                        data_url = f"data:{mime_type};base64,{img_base64}"

                        results.append(data_url)

                        print(f"[DEBUG] 成功转换图像 {i}: {os.path.basename(img_path)}")

                except Exception as e:
                    print(f"[ERROR] 处理图像 {i} ({img_path}) 失败: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    # 添加错误占位符
                    results.append(create_placeholder_image(f"错误: {os.path.basename(img_path)}"))
                    continue

            print(f"[DEBUG] 总共返回 {len(results)} 个结果")
            for i, result in enumerate(results):
                if result and len(result) < 100:
                    print(f"  结果{i}: {result[:50]}...")


            return jsonify({'images': results})
    except Exception as e:
        print(f"检索错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


def create_placeholder_image(text):
    """创建错误占位符图像"""
    import cv2
    import numpy as np

    # 创建一个简单的占位符图像
    img = np.ones((150, 150, 3), dtype=np.uint8) * 200  # 灰色背景

    # 添加文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1
    color = (100, 100, 100)

    # 换行显示文本
    lines = []
    max_width = 140
    words = text.split()
    current_line = ""

    for word in words:
        test_line = f"{current_line} {word}".strip()
        if len(test_line) * 10 <= max_width:  # 估算宽度
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word

    if current_line:
        lines.append(current_line)

    # 居中绘制文本
    line_height = 15
    total_height = len(lines) * line_height
    start_y = (150 - total_height) // 2

    for i, line in enumerate(lines):
        text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
        text_x = (150 - text_size[0]) // 2
        text_y = start_y + i * line_height
        cv2.putText(img, line, (text_x, text_y), font, font_scale, color, thickness)

    # 转换为base64
    _, buffer = cv2.imencode('.png', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{img_base64}"



if __name__ == '__main__':
    app.run(debug=True)