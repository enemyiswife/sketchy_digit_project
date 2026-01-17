import torch
print(torch.cuda.is_available())  # 输出 True 表示GPU可用
print(torch.cuda.device_count())  # 输出GPU数量（通常为1）
print(torch.cuda.get_device_name(0))