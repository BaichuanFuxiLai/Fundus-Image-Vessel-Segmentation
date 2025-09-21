1. 环境准备
首先，确保您的系统中已安装 Python 和 pip，并拥有支持 CUDA 的 NVIDIA 显卡。

克隆项目到本地，并安装所有依赖库：
git clone <项目地址>
cd <项目目录>
pip install -r requirements.txt

2. 数据集准备
请将 DRIVE 和 CHASE-DB1 数据集下载并解压到 data/ 目录下。请确保文件结构与项目代码中的预期一致。
data/
├── CHASEDB1/
│   ├── test/
│   └── training/
└── DRIVE/
    ├── test/
    └── training/
3. 运行命令行操作
您可以通过在 main.py 脚本后附加参数来运行不同的任务。
训练模型
在 DRIVE 数据集上训练 U-Net 模型：
python main.py --mode train --dataset DRIVE --model unet --device cuda
评估模型
使用训练好的模型在 DRIVE 测试集上进行评估：
python main.py --mode eval --dataset DRIVE --checkpoint experiments/best.pth
拉普拉斯分解
批量分解 DRIVE 测试集中的所有图像：
python main.py --mode lap --dataset DRIVE
批量分解 CHASE-DB1 测试集中的所有图像：
python main.py --mode lap --dataset CHASE
结果示例
JSON
{
  "AUC": 0.9944,
  "F1": 0.8150,
  "Precision": 0.6877,
  "Recall": 1.0,
  "Specificity": 0.0,
  "Sensitivity": 1.0,
  "threshold": 0.5
}
拉普拉斯分解结果
分解后的图像将保存在 experiments/laplacian_DRIVE_test 和 experiments/laplacian_CHASE_test 文件夹中。
您将发现高频层突出血管边缘和细小毛细血管，而低频层则保留视盘和背景光照等大尺度信息。