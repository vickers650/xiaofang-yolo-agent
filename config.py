import os
from dotenv import load_dotenv
import time

# 加载环境变量
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ================== 时间戳配置 ==================
# 生成类似 20261016_195003 的字符串
RUN_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")

# ================== 目录配置 ==================
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output", f"run_{RUN_TIMESTAMP}")
LOGS_DIR = os.path.join(BASE_DIR, "logs", f"run_{RUN_TIMESTAMP}")
ARCHIVE_DIR = os.path.join(BASE_DIR, "archive") # 新增：归档目录

# 确保目录存在
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(ARCHIVE_DIR, exist_ok=True)

# 硅基流动配置
API_KEY = os.getenv("SILICONFLOW_API_KEY")
BASE_URL = "https://api.siliconflow.cn/v1"
MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"

# 支持的视频格式
SUPPORTED_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv')

# ================== YOLO 配置 ==================
# 通用模型
MODEL_WEIGHTS = "yolov8x.pt" 
# 专属模型（这是你刚训练出来的）
# CUSTOM_MODEL_WEIGHTS = "custom_best.pt" 
# 注意：专属模型现在不需要在这里配置了，
# 只要把 .pt 文件放进 custom_models 文件夹，程序会自动加载。
CONF_THRESHOLD = 0.20
TARGET_CLASSES = None
