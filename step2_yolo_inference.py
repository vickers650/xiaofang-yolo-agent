import os
import cv2
from ultralytics import YOLO
import config

# 🌟 全局变量：用于缓存已加载的模型，避免重复加载
_GLOBAL_MODELS_CACHE = None

def _load_all_models():
    """加载通用模型和所有专属模型（只执行一次）"""
    print(f"🤖 正在加载多引擎模型...")
    models = {
        "general": YOLO(config.MODEL_WEIGHTS),
        "customs": {}
    }
    print(f"  - ✅ 通用模型加载成功: {config.MODEL_WEIGHTS}")
    
    custom_dir = os.path.join(config.BASE_DIR, "custom_models")
    os.makedirs(custom_dir, exist_ok=True)
    
    for file_name in os.listdir(custom_dir):
        if file_name.endswith(".pt"):
            model_path = os.path.join(custom_dir, file_name)
            models["customs"][file_name] = YOLO(model_path)
            print(f"  - ✅ 专属模型加载成功: {file_name}")
            
    if not models["customs"]:
        print(f"  - ⚠️ 未找到任何专属模型，将仅使用通用模型。")
        
    return models

def process_video_frames(video_path):
    """读取指定的视频文件并进行逐帧推理"""
    global _GLOBAL_MODELS_CACHE
    
    print(f"📹 [2/6] 正在读取视频源: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频文件: {video_path}，请检查文件是否损坏！")
        return None, None, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📊 视频信息: 分辨率 {width}x{height}, FPS: {fps:.2f}, 总帧数: {total_frames}")

    # 🌟 核心优化：如果模型还没加载过，才去加载；否则直接用缓存
    if _GLOBAL_MODELS_CACHE is None:
        _GLOBAL_MODELS_CACHE = _load_all_models()
    else:
        print("  - ♻️ 复用已加载的模型，跳过重复加载。")

    return cap, _GLOBAL_MODELS_CACHE, {"fps": fps, "width": width, "height": height, "total": total_frames}