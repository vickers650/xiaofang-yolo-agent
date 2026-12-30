import os
import base64
from openai import OpenAI
import config

# 核心：为不同的物体准备不同的“专业提示词模板”
OBJECT_PROMPTS = {
    "car": "你是一个专业的智能交通分析助手。请观察这张车辆截图，输出：\n1. 车身颜色\n2. 车辆类型（轿车、SUV、MPV、卡车等）\n3. 车牌号码（看不清写“未识别”）。",
    "truck": "你是一个专业的智能交通分析助手。请观察这张卡车截图，输出：\n1. 车身颜色\n2. 卡车类型（厢式货车、平板车、牵引车等）\n3. 货箱上是否有文字或Logo。",
    "person": "你是一个专业的安防监控助手。请观察这张人物截图，输出：\n1. 性别与大致年龄段\n2. 衣服颜色与款式（如：黑色短袖、蓝色长裤）\n3. 是否携带物品（如：背包、手机、雨伞）。",
    "tv": "你是一个商场巡检助手。请观察这个屏幕截图，输出：\n1. 屏幕播放的内容描述\n2. 屏幕上是否有文字。",
    "default": "你是一个专业的图像分析助手。请详细描述这张图片中的主要内容、物体特征和可能发生的动作。"
}

def analyze_snapshot(image_path, class_name):
    print(f"🧠 正在请求大模型研判: {class_name} ({os.path.basename(image_path)})")
    
    with open(image_path, "rb") as f:
        base64_image = base64.b64encode(f.read()).decode('utf-8')
        
    client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)
    
    # ==== 核心改动：动态获取提示词 ====
    # 如果 class_name 在字典里，用专属提示词；如果不在（比如是一只猫），用 default 兜底
    prompt = OBJECT_PROMPTS.get(class_name.lower(), OBJECT_PROMPTS["default"])
    
    try:
        response = client.chat.completions.create(
            model="Qwen/Qwen3-VL-8B-Instruct", 
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
            ]}],
            max_tokens=200,
            temperature=0.1
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"❌ 大模型分析失败: {e}")
        return "分析失败"