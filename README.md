# 多引擎级联视频目标检测与多模态研判 Agent

基于 YOLOv8 多模型级联 + Qwen3-VL 的离线视频目标检测与智能研判流水线。

## 功能
- YOLOv8 通用模型逐帧粗筛，命中高置信人/车/卡车/公交时触发 `custom_models/` 专属模型级联精修
- 目标截图裁剪 + 空间分桶去重（最多 100 张）
- 按类别路由 Qwen3-VL Prompt 生成结构化研判报告
- 输出带框标注视频、逐帧检测 JSON、目标截图、TXT 报告，并自动归档原视频
- 支持自定义 YOLO 权重热插拔（如消防栓 fire_hydrant 模型）

## 目录结构
- `config.py`：目录、时间戳、阈值与 API 配置
- `main_yolo_video.py`：主流程入口
- `step2_yolo_inference.py`：视频读取与模型全局缓存
- `step3_parse_detections.py`：YOLO 结果解析与过滤
- `step4_render_output.py`：画框/保存 JSON 辅助
- `step5_vlm_analyze.py`：Qwen3-VL 分类研判
- `custom_models/`：自定义专属模型权重（需自行放入 `.pt`）
- `fire_data.yaml` / `my_data.yaml`：训练数据集配置（使用前请改成本地路径）

## 环境变量
复制 `.env.example` 为 `.env`：

```env
SILICONFLOW_API_KEY=你的密钥