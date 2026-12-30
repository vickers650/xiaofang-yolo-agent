import cv2
import json

def render_frame_and_save(frame, result, writer, frame_idx):
    annotated_frame = result.plot()
    writer.write(annotated_frame)

def save_detections_log(all_detections, output_json_path): # 增加参数
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(all_detections, f, ensure_ascii=False, indent=2)
    print(f"📄 检测明细日志已保存至: {output_json_path}")