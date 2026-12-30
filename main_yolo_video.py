import os
import cv2
import shutil
import config
from step2_yolo_inference import process_video_frames
from step3_parse_detections import parse_frame_detections
from step4_render_output import render_frame_and_save, save_detections_log
from step5_vlm_analyze import analyze_snapshot 

def process_single_video(video_path):
    """处理单个视频的完整流水线"""
    file_name = os.path.basename(video_path)
    file_name_no_ext = os.path.splitext(file_name)[0]
    
    # 动态生成输出路径
    output_video_path = os.path.join(config.OUTPUT_DIR, f"{file_name_no_ext}_annotated.mp4")
    output_json_path = os.path.join(config.LOGS_DIR, f"{file_name_no_ext}_detections.json")
    report_path = os.path.join(config.OUTPUT_DIR, f"{file_name_no_ext}_智能分析报告.txt")
    
    # 为当前视频建一个存截图的文件夹
    snapshot_dir = os.path.join(config.OUTPUT_DIR, f"{file_name_no_ext}_snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"🎬 正在处理视频: {file_name}")
    print(f"{'='*60}")

    # 1. 初始化视频流与模型
    cap, models, meta = process_video_frames(video_path)
    if cap is None:
        return False 
        
    model_general = models['general']
    
    # 🌟 核心修改 1：获取所有的专属模型字典 (不再是单个 model_custom)
    custom_models = models.get('customs', {}) 

    # 2. 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_video_path, fourcc, meta["fps"], (meta["width"], meta["height"]))
    
    all_frame_detections = []
    frame_idx = 0
    
    saved_snapshots = {} # 存 "图片路径": "类别"
    saved_ids = set()    # 存 "唯一ID"，防止重复截图

    print("🎞️ 正在逐帧推理（多引擎级联触发模式）...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
            
        # =========================================================
        # 阶段一（粗筛）：通用模型极速扫描
        # =========================================================
        results_general = model_general(frame, imgsz=1280, verbose=False)[0]
        
        detections = parse_frame_detections(results_general, frame_idx)
        all_frame_detections.extend(detections)
        
        trigger_cascade = False 
        annotated_frame = frame.copy()
        
        for box in results_general.boxes:
            cls_name = results_general.names[int(box.cls[0])]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # 画通用模型的框 (绿色)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 【触发条件】
            if cls_name in ['person', 'car', 'truck', 'bus'] and conf > 0.7:
                trigger_cascade = True
                
                if len(saved_snapshots) < 100:
                    obj_id = f"{cls_name}_{x1//100}_{y1//100}"
                    if obj_id not in saved_ids:
                        saved_ids.add(obj_id)
                        crop = frame[max(0, y1):min(meta['height'], y2), max(0, x1):min(meta['width'], x2)]
                        if crop.size > 0:
                            img_name = f"frame{frame_idx}_{obj_id}.jpg"
                            img_path = os.path.join(snapshot_dir, img_name)
                            cv2.imwrite(img_path, crop)
                            saved_snapshots[img_path] = cls_name

        # =========================================================
        # 阶段二（级联精修）：遍历所有专属模型进行精修
        # =========================================================
        # 🌟 核心修改 2：如果触发了，且专属模型字典不为空，就循环调用所有专属模型
        if trigger_cascade and custom_models:
            for model_name, custom_model in custom_models.items():
                results_custom = custom_model(frame, imgsz=1280, verbose=False)[0]
                
                for box in results_custom.boxes:
                    cls_name = results_custom.names[int(box.cls[0])]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # 画专属模型的框 (红色)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    
                    # 在框上写上 模型名字 + 识别出的类别
                    label_text = f"[{model_name}] {cls_name}"
                    cv2.putText(annotated_frame, label_text, (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # 写入视频
        writer.write(annotated_frame)
        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"   ⏱️ 已处理 {frame_idx} 帧...")

    cap.release()
    writer.release()
    
    print(f"\n💾 [5/6] 带标注的视频已保存至: {output_video_path}")
    save_detections_log(all_frame_detections, output_json_path)
    
    # ===== 生成大模型分析报告 =====
    if saved_snapshots:
        print(f"\n🧠 [6/6] 开始进行大模型深度研判，共需分析 {len(saved_snapshots)} 个目标...")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"视频名称: {file_name}\n")
            f.write(f"共抓拍到关键目标: {len(saved_snapshots)} 个\n\n")
            
            for img_path, class_name in saved_snapshots.items():
                ai_analysis = analyze_snapshot(img_path, class_name)
                f.write(f"--- 目标类别: {class_name} (截图: {os.path.basename(img_path)}) ---\n")
                f.write(ai_analysis + "\n\n")
        print(f"📄 智能分析报告已保存至: {report_path}")
    else:
        print("\n⚠️ 没有抓拍到符合条件的目标，跳过深度分析。")

    # 最后一步：归档
    archive_path = os.path.join(config.ARCHIVE_DIR, file_name)
    try:
        shutil.move(video_path, archive_path)
        print(f"📦 原视频已自动移入归档目录: {archive_path}")
    except Exception as e:
        print(f"⚠️ 归档失败，原视频仍留在 input 目录: {e}")
        
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("🎬 Agent4 视频物品识别 Agent - 多引擎级联版")
    print("=" * 60)

    video_files = [f for f in os.listdir(config.INPUT_DIR) 
                   if f.lower().endswith(config.SUPPORTED_EXTENSIONS)]
    
    if not video_files:
        print(f"⚠️ 在 {config.INPUT_DIR} 目录下没有找到任何视频！")
        print("请把 .mp4/.avi 视频放进 input 文件夹后再运行。")
    else:
        print(f"📁 发现 {len(video_files)} 个视频，准备处理...")
        for video_file in video_files:
            full_path = os.path.join(config.INPUT_DIR, video_file)
            process_single_video(full_path)
        
        print("\n" + "=" * 60)
        print("🎉 所有视频处理完毕！请去 output 和 logs 文件夹查看结果。")
        print("=" * 60)