import config

def parse_frame_detections(result, frame_idx):
    """解析单帧的 YOLO 推理结果"""
    frame_detections = []
    
    if result.boxes is None:
        return frame_detections

    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        cls_name = result.names[cls_id]
        conf = float(box.conf[0].item())
        
        # 过滤低置信度目标
        if conf < config.CONF_THRESHOLD:
            continue
            
        # 如果指定了关注类别，则只保留对应类别
        if config.TARGET_CLASSES is not None and cls_id not in config.TARGET_CLASSES:
            continue

        # 获取中心点及宽高，转换为左上角和右下角坐标
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        
        frame_detections.append({
            "frame": frame_idx,
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": round(conf, 4),
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
        })
        
    return frame_detections