import os
import cv2
import torch
import numpy as np
import math
import argparse
from PIL import Image
import supervision as sv

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="輸入圖片的本機路徑")
    args = parser.parse_args()
    
    IMG_PATH = args.image
    if not os.path.exists(IMG_PATH):
        print(f"找不到圖片: {IMG_PATH}")
        return

    # Step 1: 環境設定與模型初始化
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("Model loading...")
    sam2_checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam2_image_model = build_sam2(model_cfg, sam2_checkpoint)
    image_predictor = SAM2ImagePredictor(sam2_image_model)

    model_id = "IDEA-Research/grounding-dino-tiny"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

    # Step 2: 載入圖片 & 推論
    print(f"正在處理圖片: {IMG_PATH}")
    text_prompt = "animal. eye." # 尋找動物與眼睛

    image = Image.open(IMG_PATH).convert("RGB")
    img_cv2 = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=0.25, # default
        text_threshold=0.3,
        target_sizes=[image.size[::-1]]
    )

    input_boxes = results[0]["boxes"].cpu().numpy()
    labels = results[0]["labels"]

    # Step 3: 使用 SAM 2 取得分割結果
    image_predictor.set_image(np.array(image))

    masks, scores, logits = image_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )

    if masks.ndim == 3:
        masks = masks[None]
    elif masks.ndim == 4:
        masks = masks.squeeze(1)

    detections = sv.Detections(
        xyxy=input_boxes,
        mask=masks,
        class_id=np.arange(len(labels))
    )
    
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    mask_annotator = sv.MaskAnnotator()

    # 產生基礎分割圖 (帶有 Mask, Box, Label)
    annotated_image = img_cv2.copy()
    annotated_image = mask_annotator.annotate(scene=annotated_image, detections=detections)
    annotated_image = box_annotator.annotate(scene=annotated_image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)

    base_name = os.path.basename(IMG_PATH)
    img_segmentation = annotated_image.copy()
    img_intra = annotated_image.copy()
    img_inter = annotated_image.copy()

    cv2.imwrite(f"1_segmentation_{base_name}", img_segmentation)

    # Step 4: 計算眼睛資訊
    animals_boxes = []
    eyes_data = []

    # 使用 openCV 的 moments 取得中心點
    for i, label in enumerate(labels):
        if "animal" in label.lower():
            animals_boxes.append(input_boxes[i])
        elif "eye" in label.lower():
            mask = masks[i]
            m = cv2.moments(mask.astype(np.uint8))
            if m["m00"] != 0:
                cx = int(m["m10"] / m["m00"])
                cy = int(m["m01"] / m["m00"])
                eyes_data.append({"centroid": (cx, cy), "box": input_boxes[i]})

    animal_right_eyes = []
    has_intra_distance = False

    # 用 animal 標籤 Bounding Box 確認眼睛所屬
    for idx, a_box in enumerate(animals_boxes):
        x1, y1, x2, y2 = a_box
        my_eyes = []
        
        # for-loop 所有眼睛
        for eye in eyes_data:
            ex, ey = eye["centroid"]
            if x1 <= ex <= x2 and y1 <= ey <= y2:
                my_eyes.append((ex, ey))
                
        if my_eyes:
            my_eyes.sort(key=lambda p: p[0]) # 依 X 軸排序，小的是左眼，大的是右眼
            right_eye = my_eyes[-1] 
            animal_right_eyes.append(right_eye) # 記錄動物右眼
            
            # 測量每隻動物雙眼的距離
            if len(my_eyes) >= 2:
                has_intra_distance = True
                left_eye = my_eyes[0]
                # 計算單隻動物的雙眼距離
                intra_distance = math.sqrt((right_eye[0] - left_eye[0])**2 + (right_eye[1] - left_eye[1])**2)
                print(f"動物 {idx+1} 的雙眼距離: {intra_distance:.2f} px")
                
                # 👉 畫在 img_intra 畫布上
                cv2.line(img_intra, left_eye, right_eye, (255, 0, 0), 2)
                cv2.putText(img_intra, f"{intra_distance:.1f}px", (left_eye[0] - 20, left_eye[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(img_intra, f"{intra_distance:.1f}px", (left_eye[0] - 20, left_eye[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 150, 150), 1)

    if has_intra_distance:
        cv2.imwrite(f"2_intra_distance_{base_name}", img_intra)

    # Step 5: 測量任意兩隻動物的右眼距離
    if len(animal_right_eyes) >= 2:
        eye1 = animal_right_eyes[0]
        eye2 = animal_right_eyes[1]
        
        # 計算兩隻動物右眼距離
        inter_distance = math.sqrt((eye2[0] - eye1[0])**2 + (eye2[1] - eye1[1])**2)
        print(f"兩隻動物右眼距離: {inter_distance:.2f} px")
        
        cv2.circle(img_inter, eye1, 6, (0, 0, 255), -1) 
        cv2.circle(img_inter, eye2, 6, (0, 0, 255), -1)
        cv2.line(img_inter, eye1, eye2, (0, 255, 0), 3) 
        
        mid_point = (int((eye1[0]+eye2[0])/2), int((eye1[1]+eye2[1])/2) - 15)
        cv2.putText(img_inter, f"{inter_distance:.2f} px", mid_point, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img_inter, f"{inter_distance:.2f} px", mid_point, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imwrite(f"3_inter_distance_{base_name}", img_inter)
    else:
        print("圖片中無法辨識出兩隻動物的右眼。")

if __name__ == "__main__":
    main()