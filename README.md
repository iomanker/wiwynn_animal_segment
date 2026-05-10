## TL;DR
於 COCO 資料集上，實作 Zero-shot 的動物雙眼與跨個體右眼之精準分割與距離測量。採用 Grounded-SAM-2 結合 OpenCV。利用 Grounding DINO 進行開放詞彙物件定位，SAM 2 確保極高 IoU 的邊界精準度，最後透過空間動差萃取眼睛幾何質心作為測量基準。

## 前置作業
1. 準備基礎環境與權重
    * 透過[原專案 - Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2)進行安裝
```bash=
cd Grounded-SAM-2
make build-image
```
2. 在 Grounded-SAM-2 啟動 Docker 容器
```bash=
make run
```
4. 執行本專案指令
```bash=
python main.py --image assets/430733774_60844c3a28_z.jpg
```
4. 函式庫除錯
* 問題一
```plain=
[transformers] Disabling PyTorch because PyTorch >= 2.4 is required but found 2.3.1
AutoModelForZeroShotObjectDetection requires the PyTorch library but it was not found in your environment.
```
* 問題一解決方法：與 PyTorch 相關函式庫同步升級到 2.4，並且重新編譯 SAM 2
```plain=
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install xformers==0.0.27.post2

cd segment-anything-2 
pip install -e .
```
* 問題二
```plain=
GroundingDinoProcessor.post_process_grounded_object_detection() got an unexpected keyword argument 'threshold'
```
* 問題二解決方法：更新後參數名稱也有更新，將 `threshold` 改成 `box_threshold` 即可

## 內文
1. 請用 COCO 資料集 , 挑出有兩隻動物(含或以上)的圖片 , 動物任選
![ID524594_COCO](./assets/430733774_60844c3a28_z.jpg)
    * 原圖連結：https://cocodataset.org/#explore?id=524594
2. 請用 Segmentation 模型將動物的輪廓 / 動物的眼睛 個別框出
![1_segmentation_430733774_60844c3a28_z](./1_segmentation_430733774_60844c3a28_z.jpg)
3. 請量測每隻動物 , 雙眼的距離
![2_intra_distance_430733774_60844c3a28_z](2_intra_distance_430733774_60844c3a28_z.jpg)
4. 請量測任意兩隻動物 , 右眼的距離
![3_inter_distance_430733774_60844c3a28_z](3_inter_distance_430733774_60844c3a28_z.jpg)
    * 右眼定義：是以動物正面向鏡頭後得到在圖片的右邊為「右眼」。以目前能使用的分割模型，僅能取得動物眼睛的標籤，若需要像人類解剖學角度得到 Facial Landmarks 左右眼，VLM 方式得到動物朝向結果或許是最快方法。因此在受限條件下，本結果是藉由提取眼部 mask 的質心，並取影像座標 $X$ 軸較小的值作為『右眼』進行距離計算。
5. 解釋使用甚麼AI模型 , 為什麼 , 評估標準公式是甚麼
    * 使用模型為 **Grounded-SAM**：Grounded-SAM 結合了 Grounding DINO（詞彙輸入物件偵測）與 SAM 2（高精度任意分割）。只需輸入 Prompt `"animal eye"`，模型就能在未經專門 Fine-tuning 的情況下，精準提取目標的 Mask。
    * 使用 **IoU** 作為 metrics 選擇模型：SAM 2 由於在龐大的 SA-1B 資料集上訓練，其對邊界 (Boundaries) 的感知能力極強，能給出非常銳利的分割邊緣。邊緣的精準度直接決定了測量的準確度，而在論文中，反映在它擁有極高的 IoU 分數，以便在分割眼睛時候誤差偏移下降。
6. 解釋量測的方式與公式 , 以及怎麼驗證
    * 眼睛中心點測量方式：不規則形狀（如動物眼睛），取其幾何質心 (Centroid) 是最穩定的特徵點萃取方式。
    * 眼睛距離測量方式：取得質心後使用歐式距離方式取得圖片平面座標的像素距離
    * Qualitative Visualization： 透過 OpenCV 將 Bounding Box、Segmentation Mask 疊加於原圖，並繪製質心座標在各個眼睛之間距離連線。這能用人眼直觀判定推論結果與距離計算是否符合邏輯預期。