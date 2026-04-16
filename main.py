# train.py
from ultralytics import YOLO

if __name__ == "__main__":
    # 1. 載入 GDS-YOLO 架構 (此時只有骨架，沒有權重)
    model = YOLO("ultralytics/cfg/models/v8/GDS-YOLO.yaml")

    # 2. (可選) 載入官方預訓練權重來加速收斂，不吻合的層會自動跳過
    model = model.load("yolov8n.pt")

    # 3. 啟動訓練！
    # 所有底層的 dataloader, loss 計算, backpropagation 都會在這裡自動執行
    results = model.train(
        data="pcb_data.yaml",  # 你的數據集設定檔
        epochs=100,  # 訓練總輪數
        imgsz=640,  # 圖片輸入尺寸
        batch=16,  # 每次處理的圖片數量 (看你的 GPU 記憶體大小)
        device="0",  # 使用第 0 張 GPU
        project="PCB_Project",  # 存檔主資料夾名稱
        name="GDS_YOLO_run1",  # 這次訓練的子資料夾名稱
        workers=8,  # Dataloader 的多執行緒數量
    )
