# UavTargetLocator (`uav-target-locator`)

**2026 總統盃無人機競賽機載目標定位系統** — 非 DJI 無人機搭載 **GoPro + NVIDIA Jetson Orin + ArduPilot 飛控** (地面站:**Mission Planner**)。即時偵測「停在車上的紅色 X 標記」、確認 marker-on-car、對車輛進行 GPS 地理定位，並以 MAVLink `CAMERA_TRACKING_GEO_STATUS` 將單一最佳目標回報給 Mission Planner。競賽評分:辨識 + 定位誤差 **≤ 50 m 即獲滿分**。

## Pipeline

```
GoPro (USB) → capture → detect (RT-DETR) → confirm (marker-on-car) → track (連續 N 幀)
            → locate (geolocate + 雲台指令角度 + GoPro 內參) → MAVLink CAMERA_TRACKING_GEO_STATUS
```

- `capture.FrameSource` — 永遠取最新影格 (丟棄過期影格，延遲不累積)
- `detector.Detector` — RT-DETR 偵測 `car` / `marker` 兩類
- `confirm.confirm_targets` — 確認 marker 框足夠包含於 car 框內
- `tracker.TargetTracker` — 連續多幀確認才鎖定目標，短暫丟失仍維持鎖定
- `locate.locate` — 由車輛框 + 無人機遙測 + 相機內參 + 雲台指令角度推算目標 GPS (演算法 vendored 於 `geolocate/`，上游參考 `../drone-GPS-locate`)
- `mavlink_sink.MavlinkTargetSink` — 限速回報單一最佳目標;無目標時回報 `IDLE` 而非停止發送

## 快速開始 — 開發機(無硬體)

以影片檔 + 固定遙測跑完整 pipeline，不需 Jetson、相機或飛控:

```bash
cp config.example.yaml config.yaml
# 編輯 config.yaml:
#   source: /path/to/test_clip.mp4      # 或 rtsp:// 串流
#   telemetry: static

PYTHONPATH=src python -m uav_target_locator config.yaml
```

開啟 `http://localhost:8010/` 觀看即時標註畫面，或輪詢 `/detections`、`/targets`。

測試(全部離線，不需相機/飛控/網路):

```bash
python -m pytest tests/ -q
```

## 部署 — Jetson Orin(飛行構型)

```bash
pip install -e .
uav-target-locator /etc/uav-target-locator/config.yaml
```

飛行設定重點:

- `model:` 指向**在 Orin 上就地編譯**的 TensorRT `.engine` (engine 與硬體/版本綁定，不可從別台機器複製)
- `intrinsics_json:` 指向 GoPro 校正檔(GoPro 桶狀畸變大，**校正為必要步驟**，以 `calibrate/` 產生)
- `telemetry: mavlink` + `mavlink_url:` 指向飛控連線(直連 serial 或 mavlink-router UDP 分流)

開機自動啟動(systemd)與 engine 編譯流程見 [`docs/deployment.md`](docs/deployment.md)。

## Web 監看介面(bench 除錯用，非通訊通道)

| Endpoint | 用途 |
|---|---|
| `GET /` | 即時標註畫面(MJPEG) |
| `GET /detections` | 所有原始偵測框 (含 GPS 估計) |
| `GET /targets` | 通過確認 + 追蹤的 marker-on-car 目標 |
| `POST /gimbal/nadir` | 解除 ROI 鎖定，雲台回到掃描角度 (預設 nadir) |
| `POST /gimbal/lock/{track_id}` | 雲台鎖定指定目標 (ROI) |

正式輸出通道是 MAVLink;雲台 ROI 鎖定期間，地理定位無效，系統會改發 `IDLE` 而非錯誤座標。

## 文件

| 文件 | 內容 |
|---|---|
| [`docs/README.md`](docs/README.md) | 完整專案說明與快速開始 |
| [`docs/hardware.md`](docs/hardware.md) | GoPro USB 兩種擷取路徑、Orin 供電散熱、飛控↔Orin 連線 |
| [`docs/calibration.md`](docs/calibration.md) | GoPro 相機校正 (必要)、Linear vs Wide/SuperView 注意事項 |
| [`docs/mavlink.md`](docs/mavlink.md) | MAVLink 路由、`CAMERA_TRACKING_GEO_STATUS` 欄位對應、定位假設 |
| [`docs/deployment.md`](docs/deployment.md) | Orin 上編譯 TensorRT engine、systemd 服務、日誌 |
| [`docs/testing.md`](docs/testing.md) | Bench 驗證順序:單元測試 → 影片煙霧測試 → MAVLink loopback → 實地精度驗證 |
| [`docs/gimbal.md`](docs/gimbal.md) | Tarot T-3D VI 雲台:接線、ArduPilot 參數、nadir 保持與目標鎖定 |

## 相依姊妹專案(不在此 repo 內)

- **drone-GPS-locate**(本機 `../drone-GPS-locate`)— bbox→GPS 演算法上游參考。演算法已 vendor 進本專案 `src/uav_target_locator/geolocate/`，不再以套件安裝；演算法修正請在該 repo 開發後 diff 同步進來。
- **`uav-yolo-detection`**(本機 `../uav-yolo-detection`)— 負責 RT-DETR 訓練與匯出，提供模型權重 (開發機用 `best.pt`，Orin 上另行編譯 `.engine`)。
