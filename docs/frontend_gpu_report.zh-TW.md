# 前端 GPU 版進度（2026-12-19）

範圍：`kind=lines`，從場景到交給求解的稀疏矩陣（Operators）。輸出格式沒有改。

程式：https://github.com/b0yi/BOLT/tree/night （commit `6af95c5`，已包含上游 `main` 到 `62ddfcd`）

## 結果

前端每個 stage 的主要計算都已在 GPU 上。和原版 CPU 程式比，三個代表場景快 15–27 倍：

| 場景 | CPU 原版 | GPU 版 | 倍數 | VRAM 最高 |
|---|---|---|---|---|
| workshop | 13.2 s | 0.88 s | 15 | 1.2 GB |
| arcade | 35.2 s | 1.72 s | 20 | 1.6 GB |
| reading_room | 37.6 s | 1.41 s | 27 | 1.9 GB |

- 兩邊都從讀場景檔算到輸出矩陣，含啟動 GPU。arcade 的 1.72 s 裡有 1.3 s 在讀場景檔。
- 機器是 RTX 4060 Laptop（8 GB），CPU 用 20 個 thread，設定 `16 9 ld=1`、`OMP_WAIT_POLICY=passive`。
- CPU 原版跑 1 次，GPU 版跑 5 次取中位數。GPU 版的抖動不小，reading_room 是 1.22–1.91 s。這是粗略計時，不是正式數據。

## 需要你確認

1. **stage 3 的表改了算法，可以接受嗎？** cell 之間的傳輸表，原版用幾何算重疊面積，GPU 版改成每個節點射 16 條光線抽樣。
   - 以每節點 256–1024 條光線的結果當基準，量過 5 個場景：GPU 版平均誤差 4.8–7.6%，原版算法是 5.7–12.8%。誤差是「每個出口到各入口比例差的絕對值總和」再取平均。
   - 兩種表直接互比，workshop 和 arcade 平均差 15%。
   - 目前還沒有用最後的畫面比較過。
2. **求解要直接從 VRAM 讀矩陣嗎？** 現在算完會搬回主記憶體。要留在 VRAM，得先和負責求解的人談好介面。

## 各 stage 在哪裡跑

| Stage | GPU | 仍在 CPU |
|---|---|---|
| 1 分配三角形 | 同平面分組、依 cell 切割、檢查重複的面 | 打包上傳、三角形的標記 |
| 2 切出入口 | 截面與多邊形、切小片、配對、找相鄰小片 | 切割線、入口和出口編號、建立 cell 物件 |
| 3 cell 之間的光 | 全部計算（CUDA，加上 OptiX 射光線） | 只負責啟動 |
| 4 cell 裡面的光 | 走線（OptiX）、出口統計 | 把結果分到各 cell |
| 5 修正落點 | 落點試探（OptiX）、光線份額、各欄加總 | 整理、少數貼面的出口 |
| 6 輸出矩陣 | 稀疏區塊的數值 | 配置記憶體、複製、檢查 |

## 正確性

- **82 個場景全部跑完，沒有失敗。** 給兩邊同一份走線結果時，GPU 和 CPU 算出的矩陣每個數值都相同。
- **走線也各自跑時，78 個場景很接近。** 矩陣數值的平均差在 2e-4 以下。少數數值差得較多，原因是光線剛好打在兩個小片的交界。
- **有霧的 4 個場景差異較大：** `fog`、`cell_turned`、`point_fog`、`blog_contract_room`，平均差 0.03–0.11。
  - 原因：霧裡的飛行距離用光線方向的位元產生亂數，GPU 和 CPU 的 cos/sin 差最後一位，就會抽到另一個樣本。
  - 霧吸收的總量只差 0.3–1.2%，都在 1.3 個標準誤以內，沒有看到偏差。
- `ctest`（fp64）9/9 通過，後端分層檢查通過。
- **沒有測到的：** 上面的比對兩邊用同一張 stage 3 的表，所以不包含第 1 點提到的抽樣誤差。

## 限制

- 只有 `build_field_gpu` 用到 GPU 版。完整的畫面流程（frame）還沒接上。
- 只在單精度下跑。
- 需要 NVIDIA 顯示卡、CUDA 和 OptiX，建置時要加 `-DBOLT_WITH_GPU_BUILDER=ON -DOptiX_INSTALL_DIR=<OptiX SDK>`。

## 怎麼跑

```
OMP_WAIT_POLICY=passive ./build_field_gpu reading_room 16 9 ld=1 table=device
```

加上 `ops=check cpu=1` 會同時用 CPU 算一次並比對。
