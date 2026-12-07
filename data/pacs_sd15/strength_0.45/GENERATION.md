# img2img 生成参数记录 — strength 0.45

- **生成时间**：2026-12-07T13:27:46 开始；done in 33m03s
- **模型**：Stable Diffusion v1.5（本地 `/mnt/shared-storage-user/wenfarong/cv_sjtu/sd15`，运行时零联网）
- **输入**：`data/pacs/photo`（1670 张，递归扫描）
- **输出**：1670 张 PNG，`512×512`，镜像输入目录结构（`<类别>/<文件名>.png`）

## 超参数

| 参数 | 值 |
| --- | --- |
| denoising strength | **0.45**（实际去噪步数 ≈ 30 × 0.45 ≈ 13 步） |
| num_inference_steps | 30 |
| guidance scale (CFG) | 7.5 |
| batch size | 1 |
| 分辨率 | 512×512（短边缩放后中心裁剪） |
| 设备 / 精度 | device cuda，dtype torch.float16 |

## Prompt

```
a pencil sketch drawing, black and white line art, clean white background
```

## Negative prompt

```
photo, photograph, colorful, realistic, watermark, text, signature, blurry, low quality, deformed, extra limbs
```

## 种子

- 策略：`per-image`，base_seed = 42
- per-image 公式：`seed = (base_seed + md5(相对路径)[:4]) mod 2^31-1`，每张图种子不同但重跑完全一致
- 每个输出文件实际使用的种子见本目录上一级 `../manifest.csv`（output/input/strength/seed/seconds 五列）
