# 成功任务演示

| 文件 | 来源 run | 指令 | 时长 | 结果 |
| --- | --- | --- | --- | --- |
| `traffic_light.mp4` | `traffic_newsit_20261231_1047` | 去红绿灯立牌前停下并趴下 | 57.4 s | 车头约 22 cm，自动 SIT |
| `blue_water_bucket.mp4` | `blue_barrel_close_20261230_1458` | 去蓝色大桶水那里 | 108.0 s | TASK_DONE / ARRIVED（12/30 版本，自动趴下尚未接通） |
| `tv_display.mp4` | `tv_fixed_20261231_1045` | 走到白墙前落地支架上的大电视前停下并趴下，避开桌面小显示器 | 58.9 s | 车头约 23 cm，自动 SIT |
| `green_mat.mp4` | `green_mat_live_20261231_1528` | 带我去大绿色垫子那块趴下 | 143.0 s | 锁定绿色垫子，末端直线接近至 0 m，自动 SIT |

所有视频均由对应 run 的**真实 RGB 图片帧（`rgb/*.jpg`，640×480，4 fps）按时间顺序逐帧合成**，未做剪辑或补帧；原始帧另存于桌面 `真实任务图片帧/<run>/rgb/`。

`metadata/` 下保存每段任务对应的 `trial_summary.json` 与 `events.jsonl`，用于核对结束状态、指令文本、子任务切换与 `sit_seen` 标志。
