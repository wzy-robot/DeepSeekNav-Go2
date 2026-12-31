# DeepSeekNav-Go2

**仅限非商业研究使用 · Non-commercial research only**

本项目公开真机部署源码和实测演示。允许为非商业研究使用、修改和再分发，须保留许可及署名并标明修改。商业使用须事先取得书面授权。详见 [LICENSE](LICENSE)。第三方模型、权重和依赖遵循各自许可。

> 真机运行前请先在禁止运动模式下验证传感器、避障、急停与控制权限。演示仅反映特定环境下的试验结果。请通过环境变量配置服务地址与凭据，切勿提交密钥、运行日志或本地环境文件。

## DeepSeekNav + LightNav-0.5（Go2 室内目标接近与自动趴下）

在 Unitree Go2 + Intel D435i 上运行的室内自由探索与目标接近系统：**初始视野看不到目标也能自主探索，发现目标后车头前缘距目标/支架 20–30 cm 停下并自动趴下**。

- 慢脑：DeepSeek 兼容 API（默认走环境变量配置的端点；支持运行时切本机 Ollama `qwen3.5:4b`）
- 快脑：LightNav-0.5（WebSocket 8051，约 6.3 s 一次 chunk）
- 平台：ROS 2 Humble / Jetson NX

## 成功任务演示

| 任务 | 指令 | 视频 | 时长 | 结果 |
| --- | --- | --- | --- | --- |
| 红绿灯立牌 | 去红绿灯立牌前停下并趴下 | [demos/traffic_light.mp4](demos/traffic_light.mp4) | 57.4 s | 车头约 22 cm 停下，自动 SIT，`sit_seen: true` |
| 蓝色大桶水 | 去蓝色大桶水那里 | [demos/blue_water_bucket.mp4](demos/blue_water_bucket.mp4) | 108.0 s | `TASK_DONE / ARRIVED`（12/30 版本，当时尚未接通自动趴下） |
| 大电视显示器 | 走到房间白墙前落地支架上的大电视（黑色大屏幕）前停下并趴下；不要去木桌上那台小电脑显示器那里 | [demos/tv_display.mp4](demos/tv_display.mp4) | 58.9 s | 车头约 23 cm 停下，自动 SIT，`sit_seen: true`，未误认桌面显示器 |
| 大绿色垫子 | 带我去大绿色垫子那块趴下 | [demos/green_mat.mp4](demos/green_mat.mp4) | 143.0 s | 锁定绿色垫子，末端直线接近至 0 m，自动 SIT，`sit_seen: true` |

所有视频均由对应 NX run 的**真实 RGB 图片帧（`rgb/*.jpg`，640×480，4 fps）按时间顺序逐帧合成**，未剪辑或补帧。

每段视频的原始 `trial_summary.json` 与 `events.jsonl` 放在 `demos/metadata/`，对应 NX 上的 run 目录名：

- `traffic_newsit_20261231_1047`
- `blue_barrel_close_20261230_1458`
- `tv_fixed_20261231_1045`
- `green_mat_live_20261231_1528`


## 核心机制（统一规则，不按目标类型改条件）

1. **每轮全新任务**：`start_task()` 对 `TopoMemory` 做 reset + mission 隔离，没有上一轮任务记忆；任务内允许用「锁定目标最后观测位置 + odom」盲走近。
2. **身份 / 位置 / 可见性分离**：`TARGET_DETECT` 用 0–1000 归一化坐标；身份不符、贴边/裁剪框、单次位移 >0.25 m 都不更新目标 XY；电视按估算宽度门限 0.60 m 拒绝桌面小显示器。
3. **末端锚点冻结**：目标进入 1.0 m 且朝向范围内后冻结目标 XY，近距检测只刷新可见性，避免近大远小导致目标点漂移与末端左右摆头。
4. **末端直线接近**：忽略快脑 chunk/pivot，v≈0.16 m/s、|w|≤0.06 rad/s，深度硬底线 5 cm、5–16 cm 缓刹；到达后发 `SIT` 动作触发 `/robot/sit`。
5. **车头口径**：相机在车头最前缘（`camera_forward_offset_m: 0.40`），中心到达半径 0.65 m 即车头前缘约 0.25 m（20–30 cm 目标区间）。
6. **链路兜底**：`CONTROL_LOST` watchdog 在代理/控制链路失联时自动 SIT；单次反向 pivot 需连续 2 段确认，防止左右摆头抵消。

## 目录结构

```
deepseeknav/      核心包：engine / protocol / slow_brain_llm / tracker / target_memory / nodes/nav_node ...
config/           生产配置 deepseeknav.yaml 与任务配置
scripts/          启动、停止、录制与离线检查脚本
tests/            离线单元测试（含目标门限、锚点冻结、末端直线、SIT 动作）
demos/            四段成功任务视频与事件元数据
```

## 运行要点（NX 部署）

密钥只读环境变量，仓库内不含任何明文密钥：

```bash
export DEEPSEEK_BASE_URL=... DEEPSEEK_MODEL=... DEEPSEEK_API_KEY=...
```

默认 `api_mode: local` 走通过环境变量配置的 DeepSeek 兼容 API；本机 Ollama 慢脑用 `DEEPSEEKNAV_API_MODE=ollama` 运行时覆盖。仓库内不含任何内部端点、公司域名、模型标识或密钥。配置文件中的 `/home/nvidia/...` 为 NX 上的部署路径，换机器时按需修改。

## 已知边界

- 「出办公室门后趴下」的 `PASS_DOOR` 技能尚未与慢脑规划接通，当前未通过；且 `/livox/lidar` 在该环境无发布，过门缺少雷达证据。
- 官方 LightNav-0.5 是 10 Hz 连续视频历史 + `stop` token 的单模型闭环；本工程以约 6.3 s 低频调用快脑，因此 20–30 cm 的几何精度由外层冻结锚点 + 末端直线 + 深度门兜底，而非 LightNav 原生保证。
