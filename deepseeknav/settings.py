"""Configuration loading.

Priority: environment variables > config file > dataclass defaults.

Secrets: the API key is read ONLY from ``DEEPSEEK_API_KEY``. It is never
written into config files, source code, logs or status payloads.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace

# Endpoint / model are supplied at deployment time via environment variables.
# No internal host, company domain or model identifier is embedded here.
DEFAULT_INTERNAL_BASE = ""
DEFAULT_EXTERNAL_BASE = ""
DEFAULT_MODEL = ""

ENV_BASE = "DEEPSEEK_BASE_URL"
ENV_KEY = "DEEPSEEK_API_KEY"
ENV_MODEL = "DEEPSEEK_MODEL"
# Per-run override (does NOT change the default config):
#   DEEPSEEKNAV_API_MODE=ollama  -> local Ollama slow brain
#   OLLAMA_BASE_URL / OLLAMA_MODEL / OLLAMA_REASONING_EFFORT
ENV_API_MODE = "DEEPSEEKNAV_API_MODE"
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"


@dataclass(frozen=True)
class Settings:
    # ---- API ----------------------------------------------------------------
    api_mode: str = "local"          # local | relay | ollama
    base_url: str = DEFAULT_EXTERNAL_BASE
    model: str = DEFAULT_MODEL
    api_timeout_s: float = 12.0
    api_retries: int = 1
    api_max_tokens: int = 900
    api_disable_thinking: bool = True   # deepseek-flash spends all tokens on reasoning unless disabled; retried without the field on HTTP 400
    api_reasoning_effort: str = ""      # "none" for Ollama qwen3.5 (disable thinking trace)
    relay_dir: str = ""
    relay_timeout_s: float = 40.0

    # ---- Robot / camera geometry --------------------------------------------
    robot_length_m: float = 0.80
    robot_width_m: float = 0.60
    robot_height_m: float = 0.40
    image_width: int = 640
    image_height: int = 480
    hfov_deg: float = 69.0
    camera_height_m: float = 0.35

    # ---- Model -> trajectory ------------------------------------------------
    history_frames: int = 5
    frame_stride: int = 2
    jpeg_quality: int = 80
    horizon: int = 10                     # max waypoints per prediction (batch upper bound)
    horizon_min: int = 5                  # model is asked for 5..horizon waypoints
    waypoint_dt_s: float = 1.00           # rows spaced 1 s apart -> 10 rows cover 3 m at 0.3 m/s
    infer_min_interval_s: float = 0.45
    backup_trigger_rows: int = 3          # request a new batch once <= 3 backup rows are left ahead
    # Must be longer than a full API round-trip (relay adds ~1-2 s) or every
    # trajectory expires between two replies and the robot stops each cycle.
    trajectory_stale_s: float = 30.0
    request_max_lateral_m: float = 0.25   # per-row lateral budget kept inside the smooth corridor
    request_min_progress_m: float = 0.12
    request_min_lead_s: float = 1.40     # start next inference at least this long before trajectory end
    request_lead_latency_factor: float = 1.25   # plus (last API latency * factor), capped by horizon span - 0.6s

    # ---- Tracking -----------------------------------------------------------
    control_hz: float = 20.0
    v_max: float = 0.30
    w_max: float = 0.45
    a_v: float = 0.60
    a_w: float = 1.50
    lookahead_m: float = 0.45
    turn_in_place_rad: float = 0.70
    rotate_w: float = 0.50          # Go2 起步实测: |wz| >= 0.5 才转
    min_step_v: float = 0.25        # Go2 物理死区 0.05~0.20 m/s
    end_brake_m: float = 0.15
    # Per-waypoint consumption: a prediction batch carries 5-10 waypoints.
    # Normally only the first (row 0) is executed, then a fresh batch is
    # requested.  The remaining rows are backup targets used only while the
    # next batch is still in flight (slow/stalled fast brain).
    waypoint_reach_m: float = 0.08  # consider the active waypoint reached within this distance
    waypoint_slow_m: float = 0.35   # brake zone before the LAST waypoint of a batch
    # In-place rotation detection: rows whose positions all sit at one point
    # (the rotation anchor) only differ in yaw; steering uses their yaw, not
    # the (noise-level) position bearing.
    in_place_turn_m: float = 0.06
    # Re-anchor a late reply onto the current pose when the robot rotated more
    # than this since the capture frame (otherwise the plan along the OLD
    # heading makes the dog swing back to the stale orientation).
    reanchor_yaw_rad: float = 0.25

    # ---- Safety -------------------------------------------------------------
    stop_gap_m: float = 0.16
    brake_gap_m: float = 0.40
    depth_max_m: float = 0.90
    # Upper bound for a pixel to count as valid aligned depth.  Raised from
    # 5.0 m: black/glossy far targets (large TV on a stand at 4-6 m) return
    # sparse depth beyond 5 m and were rejected as untrusted_paired_depth.
    depth_valid_max_m: float = 8.0
    depth_valid_min_ratio: float = 0.05
    # Target depth patch quality gates (engine._sample_target_depth): a patch
    # with too few valid pixels, or one straddling a depth edge (target vs
    # floor), yields no sample instead of a wrong number.  The spread limit
    # grows with range because far-range depth noise is range-proportional.
    depth_patch_min_ratio: float = 0.5
    depth_patch_max_spread_m: float = 0.35
    depth_patch_spread_frac: float = 0.08
    depth_lidar_fusion: bool = True     # fuse RGB + lidar validity with depth
    lidar_fusion_min_points: int = 40
    depth_cone_deg: float = 32.0
    # Depth gate checks a narrow corridor along the direction of the MODEL's
    # active waypoint (not the whole +-32 deg cone): the gate must not be
    # blocked by obstacles that are merely beside the planned path.
    depth_path_half_deg: float = 16.0

    # ---- Lidar (MID360 /livox/lidar) + scene evidence for the exit stage ----
    # The lidar is used ONLY as scene/corridor evidence (radar real-time
    # perception).  Steering direction still comes from the model waypoints.
    lidar_topic: str = "/livox/lidar"
    lidar_enabled: bool = True
    lidar_yaw_offset_deg: float = 0.0   # livox frame forward axis offset vs body (+left)
    lidar_z_min_m: float = 0.06         # above the floor returns (floor sits ~ -0.08..0.05)
    lidar_z_max_m: float = 2.2
    lidar_min_range_m: float = 0.6      # below this are self-body returns
    lidar_max_range_m: float = 12.0
    lidar_sector_deg: float = 25.0      # front sector half-width (deg)
    lidar_side_lo_deg: float = 65.0     # side wall sector: [65,115] each side
    lidar_side_hi_deg: float = 115.0
    lidar_stale_s: float = 1.2
    # corridor signature (narrow hallway): forward free, side walls present and
    # not too far.  Measured at the office origin (radar probe): front p10 ~0.8 m
    # -> NOT corridor; after passing the doorway: front >= 2 m, side walls ~1 m.
    corridor_front_p10_m: float = 1.8
    corridor_front_p50_m: float = 2.6
    corridor_side_min_p10_m: float = 0.35
    corridor_side_max_p50_m: float = 3.2
    # depth fallback (used when lidar has no fresh cloud; also combined).
    # Near threshold is corridor_depth_front_m: forward columns whose clearance
    # is <= this count as "near returns".
    corridor_depth_front_m: float = 1.6
    depth_sector_deg: float = 20.0             # forward depth sector half-width
    depth_corridor_open_ratio: float = 0.55    # share of far/empty forward columns in a corridor
    depth_corridor_near_max: float = 0.25      # max share of near returns in a corridor
    # exit-stage scene completion: when the exit subtask has actually reached
    # the corridor (radar + depth + multi-frame debounce), it ends by itself
    # even if the model never sets done.  If the model sets done, the corridor
    # evidence must persist exit_scene_min_s before it is accepted.
    exit_scene_min_s: float = 0.8
    exit_scene_hold_s: float = 2.4
    exit_scene_min_m: float = 0.8
    # if no radar/depth metrics are available at all for this long, fall back to
    # the model's own done/word signal (plus displacement) so the run can proceed
    scene_fallback_s: float = 8.0

    # ---- Slow brain (subtask plan from desktop WorkBuddy + topology memory) --
    planner_plan_path: str = ""     # JSON {"instruction","subtasks"} from desktop; empty -> rule splitter
    topo_memory_path: str = ""      # JSON file; empty -> in-memory only
    sensor_stale_s: float = 0.60
    odom_stale_s: float = 0.50
    odom_match_max_gap_s: float = 0.30
    cmd_watchdog_s: float = 0.35

    # ---- Local door traversal skill (PASS_DOOR) -----------------------------
    # Off by default so the legacy corridor-based exit judge keeps working for
    # existing tests/tasks; config/deepseeknav.yaml enables it explicitly.
    door_enabled: bool = False
    door_approach_distance_m: float = 0.80
    door_approach_tolerance_m: float = 0.20
    door_min_clearance_m: float = 0.15
    door_body_clear_margin_m: float = 0.15
    door_completion_stable_sec: float = 0.50
    door_tracking_timeout_sec: float = 1.00
    door_max_tracking_uncertainty_m: float = 0.15
    door_min_detection_frames: int = 3
    door_search_timeout_s: float = 75.0
    door_selection_ttl_s: float = 8.0
    door_match_window_s: float = 4.0
    door_state_update_hz: float = 15.0
    door_enable_lidar_evidence: bool = True
    door_enable_odom_tracking: bool = True
    door_enable_debug_log: bool = True
    door_log_path: str = ""              # per-run door transition log (nav_node derives from log_dir)
    llm_log_path: str = ""               # per-run DeepSeek request/response log (jsonl)
    # tracking validity
    door_max_lost_sec: float = 6.0            # lost longer than this -> FAILED
    door_reconfirm_sec: float = 0.30          # valid odom needed after jump/stale
    door_clearing_coast_timeout_s: float = 3.0  # odom keeps the door fixed after verified crossing
    # Blind-zone coasting: once a committed crossing has the target door leaving
    # the front (+-90 deg) lidar FOV (posts beside/behind, or body at/over the
    # threshold line), losing the observation is GEOMETRICALLY EXPLAINED and the
    # locked door is kept fixed in odom while the crossing continues.
    # abnormal loss (door still in front and visible) still holds after
    # tracking_timeout_sec; blind coasting is bounded by progress + stall + an
    # absolute cap and keeps the odom-jump / uncertainty / lidar-valid checks.
    door_crossing_coast_timeout_s: float = 12.0  # max blind-coast time AFTER the observation expired
    door_coast_stall_timeout_s: float = 2.0       # no forward progress for this long while blind -> HOLD
    door_coast_progress_min_m: float = 0.02       # progress step that counts as "still crossing"
    door_fov_blind_deg: float = 78.0              # target bearing beyond this = outside front detector FOV
    door_fov_near_m: float = 0.12                 # within this signed distance of threshold: posts at FOV edge
    door_odom_jump_step_m: float = 0.50       # single odom step larger than this is a jump
    door_odom_max_speed_mps: float = 2.50     # physically impossible for the Go2
    door_odom_max_yaw_rate_rps: float = 4.0
    door_assoc_max_dist_m: float = 0.80       # target association distance constraint
    door_assoc_max_angle_deg: float = 25.0    # normal consistency constraint
    door_assoc_max_width_diff_m: float = 0.55 # width consistency constraint (box occlusion may shrink view)
    door_uncertainty_growth_mps: float = 0.03
    # lidar door (opening) detector
    door_lidar_bin_deg: float = 3.0
    door_lidar_max_range_m: float = 6.0
    door_lidar_filter_range_m: float = 9.0     # deeper rays through an opening are kept
    door_lidar_min_range_m: float = 0.45
    door_lidar_z_lo_m: float = 0.20
    door_lidar_z_hi_m: float = 1.90
    door_lidar_min_bin_points: int = 3
    door_lidar_min_post_points: int = 3
    door_lidar_min_post_height_m: float = 0.40  # posts need vertical structure, not just floor
    door_max_width_m: float = 1.80            # wider gaps are not doors (end of wall)
    door_min_width_m: float = 0.70            # narrower gaps are not passable doors
    door_detect_lock_range_m: float = 4.5
    door_detect_bearing_tol_deg: float = 10.0
    door_visual_reject_boxes: bool = True
    # depth channel
    door_depth_min_width_m: float = 0.70
    door_depth_max_range_m: float = 4.0
    door_depth_far_m: float = 2.20
    door_depth_wall_m: float = 3.00
    door_depth_bin_deg: float = 2.0
    door_depth_bin_cols: int = 6
    door_depth_min_bin_cols: int = 4
    # passage evidence (lidar time series, auxiliary)
    door_evidence_window_s: float = 4.0
    door_evidence_narrow_m: float = 1.10
    door_evidence_release_m: float = 1.80
    door_evidence_expand_delta_m: float = 0.50
    door_evidence_side_conflict_m: float = 0.25
    door_align_yaw_tol_deg: float = 40.0      # ALIGN -> CROSSING max heading off-normal (allows diagonal)
    # right/left turn sweep safety after PASS_DOOR
    door_turn_sweep_radius_m: float = 0.65
    door_turn_sweep_require_evidence: bool = True
    # body envelope used by the door skill (robot_length_m / width_m are the
    # project's Go2 config; these stay configurable and are marked TO VERIFY
    # on the real robot)
    door_robot_pad_m: float = 0.0

    # ---- Gate ---------------------------------------------------------------
    motion_enabled: bool = False     # dry-run by default; must be armed explicitly
    require_stand: bool = True
    episode_max_s: float = 180.0

    # ---- Topics -------------------------------------------------------------
    # ---- Architecture mode ----------------------------------------------------
    # "legacy": rule slow brain + DeepSeek API fast brain (original behaviour).
    # "explore": DeepSeek LLM slow brain (slow_brain_llm) + LightNav-0.5 local
    # fast brain (lightnav_adapter over the ws serving protocol); the door skill
    # is never activated in explore mode (isolated, code kept).
    nav_mode: str = "legacy"

    # ---- LightNav fast brain (ws serving protocol) ----------------------------
    lightnav_url: str = "ws://127.0.0.1:8051"   # 8050 belongs to the LightNav-0 stack
    lightnav_timeout_s: float = 20.0      # one inference round trip
    lightnav_ack_timeout_s: float = 3.0   # buffer-only frame ack
    lightnav_chunk_dt_s: float = 0.40     # wall time per model row when executing
    lightnav_feed_hz: float = 10.0        # buffer-only frame feed rate
    lightnav_target_found_frames: int = 3 # stable pointing replies = target found
    # ---- Target Memory Lock (identity and visual tracking are separate) -----
    # Once N reliable, non-clamped observations confirm the target, DeepSeekNav
    # keeps the semantic identity across single novis/point jumps.  Pixels are
    # never trusted as absolute current-frame coordinates: after lock, odom and
    # camera geometry predict where the last observation should appear.
    target_memory_enabled: bool = True
    target_temp_loss_sec: float = 12.0  # > one chunk cycle; zero-speed hold
    target_recovery_max_cycles: int = 12 # safety ceiling over local search budgets
    slow_event_rate_limit_per_min: int = 12  # hard cap for event-driven DeepSeek calls
    target_assoc_base_px: float = 40.0
    target_assoc_motion_gain: float = 0.75
    target_assoc_max_px: float = 180.0
    target_edge_margin_px: float = 12.0
    # ---- Spatial Target Memory: identity survives visual dropout -------------
    # A confirmed target is stored in the camera, robot and odom frames with a
    # 2D position covariance.  The controller may use it only while the fused
    # uncertainty remains below the configured envelope.
    target_identity_min_confidence: float = 0.75
    # A target clipped by the frame edge (partial view, e.g. half-visible TV)
    # may be reported with moderate confidence (measured 0.5 on a real frame);
    # accept those at this lower bound when the bbox touches an image edge.
    target_identity_min_confidence_partial: float = 0.40
    # DeepSeek performs independent semantic bbox detection from fresh RGB;
    # LightNav remains responsible for the local action chunk.
    target_semantic_detect_interval_s: float = 4.0
    target_semantic_assoc_max_m: float = 0.8
    target_semantic_assoc_frac: float = 0.35  # association gate also scales with range
    # Plausible target height above the floor (m) for a locked-target point
    # update: a tracking point that slips onto the floor/background samples a
    # far depth and projects below ground (z < 0).  Such re-locations are
    # rejected instead of overwriting the remembered position.
    target_position_min_height_m: float = -0.05
    target_position_max_height_m: float = 3.0
    target_memory_min_confidence: float = 0.55
    # Second look on the bbox crop for QR-stand detections: rejects a model
    # hallucination (e.g. traffic light labeled as QR stand) by asking qwen on
    # the enlarged crop whether a black/white QR pattern is actually visible.
    target_qr_crop_confirm: bool = True
    # 中心到目标的停止距离（部署值见 config/deepseeknav.yaml：0.65 m = 车头前缘 0.25 m，
    # 车长 0.8 m；相机装在车头最前，深度读数即车头到目标距离）。
    target_approach_stop_m: float = 0.25
    # Blind approach memory lifetime: a locked target stays usable long enough
    # to walk the final metres without fresh vision (was 60 s, which expired
    # mid-approach on high/black targets).
    target_memory_control_max_s: float = 180.0
    target_position_covariance_max_m2: float = 4.0
    # Allowed position uncertainty grows with remaining target distance:
    # limit = max(max_m2, (dist * scale)^2).  A far target may be remembered
    # more loosely; close to the target the base limit still applies.
    target_position_covariance_dist_scale: float = 0.6
    # Raised targets (TV/monitor on a stand, traffic light, head height >= this)
    # leave the top of the camera frame at a few metres.  They get a viewing
    # stop distance instead of being forced to 0.3-0.5 m under the object.
    target_high_height_m: float = 0.75
    target_high_stop_m: float = 0.25
    # Radius (m) within which a LOCKED target relaxes the forward depth gate
    # to a 5 cm floor.  Must be larger than where the generic 16 cm gate can
    # stop the robot (~0.7-1.0 m from a raised target whose stand/boxes sit
    # in the corridor); 0.6 m was too late (TV stuck at 1.03 m on 16:11).
    target_gate_relax_m: float = 1.2
    # 20261231: terminal straight-line approach (last ~1 m of a locked target).
    # Freeze the target anchor in odom, drive straight with very small steering
    # authority (no fast-brain chunk rotations / pivots), so a tiny yaw change
    # cannot sweep the near target or its stand out of the camera frame.
    target_terminal_approach_m: float = 1.0
    target_terminal_speed_mps: float = 0.16
    target_terminal_w_max: float = 0.06
    target_terminal_kp: float = 0.6
    target_terminal_deadband_rad: float = 0.035
    target_terminal_enter_bearing_rad: float = 0.40
    target_terminal_align_rad: float = 0.30
    # 20261231: keep TargetMemory XY from drifting on clipped/near-range frames
    target_xy_update_max_m: float = 0.25
    target_xy_edge_margin_frac: float = 0.12
    # 20261231: a "大电视" cannot be a 0.34 m wide desktop monitor; reject
    # unclipped TV detections whose bbox+depth implies width below this.
    target_tv_min_width_m: float = 0.60
    target_depth_std_m: float = 0.12
    target_pixel_std_px: float = 8.0
    target_odom_std_m: float = 0.25
    target_odom_yaw_std_rad: float = 0.08
    target_odom_covariance_m: float = 0.025
    target_odom_yaw_covariance_rad: float = 0.01
    target_position_growth_mps: float = 0.01
    target_confirmation_min_distance_m: float = 0.05
    target_confirmation_max_distance_m: float = 8.0
    target_accept_bottom_clamped: bool = True
    # Top-edge clamped pointing (high target leaving the upper frame) is
    # accepted as partial evidence for an ALREADY LOCKED identity, symmetric
    # with the bottom-edge rule for low objects.
    target_accept_top_clamped: bool = True
    # Optical-frame offset of the D435i relative to base_link (ROS convention).
    # 20261231: D435i 装在车头最前缘（用户确认）：部署配置里 camera_forward_offset_m=0.40
    # （=半车长），此时深度读数即车头前缘到目标的距离；这里默认 0.0 保持离线单测基线。
    camera_forward_offset_m: float = 0.0
    camera_left_offset_m: float = 0.0
    # ---- goal-search policy (search_policy.py, system-added) ------------------
    search_rot_deg: float = 20.0          # small-angle observation step
    search_rotate_w: float = 0.5          # Go2 deadband floors rotation at ~0.5
    search_move_m: float = 0.4            # per-step explore distance budget
    search_vmax: float = 0.25             # explore cap = adapter deadband floor
                                          # (deploy -p deadband_min_vx=0.25); below
                                          # this the adapter lifts commands anyway
    search_max_moves: int = 20            # bounded move budget (7 s chunk cadence)
    search_total_s: float = 240.0         # total search time budget
    search_action_timeout_s: float = 8.0  # MOVE/ROTATE actions must finish within
    # ROTATE_AND_OBSERVE: continuous feedback-driven sweep (intent from the
    # slow brain, NOT a fixed total angle): one chained segment at a time,
    # interrupted the moment the target re-appears, bounded by a safety
    # deadline.  Speed reuses search_rotate_w (deadband floor, do not raise).
    search_spin_step_deg: float = 30.0    # sweep segment length (chained)
    search_spin_timeout_s: float = 24.0   # sweep safety deadline -> replan
    local_search_budget_m: float = 0.5    # short search near last target
    search_reobserve_sec: float = 12.0    # hold window after target loss (> chunk cycle)
    lock_tol_px: float = 40.0             # identity lock tolerance (model frame px)
    arrive_radius_m: float = 0.30         # arrival distance (center metric); production yaml: 0.65 = 车头 0.25m
    arrive_stop_m: float = 0.25           # validated-distance hard stop radius (center metric)
    lightnav_chunk_ttl_s: float = 12.0    # explore staleness bound (not 30s)
    # ---- target approach / arrival evidence (explore mode) -------------------
    rgbd_pair_max_gap_s: float = 0.25     # max |rgb-depth| stamp gap for a trusted pair
    dist_sample_ttl_s: float = 25.0       # distance sample validity window (> 2 chunk cycles)
    dist_sample_max_gap_s: float = 15.0   # max gap between consecutive samples (> chunk cycle)
    dist_valid_spread_m: float = 0.2      # max spread across validated samples
    arrive_latch_confirm_s: float = 1.5   # arrival-distance evidence sustain window
    arrive_timeout_s: float = 30.0        # ARRIVE without distance evidence -> stop+replan
    # Execution-layer limit for model-issued in-place pivot chunks (measured
    # runs: 148-162 deg per chunk -> >2000 deg cumulative spin that sweeps
    # locked targets out of view). Pure-pivot chunks get their cumulative yaw
    # clamped to this cap; travel chunks and small corrections pass through.
    max_pivot_yaw_deg: float = 30.0
    # 20261231: fast-brain flip-flop guard.  When the target leaves the frame
    # (<novis>) consecutive pivot chunks alternate rotl/rotr; with the 30 deg
    # pivot clamp a left 30 then right 30 cancels out (observed wobble).  An
    # opposite pivot is only accepted after it is requested this many chunks
    # in a row; a single opposite chunk holds still instead of swinging back.
    pivot_reverse_confirm_chunks: int = 2

    # ---- LLM slow brain -------------------------------------------------------
    slowbrain_vision: bool = False        # attach newest frame to planner calls

    rgb_topic: str = "/camera/camera/color/image_raw"
    depth_topic: str = "/camera/camera/aligned_depth_to_color/image_raw"
    odom_topic: str = "/odom"
    cmd_topic: str = "/mpc/cmd_vel"
    instruction_topic: str = "/deepseeknav/instruction"
    status_topic: str = "/deepseeknav/status"

    # non-dataclass fields derived at load
    api_key: str = field(default="", repr=False, compare=False)

    def redacted(self) -> dict:
        d = {}
        for f in fields(self):
            if f.name == "api_key":
                continue
            d[f.name] = getattr(self, f.name)
        return d


# Flat YAML schema -> Settings field names (1:1, no nesting to keep parsing trivial).
_YAML_KEY_MAP = {f.name: f.name for f in fields(Settings) if f.name != "api_key"}


# Flat keys as passed to the Settings dataclass.
def _simple_yaml_flat(path: str) -> dict:
    """Minimal YAML reader (flat ``key: value`` + one nested section level).

    Supports the flat runtime config and a single nested section such as::

        door_traversal:
          enabled: true
          approach_distance_m: 0.8

    which yields dotted keys (``door_traversal.enabled``).  Nested sections
    are only a convenience over the Settings dataclass fields; PyYAML remains
    free to read the same file.
    """
    out: dict = {}
    section = ""
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip() or raw.strip().startswith("#"):
                continue
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip() or ":" not in line:
                continue
            indented = line[:1] in (" ", "\t")
            key, raw_val = line.strip().split(":", 1)
            key = key.strip()
            val = raw_val.strip()
            if not indented:
                if val == "" or val == "~":
                    # nested section header ("door_traversal:")
                    section = key
                    continue
                section = ""
                full_key = key
            else:
                if not section:
                    continue
                full_key = f"{section}.{key}"
            if val == "" or val == "~":
                continue
            if val in ("true", "false"):
                out[full_key] = (val == "true")
                continue
            try:
                if "." in val or "e" in val.lower():
                    out[full_key] = float(val)
                else:
                    out[full_key] = int(val)
                continue
            except ValueError:
                pass
            out[full_key] = val.strip("'\"")
    return out


# Nested YAML sections allowed in the runtime config -> Settings field prefix.
_YAML_SECTION_PREFIX = {"door_traversal": "door_"}


def _map_yaml_key(key: str) -> str | None:
    """Map a parsed YAML key to a Settings field name (or None if unknown)."""
    if key in _YAML_KEY_MAP:
        return key
    if "." in key:
        sec, name = key.split(".", 1)
        pref = _YAML_SECTION_PREFIX.get(sec)
        if pref:
            cand = pref + name
            if cand in _YAML_KEY_MAP:
                return cand
    return None


def load_settings(config_path: str | None = None, overrides: dict | None = None) -> Settings:
    """Load settings from env + flat YAML + explicit overrides.

    ``DEEPSEEK_API_KEY`` is mandatory for api_mode=local; loading
    settings without it is allowed so offline tools/tests can run.
    """
    values: dict = {}
    if config_path and os.path.isfile(config_path):
        raw = _simple_yaml_flat(config_path)
        for k, v in raw.items():
            mapped = _map_yaml_key(k)
            if mapped and v is not None:
                values[mapped] = v
    if overrides:
        for k, v in overrides.items():
            if k in _YAML_KEY_MAP and v is not None:
                values[k] = v

    mode_override = os.environ.get(ENV_API_MODE, "").strip().lower()
    if mode_override:
        values["api_mode"] = mode_override
    if values.get("api_mode") == "ollama":
        # Stale DEEPSEEK_* env vars must not redirect the local slow brain.
        values["base_url"] = os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE)
        values["model"] = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        values.setdefault("api_timeout_s", 60.0)
        values.setdefault("api_max_tokens", 1200)
        values["api_reasoning_effort"] = os.environ.get(
            "OLLAMA_REASONING_EFFORT", "none")
        values["api_disable_thinking"] = False
    else:
        env_map = {"base_url": ENV_BASE, "model": ENV_MODEL}
        for key, env_name in env_map.items():
            env_val = os.environ.get(env_name)
            if env_val:
                values[key] = env_val

    base = Settings()
    s = replace(base, **values) if values else base
    api_key = os.environ.get(ENV_KEY, "")
    if api_key != s.api_key:
        # dataclass is frozen; only api_key differs -> rebuild via replace
        s = replace(s, api_key=api_key)
    return s


def require_api_key(settings: Settings) -> str:
    key = (settings.api_key or "").strip()
    if not key:
        raise RuntimeError(
            f"{ENV_KEY} 未设置：请先在 NX 的 shell 环境中 export，禁止写入配置文件或源码"
        )
    return key
