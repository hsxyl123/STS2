
import sys, os
sys.path.insert(0, '.')
from PIL import Image
import json, numpy as np
from BottomUpAgent.group_a.Detector import Detector
from BottomUpAgent.group_a.Eye import Eye

with open("data/states/step_005_before.json", "r", encoding="utf-8") as f:
    state = json.load(f)
    window_bbox = state["detected_regions"]["window_bbox"]

config = {
    "scene_match": {
        "enabled": True,
        "config_file": "config/scene_match.yaml",
        "templates_root": "pic/scene_templates",
    },
    "environment": {
        "capture_bbox": window_bbox,
        "window_name": "Slay the Spire 2",
        "resolution": [1280, 720],
        "windows_display_scale_percent": 125,
    },
    "_project_root": ".",
}

detector = Detector(config)
detector.scene_flow_guard.flow_state["last_scene"] = "blessing_choice"
detector.scene_flow_guard.flow_state["phase"] = "bootstrap"

screenshots = [
    ("step_004_before.png", "祝福选择阶段"),
    ("step_005_before.png", "步骤5开始（应该有继续按钮）"),
]

for fname, desc in screenshots:
    path = f"screenshots/history/{fname}"
    if not os.path.exists(path):
        print(f"\n{fname}: 不存在，跳过")
        continue

    detected = detector.detect(path)

    # 模拟 Eye.observe 的 state_data 构建
    state_data = {
        "scene_type": detected.get("scene_hint", "unknown"),
        "continue_bbox": detected.get("continue_bbox"),
        "back_button_bbox": detected.get("back_button_bbox"),
        "available_buttons": list(detected.get("detected_buttons", [])),
        "reward_options": list(detected.get("reward_options", [])),
    }

    # 模拟 Brain._has_continue
    has_continue_bbox = bool(state_data.get("continue_bbox"))
    available = [str(x).lower() for x in state_data.get("available_buttons", []) or []]
    has_continue_btn = "continue" in available
    has_continue = has_continue_bbox or has_continue_btn

    print(f"\n{fname} ({desc}):")
    print(f"  continue_bbox: {state_data.get('continue_bbox')}")
    print(f"  has_continue (via bbox): {has_continue_bbox}")
    print(f"  available_buttons names: {[btn.get('name') for btn in state_data.get('available_buttons', [])]}")
    print(f"  has_continue (via buttons): {has_continue_btn}")
    print(f"  has_continue (final): {has_continue}")
    print(f"  reward_options: {len(state_data.get('reward_options', []))}")

    # 模拟 Brain._plan_blessing_choice
    options = []
    for bucket in [state_data.get("reward_options", [])]:
        if isinstance(bucket, list):
            options.extend([x for x in bucket if isinstance(x, dict)])

    if options:
        print(f"  Brain决策: choose_reward (有{len(options)}个选项)")
    elif has_continue:
        print(f"  Brain决策: continue_act (检测到继续按钮)")
    else:
        print(f"  Brain决策: wait (没有选项也没有继续按钮)")
