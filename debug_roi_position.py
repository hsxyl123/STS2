
import sys
sys.path.insert(0, '.')
from PIL import Image, ImageDraw, ImageFont
import json

# 加载第5步前的截图
img_path = "screenshots/history/step_005_before.png"
image = Image.open(img_path).convert("RGB")

# 加载 window_bbox
with open("data/states/step_005_before.json", "r", encoding="utf-8") as f:
    state = json.load(f)
    window_bbox = state["detected_regions"]["window_bbox"]

win_x1, win_y1, win_x2, win_y2 = window_bbox
win_w = win_x2 - win_x1
win_h = win_y2 - win_y1

print(f"window_bbox: {window_bbox}")
print(f"window size: {win_w} x {win_h}")

# 计算绝对坐标的函数
def get_abs_roi(rel_roi):
    rx1, ry1, rx2, ry2 = rel_roi
    ax1 = win_x1 + int(win_w * rx1)
    ay1 = win_y1 + int(win_h * ry1)
    ax2 = win_x1 + int(win_w * rx2)
    ay2 = win_y1 + int(win_h * ry2)
    return [ax1, ay1, ax2, ay2]

# 当前代码中的 ROI
current_rel_blessing_option_panel = [0.20, 0.68, 0.84, 0.98]
current_rel_continue_button = [0.08, 0.92, 0.28, 0.995]

# 您提供的新 ROI
user_rel_blessing_option_panel = [0.20, 0.68, 0.84, 0.98]  # 保持不变
user_rel_continue_button = [0.2437, 0.8806, 0.7633, 0.9639]

# 计算绝对坐标
current_abs_blessing_option_panel = get_abs_roi(current_rel_blessing_option_panel)
current_abs_continue_button = get_abs_roi(current_rel_continue_button)
user_abs_continue_button = get_abs_roi(user_rel_continue_button)

print(f"\n当前代码中的 ROI:")
print(f"  blessing_option_panel: {current_rel_blessing_option_panel} -> {current_abs_blessing_option_panel}")
print(f"  continue_button: {current_rel_continue_button} -> {current_abs_continue_button}")
print(f"\n您提供的新 ROI:")
print(f"  continue_button: {user_rel_continue_button} -> {user_abs_continue_button}")

# 在截图上画出这两个 ROI 进行对比
draw = ImageDraw.Draw(image)

# 当前代码的 ROI - 红色
draw.rectangle(
    [(current_abs_blessing_option_panel[0] - win_x1, current_abs_blessing_option_panel[1] - win_y1),
     (current_abs_blessing_option_panel[2] - win_x1, current_abs_blessing_option_panel[3] - win_y1)],
    outline="red", width=3
)
draw.rectangle(
    [(current_abs_continue_button[0] - win_x1, current_abs_continue_button[1] - win_y1),
     (current_abs_continue_button[2] - win_x1, current_abs_continue_button[3] - win_y1)],
    outline="red", width=3
)
draw.text((current_abs_continue_button[0] - win_x1, current_abs_continue_button[1] - win_y1 - 20), "Current", fill="red")

# 您提供的 ROI - 绿色
draw.rectangle(
    [(user_abs_continue_button[0] - win_x1, user_abs_continue_button[1] - win_y1),
     (user_abs_continue_button[2] - win_x1, user_abs_continue_button[3] - win_y1)],
    outline="green", width=3
)
draw.text((user_abs_continue_button[0] - win_x1, user_abs_continue_button[1] - win_y1 - 20), "User", fill="green")

# 保存对比图片
output_path = "screenshots/history/roi_comparison.png"
image.save(output_path)
print(f"\n对比图片已保存到: {output_path}")

# 导入 Detector 来计算这两个 ROI 的对比度和金色比例
from BottomUpAgent.group_a.Detector import Detector

detector = Detector({"scene_match": {"enabled": True, "config_file": "config/scene_match.yaml"}})

print(f"\n=== 检测结果对比 ===")
print(f"\n当前代码的 continue_button:")
current_contrast = detector._contrast(image, current_abs_continue_button)
current_gold = detector._gold_ratio(image, current_abs_continue_button)
print(f"  contrast: {current_contrast:.2f}, gold_ratio: {current_gold:.4f}")

print(f"\n您提供的 continue_button:")
user_contrast = detector._contrast(image, user_abs_continue_button)
user_gold = detector._gold_ratio(image, user_abs_continue_button)
print(f"  contrast: {user_contrast:.2f}, gold_ratio: {user_gold:.4f}")

print(f"\n当前代码的 blessing_option_panel 选项:")
options = detector._detect_blessing_options(current_abs_blessing_option_panel)
for i, option in enumerate(options):
    bbox = option.get("bbox")
    if bbox:
        contrast = detector._contrast(image, bbox)
        print(f"  option {i+1}: contrast {contrast:.2f}")

