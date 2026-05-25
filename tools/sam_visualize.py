from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config" / "prod_deepseek_windows.yaml"
OUTPUT_DIR = PROJECT_ROOT / "data" / "sam_visual"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_bbox(draw, bbox, color, label, width=2):
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    text_bbox = font.getbbox(label) if hasattr(font, "getbbox") else (0, 0, len(label) * 8, 14)
    tw = text_bbox[2] - text_bbox[0]
    th = text_bbox[3] - text_bbox[1]
    draw.rectangle([x1, y1 - th - 4, x1 + tw + 4, y1], fill=(255, 255, 200))
    draw.text((x1 + 2, y1 - th - 2), label, fill=(0, 0, 0), font=font)


def main():
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    cfg = yaml.safe_load(open(CONFIG_FILE, encoding="utf-8"))
    cfg["_project_root"] = str(PROJECT_ROOT)

    from BottomUpAgent.group_a.Detector import Detector
    detector = Detector(cfg)

    test_images = sorted(PROJECT_ROOT.glob("screenshots/history/step_*_before.png"))
    if not test_images:
        print("未找到截图文件")
        return

    print(f"找到 {len(test_images)} 张截图，开始逐张分析...\n")

    for img_path in test_images:
        step_name = img_path.stem
        print(f"处理: {img_path.name}")

        result = detector.detect(screen_image=str(img_path))
        scene = result.get("scene_hint", "unknown")
        reward_options = result.get("reward_options", [])
        detected_buttons = result.get("detected_buttons", [])

        image = Image.open(str(img_path)).convert("RGB")
        w, h = image.size
        draw = ImageDraw.Draw(image)

        for btn in detected_buttons:
            bbox = btn.get("bbox", [])
            if len(bbox) == 4:
                draw_bbox(draw, bbox, (0, 255, 0), f"btn:{btn['name']}", width=3)

        for opt in reward_options:
            bbox = opt.get("bbox", [])
            source = opt.get("source", "roi")
            if len(bbox) == 4:
                color = (0, 200, 255) if source == "sam_box" else (255, 255, 0)
                tag = f"reward:{opt['name']}[{source}]"
                draw_bbox(draw, bbox, color, tag, width=3)

        if scene == "blessing_choice" and detector.sam_box_predictor is not None:
            img_arr = np.asarray(Image.open(str(img_path)).convert("RGB"), dtype=np.uint8)
            rois = result.get("detected_regions", {})
            continue_roi = rois.get("continue_button") if rois else None
            panel_roi = rois.get("blessing_option_panel") if rois else None
            if continue_roi:
                draw_bbox(draw, continue_roi, (0, 255, 255), "ROI:continue_button", width=1)
            if panel_roi:
                draw_bbox(draw, panel_roi, (0, 255, 255), "ROI:blessing_panel", width=1)

        out_path = OUTPUT_DIR / f"{step_name}_sam.png"
        image.save(str(out_path))
        print(f"  场景={scene}, 祝福选项={len(reward_options)}, 按钮={[b['name'] for b in detected_buttons]}")
        print(f"  保存到: {out_path}")

        if reward_options:
            print(f"\n  --- 祝福选项详情 ---")
            for opt in reward_options:
                bbox = opt.get("bbox", [])
                conf = opt.get("confidence", 0)
                source = opt.get("source", "roi")
                print(f"  {opt['name']}: bbox={bbox} conf={conf:.2f} source={source}")

        print()

    print(f"\n所有可视化结果已保存到: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
