"""
tools/roi_inspector.py

ROI 区域测量工具：
1. 加载截图，用鼠标框选 ROI 区域
2. 实时显示相对坐标 (bbox_rel) 和绝对像素坐标
3. 可叠加显示 scene_match.yaml 和 Detector 中已定义的 ROI 区域
4. 输出可直接粘贴到 scene_match.yaml 的配置片段

使用方法：
  python tools/roi_inspector.py <截图路径> [--config config/scene_match.yaml] [--detector] [--scene blessing_choice]

快捷键：
  鼠标左键拖拽  → 框选 ROI
  R             → 重置当前框选
  D             → 切换显示 Detector 内部 ROI
  C             → 切换显示 scene_match.yaml 配置 ROI
  S             → 保存当前框选到剪贴板/控制台
  Q / ESC       → 退出
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
    import numpy as np
except ImportError:
    print("需要 opencv-python 和 numpy，请运行: pip install opencv-python numpy")
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("需要 PyYAML，请运行: pip install PyYAML")
    sys.exit(1)


DETECTOR_ROIS = {
    "hand_area": [0.12, 0.77, 0.88, 0.98],
    "enemy_area": [0.50, 0.16, 0.92, 0.68],
    "player_hp_bar": [0.04, 0.88, 0.22, 0.95],
    "energy_area": [0.39, 0.86, 0.50, 0.98],
    "end_turn_button": [0.84, 0.70, 0.97, 0.87],
    "map_area": [0.10, 0.08, 0.90, 0.82],
    "map_legend": [0.84, 0.29, 0.99, 0.82],
    "reward_area": [0.18, 0.18, 0.82, 0.88],
    "blessing_option_panel": [0.20, 0.68, 0.84, 0.98],
    "reward_option_panel": [0.22, 0.50, 0.80, 0.90],
    "reward_text_bar": [0.31, 0.54, 0.72, 0.62],
    "card_reward_panel": [0.08, 0.22, 0.92, 0.78],
    "title_logo_area": [0.20, 0.20, 0.70, 0.58],
    "title_menu_column": [0.38, 0.64, 0.54, 0.96],
    "title_single_mode": [0.40, 0.67, 0.52, 0.75],
    "single_standard_card": [0.19, 0.18, 0.39, 0.86],
    "single_daily_card": [0.41, 0.18, 0.61, 0.86],
    "single_custom_card": [0.63, 0.18, 0.84, 0.86],
    "back_button": [0.00, 0.70, 0.10, 0.93],
    "continue_button": [0.08, 0.92, 0.28, 0.995],
    "right_arrow_button": [0.90, 0.68, 0.99, 0.92],
    "center_modal_button": [0.40, 0.78, 0.60, 0.92],
    "character_main_area": [0.00, 0.00, 0.88, 0.90],
    "character_info_panel": [0.08, 0.28, 0.46, 0.70],
    "character_portrait_strip": [0.27, 0.80, 0.68, 0.98],
    "character_ironclad_card": [0.31, 0.82, 0.38, 0.96],
    "character_second_card": [0.39, 0.82, 0.46, 0.96],
    "character_confirm_button": [0.88, 0.68, 0.995, 0.86],
    "merchant_shop_grid": [0.12, 0.16, 0.88, 0.86],
    "campfire_option_bar": [0.30, 0.10, 0.70, 0.34],
    "upgrade_grid": [0.10, 0.12, 0.90, 0.90],
}

SCENE_COLORS = {
    "title_main": (0, 255, 255),
    "mode_select": (255, 200, 0),
    "character_select": (0, 200, 255),
    "blessing_choice": (255, 100, 255),
    "map": (0, 255, 0),
    "battle": (0, 0, 255),
    "battle_result": (255, 165, 0),
    "card_reward": (255, 0, 255),
    "merchant": (200, 200, 0),
    "merchant_shop": (180, 180, 0),
    "campfire_choice": (255, 100, 100),
    "campfire_upgrade": (200, 100, 100),
    "campfire_rest_done": (180, 100, 100),
    "event_unknown": (128, 128, 128),
}

DETECTOR_COLOR = (200, 200, 200)
SELECTION_COLOR = (0, 255, 0)


def load_scene_match_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


class ROIInspector:
    def __init__(self, image_path: str, config_path: Optional[str] = None,
                 show_detector: bool = False, filter_scene: Optional[str] = None):
        self.image_path = Path(image_path)
        if not self.image_path.exists():
            print(f"截图文件不存在: {self.image_path}")
            sys.exit(1)

        self.original = cv2.imread(str(self.image_path))
        if self.original is None:
            print(f"无法读取图片: {self.image_path}")
            sys.exit(1)

        self.h, self.w = self.original.shape[:2]
        print(f"图片尺寸: {self.w} x {self.h}")

        self.config_data = load_scene_match_config(config_path) if config_path else {}
        self.show_detector = show_detector
        self.filter_scene = filter_scene

        self.drawing = False
        self.start_pt: Optional[Tuple[int, int]] = None
        self.end_pt: Optional[Tuple[int, int]] = None
        self.current_roi: Optional[List[float]] = None
        self.selections: List[Dict[str, Any]] = []
        self.show_config_rois = True
        self.show_detector_rois = show_detector
        self.display = self.original.copy()

        self._window_name = "ROI Inspector"
        cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self._window_name, min(1280, self.w), min(720, self.h))
        cv2.setMouseCallback(self._window_name, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (x, y)
            self.end_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_pt = (x, y)
            self._redraw()
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_pt = (x, y)
            if self.start_pt and self.end_pt:
                x1 = min(self.start_pt[0], self.end_pt[0])
                y1 = min(self.start_pt[1], self.end_pt[1])
                x2 = max(self.start_pt[0], self.end_pt[0])
                y2 = max(self.start_pt[1], self.end_pt[1])
                if x2 - x1 > 2 and y2 - y1 > 2:
                    self.current_roi = [
                        round(x1 / self.w, 4),
                        round(y1 / self.h, 4),
                        round(x2 / self.w, 4),
                        round(y2 / self.h, 4),
                    ]
                    print(f"\n=== 框选 ROI ===")
                    print(f"  绝对像素: [{x1}, {y1}, {x2}, {y2}]")
                    print(f"  相对坐标: {self.current_roi}")
                    print(f"  YAML 片段:")
                    print(f'    - name: "my_roi"')
                    print(f'      bbox_rel: {self.current_roi}')
                    print(f'      weight: 1.0')
            self._redraw()

    def _redraw(self):
        self.display = self.original.copy()

        if self.show_config_rois and self.config_data:
            self._draw_config_rois()

        if self.show_detector_rois:
            self._draw_detector_rois()

        if self.drawing and self.start_pt and self.end_pt:
            cv2.rectangle(self.display, self.start_pt, self.end_pt, SELECTION_COLOR, 2)
            x1 = min(self.start_pt[0], self.end_pt[0])
            y1 = min(self.start_pt[1], self.end_pt[1])
            x2 = max(self.start_pt[0], self.end_pt[0])
            y2 = max(self.start_pt[1], self.end_pt[1])
            rel = [
                round(x1 / self.w, 4),
                round(y1 / self.h, 4),
                round(x2 / self.w, 4),
                round(y2 / self.h, 4),
            ]
            label = f"rel={rel}"
            cv2.putText(self.display, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, SELECTION_COLOR, 1)

        if self.current_roi and not self.drawing:
            abs_x1 = int(self.current_roi[0] * self.w)
            abs_y1 = int(self.current_roi[1] * self.h)
            abs_x2 = int(self.current_roi[2] * self.w)
            abs_y2 = int(self.current_roi[3] * self.h)
            cv2.rectangle(self.display, (abs_x1, abs_y1), (abs_x2, abs_y2), SELECTION_COLOR, 2)
            label = f"rel={self.current_roi}"
            cv2.putText(self.display, label, (abs_x1, abs_y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, SELECTION_COLOR, 1)

        for sel in self.selections:
            abs_x1 = int(sel["roi"][0] * self.w)
            abs_y1 = int(sel["roi"][1] * self.h)
            abs_x2 = int(sel["roi"][2] * self.w)
            abs_y2 = int(sel["roi"][3] * self.h)
            cv2.rectangle(self.display, (abs_x1, abs_y1), (abs_x2, abs_y2), (0, 200, 255), 2)
            cv2.putText(self.display, sel["name"], (abs_x1, abs_y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

        cv2.imshow(self._window_name, self.display)

    def _draw_config_rois(self):
        scenes = self.config_data.get("scenes", {})
        for scene_name, scene_cfg in scenes.items():
            if self.filter_scene and scene_name != self.filter_scene:
                continue
            color = SCENE_COLORS.get(scene_name, (255, 255, 255))
            rois = scene_cfg.get("rois", [])
            for roi in rois:
                name = roi.get("name", "")
                bbox_rel = roi.get("bbox_rel", [])
                if len(bbox_rel) != 4:
                    continue
                x1 = int(bbox_rel[0] * self.w)
                y1 = int(bbox_rel[1] * self.h)
                x2 = int(bbox_rel[2] * self.w)
                y2 = int(bbox_rel[3] * self.h)
                cv2.rectangle(self.display, (x1, y1), (x2, y2), color, 2)
                label = f"{scene_name}/{name}"
                cv2.putText(self.display, label, (x1 + 4, y1 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def _draw_detector_rois(self):
        for name, bbox_rel in DETECTOR_ROIS.items():
            if self.filter_scene and not self._roi_matches_scene(name, self.filter_scene):
                continue
            x1 = int(bbox_rel[0] * self.w)
            y1 = int(bbox_rel[1] * self.h)
            x2 = int(bbox_rel[2] * self.w)
            y2 = int(bbox_rel[3] * self.h)
            cv2.rectangle(self.display, (x1, y1), (x2, y2), DETECTOR_COLOR, 1)
            cv2.putText(self.display, f"D:{name}", (x1 + 4, y1 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, DETECTOR_COLOR, 1)

    @staticmethod
    def _roi_matches_scene(roi_name: str, scene: str) -> bool:
        mapping = {
            "title_main": {"title_logo_area", "title_menu_column", "title_single_mode"},
            "mode_select": {"single_standard_card", "single_daily_card", "single_custom_card", "back_button"},
            "character_select": {"character_main_area", "character_info_panel", "character_portrait_strip",
                                 "character_ironclad_card", "character_second_card", "character_confirm_button", "back_button"},
            "blessing_choice": {"blessing_option_panel", "reward_option_panel", "reward_text_bar", "reward_area", "continue_button", "back_button"},
            "map": {"map_area", "map_legend", "back_button"},
            "battle": {"hand_area", "enemy_area", "player_hp_bar", "energy_area", "end_turn_button"},
            "battle_result": {"center_modal_button", "reward_area"},
            "card_reward": {"card_reward_panel", "center_modal_button", "right_arrow_button"},
            "merchant": {"center_modal_button", "right_arrow_button"},
            "merchant_shop": {"merchant_shop_grid", "right_arrow_button"},
            "campfire_choice": {"campfire_option_bar", "right_arrow_button"},
            "campfire_upgrade": {"upgrade_grid", "right_arrow_button"},
            "campfire_rest_done": {"right_arrow_button"},
            "event_unknown": {"right_arrow_button"},
        }
        return roi_name in mapping.get(scene, set())

    def run(self):
        self._redraw()
        print("\n===== ROI Inspector =====")
        print("鼠标左键拖拽: 框选 ROI")
        print("R: 重置当前框选")
        print("D: 切换显示 Detector 内部 ROI")
        print("C: 切换显示 scene_match.yaml 配置 ROI")
        print("S: 保存当前框选并命名")
        print("Q / ESC: 退出")
        print("=========================\n")

        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key == ord("r") or key == ord("R"):
                self.current_roi = None
                self.start_pt = None
                self.end_pt = None
                self._redraw()
                print("已重置当前框选")
            elif key == ord("d") or key == ord("D"):
                self.show_detector_rois = not self.show_detector_rois
                self._redraw()
                print(f"Detector ROI 显示: {'开' if self.show_detector_rois else '关'}")
            elif key == ord("c") or key == ord("C"):
                self.show_config_rois = not self.show_config_rois
                self._redraw()
                print(f"Config ROI 显示: {'开' if self.show_config_rois else '关'}")
            elif key == ord("s") or key == ord("S"):
                if self.current_roi:
                    name = input("请输入 ROI 名称 (直接回车为 roi_N): ").strip()
                    if not name:
                        name = f"roi_{len(self.selections) + 1}"
                    self.selections.append({"name": name, "roi": self.current_roi})
                    self._redraw()
                    print(f"已保存: {name} -> {self.current_roi}")
                else:
                    print("当前没有框选区域，请先拖拽框选")

        cv2.destroyAllWindows()

        if self.selections:
            print("\n===== 所有已保存的 ROI =====")
            yaml_lines = ["rois:"]
            for sel in self.selections:
                print(f"  {sel['name']}: {sel['roi']}")
                yaml_lines.append(f'  - name: "{sel["name"]}"')
                yaml_lines.append(f'    bbox_rel: {sel["roi"]}')
                yaml_lines.append(f'    weight: 1.0')
            print("\n可粘贴到 scene_match.yaml 的片段:")
            print("\n".join(yaml_lines))


def main():
    parser = argparse.ArgumentParser(description="ROI 区域测量工具")
    parser.add_argument("image", type=str, help="截图文件路径")
    parser.add_argument("--config", type=str, default="config/scene_match.yaml",
                        help="scene_match.yaml 配置文件路径 (默认: config/scene_match.yaml)")
    parser.add_argument("--detector", action="store_true",
                        help="启动时即显示 Detector 内部 ROI")
    parser.add_argument("--scene", type=str, default=None,
                        help="只显示指定场景的 ROI (如 blessing_choice)")
    args = parser.parse_args()

    inspector = ROIInspector(
        image_path=args.image,
        config_path=args.config,
        show_detector=args.detector,
        filter_scene=args.scene,
    )
    inspector.run()


if __name__ == "__main__":
    main()
