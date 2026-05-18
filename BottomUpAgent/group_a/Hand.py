from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Hand:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.runtime = config.get("runtime", {})
        self.environment = config.get("environment", {})
        self.runtime_context = config.get("_runtime_context", {})
        self.project_root = Path(config.get("_project_root", Path.cwd())).resolve()
        self.window_name = str(self.environment.get("window_name", "") or "").strip()
        self.bring_window_to_front = bool(self.environment.get("bring_window_to_front", False))
        self.resolution = self._normalize_resolution(self.environment.get("resolution", [1920, 1200]))
        self.windows_display_scale_percent = self._normalize_scale_percent(
            self.environment.get("windows_display_scale_percent", 125)
        )
        self._dpi_awareness_enabled = False

        self.dry_run = bool(self.runtime.get("dry_run", True))
        self.action_delay = float(self.runtime.get("action_delay", 0.2))
        self.move_duration = float(self.runtime.get("move_duration", 0.08))
        self.click_interval = float(self.runtime.get("click_interval", 0.05))
        self.post_action_wait = float(self.runtime.get("post_action_wait", 0.35))
        self.scene_post_wait = self.runtime.get("scene_post_wait", {})

        self.paths = self._init_paths()
        self._enable_windows_dpi_awareness()
        self._pyautogui = self._load_pyautogui()

        logging.info("Hand 初始化完成，dry_run=%s", self.dry_run)

    def _init_paths(self) -> Dict[str, Path]:
        raw_paths = self.runtime_context.get("paths", self.config.get("paths", {}))
        result: Dict[str, Path] = {}
        defaults = {
            "action_logs": "logs/action_logs",
            "feedback": "data/feedback",
            "screenshots_current": "screenshots/current",
            "screenshots_history": "screenshots/history",
        }

        for key, default_value in defaults.items():
            value = raw_paths.get(key, default_value)
            path = Path(value)
            if not path.is_absolute():
                path = self.project_root / path
            path.mkdir(parents=True, exist_ok=True)
            result[key] = path.resolve()

        return result

    def _enable_windows_dpi_awareness(self) -> None:
        if platform.system().lower() != "windows":
            return
        try:
            import ctypes

            user32 = ctypes.windll.user32
            shcore = getattr(ctypes.windll, "shcore", None)
            if shcore is not None:
                try:
                    shcore.SetProcessDpiAwareness(2)
                    self._dpi_awareness_enabled = True
                    logging.info("Hand 已启用 Windows Per-Monitor DPI Awareness。")
                    return
                except Exception:
                    pass
            try:
                user32.SetProcessDPIAware()
                self._dpi_awareness_enabled = True
                logging.info("Hand 已启用 Windows DPI Awareness。")
            except Exception as exc:
                logging.warning("Hand 启用 Windows DPI Awareness 失败: %s", exc)
        except Exception as exc:
            logging.warning("Hand 初始化 Windows DPI 适配失败: %s", exc)

    def _load_pyautogui(self):
        if self.dry_run:
            return None
        try:
            import pyautogui  # type: ignore
            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = self.action_delay
            try:
                screen_size = pyautogui.size()
                logging.info("pyautogui 屏幕尺寸=%sx%s", screen_size.width, screen_size.height)
            except Exception:
                pass
            return pyautogui
        except Exception as exc:
            logging.warning("pyautogui 加载失败，自动切回 dry-run: %s", exc)
            self.dry_run = True
            return None

    def execute(
        self,
        action_data: Dict[str, Any],
        state_data: Dict[str, Any],
        step_id: int,
        eye: Optional[Any] = None,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        before_scene = state_data.get("scene_type", "unknown")
        execution_plan = action_data.get("execution_plan", []) or []

        # 根据当前场景选择等待时间
        current_wait = self.post_action_wait
        if before_scene in self.scene_post_wait:
            current_wait = float(self.scene_post_wait[before_scene])
            logging.info(f"当前场景 {before_scene}，使用场景特定等待时间: {current_wait}秒")

        click_positions: List[List[int]] = []
        execute_status = "success"
        error_message = ""
        state_after = None
        after_scene = before_scene

        try:
            for idx, item in enumerate(execution_plan):
                position = self._execute_one(item, state_data)
                if position is not None:
                    click_positions.append([position[0], position[1]])
                # 如果是最后一个操作，使用场景特定的等待时间
                wait_time = current_wait if idx == len(execution_plan) - 1 else self.post_action_wait
                time.sleep(wait_time)
        except Exception as exc:
            execute_status = "failed"
            error_message = str(exc)
            logging.exception("执行动作失败: %s", exc)

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        screenshot_after = self._save_execution_snapshot(step_id=step_id, action_data=action_data)

        if execute_status == "success" and eye is not None:
            try:
                state_after = eye.observe(step_id=step_id, phase="after_action")
                after_scene = state_after.get("scene_type", before_scene)
            except Exception as exc:
                logging.warning("Hand 执行后二次观察失败: %s", exc)

        feedback_data = {
            "action_type": action_data.get("action_type", "wait"),
            "execute_status": execute_status,
            "before_scene": before_scene,
            "after_scene": after_scene,
            "time_cost_ms": elapsed_ms,
            "click_position": click_positions[0] if click_positions else [],
            "click_positions": click_positions,
            "screen_diff": self._infer_screen_diff(action_data, execute_status, before_scene, after_scene),
            "error_message": error_message,
            "screenshot_after": screenshot_after,
            "timestamp": now_str(),
            "step_id": step_id,
        }
        if state_after is not None:
            feedback_data["state_after"] = state_after

        self._save_feedback_debug(step_id=step_id, feedback_data=feedback_data)
        return feedback_data

    def _execute_one(self, item: Dict[str, Any], state_data: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        op = item.get("op", "wait")

        if op == "wait":
            duration = float(item.get("duration", 0.3))
            time.sleep(duration)
            return None

        if op == "click_button":
            pos = self._resolve_button_position(item=item, state_data=state_data)
            return self._click(pos, state_data=state_data)

        if op == "click_card":
            pos = self._resolve_card_position(item=item, state_data=state_data)
            return self._click(pos, state_data=state_data)

        if op == "click_enemy":
            pos = self._resolve_enemy_position(item=item, state_data=state_data)
            return self._click(pos, state_data=state_data)

        if op == "click_map_node":
            pos = self._resolve_map_node_position(item=item, state_data=state_data)
            return self._click(pos, state_data=state_data)

        if op == "click_reward":
            pos = self._resolve_reward_position(item=item, state_data=state_data)
            return self._click(pos, state_data=state_data)

        raise ValueError(f"未知执行操作 op={op}")

    def _resolve_map_node_position(self, item: Dict[str, Any], state_data: Dict[str, Any]) -> Tuple[int, int]:
        if item.get("node_bbox"):
            return self._center_of_bbox(item["node_bbox"], default=self._scaled_point(960, 540))

        options = state_data.get("detected_regions", {}).get("map_options", []) or state_data.get("map_options", [])
        target_name = item.get("node_name")
        target_id = item.get("node_id")
        target_index = item.get("node_index")

        if isinstance(target_index, int) and 0 <= target_index < len(options):
            bbox = options[target_index].get("bbox")
            if bbox:
                return self._center_of_bbox(bbox, default=self._scaled_point(960, 540))

        for node in options:
            if target_id and node.get("id") == target_id and node.get("bbox"):
                return self._center_of_bbox(node["bbox"], default=self._scaled_point(960, 540))
            if target_name and node.get("name") == target_name and node.get("bbox"):
                return self._center_of_bbox(node["bbox"], default=self._scaled_point(960, 540))

        if options and options[0].get("bbox"):
            return self._center_of_bbox(options[0]["bbox"], default=self._scaled_point(960, 540))
        return self._scaled_point(960, 540)

    def _resolve_reward_position(self, item: Dict[str, Any], state_data: Dict[str, Any]) -> Tuple[int, int]:
        if item.get("reward_bbox"):
            return self._center_of_bbox(item["reward_bbox"], default=self._scaled_point(960, 540))

        options = state_data.get("detected_regions", {}).get("reward_options", []) or state_data.get("reward_options", [])
        target_name = item.get("reward_name")
        target_id = item.get("reward_id")
        target_index = item.get("reward_index")

        if isinstance(target_index, int) and 0 <= target_index < len(options):
            bbox = options[target_index].get("bbox")
            if bbox:
                return self._center_of_bbox(bbox, default=self._scaled_point(960, 540))

        for reward in options:
            if target_id and reward.get("id") == target_id and reward.get("bbox"):
                return self._center_of_bbox(reward["bbox"], default=self._scaled_point(960, 540))
            if target_name and reward.get("name") == target_name and reward.get("bbox"):
                return self._center_of_bbox(reward["bbox"], default=self._scaled_point(960, 540))

        if options and options[0].get("bbox"):
            return self._center_of_bbox(options[0]["bbox"], default=self._scaled_point(960, 540))
        return self._scaled_point(960, 540)

    def _resolve_card_position(self, item: Dict[str, Any], state_data: Dict[str, Any]) -> Tuple[int, int]:
        cards = state_data.get("detected_regions", {}).get("detected_cards", []) or state_data.get("hand_cards", [])
        card_name = item.get("card_name")
        card_id = item.get("card_id")
        card_index = item.get("card_index")

        if item.get("card_bbox"):
            return self._center_of_bbox(item["card_bbox"], default=self._scaled_point(320, 650))

        if isinstance(card_index, int) and 0 <= card_index < len(cards):
            bbox = cards[card_index].get("bbox")
            if bbox:
                return self._center_of_bbox(bbox, default=self._scaled_point(320, 650))

        for card in cards:
            if card_id and card.get("id") == card_id and card.get("bbox"):
                return self._center_of_bbox(card["bbox"], default=self._scaled_point(320, 650))
            if card_name and card.get("name") == card_name and card.get("bbox"):
                return self._center_of_bbox(card["bbox"], default=self._scaled_point(320, 650))

        if cards and cards[0].get("bbox"):
            return self._center_of_bbox(cards[0]["bbox"], default=self._scaled_point(320, 650))
        return self._scaled_point(320, 650)

    def _resolve_enemy_position(self, item: Dict[str, Any], state_data: Dict[str, Any]) -> Tuple[int, int]:
        enemies = state_data.get("detected_regions", {}).get("detected_enemies", []) or state_data.get("enemies", [])
        enemy_name = item.get("enemy_name")
        enemy_id = item.get("enemy_id")
        enemy_index = item.get("enemy_index")

        if item.get("enemy_bbox"):
            return self._center_of_bbox(item["enemy_bbox"], default=self._scaled_point(890, 325))

        if isinstance(enemy_index, int) and 0 <= enemy_index < len(enemies):
            bbox = enemies[enemy_index].get("bbox")
            if bbox:
                return self._center_of_bbox(bbox, default=self._scaled_point(890, 325))

        for enemy in enemies:
            if enemy_id and enemy.get("id") == enemy_id and enemy.get("bbox"):
                return self._center_of_bbox(enemy["bbox"], default=self._scaled_point(890, 325))
            if enemy_name and enemy.get("name") == enemy_name and enemy.get("bbox"):
                return self._center_of_bbox(enemy["bbox"], default=self._scaled_point(890, 325))

        enemy_area = state_data.get("detected_regions", {}).get("enemy_area", [])
        return self._center_of_bbox(enemy_area, default=self._scaled_point(890, 325))

    def _resolve_button_position(self, item: Dict[str, Any], state_data: Dict[str, Any]) -> Tuple[int, int]:
        button_name = item.get("button_name", "")
        detected_regions = state_data.get("detected_regions", {}) or {}
        anchor = self._button_click_anchor(button_name)

        for btn in detected_regions.get("detected_buttons", []):
            if btn.get("name") == button_name and btn.get("bbox"):
                return self._point_in_bbox(btn["bbox"], default=self._scaled_point(960, 540), anchor=anchor)

        key_map = {
            "single_mode": "single_mode_bbox",
            "standard_mode": "standard_mode_bbox",
            "confirm_character": "confirm_button_bbox",
            "continue": "continue_bbox",
            "back": "back_button_bbox",
            "end_turn": "end_turn_button",
            "ironclad": "character_ironclad_card",
        }
        key = key_map.get(button_name)
        if key and detected_regions.get(key):
            return self._point_in_bbox(detected_regions[key], default=self._scaled_point(960, 540), anchor=anchor)

        if item.get("button_bbox"):
            return self._point_in_bbox(item["button_bbox"], default=self._scaled_point(960, 540), anchor=anchor)

        defaults = {
            "single_mode": (940, 860),
            "standard_mode": (530, 560),
            "confirm_character": (1820, 840),
            "continue": (310, 1060),
            "back": (80, 900),
            "end_turn": (1160, 570),
            "ironclad": (640, 900),
        }
        return self._scaled_point(*defaults.get(button_name, (960, 540)))

    def _button_click_anchor(self, button_name: str) -> Tuple[float, float]:
        default_anchors = {
            # 标题页“单人模式”的可点击热区更偏左上，直接取 bbox 中心会偏到文字的右下方。
            "single_mode": (0.40, 0.36),
            # 角色确认按钮（右侧勾）底部阴影区域较大，锚点上移可降低点空概率。
            "confirm_character": (0.52, 0.34),
        }
        overrides = self.runtime.get("button_click_anchors", {}) or {}
        raw_anchor = overrides.get(button_name, default_anchors.get(button_name))
        if isinstance(raw_anchor, (list, tuple)) and len(raw_anchor) == 2:
            try:
                x_ratio = min(1.0, max(0.0, float(raw_anchor[0])))
                y_ratio = min(1.0, max(0.0, float(raw_anchor[1])))
                return x_ratio, y_ratio
            except Exception:
                pass
        return 0.5, 0.5

    def _point_in_bbox(
        self,
        bbox: List[int],
        default: Tuple[int, int],
        anchor: Tuple[float, float] = (0.5, 0.5),
    ) -> Tuple[int, int]:
        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            x_ratio, y_ratio = anchor
            return int(x1 + width * x_ratio), int(y1 + height * y_ratio)
        return default

    def _center_of_bbox(self, bbox: List[int], default: Tuple[int, int]) -> Tuple[int, int]:
        return self._point_in_bbox(bbox, default=default)

    def _click(self, pos: Tuple[int, int], state_data: Optional[Dict[str, Any]] = None) -> Tuple[int, int]:
        self._activate_target_window()
        x, y = self._remap_point_to_current_window(pos=pos, state_data=state_data)
        if self.dry_run or self._pyautogui is None:
            logging.info("[DRY-RUN] click at (%s, %s)", x, y)
            time.sleep(self.action_delay)
            return x, y

        logging.info("执行点击坐标=(%s, %s)", x, y)
        self._pyautogui.moveTo(x, y, duration=self.move_duration)
        self._pyautogui.click(x=x, y=y, interval=self.click_interval)
        return x, y

    def _remap_point_to_current_window(
            self,
            pos: Tuple[int, int],
            state_data: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, int]:
        observed_bbox = self._normalize_bbox((state_data or {}).get("window_bbox"))
        if observed_bbox is None:
            observed_bbox = self._normalize_bbox(((state_data or {}).get("detected_regions") or {}).get("window_bbox"))
        current_bbox = self._get_window_bbox() if self.window_name else None
        if observed_bbox is None or current_bbox is None:
            return self._apply_display_scale_for_absolute_point(pos)

        ox1, oy1, ox2, oy2 = observed_bbox
        cx1, cy1, cx2, cy2 = current_bbox
        observed_width = max(1, ox2 - ox1)
        observed_height = max(1, oy2 - oy1)
        current_width = max(1, cx2 - cx1)
        current_height = max(1, cy2 - cy1)
        px, py = pos
        ratio_x = min(1.0, max(0.0, (px - ox1) / observed_width))
        ratio_y = min(1.0, max(0.0, (py - oy1) / observed_height))
        mapped_x = int(round(cx1 + current_width * ratio_x))
        mapped_y = int(round(cy1 + current_height * ratio_y))
        logging.info(
            "点击坐标窗口映射: observed_bbox=%s raw=(%s,%s) current_bbox=%s mapped=(%s,%s)",
            observed_bbox,
            px,
            py,
            current_bbox,
            mapped_x,
            mapped_y,
        )
        return mapped_x, mapped_y

    def _scaled_point(self, x: int, y: int, *, base_width: int = 1920, base_height: int = 1200) -> Tuple[int, int]:
        target_width, target_height = self.resolution
        sx = target_width / max(1, base_width)
        sy = target_height / max(1, base_height)
        return int(round(x * sx)), int(round(y * sy))

    def _normalize_resolution(self, value: Any) -> Tuple[int, int]:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                width, height = int(value[0]), int(value[1])
                if width > 0 and height > 0:
                    return width, height
            except Exception:
                pass
        return 1920, 1200

    def _normalize_scale_percent(self, value: Any) -> int:
        try:
            percent = int(value)
            if percent >= 100:
                return percent
        except Exception:
            pass
        return 125

    def _apply_display_scale_for_absolute_point(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        if platform.system().lower() != "windows":
            return pos
        if self._dpi_awareness_enabled:
            return pos
        scale_factor = float(self.windows_display_scale_percent) / 100.0
        if abs(scale_factor - 1.0) < 1e-6:
            return pos
        return int(round(pos[0] * scale_factor)), int(round(pos[1] * scale_factor))

    def _get_window_bbox(self) -> Optional[List[int]]:
        if platform.system().lower() != "windows" or not self.window_name:
            return None
        try:
            import ctypes
            import ctypes.wintypes
            import pygetwindow as gw  # type: ignore

            user32 = ctypes.windll.user32
            target_name = " ".join(str(self.window_name).split()).strip().lower()
            all_windows = gw.getAllWindows()
            candidates = []
            for win in all_windows:
                title = (getattr(win, "title", "") or "").strip()
                norm_title = " ".join(title.split()).strip().lower()
                if not norm_title:
                    continue
                if getattr(win, "isMinimized", False):
                    continue
                if target_name in norm_title or norm_title in target_name:
                    candidates.append(win)
            if not candidates:
                return None

            target = max(candidates, key=lambda w: int(getattr(w, "width", 0)) * int(getattr(w, "height", 0)))
            hwnd = int(getattr(target, "_hWnd", 0))
            if hwnd <= 0:
                return None
            rect = ctypes.wintypes.RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return None
            pt1 = ctypes.wintypes.POINT(rect.left, rect.top)
            pt2 = ctypes.wintypes.POINT(rect.right, rect.bottom)
            user32.ClientToScreen(hwnd, ctypes.byref(pt1))
            user32.ClientToScreen(hwnd, ctypes.byref(pt2))
            left = int(pt1.x)
            top = int(pt1.y)
            right = max(left + 1, int(pt2.x))
            bottom = max(top + 1, int(pt2.y))
            return [left, top, right, bottom]
        except Exception as exc:
            logging.warning("Hand 获取当前窗口客户区失败，将直接使用原始坐标: %s", exc)
            return None

    def _native_click(self, x: int, y: int) -> bool:
        if platform.system().lower() != "windows":
            return False
        try:
            import ctypes

            user32 = ctypes.windll.user32
            user32.SetCursorPos(int(x), int(y))
            time.sleep(self.move_duration)
            user32.mouse_event(0x0002, 0, 0, 0, 0)
            user32.mouse_event(0x0004, 0, 0, 0, 0)
            time.sleep(self.click_interval)
            return True
        except Exception as exc:
            logging.warning("Hand 原生点击失败，回退 pyautogui: %s", exc)
            return False

    def _normalize_bbox(self, bbox: Any) -> Optional[List[int]]:
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                if x2 > x1 and y2 > y1:
                    return [x1, y1, x2, y2]
            except Exception:
                return None
        return None

    def _activate_target_window(self) -> None:
        if not self.window_name or not self.bring_window_to_front:
            return
        try:
            import pygetwindow as gw  # type: ignore

            target_name = " ".join(self.window_name.split()).strip().lower()
            candidates = []
            for win in gw.getAllWindows():
                title = (getattr(win, "title", "") or "").strip()
                norm_title = " ".join(title.split()).strip().lower()
                if not norm_title:
                    continue
                if target_name in norm_title or norm_title in target_name:
                    candidates.append(win)
            if not candidates:
                return
            target = max(candidates, key=lambda w: int(getattr(w, "width", 0)) * int(getattr(w, "height", 0)))
            target.activate()
            time.sleep(0.15)
        except Exception as exc:
            logging.warning("点击前激活目标窗口失败，将继续直接点击: %s", exc)

    def _infer_screen_diff(self, action_data: Dict[str, Any], execute_status: str, before_scene: str, after_scene: str) -> str:
        if execute_status != "success":
            return "execution_failed"
        if before_scene != after_scene:
            return f"scene_changed:{before_scene}->{after_scene}"

        action_type = action_data.get("action_type", "wait")
        mapping = {
            "enter_single_mode": "title_menu_advanced",
            "choose_standard_mode": "mode_selected",
            "select_ironclad": "character_selected",
            "confirm_character": "character_confirmed",
            "continue_act": "continued_to_next_page",
            "play_card": "possible_battle_state_changed",
            "click_card": "card_selected_or_used",
            "click_enemy": "enemy_target_selected",
            "end_turn": "turn_advanced",
            "choose_map_node": "map_route_changed",
            "choose_reward": "reward_selection_changed",
            "wait": "no_obvious_change",
            "finish": "task_finished",
        }
        return mapping.get(action_type, "unknown_change")

    def _save_execution_snapshot(self, step_id: int, action_data: Dict[str, Any]) -> str:
        try:
            from PIL import ImageGrab  # type: ignore

            file_path = self.paths["screenshots_history"] / f"after_action_{step_id:03d}.png"
            current_file = self.paths["screenshots_current"] / "latest_after_action.png"
            image = ImageGrab.grab()
            image.save(file_path)
            image.save(current_file)
            return str(file_path)
        except Exception:
            file_path = self.paths["screenshots_history"] / f"after_action_{step_id:03d}.txt"
            content = (
                f"execution snapshot\n"
                f"step_id={step_id}\n"
                f"action_type={action_data.get('action_type', 'unknown')}\n"
                f"time={now_str()}\n"
                f"dry_run={self.dry_run}\n"
            )
            file_path.write_text(content, encoding="utf-8")
            current_file = self.paths["screenshots_current"] / "latest_after_action.txt"
            current_file.write_text(content, encoding="utf-8")
            return str(file_path)

    def _save_feedback_debug(self, step_id: int, feedback_data: Dict[str, Any]) -> None:
        try:
            action_log_file = self.paths["action_logs"] / f"hand_step_{step_id:03d}.json"
            with action_log_file.open("w", encoding="utf-8") as f:
                json.dump(feedback_data, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logging.warning("保存 Hand 调试日志失败: %s", exc)