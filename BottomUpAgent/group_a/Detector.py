from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

try:
    from BottomUpAgent.group_a.SceneMatcher import SceneMatcher
except Exception:  # pragma: no cover
    try:
        from SceneMatcher import SceneMatcher  # type: ignore
    except Exception:  # pragma: no cover
        SceneMatcher = None  # type: ignore

try:
    from BottomUpAgent.group_a.SceneFlowGuard import SceneFlowGuard
except Exception:  # pragma: no cover
    try:
        from SceneFlowGuard import SceneFlowGuard  # type: ignore
    except Exception:  # pragma: no cover
        SceneFlowGuard = None  # type: ignore


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Detector:
    CARD_TEMPLATES = [
        {"name": "Strike", "cost": 1, "type": "attack"},
        {"name": "Defend", "cost": 1, "type": "skill"},
        {"name": "Strike", "cost": 1, "type": "attack"},
        {"name": "Defend", "cost": 1, "type": "skill"},
        {"name": "Bash", "cost": 2, "type": "attack"},
    ]

    SUPPORTED_FORCE_SCENES = {
        "title_main",
        "mode_select",
        "character_select",
        "blessing_choice",
        "map",
        "battle",
        "battle_result",
        "card_reward",
        "merchant",
        "merchant_shop",
        "campfire_choice",
        "campfire_upgrade",
        "campfire_rest_done",
        "event_unknown",
        "unknown",
    }

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.environment = config.get("environment", {})
        self.runtime_context = config.setdefault("_runtime_context", {})
        self.project_root = Path(config.get("_project_root", Path.cwd())).resolve()

        self.debug_dir = self.project_root / "data" / "states"
        self.debug_dir.mkdir(parents=True, exist_ok=True)

        self.capture_bbox = self._normalize_bbox(self.environment.get("capture_bbox"))
        force_scene = self.environment.get("force_scene")
        self.force_scene = force_scene if force_scene in self.SUPPORTED_FORCE_SCENES else None
        self.runtime_capture_bbox: Optional[List[int]] = None

        self.scene_match_cfg = dict(config.get("scene_match", {}) or {})
        self.scene_match_enabled = bool(self.scene_match_cfg.get("enabled", True))
        self.scene_matcher = self._build_scene_matcher()
        self.scene_flow_guard = self._build_scene_flow_guard()
        self.continue_button_template = self._load_continue_button_template(
            "pic/button_templates/blessing_choice/continue_right/001.png"
        )

        self.detector_cfg = dict(config.get("detector", {}) or {})
        self.sam_enabled = bool(self.detector_cfg.get("sam_enabled", False))
        self.clip_enabled = bool(self.detector_cfg.get("clip_enabled", False))
        self.sam_box_predictor = None
        self.clip_model = None
        self._prev_objects: List[Dict[str, Any]] = []
        self._state_feature: Optional[np.ndarray] = None
        self._continue_template_feature: Optional[np.ndarray] = None

        if self.sam_enabled:
            self.sam_box_predictor = self._build_sam()
        if self.clip_enabled:
            self.clip_model = self._build_clip()
            self._continue_template_feature = self._build_continue_template_feature()

        logging.info(
            "Detector 初始化完成，capture_bbox=%s, force_scene=%s, scene_match_enabled=%s, sam_enabled=%s, clip_enabled=%s",
            self.capture_bbox,
            self.force_scene,
            self.scene_match_enabled,
            self.sam_enabled,
            self.clip_enabled,
        )

    def _build_scene_flow_guard(self):
        if SceneFlowGuard is None:
            logging.warning("SceneFlowGuard 导入失败，将不启用流程修正。")
            return None
        try:
            return SceneFlowGuard(self.runtime_context)
        except Exception as exc:
            logging.warning("SceneFlowGuard 初始化失败，将不启用流程修正: %s", exc)
            return None

    def _load_continue_button_template(self, rel_path: str) -> Optional[np.ndarray]:
        template_path = self.project_root / rel_path
        if not template_path.exists():
            logging.warning("继续按钮模板不存在: %s", template_path)
            return None
        try:
            import cv2
            img = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                logging.warning("继续按钮模板读取失败: %s", template_path)
                return None
            return img
        except ImportError:
            logging.warning("cv2 未安装，继续按钮模板匹配不可用")
            return None
        except Exception as exc:
            logging.warning("加载继续按钮模板失败: %s", exc)
            return None

    def detect(self, screen_image: Union[str, Image.Image]) -> Dict[str, Any]:
        image = self._load_image(screen_image)
        width, height = image.size

        runtime_bbox = self._normalize_bbox(getattr(self, "runtime_capture_bbox", None))
        offset_x = runtime_bbox[0] if runtime_bbox else (self.capture_bbox[0] if self.capture_bbox else 0)
        offset_y = runtime_bbox[1] if runtime_bbox else (self.capture_bbox[1] if self.capture_bbox else 0)

        rois = self._build_base_regions(width=width, height=height, offset_x=offset_x, offset_y=offset_y)

        match_result = self._match_scene(image=image)
        scene_hint = match_result.get("scene_hint", "unknown")
        scene_scores = match_result.get("scene_scores", {})
        scene_variant = match_result.get("scene_variant")
        matched_template = match_result.get("matched_template")
        match_confidence = float(match_result.get("match_confidence", 0.0))

        legacy_scores = self._legacy_scene_scores(image, rois)
        if scene_hint == "unknown":
            legacy_scene = self._classify_legacy_scene(legacy_scores)
            if legacy_scene != "unknown":
                scene_hint = legacy_scene
                if legacy_scene not in scene_scores:
                    scene_scores = dict(scene_scores)
                    scene_scores[legacy_scene] = float(legacy_scores.get(legacy_scene, 0.0))

        flow_result = {
            "scene_hint": scene_hint,
            "scene_variant": scene_variant,
            "flow_phase_before": None,
            "flow_phase_after": None,
            "flow_prev_scene": None,
            "flow_allowed_scenes": [],
            "flow_corrected": False,
            "flow_reason": "flow_guard_disabled",
            "flow_ordered_candidates": [],
        }
        if self.scene_flow_guard is not None:
            flow_result = self.scene_flow_guard.resolve(
                raw_scene=scene_hint,
                scene_scores=scene_scores,
                match_confidence=match_confidence,
                legacy_scores=legacy_scores,
                scene_variant=scene_variant,
            )
            scene_hint = flow_result.get("scene_hint", scene_hint)
            scene_variant = flow_result.get("scene_variant", scene_variant)

        clip_feature: Optional[np.ndarray] = None
        state_changed = False

        payload = self._detect_scene_specific_payload(image, rois, scene_hint, img_width=width, img_height=height)

        if self.clip_model is not None:
            img_arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
            clip_feature = self.clip_model.encode_image(img_arr)
            payload["clip_feature_dim"] = int(clip_feature.shape[-1])
            if self._state_feature is not None:
                sim = float(np.dot(clip_feature.flatten(), self._state_feature.flatten()))
                state_changed = sim < 0.95
                payload["state_similarity"] = sim
                payload["state_changed"] = state_changed
            self._state_feature = clip_feature

        player = self._estimate_player_status(scene_hint=scene_hint, image=image, rois=rois, payload=payload)

        result: Dict[str, Any] = {
            "scene_hint": scene_hint,
            "scene_variant": scene_variant,
            "scene_scores": scene_scores,
            "match_confidence": match_confidence,
            "matched_template": matched_template,
            "scene_match_debug": match_result.get("debug", {}),
            "legacy_scene_scores": legacy_scores,
            "flow_phase_before": flow_result.get("flow_phase_before"),
            "flow_phase_after": flow_result.get("flow_phase_after"),
            "flow_prev_scene": flow_result.get("flow_prev_scene"),
            "flow_allowed_scenes": flow_result.get("flow_allowed_scenes", []),
            "flow_corrected": flow_result.get("flow_corrected", False),
            "flow_reason": flow_result.get("flow_reason", ""),
            "flow_ordered_candidates": flow_result.get("flow_ordered_candidates", []),
            "window_bbox": runtime_bbox or self.capture_bbox or [0, 0, width, height],
            "capture_bbox": runtime_bbox or self.capture_bbox,
            "timestamp": now_str(),
            "title_logo_area": rois["title_logo_area"],
            "title_menu_column": rois["title_menu_column"],
            "title_single_mode": rois["title_single_mode"],
            "single_standard_card": rois["single_standard_card"],
            "single_daily_card": rois["single_daily_card"],
            "single_custom_card": rois["single_custom_card"],
            "back_button": rois["back_button"],
            "character_confirm_button": rois["character_confirm_button"],
            "continue_button": rois["continue_button"],
            "right_arrow_button": rois["right_arrow_button"],
            "center_modal_button": rois["center_modal_button"],
            "hand_area": rois["hand_area"],
            "enemy_area": rois["enemy_area"],
            "player_hp_bar": rois["player_hp_bar"],
            "energy_area": rois["energy_area"],
            "map_area": rois["map_area"],
            "reward_area": rois["reward_area"],
            "end_turn_button": rois["end_turn_button"],
            "detected_cards": payload.get("detected_cards", []),
            "detected_enemies": payload.get("detected_enemies", []),
            "map_options": payload.get("map_options", []),
            "reward_options": payload.get("reward_options", []),
            "sam_objects": payload.get("sam_objects", []),
            "clip_feature_dim": payload.get("clip_feature_dim"),
            "state_similarity": payload.get("state_similarity"),
            "state_changed": payload.get("state_changed", False),
            "player": player,
            "floor_hint": payload.get("floor_hint"),
        }

        result.update(payload)
        self._save_debug_result(screen_image=screen_image, result=result)
        return result

    def _build_scene_matcher(self):
        if not self.scene_match_enabled:
            return None
        if SceneMatcher is None:
            logging.warning("SceneMatcher 导入失败，将只使用旧启发式分类。")
            return None
        try:
            return SceneMatcher(self.config)
        except Exception as exc:
            logging.warning("SceneMatcher 初始化失败，将只使用旧启发式分类: %s", exc)
            return None

    def _build_sam(self):
        try:
            import torch
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as exc:
            logging.warning("segment_anything 或 torch 未安装，SAM 分割不可用: %s", exc)
            return None
        sam_type = self.detector_cfg.get("sam_type", "vit_b")
        sam_weights = self.detector_cfg.get("sam_weights", "weights/sam_vit_b_01ec64.pth")
        weights_path = self.project_root / sam_weights
        if not weights_path.exists():
            logging.warning("SAM 权重文件不存在: %s", weights_path)
            return None
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            sam = sam_model_registry[sam_type](checkpoint=str(weights_path))
            sam = sam.to(device)
            box_predictor = SamPredictor(sam)
            logging.info("SAM 初始化完成 (ROI-only), type=%s, device=%s", sam_type, device)
            return box_predictor
        except Exception as exc:
            logging.warning("SAM 初始化失败: %s", exc)
            return None

    def _build_clip(self):
        try:
            from BottomUpAgent.group_a.CLIP import CLIPModel
        except Exception:
            try:
                from CLIP import CLIPModel
            except Exception as exc:
                logging.warning("CLIPModel 导入失败: %s", exc)
                return None
        try:
            clip_model_name = self.detector_cfg.get("clip_model", "ViT-B/32")
            use_gpu = bool(self.detector_cfg.get("clip_use_gpu", True))
            model = CLIPModel(model_name=clip_model_name, use_gpu=use_gpu)
            return model
        except Exception as exc:
            logging.warning("CLIP 初始化失败: %s", exc)
            return None

    def _build_continue_template_feature(self) -> Optional[np.ndarray]:
        if self.clip_model is None:
            return None
        template_path = self.project_root / "pic/button_templates/blessing_choice/continue_right/001.png"
        if not template_path.exists():
            logging.warning("continue 按钮模板图片不存在: %s", template_path)
            return None
        try:
            template_img = Image.open(str(template_path)).convert("RGB")
            template_arr = np.asarray(template_img, dtype=np.uint8)
            feat = self.clip_model.encode_image(template_arr)
            logging.info("continue 按钮模板 CLIP 特征已预计算, shape=%s", feat.shape)
            return feat
        except Exception as exc:
            logging.warning("continue 按钮模板 CLIP 特征计算失败: %s", exc)
            return None

    def _match_scene(self, image: Image.Image) -> Dict[str, Any]:
        if isinstance(self.force_scene, str) and self.force_scene in self.SUPPORTED_FORCE_SCENES:
            return {
                "scene_hint": str(self.force_scene),
                "scene_variant": None,
                "scene_scores": {str(self.force_scene): 1.0},
                "match_confidence": 1.0,
                "matched_template": None,
                "debug": {"forced": True},
            }

        if self.scene_matcher is None:
            return {
                "scene_hint": "unknown",
                "scene_variant": None,
                "scene_scores": {},
                "match_confidence": 0.0,
                "matched_template": None,
                "debug": {"reason": "no_scene_matcher"},
            }

        return self.scene_matcher.match_scene(image)

    def _classify_legacy_scene(self, scores: Dict[str, float]) -> str:
        if not scores:
            return "unknown"
        best_scene = max(scores, key=scores.get)
        best_score = scores[best_scene]
        return best_scene if best_score >= 2.0 else "unknown"

    def _legacy_scene_scores(self, image: Image.Image, rois: Dict[str, List[int]]) -> Dict[str, float]:
        scores = {
            "title_main": 0.0,
            "mode_select": 0.0,
            "character_select": 0.0,
            "blessing_choice": 0.0,
            "battle": 0.0,
            "map": 0.0,
        }

        logo_gold = self._gold_ratio(image, rois["title_logo_area"])
        title_menu_contrast = self._contrast(image, rois["title_menu_column"])
        back_red = self._red_ratio(image, rois["back_button"])
        screen_red = self._red_ratio(image, rois["character_main_area"])

        left_b = self._brightness(image, rois["single_standard_card"])
        mid_b = self._brightness(image, rois["single_daily_card"])
        right_b = self._brightness(image, rois["single_custom_card"])
        left_c = self._contrast(image, rois["single_standard_card"])
        mid_c = self._contrast(image, rois["single_daily_card"])
        right_c = self._contrast(image, rois["single_custom_card"])
        mid_blue = self._blue_ratio(image, rois["single_daily_card"])
        right_warm = self._warm_ratio(image, rois["single_custom_card"])

        info_panel_gold = self._gold_ratio(image, rois["character_info_panel"])
        iron_b = self._brightness(image, rois["character_ironclad_card"])
        iron_warm = self._warm_ratio(image, rois["character_ironclad_card"])
        second_b = self._brightness(image, rois["character_second_card"])
        confirm_blue = self._blue_ratio(image, rois["character_confirm_button"])

        map_b = self._brightness(image, rois["map_area"])
        map_gold = self._gold_ratio(image, rois["map_area"])
        legend_blue = self._blue_ratio(image, rois["map_legend"])
        option_blue = self._blue_ratio(image, rois["reward_option_panel"])
        option_contrast = self._contrast(image, rois["reward_option_panel"])
        textbar_blue = self._blue_ratio(image, rois["reward_text_bar"])
        reward_brightness = self._brightness(image, rois["reward_area"])
        end_turn_warm = self._warm_ratio(image, rois["end_turn_button"])
        end_turn_gold = self._gold_ratio(image, rois["end_turn_button"])
        hand_contrast = self._contrast(image, rois["hand_area"])
        enemy_contrast = self._contrast(image, rois["enemy_area"])

        if logo_gold > 0.08:
            scores["title_main"] += 2.0
        if logo_gold > 0.12:
            scores["title_main"] += 1.0
        if title_menu_contrast > 24:
            scores["title_main"] += 1.0
        if back_red < 0.10:
            scores["title_main"] += 1.0
        if screen_red < 0.18:
            scores["title_main"] += 1.0

        avg_card_b = (left_b + mid_b + right_b) / 3.0
        avg_card_c = (left_c + mid_c + right_c) / 3.0
        if avg_card_c > 26:
            scores["mode_select"] += 2.0
        if avg_card_b > 70:
            scores["mode_select"] += 1.0
        if mid_blue > 0.18:
            scores["mode_select"] += 1.5
        if right_warm > 0.18:
            scores["mode_select"] += 1.5
        if back_red > 0.10:
            scores["mode_select"] += 1.0

        if screen_red > 0.18:
            scores["character_select"] += 2.0
        if info_panel_gold > 0.010:
            scores["character_select"] += 1.0
        if iron_warm > 0.16:
            scores["character_select"] += 1.5
        if iron_b > second_b + 6:
            scores["character_select"] += 1.0
        if confirm_blue > 0.06:
            scores["character_select"] += 0.5

        if map_gold > 0.45:
            scores["map"] += 2.0
        if map_b > 105:
            scores["map"] += 1.0
        if legend_blue > 0.20:
            scores["map"] += 1.5
        if back_red > 0.10:
            scores["map"] += 1.0

        if option_blue > 0.20:
            scores["blessing_choice"] += 2.0
        if option_contrast > 26:
            scores["blessing_choice"] += 1.0
        if textbar_blue > 0.15:
            scores["blessing_choice"] += 1.5
        if 45 < reward_brightness < 105:
            scores["blessing_choice"] += 0.5

        if end_turn_warm > 0.10 or end_turn_gold > 0.10:
            scores["battle"] += 2.0
        if hand_contrast > 18:
            scores["battle"] += 1.0
        if enemy_contrast > 12:
            scores["battle"] += 1.0

        if map_gold > 0.45:
            scores["battle"] -= 3.0
        if option_blue > 0.20:
            scores["battle"] -= 3.0

        return scores

    def _detect_scene_specific_payload(self, image: Image.Image, rois: Dict[str, List[int]], scene_hint: str, img_width: int = 0, img_height: int = 0) -> Dict[
        str, Any]:
        title_menu_options = self._detect_menu_options(rois) if scene_hint == "title_main" else []
        payload: Dict[str, Any] = {
            "detected_buttons": self._detect_buttons(rois, scene_hint, title_menu_options=title_menu_options),
            "menu_options": [],
            "mode_options": [],
            "character_options": [],
            "selected_character": None,
            "detected_cards": [],
            "detected_enemies": [],
            "map_options": [],
            "reward_options": [],
        }

        if scene_hint == "title_main":
            payload["menu_options"] = title_menu_options
            if title_menu_options:
                payload["single_mode_bbox"] = title_menu_options[0].get("bbox", rois["title_single_mode"])
            else:
                payload["single_mode_bbox"] = rois["title_single_mode"]

        elif scene_hint == "mode_select":
            payload["mode_options"] = self._detect_mode_options(rois)
            payload["standard_mode_bbox"] = rois["single_standard_card"]
            payload["back_button_bbox"] = rois["back_button"]

        elif scene_hint == "character_select":
            payload["character_options"] = self._detect_character_options(rois)
            payload["selected_character"] = self._detect_selected_character(image, rois)
            payload["confirm_button_bbox"] = rois["character_confirm_button"]
            payload["back_button_bbox"] = rois["back_button"]

        elif scene_hint == "blessing_choice":
            if self._is_blessing_continue_state(
                    image=image,
                    option_panel=rois["blessing_option_panel"],
                    continue_button=rois["continue_button"],
                    width=img_width,
                    height=img_height,
            ):
                payload["continue_bbox"] = rois["continue_button"]
                payload["detected_buttons"].append(
                    {"name": "continue", "bbox": rois["continue_button"], "confidence": 0.90}
                )
            elif self._has_blessing_options(image, rois["blessing_option_panel"]):
                if self.sam_box_predictor is not None:
                    img_arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
                    sam_options = self._sam_segment_blessing_options(img_arr, rois["blessing_option_panel"])
                    if sam_options:
                        payload["reward_options"] = sam_options
                    else:
                        payload["reward_options"] = self._detect_blessing_options(rois["blessing_option_panel"])
                else:
                    payload["reward_options"] = self._detect_blessing_options(rois["blessing_option_panel"])
            payload["back_button_bbox"] = rois["back_button"]

        elif scene_hint == "map":
            payload["map_options"] = self._detect_map_options(rois["map_area"])
            payload["legend_visible"] = True
            payload["back_button_bbox"] = rois["back_button"]
            payload["floor_hint"] = 1

        elif scene_hint == "battle":
            payload["detected_cards"] = self._detect_cards(image, rois["hand_area"])
            payload["detected_enemies"] = self._detect_enemies(image, rois["enemy_area"])
            payload["floor_hint"] = 1

        elif scene_hint == "battle_result":
            payload["continue_bbox"] = rois["center_modal_button"]

        elif scene_hint == "card_reward":
            payload["reward_options"] = self._detect_card_reward_options(rois["card_reward_panel"])
            payload["continue_bbox"] = rois["center_modal_button"]
            payload["skip_button_bbox"] = rois["right_arrow_button"]

        elif scene_hint == "merchant":
            payload["merchant_enter_shop_bbox"] = rois["center_modal_button"]
            payload["continue_bbox"] = rois["right_arrow_button"]

        elif scene_hint == "merchant_shop":
            payload["shop_items"] = self._detect_shop_items(rois["merchant_shop_grid"])
            payload["continue_bbox"] = rois["right_arrow_button"]

        elif scene_hint == "campfire_choice":
            payload["campfire_options"] = self._detect_campfire_options(rois["campfire_option_bar"])
            payload["continue_bbox"] = rois["right_arrow_button"]

        elif scene_hint == "campfire_upgrade":
            payload["upgrade_options"] = self._detect_upgrade_options(rois["upgrade_grid"])
            payload["continue_bbox"] = rois["right_arrow_button"]

        elif scene_hint == "campfire_rest_done":
            payload["continue_bbox"] = rois["right_arrow_button"]

        elif scene_hint == "event_unknown":
            payload["continue_bbox"] = rois["right_arrow_button"]

        return payload

    def _detect_buttons(
            self,
            rois: Dict[str, List[int]],
            scene_hint: str,
            title_menu_options: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        if scene_hint == "title_main":
            menu_options = list(title_menu_options or [])
            if menu_options and menu_options[0].get("bbox"):
                return [{"name": "single_mode", "bbox": menu_options[0]["bbox"], "confidence": 0.95}]
            return [{"name": "single_mode", "bbox": rois["title_single_mode"], "confidence": 0.95}]
        if scene_hint == "mode_select":
            return [
                {"name": "standard_mode", "bbox": rois["single_standard_card"], "confidence": 0.95},
                {"name": "back", "bbox": rois["back_button"], "confidence": 0.88},
            ]
        if scene_hint == "character_select":
            return [
                {"name": "ironclad", "bbox": rois["character_ironclad_card"], "confidence": 0.90},
                {"name": "confirm_character", "bbox": rois["character_confirm_button"], "confidence": 0.92},
                {"name": "back", "bbox": rois["back_button"], "confidence": 0.88},
            ]
        if scene_hint == "map":
            return [{"name": "back", "bbox": rois["back_button"], "confidence": 0.88}]
        if scene_hint == "battle":
            return [{"name": "end_turn", "bbox": rois["end_turn_button"], "confidence": 0.85}]
        if scene_hint in {"battle_result", "card_reward", "merchant", "merchant_shop", "campfire_choice",
                          "campfire_upgrade", "campfire_rest_done", "event_unknown"}:
            return [{"name": "continue", "bbox": rois["right_arrow_button"], "confidence": 0.78}]
        return []

    def _detect_menu_options(self, rois: Dict[str, List[int]]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = rois["title_menu_column"]
        h = y2 - y1
        items = [
            ("single_mode", [x1, y1 + int(h * 0.02), x2, y1 + int(h * 0.16)]),
            ("multi_mode", [x1, y1 + int(h * 0.16), x2, y1 + int(h * 0.30)]),
            ("timeline", [x1, y1 + int(h * 0.30), x2, y1 + int(h * 0.44)]),
            ("settings", [x1, y1 + int(h * 0.44), x2, y1 + int(h * 0.58)]),
            ("encyclopedia", [x1, y1 + int(h * 0.58), x2, y1 + int(h * 0.72)]),
            ("quit", [x1, y1 + int(h * 0.72), x2, y2]),
        ]
        return [{"name": name, "bbox": bbox, "confidence": 0.75} for name, bbox in items]

    def _detect_mode_options(self, rois: Dict[str, List[int]]) -> List[Dict[str, Any]]:
        return [
            {"name": "standard_mode", "bbox": rois["single_standard_card"], "confidence": 0.95},
            {"name": "daily_mode", "bbox": rois["single_daily_card"], "confidence": 0.90},
            {"name": "custom_mode", "bbox": rois["single_custom_card"], "confidence": 0.90},
        ]

    def _detect_character_options(self, rois: Dict[str, List[int]]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = rois["character_portrait_strip"]
        w = x2 - x1
        step = max(1, w // 5)
        names = ["ironclad", "silent", "defect", "watcher", "unknown"]
        result: List[Dict[str, Any]] = []
        for i, name in enumerate(names):
            bx1 = x1 + step * i
            bx2 = x1 + step * (i + 1) if i < 4 else x2
            result.append({"name": name, "bbox": [bx1, y1, bx2, y2], "confidence": 0.70})
        return result

    def _detect_selected_character(self, image: Image.Image, rois: Dict[str, List[int]]) -> Optional[str]:
        iron_b = self._brightness(image, rois["character_ironclad_card"])
        iron_warm = self._warm_ratio(image, rois["character_ironclad_card"])
        second_b = self._brightness(image, rois["character_second_card"])
        if iron_warm > 0.16 or iron_b > second_b + 6:
            return "ironclad"
        return None

    def _detect_cards(self, image: Image.Image, hand_area: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = hand_area
        hand_width = x2 - x1
        hand_height = y2 - y1
        slot_count = 6
        slot_w = max(1, hand_width // slot_count)
        detected: List[Dict[str, Any]] = []
        for i in range(slot_count):
            sx1 = x1 + i * slot_w + int(slot_w * 0.08)
            sx2 = x1 + (i + 1) * slot_w - int(slot_w * 0.08)
            sy1 = y1 + int(hand_height * 0.05)
            sy2 = y2 - int(hand_height * 0.05)
            bbox = [sx1, sy1, sx2, sy2]
            contrast = self._contrast(image, bbox)
            brightness = self._brightness(image, bbox)
            if contrast > 14 and brightness > 35:
                template = self.CARD_TEMPLATES[len(detected) % len(self.CARD_TEMPLATES)]
                detected.append({"name": template["name"], "bbox": bbox, "cost": template["cost"], "type": template["type"], "confidence": round(min(0.95, 0.45 + contrast / 50.0), 2)})
        return detected

    def _detect_enemies(self, image: Image.Image, enemy_area: List[int]) -> List[Dict[str, Any]]:
        contrast = self._contrast(image, enemy_area)
        brightness = self._brightness(image, enemy_area)
        if contrast < 8 or brightness < 20:
            return []
        return [{"id": "enemy_1", "name": "Unknown Enemy", "bbox": enemy_area, "hp": None, "intent": "unknown", "confidence": round(min(0.90, 0.40 + contrast / 40.0), 2)}]

    def _detect_map_options(self, map_area: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = map_area
        w = x2 - x1
        h = y2 - y1
        return [
            {"id": "node_center", "name": "node_center", "bbox": [x1 + int(w * 0.47), y1 + int(h * 0.46), x1 + int(w * 0.53), y1 + int(h * 0.54)], "kind": "enemy", "confidence": 0.72},
            {"id": "node_left", "name": "node_left", "bbox": [x1 + int(w * 0.28), y1 + int(h * 0.58), x1 + int(w * 0.34), y1 + int(h * 0.66)], "kind": "unknown", "confidence": 0.60},
            {"id": "node_right", "name": "node_right", "bbox": [x1 + int(w * 0.66), y1 + int(h * 0.58), x1 + int(w * 0.72), y1 + int(h * 0.66)], "kind": "unknown", "confidence": 0.60},
        ]

    def _detect_reward_options(self, reward_area: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = reward_area
        w = x2 - x1
        h = y2 - y1
        boxes = [
            [x1 + int(w * 0.08), y1 + int(h * 0.40), x1 + int(w * 0.92), y1 + int(h * 0.54)],
            [x1 + int(w * 0.08), y1 + int(h * 0.56), x1 + int(w * 0.92), y1 + int(h * 0.70)],
            [x1 + int(w * 0.08), y1 + int(h * 0.72), x1 + int(w * 0.92), y1 + int(h * 0.86)],
        ]
        return [{"id": f"choice_{idx}", "name": f"choice_{idx}", "bbox": bbox, "confidence": 0.72 if idx == 1 else 0.65} for idx, bbox in enumerate(boxes, start=1)]

    def _has_blessing_options(self, image: Image.Image, panel: List[int]) -> bool:
        crop = self._crop_abs(image, panel).convert("RGB")
        arr = np.asarray(crop, dtype=np.uint8)
        if arr.size == 0:
            return False
        std = float(arr.std())
        return std > 30.0

    def _detect_blessing_options(self, panel: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = panel
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        rows = [
            [x1 + int(w * 0.04), y1 + int(h * 0.02), x1 + int(w * 0.96), y1 + int(h * 0.30)],
            [x1 + int(w * 0.04), y1 + int(h * 0.34), x1 + int(w * 0.96), y1 + int(h * 0.62)],
            [x1 + int(w * 0.04), y1 + int(h * 0.66), x1 + int(w * 0.96), y1 + int(h * 0.94)],
        ]
        return [
            {"id": f"blessing_{idx}", "name": f"blessing_{idx}", "index": idx - 1, "bbox": bbox, "confidence": 0.80}
            for idx, bbox in enumerate(rows, start=1)
        ]

    def _is_blessing_continue_state(self, image: Image.Image, option_panel: List[int], continue_button: List[int], width: int = 0, height: int = 0) -> bool:
        img_arr = np.asarray(image.convert("RGB"), dtype=np.uint8)

        if self.sam_box_predictor is not None:
            logging.info("使用 ROI 引导 SAM 分割判断祝福/继续状态")
            continue_obj = self._sam_segment_continue_button(img_arr, continue_button)
            blessing_objs = self._sam_segment_blessing_options(img_arr, option_panel)
            has_continue = continue_obj is not None and continue_obj.get("confidence", 0) > 0.5
            has_blessing = len(blessing_objs) > 0 and any(b.get("confidence", 0) > 0.5 for b in blessing_objs)
            logging.info(
                "  ROI-SAM 判定: continue=%s (conf=%.2f), blessing=%d (max_conf=%.2f)",
                has_continue, continue_obj.get("confidence", 0) if continue_obj else 0,
                len(blessing_objs), max((b.get("confidence", 0) for b in blessing_objs), default=0),
            )
            if has_continue and not has_blessing:
                logging.info("ROI-SAM 判定继续状态: continue有效且无祝福选项")
                return True
            if not has_continue and has_blessing:
                logging.info("ROI-SAM 判定祝福选择状态: 有祝福选项且无continue")
                return False
            if has_continue and has_blessing:
                logging.info("ROI-SAM 同时检测到continue和blessing, 使用CLIP图像匹配辅助判断")
                if self.clip_model is not None and self._continue_template_feature is not None:
                    cx1, cy1, cx2, cy2 = continue_obj["bbox"]
                    continue_crop = img_arr[cy1:cy2, cx1:cx2]
                    if continue_crop.size > 0:
                        continue_feat = self.clip_model.encode_image(continue_crop)
                        sim = float(np.dot(continue_feat.flatten(), self._continue_template_feature.flatten()))
                        logging.info("CLIP 图像匹配相似度: %.4f (阈值=0.70)", sim)
                        if sim > 0.70:
                            logging.info("CLIP 图像匹配确认continue按钮有效, 判定为继续状态")
                            return True
                logging.info("ROI-SAM+CLIP 无法确认continue按钮, 判定为祝福选择状态")
                return False

        if self.continue_button_template is not None:
            try:
                import cv2
                img_arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
                img_gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
                template = self.continue_button_template
                th, tw = template.shape[:2]
                ih, iw = img_gray.shape[:2]
                if th > ih or tw > iw:
                    return False
                result = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                logging.info("继续按钮模板匹配分数: %.4f (阈值=0.65), 位置: %s", max_val, max_loc)
                if max_val >= 0.65:
                    return True
                scales = [0.85, 0.90, 0.95, 1.05, 1.10, 1.15]
                for s in scales:
                    new_w = int(tw * s)
                    new_h = int(th * s)
                    if new_w > iw or new_h > ih or new_w < 1 or new_h < 1:
                        continue
                    resized = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    result = cv2.matchTemplate(img_gray, resized, cv2.TM_CCOEFF_NORMED)
                    _, val, _, _ = cv2.minMaxLoc(result)
                    logging.info("  缩放 %.2fx 匹配分数: %.4f", s, val)
                    if val > max_val:
                        max_val = val
                    if max_val >= 0.65:
                        return True
                return False
            except ImportError:
                pass
            except Exception as exc:
                logging.warning("继续按钮模板匹配异常: %s", exc)

        crop = self._crop_abs(image, continue_button).convert("RGB")
        arr = np.asarray(crop, dtype=np.uint8)
        if arr.size == 0:
            return False
        return float(arr.std()) > 15.0

    def _detect_card_reward_options(self, panel: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = panel
        w = x2 - x1
        boxes = [
            [x1 + int(w * 0.05), y1, x1 + int(w * 0.30), y2],
            [x1 + int(w * 0.36), y1, x1 + int(w * 0.61), y2],
            [x1 + int(w * 0.67), y1, x1 + int(w * 0.92), y2],
        ]
        return [{"id": f"card_reward_{idx}", "name": f"card_reward_{idx}", "bbox": bbox, "confidence": 0.78} for idx, bbox in enumerate(boxes, start=1)]

    def _detect_shop_items(self, grid: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = grid
        w = x2 - x1
        h = y2 - y1
        cols, rows = 5, 2
        cell_w = max(1, w // cols)
        cell_h = max(1, h // rows)
        items: List[Dict[str, Any]] = []
        idx = 1
        for r in range(rows):
            for c in range(cols):
                bx1 = x1 + c * cell_w + int(cell_w * 0.05)
                by1 = y1 + r * cell_h + int(cell_h * 0.08)
                bx2 = x1 + (c + 1) * cell_w - int(cell_w * 0.05)
                by2 = y1 + (r + 1) * cell_h - int(cell_h * 0.08)
                items.append({"id": f"shop_item_{idx}", "name": f"shop_item_{idx}", "bbox": [bx1, by1, bx2, by2], "confidence": 0.70})
                idx += 1
        return items

    def _detect_campfire_options(self, bar: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = bar
        w = x2 - x1
        return [
            {"id": "rest", "name": "rest", "bbox": [x1, y1, x1 + w // 2, y2], "confidence": 0.70},
            {"id": "upgrade", "name": "upgrade", "bbox": [x1 + w // 2, y1, x2, y2], "confidence": 0.70},
        ]

    def _detect_upgrade_options(self, grid: List[int]) -> List[Dict[str, Any]]:
        x1, y1, x2, y2 = grid
        w = x2 - x1
        h = y2 - y1
        cols, rows = 5, 2
        cell_w = max(1, w // cols)
        cell_h = max(1, h // rows)
        items: List[Dict[str, Any]] = []
        idx = 1
        for r in range(rows):
            for c in range(cols):
                bx1 = x1 + c * cell_w + int(cell_w * 0.05)
                by1 = y1 + r * cell_h + int(cell_h * 0.08)
                bx2 = x1 + (c + 1) * cell_w - int(cell_w * 0.05)
                by2 = y1 + (r + 1) * cell_h - int(cell_h * 0.08)
                items.append({"id": f"upgrade_card_{idx}", "name": f"upgrade_card_{idx}", "bbox": [bx1, by1, bx2, by2], "confidence": 0.70})
                idx += 1
        return items

    def _estimate_player_status(self, scene_hint: str, image: Image.Image, rois: Dict[str, List[int]], payload: Dict[str, Any]) -> Dict[str, Any]:
        if scene_hint == "battle":
            energy = 3 if payload.get("detected_cards") else 3
            return {"hp": None, "max_hp": None, "energy": energy}
        if scene_hint in {"map", "blessing_choice", "battle_result", "card_reward", "merchant", "merchant_shop", "campfire_choice", "campfire_upgrade", "campfire_rest_done", "event_unknown"}:
            return {"hp": None, "max_hp": None, "energy": 0}
        if scene_hint == "character_select":
            return {"hp": 80, "max_hp": 80, "energy": 0}
        return {"hp": None, "max_hp": None, "energy": 0}

    def _build_base_regions(self, width: int, height: int, offset_x: int, offset_y: int) -> Dict[str, List[int]]:
        def box(x1r: float, y1r: float, x2r: float, y2r: float) -> List[int]:
            return [offset_x + int(width * x1r), offset_y + int(height * y1r), offset_x + int(width * x2r), offset_y + int(height * y2r)]
        return {
            "hand_area": box(0.12, 0.77, 0.88, 0.98),
            "enemy_area": box(0.50, 0.16, 0.92, 0.68),
            "player_hp_bar": box(0.04, 0.88, 0.22, 0.95),
            "energy_area": box(0.39, 0.86, 0.50, 0.98),
            "end_turn_button": box(0.84, 0.70, 0.97, 0.87),
            "map_area": box(0.10, 0.08, 0.90, 0.82),
            "map_legend": box(0.84, 0.29, 0.99, 0.82),
            "reward_area": box(0.18, 0.18, 0.82, 0.88),
            "blessing_option_panel": box(0.20, 0.68, 0.84, 0.98),
            "reward_option_panel": box(0.22, 0.50, 0.80, 0.90),
            "reward_text_bar": box(0.31, 0.54, 0.72, 0.62),
            "card_reward_panel": box(0.08, 0.22, 0.92, 0.78),
            "title_logo_area": box(0.20, 0.20, 0.70, 0.58),
            "title_menu_column": box(0.38, 0.64, 0.54, 0.96),
            "title_single_mode": box(0.40, 0.67, 0.52, 0.75),
            "single_standard_card": box(0.19, 0.18, 0.39, 0.86),
            "single_daily_card": box(0.41, 0.18, 0.61, 0.86),
            "single_custom_card": box(0.63, 0.18, 0.84, 0.86),
            "back_button": box(0.00, 0.70, 0.10, 0.93),
            "continue_button": box(0.2437, 0.8806, 0.7633, 0.9639),
            "right_arrow_button": box(0.90, 0.68, 0.99, 0.92),
            "center_modal_button": box(0.40, 0.78, 0.60, 0.92),
            "character_main_area": box(0.00, 0.00, 0.88, 0.90),
            "character_info_panel": box(0.08, 0.28, 0.46, 0.70),
            "character_portrait_strip": box(0.27, 0.80, 0.68, 0.98),
            "character_ironclad_card": box(0.31, 0.82, 0.38, 0.96),
            "character_second_card": box(0.39, 0.82, 0.46, 0.96),
            "character_confirm_button": box(0.88, 0.68, 0.995, 0.86),
            "merchant_shop_grid": box(0.12, 0.16, 0.88, 0.86),
            "campfire_option_bar": box(0.30, 0.10, 0.70, 0.34),
            "upgrade_grid": box(0.10, 0.12, 0.90, 0.90),
        }

    def _crop_abs(self, image: Image.Image, bbox: List[int]) -> Image.Image:
        runtime_bbox = self._normalize_bbox(getattr(self, "runtime_capture_bbox", None))
        if runtime_bbox is not None:
            offset_x = runtime_bbox[0]
            offset_y = runtime_bbox[1]
        else:
            offset_x = self.capture_bbox[0] if self.capture_bbox else 0
            offset_y = self.capture_bbox[1] if self.capture_bbox else 0
        x1, y1, x2, y2 = bbox
        local_x1 = max(0, x1 - offset_x)
        local_y1 = max(0, y1 - offset_y)
        local_x2 = max(local_x1 + 1, x2 - offset_x)
        local_y2 = max(local_y1 + 1, y2 - offset_y)
        return image.crop((local_x1, local_y1, local_x2, local_y2))

    def _np_rgb(self, image: Image.Image, bbox: List[int]) -> np.ndarray:
        crop = self._crop_abs(image, bbox).convert("RGB")
        return np.asarray(crop, dtype=np.uint8)

    def _gray(self, image: Image.Image, bbox: List[int]) -> np.ndarray:
        arr = self._np_rgb(image, bbox).astype(np.float32)
        return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    def _brightness(self, image: Image.Image, bbox: List[int]) -> float:
        return float(self._gray(image, bbox).mean())

    def _contrast(self, image: Image.Image, bbox: List[int]) -> float:
        return float(self._gray(image, bbox).std())

    def _warm_ratio(self, image: Image.Image, bbox: List[int]) -> float:
        arr = self._np_rgb(image, bbox).astype(np.int16)
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        mask = (r > 110) & (g > 60) & (r > b + 15)
        return float(mask.mean())

    def _gold_ratio(self, image: Image.Image, bbox: List[int]) -> float:
        arr = self._np_rgb(image, bbox).astype(np.int16)
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        mask = (r > 140) & (g > 100) & (b < 150) & (r > g - 20) & (r > b + 20)
        return float(mask.mean())

    def _red_ratio(self, image: Image.Image, bbox: List[int]) -> float:
        arr = self._np_rgb(image, bbox).astype(np.int16)
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        mask = (r > 110) & (r > g + 25) & (r > b + 25)
        return float(mask.mean())

    def _blue_ratio(self, image: Image.Image, bbox: List[int]) -> float:
        arr = self._np_rgb(image, bbox).astype(np.int16)
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        mask = (b > 110) & (b > r + 20) & (b > g + 10)
        return float(mask.mean())

    def _load_image(self, screen_image: Union[str, Image.Image]) -> Image.Image:
        if isinstance(screen_image, Image.Image):
            return screen_image.convert("RGB")
        return Image.open(screen_image).convert("RGB")

    def _normalize_bbox(self, bbox: Any) -> Optional[List[int]]:
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                if x2 > x1 and y2 > y1:
                    return [x1, y1, x2, y2]
            except Exception:
                return None
        return None

    def _save_debug_result(self, screen_image: Union[str, Image.Image], result: Dict[str, Any]) -> None:
        try:
            stem = Path(screen_image).stem if isinstance(screen_image, str) else f"frame_{datetime.now().strftime('%H%M%S')}"
            file_path = self.debug_dir / f"detector_{stem}.json"
            with file_path.open("w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logging.warning("保存 Detector 调试结果失败: %s", exc)

    def _extract_objects(self, image: np.ndarray) -> List[Dict[str, Any]]:
        if self.sam_predictor is None:
            return []
        try:
            masks = self.sam_predictor.generate(image)
        except Exception as exc:
            logging.warning("SAM 分割失败: %s", exc)
            return []
        h, w = image.shape[:2]
        total_area = float(h * w)
        area_threshold = float(self.detector_cfg.get("area_threshold", 0.03))
        min_area = total_area * area_threshold
        objects: List[Dict[str, Any]] = []
        for m in masks:
            bbox = m.get("bbox")
            if bbox is None:
                continue
            bx, by, bw, bh = [int(v) for v in bbox]
            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
            area = float(m.get("area", 0))
            if area < min_area:
                continue
            obj = {
                "bbox": [x1, y1, x2, y2],
                "area": area,
                "area_ratio": round(area / total_area, 4),
                "centroid": [int((x1 + x2) / 2), int((y1 + y2) / 2)],
                "stability_score": float(m.get("stability_score", 0.0)),
                "predicted_iou": float(m.get("predicted_iou", 0.0)),
            }
            if self.clip_model is not None:
                try:
                    crop = image[y1:y2, x1:x2]
                    if crop.size > 0:
                        feat = self.clip_model.encode_image(crop)
                        obj["clip_feature_dim"] = int(feat.shape[-1])
                except Exception:
                    pass
            obj["avg_hash"] = self._average_hash(image, [x1, y1, x2, y2])
            objects.append(obj)
        objects = self._deduplicate_objects(objects)
        self._prev_objects = objects
        logging.info("SAM 分割完成, 检测到 %d 个对象 (过滤后)", len(objects))
        for i, obj in enumerate(objects):
            x1, y1, x2, y2 = obj["bbox"]
            cy = (y1 + y2) / 2 / max(h, 1)
            cx = (x1 + x2) / 2 / max(w, 1)
            logging.info(
                "  SAM[%d] bbox=[%d,%d,%d,%d] cy=%.3f cx=%.3f area_ratio=%.4f stability=%.2f",
                i, x1, y1, x2, y2, cy, cx, obj.get("area_ratio", 0), obj.get("stability_score", 0),
            )
        return objects

    def _average_hash(self, image: np.ndarray, bbox: List[int], hash_size: int = 8) -> Optional[str]:
        try:
            import cv2
        except ImportError:
            return None
        x1, y1, x2, y2 = bbox
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        resized = cv2.resize(crop, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        mean_val = gray.mean()
        bits = (gray > mean_val).flatten()
        return "".join(["1" if b else "0" for b in bits])

    def _hamming_distance(self, h1: Optional[str], h2: Optional[str]) -> int:
        if h1 is None or h2 is None or len(h1) != len(h2):
            return 999
        return sum(c1 != c2 for c1, c2 in zip(h1, h2))

    def _deduplicate_objects(self, objects: List[Dict[str, Any]], hash_threshold: int = 8) -> List[Dict[str, Any]]:
        if not objects:
            return objects
        deduped: List[Dict[str, Any]] = []
        for obj in objects:
            is_dup = False
            for existing in deduped:
                if self._hamming_distance(obj.get("avg_hash"), existing.get("avg_hash")) < hash_threshold:
                    if obj.get("area", 0) > existing.get("area", 0):
                        deduped.remove(existing)
                        deduped.append(obj)
                    is_dup = True
                    break
            if not is_dup:
                deduped.append(obj)
        return deduped

    def _merge_sam_to_payload(
        self,
        payload: Dict[str, Any],
        sam_objects: List[Dict[str, Any]],
        scene_hint: str,
        width: int,
        height: int,
    ) -> Dict[str, Any]:
        if not sam_objects:
            return payload

        sam_buttons = self._find_buttons_in_sam(sam_objects, scene_hint, width, height)
        if sam_buttons:
            existing_names = {b.get("name") for b in payload.get("detected_buttons", [])}
            for btn in sam_buttons:
                if btn.get("name") not in existing_names:
                    payload["detected_buttons"].append(btn)
                    existing_names.add(btn.get("name"))

        if scene_hint == "blessing_choice":
            is_continue = bool(payload.get("continue_bbox")) or any(
                b.get("name") == "continue" for b in payload.get("detected_buttons", [])
            )
            if is_continue:
                continue_obj = self._find_continue_button_in_sam(sam_objects, width, height)
                if continue_obj:
                    payload["continue_bbox"] = continue_obj["bbox"]
                    if not any(b.get("name") == "continue" for b in payload.get("detected_buttons", [])):
                        payload["detected_buttons"].append({
                            "name": "continue",
                            "bbox": continue_obj["bbox"],
                            "confidence": round(continue_obj.get("stability_score", 0.5), 2),
                            "source": "sam",
                        })
            else:
                blessing_objs = self._find_blessing_options_in_sam(sam_objects, width, height)
                if blessing_objs and not payload.get("reward_options"):
                    payload["reward_options"] = blessing_objs
                continue_obj = self._find_continue_button_in_sam(sam_objects, width, height)
                if continue_obj:
                    payload["continue_bbox"] = continue_obj["bbox"]
                    if not any(b.get("name") == "continue" for b in payload.get("detected_buttons", [])):
                        payload["detected_buttons"].append({
                            "name": "continue",
                            "bbox": continue_obj["bbox"],
                            "confidence": round(continue_obj.get("stability_score", 0.5), 2),
                            "source": "sam",
                        })

        elif scene_hint == "battle":
            card_objs = self._find_cards_in_sam(sam_objects, width, height)
            if card_objs and not payload.get("detected_cards"):
                payload["detected_cards"] = card_objs
            enemy_objs = self._find_enemies_in_sam(sam_objects, width, height)
            if enemy_objs and not payload.get("detected_enemies"):
                payload["detected_enemies"] = enemy_objs

        elif scene_hint == "map":
            map_objs = self._find_map_nodes_in_sam(sam_objects, width, height)
            if map_objs and not payload.get("map_options"):
                payload["map_options"] = map_objs

        return payload

    def _find_buttons_in_sam(
        self, objects: List[Dict[str, Any]], scene_hint: str, width: int, height: int,
    ) -> List[Dict[str, Any]]:
        buttons: List[Dict[str, Any]] = []
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cy = (y1 + y2) / 2 / height
            cx = (x1 + x2) / 2 / width
            area_ratio = obj.get("area_ratio", 0)
            if cy > 0.85 and 0.15 < cx < 0.85 and 0.01 < area_ratio < 0.08:
                buttons.append({
                    "name": "continue",
                    "bbox": obj["bbox"],
                    "centroid": obj["centroid"],
                    "confidence": round(obj.get("stability_score", 0.5), 2),
                    "source": "sam",
                })
            elif cy > 0.75 and cx < 0.10 and area_ratio < 0.03:
                buttons.append({
                    "name": "back",
                    "bbox": obj["bbox"],
                    "centroid": obj["centroid"],
                    "confidence": round(obj.get("stability_score", 0.5), 2),
                    "source": "sam",
                })
            elif cy > 0.70 and cx > 0.84 and area_ratio < 0.05:
                buttons.append({
                    "name": "end_turn",
                    "bbox": obj["bbox"],
                    "centroid": obj["centroid"],
                    "confidence": round(obj.get("stability_score", 0.5), 2),
                    "source": "sam",
                })
        return buttons

    def _sam_segment_in_roi(
        self, image: np.ndarray, roi_bbox: List[int],
    ) -> List[Dict[str, Any]]:
        if self.sam_box_predictor is None:
            return []
        try:
            import torch
        except ImportError:
            return []
        x1, y1, x2, y2 = roi_bbox
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return []
        self.sam_box_predictor.set_image(image)
        box = np.array([x1, y1, x2, y2])
        masks, scores, logits = self.sam_box_predictor.predict(
            box=box,
            multimask_output=True,
        )
        results: List[Dict[str, Any]] = []
        total_area = float(h * w)
        for i, (mask, score) in enumerate(zip(masks, scores)):
            ys, xs = np.where(mask)
            if len(xs) == 0:
                continue
            mx1, mx2 = int(xs.min()), int(xs.max())
            my1, my2 = int(ys.min()), int(ys.max())
            area = float(mask.sum())
            results.append({
                "bbox": [mx1, my1, mx2, my2],
                "area": area,
                "area_ratio": round(area / total_area, 4),
                "centroid": [int((mx1 + mx2) / 2), int((my1 + my2) / 2)],
                "stability_score": float(score),
                "predicted_iou": float(score),
                "mask": mask,
            })
        results.sort(key=lambda r: r["stability_score"], reverse=True)
        return results

    def _sam_segment_blessing_options(
        self, image: np.ndarray, panel_roi: List[int],
    ) -> List[Dict[str, Any]]:
        if self.sam_box_predictor is None:
            return []
        x1, y1, x2, y2 = panel_roi
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        panel_h = y2 - y1
        if panel_h <= 0 or x2 <= x1:
            return []
        row_h = panel_h / 3
        options: List[Dict[str, Any]] = []
        self.sam_box_predictor.set_image(image)
        for idx in range(3):
            ry1 = int(y1 + idx * row_h)
            ry2 = int(y1 + (idx + 1) * row_h)
            box = np.array([x1, ry1, x2, ry2])
            masks, scores, _ = self.sam_box_predictor.predict(
                box=box,
                multimask_output=True,
            )
            best_idx = int(np.argmax(scores))
            mask = masks[best_idx]
            score = float(scores[best_idx])
            ys, xs = np.where(mask)
            if len(xs) == 0:
                continue
            mx1, mx2 = int(xs.min()), int(xs.max())
            my1, my2 = int(ys.min()), int(ys.max())
            area = float(mask.sum())
            total_area = float(h * w)
            options.append({
                "id": f"blessing_{idx + 1}",
                "name": f"blessing_{idx + 1}",
                "index": idx,
                "bbox": [mx1, my1, mx2, my2],
                "centroid": [int((mx1 + mx2) / 2), int((my1 + my2) / 2)],
                "confidence": round(score, 2),
                "area_ratio": round(area / total_area, 4),
                "source": "sam_box",
            })
            logging.info(
                "  SAM-box blessing_%d: bbox=[%d,%d,%d,%d] score=%.3f",
                idx + 1, mx1, my1, mx2, my2, score,
            )
        return options

    def _sam_segment_continue_button(
        self, image: np.ndarray, continue_roi: List[int],
    ) -> Optional[Dict[str, Any]]:
        if self.sam_box_predictor is None:
            return None
        try:
            import torch
        except ImportError:
            return None
        x1, y1, x2, y2 = continue_roi
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        self.sam_box_predictor.set_image(image)
        box = np.array([x1, y1, x2, y2])
        masks, scores, _ = self.sam_box_predictor.predict(
            box=box,
            multimask_output=True,
        )
        best_idx = int(np.argmax(scores))
        mask = masks[best_idx]
        score = float(scores[best_idx])
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        mx1, mx2 = int(xs.min()), int(xs.max())
        my1, my2 = int(ys.min()), int(ys.max())
        logging.info(
            "  SAM-box continue: bbox=[%d,%d,%d,%d] score=%.3f",
            mx1, my1, mx2, my2, score,
        )
        return {
            "name": "continue",
            "bbox": [mx1, my1, mx2, my2],
            "centroid": [int((mx1 + mx2) / 2), int((my1 + my2) / 2)],
            "confidence": round(score, 2),
            "source": "sam_box",
        }

    def _find_blessing_options_in_sam(
        self, objects: List[Dict[str, Any]], width: int, height: int,
    ) -> List[Dict[str, Any]]:
        options: List[Dict[str, Any]] = []
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cy = (y1 + y2) / 2 / height
            area_ratio = obj.get("area_ratio", 0)
            if 0.35 < cy < 0.75 and 0.05 < area_ratio < 0.20:
                logging.info("  SAM-blessing候选: bbox=[%d,%d,%d,%d] cy=%.3f area_ratio=%.4f", x1, y1, x2, y2, cy, area_ratio)
                options.append({
                    "name": f"blessing_{len(options) + 1}",
                    "bbox": obj["bbox"],
                    "centroid": obj["centroid"],
                    "confidence": round(obj.get("stability_score", 0.5), 2),
                    "source": "sam",
                })
        options.sort(key=lambda o: o["bbox"][0])
        logging.info("  SAM-blessing: 找到 %d 个祝福选项", len(options))
        return options

    def _find_continue_button_in_sam(
        self, objects: List[Dict[str, Any]], width: int, height: int,
    ) -> Optional[Dict[str, Any]]:
        best = None
        best_score = 0.0
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cy = (y1 + y2) / 2 / height
            cx = (x1 + x2) / 2 / width
            area_ratio = obj.get("area_ratio", 0)
            if cy > 0.85 and 0.20 < cx < 0.80 and 0.01 < area_ratio < 0.10:
                score = obj.get("stability_score", 0.5) * obj.get("predicted_iou", 0.5)
                logging.info("  SAM-continue候选: bbox=[%d,%d,%d,%d] cy=%.3f cx=%.3f area_ratio=%.4f score=%.3f", x1, y1, x2, y2, cy, cx, area_ratio, score)
                if score > best_score:
                    best_score = score
                    best = obj
        if best:
            logging.info("  SAM-continue选中: bbox=%s score=%.3f", best["bbox"], best_score)
        else:
            logging.info("  SAM-continue: 未找到符合条件的对象 (需要cy>0.85, 0.20<cx<0.80, 0.01<area<0.10)")
        return best

    def _find_cards_in_sam(
        self, objects: List[Dict[str, Any]], width: int, height: int,
    ) -> List[Dict[str, Any]]:
        cards: List[Dict[str, Any]] = []
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cy = (y1 + y2) / 2 / height
            area_ratio = obj.get("area_ratio", 0)
            if cy > 0.75 and 0.005 < area_ratio < 0.06:
                template = self.CARD_TEMPLATES[len(cards) % len(self.CARD_TEMPLATES)]
                cards.append({
                    "name": template["name"],
                    "bbox": obj["bbox"],
                    "centroid": obj["centroid"],
                    "cost": template["cost"],
                    "type": template["type"],
                    "confidence": round(obj.get("stability_score", 0.5), 2),
                    "source": "sam",
                })
        cards.sort(key=lambda c: c["bbox"][0])
        return cards

    def _find_enemies_in_sam(
        self, objects: List[Dict[str, Any]], width: int, height: int,
    ) -> List[Dict[str, Any]]:
        enemies: List[Dict[str, Any]] = []
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cy = (y1 + y2) / 2 / height
            cx = (x1 + x2) / 2 / width
            area_ratio = obj.get("area_ratio", 0)
            if 0.10 < cy < 0.65 and cx > 0.40 and 0.03 < area_ratio < 0.25:
                enemies.append({
                    "id": f"enemy_{len(enemies) + 1}",
                    "name": "Unknown Enemy",
                    "bbox": obj["bbox"],
                    "centroid": obj["centroid"],
                    "hp": None,
                    "intent": "unknown",
                    "confidence": round(obj.get("stability_score", 0.5), 2),
                    "source": "sam",
                })
        return enemies

    def _find_map_nodes_in_sam(
        self, objects: List[Dict[str, Any]], width: int, height: int,
    ) -> List[Dict[str, Any]]:
        nodes: List[Dict[str, Any]] = []
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cy = (y1 + y2) / 2 / height
            area_ratio = obj.get("area_ratio", 0)
            if 0.08 < cy < 0.80 and 0.002 < area_ratio < 0.02:
                nodes.append({
                    "name": f"map_node_{len(nodes) + 1}",
                    "bbox": obj["bbox"],
                    "centroid": obj["centroid"],
                    "confidence": round(obj.get("stability_score", 0.5), 2),
                    "source": "sam",
                })
        return nodes