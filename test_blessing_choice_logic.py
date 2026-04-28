from BottomUpAgent.group_a.Detector import Detector
from BottomUpAgent.group_b.Brain import Brain
from PIL import Image


def test_detector_blessing_boxes_stay_in_panel():
    detector = Detector({"environment": {}, "scene_match": {"enabled": False}})
    panel = [384, 816, 1612, 1176]
    options = detector._detect_blessing_options(panel)

    assert len(options) == 3
    assert [opt["id"] for opt in options] == ["blessing_1", "blessing_2", "blessing_3"]
    for opt in options:
        x1, y1, x2, y2 = opt["bbox"]
        assert panel[0] <= x1 < x2 <= panel[2]
        assert panel[1] <= y1 < y2 <= panel[3]


def test_brain_prefers_configured_blessing_order():
    brain = Brain({"runtime": {"enable_llm_assist": False, "blessing_choice_preference": [3, 1, 2]}})
    state_data = {
        "scene_type": "blessing_choice",
        "reward_options": [
            {"id": "blessing_1", "name": "blessing_1", "index": 0, "bbox": [1, 1, 2, 2], "confidence": 0.8},
            {"id": "blessing_2", "name": "blessing_2", "index": 1, "bbox": [3, 3, 4, 4], "confidence": 0.8},
            {"id": "blessing_3", "name": "blessing_3", "index": 2, "bbox": [5, 5, 6, 6], "confidence": 0.8},
        ],
    }

    action = brain.plan(task="Play", state_data=state_data, memory_summary={}, step_id=0)

    assert action["action_type"] == "choose_reward"
    assert action["target"]["id"] == "blessing_3"


def test_detector_blessing_continue_stage_uses_continue_bbox():
    detector = Detector({"environment": {}, "scene_match": {"enabled": False}})
    image = Image.new("RGB", (1920, 1200), color=(10, 10, 10))
    rois = detector._build_base_regions(width=1920, height=1200, offset_x=0, offset_y=0)

    detector._is_blessing_continue_state = lambda **_: True  # type: ignore
    payload = detector._detect_scene_specific_payload(image=image, rois=rois, scene_hint="blessing_choice")

    assert payload.get("continue_bbox") == rois["continue_button"]
    assert payload.get("reward_options") == []


if __name__ == "__main__":
    test_detector_blessing_boxes_stay_in_panel()
    test_brain_prefers_configured_blessing_order()
    test_detector_blessing_continue_stage_uses_continue_bbox()