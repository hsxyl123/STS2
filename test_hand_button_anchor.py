from BottomUpAgent.group_a.Hand import Hand


def _build_hand():
    return Hand(
        {
            "runtime": {"dry_run": True},
            "environment": {"window_name": "Demo"},
            "paths": {},
            "_project_root": ".",
        }
    )


def test_confirm_character_anchor_prefers_upper_body_of_button():
    hand = _build_hand()
    state_data = {
        "detected_regions": {
            "detected_buttons": [
                {"name": "confirm_character", "bbox": [1760, 740, 1910, 940]},
            ]
        }
    }

    x, y = hand._resolve_button_position({"button_name": "confirm_character"}, state_data)

    assert 1830 <= x <= 1845
    assert 805 <= y <= 810


def test_single_mode_anchor_keeps_left_upper_bias():
    hand = _build_hand()
    state_data = {
        "detected_regions": {
            "detected_buttons": [
                {"name": "single_mode", "bbox": [700, 600, 900, 760]},
            ]
        }
    }

    x, y = hand._resolve_button_position({"button_name": "single_mode"}, state_data)

    assert x == 780
    assert y == 657