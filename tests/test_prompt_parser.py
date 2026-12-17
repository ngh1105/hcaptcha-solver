from solver.vision.prompt_parser import parse_prompt


def test_parse_standard_binary_prompt():
    p = parse_prompt("Please click each image containing an airplane.")
    assert p.target == "airplane"
    assert p.base_noun == "airplane"
    assert p.slug == "airplane"
    assert any("airplane" in pos for pos in p.positive_prompts)
    assert any("without airplane" in neg for neg in p.negative_prompts)


def test_parse_plural_and_attribute_prompt():
    p = parse_prompt("Select all images with red buses")
    assert p.target == "red bus"
    assert p.base_noun == "bus"
    assert p.attributes == ["red"]
    assert p.slug == "red_bus"
    assert any("blue bus" in neg for neg in p.negative_prompts)


def test_parse_spatial_selector_prompt():
    p = parse_prompt("Please click on the smallest elephant")
    assert p.target == "elephant"
    assert p.spatial_selector == "smallest"


def test_parse_visual_match_and_drag_flags():
    p1 = parse_prompt("Please click on the matching object")
    assert p1.is_visual_match is True

    p2 = parse_prompt("Drag the puzzle piece to complete the image")
    assert p2.is_drag_puzzle is True

    p3 = parse_prompt("Select TWO objects that do not follow the pattern")
    assert p3.is_pattern_outlier is True

    p4 = parse_prompt("Select vehicles with the same number of wheels as the example")
    assert p4.is_visual_match is True

    p5 = parse_prompt("Click the FOUR matching shapes")
    assert p5.is_matching_cluster is True

    p6 = parse_prompt("Select the FOUR shapes that match")
    assert p6.is_matching_cluster is True
