def _image(width, height, lit_box=None):
    pixels = []
    for y in range(height):
        for x in range(width):
            lit = lit_box is not None and lit_box[0] <= x < lit_box[2] and lit_box[1] <= y < lit_box[3]
            value = 1.0 if lit else 0.0
            pixels.append((value, value, value, 1.0))
    return pixels


def test_identical_texture_diff_is_empty_and_returns_png():
    from renderdoc_mcp.texture_diff import spatial_texture_diff

    pixels = _image(4, 4, (1, 1, 3, 3))
    result = spatial_texture_diff(pixels, 4, 4, pixels, 4, 4)
    assert result["mismatch_pixel_count"] == 0
    assert result["mismatch_bounds"] is None
    assert result["heatmap_png"].startswith(b"\x89PNG\r\n\x1a\n")


def test_pixel_diff_reports_bounds_and_channel_differences():
    from renderdoc_mcp.texture_diff import spatial_texture_diff

    a = _image(3, 2)
    b = list(a)
    b[1] = (0.5, 0.25, 0.0, 1.0)
    result = spatial_texture_diff(a, 3, 2, b, 3, 2, tolerance=0.1)
    assert result["mismatch_pixel_count"] == 1
    assert result["mismatch_bounds"] == {"min_x": 1, "min_y": 0, "max_x": 1, "max_y": 0}
    assert result["channels"][0]["max_absolute_difference"] == 0.5
    assert result["channels"][1]["max_absolute_difference"] == 0.25
    assert result["channels"][2]["mismatch_pixel_count"] == 0


def test_alignment_hint_finds_translation():
    from renderdoc_mcp.texture_diff import spatial_texture_diff

    good = _image(16, 16, (3, 5, 7, 10))
    bad = _image(16, 16, (5, 5, 9, 10))
    hint = spatial_texture_diff(good, 16, 16, bad, 16, 16)["likely_transform"]
    assert hint["available"] is True
    assert abs(hint["translation_pixels"]["x"] - 2.0) < 0.1
    assert abs(hint["translation_pixels"]["y"]) < 0.1
    assert hint["confidence"] > 0.5


def test_heatmap_is_bounded_without_sampling_the_diff():
    from renderdoc_mcp.texture_diff import spatial_texture_diff

    a = _image(20, 10)
    b = _image(20, 10, (19, 9, 20, 10))
    result = spatial_texture_diff(a, 20, 10, b, 20, 10, heatmap_max_dimension=8)
    assert result["mismatch_pixel_count"] == 1
    assert result["heatmap_dimensions"] == {"width": 7, "height": 4, "source_pixel_step": 3}
