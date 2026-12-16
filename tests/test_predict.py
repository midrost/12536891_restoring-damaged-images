import numpy as np

from restoration.predict import GAP, LABEL_HEIGHT, ROW_LABEL_WIDTH, build_comparison_grid


def make_row(first_value: int) -> tuple[str, dict[str, np.ndarray]]:
    return (
        f"row {first_value}",
        {
            "damaged": np.full((16, 16, 3), first_value, dtype=np.uint8),
            "restored": np.full((16, 16, 3), first_value + 1, dtype=np.uint8),
        },
    )


def test_grid_has_one_column_per_panel_and_one_row_per_example():
    grid = build_comparison_grid([make_row(10), make_row(20), make_row(30)])

    assert grid.size == (ROW_LABEL_WIDTH + 2 * (16 + GAP), LABEL_HEIGHT + 3 * (16 + GAP))


def test_panels_are_placed_in_reading_order_and_separated_by_a_gap():
    pixels = np.array(build_comparison_grid([make_row(10), make_row(20)]))
    second_column = ROW_LABEL_WIDTH + 16 + GAP
    second_row = LABEL_HEIGHT + 16 + GAP

    assert pixels[LABEL_HEIGHT + 8, ROW_LABEL_WIDTH + 8].tolist() == [10, 10, 10]
    assert pixels[LABEL_HEIGHT + 8, second_column + 8].tolist() == [11, 11, 11]
    assert pixels[second_row + 8, ROW_LABEL_WIDTH + 8].tolist() == [20, 20, 20]
    assert pixels[LABEL_HEIGHT + 8, ROW_LABEL_WIDTH + 16 + GAP // 2].tolist() == [255, 255, 255]
