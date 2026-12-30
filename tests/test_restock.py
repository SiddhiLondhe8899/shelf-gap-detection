"""Edge cases for the restock list."""
from shelf import restock

PLAN = {"a.jpg": {"location": "Aisle 1, bay 1", "shelves": [
    {"shelf": 1, "y1": 0, "y2": 100, "sections": [{"x1": 0, "x2": 100, "product": "Tea"},
                                                  {"x1": 100, "x2": 200, "product": "Soap"}]}]}}


def gap(x1, x2, score=0.9):
    return {"label": "gap", "box": [x1, 40, x2, 100], "score": score}


def test_centre_on_a_section_border_goes_to_the_right_hand_section():
    assert restock({"a.jpg": [gap(80, 120)]}, PLAN) == ["Aisle 1, bay 1, shelf 1: 1 gap, restock Soap"]


def test_score_of_exactly_half_is_counted():
    assert len(restock({"a.jpg": [gap(10, 50, score=0.5)]}, PLAN)) == 1


def test_photo_with_no_detections_gives_no_lines():
    assert restock({}, PLAN) == []
