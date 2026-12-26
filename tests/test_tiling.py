import numpy as np

from perceptra.tiling import Box, make_tiles, merge_boxes, to_frame


def test_tiles_cover_every_pixel_and_overlap():
    tiles = make_tiles(1920, 1080, size=800, overlap=0.25)
    seen = np.zeros((1080, 1920), int)
    for x1, y1, x2, y2 in tiles:
        assert x2 - x1 == 800 and y2 - y1 == 800
        seen[y1:y2, x1:x2] += 1
    assert seen.min() >= 1 and seen.max() >= 2


def test_frame_smaller_than_a_tile_gives_one_tile():
    assert make_tiles(640, 480, size=800, overlap=0.25) == [(0, 0, 640, 480)]


def test_tile_box_is_moved_to_frame_coordinates_and_cut_edges_are_marked():
    tile = (800, 0, 1600, 800)
    whole = to_frame(Box(10, 20, 50, 60, 0.9, "car"), tile, 1920, 1080)
    assert (whole.x1, whole.y1, whole.x2, whole.y2) == (810, 20, 850, 60)
    assert not whole.cut
    assert to_frame(Box(0, 20, 50, 60, 0.9, "car"), tile, 1920, 1080).cut
    # the top of this tile is the top of the frame, so nothing was cut there
    assert not to_frame(Box(10, 0, 50, 60, 0.9, "car"), tile, 1920, 1080).cut


def test_object_seen_in_two_tiles_is_kept_once():
    a = Box(100, 100, 200, 200, 0.8, "car")
    b = Box(102, 101, 201, 199, 0.7, "car")
    assert merge_boxes([a, b]) == [a]


def test_cut_fragment_gives_way_to_the_whole_object_even_with_higher_score():
    whole = Box(100, 100, 300, 200, 0.5, "car")
    piece = Box(100, 100, 180, 200, 0.9, "car", cut=True)
    assert merge_boxes([piece, whole]) == [whole]


def test_small_uncut_object_inside_a_large_box_survives():
    bus = Box(0, 0, 400, 400, 0.9, "car")
    car = Box(100, 100, 150, 150, 0.6, "car")
    assert set(merge_boxes([bus, car])) == {bus, car}


def test_neighbours_and_other_classes_survive():
    a = Box(0, 0, 50, 50, 0.9, "car")
    b = Box(60, 0, 110, 50, 0.8, "car")
    rider = Box(0, 0, 50, 35, 0.7, "person")
    assert set(merge_boxes([a, b, rider])) == {a, b, rider}


def test_one_object_with_two_names_keeps_the_better_name():
    car = Box(0, 0, 100, 50, 0.8, "car")
    van = Box(1, 0, 100, 50, 0.6, "van")
    assert merge_boxes([car, van]) == [car]
