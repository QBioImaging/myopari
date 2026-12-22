import numpy as np
import pytest

pytest.importorskip("qtpy")
from qtpy.QtGui import QGuiApplication  # noqa: E402

from myopari import _aha_plot  # noqa: E402

_app = QGuiApplication.instance() or QGuiApplication([])


def maps(n):
    values = np.linspace(-5.0, 50.0, 17)
    values[3] = np.nan  # a segment without value must not break the plot
    return [
        (f"map {i}", values, "%", _aha_plot.RED_GREEN, (0.0, 100.0), 1)
        for i in range(n)
    ]


@pytest.mark.parametrize("n, columns, rows", [(1, 1, 1), (3, 3, 1), (4, 3, 2)])
def test_polar_maps_are_laid_out_three_per_row(n, columns, rows):
    image = _aha_plot.render_polar_maps(maps(n), length_mm=72.3)
    cell = _aha_plot.POLAR_CELL
    assert image.width() == columns * cell.width()
    assert image.height() == rows * cell.height()


def test_colour_map_ends_and_clipping():
    stops = _aha_plot.RED_BLUE
    assert _aha_plot.stops_color(stops, 0.0) == (255, 0, 0)
    assert _aha_plot.stops_color(stops, 1.0) == (0, 0, 255)
    assert _aha_plot.stops_color(stops, 7.0) == (0, 0, 255)
    assert _aha_plot.stops_color(stops, -3.0) == (255, 0, 0)


def test_polar_map_specs_follow_the_report_of_a_series():
    ed = {"thickness": np.ones(17)}
    es = {"thickness": np.ones(17)}
    one = _aha_plot.polar_map_specs(ed)
    assert [s[0] for s in one] == ["Wall Thickness Polar Map (mm)"]
    four = _aha_plot.polar_map_specs(ed, es, np.zeros(17), np.zeros(17))
    assert [s[0] for s in four] == [
        "Wall Thickening Polar Map (%)",
        "Wall Motion Polar Map (mm)",
        "Wall Thickness Diastole Polar Map (mm)",
        "Wall Thickness Systole Polar Map (mm)",
    ]
