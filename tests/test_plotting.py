import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pytest

from shared_logic.visualization.plots import save_figure


def test_save_figure_creates_parent_and_closes(tmp_path):
    figure = plt.figure()
    path = tmp_path / 'nested' / 'plot.png'
    save_figure(figure, path, dpi=60)
    assert path.is_file()
    assert not plt.fignum_exists(figure.number)


def test_save_figure_closes_when_saving_fails(tmp_path, monkeypatch):
    figure = plt.figure()

    def fail(*args, **kwargs):
        raise OSError('save failed')

    monkeypatch.setattr(figure, 'savefig', fail)
    with pytest.raises(OSError, match='save failed'):
        save_figure(figure, tmp_path / 'plot.png')
    assert not plt.fignum_exists(figure.number)