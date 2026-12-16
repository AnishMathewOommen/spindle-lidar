# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Inputs at the edge: tiny bounds, empty or cut-off files, padding fields, files given by a bare name. Each of these used
to end in a crash of the process or in an obscure exception, or to lose points without a word.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spindle_lidar import api, formats, sweeps  # noqa: E402
from synthetic import kitti_like_sweep, write_kitti_bin  # noqa: E402


@pytest.fixture(scope='module')
def config_and_sweep():
    config = api.load_config('kitti_hdl64e')
    sweep = kitti_like_sweep(config['intensity']['histogram'], firings=200)
    return config, sweep


@pytest.mark.parametrize('bound', [1e-6, 1e-8, 1e-12])
def test_tiny_bound(config_and_sweep, bound):
    """ A bound far below the resolution of the ranges made the range coder write beyond its tables (a segfault). """
    config, sweep = config_and_sweep
    with pytest.warns(UserWarning, match='stored as it is'):
        data = api.encode(config, sweep, bound)
    decoded = api.decode(data)['points']
    assert np.array_equal(decoded, sweep['points'])          # The sweep is stored as it is: exact.


def test_bound_must_be_finite(config_and_sweep):
    config, sweep = config_and_sweep
    for bound in (0, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='bound'):
            api.encode(config, sweep, bound)


def test_cut_off_file(config_and_sweep):
    """ A Spindle file that is cut off is a ValueError, not an IndexError or a struct.error. """
    config, sweep = config_and_sweep
    data = api.encode(config, sweep, 0.02)
    for size in (5, 10, 20, 30):
        with pytest.raises(ValueError):
            api.decode(data[:size])


def test_ring_helpers_without_points():
    """ The laser index of no point or of one point (the sweep of an empty or a one-point file). """
    for function in (sweeps.rings_by_turns, sweeps.rings_by_elevation):
        for count in (0, 1):
            ring = function(np.ones((count, 3), dtype=np.float32))
            assert ring.shape == (count,)


def test_empty_sweep_file(config_and_sweep, tmp_path):
    """ An empty .bin file is a sweep without points. """
    config, _ = config_and_sweep
    path = str(tmp_path / 'empty.bin')
    open(path, 'wb').close()
    sweep = api.read_sweep(config, path)
    assert len(sweep['points']) == 0
    assert len(api.decode(api.encode(config, sweep))['points']) == 0


PCD_HEADER = ('VERSION .7\nFIELDS {fields}\nSIZE {sizes}\nTYPE {types}\nCOUNT {counts}\nWIDTH {n}\nHEIGHT 1\n'
              'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA {kind}\n')


def write_pcd_file(path, fields, columns, kind, n=None, cut=0):
    """ A PCD file of float32 fields; columns: one array per field. cut: bytes missing at the end. """
    n = len(columns[0]) if n is None else n
    header = PCD_HEADER.format(fields=' '.join(fields), sizes=' '.join('4' * len(fields)),
                               types=' '.join('F' * len(fields)), counts=' '.join('1' * len(fields)), n=n, kind=kind)
    if kind == 'ascii':
        body = ''.join(' '.join(str(float(c[i])) for c in columns) + '\n' for i in range(len(columns[0]))).encode()
    else:
        body = np.column_stack(columns).astype('<f4').tobytes()
    with open(path, 'wb') as f:
        f.write(header.encode() + body[:len(body) - cut])


@pytest.mark.parametrize('kind', ['ascii', 'binary'])
def test_pcd_padding_fields(tmp_path, kind):
    """ PCL writes padding as fields named '_', and several of them can be in one file. """
    path = str(tmp_path / 'padded.pcd')
    x, y, z, intensity, pad = np.arange(4.), np.arange(4.) + 10, np.arange(4.) + 20, np.full(4, 7.0), np.zeros(4)
    write_pcd_file(path, ['x', 'y', 'z', '_', 'intensity', '_'], [x, y, z, pad, intensity, pad], kind)
    fields, _ = formats.read_pcd(path)
    assert sorted(fields) == ['intensity', 'x', 'y', 'z']
    assert np.array_equal(fields['y'], y) and np.array_equal(fields['intensity'], intensity)


@pytest.mark.parametrize('kind', ['ascii', 'binary'])
def test_pcd_without_points(tmp_path, kind):
    path = str(tmp_path / 'empty.pcd')
    write_pcd_file(path, ['x', 'y', 'z'], [np.zeros(0)] * 3, kind)
    fields, _ = formats.read_pcd(path)
    assert sorted(fields) == ['x', 'y', 'z'] and all(len(v) == 0 for v in fields.values())


@pytest.mark.parametrize('kind', ['ascii', 'binary'])
def test_pcd_cut_off(tmp_path, kind):
    """ A file with fewer points than its header says is an error, not a smaller sweep. """
    path = str(tmp_path / 'cut.pcd')
    write_pcd_file(path, ['x', 'y', 'z'], [np.arange(5.)] * 3, kind, n=5, cut=14)
    with pytest.raises(ValueError, match='5 points'):
        formats.read_pcd(path)


def write_ply_file(path, kind, count, body=b''):
    header = 'ply\nformat {}\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nend_header\n'
    with open(path, 'wb') as f:
        f.write(header.format(kind + ' 1.0', count).encode() + body)


def test_ply_without_vertices_and_cut_off(tmp_path):
    path = str(tmp_path / 'a.ply')
    write_ply_file(path, 'ascii', 0)
    assert all(len(v) == 0 for v in formats.read_ply(path)[0].values())
    write_ply_file(path, 'ascii', 3, b'1 2 3\n4 5 6\n')
    with pytest.raises(ValueError, match='3 vertices'):
        formats.read_ply(path)
    write_ply_file(path, 'binary_little_endian', 3, np.arange(6, dtype='<f4').tobytes())
    with pytest.raises(ValueError, match='3 vertices'):
        formats.read_ply(path)


def test_fit_files_by_bare_name(config_and_sweep, tmp_path, monkeypatch):
    """ `cd folder; spindle fit *.bin` gives file names without a folder, and a missing file is a ValueError. """
    from spindle_lidar import describe
    config, _ = config_and_sweep
    for i in range(2):
        sweep = kitti_like_sweep(config['intensity']['histogram'], firings=100, seed=i)
        write_kitti_bin(sweep, str(tmp_path / '{}.bin'.format(i)))
    monkeypatch.chdir(tmp_path)
    found = describe.find_files(['0.bin', '1.bin'])
    assert found['root'] == '.' and found['extension'] == '.bin'
    with pytest.raises(ValueError, match='No file or folder'):
        describe.find_files(['missing.bin'])
    # A folder with [ ] in its name exists, although glob reads it as a pattern.
    folder = tmp_path / 'run[1]'
    folder.mkdir()
    write_kitti_bin(kitti_like_sweep(config['intensity']['histogram'], firings=100, seed=0), str(folder / '0.bin'))
    assert describe.find_files([str(folder / '0.bin')])['extension'] == '.bin'


def test_configuration_name():
    """ The name goes into every Spindle file as ASCII (one length byte) and into a file name. """
    api.check_name('my_lidar-2')
    for name in ('', 'lidar é', 'a/b', 'a\\b', 'x' * 256):
        with pytest.raises(ValueError, match='name of a configuration'):
            api.check_name(name)


def test_default_name_of_a_configuration(tmp_path, monkeypatch):
    """ The default name is that of the folder, also for '.', for the files in it and for a name with a space. """
    from spindle_lidar import fit
    folder = tmp_path / 'My Lidar'
    folder.mkdir()
    (folder / '0.bin').write_bytes(b'')
    monkeypatch.chdir(folder)
    assert fit.default_name('.') == 'my_lidar'
    assert fit.default_name('0.bin') == 'my_lidar'
    assert fit.default_name(str(folder / '*.bin')) == 'my_lidar'
    assert fit.default_name(str(folder)) == 'my_lidar'


def test_points_without_a_laser_column(config_and_sweep):
    """ The points of a sweep need x, y, z, intensity and the laser: a message, not an IndexError. """
    config, sweep = config_and_sweep
    for points in (sweep['points'][:, :4], sweep['points'][:, 0]):
        with pytest.raises(ValueError, match='x, y, z, intensity and laser'):
            api.encode(config, {'points': points}, 0.02)
