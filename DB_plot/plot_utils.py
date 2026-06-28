import inspect
import logging
import os
import sys

import numpy as np
import scipy


class Bunch(dict):
    """Container object exposing keys as attributes.

    Bunch objects are sometimes used as an output for functions and methods.
    They extend dictionaries by enabling values to be accessed by key,
    `bunch["value_key"]`, or by an attribute, `bunch.value_key`.

    Examples
    --------
    >>> b = Bunch(a=1, b=2)
    >>> b['b']
    2
    >>> b.b
    2
    >>> b.a = 3
    >>> b['a']
    3
    >>> b.c = 6
    >>> b['c']
    6
    """

    def __init__(self, *args, **kwargs):
        super().__init__(kwargs)

    def __setattr__(self, key, value):
        self[key] = value

    def __dir__(self):
        return self.keys()

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setstate__(self, state):
        # Bunch pickles generated with scikit-learn 0.16.* have an non
        # empty __dict__. This causes a surprising behaviour when
        # loading these pickles scikit-learn 0.17: reading bunch.key
        # uses __dict__ but assigning to bunch.key use __setattr__ and
        # only changes bunch['key']. More details can be found at:
        # https://github.com/scikit-learn/scikit-learn/issues/6196.
        # Overriding __setstate__ to be a noop has the effect of
        # ignoring the pickled __dict__
        pass


class SingleLevelFilter(logging.Filter):
    def __init__(self, passlevel, reject):
        super().__init__()
        self.passlevel = passlevel
        self.reject = reject

    def filter(self, record):
        if self.reject:
            return record.levelno != self.passlevel
        else:
            return record.levelno == self.passlevel


# Ignore funcfile since it is not meaningful in Jupyter notebooks
# FORMAT = '%(asctime)-15s - %(levelname)s - [%(funcfile)s -> %(func)s] %(message)s'
_FORMAT = '%(asctime)-15s - %(levelname)s - [%(funcfile)s -> %(func)s] %(message)s'
_formatter = logging.Formatter(_FORMAT)
logging.basicConfig(level='INFO')
auto_logger = logging.getLogger('ProjAT')
auto_logger.propagate = False
auto_logger.handlers = []
_ch1 = logging.StreamHandler(sys.stdout)
_ch1.setLevel(logging.INFO)
_ch1.setFormatter(_formatter)
_f1 = SingleLevelFilter(logging.INFO, False)
_ch1.addFilter(_f1)

_ch2 = logging.StreamHandler(sys.stderr)
_ch2.setLevel(logging.WARNING)
_ch2.setFormatter(_formatter)

auto_logger.addHandler(_ch1)
auto_logger.addHandler(_ch2)


def auto_log(message, level='info'):
    assert level in ['debug', 'info', 'warning', 'error', 'critical']
    func = inspect.currentframe().f_back.f_code
    getattr(auto_logger, level)(message, extra={
        'func': func.co_name,
        'funcfile': os.path.basename(func.co_filename)
    })


def _ma_proxy(f):
    def proxy_f(a):
        if np.ma.isMaskedArray(a):
            new_a = np.copy(a)
            new_a.data = f(a.data)
            return new_a
        else:
            return f(a)
    return proxy_f


def inverse_density_scale(scatters, ax, n_bins=51, smooth_coeff=0.005, apply=True, on='xyz', target_shape='square', scale=1.0):
    interpolate_kw = dict(fill_value='extrapolate', kind='linear')

    all_scatter_pts = np.array([item for sc in scatters for item in sc.get_offsets().data])

    on_axis = []
    for axis in 'xyz':
        if axis not in on: continue
        if not hasattr(ax, f'set_{axis}scale'): continue
        on_axis.append(axis)

    hists, edges = {}, {}
    for col, axis in enumerate(on_axis):
        hist, bin_edges = np.histogram(all_scatter_pts[:,col], bins=n_bins, density=True)

        hist /= hist.sum()
        hist += smooth_coeff
        hist /= hist.sum()

        hists[axis] = hist
        edges[axis] = bin_edges

    funcs = {}
    for col, axis in enumerate(on_axis):
        if target_shape == 'square':
            f = scipy.interpolate.interp1d(edges[axis][:-1], np.cumsum(hists[axis]) * scale, **interpolate_kw)
            fr = scipy.interpolate.interp1d(np.cumsum(hists[axis]) * scale, edges[axis][:-1], **interpolate_kw)
        elif target_shape == 'sphere':
            pass
        else:
            raise ValueError(f'Unknown target_shape: {target_shape}')

        funcs[axis] = (_ma_proxy(f), _ma_proxy(fr))
        if apply:
            getattr(ax, f'set_{axis}scale')('function', functions=funcs[axis])

    return funcs
