import os
import pickle
from pathlib import Path
import random

import lz4.frame
import numpy as np
import torch
from torch import nn

from plot_utils import Bunch, auto_log


MODEL_DIR = Path(__file__).resolve().parent / 'models'

available_activations = torch.nn.modules.activation.__all__
activation_name_lut = {n.lower(): getattr(torch.nn.modules.activation, n) for n in available_activations}


'''
v3.3 - Added transfer learning columns for filtration
'''


X_COLS = ['LAP', 'MMT', 'CMC', 'CNF', 'SLK',
          'AGR', 'ALG', 'CAR', 'CHS', 'PEC', 'PUL', 'STA', 'GEL', 'GLU', 'ZIN',
          'GLY', 'FFA', 'LAC', 'LEV', 'PHA', 'SRB', 'SUA', 'XYL',
          'M_Casting', 'M_Filtration'
         ]

TARGET_Y_COLS = {
    'grade': ['Detachability', 'FlatnessUni', 'Feasibility'],
    'tensile': ['TensileStress', 'TensileStrain', 'TensileModulusLog10', 'TensileToughnessMean100n90'],
    'optical': ['TransVis', 'TransIR', 'TransUV'],
    'fire': ['FireRR'],
}

TARGET_Y_SCALES = {
    #        ['Detachability', 'FlatnessUni', 'Feasibility'],
    'grade': [            1.0,           1.0,           1.0],

    #          ['TensileStress', 'TensileStrain', 'TensileModulusLog10', 'TensileToughnessMean100n90'],
    'tensile': [100.0, 4.1940503875969,     3.317064295388856,            10.],

    #          ['TransVis', 'TransIR', 'TransUV'],
    'optical': [100.0, 100.0, 100.0],

    #       ['FireRR'],
    'fire': [     1.0],
}


def sort_dict(d, **kwargs):
    return {k: d[k] for k in sorted(d.keys(), **kwargs)}


class BunchWithDefaults(Bunch):
    _DEFAULTS = {}
    _EXCLUDE_FROM_HASH = []
    _REJECT_NOT_IN_DEFAULT = False

    def __init__(self, *args,
                 defaults=None,
                 exclude_from_hash=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if defaults:
            self._DEFAULTS.update(defaults)
        if exclude_from_hash:
            self._EXCLUDE_FROM_HASH.extend(exclude_from_hash)

    def get_content(self, reduce_default=True, sort_keys=True, for_hash=False):
        content = Bunch()
        for k, v in self.items():
            if k.startswith('_'): continue
            if reduce_default and k in self._DEFAULTS and self._DEFAULTS.get(k) == v:
                continue
            if for_hash and k in self._EXCLUDE_FROM_HASH:
                continue
            content[k] = v

        if sort_keys:
            content = Bunch(**sort_dict(content))

        return content

    def get_all(self):
        content = Bunch(**self._DEFAULTS)
        content.update(self.get_content())
        return content

    def __getattr__(self, key):
        if key in self:
            return self[key]
        elif key in self._DEFAULTS:
            return self._DEFAULTS[key]
        else:
            raise AttributeError(key)

    def __setitem__(self, key, value):
        if self._REJECT_NOT_IN_DEFAULT and key not in self._DEFAULTS:
            return
        dict.__setitem__(self, key, value)

    def update(self, *args, **kwargs) -> None:
        for k, v in dict(*args, **kwargs).items():
            if self._REJECT_NOT_IN_DEFAULT and k not in self._DEFAULTS:
                continue
            self[k] = v


class ModelConfig(BunchWithDefaults):
    _DEFAULTS = dict(
        encoder__hidden_layers=12,
        encoder__hidden_base=2.0,
        encoder__hidden_scale='linear',
        encoder__n_output=8,
        encoder__act_hidden='tanh',
        encoder__act_output='tanh',
        encoder__weight_init='none',
        encoder__input_dropout=0.0,
        encoder__output_dropout=0.0,
        encoder__hidden_dropout=0.0,

        grade__hidden_layers=4,
        grade__hidden_base=2.0,
        grade__hidden_scale='linear',
        grade__n_output=len(TARGET_Y_COLS['grade']),
        grade__act_hidden='tanh',
        grade__act_output='sigmoid',
        grade__weight_init='none',
        grade__input_dropout=0.0,
        grade__output_dropout=0.0,
        grade__hidden_dropout=0.0,

        tensile__hidden_layers=4,
        tensile__hidden_base=2.0,
        tensile__hidden_scale='linear',
        tensile__n_output=len(TARGET_Y_COLS['tensile']),
        tensile__act_hidden='tanh',
        tensile__act_output='softplus',
        tensile__weight_init='none',
        tensile__input_dropout=0.0,
        tensile__output_dropout=0.0,
        tensile__hidden_dropout=0.0,

        optical__hidden_layers=4,
        optical__hidden_base=2.0,
        optical__hidden_scale='linear',
        optical__n_output=len(TARGET_Y_COLS['optical']),
        optical__act_hidden='tanh',
        optical__act_output='sigmoid',
        optical__weight_init='none',
        optical__input_dropout=0.0,
        optical__output_dropout=0.0,
        optical__hidden_dropout=0.0,

        fire__hidden_layers=4,
        fire__hidden_base=2.0,
        fire__hidden_scale='linear',
        fire__n_output=len(TARGET_Y_COLS['fire']),
        fire__act_hidden='tanh',
        fire__act_output='sigmoid',
        fire__weight_init='none',
        fire__input_dropout=0.0,
        fire__output_dropout=0.0,
        fire__hidden_dropout=0.0,
        random_seed=0,
        dtype_str='float64',
    )
    _REJECT_NOT_IN_DEFAULT = True


def get_activation(name):
    if callable(name):
        return name
    elif name.lower() in activation_name_lut:
        return activation_name_lut[name.lower()]
    elif name == 'identity':
        return nn.Identity
    else:
        raise ValueError()


class ANNModel(nn.Module):
    def __init__(self, hidden_layer_sizes=(100,), input_dim=3,
                 activation='relu', output_activation='relu',
                 name=None, dtype=torch.float64, weight_init=None,
                 input_dropout=0.0, output_dropout=0.0, hidden_dropout=0.0,
                 ):
        super().__init__()
        self.name = name
        self.dtype = dtype

        _last_dim = input_dim
        self.layers = nn.ModuleDict()

        if input_dropout:
            self.layers['inp_dropout'] = nn.Dropout(input_dropout)

        for i, dim in enumerate(hidden_layer_sizes, 1):
            layer_name = f'fc{i}'
            layer = nn.Linear(_last_dim, dim, dtype=self.dtype)
            if weight_init is not None and weight_init != 'none':
                getattr(torch.nn.init, weight_init)(layer.weight)
                torch.nn.init.zeros_(layer.bias)
            self.layers[layer_name] = layer

            _last_dim = dim

            act_module = None
            if i != len(hidden_layer_sizes):
                if activation and activation != 'none':
                    act_module = get_activation(activation)
            else:
                if output_activation and output_activation != 'none':
                    act_module = get_activation(output_activation)

            if act_module:
                layer_name = f'fc{i}_act'
                layer = act_module()
                self.layers[layer_name] = layer

            if hidden_dropout and (i != len(hidden_layer_sizes)):
                self.layers[f'fc{i}_dropout'] = nn.Dropout(hidden_dropout)

        if output_dropout:
            self.layers[f'out_dropout'] = nn.Dropout(output_dropout)

    def forward(self, x, return_after=None):
        for name, l in self.layers.items():
            x = l(x)
            if name == return_after:
                break
        return x


class StackedModel(nn.Module):
    def __init__(self, models, stack_rules, name=None):
        super().__init__()
        self.name = name
        self.models = nn.ModuleDict(models)
        self.stack_rules = stack_rules

    def _forward_by_rule(self, x, rule, **kwargs):
        for r in rule:
            x = self.models[r](x, **kwargs)
        return x

    def forward(self, x, output_name, **kwargs):
        return self._forward_by_rule(x, self.stack_rules[output_name], **kwargs)

    def forward_all(self, x, return_df=False, **kwargs):
        output = {}
        for output_name, rule in self.stack_rules.items():
            output[output_name] = self._forward_by_rule(x, rule, **kwargs)

        return output

    def predict(self, *args, **kwargs):
        with torch.no_grad():
            return self.forward(*args, **kwargs)

    def predict_all(self, *args, **kwargs):
        with torch.no_grad():
            return self.forward_all(*args, **kwargs)


def build_model(dtype=torch.float64, model_name='model', random_seed=0, **kwargs):
    torch.manual_seed(random_seed)
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.use_deterministic_algorithms(True)

    models = dict()

    for part in ['encoder'] + list(TARGET_Y_COLS.keys()):

        part_params = Bunch(**{k[len(f'{part}__'):]: v for k, v in kwargs.items() if k.startswith(f'{part}__')})

        if part_params.hidden_scale == 'power':
            hidden_layer_sizes = [round(part_params.hidden_base ** i * part_params.n_output) for i in
                                  reversed(range(part_params.hidden_layers + 1))]
        elif part_params.hidden_scale == 'linear':
            hidden_layer_sizes = [round(part_params.hidden_base * i + part_params.n_output) for i in
                                  reversed(range(part_params.hidden_layers + 1))]
        elif part_params.hidden_scale.startswith('log_'):
            log_base = float(part_params.hidden_scale.split('_')[1])

            if log_base >= 1:
                b = (-log_base + log_base ** (part_params.hidden_base / part_params.n_output)) / part_params.hidden_layers
            else:
                b = (-log_base + log_base ** (part_params.hidden_base / part_params.n_output)) / (part_params.hidden_layers - 1)

            hidden_layer_sizes = [round(part_params.hidden_base)] + [round(part_params.n_output * np.emath.logn(log_base, log_base + b * i)) for i in reversed(range(part_params.hidden_layers - 1))]
        else:
            raise ValueError(part_params.hidden_scale)
        auto_log(f'hidden_layer_sizes = {hidden_layer_sizes}', level='debug')
        models[part] = ANNModel(hidden_layer_sizes=hidden_layer_sizes,
                                input_dim=len(X_COLS) if part == 'encoder' else kwargs['encoder__n_output'], name=part,
                                activation=part_params.act_hidden,
                                output_activation=part_params.act_output,
                                weight_init=part_params.weight_init,
                                input_dropout=part_params.input_dropout,
                                output_dropout=part_params.output_dropout,
                                hidden_dropout=part_params.hidden_dropout,
                                dtype=dtype)

    rules = dict()
    rules.update({'encoder': ('encoder',)})
    rules.update({p: ('encoder', p) for p in TARGET_Y_COLS.keys()})
    rules.update({'_' + p: (p,) for p in TARGET_Y_COLS.keys()})

    model = StackedModel(models, rules, name=model_name)
    return model


def find_model_path(model_tag):
    matches = list(MODEL_DIR.glob(f'**/{model_tag}'))
    if len(matches) == 1:
        return os.path.relpath(matches[0], MODEL_DIR)
    else:
        return None


def find_all_checkpoints(path):
    return sorted([int(os.path.basename(p).split('.')[1].split('_')[1]) for p in Path(path).glob('model.ckpt_*.pt.lz4')])


def find_last_checkpoint(path, filter_fn=None):
    cps = find_all_checkpoints(path)

    if filter_fn:
        cps = [c for c in cps if filter_fn(c, all_cps=cps)]

    if len(cps):
        return cps[-1]
    else:
        return None


class _StandaloneUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'matal.utils.bunch' and name == 'Bunch':
            return Bunch
        return super().find_class(module, name)


def load_params(model_tag):
    path = find_model_path(model_tag)
    if path is None:
        return None

    with open(MODEL_DIR / path / f'{model_tag}.param.pk', 'rb') as f:
        param = _StandaloneUnpickler(f).load()

    return param


def load_model(model_tag, checkpoint='final'):
    path = find_model_path(model_tag)
    if path is None:
        return None

    param = load_params(model_tag)
    model_config = ModelConfig(**param['model_params'])
    model = build_model(model_name=model_tag, **model_config.get_all())

    if checkpoint == 'final':
        fn = f'{model_tag}.model.pt.lz4'
    elif checkpoint == 'last':
        fn = f'model.ckpt_{find_last_checkpoint(MODEL_DIR / path)}.pt.lz4'
    else:
        fn = f'model.ckpt_{checkpoint}.pt.lz4'
    with lz4.frame.open(MODEL_DIR / path / fn, 'rb') as f:
        model.load_state_dict(torch.load(f))
    model.eval()
    return model
