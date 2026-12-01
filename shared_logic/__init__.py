from .protocol import schedule as experiment_schedule

__all__ = [
    'MaskedPooling',
    'CosineClassifier',
    'timing_features',
    'experiment_schedule'
]


def __getattr__(name):
    if name in ('MaskedPooling', 'CosineClassifier'):
        from .biometrics import layers
        return getattr(layers, name)
    if name == 'timing_features':
        from .biometrics.features import timing_features
        return timing_features
    raise AttributeError(name)