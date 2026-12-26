from inspect import signature


def legacy_umap(factory, **parameters):
    if 'compatibility_layout' in signature(factory).parameters:
        parameters.setdefault('compatibility_layout', True)
    return factory(**parameters)
