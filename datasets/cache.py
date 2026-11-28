import os


def cache_paths(data_dir, split):
    directory = os.path.join(data_dir, 'data_cache')
    return tuple(os.path.join(directory, f'hcstvg-{split}-{kind}-v2.cache')
                 for kind in ('input', 'anno'))
