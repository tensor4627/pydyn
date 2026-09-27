"""Frozen global candidate sort for regression and paired benchmarks only."""
from contextlib import contextmanager


def global_candidate_sort(i, j, images, n, maximum):
    import cupy as cp
    if i.size:
        order = cp.lexsort(cp.stack((images[:, 2], images[:, 1], images[:, 0], j, i)))
        i, j, images = i[order], j[order], images[order]
    return i, j, images, None


@contextmanager
def candidate_sort_path(path):
    from pydyn.neighbors import verlet_cuda_neighbor as module
    if path not in ('rows', 'global'):
        raise ValueError('unknown candidate sort path')
    original = module.sort_candidate_rows
    try:
        if path == 'global':
            module.sort_candidate_rows = global_candidate_sort
        yield
    finally:
        module.sort_candidate_rows = original
