import random
import sys
import threading
from types import SimpleNamespace

from e2e_devkit.maps.native import MAP_CACHE_SIZE, per_map


def test_per_map_is_safe_across_threads():
    """Threads reading more maps than the cache keeps never see a key evicted under them, and
    each gets the value of the map it asked for."""

    @per_map
    def build(data, kind):
        return data.lanelet_map, kind

    maps = [SimpleNamespace(lanelet_map=object()) for _ in range(3 * MAP_CACHE_SIZE)]
    errors = []

    def read(seed):
        rng = random.Random(seed)
        try:
            for _ in range(20_000):
                data = rng.choice(maps)
                assert build(data, 1) == (data.lanelet_map, 1)
        except Exception as error:
            errors.append(error)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads often, so a race shows
    try:
        threads = [threading.Thread(target=read, args=(seed,)) for seed in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert not errors, errors[:3]
