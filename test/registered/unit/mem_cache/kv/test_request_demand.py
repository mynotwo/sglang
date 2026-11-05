"""A request's demand: the window a chunked request keeps beside its next
chunk, whatever its cached prefix already holds, and the chunk grid
admission searches."""

import unittest

from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    chunk_granule,
    demand_inputs,
    largest_fitting_chunk,
    smallest_admissible_chunk,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 128
WINDOW = 4096
CHUNK = 1024
PROMPT = 8192


def _window_demand(cached_tokens, *, continuation=False):
    """The window tokens admission prices for the rest of a PROMPT-token
    prompt behind a ``cached_tokens`` prefix, in chunks of CHUNK."""
    return (
        demand_inputs(
            DemandPurpose.ADMIT,
            PROMPT,
            1,
            windows={"swa": WINDOW},
            page_size=PAGE,
            chunk_limit=CHUNK,
            cached_tokens=cached_tokens,
            continuation=continuation,
        )
        .demand()
        .window_tokens["swa"]
    )


class TestChunkedWindowDemand(CustomTestCase):
    """Before its last chunk a request holds the window ending at its last
    row and takes the next chunk beside it; of that window, its cached
    prefix already holds up to a window of rows."""

    def test_no_prefix_takes_the_whole_window_beside_the_chunk(self):
        self.assertEqual(_window_demand(0), WINDOW + CHUNK + PAGE)

    def test_a_short_prefix_takes_the_rest_of_the_window(self):
        # A one-page prefix holds one page of the window; the later chunks
        # still keep a whole window beside the next chunk.
        self.assertEqual(_window_demand(PAGE), WINDOW - PAGE + CHUNK + PAGE)

    def test_a_whole_window_prefix_leaves_the_chunk(self):
        # The window is held already: the per-pass estimate, which a later
        # chunk is priced at too, covers the chunk beside it.
        for cached in (WINDOW, 2 * WINDOW):
            with self.subTest(cached=cached):
                self.assertEqual(_window_demand(cached), WINDOW + PAGE)
                self.assertEqual(
                    _window_demand(cached),
                    _window_demand(cached, continuation=True),
                )

    def test_the_demand_covers_the_rows_a_later_chunk_takes(self):
        for cached in range(0, 2 * WINDOW + 1, PAGE):
            with self.subTest(cached=cached):
                held = min(WINDOW, cached)
                retained = min(WINDOW, cached + PROMPT - CHUNK)
                self.assertGreaterEqual(_window_demand(cached), retained - held + CHUNK)
                if cached:
                    self.assertLessEqual(
                        _window_demand(cached), _window_demand(cached - PAGE)
                    )


class TestChunkGrid(CustomTestCase):
    def test_the_smallest_chunk_is_on_the_grid(self):
        self.assertIsNone(smallest_admissible_chunk(None, 4))
        self.assertEqual(smallest_admissible_chunk(16, 4), 4)
        self.assertEqual(smallest_admissible_chunk(64, 4, 6), 12)
        self.assertEqual(smallest_admissible_chunk(384, 128, 192), 384)

    def test_a_limit_below_the_grid_admits_no_chunk(self):
        # lcm(128, 192) = 384: no positive chunk of the grid fits in 256,
        # as the search over that grid finds none either.
        granule = chunk_granule(128, 192)
        self.assertEqual(smallest_admissible_chunk(256, 128, 192), 0)
        self.assertEqual(largest_fitting_chunk(lambda _: True, 256, granule), 0)
        self.assertEqual(smallest_admissible_chunk(8, 4, 64), 0)


if __name__ == "__main__":
    unittest.main()
