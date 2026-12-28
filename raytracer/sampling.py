"""Owen-scrambled Sobol samples, shared by all backends.

Random numbers clump and leave gaps. The points of a Sobol sequence are spread evenly,
so the picture gets clean with fewer samples. Every random choice along a path takes one
2D point, and each kind of choice is numbered as a "pair":

  PAIR_PIXEL, PAIR_LENS                 position in the pixel, position in the lens
  PAIR_BOUNCE_BASE + bounce * PAIRS_PER_BOUNCE + one of
      PAIR_SCATTER                      new direction
      PAIR_LIGHT                        light triangle, and the point on the light
      PAIR_MATERIAL                     first number: glass, metal or matte;
                                        second number: Russian roulette

sample_pair() in each backend looks the point up in sobol_table(). For every pixel and pair
it shuffles the order of the points and Owen-scrambles their positions (Burley 2020,
"Practical Hash-based Owen Scrambling"). Both keep the even spread, but make pixels and
pairs independent of each other.

The scramble works from the lowest bit upwards, while the spread depends on the highest
bits first. So numbers must be bit-reversed before scrambling and reversed back after.
The table is stored already reversed.
"""
import numpy as np

PAIR_PIXEL       = 0
PAIR_LENS        = 1
PAIR_BOUNCE_BASE = 2
PAIRS_PER_BOUNCE = 3
PAIR_SCATTER     = 0   # offsets within a bounce
PAIR_LIGHT       = 1
PAIR_MATERIAL    = 2

# Russian roulette: a path that carries less light than this may stop early. It goes on with a
# chance of (light / ROULETTE_BELOW) and is brightened to match, so the average stays right.
# Higher is faster but grainier; 0.1 adds almost no grain.
ROULETTE_BELOW = 0.1


def sobol_table(spp: int) -> np.ndarray:
    """(n, 2) uint32: the first n Sobol points, bit-reversed. n is spp rounded up to a power of 2.

    Rows are in bit-reversed order too, which makes column 0 of row i the bit-reversed i.
    """
    bits = int(np.ceil(np.log2(spp)))
    index = np.arange(1 << bits, dtype=np.uint32)
    reversed_index, second = np.zeros_like(index), np.zeros_like(index)
    direction = np.uint32(1)
    for b in range(bits):
        used = (index >> np.uint32(b)) & np.uint32(1)
        reversed_index |= used << np.uint32(bits - 1 - b)
        # Second dimension: XOR of the direction numbers of the index bits that are set
        second ^= used * direction
        direction ^= direction << np.uint32(1)
    # The first dimension is the bit-reversed index, so stored reversed it is the index itself
    return np.stack([reversed_index, second[reversed_index]], axis=1)


def pixel_seed_map(height: int, width: int) -> np.ndarray:
    """(H, W) uint32: a different random scramble for every pixel, the same on every run."""
    return np.random.default_rng(0).integers(0, 2**32, size=(height, width), dtype=np.uint32)
