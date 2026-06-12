import unittest

from model.bs import bsm_price
from model.implied_vol import implied_volatility


class TestImpliedVol(unittest.TestCase):
    def test_round_trip(self):
        args = ("put", 0.882, 0.90, 30 / 365, 0.018, 0.0)
        price = bsm_price(*args, sigma=0.31)
        iv = implied_volatility(args[0], price, *args[1:])
        self.assertIsNotNone(iv)
        self.assertAlmostEqual(iv, 0.31, places=4)

    def test_reject_below_intrinsic(self):
        iv = implied_volatility("put", 0.001, 0.882, 0.90, 30 / 365, 0.018, 0.0)
        self.assertIsNone(iv)


if __name__ == "__main__":
    unittest.main()
