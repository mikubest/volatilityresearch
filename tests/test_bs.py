import unittest

from model.bs import bsm_greeks, bsm_price


class TestBlackScholes(unittest.TestCase):
    def test_call_put_parity(self):
        S, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.02, 0.0, 0.2
        call = bsm_price("call", S, K, T, r, q, sigma)
        put = bsm_price("put", S, K, T, r, q, sigma)
        self.assertAlmostEqual(call - put, S - K * 2.718281828459045 ** (-r * T), places=6)

    def test_put_delta_negative(self):
        greeks = bsm_greeks("put", 0.882, 0.90, 30 / 365, 0.018, 0.0, 0.30)
        self.assertLess(greeks.delta, 0)
        self.assertGreater(greeks.gamma, 0)
        self.assertGreater(greeks.vega, 0)


if __name__ == "__main__":
    unittest.main()
