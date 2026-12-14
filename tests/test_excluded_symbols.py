from utils import scanner_engine as se


def test_unavailable_symbols_are_excluded_from_universe():
    assert {"DUMMYHEG", "BAGMANE"} <= se._EXCLUDED_SYMBOLS
    assert "BAGMANE" not in se.NIFTY500_SYMBOLS
    assert all(s not in se._EXCLUDED_SYMBOLS for s in se.NIFTY500_SYMBOLS)
