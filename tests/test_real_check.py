import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from real_check import locate  # noqa: E402

GOOD = ("I hereby impose a monetary penalty of ` 5,00,000/- (Rupees Five Lakh only) on the Noticee under section 15HA. "
        "The Noticee shall pay within 45 days.")


def test_reads_one_unambiguous_penalty():
    assert locate("Earlier the Noticee offered Rs. 1,00,000/-. " + GOOD)[1] == 500_000


@pytest.mark.parametrize("text", [
    "The SCN is disposed of without imposition of penalty.",
    GOOD.replace("Five Lakh", "Four Lakh"),                       # words and digits disagree
    GOOD + " " + GOOD,                                            # two imposing phrases
    GOOD + " A further amount of Rs. 2,00,000/- is payable.",     # may be a second penalty
    GOOD.replace(" (Rupees Five Lakh only)", ""),                 # nothing to check the digits against
    GOOD + " x" * 2000,                                           # outside the last 3,000 characters
])
def test_refuses_anything_doubtful(text):
    assert locate(text) is None
