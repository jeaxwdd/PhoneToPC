"""People analysis without a picture: what poses mean, and the datagram the phone reads.
py -3.12 tests/test_people.py     (the same datagram is checked in android-jvm/JvmChecks.kt)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import people as p  # noqa: E402


def body(**moved):
    """A person standing upright, seen from the front (their left is right in the picture)."""
    at = {"NOSE": (50, 10), "L_EYE": (53, 8), "R_EYE": (47, 8), "L_EAR": (57, 10), "R_EAR": (43, 10),
          "L_SH": (65, 25), "R_SH": (35, 25), "L_EL": (70, 42), "R_EL": (30, 42), "L_WR": (70, 58), "R_WR": (30, 58),
          "L_HIP": (60, 60), "R_HIP": (40, 60), "L_KN": (60, 85), "R_KN": (40, 85), "L_AN": (60, 108), "R_AN": (40, 108)}
    at.update(moved)
    k = np.zeros((17, 3), np.float32)
    for name, xy in at.items():
        if xy:
            k[getattr(p, name)] = (*xy, 0.9)
    return k


assert p.posture(body()) == "standing"
assert p.posture(body(L_KN=(62, 64), R_KN=(38, 64), L_AN=(62, 88), R_AN=(38, 88))) == "sitting"
assert p.posture(body(L_SH=(95, 60), R_SH=(95, 70), L_HIP=(55, 62), R_HIP=(55, 72))) == "lying"
assert p.facing(body()) == "front"
assert p.facing(body(NOSE=None, L_SH=(35, 25), R_SH=(65, 25))) == "back"
assert p.facing(body(L_SH=(51, 25), R_SH=(49, 25), NOSE=(40, 10))) == "left"

# The bottle in the hand is held, the one on the table behind is not; the bag on the back is worn.
who = p.Person(7, (20, 0, 80, 110), body())
held, worn = p.sort_items([("bottle", .8, (66, 55, 74, 75)), ("cup", .9, (30, 5, 36, 10)),
                           ("backpack", .7, (38, 25, 62, 58)), ("glasses", .7, (45, 6, 55, 10))], who)
assert set(held) == {"bottle"} and set(worn) == {"backpack", "glasses"}, (held, worn)

who.tags, who.metres = [0, 64 + 26, 128, 192, 208 + 7], 3.2
small = p.pack(5, 70000, who)
assert len(small) == 15 + 5 + 51 + 2, len(small)
who.face = np.stack([np.linspace(40, 60, 478), np.linspace(2, 22, 478)], 1)
who.hands = [np.stack([np.linspace(64, 76, 21), np.linspace(58, 70, 21)], 1)] * 2
full = p.pack(5, 70000, who)
who.tags = [0] * 60
assert len(p.pack(5, 1, who)) < 1240 - 28                 # fits in the tunnel, encrypted
if "--hex" in sys.argv:
    print(full.hex())
else:
    print("ALL PEOPLE TESTS PASSED")
