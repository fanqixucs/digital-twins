"""Write extra hidden-style task packs (training/vlm/packs/x*.json) for goal-planner evaluation: washer over a
bore, bolt through a washer, washer onto a standing bolt, swapped sizes, negations, unusual wordings.

    python training/vlm/make_packs.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "packs"


def part(pid, kind, xy, jit=(0.05, 0.04), pose=None):
    sp = {"xy": list(xy), "jitter": list(jit), "yaw_deg": 0, "yaw_jitter_deg": 180}
    if pose:
        sp["pose"] = pose
    return {"id": pid, "part": kind, "spawn": sp}


LIE = {"lying": 3, "leaning": 1}
NUTP = {"lying": 3, "on_edge": 1}
TASKS = [
    dict(task_id="x01_washer_over_bore", description="M33 washer flat over bore_m30; M30 nut decoy.",
         instructions=["Place the washer over the hole that matches its size.", "Lay the washer flat over its matching hole.",
                       "Put the washer on top of the largest hole.", "Cover the 35 mm hole with the washer."],
         parts=[part("washer", "washer_m33", (0.62, -0.30)), part("nut", "nut_m30", (0.84, -0.20), pose=NUTP)],
         goals=[{"part": "washer", "seat": "bore_m30"}],
         decoys=[{"part": "nut", "not_in": ["hex_m24", "hex_m30", "hex_m36", "tray"]}],
         clutter=[{"part": "nut_m12"}], spawn_swap=True),
    dict(task_id="x02_bolt_through_washer", description="M33 washer over bore_m30, then the M24 bolt through it.",
         instructions=["Put the washer over the largest hole, then insert the bolt through the washer into that hole.",
                       "Lay the washer on the 35 mm hole and stand the bolt in the hole through the washer.",
                       "Insert the bolt into the biggest hole through the washer.",
                       "Place the washer over bore M30 and drop the bolt through it."],
         parts=[part("washer", "washer_m33", (0.60, -0.37), jit=(0.04, 0.03)), part("bolt", "bolt_m24x70", (0.84, -0.18), jit=(0.04, 0.03), pose=LIE)],
         goals=[{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"}],
         ordered=True, clutter=[{"part": "nut_m16"}]),
    dict(task_id="x03_m24_bolt_to_big_bore", description="Swapped size: M24 bolt into bore_m30; M16 decoy bolt.",
         instructions=["Put the M24 bolt in the largest hole.", "Insert the M24x70 bolt into the 35 mm hole.",
                       "Stand the longer bolt in the biggest hole.", "Place the larger bolt in the hole for M30 bolts."],
         parts=[part("bolt", "bolt_m24x70", (0.64, -0.38), jit=(0.04, 0.02), pose=LIE), part("small", "bolt_m16x50", (0.72, -0.13), jit=(0.04, 0.02), pose=LIE)],
         goals=[{"part": "bolt", "seat": "bore_m30"}],
         decoys=[{"part": "small", "not_in": ["bore_m16", "bore_m24", "bore_m30", "tray"]}], spawn_swap=True),
    dict(task_id="x04_small_nut_big_pocket", description="Swapped size: M24 nut into hex_m36; M30 nut decoy.",
         instructions=["Put the smaller nut in the biggest hex pocket.", "Seat the M24 nut in the M36 pocket.",
                       "Drop the little nut into the largest hex recess.", "Place the smaller nut in the 60 mm pocket."],
         parts=[part("nut", "nut_m24", (0.60, -0.30), pose=NUTP), part("other", "nut_m30", (0.82, -0.26), pose=NUTP)],
         goals=[{"part": "nut", "seat": "hex_m36"}],
         decoys=[{"part": "other", "not_in": ["hex_m24", "hex_m30", "hex_m36", "tray"]}], spawn_swap=True),
    dict(task_id="x05_bolt_leave_nuts", description="Negation: bolt to tray, the two nuts stay.",
         instructions=["Put the bolt in the tray and leave the nuts where they are.",
                       "Move only the bolt into the tray; do not touch the nuts.",
                       "Tray the bolt. Leave both nuts alone.", "Everything stays except the bolt, which goes into the tray."],
         parts=[part("bolt", "bolt_m16x50", (0.72, -0.34), jit=(0.03, 0.03), pose=LIE), part("n1", "nut_m24", (0.50, -0.14), jit=(0.03, 0.03), pose=NUTP),
                part("n2", "nut_m30", (0.92, -0.12), jit=(0.03, 0.03), pose=NUTP)],
         goals=[{"part": "bolt", "seat": "tray"}],
         decoys=[{"part": "n1", "not_in": ["tray", "hex_m24", "hex_m30", "hex_m36"]},
                 {"part": "n2", "not_in": ["tray", "hex_m24", "hex_m30", "hex_m36"]}]),
    dict(task_id="x06_odd_wording_nut", description="Unusual wording: M30 nut into hex_m30.",
         instructions=["Tidy up: the hex nut belongs in its socket on the fixture.",
                       "Return the nut to its home on the cyan block.", "The nut goes where it fits.",
                       "Can you pop that nut into the matching six-sided recess?"],
         parts=[part("nut", "nut_m30", (0.70, -0.30), pose=NUTP)], goals=[{"part": "nut", "seat": "hex_m30"}],
         clutter=[{"part": "washer_m16"}, {"part": "nut_m12"}]),
    dict(task_id="x07_washer_on_standing_bolt", description="Washer M33 onto a standing M30 bolt (head down).",
         instructions=["Slide the washer onto the standing bolt.", "Put the washer over the upright bolt.",
                       "Drop the washer on the bolt that stands on the table."],
         parts=[part("bolt", "bolt_m30x100", (0.78, -0.14), jit=(0.03, 0.03), pose={"standing": 1}),
                part("washer", "washer_m33", (0.56, -0.38), jit=(0.04, 0.03))],
         goals=[{"part": "washer", "on": "bolt"}], clutter=[{"part": "nut_m16"}]),
    dict(task_id="x08_all_but_bolt", description="Negation: nut and washer to tray, bolt stays.",
         instructions=["Put everything except the bolt in the tray.", "Move the nut and the washer to the tray, not the bolt.",
                       "Clear all parts but the bolt into the tray."],
         parts=[part("bolt", "bolt_m24x70", (0.72, -0.12), jit=(0.03, 0.02), pose=LIE), part("nut", "nut_m36", (0.52, -0.38), jit=(0.03, 0.03), pose=NUTP),
                part("washer", "washer_m33", (0.92, -0.38), jit=(0.03, 0.03))],
         goals=[{"part": "nut", "seat": "tray"}, {"part": "washer", "seat": "tray"}],
         decoys=[{"part": "bolt", "not_in": ["tray", "bore_m16", "bore_m24", "bore_m30"]}]),
    dict(task_id="x09_washer_over_small_bore", description="Washer M20 over bore_m16 (not its 'own' bore_m30).",
         instructions=["Lay the small washer over the smallest hole.", "Place the M20 washer on the 20 mm hole.",
                       "Cover the M16 bore with the little washer."],
         parts=[part("washer", "washer_m20", (0.62, -0.30)), part("big", "washer_m33", (0.82, -0.24))],
         goals=[{"part": "washer", "seat": "bore_m16"}],
         decoys=[{"part": "big", "not_in": ["bore_m16", "bore_m24", "bore_m30", "tray"]}], spawn_swap=True),
    dict(task_id="x10_two_nuts_pockets", description="Both nuts into their own pockets (any order).",
         instructions=["Seat both nuts in their matching hex pockets.", "Put each nut into the pocket that fits it.",
                       "Place the two nuts in their pockets."],
         parts=[part("n30", "nut_m30", (0.62, -0.32), pose=NUTP), part("n36", "nut_m36", (0.84, -0.24), pose=NUTP)],
         goals=[{"part": "n30", "seat": "hex_m30"}, {"part": "n36", "seat": "hex_m36"}], clutter=[{"part": "washer_m12"}]),
    dict(task_id="x11_bolt_middle_hole", description="Explicit seat: M16 bolt in tray vs M24 bolt to the middle hole.",
         instructions=["Put the longer bolt in the middle hole and the shorter one in the tray.",
                       "Shorter bolt to the tray, longer bolt into the M24 bore."],
         parts=[part("long", "bolt_m24x70", (0.64, -0.34), pose=LIE), part("short", "bolt_m16x50", (0.80, -0.20), pose=LIE)],
         goals=[{"part": "long", "seat": "bore_m24"}, {"part": "short", "seat": "tray"}], spawn_swap=True),
    dict(task_id="x12_nut_to_tray_bolt_to_bore", description="Mixed seats: nut to tray, bolt to its bore.",
         instructions=["Put the nut in the tray and the bolt in its matching hole.",
                       "Bolt into the hole it fits; nut into the tray."],
         parts=[part("bolt", "bolt_m30x100", (0.64, -0.38), jit=(0.04, 0.02), pose=LIE), part("nut", "nut_m24", (0.88, -0.18), jit=(0.04, 0.03), pose=NUTP)],
         goals=[{"part": "nut", "seat": "tray"}, {"part": "bolt", "seat": "bore_m30"}], clutter=[{"part": "washer_m16"}]),
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for t in TASKS:
        t = {"kind": "tabletop", "visibility": "hidden", "wire_id": "1", **t}
        (OUT / f"{t['task_id']}.json").write_text(json.dumps(t, indent=1))
        print(t["task_id"])
