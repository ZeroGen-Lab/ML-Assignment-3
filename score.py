"""The score formula of a formal run (README section 9), for checking your own practice runs.

    python score.py 88 100 572          # correct episodes, total episodes, total steps
    from score import score; print(score(correct=88, episodes=100, steps=572))

steps = all search + read steps of all episodes (ep.steps_used after each episode), wrong ones too.
Offline and practice questions are only the known types, so this is an estimate of the formal score.
"""
ACC_FULL = 0.85      # accuracy at which the accuracy points are full
SPC_FULL = 5.0       # steps per correct answer at which the efficiency points are full


def score(correct, episodes, steps):
    acc = correct / episodes
    acc_f = min(1.0, acc / ACC_FULL)
    spc = steps / correct if correct else None
    eff = 50 * min(1.0, SPC_FULL / spc) * acc_f if spc else 0.0
    return {"accuracy": round(acc, 4), "steps_per_correct": round(spc, 2) if spc else None,
            "accuracy_points": round(50 * acc_f, 2), "efficiency_points": round(eff, 2),
            "score": round(50 * acc_f + eff, 2)}


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4:
        c, n, s = map(int, sys.argv[1:])
        r = score(c, n, s)
        print(f"accuracy {r['accuracy']:.0%}  steps per correct {r['steps_per_correct']}  "
              f"accuracy points {r['accuracy_points']}  efficiency points {r['efficiency_points']}  "
              f"score {r['score']}")
    else:
        print("usage: python score.py CORRECT EPISODES STEPS   (examples below)")
        for c, s in [(90, 450), (90, 900), (60, 300), (15, 100)]:
            print(f"correct {c}/100, steps {s}: {score(c, 100, s)}")
