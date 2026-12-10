"""Run your agent (my_agent.solve) on many questions. You normally do not need to change this file.

    python run.py --local 20       # offline, 20 sample questions (no registration, no network for the env)
    python run.py --practice 20    # online practice, 20 questions (needs A3_TOKEN in .env)
    python run.py --formal         # formal run: 100 questions, counts for your grade (asks first)

--formal continues an unfinished formal run instead of starting a new one, so after a crash
just run it again. Tokens are read from .env or the environment.
"""
import argparse
import traceback

from env_client import EnvClient, load_dotenv
from my_agent import solve
from score import score


def play(ep, show_expected=True):
    """Let the agent solve one episode. Returns (correct or None, steps, ok)."""
    try:
        solve(ep)
    except Exception:
        traceback.print_exc()
        return None, ep.steps_used, False
    if not ep.done:
        print("solve(ep) returned without calling ep.answer(...)")
        return None, ep.steps_used, False
    correct = ep.result.get("correct")
    if show_expected:
        print(f"  correct={correct}  steps={ep.steps_used}  expected={ep.result.get('expected')}")
    return correct, ep.steps_used, True


def practice(env, n):
    right = steps = 0
    for i in range(n):
        ep = env.practice()
        print(f"[{i + 1}/{n}] {ep.question[:90]}...")
        correct, used, _ = play(ep)
        right += bool(correct)
        steps += used
    r = score(right, n, steps)
    print(f"\n{right}/{n} correct, {steps} steps -> estimated score {r['score']} "
          f"(accuracy points {r['accuracy_points']}, efficiency points {r['efficiency_points']})")
    print("Practice has only the known question types; the formal score is usually lower.")


def formal(env, yes):
    me = env.me()
    active = [r for r in me["runs"] if not r["finished"]]
    if active:
        run_id = active[0]["run_id"]
        print(f"Continuing unfinished formal run {run_id}.")
    else:
        print(f"Formal runs left: {me['runs_left']}. Starting one uses it up, and it lasts 4 hours.")
        if not yes and input("Type yes to start a formal run: ").strip().lower() != "yes":
            print("Not started.")
            return
        run_id = env.start_formal()["run_id"]
        print(f"Started formal run {run_id}.")
    pending = [env.resume(o["episode_id"]) for o in me["open_formal_episodes"] if o["run_id"] == run_id]
    while True:
        ep = pending.pop(0) if pending else env.next_formal(run_id)
        if ep is None:
            break
        print(f"[formal {ep.index}] {ep.question[:90]}...")
        _, _, ok = play(ep, show_expected=False)
        if not ok:
            print("Stopped. Fix the problem, then run `python run.py --formal` again to continue this run.")
            return
    run = [r for r in env.me()["runs"] if r["run_id"] == run_id][0]
    print(f"\nFormal run {run_id} finished: {run}")


def main():
    ap = argparse.ArgumentParser(description="Run my_agent.solve on many questions.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", type=int, metavar="N", help="N offline sample questions")
    mode.add_argument("--practice", type=int, metavar="N", help="N online practice questions")
    mode.add_argument("--formal", action="store_true", help="formal run (100 questions, graded)")
    ap.add_argument("--yes", action="store_true", help="start a formal run without asking")
    args = ap.parse_args()
    load_dotenv()
    if args.local is not None:
        from local_env import LocalEnv
        practice(LocalEnv(), args.local)
    elif args.practice is not None:
        practice(EnvClient(), args.practice)
    else:
        formal(EnvClient(), args.yes)


if __name__ == "__main__":
    main()
