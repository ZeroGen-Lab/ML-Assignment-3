"""Offline environment with the same interface as the online server.

Uses the sample questions in samples/samples.json and the essays in corpus/. Each call to
practice() hides a sample's facts at new random places, so you can run a sample many times.
The online questions are generated the same way but are new every time, and the online
facts use more phrasings than the samples show.

    from local_env import LocalEnv
    env = LocalEnv()
    ep = env.practice()          # random sample; env.practice(3) for sample number 3
    ep.search("...")             # same Episode object as env_client
"""
import json
import random
import secrets
from pathlib import Path

from a3env_core import Corpus, Episode as CoreEpisode
from env_client import Episode, EnvError

HERE = Path(__file__).resolve().parent


class LocalEnv:
    def __init__(self, samples=HERE / "samples" / "samples.json", corpus=HERE / "corpus", budget=None):
        self.samples = json.loads(Path(samples).read_text(encoding="utf-8"))
        self.corpus = Corpus(corpus)
        self.budget = budget
        self.episodes = {}

    def practice(self, index=None, seed=None):
        if index is None:
            index = random.randrange(len(self.samples))
        task = self.samples[index]
        core = CoreEpisode(self.corpus, task, seed if seed is not None else secrets.randbits(32), self.budget)
        eid = secrets.token_hex(8)
        self.episodes[eid] = core
        view = core.reset_view()
        view.update({"episode_id": eid, "mode": "local", "index": index})
        return Episode(self, view)

    def step(self, episode_id, action):
        core = self.episodes[episode_id]
        try:
            out = core.step(action)
        except ValueError as e:
            raise EnvError(400, "BAD_ACTION", str(e)) from None
        if action.get("action") == "answer":
            out["expected"] = core.task["answer"]
        return out
