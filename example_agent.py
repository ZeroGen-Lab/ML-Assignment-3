"""Minimal example: shows how to call the environment and ChatECNU. It is NOT a real agent.

It searches once, asks the model, and answers. It gets most questions wrong.
Write your own agent in my_agent.py and run it with run.py (README sections 0 and 5).

    python example_agent.py --local      # offline, sample questions
    python example_agent.py              # one online practice episode (needs .env)
"""
import json
import os
import sys
import urllib.request

from env_client import EnvClient, load_dotenv

CHAT_URL = "https://chat.ecnu.edu.cn/open/api/v1/chat/completions"


def ask_llm(prompt, model="ecnu-plus"):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(CHAT_URL, data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + os.environ["ECNU_API_KEY"])
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]


load_dotenv()
if "--local" in sys.argv:
    from local_env import LocalEnv
    env = LocalEnv()
else:
    env = EnvClient()

ep = env.practice()
hits = ep.search(ep.question[:200])
context = "\n".join(h["snippet"] for h in hits)
reply = ask_llm(f"{context}\n\nQuestion: {ep.question}\nGive only the answer.")
out = ep.answer(reply.strip()[:100])
print(ep.question)
print("answer:", reply.strip()[:100], "| correct:", out["correct"], "| expected:", out["expected"])
