"""Compares `inferllm-rs decide` with the method without training (L0) of AnyJev, in f32 on the CPU.

    python scripts/compare_anyjev.py target/release/inferllm-rs MODEL_DIR

Needs torch, transformers and anyjev. It ends with the largest difference of a probability, and fails if an answer changes
or if that is over 1e-3.
"""
import json
import subprocess
import sys
import tempfile

from anyjev import Decider, Question
from anyjev.backends.hf import HFBackend

STATES = [
    "My order is three weeks late and nobody answers my emails. This is unacceptable!",
    "Hi, could you tell me how to download last month's invoice? No rush, thanks.",
    "La aplicación se cierra sola cada vez que abro los ajustes desde la última actualización.",
    [{"role": "user", "content": "Where is my parcel?"}, {"role": "assistant", "content": "It arrives today."},
     {"role": "user", "content": "Great, thank you :)"}],
    {"event": "login", "país": "ES", "failed_attempts": 14, "last_minutes": 2, "new_device": True},
    "",
    "The parcel was left with a neighbour. " * 40,
]
TEAMS = {"billing": "invoices, charges and refunds", "shipping": "orders and parcels", "technical": None, "other": None}
WORDS = "red orange yellow green blue indigo violet black white grey brown pink gold silver bronze teal cyan lime navy olive " \
    "coral beige ivory plum rust amber".split()
QUESTIONS = {
    "team": {"type": "choice", "instructions": "Which team should handle this?", "criteria": TEAMS},
    "two": {"type": "choice", "instructions": "Is this a complaint or a question?", "criteria": {"complaint": None, "question": None}},
    "colour": {"type": "choice", "instructions": "Which colour fits the mood?", "criteria": dict.fromkeys(WORDS)},
    "angry": {"type": "noul", "instructions": "Is the customer angry?"},
    "told": {"type": "noul", "instructions": "¿Hay que contestar hoy?", "criteria": {"true": "it cannot wait", "false": "it can"}},
    "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["can wait", "this week", "today", "right now"]},
    "ten": {"type": "score", "instructions": "How risky is it?", "criteria": [f"risk {i}" for i in range(10)]},
}


def theirs(q):
    """The question of AnyJev, which has no descriptions: here they are in the text that decide shows."""
    text, criteria = q["instructions"], q.get("criteria")
    if q["type"] == "choice":
        return Question.choice(text, [f"{k}: {v}" if v else k for k, v in criteria.items()])
    if q["type"] == "score":
        return Question.score(text, levels=criteria)
    if criteria:
        text += f"\nYes: {criteria['true']}\nNo: {criteria['false']}"
    return Question.noul(text)


def main():
    program, model = sys.argv[1:]
    # Theirs reads only one state here, so it has nothing to take its prior from.
    decider = Decider(HFBackend(model, device="cpu", dtype="float32"), prior="none")
    worst, changed = {}, 0
    for state in STATES:
        with tempfile.NamedTemporaryFile("w", suffix=".json") as file:
            json.dump({"state": state, "questions": QUESTIONS}, file)
            file.flush()
            out = subprocess.run([program, "decide", "-m", model, "-f", file.name, "--device", "cpu", "--dtype", "f32"],
                                 check=True, capture_output=True, text=True).stdout
        answers = json.loads(out)["answers"]
        print(json.dumps(state, ensure_ascii=False)[:70])
        for (name, q), want in zip(QUESTIONS.items(), decider.decide(state, [theirs(q) for q in QUESTIONS.values()])):
            got = answers[name]
            ours = [got["noul"], 1 - got["noul"]] if q["type"] == "noul" else list(got["probabilities"].values())
            gap = max(abs(a - b) for a, b in zip(ours, want.probs, strict=True))
            best = max(range(len(ours)), key=ours.__getitem__)
            same = best == int(want.probs.argmax())
            if q["type"] == "score":
                same &= abs(got["score"] - want.value) < 1e-2
            changed += not same
            worst[name] = max(worst.get(name, 0), gap)
            shown = got.get("choice") or round(got.get("noul", got.get("score")), 3)
            print(f"  {name:8} {shown!s:10} p {max(ours):.3f}  mass {got['label_mass']:.3f}  gap {gap:.1e}{'' if same else '  OTHER ANSWER'}")
    print("largest gaps:", ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    print(f"{len(STATES) * len(QUESTIONS)} answers, {changed} different")
    sys.exit(int(changed > 0 or max(worst.values()) > 1e-3))


if __name__ == "__main__":
    main()
