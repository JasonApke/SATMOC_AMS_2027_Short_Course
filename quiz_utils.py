from pathlib import Path
import json
try:
    from jupyterquiz import display_quiz
except ImportError:
    display_quiz = None
    print("jupyterquiz is not installed; run  pip install jupyterquiz  to enable the checkpoints.")

QUIZ_FILE = Path("./quizes/quizzes_ir_highres.json")


def quiz(part):
    """Show the jupyterquiz checkpoint for one part of the notebook."""
    if display_quiz is None:
        print("(Checkpoint skipped: jupyterquiz is not installed.)")
        return
    if not QUIZ_FILE.exists():
        print(f"(Checkpoint skipped: {QUIZ_FILE} was not found next to this notebook.)")
        return
    questions = json.loads(QUIZ_FILE.read_text(encoding="utf-8"))[part]
    display_quiz(questions)