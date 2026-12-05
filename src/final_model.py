"""The final model's recipe in ONE place (= docs/planA_preregistration.md).

Used by scripts/train_final.py (fit on all 1,000 threads), predict.py and
`run_cv.py --model final`, so the three can never drift apart.
The final probability is the equal-weight average of the members' probabilities;
a member with several training seeds is first averaged over its seeds.
"""
from src.load import PROJECT_ROOT

TEXT_STRATEGY = "title_first"
LOGREG = {"C": 30, "min_df": 1}
RECIPE = [
    {"key": "logreg", "kind": "logreg", "stem": "pA_logreg_C30_mindf1"},
    {"key": "distilroberta", "kind": "ft", "model": "distilroberta", "max_length": 256,
     "trunc": "head", "seeds": [42], "stem": "pA_ft_distilroberta_256"},
    {"key": "deberta_small", "kind": "ft", "model": "deberta", "max_length": 256,
     "trunc": "head", "seeds": [42], "stem": "pA_ft_deberta_256"},
    {"key": "deberta_base", "kind": "ft", "model": "deberta_base", "max_length": 512,
     "trunc": "head_tail", "seeds": [42, 43, 44], "stem": "pA_ft_deberta_base_512ht"},
]
MODELS_DIR = PROJECT_ROOT / "models" / "final"   # git-ignored (models/)


def hparams(member):
    from src.finetune import HPARAMS
    return {**HPARAMS, "max_length": member["max_length"], "truncation": member["trunc"]}


def member_dir(member, seed):
    return MODELS_DIR / f"{member['key']}_s{seed}"
