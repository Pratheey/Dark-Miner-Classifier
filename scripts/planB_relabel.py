"""Plan B step 2: apply the frozen relabel rule and write data/labels_relabeled_v1.csv.
    python -m scripts.planB_relabel

Prints counts only (no thread text). Refuses to overwrite an existing copy.
"""
from src.load import load_threads
from src.relabel import RELABELED_CSV, TRIGGERS, make_relabeled


def main():
    assert not RELABELED_CSV.exists(), f"{RELABELED_CSV} exists; delete it deliberately to redo"
    df = make_relabeled(load_threads())
    df.to_csv(RELABELED_CSV, index=False)
    neg = df.label_original == 0
    print(f"threads {len(df)}; positives {df.label_original.sum()} -> {df.label.sum()}; "
          f"changed 0->1: {df.changed.sum()} of {neg.sum()} negatives")
    for k in TRIGGERS:
        hit = df.triggers.str.contains(k)
        print(f"  {k:16s} fires in {hit.sum():3d} threads "
              f"(already 1: {(hit & ~neg).sum():3d}, labeled 0: {(hit & neg).sum():3d}, "
              f"changed: {(hit & (df.changed == 1)).sum():3d})")
    blocked = neg & (df.triggers != "") & (df.openbullet_block == 1)
    print(f"  labeled 0 with a trigger but blocked by OpenBullet: {blocked.sum()}")
    print(f"  changed threads with 2+ triggers: {(df.changed.astype(bool) & df.triggers.str.contains('[|]')).sum()}")
    print(f"wrote {RELABELED_CSV}")


if __name__ == "__main__":
    main()
