"""Fine-tune BGE-M3's top layers and label head on reviewed sentences, on the CPU or GPU.

The bottom layers stay frozen, so each sentence's layer-CUT states are computed once (`cache`) and training passes only
the top layers. `cv` fine-tunes one model per outer fold of event_labels.train (the same folds) and scores the fold it
never saw; `compare` sets the held-out scores against the frozen-vector classifier on the same releases; `final` fits
on every teacher release and sets each label's line from the folds; `corpus` scores every sentence of the corpus vector
files with the whole fine-tuned model, for `python -m pipeline.event_labels apply --finetuned`.

    python -m pipeline.label_encoder cache
    python -m pipeline.label_encoder cv [--folds 0,1,2,3,4]
    python -m pipeline.label_encoder compare
    python -m pipeline.label_encoder final [--device cuda]
    python -m pipeline.label_encoder corpus --device cuda --pause 0 --rate 500
"""
import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import event_labels as el

OUT = el.OUT / "finetune"
LABEL_SPACE, FOLD_GROUPS = None, None
CUT = 20  # of 24 layers: the 4 above it train
EPOCHS, BATCH, LR_LAYERS, LR_HEAD, WARMUP, MAX_POS_WEIGHT = 4, 32, 3e-5, 1e-3, 0.06, 30.0
SEED = 7


def stable_group_fold(group: str) -> int:
    return int(hashlib.sha256(f"{SEED}|{group}".encode("utf-8")).hexdigest()[:16], 16) % el.FOLDS


def data() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """The teacher's sentences in event_labels.train's order: texts, targets, release of each sentence, outer fold of
    each sentence, learned labels and whether each release is from the random draw."""
    packed, done = el.read_packets(), el.teacher()
    counts = pd.Series([k for d in done for k in d["labels"]]).value_counts()
    keep = list(LABEL_SPACE) if LABEL_SPACE is not None else sorted(counts.index[counts >= el.MIN_RELEASES])
    assert all(counts.get(k, 0) >= el.MIN_RELEASES for k in keep), "insufficient examples for the frozen label space"
    ids = [d["document_id"] for d in done]
    texts = [s for d in ids for s in packed[d]["sentences"]]
    y = np.vstack([el.targets(d, len(packed[d["document_id"]]["sentences"]), keep) for d in done])
    doc = np.repeat(ids, [len(packed[d]["sentences"]) for d in ids])
    group = {d: FOLD_GROUPS[d] if FOLD_GROUPS is not None else d for d in ids}
    outer = ({g: stable_group_fold(g) for g in set(group.values())} if FOLD_GROUPS is not None
             else el.folds(list(dict.fromkeys(group.values())), el.FOLDS))
    rand = np.array([packed[d].get("draw", "random") == "random" for d in ids])
    return texts, y, doc, np.array([outer[group[d]] for d in doc]), keep, rand


def configure_round(root: Path) -> None:
    """Use an explicitly reviewed round, with isolated caches and a sealed input identity."""
    global OUT, LABEL_SPACE, FOLD_GROUPS
    root = root.resolve()
    baseline = el.OUT.resolve()
    if root == baseline or baseline in root.parents:
        raise ValueError("A new round must be outside the frozen v1 directory")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "LABELS_REVIEWED_READY":
        raise ValueError("Round labels are not reviewed and complete; GPU work was not started")
    if (root / "teacher/amendments.jsonl").exists():
        raise ValueError("Round labels must be normalized before the run is frozen")
    if manifest["taxonomy_sha256"] != hashlib.sha256(el.LABELS.read_bytes()).hexdigest():
        raise ValueError("Round taxonomy changed")
    inputs = [root / "manifest.json", root / "teacher/packets.jsonl", root / "teacher/labels.jsonl",
              root / "original_packets.jsonl", root / "source_groups.json", el.LABELS]
    inputs += list(Path("research/teacher_labels").glob("RUBRIC_E[123].md"))
    identity = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    identity["implementation"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    model_dir = root / "finetune"
    bound = model_dir / "input_hashes.json"
    if bound.exists() and json.loads(bound.read_text()) != identity:
        raise ValueError("Round inputs changed; create a new round instead of reusing checkpoints")
    groups = json.loads((root / "source_groups.json").read_text(encoding="utf-8"))
    packed = {r["document_id"]: r for r in map(json.loads, (root / "teacher/packets.jsonl").open(encoding="utf-8"))}
    labelled = [el.current(r) for r in map(json.loads, (root / "teacher/labels.jsonl").open(encoding="utf-8"))]
    ids = [r["document_id"] for r in labelled]
    if len(ids) != len(set(ids)) or set(ids) != set(packed):
        raise ValueError("Every round training packet needs exactly one complete annotation")
    if len(ids) != manifest["old_training_releases"] + manifest["new_training_releases"]:
        raise ValueError("Round training annotations are incomplete")
    evaluation = [json.loads(s) for s in (root / "evaluation_packets.jsonl").open(encoding="utf-8")]
    if {groups[d] for d in ids} & {p["source_group"] for p in evaluation}:
        raise ValueError("Training and evaluation share a source group")
    if any(el.problems(r, packed[r["document_id"]], set(el.labels().label)) for r in labelled):
        raise ValueError("Invalid sentence-level training annotations")
    if manifest.get("independent_review") in [None, "PENDING"]:
        raise ValueError("Independent source review is not complete")
    model_dir.mkdir(exist_ok=True)
    if not bound.exists():
        bound.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    store = root / "classifier/vectors"
    store.mkdir(parents=True, exist_ok=True)
    for row in map(json.loads, (root / "original_packets.jsonl").open(encoding="utf-8")):
        d = row["document_id"]
        source = el.OUT / "classifier/vectors" / f"{d.split(':')[-1]}.npy"
        target = store / source.name
        if source.exists() and not target.exists() and packed[d]["sentences"] == row["sentences"]:
            shutil.copy2(source, target)
    el.TEACHER, el.AMENDMENTS, el.CLASSIFIER = root / "teacher", root / "teacher/amendments.jsonl", root / "classifier"
    OUT, LABEL_SPACE, FOLD_GROUPS = model_dir, manifest["learned_labels"], groups


def model_parts():
    import torch
    from transformers import AutoModel, AutoTokenizer

    from pipeline.stage4e_history import MODEL_DIR, verify_model

    torch.manual_seed(SEED)
    verify_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR / "weights", local_files_only=True)
    return tokenizer, AutoModel.from_pretrained(MODEL_DIR / "weights", local_files_only=True).eval()


def digest(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:16]


def cache(args) -> None:
    """Each teacher sentence's layer-CUT token states (float16, one memmap) and their offsets, checked against the full
    model on the first batch: the top layers run on the cache must give the model's own last-layer CLS vector."""
    import torch

    texts = data()[0]
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer, model = model_parts()
    if args.device == "cuda":
        el.gpu_capped()
    model = model.to(args.device)
    lengths = np.array([len(ids) for ids in tokenizer(texts, truncation=True, max_length=el.MAX_TOKENS)["input_ids"]])
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    states = np.lib.format.open_memmap(OUT / "states.tmp.npy", mode="w+", dtype=np.float16, shape=(int(offsets[-1]), 1024))
    order, started = np.argsort(lengths, kind="stable"), time.monotonic()
    for b in range(0, len(texts), el.BATCH):
        batch_started = time.monotonic()
        rows = order[b:b + el.BATCH]
        x = tokenizer([texts[i] for i in rows], truncation=True, max_length=el.MAX_TOKENS, padding=True, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            out = model(**x, output_hidden_states=True)
        h = out.hidden_states[CUT]
        for k, i in enumerate(rows):
            states[offsets[i]:offsets[i + 1]] = h[k, :lengths[i]].cpu().numpy().astype(np.float16)
        if b == 0:
            top = Top(model, 0)
            with torch.inference_mode():
                again = top.cls(h, x["attention_mask"])
            assert torch.allclose(again, out.last_hidden_state[:, 0], atol=1e-3), "the top layers on the cache must match the model"
        if b // el.BATCH % 50 == 0:
            print(f"{b + len(rows)}/{len(texts)} sentences, {time.monotonic() - started:.0f} s", flush=True)
        if args.device == "cuda":
            rest_batch(batch_started, len(rows), args.rate, 0)
    states.flush()
    del states
    (OUT / "states.tmp.npy").replace(OUT / "states.npy")
    np.save(OUT / "offsets.npy", offsets)
    (OUT / "cache.json").write_text(json.dumps({"sentences": len(texts), "tokens": int(offsets[-1]), "cut": CUT, "texts": digest(texts)}))
    print(f"cached {len(texts)} sentences, {offsets[-1]} tokens, {time.monotonic() - started:.0f} s")


class Top:
    """The layers above CUT and a linear head over the labels."""

    def __init__(self, model, labels: int):
        import torch

        self.base = model
        self.layers = copy.deepcopy(model.encoder.layer[-(model.config.num_hidden_layers - CUT):])
        self.head = torch.nn.Linear(1024, labels) if labels else None
        self.drop = torch.nn.Dropout(0.1)

    def cls(self, h, mask):
        m, _ = self.base._create_attention_masks(attention_mask=mask, encoder_attention_mask=None, embedding_output=h,
                                                 encoder_hidden_states=None, past_key_values=None)
        for layer in self.layers:
            h = layer(h, m)
        return h[:, 0]

    def logits(self, h, mask):
        return self.head(self.drop(self.cls(h, mask)))

    def train(self, on: bool) -> None:
        for part in (self.layers, self.head, self.drop):
            if part is not None:
                part.train(on)

    def to(self, device: str) -> "Top":
        self.layers, self.head = self.layers.to(device), self.head.to(device)
        return self


def stored() -> tuple[np.ndarray, np.ndarray]:
    meta = json.loads((OUT / "cache.json").read_text())
    texts = data()[0]
    assert meta["texts"] == digest(texts) and meta["cut"] == CUT, "the teacher sentences changed: run `cache` again"
    return np.load(OUT / "states.npy", mmap_mode="r"), np.load(OUT / "offsets.npy")


def batch(states, offsets, rows):
    import torch

    n = offsets[rows + 1] - offsets[rows]
    h = np.zeros((len(rows), n.max(), 1024), np.float32)
    for k, i in enumerate(rows):
        h[k, :n[k]] = states[offsets[i]:offsets[i + 1]]
    return torch.from_numpy(h), torch.from_numpy((np.arange(n.max()) < n[:, None]).astype(np.int64))


def batches(rows: np.ndarray, length: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Rows in batches of similar length (less padding), the batches in random order."""
    order = rows[np.argsort(length[rows] + rng.uniform(0, 8, len(rows)), kind="stable")]
    parts = [order[k:k + BATCH] for k in range(0, len(order), BATCH)]
    return [parts[i] for i in rng.permutation(len(parts))]


def fine_tune(model, states, offsets, y: np.ndarray, rows: np.ndarray, label: str, checkpoint, device: str = "cpu", rate: float = 500) -> "Top":
    """Fine-tunes a fresh Top on rows. Saves a checkpoint after every epoch and resumes from it, with each epoch's batch
    order and dropout seeded by the epoch, so a stopped run continues where it was."""
    import torch

    torch.manual_seed(SEED)
    top = Top(model, y.shape[1]).to(device)
    pos = y[rows].sum(0)
    weight = torch.tensor(np.clip(np.sqrt((len(rows) - pos) / np.maximum(pos, 1)), 1, MAX_POS_WEIGHT), dtype=torch.float32).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.AdamW([{"params": [p for l in top.layers for p in l.parameters()], "lr": LR_LAYERS},
                             {"params": top.head.parameters(), "lr": LR_HEAD}], weight_decay=0.01)
    length = offsets[1:] - offsets[:-1]
    steps = EPOCHS * int(np.ceil(len(rows) / BATCH))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (WARMUP * steps), max(0.0, (steps - s) / (steps * (1 - WARMUP)))))
    target, started, step, first = torch.from_numpy(y.astype(np.float32)), time.monotonic(), 0, 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=False, map_location=device)
        top.layers.load_state_dict(saved["layers"]), top.head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"]), sched.load_state_dict(saved["sched"])
        first, step = saved["epochs"], saved["step"]
        print(f"{label}: resumed after epoch {first}", flush=True)
    top.train(True)
    for epoch in range(first, EPOCHS):
        total, rng = 0.0, np.random.default_rng([SEED, epoch])
        torch.manual_seed(SEED + epoch)
        for part in batches(rows, length, rng):
            batch_started = time.monotonic()
            h, mask = batch(states, offsets, part)
            loss = loss_fn(top.logits(h.to(device), mask.to(device)), target[part].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; stopped before updating weights")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for l in top.layers for p in l.parameters()] + list(top.head.parameters()), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            total, step = total + loss.item() * len(part), step + 1
            if device == "cuda":
                rest_batch(batch_started, len(part), rate, 0)
            if step % 100 == 0:
                seconds_per_step = (time.monotonic() - started) / (step - first * int(np.ceil(len(rows) / BATCH)))
                print(f"{label}: step {step}/{steps}, {time.monotonic() - started:.0f} s, about {(steps - step) * seconds_per_step / 60:.0f} min left", flush=True)
        print(f"{label}: epoch {epoch + 1}/{EPOCHS}, loss {total / len(rows):.4f}, {time.monotonic() - started:.0f} s", flush=True)
        torch.save({"layers": top.layers.state_dict(), "head": top.head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epochs": epoch + 1, "step": step}, checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
    top.train(False)
    return top


def scores(top: "Top", states, offsets, rows: np.ndarray, device: str = "cpu", rate: float = 500) -> np.ndarray:
    import torch

    out = np.zeros((len(rows), top.head.out_features), np.float32)
    length = offsets[1:] - offsets[:-1]
    order = rows[np.argsort(length[rows], kind="stable")]
    at = {r: k for k, r in enumerate(rows)}
    with torch.inference_mode():
        for k in range(0, len(order), 64):
            batch_started = time.monotonic()
            part = order[k:k + 64]
            h, mask = batch(states, offsets, part)
            out[[at[r] for r in part]] = torch.sigmoid(top.logits(h.to(device), mask.to(device))).cpu().numpy()
            if device == "cuda":
                rest_batch(batch_started, len(part), rate, 0)
    return out


def cv(args) -> None:
    """Held-out probabilities of every teacher sentence: the model of each outer fold never saw that fold's releases.
    One file per fold, so a stopped run resumes."""
    texts, y, doc, part, keep, _ = data()
    if args.device == "cuda":
        el.gpu_capped()
    states, offsets = stored()
    _, model = model_parts()
    model.embeddings, model.encoder.layer = None, model.encoder.layer[CUT:]  # only the top layers are ever run again
    for f in [int(v) for v in args.folds.split(",")]:
        path = OUT / f"fold_{f}.npy"
        if path.exists():
            continue
        checkpoint = OUT / f"fold_{f}.ckpt"
        top = fine_tune(model, states, offsets, y, np.flatnonzero(part != f), f"fold {f + 1}/{el.FOLDS}", checkpoint, args.device, args.rate)
        held = np.flatnonzero(part == f)
        np.save(path.with_name(f"fold_{f}.tmp.npy"), np.column_stack([held, scores(top, states, offsets, held, args.device, args.rate)]))
        path.with_name(f"fold_{f}.tmp.npy").replace(path)
        checkpoint.unlink()
    (OUT / "labels.json").write_text(json.dumps(keep))


def heldout_tuned(texts, keep) -> np.ndarray:
    """The folds' held-out probabilities of every teacher sentence, results labels directed by the figure."""
    tuned = np.zeros((len(texts), len(keep)), np.float32)
    for f in range(el.FOLDS):
        if (OUT / f"fold_{f}.npy").exists():
            got = np.load(OUT / f"fold_{f}.npy")
            tuned[got[:, 0].astype(int)] = got[:, 1:]
    return el.directed(tuned, texts, keep)


def frozen_heldout(texts, y, doc, part, keep, device="cpu") -> np.ndarray:
    """The frozen-vector classifier's held-out probabilities on the same folds, at its usual C (0.01 in every fold)."""
    vec = el.packet_vectors(el.read_packets(), list(pd.unique(doc)), device)
    x, t = np.vstack([vec[d] for d in pd.unique(doc)]), np.array(texts, dtype=object)
    p = np.zeros(y.shape)
    for f in range(el.FOLDS):
        inside = part != f
        p[~inside] = el.predict(el.fit(x[inside], t[inside], y[inside], 0.01, keep), x[~inside], t[~inside])
        print(f"frozen fold {f + 1}/{el.FOLDS}", flush=True)
    return p


def pooled_ap(p: np.ndarray, truth: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return average_precision_score(truth.ravel(), p.ravel())


def at_recall(p: np.ndarray, truth: np.ndarray, recall: float) -> tuple[float, float]:
    """Pooled precision where pooled recall first reaches `recall`, and the probability there."""
    order = np.argsort(-p.ravel(), kind="stable")
    hits = np.cumsum(truth.ravel()[order])
    k = int(np.searchsorted(hits, recall * truth.sum()))
    return hits[k] / (k + 1), p.ravel()[order][k]


def compare(args) -> None:
    from sklearn.metrics import average_precision_score

    texts, y, doc, part, keep, rand = data()
    done = [f for f in range(el.FOLDS) if (OUT / f"fold_{f}.npy").exists()]
    tuned = heldout_tuned(texts, keep)
    frozen_path = OUT / "frozen_heldout.npy"
    if not frozen_path.exists():
        np.save(frozen_path, frozen_heldout(texts, y, doc, part, keep, args.device))
    frozen = np.load(frozen_path)
    on = np.isin(part, done)  # only the folds fine-tuned so far
    rand = rand[np.isin(pd.unique(doc), pd.unique(doc[on]))]
    texts, y, doc, frozen, tuned = [t for t, k in zip(texts, on) if k], y[on], doc[on], frozen[on], tuned[on]
    print(f"folds {[f + 1 for f in done]}: {len(pd.unique(doc))} releases ({rand.sum()} from the random draw), {len(y)} sentences")
    groups = el.labels().set_index("label").group.reindex(keep)
    events = ~groups.isin(el.NOT_EVENTS).to_numpy()
    ry = el.by_release(y, doc).astype(bool)
    rows = []
    for name, p in (("frozen", frozen), ("fine-tuned", tuned), ("average", (frozen + tuned) / 2)):
        rp = el.by_release(p, doc)
        r = {"model": name}
        for view, sel in (("all held out", np.ones(len(ry), bool)), ("random draw", rand)):
            a, b = rp[sel][:, events], ry[sel][:, events]
            have = b.any(0)
            r[f"{view} pooled AP"] = pooled_ap(a, b)
            r[f"{view} mean label AP"] = np.mean([average_precision_score(b[:, j], a[:, j]) for j in np.flatnonzero(have)])
            r[f"{view} precision at recall 0.65"] = at_recall(a, b, 0.65)[0]
        labelled = y[:, events].any(1)
        r["top sentence label right"] = y[:, events][labelled, np.argmax(p[:, events][labelled], 1)].mean()
        rows.append(r)
    table = pd.DataFrame(rows).set_index("model").T.round(3)
    print(table.to_string())
    rng = np.random.default_rng(SEED)
    picks = np.flatnonzero(rand)
    diffs = []
    rf, rt = el.by_release(frozen, doc), el.by_release(tuned, doc)
    for _ in range(500):
        s = rng.choice(picks, len(picks))
        diffs.append(pooled_ap(rt[s][:, events], ry[s][:, events]) - pooled_ap(rf[s][:, events], ry[s][:, events]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"random draw, fine-tuned minus frozen pooled AP: {np.mean(diffs):+.3f} (95% interval over releases {lo:+.3f} to {hi:+.3f})")
    per = pd.DataFrame({"label": keep, "group": groups.to_numpy(), "releases": ry.sum(0),
                        "frozen_ap": [average_precision_score(ry[:, j], rf[:, j]) if ry[:, j].any() else np.nan for j in range(len(keep))],
                        "tuned_ap": [average_precision_score(ry[:, j], rt[:, j]) if ry[:, j].any() else np.nan for j in range(len(keep))]})
    per["gain"] = per.tuned_ap - per.frozen_ap
    per.to_csv(OUT / "compare_labels.csv", index=False)
    ev = per[events]
    print(f"event labels better / worse by more than 0.05 AP: {(ev.gain > 0.05).sum()} / {(ev.gain < -0.05).sum()} of {len(ev)}")
    table.to_csv(OUT / "compare.csv")


def precision_recall(frame: pd.DataFrame, events: set[str]) -> str:
    rand = frame[(frame.draw == "random") & frame.label.isin(events)]
    hit, truth = rand.predicted.sum(), rand.teacher.sum()
    return f"precision {(rand.predicted & rand.teacher).sum() / max(hit, 1):.2f}, recall {(rand.predicted & rand.teacher).sum() / max(truth, 1):.2f} ({hit} calls)"


def final(args) -> None:
    """The encoder fitted on every teacher release (final.pt) and final.json: each label's line, chosen on the folds'
    held-out scores, and the labels left to the frozen classifier. Those are the figure-directed results pairs
    (event_labels.OPPOSITE) when the folds rank them worse than the frozen classifier does (pooled release AP; rule
    fixed on 2026-11-02 before the fifth fold was scored). Also releases.csv, the teacher releases' held-out labels in
    classifier/releases.csv's form, each fold at lines chosen on the other four."""
    import torch

    texts, y, doc, part, keep, rand = data()
    assert all((OUT / f"fold_{f}.npy").exists() for f in range(el.FOLDS)), "run `cv` for every fold first"
    assert (OUT / "frozen_heldout.npy").exists(), "run `compare` first"
    tuned, frozen = heldout_tuned(texts, keep), np.load(OUT / "frozen_heldout.npy")
    released, ry = pd.unique(doc), el.by_release(y, doc).astype(bool)
    rt, rf = el.by_release(tuned, doc), el.by_release(frozen, doc)
    pairs = [j for j, k in enumerate(keep) if any(k in pair for pair in el.OPPOSITE)]
    ap = {"fine-tuned": pooled_ap(rt[:, pairs], ry[:, pairs]), "frozen": pooled_ap(rf[:, pairs], ry[:, pairs])}
    frozen_labels = [keep[j] for j in pairs] if FOLD_GROUPS is None and ap["fine-tuned"] < ap["frozen"] else []
    print(f"results pairs, pooled release AP over 5 folds: {ap}; left to the frozen classifier: {frozen_labels or 'none'}", flush=True)
    fold = pd.Series(part).groupby(doc, sort=False).first().to_numpy()
    lines = np.vstack([el.lines(rt[fold != f], ry[fold != f]) for f in range(el.FOLDS)])
    n = np.concatenate([np.arange(c) for c in pd.Series(doc).groupby(doc, sort=False).size()])
    at = n[pd.DataFrame(tuned).groupby(doc, sort=False).idxmax().to_numpy()]
    rel = pd.DataFrame(rt.round(4), columns=keep).assign(document_id=released).melt("document_id", var_name="label", value_name="probability")
    rel["sentence"] = at.T.ravel()
    draw = {d: el.read_packets()[d].get("draw", "random") for d in released}
    rel = rel.assign(teacher=ry.T.ravel(), predicted=(rt >= lines[fold]).T.ravel(), draw=rel.document_id.map(draw))
    rel = rel[rel.teacher | rel.predicted]
    rel.to_csv(OUT / "releases.csv", index=False)
    groups = el.labels().set_index("label").group
    events = {k for k in keep if groups[k] not in el.NOT_EVENTS}
    frames = [("fine-tuned", rel)]
    if FOLD_GROUPS is None:
        frames.insert(0, ("frozen classifier", pd.read_csv(el.CLASSIFIER / "releases.csv")))
    for name, frame in frames:
        print(f"{name}, random draw, events: {precision_recall(frame, events)}; gated: "
              f"{precision_recall(frame.assign(predicted=el.gate(frame)), events)}", flush=True)
    if args.device == "cuda":
        el.gpu_capped()
    states, offsets = stored()
    _, model = model_parts()
    model.embeddings, model.encoder.layer = None, model.encoder.layer[CUT:]
    top = fine_tune(model, states, offsets, y, np.arange(len(y)), "final", OUT / "final.ckpt", args.device, args.rate)
    torch.save({"layers": top.layers.state_dict(), "head": top.head.state_dict(), "labels": keep, "cut": CUT}, OUT / "final.tmp.pt")
    (OUT / "final.tmp.pt").replace(OUT / "final.pt")
    (OUT / "final.ckpt").unlink()
    (OUT / "final.json").write_text(json.dumps({"labels": keep, "lines": el.lines(rt, ry).tolist(), "frozen_labels": frozen_labels,
                                                "pairs_ap": ap, "texts": digest(texts)}, indent=1))
    print(f"wrote {OUT / 'final.pt'} and {OUT / 'final.json'}")


def rest_batch(started: float, sentences: int, rate: float, pause: float) -> None:
    """Limit each batch separately so slow batches never permit a later burst."""
    delay = max(pause, sentences / rate - (time.monotonic() - started) if rate else 0)
    if delay > 0:
        time.sleep(delay)


def corpus(args) -> None:
    """The whole fine-tuned model's probabilities for every sentence of each corpus vector file (event_labels corpus), in
    that file's order of unique sentences, one file per chunk in finetune/corpus/; a rerun resumes. On the GPU the model
    runs in half precision, checked first against full precision on 64 teacher sentences."""
    import torch

    if args.device == "cuda":
        el.gpu_capped()
    saved = torch.load(OUT / "final.pt", weights_only=False, map_location="cpu")
    tokenizer, model = model_parts()
    model.encoder.layer[CUT:].load_state_dict(saved["layers"])
    head = torch.nn.Linear(1024, len(saved["labels"]))
    head.load_state_dict(saved["head"])
    model, head = model.to(args.device).eval(), head.to(args.device).eval()

    def probs(unique: list[str]) -> np.ndarray:
        order, out = np.argsort([len(t) for t in unique], kind="stable"), np.zeros((len(unique), head.out_features), np.float32)
        for b in range(0, len(unique), el.BATCH):
            batch_started = time.monotonic()
            rows = order[b:b + el.BATCH]
            x = tokenizer([unique[i] for i in rows], truncation=True, max_length=el.MAX_TOKENS, padding=True, return_tensors="pt").to(args.device)
            with torch.inference_mode():
                out[rows] = torch.sigmoid(head(model(**x).last_hidden_state[:, 0]).float()).cpu().numpy()
            assert np.isfinite(out[rows]).all(), "non-finite probabilities; chunk was not saved"
            if args.device == "cuda":
                rest_batch(batch_started, len(rows), args.rate, args.pause)
        return out

    if args.device == "cuda":
        sample = data()[0][:64]
        full = probs(sample)
        model, head = model.half(), head.half()
        drift = float(np.abs(probs(sample) - full).max())
        assert drift < 0.02, f"half precision moves a probability by {drift:.3f}"
        print(f"half precision checked: largest change {drift:.4f}", flush=True)
    store = OUT / "corpus"
    store.mkdir(exist_ok=True)
    paths = [p for p in sorted((el.CORPUS / "vectors").glob("[0-9][0-9][0-9][0-9].npz")) if not (store / p.name).exists()]
    texts = el.market_features.release_texts({d for p in paths for d in np.load(p)["ids"]})
    started, done = time.monotonic(), 0
    for path in paths:
        z = np.load(path)
        sents = [el.sentences(*texts[d][:2]) for d in z["ids"]]
        unique = list(dict.fromkeys(s for ss in sents for s in ss))
        at = {s: i for i, s in enumerate(unique)}
        assert len(unique) == len(z["vectors"]) and [at[s] for ss in sents for s in ss] == z["rows"].tolist(), f"{path.name} no longer matches the export"
        tmp = store / f"{path.stem}.tmp.npz"
        np.savez(tmp, ids=z["ids"], counts=z["counts"], rows=z["rows"], probs=probs(unique).astype(np.float16))
        tmp.replace(store / path.name)
        done += len(unique)
        print(f"{path.name}: {len(unique)} sentences, {done / (time.monotonic() - started):.1f} sentences/s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, help="isolated reviewed training round; preserves the v1 artifacts")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cache")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--rate", type=float, default=500, help="maximum GPU sentences per second")
    p.set_defaults(run=cache)
    p = sub.add_parser("cv")
    p.add_argument("--folds", default=",".join(map(str, range(el.FOLDS))))
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--rate", type=float, default=500, help="maximum GPU sentences per second")
    p.set_defaults(run=cv)
    p = sub.add_parser("compare")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.set_defaults(run=compare)
    for name, run in (("final", final), ("corpus", corpus)):
        p = sub.add_parser(name)
        p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
        p.add_argument("--pause", type=float, default=el.mr.PAUSE, help="seconds of GPU rest after each batch (corpus)")
        p.add_argument("--rate", type=float, default=500, help="maximum sentences per second on the GPU (default: 500); 0 for unlimited")
        p.set_defaults(run=run)
    args = parser.parse_args()
    if hasattr(args, "rate") and (not np.isfinite(args.rate) or args.rate < 0 or not np.isfinite(getattr(args, "pause", 0)) or getattr(args, "pause", 0) < 0):
        parser.error("--rate and --pause must be finite and nonnegative")
    if args.run_dir is not None:
        configure_round(args.run_dir)
    args.run(args)


if __name__ == "__main__":
    main()
