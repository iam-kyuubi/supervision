"""Temporary probe: random scenes, supervision metrics against pycocotools."""

import numpy as np
import pytest

from supervision.config import ISCROWD_DATA_FIELD
from supervision.detection.core import Detections
from supervision.metrics import MeanAveragePrecision, MeanAverageRecall, MetricTarget
from tests.metrics.coco_reference import evaluate_detections


def _boxes(rng, n, scale):
    xy = rng.integers(0, 300, size=(n, 2)).astype(float)
    wh = rng.integers(1, scale, size=(n, 2)).astype(float)
    return np.hstack([xy, xy + wh])


def _scene(rng, crowd, masks, ties):
    nt = int(rng.integers(0, 7))
    tb = _boxes(rng, nt, 120)
    np_ = int(rng.integers(0, 9))
    near = tb[rng.integers(0, nt, size=np_)] + rng.normal(0, 4, (np_, 4)) if nt else _boxes(rng, np_, 120)
    pb = np.where(rng.random((np_, 1)) < 0.7, near, _boxes(rng, np_, 120)) if np_ else np.zeros((0, 4))
    pb = np.round(np.sort(pb.reshape(-1, 2, 2), axis=1).reshape(-1, 4))
    pb[:, 2:] = np.maximum(pb[:, 2:], pb[:, :2] + 1)
    conf = rng.random(np_)
    if ties:
        conf = np.round(conf, 1)
    t = Detections(xyxy=tb.reshape(-1, 4), class_id=rng.integers(0, 3, nt))
    p = Detections(xyxy=pb.reshape(-1, 4), class_id=rng.integers(0, 3, np_), confidence=conf)
    if crowd:
        t.data[ISCROWD_DATA_FIELD] = (rng.random(nt) < 0.25).astype(int)
    if masks:
        for d in (t, p):
            m = np.zeros((len(d), 420, 420), dtype=bool)
            for i, (x1, y1, x2, y2) in enumerate(d.xyxy.astype(int)):
                m[i, max(y1, 0):y2, max(x1, 0):x2] = True
            d.mask = m
    return p, t


CASES = [(s, c, m, ti) for s in range(60) for c, m, ti in [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 0)]]


@pytest.mark.parametrize(("seed", "crowd", "masks", "ties"), CASES)
def test_probe(seed, crowd, masks, ties):
    rng = np.random.default_rng(seed)
    scenes = [_scene(rng, crowd, masks, ties) for _ in range(int(rng.integers(1, 4)))]
    preds = [s[0] for s in scenes]
    targs = [s[1] for s in scenes]
    tgt = MetricTarget.MASKS if masks else MetricTarget.BOXES
    m = MeanAveragePrecision(metric_target=tgt)
    r = MeanAverageRecall(metric_target=tgt)
    for p, t in zip(preds, targs):
        m.update(p, t)
        r.update(p, t)
    mr = m.compute()
    rr = r.compute()
    ref = evaluate_detections(preds, targs, tgt).stats
    ours = [mr.map50_95, mr.map50, mr.map75, mr.small_objects.map50_95,
            mr.medium_objects.map50_95, mr.large_objects.map50_95, *rr.recall_scores]
    ours = np.array(ours, dtype=float)
    ref = np.array(ref[:9], dtype=float)
    ok = np.isclose(ours, ref, atol=1e-6) | (np.isnan(ours) & (ref < 0)) | ((ours == 0) & (ref < 0)) | ((ours < 0) & (ref < 0))
    assert ok.all(), f"PROBE-MISMATCH seed={seed} crowd={crowd} masks={masks} ties={ties} idx={np.where(~ok)[0].tolist()} ours={np.round(ours,4).tolist()} ref={np.round(ref,4).tolist()}"
