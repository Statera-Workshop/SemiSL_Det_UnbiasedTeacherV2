"""semidet.py - semi-supervised object detection on KITTI_5k, first-pass convergence check (S).

    python p3/semidet.py --model stac   # stac humble_teacher pseco consistent_teacher efficient_teacher ut_v2 labelmatch
                                        # B (12-28): csd instant_teaching ismt mixteacher rethinking_pl
Data: data/kdet.npz (p3/prep_p3kdet.py), KITTI_5k 160 x 512, classes Car / Pedestrian / Cyclist; a fixed 10 % of the
train frames labelled (split seed 777), the rest unlabelled. Metric: val mAP50. Detector: detkit CenterNet-lite
(ResNet-18 ImageNet) for every method (the papers use Faster R-CNN / FCOS / YOLOv5; the semi-supervised part is
what is implemented here, on one shared detector).
Reference: the same detector trained on the labelled 10 % only, same steps (STAC also uses it as its teacher).
Pass: training loss decreased and mAP50 above that reference.
Online-teacher methods: burn-in on labelled data for 1/4 of the steps, then an EMA teacher (0.999) labels the weak
view and the student learns from the strong view (photometric + cutout) together with the labelled loss.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, finish, loss_decreased, make_run, seed  # noqa: E402
from detkit import CenterNet, decode, det_loss, dets_to_boxes, evaluate, flip, iou, strong, targets, to_x  # noqa: E402
from sslkit import ema  # noqa: E402

NOTES = {
    "stac": "STAC (Sohn et al. 2020): supervised teacher, offline hard pseudo-labels (score >= 0.5) for all "
            "unlabelled frames, student on labelled + strongly augmented unlabelled frames",
    "humble_teacher": "Humble Teacher (Tang et al. 2021): EMA teacher, soft heat-map targets (quality-focal loss) "
                      "instead of hard pseudo boxes, regression at teacher peaks > 0.5",
    "pseco": "PseCo (Li et al. 2022) reduced: pseudo boxes (>= 0.5) weighted by teacher score (prediction-guided "
             "assignment), multi-view scale-invariant learning as heat-map consistency between the 0.5x-rescaled "
             "strong view and the teacher",
    "consistent_teacher": "Consistent-Teacher (Wang et al. 2023) reduced: per-class adaptive threshold from a "
                          "2-component GMM on the recent teacher scores (queue 2000), no feature alignment module",
    "efficient_teacher": "Efficient Teacher (Xu et al. 2023) reduced: pseudo-label assigner with two thresholds - "
                         "reliable (>= 0.5) hard targets with regression, uncertain (0.1-0.5) soft classification only",
    "ut_v2": "Unbiased Teacher v2 (Liu et al. 2022): anchor-free student with a size log-variance head (Laplace "
             "NLL), pseudo regression only where the teacher's uncertainty is below its median (listen-to-student)",
    "labelmatch": "LabelMatch (Chen et al. 2022) reduced: per-class thresholds re-estimated every 500 steps so the "
                  "pseudo boxes per frame match the labelled class distribution (distribution-consistency "
                  "re-sampling), no proposal self-assignment",
}


NOTES.update({
    "csd": "CSD (Jeong et al. 2019): consistency-based, no teacher - flip consistency (MSE of the sigmoid heat-maps "
           "of an unlabelled image and its flipped copy, flipped back), background elimination (only cells whose "
           "max class probability > 0.5), weight ramped up over the first quarter",
    "instant_teaching": "Instant-Teaching (Zhou et al. 2021) reduced: EMA teacher pseudo boxes (>= 0.5) on two "
                        "unlabelled images; the student learns on their strong-augmented mixup (0.5 / 0.5) with "
                        "the union of both box sets. Workshop: co-rectification with a second model omitted",
    "ismt": "ISMT (Yang et al. 2021) reduced: two EMA teachers (decay 0.999 and 0.99) - their sigmoid heat-maps "
            "are averaged before decoding (pseudo boxes >= 0.5), mean-teacher interaction of the two rounds",
    "mixteacher": "MixTeacher (Liu et al. 2023) reduced: mixed-scale teacher - heat-maps from the image at scale "
                  "1.0 and 0.75 (resized back) are combined by element-wise max before decoding (>= 0.5). "
                  "Workshop: the student's multi-scale branch and promotion loss are omitted",
    "dsl": "DSL (Chen et al. 2022) reduced: dense pseudo labels - the EMA teacher's sigmoid heat-map itself "
           "(no box decoding) is the soft target of the student's heat-map on the strong view at every cell whose "
           "teacher score >= 0.4 (adaptive filtering: per-class threshold = max(0.4, mean + std of the batch)); "
           "box size / offset (and heat-map peaks) also learned from teacher boxes >= 0.5, weight 0.5",
    "rethinking_pl": "Rethinking Pseudo Labels (Li et al. 2022) reduced: certainty-aware pseudo labels - teacher "
                     "boxes >= 0.3 weighted by score x localisation certainty (IoU with the best same-class box "
                     "predicted on the flipped image, flipped back), kept when the weight >= 0.3; per-class "
                     "re-weighting by inverse pseudo-label frequency",
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=150)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"semidet_{m}", "SEMISL_A", "S-train", a.max_min)
    try:
        z = np.load(DATA / "kdet.npz")
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES[m])
    xall, ball = torch.from_numpy(z["x_train"]), torch.from_numpy(z["b_train"])
    xva, bva = torch.from_numpy(z["x_val"]), torch.from_numpy(z["b_val"])
    lab = np.random.default_rng(777).choice(len(xall), max(2, len(xall) // 10), replace=False)
    unl = np.setdiff1d(np.arange(len(xall)), lab)
    xl, bl, xu = xall[lab], ball[lab], xall[unl]

    def lbatch():
        i = rng.choice(len(xl), a.bs)
        x, b = to_x(xl[i].to(dev)), bl[i]
        if rng.random() < 0.5:
            x, b = flip(x, b)
        return x, b

    def ubatch():
        x = to_x(xu[rng.choice(len(xu), a.bs)].to(dev))
        return x.flip(-1) if rng.random() < 0.5 else x

    try:
        sup = CenterNet().to(dev)
    except Exception as e:
        return finish(run, "blocked", f"backbone weights: {type(e).__name__}", notes=NOTES[m])
    opt = torch.optim.AdamW(sup.parameters(), 2e-4, weight_decay=1e-4)
    for _ in range(a.steps):
        x, b = lbatch()
        loss = det_loss(sup(x), targets(b, dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
    ref = evaluate(sup, xva, bva, dev)
    notes = NOTES[m] + f"; {len(xl)} labelled / {len(xu)} unlabelled / {len(xva)} val frames"

    student = CenterNet(unc=m == "ut_v2").to(dev)
    opt = torch.optim.AdamW(student.parameters(), 2e-4, weight_decay=1e-4)
    burn = 0 if m == "stac" else a.steps // 4
    teacher = None
    if m == "stac":                                                         # offline pseudo-labels
        sup.eval()
        pl = []
        with torch.no_grad():
            for i in range(0, len(xu), 32):
                pl.append(dets_to_boxes(decode(sup(to_x(xu[i:i + 32].to(dev)))), 0.5)[0])
        pl = torch.cat(pl)
        notes += f"; {int((pl[:, :, 0] >= 0).sum())} pseudo boxes"
    del sup
    lab_cnt = torch.bincount(bl[:, :, 0][bl[:, :, 0] >= 0].long(), minlength=3).float() / len(bl)
    score_q = [[] for _ in range(3)]
    thr_c = torch.full((3,), 0.5)
    step = 0
    for step in range(a.steps):
        x, b = lbatch()
        out = student(x)
        loss = det_loss(out, targets(b, dev))
        if m == "ut_v2":                                                     # Laplace NLL on labelled sizes
            hm_, wh_, off_, reg_ = targets(b, dev)
            lv = out["unc"]
            loss = loss + ((((out["wh"] - wh_).abs() * torch.exp(-lv) + lv) * reg_).sum() /
                           reg_.sum().clamp_min(1)) * 0.1
        if m == "stac":
            j = rng.choice(len(xu), a.bs)
            xs = strong(to_x(xu[j].to(dev)))
            loss = loss + det_loss(student(xs), targets(pl[j], dev))
        elif m == "csd":
            if step >= burn:
                xu_ = ubatch()
                p1 = torch.sigmoid(student(xu_)["hm"])
                p2 = torch.sigmoid(student(xu_.flip(-1))["hm"]).flip(-1)
                bg = (torch.maximum(p1, p2).amax(1, keepdim=True) > 0.5).float().detach()
                w_ = min(1.0, (step - burn + 1) / max(1, a.steps // 4))
                loss = loss + w_ * ((p1 - p2) ** 2 * bg).sum() / bg.sum().clamp_min(1)
        elif step >= burn:
            if teacher is None:
                teacher = copy.deepcopy(student).eval()
                if m == "ismt":
                    teacher2 = copy.deepcopy(student).eval()
            xw = ubatch()
            xs = strong(xw.clone())
            with torch.no_grad():
                to = teacher(xw)
                if m == "ismt":
                    t2 = teacher2(xw)
                    pm = (torch.sigmoid(to["hm"]) + torch.sigmoid(t2["hm"])) / 2
                    to = dict(to, hm=torch.logit(pm.clamp(1e-5, 1 - 1e-5)))
                if m == "mixteacher":
                    xsm = F.interpolate(xw, scale_factor=0.75, mode="bilinear", align_corners=False)
                    hs_ = F.interpolate(torch.sigmoid(teacher(xsm)["hm"]), size=to["hm"].shape[-2:],
                                        mode="bilinear", align_corners=False)
                    to = dict(to, hm=torch.logit(torch.maximum(torch.sigmoid(to["hm"]), hs_).clamp(1e-5, 1 - 1e-5)))
                dets = decode(to)
            so = student(xs)
            if m == "humble_teacher":
                hb, hs = dets_to_boxes(dets, 0.5)
                tg = targets(hb, dev)
                tg = (torch.sigmoid(to["hm"]),) + tg[1:]
                loss = loss + det_loss(so, tg, soft=True)
            elif m == "pseco":
                hb, hs = dets_to_boxes(dets, 0.5)
                loss = loss + det_loss(so, targets(hb, dev, weights=hs))
                xsmall = F.interpolate(xs, scale_factor=0.5, mode="bilinear", align_corners=False)
                small = student(xsmall)["hm"]
                up = F.interpolate(small, size=to["hm"].shape[-2:], mode="bilinear", align_corners=False)
                loss = loss + F.mse_loss(torch.sigmoid(up), torch.sigmoid(to["hm"]))
            elif m == "consistent_teacher":
                for d in dets:
                    for c in range(3):
                        v = d[d[:, 0] == c][:, 1][:20].cpu().tolist()
                        score_q[c] = (score_q[c] + v)[-2000:]
                if step % 100 == 0:
                    from sklearn.mixture import GaussianMixture
                    for c in range(3):
                        if len(score_q[c]) > 50:
                            gm = GaussianMixture(2, random_state=0).fit(np.array(score_q[c])[:, None])
                            thr_c[c] = float(np.clip(gm.means_.max(), 0.2, 0.9))
                hb, hs = dets_to_boxes(dets, thr_c)
                loss = loss + det_loss(so, targets(hb, dev))
            elif m == "efficient_teacher":
                hb, hs = dets_to_boxes(dets, 0.5)
                ub, us = dets_to_boxes(dets, 0.1)
                unc = (us < 0.5) & (ub[:, :, 0] >= 0)
                ub[~unc] = -1
                hm_r = targets(hb, dev)
                hm_u = targets(ub, dev, weights=us)[0]
                loss = loss + det_loss(so, hm_r) + 0.5 * focal_soft(so["hm"], hm_u)
            elif m == "ut_v2":
                hb, hs = dets_to_boxes(dets, 0.5)
                tg = targets(hb, dev)
                lv_t = to["unc"].mean(1, keepdim=True)
                ok = (lv_t <= lv_t.median()).float()
                tg = tg[:3] + (tg[3] * ok,)
                loss = loss + det_loss(so, tg)
            elif m == "dsl":
                with torch.no_grad():
                    th = torch.sigmoid(to["hm"])
                    thr = torch.maximum(torch.full_like(th.mean((0, 2, 3)), 0.4),
                                        th.mean((0, 2, 3)) + th.std((0, 2, 3)))[None, :, None, None]
                    dmask = (th >= thr).float()
                ph = torch.sigmoid(so["hm"]).clamp(1e-4, 1 - 1e-4)
                ld = -(dmask * (th * ph.log() + (1 - th) * (1 - ph).log())).sum() / dmask.sum().clamp_min(1)
                neg = (1 - dmask) * ph ** 2 * (1 - ph).log().neg()
                hb, hs = dets_to_boxes(dets, 0.5)
                tg = targets(hb, dev)
                lreg = det_loss(so, tg)
                loss = loss + ld + neg.sum() / dmask.numel() * 10 + lreg * 0.5
            elif m == "instant_teaching":
                hb, hs = dets_to_boxes(dets, 0.5)
                xw2 = ubatch()
                with torch.no_grad():
                    hb2, _ = dets_to_boxes(decode(teacher(xw2)), 0.5)
                xm = 0.5 * xs + 0.5 * strong(xw2.clone())
                loss = loss + det_loss(student(xm), targets(torch.cat([hb, hb2], 1), dev))
            elif m == "ismt":
                hb, hs = dets_to_boxes(dets, 0.5)
                loss = loss + det_loss(so, targets(hb, dev))
            elif m == "mixteacher":
                hb, hs = dets_to_boxes(dets, 0.5)
                loss = loss + det_loss(so, targets(hb, dev))
            elif m == "rethinking_pl":
                with torch.no_grad():
                    dfl = decode(teacher(xw.flip(-1)))
                hb, hs = dets_to_boxes(dets, 0.3)
                fb, _ = dets_to_boxes(dfl, 0.3)
                _, fb = flip(xw[:1], fb)
                wt = torch.zeros_like(hs)
                for i_ in range(len(hb)):
                    for j_ in range(hb.shape[1]):
                        c = hb[i_, j_, 0]
                        if c < 0:
                            continue
                        cand = fb[i_][fb[i_, :, 0] == c]
                        if len(cand):
                            wt[i_, j_] = hs[i_, j_] * iou(hb[i_, j_, 1:][None], cand[:, 1:]).max()
                hb[wt < 0.3] = -1
                cnt_ = torch.bincount(hb[:, :, 0][hb[:, :, 0] >= 0].long(), minlength=3).float() + 1
                cw = (cnt_.sum() / (3 * cnt_))[hb[:, :, 0].clamp_min(0).long()]
                loss = loss + det_loss(so, targets(hb, dev, weights=(wt * cw).clamp(max=1)))
            else:                                                            # labelmatch
                if (step - burn) % 500 == 0:
                    with torch.no_grad():
                        pool = to_x(xu[rng.choice(len(xu), 64)].to(dev))
                        pd = torch.cat([d.cpu() for d in decode(teacher(pool))])
                    for c in range(3):
                        sc = pd[pd[:, 0] == c][:, 1].sort(descending=True).values
                        k = int(round(lab_cnt[c].item() * 64))
                        thr_c[c] = float(sc[min(max(k, 1), len(sc)) - 1]) if len(sc) else 0.5
                hb, hs = dets_to_boxes(dets, thr_c)
                loss = loss + det_loss(so, targets(hb, dev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 10.0)
        opt.step()
        if teacher is not None:
            ema(teacher, student, 0.999)
            if m == "ismt":
                ema(teacher2, student, 0.99)
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    val = evaluate(teacher if teacher is not None else student, xva, bva, dev)
    if m in ("consistent_teacher", "labelmatch"):
        notes += f"; final class thresholds {[round(float(t), 3) for t in thr_c]}"
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, mAP50 above the supervised-only reference" if ok else \
        ("no loss decrease" if not conv else "mAP50 not above the supervised-only reference")
    finish(run, "pass" if ok else "fail", reason, "val mAP50 (Car, Pedestrian, Cyclist)", val, ref,
           notes + f"; {step + 1} steps, evaluated with the {'EMA teacher' if teacher is not None else 'student'}")


def focal_soft(logit, t):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    w = (t > 0).float()
    return ((F.binary_cross_entropy(p, t, reduction="none") * (p - t).abs() ** 2) * w).sum() / w.sum().clamp_min(1)


if __name__ == "__main__":
    main()
