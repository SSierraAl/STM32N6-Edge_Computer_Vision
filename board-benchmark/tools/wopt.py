"""Weight optimisation for INT8 in the ST scheme (int8 per-channel symmetric weights, int8 per-tensor asymmetric activations).
Two methods, both without labels, FP32 model as teacher:
  brecq  block-wise reconstruction with learned rounding (core of BRECQ/AdaRound, without the Fisher weighting): only the rounding direction of each weight changes
  qat    quantization-aware training with simulated INT8 weights and activations, distillation from the FP32 teacher, optional selection of layers,
         a pull towards the original weights, best checkpoint by held-out loss
Export: the optimised weights are written back into the FP32 ONNX file ("baked"). Quantization then runs through the tested ONNX Runtime path (quant_qdq.py),
so the ST compiler sees the same kind of file as for all other variants.
usage: wopt.py brecq <pt> <fp32.onnx> <out.onnx> [iters_per_block=250]
       wopt.py qat   <pt> <fp32.onnx> <out.onnx> [iters=600] [train=all|topk:N:<decompose.json>] [lr=1e-5] [beta=0.0]"""
import sys, json, copy, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, onnx, cv2
from onnx import numpy_helper as nh
from pathlib import Path
from ultralytics import YOLO
torch.set_num_threads(3)
torch.manual_seed(0)
np.random.seed(0)
W = Path(__file__).resolve().parents[1]
mode, pt, fp_onnx, out_onnx = sys.argv[1:5]
A = sys.argv[5:]
S = 256
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

def load_model():
    m = YOLO(pt).model.float().eval().fuse()
    m.model[-1].training = True                       # head returns the three raw maps (box logits + class logits) instead of decoded boxes
    return m
T = load_model()
M = copy.deepcopy(T)
for p in T.parameters():
    p.requires_grad = False
ONNX = onnx.load(fp_onnx)
INIT = {i.name: i for i in ONNX.graph.initializer}
CONVS = {n: mod for n, mod in M.named_modules() if isinstance(mod, nn.Conv2d) and n + ".weight" in INIT}       # the 64 convs that get quantized
for n, mod in CONVS.items():
    assert np.allclose(nh.to_array(INIT[n + ".weight"]), mod.weight.detach().numpy(), atol=1e-6), n
log("quantized convs", len(CONVS))

# ---- data: val2017 images 800..4999 for training, 0..299 are the calibration images. Test images (300..799) are never touched here.
IMGS = sorted((W/"data/val2017").glob("*.jpg"))
TRAIN, HOLD = IMGS[1000:5000], IMGS[800:1000]
def load(p, flip=False):
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    r = min(S/h, S/w)
    nw, nh_ = round(w*r), round(h*r)
    o = np.full((S, S, 3), 114, np.uint8)
    dw, dh = (S-nw)//2, (S-nh_)//2
    o[dh:dh+nh_, dw:dw+nw] = cv2.resize(im, (nw, nh_))
    return o[:, ::-1].copy() if flip else o
def batch(paths, aug=False):
    return torch.from_numpy(np.stack([load(p, aug and np.random.rand() < 0.5) for p in paths])).permute(0, 3, 1, 2).float() / 255
CAL = torch.from_numpy(np.load(W/"work/calib_u8_256.npy")[:128]).permute(0, 3, 1, 2).float() / 255

# ---- quantizers
def wscale(w):
    return w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / 127
def wq_ste(w):
    s = wscale(w)
    q = torch.clamp(torch.round(w / s), -127, 127) * s
    return w + (q - w).detach()
def aq_ste(x, lo, hi):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    s = max((hi - lo) / 255, 1e-12)
    zp = round(-128 - lo / s)
    q = (torch.clamp(torch.round(x / s) + zp, -128, 127) - zp) * s
    xc = torch.clamp(x, (-128 - zp) * s, (127 - zp) * s)
    return xc + (q - xc).detach()

def bake(model):
    """write the model's conv weights (already on the INT8 grid) and biases into a copy of the FP32 ONNX"""
    o = copy.deepcopy(ONNX)
    I = {i.name: i for i in o.graph.initializer}
    sd = dict(model.named_modules())
    for n in CONVS:
        w = sd[n].weight.detach()
        s = wscale(w)
        wq = (torch.clamp(torch.round(w / s), -127, 127) * s).numpy().astype(np.float32)
        I[n + ".weight"].CopyFrom(nh.from_array(wq, n + ".weight"))
        if sd[n].bias is not None and n + ".bias" in I:
            I[n + ".bias"].CopyFrom(nh.from_array(sd[n].bias.detach().numpy().astype(np.float32), n + ".bias"))
    onnx.save(o, out_onnx)
    log("saved", out_onnx)

def dist(a, b):
    """distance between student and teacher head maps, box channels and class channels weighted equally"""
    l = 0.0
    for x, y in zip(a, b):
        for sl in (slice(0, 64), slice(64, None)):
            l = l + Fn.mse_loss(x[:, sl], y[:, sl]) / y[:, sl].var().clamp_min(1e-8)
    return l / len(a)

if mode == "brecq":
    IT = int(A[0]) if A else 250
    rep = []
    blocks = [(i, b) for i, b in enumerate(M.model) if any(isinstance(x, nn.Conv2d) and x in CONVS.values() for x in b.modules())]
    for bi, blk in blocks:
        tblk = T.model[bi]
        cap = {}
        # the head overwrites its input list in place, so the input is copied before the block runs. Captured in chunks to keep memory low.
        h0_ = tblk.register_forward_pre_hook(lambda mod, inp: cap.setdefault("x", []).append(list(inp[0]) if isinstance(inp[0], (list, tuple)) else inp[0]))
        h1 = tblk.register_forward_hook(lambda mod, inp, outp: cap.setdefault("y", []).append(list(outp) if isinstance(outp, (list, tuple)) else [outp]))
        with torch.no_grad():
            for i in range(0, len(CAL), 32):
                T(CAL[i:i+32])
        h0_.remove()
        h1.remove()
        X = [torch.cat([c[k] for c in cap["x"]]) for k in range(len(cap["x"][0]))] if isinstance(cap["x"][0], list) else torch.cat(cap["x"])
        Y = [torch.cat([c[k] for c in cap["y"]]) for k in range(len(cap["y"][0]))]
        convs = [x for x in blk.modules() if isinstance(x, nn.Conv2d) and any(x is c for c in CONVS.values())]
        st = []                                            # per conv: scale, floor, learnable V, frozen mask (largest weight of each channel keeps its place so the scale stays the same)
        for c in convs:
            w = c.weight.detach()
            s = wscale(w)
            f = torch.floor(w / s)
            r = w / s - f
            V = nn.Parameter(-torch.log(1.2 / (r.clamp(0.01, 0.99) + 0.1) - 1))
            fix = (w.abs() >= w.abs().amax(dim=(1, 2, 3), keepdim=True) * (1 - 1e-6))
            st.append((c, s, f, V, fix, torch.round(w / s)))
        hard = lambda V: torch.clamp(torch.sigmoid(V) * 1.2 - 0.1, 0, 1)
        def setw(final=False):
            for c, s, f, V, fix, rn in st:
                h = (hard(V) >= 0.5).float() if final else hard(V)
                q = torch.where(fix, rn, torch.clamp(f + h, -127, 127))
                c._w = q * s
        orig = {c: c.forward for c in convs}
        for c in convs:
            c.forward = (lambda x, c=c: Fn.conv2d(x, c._w, c.bias, c.stride, c.padding, c.dilation, c.groups))
        def fwd(idx):
            xin = [t[idx] for t in X] if isinstance(X, (list, tuple)) else X[idx]
            o = blk(xin)
            return o if isinstance(o, (list, tuple)) else [o]
        def loss_rec(idx):
            return sum(Fn.mse_loss(a, b[idx]) for a, b in zip(fwd(idx), Y))
        with torch.no_grad():
            for c, s, f, V, fix, rn in st:
                c._w = torch.clamp(rn, -127, 127) * s
            e0 = float(loss_rec(torch.arange(len(CAL))))
        opt = torch.optim.Adam([V for _, _, _, V, _, _ in st], lr=1e-2)
        for it in range(IT):
            idx = torch.randint(0, len(CAL), (16,))
            setw()
            beta = 20 - (20 - 2) * max(0, it - 0.2 * IT) / (0.8 * IT)
            reg = sum((1 - (2 * hard(V) - 1).abs().pow(beta)).sum() for _, _, _, V, _, _ in st) if it >= 0.2 * IT else 0.0
            l = loss_rec(idx) + 1e-4 * reg
            opt.zero_grad()
            l.backward()
            opt.step()
        with torch.no_grad():
            setw(final=True)
            e1 = float(loss_rec(torch.arange(len(CAL))))
            flips = 0
            tot = 0
            use = e1 < e0                                    # keep nearest rounding for this block if the learned rounding is not better
            for c, s, f, V, fix, rn in st:
                if use:
                    flips += int((c._w / s != rn).sum())
                    c.weight.copy_(c._w)
                else:
                    c.weight.copy_(torch.clamp(rn, -127, 127) * s)
                tot += c.weight.numel()
        for c in convs:
            c.forward = orig[c]
            del c._w
        rep.append({"block": bi, "convs": len(convs), "err_nearest": e0, "err_learned": e1, "used": bool(use), "flipped": flips, "weights": tot})
        log(f"block {bi:2d} convs {len(convs)} err {e0:.3e} -> {e1:.3e} {'used' if use else 'kept nearest'} flipped {flips}/{tot}")
    bake(M)
    json.dump(rep, open(str(Path(out_onnx).with_suffix(".json")), "w"), indent=1)

if mode == "qat":
    IT = int(A[0]) if A else 600
    sel = A[1] if len(A) > 1 else "all"
    LR = float(A[2]) if len(A) > 2 else 1e-5
    BETA = float(A[3]) if len(A) > 3 else 0.0
    names = list(CONVS)
    if sel.startswith("topk:"):
        _, k, jf = sel.split(":", 2)
        d = json.load(open(jf))
        sc = {n: 0.0 for n in names}
        def tomod(t):                                       # ONNX tensor name -> conv module that produces it
            p = [x for x in t.strip("/").split("/") if x]
            q = []
            for x in p:
                if x in ("act", "conv") or x.endswith("_output_0"):
                    break
                q.append(x)
            c = ".".join(q)
            return c + ".conv" if c + ".conv" in sc else (c if c in sc else None)
        for e in d["weights"]:
            sc[e["layer"][:-len(".weight")]] += e["box"] + e["cls"]
        for e in d["activations"]:
            mname = tomod(e["tensor"])
            if mname:
                sc[mname] += e["box"] + e["cls"]
        names = sorted(sc, key=lambda n: -sc[n])[:int(k)]
    log("trainable convs", len(names), names[:8])
    for p in M.parameters():
        p.requires_grad = False
    params = []
    for n in names:
        params += [CONVS[n].weight] + ([CONVS[n].bias] if CONVS[n].bias is not None else [])
    for p in params:
        p.requires_grad = True
    W0 = {n: CONVS[n].weight.detach().clone() for n in names}
    # activation observers: input image, every conv output, every SiLU output. Calibration = average of per-batch min and max.
    R = {}
    state = {"mode": "off"}
    def obs(key):
        def hook(mod, inp, outp):
            if state["mode"] == "cal":
                R.setdefault(key, []).append((float(outp.min()), float(outp.max())))
            elif state["mode"] == "q":
                lo, hi = R[key]
                return aq_ste(outp, lo, hi)
        return hook
    for n, c in CONVS.items():
        c.register_forward_hook(obs(n))
    for n, mod in M.named_modules():
        if hasattr(mod, "act") and isinstance(getattr(mod, "conv", None), nn.Conv2d) and not isinstance(mod.act, nn.Identity):
            mod.act = copy.deepcopy(mod.act)                # Ultralytics shares one SiLU object between all layers, each layer needs its own for its own range
            mod.act.register_forward_hook(obs(n + ".act"))
    for n, c in CONVS.items():
        c.forward = (lambda x, c=c: Fn.conv2d(x, wq_ste(c.weight) if state["mode"] != "off" else c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups))
    def student(x):
        if state["mode"] == "q":
            x = aq_ste(x, 0.0, 1.0)
        return M(x)
    state["mode"] = "cal"
    with torch.no_grad():
        for i in range(0, 128, 16):
            student(CAL[i:i+16])
    R = {k: (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))) for k, v in R.items()}
    state["mode"] = "q"
    HX = batch(HOLD[:96])
    with torch.no_grad():
        HY = [t.clone() for t in T(HX)]
    def hold():
        with torch.no_grad():
            return float(np.mean([float(dist(student(HX[i:i+32]), [t[i:i+32] for t in HY])) for i in range(0, 96, 32)]))
    h0 = hold()
    best = (h0, copy.deepcopy({n: (CONVS[n].weight.detach().clone(), None if CONVS[n].bias is None else CONVS[n].bias.detach().clone()) for n in names}))
    hist = [(0, h0)]
    log(f"held-out loss with PTQ weights {h0:.4f}")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, IT, LR * 0.1)
    bad = 0
    perm = np.random.permutation(len(TRAIN))
    for it in range(1, IT + 1):
        x = batch([TRAIN[j] for j in perm[(it * 16) % (len(TRAIN) - 16):][:16]], aug=True)
        with torch.no_grad():
            y = T(x)
        l = dist(student(x), y)
        if BETA:
            l = l + BETA * sum(((CONVS[n].weight - W0[n]) ** 2).sum() / (W0[n] ** 2).sum() for n in names) / len(names)
        opt.zero_grad()
        l.backward()
        opt.step()
        sched.step()
        if it % 50 == 0:
            h = hold()
            hist.append((it, h))
            log(f"it {it} train {float(l):.4f} held-out {h:.4f}")
            if h < best[0] - 1e-4:
                best = (h, {n: (CONVS[n].weight.detach().clone(), None if CONVS[n].bias is None else CONVS[n].bias.detach().clone()) for n in names})
                bad = 0
            else:
                bad += 1
                if bad >= 4:
                    log("early stop")
                    break
    with torch.no_grad():
        for n, (w, b) in best[1].items():
            CONVS[n].weight.copy_(w)
            if b is not None:
                CONVS[n].bias.copy_(b)
    drift = float(np.mean([float(((CONVS[n].weight - W0[n]) ** 2).sum().sqrt() / (W0[n] ** 2).sum().sqrt()) for n in names]))
    log(f"best held-out {best[0]:.4f} (PTQ {h0:.4f}), mean relative weight change {drift:.4%}")
    state["mode"] = "off"
    bake(M)
    json.dump({"iters": IT, "select": sel, "lr": LR, "beta": BETA, "trainable": names, "heldout_ptq": h0, "heldout_best": best[0], "history": hist, "weight_change": drift},
              open(str(Path(out_onnx).with_suffix(".json")), "w"), indent=1)
