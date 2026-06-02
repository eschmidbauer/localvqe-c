#!/usr/bin/env python3
"""NumPy reference for LocalVQE v1.2 (version=3) streaming forward pass.

Tensors are stored as Fortran-order 4D arrays indexed A[i0,i1,i2,i3] with the
SAME flat memory layout as ggml (ne0 fastest), so reshape/permute/concat map
1:1 to the C engine. Used to validate the pure-C port against a trusted,
reuse-free reference.
"""
import sys, struct
import numpy as np

# ── GGUF reader (weights as F-order 4D arrays) ──────────────────────────────
def load_gguf(path):
    f = open(path, "rb")
    def u32(): return struct.unpack("<I", f.read(4))[0]
    def u64(): return struct.unpack("<Q", f.read(8))[0]
    def s():
        n = u64(); return f.read(n).decode()
    assert f.read(4) == b"GGUF"; assert u32() == 3
    nt = u64(); nk = u64()
    meta = {}
    def rdval(t):
        if t == 8: return s()
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return struct.unpack("<b", f.read(1))[0]
        if t in (4, 5): return struct.unpack("<i", f.read(4))[0]
        if t in (10, 11): return struct.unpack("<q", f.read(8))[0]
        if t in (0, 1): return struct.unpack("<b", f.read(1))[0]
        if t in (2, 3): return struct.unpack("<h", f.read(2))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        if t == 9:
            at = u32(); n = u64(); return [rdval(at) for _ in range(n)]
        raise Exception(t)
    for _ in range(nk):
        k = s(); t = u32(); meta[k] = rdval(t)
    tis = []
    for _ in range(nt):
        name = s(); nd = u32(); dims = [u64() for _ in range(nd)]
        tt = u32(); off = u64(); tis.append((name, dims, tt, off))
    pos = f.tell(); align = meta.get("general.alignment", 32)
    if pos % align: pos += align - (pos % align)
    weights = {}
    for name, dims, tt, off in tis:
        assert tt == 0, f"{name} not f32"
        n = 1
        for d in dims: n *= d
        f.seek(pos + off)
        data = np.frombuffer(f.read(n * 4), dtype="<f4").copy()
        ne = list(dims) + [1] * (4 - len(dims))
        weights[name] = data.reshape(ne, order="F")
    return meta, weights

# ── ops (F-order 4D, ne0 fastest = axis 0) ─────────────────────────────────
def conv2d(kernel, data, sF):
    kW, kH, IC, OC = kernel.shape
    W, H, ICd, N = data.shape
    OW = (W - kW) // sF + 1
    OH = (H - kH) + 1
    patches = np.empty((OW, OH, kW, kH, IC, N), dtype=np.float64)
    for kx in range(kW):
        for ky in range(kH):
            patches[:, :, kx, ky, :, :] = data[kx:kx + sF * OW:sF, ky:ky + OH, :, :]
    out = np.einsum("xyKJIN,KJIO->xyON", patches, kernel.astype(np.float64))
    return np.asfortranarray(out.astype(np.float32))

def matmul(a, b):  # a:(k,n), b:(k,m) -> (n,m); result[i,j]=sum_k a[k,j]*b[k,i]... ggml
    k, n = a.shape[0], a.shape[1]
    m = b.shape[1]
    A = a[:, :, 0, 0]  # (k,n)
    B = b[:, :, 0, 0]  # (k,m)
    C = (B.T @ A)      # (m,n) -> result[i,j]
    return np.asfortranarray(C.T[:, :, None, None].astype(np.float32))  # (n,m,1,1)

def pad_ext(a, p0l, p0r, p1l, p1r, p2l=0, p2r=0):
    return np.pad(a, ((p0l, p0r), (p1l, p1r), (p2l, p2r), (0, 0)))

def silu(x): return (x / (1.0 + np.exp(-x))).astype(np.float32)

def groupnorm(x, gamma, beta, eps=1e-5):
    F, T, C, _ = x.shape
    perm = np.transpose(x, (0, 2, 1, 3))            # (F,C,T,1)
    flat = perm.reshape(F * C, T, order="F")
    mean = flat.mean(0, keepdims=True)
    var = ((flat - mean) ** 2).mean(0, keepdims=True)
    normed = (flat - mean) / np.sqrt(var + eps)
    y = normed.reshape(F, C, T, 1, order="F")
    g = gamma.reshape(1, C, 1, 1, order="F"); b = beta.reshape(1, C, 1, 1, order="F")
    y = y * g + b
    return np.asfortranarray(np.transpose(y, (0, 2, 1, 3))).astype(np.float32)

class Stream:
    def __init__(self, meta, W):
        self.meta = meta; self.W = W
        self.conv_hist = {}
        self.s4d_hr = None; self.s4d_hi = None
        self.K_hist = None; self.ref_hist = None; self.smooth_hist = None
        self.ccm_hist = None

    def causal_conv(self, key, x, weight, bias, sF):
        F, _, C_in, _ = x.shape
        kW, kH = weight.shape[0], weight.shape[1]
        histT = kH - 1
        padl = (kW - 1) // 2; padr = kW - 1 - padl
        if key not in self.conv_hist:
            self.conv_hist[key] = np.zeros((F, histT, C_in, 1), order="F", dtype=np.float32)
        hist = self.conv_hist[key]
        cat = np.concatenate([hist, x], axis=1)       # (F,kH,C_in,1)
        self.conv_hist[key] = np.concatenate([hist[:, 1:], x], axis=1) if histT > 0 else x.copy()
        padded = pad_ext(cat, padl, padr, 0, 0)
        conv = conv2d(weight, padded, sF)
        return conv + bias.reshape(1, 1, -1, 1, order="F")

    def enc(self, prefix, x):
        W = self.W
        xn = groupnorm(x, W[prefix + ".norm.weight"], W[prefix + ".norm.bias"])
        y = self.causal_conv(prefix + ".c", xn, W[prefix + ".conv.weight"], W[prefix + ".conv.bias"], 2)
        y = silu(y)
        yn = groupnorm(y, W[prefix + ".resblock.norm.weight"], W[prefix + ".resblock.norm.bias"])
        res = self.causal_conv(prefix + ".r", yn, W[prefix + ".resblock.conv.weight"], W[prefix + ".resblock.conv.bias"], 1)
        return silu(res) + y

    def align(self, x_mic, x_ref):
        W = self.W; dmax = self.meta["localvqe.dmax"]
        F = x_mic.shape[0]; C = x_mic.shape[2]; H = W["align.pconv_mic.weight"].shape[3]
        if self.K_hist is None:
            self.K_hist = np.zeros((F, dmax - 1, H, 1), order="F", dtype=np.float32)
            self.ref_hist = np.zeros((F, dmax - 1, C, 1), order="F", dtype=np.float32)
            self.smooth_hist = np.zeros((dmax, 4, H, 1), order="F", dtype=np.float32)
        mic4 = x_mic.reshape(F, 1, C, 1, order="F")
        ref4 = x_ref.reshape(F, 1, C, 1, order="F")
        Q = conv2d(W["align.pconv_mic.weight"], mic4, 1) + W["align.pconv_mic.bias"].reshape(1, 1, H, 1, order="F")
        K = conv2d(W["align.pconv_ref.weight"], ref4, 1) + W["align.pconv_ref.bias"].reshape(1, 1, H, 1, order="F")
        Q = Q.reshape(F, 1, H, 1, order="F"); Kc = K.reshape(F, 1, H, 1, order="F")
        K_full = np.concatenate([self.K_hist, Kc], axis=1)       # (F,dmax,H,1)
        self.K_hist = np.concatenate([self.K_hist[:, 1:], Kc], axis=1)
        scale = 1.0 / np.sqrt(F)
        QK = K_full * Q                                          # broadcast over dmax
        sim = QK.sum(0, keepdims=True) * scale                   # (1,dmax,H,1)
        V = sim.reshape(dmax, 1, H, 1, order="F")
        V_full = np.concatenate([self.smooth_hist, V], axis=1)   # (dmax,5,H,1)
        self.smooth_hist = np.concatenate([self.smooth_hist[:, 1:], V], axis=1)
        Vp = pad_ext(V_full, 1, 1, 0, 0)
        Vc = conv2d(W["align.conv.1.weight"], Vp, 1) + W["align.conv.1.bias"].reshape(1, 1, 1, 1, order="F")
        Vc = Vc.reshape(dmax, 1, order="F")
        attn = np.exp(Vc - Vc.max(0)); attn = attn / attn.sum(0)  # softmax over dmax
        self._dbg_Kfull = K_full; self._dbg_attn = attn
        ref_full = np.concatenate([self.ref_hist, x_ref.reshape(F, 1, C, 1, order="F")], axis=1)
        self.ref_hist = np.concatenate([self.ref_hist[:, 1:], x_ref.reshape(F, 1, C, 1, order="F")], axis=1)
        self._dbg_reff = ref_full
        attn3 = attn.reshape(1, dmax, 1, 1, order="F")
        weighted = ref_full * attn3                              # (F,dmax,C,1)
        aligned = weighted.sum(1)                                # sum over dmax -> (F,C,1)
        return aligned.reshape(F, 1, C, 1, order="F").astype(np.float32)

    def bottleneck(self, x):
        W = self.W
        F, _, C, _ = x.shape; insz = C * F; H = W["bottleneck.input_proj.weight"].shape[1]
        if self.s4d_hr is None:
            self.s4d_hr = np.zeros(H, dtype=np.float32); self.s4d_hi = np.zeros(H, dtype=np.float32)
        flat = np.transpose(x, (0, 2, 1, 3)).reshape(insz, 1, order="F")
        v = matmul(W["bottleneck.input_proj.weight"], flat[:, :, None, None])[:, 0, 0, 0] + W["bottleneck.input_proj.bias"][:, 0, 0, 0]
        ar = W["bottleneck.a_real"][:, 0, 0, 0]; ai = W["bottleneck.a_imag"][:, 0, 0, 0]
        Br = W["bottleneck.B_real"][:, 0, 0, 0]; Bi = W["bottleneck.B_imag"][:, 0, 0, 0]
        Cr = W["bottleneck.C_real"][:, 0, 0, 0]; Ci = W["bottleneck.C_imag"][:, 0, 0, 0]
        D = W["bottleneck.D"][:, 0, 0, 0]
        hr, hi = self.s4d_hr, self.s4d_hi
        hr_new = ar * hr - ai * hi + Br * v
        hi_new = ar * hi + ai * hr + Bi * v
        y = Cr * hr_new - Ci * hi_new
        proj = matmul(W["bottleneck.output_proj.weight"], y[:, None, None, None])[:, 0, 0, 0] + W["bottleneck.output_proj.bias"][:, 0, 0, 0]
        fc = proj + D * flat[:, 0]
        self.s4d_hr = hr_new.astype(np.float32); self.s4d_hi = hi_new.astype(np.float32)
        resh = fc.reshape(F, C, 1, 1, order="F")
        return np.asfortranarray(np.transpose(resh, (0, 2, 1, 3))).astype(np.float32)

    def dec(self, prefix, x, x_en, is_last):
        W = self.W; F = x.shape[0]; C = x.shape[2]
        x_en_n = groupnorm(x_en, W[prefix + ".skip_norm.weight"], W[prefix + ".skip_norm.bias"])
        skip = conv2d(W[prefix + ".skip_conv.weight"], x_en_n.reshape(F, 1, C, 1, order="F"), 1) + W[prefix + ".skip_conv.bias"].reshape(1, 1, C, 1, order="F")
        y = x + skip.reshape(F, 1, C, 1, order="F")
        yn = groupnorm(y, W[prefix + ".resblock.norm.weight"], W[prefix + ".resblock.norm.bias"])
        res = self.causal_conv(prefix + ".r", yn, W[prefix + ".resblock.conv.weight"], W[prefix + ".resblock.conv.bias"], 1)
        res = silu(res) + y
        Cout = W[prefix + ".deconv.conv.weight"].shape[3] // 2
        rn = groupnorm(res, W[prefix + ".deconv.norm.weight"], W[prefix + ".deconv.norm.bias"])
        dc = self.causal_conv(prefix + ".d", rn, W[prefix + ".deconv.conv.weight"], W[prefix + ".deconv.conv.bias"], 1)
        dc = dc.reshape(F, 1, Cout, 2, order="F")
        # ggml permute(r1,0,2,3,1) -> dest ne (F,2,1,Cout); F-order transpose = inv perm (0,3,1,2)
        r2 = np.transpose(dc, (0, 3, 1, 2))           # (F,2,1,Cout)
        shuffled = np.asfortranarray(r2).reshape(2 * F, 1, Cout, 1, order="F")
        if not is_last: shuffled = silu(shuffled)
        return shuffled

    def ccm(self, mask, stft_in):
        F = mask.shape[0]
        VR = [1.0, -0.5, -0.5]; VI = [0.0, 0.86602540378, -0.86602540378]
        if self.ccm_hist is None:
            self.ccm_hist = np.zeros((F, 2, 2, 1), order="F", dtype=np.float32)
        stft_cur = np.transpose(stft_in, (2, 1, 0, 3))    # (F,1,2,1)
        stft_cur = np.asfortranarray(stft_cur)
        stft_full = np.concatenate([self.ccm_hist, stft_cur], axis=1)   # (F,3,2,1)
        self.ccm_hist = np.concatenate([self.ccm_hist[:, 1:], stft_cur], axis=1)
        xp = pad_ext(stft_full, 1, 1, 0, 0)               # (F+2,3,2,1)
        Hr = np.zeros((F, 1, 9, 1)); Hi = np.zeros((F, 1, 9, 1))
        for r in range(3):
            m_r = mask[:, :, r * 9:(r + 1) * 9, :]
            Hr += VR[r] * m_r; Hi += VI[r] * m_r
        er = np.zeros((F, 1, 1, 1)); ei = np.zeros((F, 1, 1, 1))
        for m in range(3):
            for n in range(3):
                ki = m * 3 + n
                hr = Hr[:, :, ki:ki + 1, :]; hi = Hi[:, :, ki:ki + 1, :]
                xr = xp[n:n + F, m:m + 1, 0:1, :]
                xi = xp[n:n + F, m:m + 1, 1:2, :]
                er += hr * xr - hi * xi
                ei += hr * xi + hi * xr
        return np.concatenate([er, ei], axis=2).astype(np.float32)   # (F,1,2,1)

    def frame(self, mic_win, ref_win, dump=False):
        W = self.W; meta = self.meta
        K = meta["localvqe.n_fft"]; F = meta["localvqe.n_freq_bins"]; c = meta["localvqe.power_law_c"]
        Wenc = W["encoder.conv.weight"].reshape(K, K, 1, 1, order="F")
        Wdec = W["decoder.linear.weight"]
        mic_pcm = np.asfortranarray(mic_win.reshape(K, 1, 1, 1))
        ref_pcm = np.asfortranarray(ref_win.reshape(K, 1, 1, 1))
        mic_in = matmul(Wenc, mic_pcm).reshape(2, 1, F, 1, order="F")
        ref_in = matmul(Wenc, ref_pcm).reshape(2, 1, F, 1, order="F")
        def fe(stft):
            eps = 1e-12
            mag2 = (stft ** 2).sum(0, keepdims=True) + eps
            mag = np.sqrt(mag2)
            s = np.exp(np.log(mag) * (c - 1.0)) / (1.0 + eps)
            scaled = stft * s
            return np.asfortranarray(np.transpose(scaled, (2, 1, 0, 3))).astype(np.float32)
        mic_fe = fe(mic_in); ref_fe = fe(ref_in)
        mic_e1 = self.enc("mic_enc1", mic_fe); mic_e2 = self.enc("mic_enc2", mic_e1)
        far_e1 = self.enc("far_enc1", ref_fe); far_e2 = self.enc("far_enc2", far_e1)
        aligned = self.align(mic_e2, far_e2)
        cat = np.concatenate([mic_e2, aligned], axis=2)
        mic_e3 = self.enc("mic_enc3", cat); mic_e4 = self.enc("mic_enc4", mic_e3); mic_e5 = self.enc("mic_enc5", mic_e4)
        bn = self.bottleneck(mic_e5)
        d5 = self.dec("dec5", bn, mic_e5, False)
        d4 = self.dec("dec4", d5, mic_e4, False)
        d3 = self.dec("dec3", d4, mic_e3, False)
        d2 = self.dec("dec2", d3, mic_e2, False)
        d1 = self.dec("dec1", d2, mic_e1, True)
        ccm_out = self.ccm(d1, mic_in)
        enhanced_out = np.asfortranarray(np.transpose(ccm_out, (2, 1, 0, 3)))   # (2,1,F,1)
        enh_flat = enhanced_out.reshape(K, 1, 1, 1, order="F")
        pcm = matmul(Wdec, enh_flat)[:, 0, 0, 0]
        if dump:
            for nm, t in [("d5", d5), ("d4", d4), ("d3", d3), ("d2", d2), ("d1", d1)]:
                np.asfortranarray(t).flatten(order="F").astype("<f4").tofile(f"/tmp/np_{nm}.f32")
            pcm.astype("<f4").tofile("/tmp/np_pcm.f32")
            np.asfortranarray(ccm_out).flatten(order="F").astype("<f4").tofile("/tmp/np_ccmout.f32")
            self.s4d_hr.astype("<f4").tofile("/tmp/np_s4dhr.f32")
            self.s4d_hi.astype("<f4").tofile("/tmp/np_s4dhi.f32")
            for nm, t in [("Kfull", self._dbg_Kfull), ("attn", self._dbg_attn), ("reffull", self._dbg_reff)]:
                np.asfortranarray(t).flatten(order="F").astype("<f4").tofile(f"/tmp/np_{nm}.f32")
        return pcm


def main():
    model, mic_npy, ref_npy, out_npy = sys.argv[1:5]
    dump_frame = int(sys.argv[5]) if len(sys.argv) > 5 else -1
    meta, W = load_gguf(model)
    mic = np.load(mic_npy); ref = np.load(ref_npy)
    K = meta["localvqe.n_fft"]; hop = meta["localvqe.hop_length"]
    st = Stream(meta, W)
    hist_m = np.zeros(hop, np.float32); hist_r = np.zeros(hop, np.float32)
    ola = np.zeros(K, np.float32)
    n_frames = len(mic) // hop
    out = np.zeros(len(mic), np.float32)
    for t in range(n_frames):
        win_m = np.concatenate([hist_m, mic[t * hop:(t + 1) * hop]]); hist_m = mic[t * hop:(t + 1) * hop].copy()
        win_r = np.concatenate([hist_r, ref[t * hop:(t + 1) * hop]]); hist_r = ref[t * hop:(t + 1) * hop].copy()
        enh = st.frame(win_m.astype(np.float32), win_r.astype(np.float32), dump=(t == dump_frame))
        ola += enh
        out[t * hop:(t + 1) * hop] = ola[:hop]
        ola = np.concatenate([ola[hop:], np.zeros(hop, np.float32)])
        if t % 50 == 0: print(f"frame {t}/{n_frames}", file=sys.stderr)
        if dump_frame >= 0 and t == dump_frame:
            print(f"dumped frame {t}, stopping", file=sys.stderr); break
    np.save(out_npy, out)
    print("saved", out_npy)

if __name__ == "__main__":
    main()
