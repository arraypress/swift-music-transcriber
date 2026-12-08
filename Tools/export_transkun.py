# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "numpy", "coreai-torch==0.4.2", "coreai-core==1.0.0b2", "pretty_midi", "mir_eval", "moduleconf", "scipy"]
# ///
"""Transkun V2 (Yan & Duan, MIT) → scribe-piano-transkun-float32.aimodel.

    uv run Tools/export_transkun.py [--checkpoint DIR] [--transkun DIR] [--out Tools/exports] [--install]

The checkpoint is the README's "Transkun V2" (`checkpointMSimpler`, trained on MAESTRO v3 WITH
pedal extension of notes; Google Drive id 1pxGpO8eCdFxMRrXi_YUh7_uC0Ae26coB), not the pip
package's default 2.0.pt (no extension). `--transkun` is a checkout of
https://github.com/Yujia-Yan/Transkun (default: `../Transkun` beside this repo, or $TRANSKUN_DIR);
only its model code is imported. torchaudio is stubbed: its one use, the mel filterbank, is a
buffer the checkpoint carries.

The asset has two entry points:

  backbone    log-mel features [1, 691, 229, 6] (one 16 s segment at 44.1 kHz, hop 1024; the six
              window channels) → the interval scorer's inputs for the 90 tracks (sustain, soft
              pedal, A0…C8): ctx [90, 691, 128] (for the velocity and refinement MLPs), q [90, 691,
              128] (already divided by √128), k [90, 691, 128] and diag [90, 691]. Upstream's score
              matrix is S[e, b] = (q_e · k_b)·|e − b| off the diagonal and diag on it; the host
              builds it, which keeps 90 × 691 × 691 floats out of the graph.
  parameters  a flat float vector: the six analysis windows [6, 4096] (Hann, then the five learned
              Gaussians evaluated as upstream does), the mel filterbank [2049, 229], then the
              velocity MLP (W1 [512, 384], b1, W2 [128, 512], b2) and the onset/offset refinement
              MLP (W1 [512, 384], b1, W2 [4, 512], b2), PyTorch layout.

Gain normalisation, framing, the FFTs and the log-mel, the semi-CRF Viterbi, the interval MLPs
and the segment stitching run in Swift (`TranskunFrontEnd`, `SemiCRF`, `PianoTranscriber`).
Nothing is re-authored: the exported module is upstream's Backbone and scorer map, asserted equal
to upstream's processFramesBatch before export.
"""
import argparse, math, os, shutil, sys, time, types, urllib.request, zipfile
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
DRIVE = "https://drive.usercontent.google.com/download?id=1pxGpO8eCdFxMRrXi_YUh7_uC0Ae26coB&export=download&confirm=t"
FRAMES = 691          # makeFrame on 16 s at 44.1 kHz, hop 1024: ceil(705600 / 1024) + 1

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default=str(HERE / "exports" / "transkun-v2" / "checkpointMSimpler"),
                help="directory holding checkpoint.pt and model.conf")
ap.add_argument("--transkun", default=os.environ.get("TRANSKUN_DIR", str(HERE.parent.parent / "Transkun")))
ap.add_argument("--out", default=str(HERE / "exports"))
ap.add_argument("--debug-layers", action="store_true",
                help="also output every encoder layer's activations (for per-layer parity; not for release)")
ap.add_argument("--install", action="store_true", help="copy the asset into ~/Library/Application Support/scribe/models")
args = ap.parse_args()

ckdir = Path(args.checkpoint)
if not (ckdir / "checkpoint.pt").exists():
    ckdir.parent.mkdir(parents=True, exist_ok=True)
    archive = ckdir.parent / "transkun-v2.zip"
    print(f"[export] downloading Transkun V2 (48 MB) to {archive}", flush=True)
    urllib.request.urlretrieve(DRIVE, archive)
    with zipfile.ZipFile(archive) as z: z.extractall(ckdir.parent)
    archive.unlink()

# torchaudio is only used for melscale_fbanks, whose result the checkpoint overwrites.
stub = types.ModuleType("torchaudio"); stub.functional = types.SimpleNamespace(
    melscale_fbanks=lambda n_freqs, f_min, f_max, n_mels, sample_rate, **_: torch.zeros(n_freqs, n_mels))
sys.modules["torchaudio"] = stub
sys.path.insert(0, args.transkun)
import moduleconf
from transkun.ModelTransformer import TransKun

conf = moduleconf.parseFromFile(str(ckdir / "model.conf"))["Model"].config
model = TransKun(conf=conf)
state = torch.load(ckdir / "checkpoint.pt", map_location="cpu", weights_only=False)
state = state.get("best_state_dict", state.get("state_dict"))
missing, unexpected = model.load_state_dict(state, strict=False)
assert not missing and not unexpected, (missing, unexpected)
model.eval(); torch.set_grad_enabled(False)
model.backbone.useGradientCheckpoint = False      # eval-time identical; torch.utils.checkpoint does not export
assert conf.fs == 44100 and conf.hopSize == 1024 and conf.windowSize == 4096 and conf.n_mels == 229
size = model.scorer.size                          # 128
nSym = len(model.targetMIDIPitch)                 # 90

class Backbone(nn.Module):
    """Upstream's Backbone plus the scorer's linear map, split as the scorer splits it."""
    def __init__(self, debug):
        super().__init__()
        self.backbone, self.map = model.backbone, model.scorer.map
        self.register_buffer("indices", torch.tensor(model.targetMIDIPitch))
        self.debug = debug
    def forward(self, features):                  # [1, T, 229, 6]
        ctx = self.backbone(features, outputIndices=self.indices)[0]     # [90, T, 128]
        q, k, diag = self.map(ctx).split([size, size, 1], dim=-1)
        q = q / math.sqrt(q.shape[-1])
        return ctx, q, k, diag.squeeze(-1)

net = Backbone(False).eval()

# --- Before anything is exported: the split module must reproduce upstream's processFramesBatch.
torch.manual_seed(0)
audio = torch.randn(1, 2, 16 * 44100) * 0.1
from transkun.Util import makeFrame
frames = makeFrame(audio, conf.hopSize, conf.windowSize)                 # [1, 2, 691, 4096]
assert frames.shape[-2] == FRAMES
crf, ctxRef = model.processFramesBatch(frames)
mean = frames.mean(dim=[1, 2, 3], keepdim=True); std = frames.std(dim=[1, 2, 3], keepdim=True)
features = model.framewiseFeatureExtractor((frames - mean) / (std + 1e-8)).contiguous()
features = features.view(1, *features.shape[-3:])
ctx, q, k, diag = net(features)
assert torch.equal(ctx, ctxRef[0]), "ctx differs from upstream"
S = torch.einsum("ped,pbd->peb", q, k)
idx = torch.arange(FRAMES)
S = S * (idx[:, None] - idx[None, :]).abs() + torch.diag_embed(diag)
Sref = crf.score.view(FRAMES, FRAMES, nSym).permute(2, 0, 1)
print(f"[export] ctx equals upstream; host-built score max |diff| {float((S - Sref).abs().max()):.3g}", flush=True)
assert torch.allclose(S, Sref, atol=1e-4, rtol=1e-5)
assert float(crf.noiseScore.abs().max()) == 0.0   # upstream's skip score is diag·0: always zero

# --- Constants the host needs, read from the checkpoint exactly as upstream evaluates them.
spec = model.framewiseFeatureExtractor.spectrogramExtractor
windows = torch.cat([spec.win.unsqueeze(0), spec.winGen.get().t()], dim=0)   # [6, 4096]
fb = model.framewiseFeatureExtractor.freq2mels                                # [2049, 229]
v, o = model.velocityPredictor, model.refinedOFPredictor
parameters = torch.cat([t.detach().flatten() for t in
                        [windows, fb, v[0].weight, v[0].bias, v[3].weight, v[3].bias,
                         o[0].weight, o[0].bias, o[3].weight, o[3].bias]]).float()
print(f"[export] parameters {parameters.numel()} floats", flush=True)

class Parameters(nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer("p", parameters.clone())
    def forward(self, probe):                     # a one-element input keeps torch.export happy
        return self.p + probe * 0

import coreai_torch
from coreai.runtime import AIModelAssetMetadata
t0 = time.time()
ex_net = torch.export.export(net, (features,)).run_decompositions(coreai_torch.get_decomp_table())
ex_params = torch.export.export(Parameters().eval(), (torch.zeros(1),)).run_decompositions(coreai_torch.get_decomp_table())
converter = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
converter.add_exported_program(ex_net, input_names=["features"], output_names=["ctx", "q", "k", "diag"], entrypoint_name="backbone")
converter.add_exported_program(ex_params, input_names=["probe"], output_names=["parameters"], entrypoint_name="parameters")

if args.debug_layers:
    class Layers(nn.Module):
        """Every stage of the backbone, for per-layer parity against PyTorch."""
        def __init__(self):
            super().__init__(); self.b = model.backbone
            self.register_buffer("indices", torch.tensor(model.targetMIDIPitch))
        def forward(self, features):
            b = self.b
            x = features.permute(0, 3, 1, 2)
            coordF = torch.arange(x.shape[-1]).float()
            pe = b.posEmbedBuilder(coordF).transpose(-1, -2).unsqueeze(-2)
            h = b.inputConv(x) + pe
            h = b.downConv(h).permute(0, 2, 3, 1)
            outs = [h]
            h = torch.nn.functional.pad(h, (0, 0, 1, 0, 1, 0))
            cT = torch.arange(h.shape[-3]).float(); cF = torch.arange(h.shape[-2]).float()
            h = h + b.posEmbedBuilderAttnTF(cT, cF)
            tgt = b.posEmbedBuilderAttnTE(cT, self.indices.float()).unsqueeze(0)
            hAll = torch.cat([h, tgt], dim=-2)
            for l in b.encoderLayers:
                hAll = l(hAll); outs.append(hAll)
            return tuple(outs)
    layers = Layers().eval()
    ref = model.backbone(features, outputIndices=torch.tensor(model.targetMIDIPitch))
    ex_layers = torch.export.export(layers, (features,)).run_decompositions(coreai_torch.get_decomp_table())
    converter.add_exported_program(ex_layers, input_names=["features"],
                                   output_names=["down"] + [f"layer{i}" for i in range(len(model.backbone.encoderLayers))],
                                   entrypoint_name="layers")

program = converter.to_coreai(); program.optimize()
meta = AIModelAssetMetadata()
meta.author = "Yujia Yan and Zhiyao Duan — Transkun V2 (pedal-extended checkpoint); Core AI export by MusicTranscriber"
meta.license = "MIT"
meta.model_description = ("Transkun V2 piano transcription (Yan & Duan, ISMIR 2024; trained on MAESTRO v3): backbone = log-mel "
                          "[1,691,229,6] → ctx/q/k [90,691,128], diag [90,691] for the semi-CRF interval scorer; parameters = "
                          "analysis windows, mel filterbank, velocity and refinement MLPs, flat.")
meta.creation_date = int(time.time())
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
asset = out / ("scribe-piano-transkun-debug.aimodel" if args.debug_layers else "scribe-piano-transkun-float32.aimodel")
if asset.exists(): shutil.rmtree(asset)
program.save_asset(asset, meta)
print(f"[export] saved {asset} ({sum(f.stat().st_size for f in asset.rglob('*'))/1e6:.0f} MB) in {time.time()-t0:.0f} s", flush=True)
if args.install and not args.debug_layers:
    dest = Path.home() / "Library/Application Support/scribe/models" / asset.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists(): shutil.rmtree(dest)
    shutil.copytree(asset, dest); print(f"[export] installed {dest}")
