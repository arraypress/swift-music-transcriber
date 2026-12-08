# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "numpy", "pretty_midi", "mir_eval", "moduleconf", "scipy", "soundfile", "soxr"]
# ///
"""Upstream reference fixtures for the piano engine (Transkun V2).

    uv run Tools/transkun_fixtures.py --checkpoint DIR --transkun DIR AUDIO [--out Tests/MusicTranscriberTests/Fixtures/Piano]

From one clip (any rate, mono or stereo) it writes:

  stereo_44k.wav       the exact 16-bit stereo samples upstream transcribes: the clip resampled to
                       44.1 kHz with soxr (as transkun.transcribe does) and, to make the channels differ,
                       the right channel delayed by 10 ms. Upstream reads int16 / 2^15, which is what
                       AVAudioFile gives.
  features_1.f32       segment 1's front-end features, frames 0..<64 of [691][229][6].
  diag_1.f32           segment 1's one-frame scores, [90][691].
  ctx_1_sustain.f32    segment 1's ctx for the sustain track, [691][128].
  segments.json        per segment: forcedStartPos, the events transcribeFrames returned (start,
                       end, pitch, velocity, hasOnset, hasOffset; relative to the segment) and lastP.
  events.json          upstream's final events: start, end, pitch, velocity (pedals negative).
  crf.json             a synthetic semi-CRF case (4 tracks × 60 frames, forced starts) and
                       viterbiBackward's paths.
  refinement.json      logits and the onset/offset refinement upstream reads from them.

`PianoTests` holds the Swift pipeline to these.
"""
import argparse, json, math, os, sys, types
import numpy as np, torch, soundfile as sf, soxr

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True, help="directory with checkpoint.pt and model.conf (Transkun V2)")
ap.add_argument("--transkun", default=os.environ.get("TRANSKUN_DIR", "../Transkun"))
ap.add_argument("--out", default="Tests/MusicTranscriberTests/Fixtures/Piano")
ap.add_argument("audio")
args = ap.parse_args()

stub = types.ModuleType("torchaudio"); stub.functional = types.SimpleNamespace(
    melscale_fbanks=lambda n_freqs, f_min, f_max, n_mels, sample_rate, **_: torch.zeros(n_freqs, n_mels))
sys.modules["torchaudio"] = stub
sys.path.insert(0, args.transkun)
import moduleconf
from transkun.ModelTransformer import TransKun
from transkun.CRF.NeuralSemiCRFInterval import viterbiBackward
from transkun.Util import makeFrame

conf = moduleconf.parseFromFile(os.path.join(args.checkpoint, "model.conf"))["Model"].config
model = TransKun(conf=conf)
model.load_state_dict(torch.load(os.path.join(args.checkpoint, "checkpoint.pt"), map_location="cpu", weights_only=False)["state_dict"])
model.eval(); torch.set_grad_enabled(False)
os.makedirs(args.out, exist_ok=True)

# The clip, as upstream would read the file we write.
y, sr = sf.read(args.audio, dtype="float32")
if y.ndim > 1: y = y.mean(1)
if sr != 44100: y = soxr.resample(y, sr, 44100)
right = np.concatenate([np.zeros(441, np.float32), y[:-441]])
pcm = np.clip(np.round(np.stack([y, right], 1) * 32767), -32768, 32767).astype(np.int16)
sf.write(f"{args.out}/stereo_44k.wav", pcm, 44100, subtype="PCM_16")
x = torch.from_numpy(pcm.astype(np.float32) / 2**15)

# Record every segment's decode, and segment 1's tensors.
segments, captured = [], {}
original = model.transcribeFrames
def recording(frames, forcedStartPos=None, **kw):
    n = len(segments)
    if n == 1:
        mean = frames.mean(dim=[1, 2, 3], keepdim=True); std = frames.std(dim=[1, 2, 3], keepdim=True)
        f = model.framewiseFeatureExtractor((frames - mean) / (std + 1e-8)).contiguous().view(1, 691, 229, 6)
        captured["features"] = f[0, :64].numpy()
        crf, ctx = model.processFramesBatch(frames)
        captured["diag"] = torch.diagonal(crf.score, dim1=0, dim2=1).numpy()          # [90, 691]
        captured["ctx"] = ctx[0, 0].numpy()                                           # sustain track
    notes, lastP = original(frames, forcedStartPos=forcedStartPos, **kw)
    segments.append({"forced": list(forcedStartPos),
                     "events": [[e.start, e.end, e.pitch, e.velocity, bool(e.hasOnset), bool(e.hasOffset)] for e in notes[0]],
                     "lastP": [int(p) for p in lastP]})
    return notes, lastP
model.transcribeFrames = recording
events = model.transcribe(x)
captured["features"].astype("<f4").tofile(f"{args.out}/features_1.f32")
captured["diag"].astype("<f4").tofile(f"{args.out}/diag_1.f32")
captured["ctx"].astype("<f4").tofile(f"{args.out}/ctx_1_sustain.f32")
json.dump({"samples": int(x.shape[0]), "segments": segments}, open(f"{args.out}/segments.json", "w"))
json.dump([[e.start, e.end, e.pitch, e.velocity] for e in events], open(f"{args.out}/events.json", "w"))
print(f"[fixtures] {len(segments)} segments, {len(events)} events "
      f"({sum(e.pitch > 0 for e in events)} notes, {sum(e.pitch < 0 for e in events)} pedal presses)")

# A synthetic CRF case: scores [T, T, nBatch] as upstream lays them out (end, begin, track).
g = torch.Generator().manual_seed(7)
T, B = 60, 4
score = torch.randn(T, T, B, generator=g) * 2 - 0.3
noise = torch.zeros(T - 1, B)
starts = [0, 5, 31, 59]
paths = viterbiBackward(score, noise, starts)
json.dump({"frames": T, "starts": starts,
           "scores": score.permute(2, 1, 0).contiguous().flatten().tolist(),     # [track][begin][end]
           "diagonal": torch.diagonal(score, dim1=0, dim2=1).flatten().tolist(),  # [track][t]
           "paths": [[list(p) for p in path] for path in paths]}, open(f"{args.out}/crf.json", "w"))

# The refinement read-out on a sweep of logits, including the Taylor branch near zero.
logits = torch.tensor(np.concatenate([np.linspace(-30, 30, 121), np.linspace(-0.01, 0.01, 21)]), dtype=torch.float32)
mean = torch.distributions.ContinuousBernoulli(logits=logits).mean
shift = torch.clamp((mean - 0.5) / 0.99, -0.5, 0.5)
json.dump({"logits": logits.tolist(), "shift": shift.tolist()}, open(f"{args.out}/refinement.json", "w"))
print(f"[fixtures] wrote {args.out}")
