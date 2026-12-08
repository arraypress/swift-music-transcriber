//
//  PianoTranscriber.swift
//  MusicTranscriber
//
//  Created by David Sherlock on 2026.
//
//  The piano specialist: Transkun V2 (Yujia Yan and Zhiyao Duan, MIT), the
//  checkpoint trained on MAESTRO v3 with notes extended by the sustain pedal.
//  Notes with velocity, the sustain pedal and the soft pedal, scored as
//  intervals by a semi-Markov CRF rather than thresholded frame by frame.
//
//  The transformer backbone and the scorer's projection run in the .aimodel;
//  the front end (TranskunFrontEnd), the score matrices and Viterbi decoding
//  (SemiCRF), the velocity and onset/offset-refinement MLPs on the chosen
//  intervals, and upstream's segment stitching (`TransKun.transcribe`:
//  16-second segments every 8 seconds, each decoded from the frame where the
//  previous one's last finished event ended) run here.
//

import Accelerate
import CoreAI
import Foundation

/// Piano notes with velocity, and sustain/soft-pedal presses, from audio.
public final class PianoTranscriber: @unchecked Sendable {

    /// The asset name the export writes and the installer expects.
    public static let assetName = "scribe-piano-transkun-float32.aimodel"

    /// Upstream's `targetMIDIPitch`: the sustain pedal (−64), the soft pedal
    /// (−67), then the 88 keys. One CRF track each.
    public static let tracks: [Int] = [-64, -67] + Array(21...108)
    static let width = 128                                     // ctx, q and k per frame
    static let hidden = 512
    static let attributeWidth = 3 * width                      // cat(a, b, a·b)

    public static let sampleRate = TranskunFrontEnd.sampleRate
    static let segmentSeconds = 16.0
    static let hopSeconds = 8.0
    static var frameSeconds: Double { Double(TranskunFrontEnd.hop) / Double(sampleRate) }

    public let url: URL
    private let backbone: InferenceFunction
    let frontEnd: TranskunFrontEnd
    private let velocityW1: [Float], velocityB1: [Float], velocityW2: [Float], velocityB2: [Float]
    private let refineW1: [Float], refineB1: [Float], refineW2: [Float], refineB2: [Float]

    public init(contentsOf url: URL) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw MusicTranscriberError.modelNotFound(url.path)
        }
        self.url = url
        var options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        options.expectFrequentReshapes = true
        let model: AIModel
        do { model = try await AIModel(contentsOf: url, options: options) } catch {
            throw MusicTranscriberError.inferenceFailed("could not load \(url.lastPathComponent): \(error)")
        }
        guard let backbone = try model.loadFunction(named: "backbone"), let parameters = try model.loadFunction(named: "parameters") else {
            throw MusicTranscriberError.modelIncompatible("piano model needs backbone and parameters (Transkun); found \(model.functionNames)")
        }
        self.backbone = backbone

        var outputs = try await parameters.run(inputs: ["probe": CoreAIDecoder.array([0], shape: [1], half: false)])
        guard let flat = outputs.remove("parameters")?.ndArray else {
            throw MusicTranscriberError.modelIncompatible("piano model returned no parameters")
        }
        let p = CoreAIDecoder.floats(flat)
        var cursor = 0
        func take(_ n: Int) -> [Float] {
            defer { cursor += n }
            return cursor + n <= p.count ? Array(p[cursor..<(cursor + n)]) : [Float](repeating: 0, count: n)
        }
        let windows = take(TranskunFrontEnd.channels * TranskunFrontEnd.window)
        let filterbank = take(TranskunFrontEnd.bins * TranskunFrontEnd.mels)
        velocityW1 = take(Self.hidden * Self.attributeWidth); velocityB1 = take(Self.hidden)
        velocityW2 = take(128 * Self.hidden); velocityB2 = take(128)
        refineW1 = take(Self.hidden * Self.attributeWidth); refineB1 = take(Self.hidden)
        refineW2 = take(4 * Self.hidden); refineB2 = take(4)
        guard cursor == p.count else {
            throw MusicTranscriberError.modelIncompatible("piano parameters: expected \(cursor) floats, found \(p.count)")
        }
        frontEnd = TranskunFrontEnd(windows: windows, filterbank: filterbank)
    }

    // MARK: - Whole recordings

    /// The beat tracker, shared with a ``MusicTranscriber`` when one is set here.
    public var tempoResolver = TempoResolver()

    /// Transcribe a file: notes with velocity on one acoustic-piano track,
    /// sustain (CC 64) and soft-pedal (CC 67) presses, and the same tempo
    /// handling as the MuScriptor path.
    public func transcribe(_ url: URL, tempo: TempoDetection = .bestEffort, fixedTempo: Double? = nil,
                           tempoRange: ClosedRange<Double>? = nil, tracker: BeatTracker = .automatic) async throws -> Transcription {
        let (native, rate) = try AudioLoader.loadChannels(url)
        let audioDuration = Double(native[0].count) / Double(rate)
        var warnings: [String] = []
        // The tracker reads the library's 16 kHz mono stream, made only when it runs.
        let samples16k = fixedTempo == nil && tempo != .off ? AudioLoader.mono(native, rate: rate) : []
        var grid = try await tempoResolver.grid(url: url, samples: samples16k, duration: audioDuration, tempo: tempo,
                                                fixedTempo: fixedTempo, tracker: tracker, warnings: &warnings)
        let started = Date()
        // Upstream resamples with soxr; this is the library's windowed-sinc resampler.
        let channels = rate == Self.sampleRate ? native : native.map { Resampler(from: rate, to: Self.sampleRate).resample($0) }
        let events = try await transcribe(channels: channels)
        let decodeSeconds = Date().timeIntervalSince(started)

        let notes = events.filter { $0.pitch > 0 }.map {
            TranscribedNote(pitch: $0.pitch, onset: $0.start, offset: $0.end,
                            instrument: InstrumentGroup.label(forProgram: 0), program: 0, isDrum: false, velocity: $0.velocity)
        }.sorted { ($0.onset, $0.pitch) < ($1.onset, $1.pitch) }
        let pedals = events.filter { $0.pitch < 0 }.map { PedalEvent(onset: $0.start, offset: $0.end, controller: -$0.pitch) }
            .sorted { ($0.onset, $0.controller) < ($1.onset, $1.controller) }
        // The event stream: starts and ends in time order.
        var timeline: [(time: Double, order: Int, record: TranscriptionEvent.NoteEventRecord)] = []
        for (i, n) in notes.enumerated() {
            timeline.append((n.onset, 1, .start(.init(pitch: n.pitch, startTime: n.onset, index: i, instrument: n.instrument,
                                                      program: n.program, isDrum: false, velocity: n.velocity))))
            timeline.append((n.offset, 0, .end(.init(endTime: n.offset, startEventIndex: i))))
        }
        let records = timeline.sorted { ($0.time, $0.order) < ($1.time, $1.order) }.map(\.record)

        if let tempoRange, let g = grid { grid = g.snapped(into: tempoRange, onsets: notes.map(\.onset)) }
        if let g = grid { grid = g.withOnsetDelay(onsets: notes.map(\.onset)) }
        return Transcription(notes: notes, events: records, beatGrid: grid, warnings: warnings,
                             audioDuration: audioDuration, decodeSeconds: decodeSeconds, tokenCount: 0, pedals: pedals)
    }

    /// Upstream's `TransKun.transcribe` on 44.1 kHz audio, one array per
    /// channel: every event, pedals as pitch −64 (sustain) and −67 (soft),
    /// in upstream's order.
    public func transcribe(channels: [[Float]]) async throws -> [PianoNote] {
        precondition(!channels.isEmpty && channels.allSatisfy { $0.count == channels[0].count })
        let fs = Double(Self.sampleRate), hop = TranskunFrontEnd.hop
        let padTimeBegin = Self.segmentSeconds - Self.hopSeconds
        let pad = Int((padTimeBegin * fs).rounded(.up))
        let length = channels[0].count
        let total = length + 2 * pad
        let startFrame = Int((padTimeBegin * fs / Double(hop)).rounded(.down))
        let step = Int((Self.hopSeconds * fs / Double(hop)).rounded(.up)) * hop
        let segment = Int((Self.segmentSeconds * fs).rounded(.up))
        let lastFrameIndex = Int((Double(segment) / Double(hop)).rounded(.toNearestOrEven))
        precondition(segment == TranskunFrontEnd.segmentSamples)

        // The backbone of segment n + 1 runs while segment n is decoded: only the
        // decoding depends on the segment before.
        let frontEnd = self.frontEnd
        let network: @Sendable (Int) async throws -> BackboneOutputs = { [self] i in
            let slices: [[Float]] = channels.map { x in
                var s = [Float](repeating: 0, count: segment)
                // Sample n of the segment is sample i − pad + n of the recording.
                let from = max(i - pad, 0), to = min(i - pad + segment, length)
                if to > from {
                    s.withUnsafeMutableBufferPointer { dst in
                        x.withUnsafeBufferPointer { src in
                            (dst.baseAddress! + (from - (i - pad))).update(from: src.baseAddress! + from, count: to - from)
                        }
                    }
                }
                return s
            }
            return try await self.backboneOutputs(features: frontEnd.features(segment: slices))
        }

        var startPositions = [Int](repeating: startFrame, count: Self.tracks.count)
        var stitcher = Stitcher()
        let starts = Array(stride(from: 0, to: total, by: step))
        var next: Task<BackboneOutputs, Error>? = Task { try await network(starts[0]) }
        for (n, i) in starts.enumerated() {
            try Task.checkCancellation()
            guard let pending = next else { break }
            let outputs = try await pending.value
            next = n + 1 < starts.count ? Task { try await network(starts[n + 1]) } : nil
            let (events, lastP) = decode(outputs, forcedStart: startPositions, lastFrameIndex: lastFrameIndex)
            startPositions = lastP.map { max($0 - step / hop, 0) }
            stitcher.add(events, beginTime: Double(i) / fs - padTimeBegin)
        }
        return stitcher.finish()
    }

    /// Upstream's stitching of segment events (`mergeIncompleteEvent`), then
    /// its `resolveOverlapping`.
    struct Stitcher {
        private var byPitch: [Int: [PianoNote]] = [:]

        /// One segment's events (from ``decode(_:forcedStart:lastFrameIndex:)``,
        /// in its order), times relative to the segment.
        mutating func add(_ events: [PianoNote], beginTime: Double) {
            for var e in events {
                e.start += beginTime
                e.end += beginTime
                e.start = max(e.start, 0)
                e.end = max(e.end, e.start)
                // An event overlapping the last kept one of its pitch replaces it
                // when it has an onset of its own, else extends it.
                if var list = byPitch[e.pitch], let last = list.last, e.start < last.end {
                    if e.hasOnset {
                        list[list.count - 1] = e
                    } else {
                        list[list.count - 1].hasOffset = e.hasOffset
                        list[list.count - 1].end = max(e.end, last.end)
                    }
                    byPitch[e.pitch] = list
                    continue
                }
                if e.hasOnset { byPitch[e.pitch, default: []].append(e) }
            }
        }

        /// The last event of each pitch is closed by the end of the recording;
        /// events still without an offset go.
        func finish() -> [PianoNote] {
            var all: [PianoNote] = []
            for var list in byPitch.values where !list.isEmpty {
                list[list.count - 1].hasOffset = true
                all += list.filter(\.hasOffset)
            }
            return PianoTranscriber.resolveOverlapping(all)
        }
    }

    /// Upstream's `resolveOverlapping`: in time order, a note still sounding when
    /// the next one of its pitch starts is cut there; empty notes go.
    static func resolveOverlapping(_ input: [PianoNote]) -> [PianoNote] {
        func ordered(_ a: PianoNote, _ b: PianoNote) -> Bool { (a.start, a.end, a.pitch) < (b.start, b.end, b.pitch) }
        var notes = input.sorted(by: ordered)
        var lastIndex: [Int: Int] = [:]
        for i in notes.indices {
            if let j = lastIndex[notes[i].pitch], notes[j].end > notes[i].start { notes[j].end = notes[i].start }
            lastIndex[notes[i].pitch] = i
        }
        return notes.sorted(by: ordered).filter { $0.start < $0.end }
    }

    // MARK: - One segment

    /// The backbone's outputs for one segment: `ctx`, `q`, `k` `[90][691][128]`, `diag` `[90][691]`.
    public struct BackboneOutputs: Sendable {
        public var ctx: [Float], q: [Float], k: [Float], diag: [Float]
    }

    /// Run the asset on one segment's features (`[691][229][6]`).
    public func backboneOutputs(features: [Float]) async throws -> BackboneOutputs {
        let f = TranskunFrontEnd.self
        precondition(features.count == f.frames * f.mels * f.channels)
        var outputs = try await backbone.run(inputs: ["features": CoreAIDecoder.array(features, shape: [1, f.frames, f.mels, f.channels], half: false)])
        func take(_ name: String) throws -> [Float] {
            guard let a = outputs.remove(name)?.ndArray else { throw MusicTranscriberError.inferenceFailed("piano backbone produced no \(name)") }
            return CoreAIDecoder.floats(a)
        }
        return BackboneOutputs(ctx: try take("ctx"), q: try take("q"), k: try take("k"), diag: try take("diag"))
    }

    /// Upstream's `transcribeFrames` for one segment: the intervals of every
    /// track, decoded from `forcedStart`, with velocity and refined onset and
    /// offset; times in seconds from the segment's start. Also the frame where
    /// each track's last event with an offset ends (`lastP`), which seeds the next segment.
    public func decode(_ o: BackboneOutputs, forcedStart: [Int], lastFrameIndex: Int) -> (notes: [PianoNote], lastP: [Int]) {
        let t = TranskunFrontEnd.frames, d = Self.width, tracks = Self.tracks.count
        precondition(forcedStart.count == tracks)
        let paths = Self.paths(o, forcedStart: forcedStart)

        // The attribute MLPs on every interval at once, in track then path order.
        let count = paths.reduce(0) { $0 + $1.count }
        var lastP = [Int](repeating: 0, count: tracks)
        guard count > 0 else { return ([], lastP) }
        var inputs = [Float](repeating: 0, count: count * Self.attributeWidth)
        var row = 0
        for (s, path) in paths.enumerated() {
            for (a, b) in path {
                let ca = (s * t + a) * d, cb = (s * t + b) * d, base = row * Self.attributeWidth
                for i in 0..<d {
                    let x = o.ctx[ca + i], y = o.ctx[cb + i]
                    inputs[base + i] = x
                    inputs[base + d + i] = y
                    inputs[base + 2 * d + i] = x * y
                }
                row += 1
            }
        }
        let velocityLogits = Self.mlp(inputs, rows: count, w1: velocityW1, b1: velocityB1, w2: velocityW2, b2: velocityB2, outputs: 128)
        let refine = Self.mlp(inputs, rows: count, w1: refineW1, b1: refineB1, w2: refineW2, b2: refineB2, outputs: 4)

        var notes: [PianoNote] = []
        notes.reserveCapacity(count)
        let frameSeconds = Self.frameSeconds
        row = 0
        for (s, path) in paths.enumerated() {
            var lastEnd = 0.0
            var currentLast = 0
            for (a, b) in path {
                // "hamming": the most probable velocity (first on ties).
                var velocity = 0
                var best = -Float.infinity
                for v in 0..<128 where velocityLogits[row * 128 + v] > best { best = velocityLogits[row * 128 + v]; velocity = v }
                let onsetShift = Double(Self.refinement(refine[row * 4]))
                let offsetShift = Double(Self.refinement(refine[row * 4 + 1]))
                let onsetPresent = refine[row * 4 + 2] > 0, offsetPresent = refine[row * 4 + 3] > 0
                var start = (Double(a) + onsetShift) * frameSeconds
                var end = (Double(b) + offsetShift) * frameSeconds
                // The presence logits only settle an event touching the segment's first or last frame.
                let hasOnset = a > 0 || onsetPresent
                let hasOffset = b < lastFrameIndex || offsetPresent
                start = max(start, lastEnd)
                end = max(end, start + 1e-8)
                lastEnd = end
                notes.append(PianoNote(start: start, end: end, pitch: Self.tracks[s], velocity: velocity,
                                       hasOnset: hasOnset, hasOffset: hasOffset))
                if hasOffset { currentLast = b }
                row += 1
            }
            lastP[s] = currentLast
        }
        notes.sort { ($0.start, $0.end, $0.pitch) < ($1.start, $1.end, $1.pitch) }
        return (notes, lastP)
    }

    /// The Viterbi paths of all 90 tracks, in parallel.
    static func paths(_ o: BackboneOutputs, forcedStart: [Int]) -> [[(Int, Int)]] {
        let t = TranskunFrontEnd.frames, d = width, tracks = forcedStart.count
        var paths = [[(Int, Int)]](repeating: [], count: tracks)
        o.q.withUnsafeBufferPointer { q in
            o.k.withUnsafeBufferPointer { k in
                paths.withUnsafeMutableBufferPointer { out in
                    let result = out.baseAddress!, qBase = q.baseAddress!, kBase = k.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: tracks) { s in
                        let scores = UnsafeMutablePointer<Float>.allocate(capacity: t * t)
                        defer { scores.deallocate() }
                        SemiCRF.scores(q: qBase + s * t * d, k: kBase + s * t * d, frames: t, width: d,
                                       first: max(forcedStart[s], 0), into: scores)
                        result[s] = SemiCRF.decode(scores: scores, diagonal: Array(o.diag[(s * t)..<((s + 1) * t)]),
                                                   frames: t, start: forcedStart[s])
                    }
                }
            }
        }
        return paths
    }

    /// Linear → GELU (erf) → Linear, `rows` at once; weights in PyTorch layout `[out][in]`.
    static func mlp(_ x: [Float], rows: Int, w1: [Float], b1: [Float], w2: [Float], b2: [Float], outputs: Int) -> [Float] {
        let n = attributeWidth, h = hidden
        var hiddenValues = [Float](repeating: 0, count: rows * h)
        hiddenValues.withUnsafeMutableBufferPointer { p in for r in 0..<rows { (p.baseAddress! + r * h).update(from: b1, count: h) } }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(h), Int32(n), 1, x, Int32(n), w1, Int32(n), 1, &hiddenValues, Int32(h))
        let rootHalf = Float(0.5).squareRoot()
        for i in hiddenValues.indices { let v = hiddenValues[i]; hiddenValues[i] = 0.5 * v * (1 + erff(v * rootHalf)) }
        var out = [Float](repeating: 0, count: rows * outputs)
        out.withUnsafeMutableBufferPointer { p in for r in 0..<rows { (p.baseAddress! + r * outputs).update(from: b2, count: outputs) } }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(outputs), Int32(h), 1, hiddenValues, Int32(h), w2, Int32(h), 1, &out, Int32(outputs))
        return out
    }

    /// The refined onset or offset, in frames: the mean of a continuous
    /// Bernoulli with this logit (torch's formula, its Taylor branch near ½
    /// included), shifted and clamped to [−0.5, 0.5] as upstream reads it.
    static func refinement(_ logit: Float) -> Float {
        let eps = Float.ulpOfOne                                // torch's clamp_probs
        let probs = min(max(1 / (1 + expf(-logit)), eps), 1 - eps)
        let mean: Float
        if probs <= 0.499 || probs > 0.501 {
            mean = probs / (2 * probs - 1) + 1 / (log1pf(-probs) - logf(probs))
        } else {
            let x = probs - 0.5
            mean = 0.5 + (Float(1.0 / 3.0) + Float(16.0 / 45.0) * (x * x)) * x
        }
        return min(max((mean - 0.5) / 0.99, -0.5), 0.5)
    }
}

/// One event from the piano engine, in upstream's encoding: a key (MIDI 21–108)
/// or a pedal (−64 sustain, −67 soft), with the velocity the model chose
/// (for a pedal, the controller value upstream writes).
public struct PianoNote: Equatable, Sendable {
    public var start: Double
    public var end: Double
    public var pitch: Int
    public var velocity: Int
    public var hasOnset: Bool
    public var hasOffset: Bool

    public init(start: Double, end: Double, pitch: Int, velocity: Int, hasOnset: Bool = true, hasOffset: Bool = true) {
        self.start = start
        self.end = end
        self.pitch = pitch
        self.velocity = velocity
        self.hasOnset = hasOnset
        self.hasOffset = hasOffset
    }
}
