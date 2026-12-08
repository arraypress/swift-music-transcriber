//
//  PianoTests.swift
//  MusicTranscriberTests
//
//  Created by David Sherlock on 2026.
//
//  The piano engine (Transkun V2) against upstream's own numbers, recorded
//  by Tools/transkun_fixtures.py on a 17-second stereo clip (five segments):
//  the CRF decoding, the refinement read-out and the segment stitching need
//  no model; the front end, the backbone through Core AI, each segment's
//  decode and the events end to end skip when no piano asset is installed.
//

import MIDIFileKit
import XCTest
@testable import MusicTranscriber

final class PianoTests: XCTestCase {

    private func json(_ name: String) throws -> Any {
        try JSONSerialization.jsonObject(with: Data(contentsOf: try Fixture.url("Piano/\(name)")))
    }

    private func loadPiano() async throws -> PianoTranscriber {
        let url: URL
        do { url = try ModelLocator.resolvePiano() } catch { throw XCTSkip("no piano asset installed: \(error)") }
        return try await PianoTranscriber(contentsOf: url)
    }

    /// `[start, end, pitch, velocity, hasOnset?, hasOffset?]` rows as notes.
    private func notes(_ rows: [[Any]]) -> [PianoNote] {
        rows.map { r in
            PianoNote(start: (r[0] as! NSNumber).doubleValue, end: (r[1] as! NSNumber).doubleValue,
                      pitch: (r[2] as! NSNumber).intValue, velocity: (r[3] as! NSNumber).intValue,
                      hasOnset: r.count > 4 ? (r[4] as! Bool) : true, hasOffset: r.count > 5 ? (r[5] as! Bool) : true)
        }
    }

    private func segments() throws -> [(forced: [Int], events: [PianoNote], lastP: [Int])] {
        let root = try json("segments.json") as! [String: Any]
        return (root["segments"] as! [[String: Any]]).map {
            ($0["forced"] as! [Int], notes($0["events"] as! [[Any]]), $0["lastP"] as! [Int])
        }
    }

    private func assertSame(_ ours: [PianoNote], _ theirs: [PianoNote], tolerance: Double, _ label: String,
                            file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(ours.count, theirs.count, "\(label): event count", file: file, line: line)
        var worst = 0.0
        for (a, b) in zip(ours, theirs) {
            XCTAssertEqual(a.pitch, b.pitch, "\(label): pitch at \(b.start)", file: file, line: line)
            XCTAssertEqual(a.velocity, b.velocity, "\(label): velocity of \(b.pitch) at \(b.start)", file: file, line: line)
            XCTAssertEqual(a.hasOnset, b.hasOnset, file: file, line: line)
            XCTAssertEqual(a.hasOffset, b.hasOffset, file: file, line: line)
            worst = max(worst, abs(a.start - b.start), abs(a.end - b.end))
        }
        print("PIANO \(label): \(ours.count) events, worst timing difference \(worst * 1000) ms")
        XCTAssertLessThan(worst, tolerance, label, file: file, line: line)
    }

    // MARK: - No model needed

    func testSemiCRFMatchesUpstreamViterbi() throws {
        let root = try json("crf.json") as! [String: Any]
        let t = root["frames"] as! Int
        let starts = root["starts"] as! [Int]
        let scores = (root["scores"] as! [NSNumber]).map(\.floatValue)
        let diagonal = (root["diagonal"] as! [NSNumber]).map(\.floatValue)
        let expected = root["paths"] as! [[[Int]]]
        for (s, start) in starts.enumerated() {
            let path = scores.withUnsafeBufferPointer {
                SemiCRF.decode(scores: $0.baseAddress! + s * t * t, diagonal: Array(diagonal[(s * t)..<((s + 1) * t)]), frames: t, start: start)
            }
            XCTAssertEqual(path.map { [$0.0, $0.1] }, expected[s], "track \(s) from \(start)")
        }
    }

    func testRefinementMatchesTorch() throws {
        let root = try json("refinement.json") as! [String: Any]
        let logits = (root["logits"] as! [NSNumber]).map(\.floatValue)
        let shifts = (root["shift"] as! [NSNumber]).map(\.floatValue)
        for (x, y) in zip(logits, shifts) {
            XCTAssertEqual(PianoTranscriber.refinement(x), y, accuracy: 2e-6, "logit \(x)")
        }
    }

    /// Upstream's per-segment events through our stitching give upstream's final events, exactly.
    func testStitchingMatchesUpstream() throws {
        let expected = notes(try json("events.json") as! [[Any]])
        var stitcher = PianoTranscriber.Stitcher()
        let step = 345 * 1024
        for (i, segment) in try segments().enumerated() {
            stitcher.add(segment.events, beginTime: Double(i * step) / 44_100 - 8)
        }
        assertSame(stitcher.finish(), expected, tolerance: 1e-12, "stitching")
    }

    func testResolveOverlappingCutsAtTheNextOnset() {
        let notes = [PianoNote(start: 0, end: 2, pitch: 60, velocity: 80), PianoNote(start: 1, end: 3, pitch: 60, velocity: 70),
                     PianoNote(start: 1, end: 1, pitch: 62, velocity: 70)]
        let resolved = PianoTranscriber.resolveOverlapping(notes)
        XCTAssertEqual(resolved.map(\.end), [1, 3])
    }

    func testPedalsWriteTheirControllers() throws {
        let file = MIDIAssembly.file(notes: [TranscribedNote(pitch: 60, onset: 0, offset: 1, instrument: "acoustic_piano", program: 0, isDrum: false)],
                                     grid: nil, pedals: [PedalEvent(onset: 0.5, offset: 1), PedalEvent(onset: 0.25, offset: 0.75, controller: PedalEvent.soft)])
        let read = try MIDIReader.read(try MIDIWriter.data(for: file))
        let changes = read.controlChanges.map { [$0.controller, $0.value] }
        XCTAssertEqual(changes, [[67, 127], [64, 127], [67, 0], [64, 0]])
        // JSON written before the soft pedal existed decodes as sustain.
        let old = try JSONDecoder().decode(PedalEvent.self, from: Data(#"{"onset":1,"offset":2}"#.utf8))
        XCTAssertEqual(old.controller, PedalEvent.sustain)
    }

    // MARK: - Model

    private func clip() throws -> [[Float]] {
        let (channels, rate) = try AudioLoader.loadChannels(try Fixture.url("Piano/stereo_44k.wav"))
        XCTAssertEqual(rate, 44_100)
        XCTAssertEqual(channels.count, 2)
        return channels
    }

    /// Segment 1 of the clip as upstream slices it: 8 s of padding, then a hop of 345 frames.
    private func segmentOne(_ channels: [[Float]]) -> [[Float]] {
        let offset = 345 * 1024 - 352_800
        return channels.map { x in
            var s = [Float](repeating: 0, count: TranskunFrontEnd.segmentSamples)
            let n = min(x.count - offset, s.count)
            for i in 0..<n { s[i] = x[offset + i] }
            return s
        }
    }

    func testFrontEndMatchesUpstream() async throws {
        let piano = try await loadPiano()
        let ours = piano.frontEnd.features(segment: segmentOne(try clip()))
        let reference = try Fixture.floats("Piano/features_1.f32")
        let psnr = Fixture.psnr(reference, Array(ours.prefix(reference.count)))
        print("PIANO front end PSNR \(psnr) dB")
        XCTAssertGreaterThan(psnr, 90, "front end PSNR \(psnr) dB")
    }

    func testBackboneMatchesUpstream() async throws {
        let piano = try await loadPiano()
        let outputs = try await piano.backboneOutputs(features: piano.frontEnd.features(segment: segmentOne(try clip())))
        let diag = Fixture.psnr(try Fixture.floats("Piano/diag_1.f32"), outputs.diag)
        let ctxReference = try Fixture.floats("Piano/ctx_1_sustain.f32")
        let ctx = Fixture.psnr(ctxReference, Array(outputs.ctx.prefix(ctxReference.count)))
        print("PIANO backbone PSNR diag \(diag) dB, sustain ctx \(ctx) dB")
        XCTAssertGreaterThan(diag, 60)
        XCTAssertGreaterThan(ctx, 60)
    }

    /// Every segment decoded from upstream's forced starts gives upstream's events and lastP.
    func testSegmentDecodesMatchUpstream() async throws {
        let piano = try await loadPiano()
        let channels = try clip()
        let pad = 352_800, step = 345 * 1024
        for (n, segment) in try segments().enumerated() {
            let slices = channels.map { x in
                (0..<TranskunFrontEnd.segmentSamples).map { j -> Float in
                    let i = n * step - pad + j
                    return i >= 0 && i < x.count ? x[i] : 0
                }
            }
            let outputs = try await piano.backboneOutputs(features: piano.frontEnd.features(segment: slices))
            let (events, lastP) = piano.decode(outputs, forcedStart: segment.forced, lastFrameIndex: 689)
            assertSame(events, segment.events, tolerance: 1e-4, "segment \(n)")
            XCTAssertEqual(lastP, segment.lastP, "segment \(n) lastP")
        }
    }

    func testEventsMatchUpstream() async throws {
        let piano = try await loadPiano()
        let expected = notes(try json("events.json") as! [[Any]])
        let ours = try await piano.transcribe(channels: try clip())
        assertSame(ours, expected, tolerance: 1e-4, "end to end")
    }
}
