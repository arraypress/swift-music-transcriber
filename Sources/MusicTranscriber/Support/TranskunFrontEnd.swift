//
//  TranskunFrontEnd.swift
//  MusicTranscriber
//
//  Created by David Sherlock on 2026.
//
//  Transkun's front end for one 16-second segment, as `TransKun.processFramesBatch`
//  computes it: `makeFrame` (4096-sample frames every 1024 samples, half a
//  window of zeros on the left), gain normalisation over every framed sample
//  of every channel (mean, unbiased std, + 1e-8), six analysis windows (Hann
//  and five learned Gaussians, read from the asset), an orthonormal real FFT,
//  power averaged over the channels, a 229-band HTK mel bank (30 Hz–8 kHz, no
//  norm, from the asset) and log((mel + 1e-5) / 1e-5) / −log(1e-5).
//

import Accelerate
import Foundation

/// Log-mel features `[691][229][6]` for one segment of 44.1 kHz audio.
public struct TranskunFrontEnd: Sendable {

    public static let sampleRate = 44_100
    public static let hop = 1024
    public static let window = 4096
    public static let bins = window / 2 + 1          // 2049
    public static let mels = 229
    public static let channels = 6                   // windows
    /// Samples per segment: 16 s.
    public static let segmentSamples = 705_600
    /// `makeFrame`: ceil(705600 / 1024) + 1.
    public static let frames = 691
    static let eps: Float = 1e-5

    /// `[6][4096]`: Hann, then the five Gaussian windows.
    let windows: [Float]
    /// `[2049][229]`.
    let filterbank: [Float]

    public init(windows: [Float], filterbank: [Float]) {
        precondition(windows.count == Self.channels * Self.window && filterbank.count == Self.bins * Self.mels)
        self.windows = windows
        self.filterbank = filterbank
    }

    /// Features `[frames][mels][6]` for one segment: one array per audio
    /// channel, each exactly ``segmentSamples`` long.
    public func features(segment: [[Float]]) -> [Float] {
        let n = Self.window, hop = Self.hop, frames = Self.frames, half = n / 2
        let c = segment.count
        precondition(c > 0 && segment.allSatisfy { $0.count == Self.segmentSamples })

        // makeFrame's padding: 2048 zeros left, the rest of the last frame right.
        let paddedLength = (frames - 1) * hop + n
        let padded: [[Float]] = segment.map { x in
            var p = [Float](repeating: 0, count: paddedLength)
            p.withUnsafeMutableBufferPointer { dst in
                x.withUnsafeBufferPointer { src in (dst.baseAddress! + half).update(from: src.baseAddress!, count: x.count) }
            }
            return p
        }

        // Gain normalisation over the framed tensor [C, frames, 4096]: a sample is
        // counted once per frame it falls in. Sums in double; upstream's float32
        // reductions agree to ~1e-7.
        let count = Double(c * frames * n)
        let wide: [[Double]] = padded.map { p in
            var d = [Double](repeating: 0, count: p.count)
            vDSP_vspdp(p, 1, &d, 1, vDSP_Length(p.count))
            return d
        }
        func framedSum(_ x: [Double]) -> Double {
            x.withUnsafeBufferPointer { b in
                var total = 0.0
                for f in 0..<frames {
                    var s = 0.0
                    vDSP_sveD(b.baseAddress! + f * hop, 1, &s, vDSP_Length(n))
                    total += s
                }
                return total
            }
        }
        let meanD = wide.reduce(0) { $0 + framedSum($1) } / count
        let squares = wide.reduce(0.0) { total, x in
            var negated = -meanD
            var d = [Double](repeating: 0, count: x.count)
            vDSP_vsaddD(x, 1, &negated, &d, 1, vDSP_Length(x.count))
            vDSP_vsqD(d, 1, &d, 1, vDSP_Length(x.count))
            return total + framedSum(d)
        }
        let mean = Float(meanD)
        let scale = Float((squares / (count - 1)).squareRoot()) + 1e-8

        // Power spectra, averaged over the audio channels: [frames][6][2049].
        let rows = frames * Self.channels
        var power = [Float](repeating: 0, count: rows * Self.bins)
        let windows = self.windows
        power.withUnsafeMutableBufferPointer { powerBuffer in
            let out = powerBuffer.baseAddress!
            DispatchQueue.concurrentPerform(iterations: frames) { f in
                guard let setup = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(n), .FORWARD) else { preconditionFailure("DFT setup") }
                defer { vDSP_DFT_DestroySetup(setup) }
                var normalized = [Float](repeating: 0, count: n)
                var windowed = [Float](repeating: 0, count: n)
                var evens = [Float](repeating: 0, count: n / 2), odds = [Float](repeating: 0, count: n / 2)
                var re = [Float](repeating: 0, count: n / 2), im = [Float](repeating: 0, count: n / 2)
                var channelPower = [Float](repeating: 0, count: Self.bins)
                var negatedMean = -mean, divisor = scale
                for ch in 0..<c {
                    padded[ch].withUnsafeBufferPointer { b in
                        // (x − mean) / (std + 1e-8), in float32 as upstream.
                        vDSP_vsadd(b.baseAddress! + f * hop, 1, &negatedMean, &normalized, 1, vDSP_Length(n))
                        vDSP_vsdiv(normalized, 1, &divisor, &normalized, 1, vDSP_Length(n))
                    }
                    for w in 0..<Self.channels {
                        windows.withUnsafeBufferPointer { win in
                            vDSP_vmul(normalized, 1, win.baseAddress! + w * n, 1, &windowed, 1, vDSP_Length(n))
                        }
                        evens.withUnsafeMutableBufferPointer { e in
                            odds.withUnsafeMutableBufferPointer { o in
                                var split = DSPSplitComplex(realp: e.baseAddress!, imagp: o.baseAddress!)
                                windowed.withUnsafeBytes { raw in
                                    vDSP_ctoz(raw.bindMemory(to: DSPComplex.self).baseAddress!, 2, &split, 1, vDSP_Length(n / 2))
                                }
                            }
                        }
                        vDSP_DFT_Execute(setup, evens, odds, &re, &im)
                        // zrop returns 2·X[k], DC packed in re[0] and Nyquist in im[0].
                        // The orthonormal rfft divides by √4096 = 64: |X/64|² = |2X|² / 16384.
                        var k: Float = 1 / 16384
                        let dc = re[0], nyquist = im[0]
                        re[0] = 0; im[0] = 0
                        re.withUnsafeMutableBufferPointer { r in
                            im.withUnsafeMutableBufferPointer { i in
                                var z = DSPSplitComplex(realp: r.baseAddress!, imagp: i.baseAddress!)
                                vDSP_zvmags(&z, 1, &channelPower, 1, vDSP_Length(n / 2))
                            }
                        }
                        channelPower[0] = dc * dc
                        channelPower[n / 2] = nyquist * nyquist
                        vDSP_vsmul(channelPower, 1, &k, &channelPower, 1, vDSP_Length(Self.bins))
                        let row = out + (f * Self.channels + w) * Self.bins
                        if ch == 0 {
                            row.update(from: channelPower, count: Self.bins)
                        } else {
                            vDSP_vadd(row, 1, channelPower, 1, row, 1, vDSP_Length(Self.bins))
                        }
                    }
                }
                if c > 1 {
                    var channelCount = Float(c)
                    let block = out + f * Self.channels * Self.bins
                    vDSP_vsdiv(block, 1, &channelCount, block, 1, vDSP_Length(Self.channels * Self.bins))
                }
            }
        }

        // Mel: [rows][2049] · [2049][229].
        var mel = [Float](repeating: 0, count: rows * Self.mels)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(rows), Int32(Self.mels), Int32(Self.bins),
                    1, power, Int32(Self.bins), filterbank, Int32(Self.mels), 0, &mel, Int32(Self.mels))

        // log, normalised, transposed to [frames][mels][6].
        let logEps = Float(log(Double(Self.eps)))
        var features = [Float](repeating: 0, count: frames * Self.mels * Self.channels)
        for f in 0..<frames {
            for w in 0..<Self.channels {
                let row = (f * Self.channels + w) * Self.mels
                for m in 0..<Self.mels {
                    features[(f * Self.mels + m) * Self.channels + w] = (logf(mel[row + m] + Self.eps) - logEps) / -logEps
                }
            }
        }
        return features
    }
}
