//
//  SemiCRF.swift
//  MusicTranscriber
//
//  Created by David Sherlock on 2026.
//
//  Transkun's interval decoding: the scaled inner-product scorer's score
//  matrix and upstream's `viterbiBackward` (CRF/NeuralSemiCRFInterval.py),
//  line for line. One track (a key or a pedal) at a time; the tracks are
//  independent, so they run in parallel.
//
//  The score of the interval [b, e] (b < e) is (q_e · k_b) · (e − b); a
//  one-frame event [t, t] scores diag[t], and is taken whenever that is
//  positive. Skipping a frame scores zero (upstream's noise score is
//  diag · 0). The DP runs backwards from the last frame so a segment can be
//  decoded from a forced start frame, which is how segments are stitched.
//

import Accelerate
import Foundation

public enum SemiCRF {

    /// Upstream's `viterbiBackward` for one track.
    ///
    /// - Parameters:
    ///   - scores: `[T][T]` with row `b`, column `e` holding the score of the
    ///     interval that begins at `b` and ends at `e` (only `e > b` is read);
    ///     the diagonal is not read (see `diagonal`).
    ///   - diagonal: `[T]`, the one-frame scores.
    ///   - start: the forced start frame of the back-tracking.
    /// - Returns: intervals `(begin, end)` in upstream's order, one-frame
    ///   events as `(t, t)`.
    public static func decode(scores: UnsafePointer<Float>, diagonal: [Float], frames t: Int, start: Int) -> [(Int, Int)] {
        precondition(diagonal.count == t)
        var value = [Float](repeating: 0, count: t)
        // pointer[p]: −1 to skip frame p, else m for the interval [p, p + 1 + m].
        var pointer = [Int](repeating: -1, count: t)
        value[t - 1] = diagonal[t - 1] * (diagonal[t - 1] > 0 ? 1 : 0)
        var candidates = [Float](repeating: 0, count: t)
        // Frames before the forced start are never reached by the back-tracking,
        // and nothing at or after it depends on them.
        for p in stride(from: t - 2, through: max(start, 0), by: -1) {
            let n = t - 1 - p                       // ends p+1 … T−1
            let row = scores + p * t + p + 1
            // value[p + 1 + m] + score(p, p + 1 + m), in float32 as upstream adds them.
            value.withUnsafeBufferPointer { v in
                vDSP_vadd(v.baseAddress! + p + 1, 1, row, 1, &candidates, 1, vDSP_Length(n))
            }
            // torch.max over cat([skip, intervals]) keeps the first maximum: skip wins ties.
            var best = value[p + 1] + 0
            var choice = -1
            for m in 0..<n where candidates[m] > best { best = candidates[m]; choice = m }
            pointer[p] = choice
            value[p] = best + diagonal[p] * (diagonal[p] > 0 ? 1 : 0)
        }

        var result: [(Int, Int)] = []
        var j = start
        while j < t - 1 {
            if diagonal[j] > 0 { result.append((j, j)) }
            let choice = pointer[j]
            if choice < 0 {
                j += 1
            } else {
                let i = choice + j + 1
                result.append((j, i))
                j = i
            }
        }
        if diagonal[t - 1] > 0 { result.append((t - 1, t - 1)) }
        return result
    }

    /// The score rows for one track: `out[b][e] = (q_e · k_b) · (e − b)` from
    /// `q`, `k` `[T][d]` (q already divided by √d), as upstream's einsum and
    /// length scaling compute it, for e > b: the diagonal and the lower triangle
    /// are never read and are left unscaled, as are rows before `first` (the forced start).
    public static func scores(q: UnsafePointer<Float>, k: UnsafePointer<Float>, frames t: Int, width d: Int,
                              first: Int = 0, into out: UnsafeMutablePointer<Float>) {
        guard first < t else { return }
        // out = K · Qᵀ: row b holds k_b · q_e for every e.
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(t - first), Int32(t), Int32(d),
                    1, k + first * d, Int32(d), q, Int32(d), 0, out + first * t, Int32(t))
        // Only e > b is ever read: scale those entries by 1, 2, 3 … (e − b).
        let lengths = (1..<max(t, 2)).map(Float.init)
        lengths.withUnsafeBufferPointer { ramp in
            for b in first..<(t - 1) {
                let row = out + b * t + b + 1
                vDSP_vmul(row, 1, ramp.baseAddress!, 1, row, 1, vDSP_Length(t - 1 - b))
            }
        }
    }
}
