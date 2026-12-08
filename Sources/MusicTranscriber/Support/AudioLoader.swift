//
//  AudioLoader.swift
//  MusicTranscriber
//
//  Created by David Sherlock on 2026.
//
//  Any decodable file to the model's 16 kHz mono float stream.
//

import AVFAudio
import Foundation

/// Reads audio the way upstream's `load_audio` does: decode, average the
/// channels to mono, then sinc-resample to 16 kHz.
public enum AudioLoader {

    /// Mono samples at `sampleRate`, the model's 16 kHz by default.
    public static func load(_ url: URL, sampleRate target: Int = MelSpectrogram.sampleRate) throws -> [Float] {
        let (channels, rate) = try loadChannels(url)
        return mono(channels, rate: rate, to: target)
    }

    /// The channels averaged (summed in channel order, then scaled, as before) and
    /// resampled from `rate` to `target`.
    public static func mono(_ channels: [[Float]], rate: Int, to target: Int = MelSpectrogram.sampleRate) -> [Float] {
        var mono = channels[0]
        for c in 1..<max(channels.count, 1) {
            let channel = channels[c]
            for i in mono.indices { mono[i] += channel[i] }
        }
        if channels.count > 1 {
            let scale = 1 / Float(channels.count)
            for i in mono.indices { mono[i] *= scale }
        }
        guard rate != target else { return mono }
        return Resampler(from: rate, to: target).resample(mono)
    }

    /// Every channel at the file's own rate, as decoded (16-bit PCM becomes
    /// x / 32768, the same values upstream's int16 / 2¹⁵ gives).
    public static func loadChannels(_ url: URL) throws -> (channels: [[Float]], sampleRate: Int) {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        } catch {
            throw MusicTranscriberError.audioUnreadable("\(url.lastPathComponent): \(error.localizedDescription)")
        }
        let format = file.processingFormat
        let channelCount = Int(format.channelCount)
        // Read to end-of-file rather than to `file.length`: for a float WAV written
        // by libsndfile that property came back 611 frames short of the data chunk,
        // which silently lost the last chunk of a transcription.
        let capacity = AVAudioFrameCount(65_536)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            throw MusicTranscriberError.audioUnreadable("\(url.lastPathComponent): cannot allocate a buffer")
        }
        var channels = [[Float]](repeating: [], count: channelCount)
        for c in 0..<channelCount { channels[c].reserveCapacity(Int(max(file.length, 0))) }
        while true {
            do { try file.read(into: buffer, frameCount: capacity) } catch let error as NSError {
                // kAudioFileEndOfFileError: a read at the true end of the data, which
                // the short `length` never announced. Everything before it is kept.
                if error.code == -39 { break }
                throw MusicTranscriberError.audioUnreadable("\(url.lastPathComponent): \(error.localizedDescription)")
            }
            let count = Int(buffer.frameLength)
            if count == 0 { break }
            guard let data = buffer.floatChannelData else {
                throw MusicTranscriberError.audioUnreadable("\(url.lastPathComponent): not float PCM")
            }
            for c in 0..<channelCount {
                channels[c].append(contentsOf: UnsafeBufferPointer(start: data[c], count: count))
            }
        }
        guard channelCount > 0, !channels[0].isEmpty else {
            throw MusicTranscriberError.audioUnreadable("\(url.lastPathComponent) is empty")
        }
        return (channels, Int(format.sampleRate.rounded()))
    }

    /// Split 16 kHz mono samples into 5-second chunks; the last is short and the
    /// front end pads it.
    public static func chunks(_ samples: [Float]) -> [ArraySlice<Float>] {
        stride(from: 0, to: max(samples.count, 1), by: MelSpectrogram.chunkSamples).map {
            samples[$0..<min($0 + MelSpectrogram.chunkSamples, samples.count)]
        }
    }
}
