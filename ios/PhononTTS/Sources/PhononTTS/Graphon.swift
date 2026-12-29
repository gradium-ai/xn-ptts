import Foundation
import PhononCore
import Synchronization

/// A word (sometimes a few short ones) the model wrote, and about where it starts and ends in
/// the audio given to the session, in seconds.
public struct TranscribedWord: Sendable, Equatable {
    public let text: String
    public let start: Double
    public let end: Double

    public init(text: String, start: Double, end: Double) {
        self.text = text
        self.start = start
        self.end = end
    }
}

/// A C pointer, vouched for: it is only ever used on its owner's serial queue.
private struct Handle: @unchecked Sendable {
    let p: OpaquePointer
}

/// Speech to text with Graphon, using the CPU or a Core ML bundle.
///
/// Load once and keep it. Each `session` is one stream of audio, from a microphone or a file:
/// push the samples as they arrive and get back each word as the model writes it, a fixed delay
/// behind the audio. Any number of sessions can run on one model at once.
///
/// `model` is an export folder: `config.json`, the weights and `tokenizer.json`, for Graphon or
/// the smaller Graphlet. It is only read, so a folder inside the app bundle works as it is, and it
/// runs on the CPU. `model` can also be a Core ML bundle that the `export_graphon` example in
/// `ptts-coreml` wrote. Core ML can use the CPU and Neural Engine. It compiles the models in
/// place, so the bundle folder must be writable. See `PhononModels`.
public final class Graphon: @unchecked Sendable {
    /// The rate of the audio the model reads. Sessions take any rate and resample it.
    public let sampleRate: Double

    /// Seconds the words run behind the audio.
    public let delay: Double

    /// The languages the export was made for; empty when it does not say.
    public let languages: [String]

    /// The windows of the end-of-turn heads, in seconds, in the order
    /// `Session.inactivity` reports them; empty for a model without them.
    public let inactivityWindows: [Float]

    private let handle: OpaquePointer

    private init(handle: OpaquePointer) {
        self.handle = handle
        sampleRate = Double(ptts_stt_sample_rate(handle))
        delay = ptts_stt_delay(handle)
        languages = Self.names(ptts_stt_languages(handle))
        let count = ptts_stt_inactivity_windows(handle, nil, 0)
        var windows = [Float](repeating: 0, count: count)
        _ = ptts_stt_inactivity_windows(handle, &windows, count)
        inactivityWindows = windows
    }

    deinit {
        // Sessions keep the model alive on the Rust side.
        ptts_stt_free(handle)
    }

    private static func names(_ block: UnsafePointer<CChar>?) -> [String] {
        var names: [String] = []
        if var p = block {
            while true {
                let s = String(cString: p)
                if s.isEmpty { break }
                names.append(s)
                p = p.advanced(by: s.utf8.count + 1)
            }
        }
        return names
    }

    fileprivate static func lastError() -> PhononError {
        PhononError(description: ptts_stt_last_error().map { String(cString: $0) } ?? "unknown error")
    }

    fileprivate static func run<T: Sendable>(
        on queue: DispatchQueue, _ work: @escaping @Sendable () throws -> T
    ) async throws -> T {
        try await withCheckedThrowingContinuation { c in
            queue.async { c.resume(with: Result { try work() }) }
        }
    }

    /// Load the export in `directory`. Its linears run as q8_0, read from the folder's q8_0
    /// GGUF files when it has them and quantized at load otherwise. A Core ML bundle runs in 16-bit
    /// floating point.
    ///
    /// `threads` is how many CPU threads the model's work is split over. It is fixed for the
    /// whole process by the first model loaded, so only the first `load` sets it. Left out, it is
    /// two: the heavy work runs in Accelerate and, on chips with SME2, in KleidiAI's kernels, and
    /// more threads only make one stream slower. The `RAYON_NUM_THREADS` environment variable,
    /// when set, also wins over the default.
    public static func load(model directory: URL, threads: Int? = nil) async throws -> Graphon {
        if let threads, threads < 1 {
            throw PhononError(description: "threads must be at least 1")
        }
        let count = threads ?? min(2, ProcessInfo.processInfo.activeProcessorCount)
        // Read by the CPU backend when it first runs: overwrite only a choice the caller made.
        setenv("RAYON_NUM_THREADS", String(count), threads == nil ? 0 : 1)
        let queue = DispatchQueue(label: "graphon-load", qos: .userInitiated)
        let path = directory.path
        let h: Handle = try await run(on: queue) {
            guard let h = path.withCString({ ptts_stt_new($0) }) else { throw lastError() }
            return Handle(p: h)
        }
        return Graphon(handle: h.p)
    }

    /// Start a stream of audio at `sampleRate` Hz, the model's own when left out.
    public func session(sampleRate: Double? = nil) async throws -> Session {
        let rate = UInt32(sampleRate ?? 0)
        if let sampleRate, rate == 0 || Double(rate) != sampleRate {
            throw PhononError(description: "sample rate \(sampleRate) is not a whole number of Hz")
        }
        let queue = DispatchQueue(label: "graphon-session", qos: .userInitiated)
        let h = Handle(p: handle)
        let s: Handle = try await Self.run(on: queue) {
            guard let s = ptts_stt_session_new(h.p, rate) else { throw Self.lastError() }
            return Handle(p: s)
        }
        return Session(handle: s.p, queue: queue, model: self)
    }

    /// Transcribe a whole recording of mono samples at `sampleRate` Hz, and return its words.
    /// It runs as a live session would, so the words are the same.
    public func transcribe(_ samples: [Float], sampleRate: Double) async throws -> [TranscribedWord] {
        let session = try await session(sampleRate: sampleRate)
        // A second at a time, so cancelling the task stops it soon.
        let piece = max(Int(sampleRate), 1)
        var words: [TranscribedWord] = []
        for start in stride(from: 0, to: samples.count, by: piece) {
            try Task.checkCancellation()
            words += try await session.push(Array(samples[start..<min(start + piece, samples.count)]))
        }
        return words + (try await session.flush())
    }

    /// One stream of audio. Calls are serialized: pushes run one at a time, in order. All
    /// methods may be called from any thread or task.
    public final class Session: @unchecked Sendable {
        private let handle: OpaquePointer
        private let queue: DispatchQueue
        private let windows: Int
        // The Swift model too: freeing it first is safe, but keeping it says what it is for.
        private let model: Graphon

        fileprivate init(handle: OpaquePointer, queue: DispatchQueue, model: Graphon) {
            self.handle = handle
            self.queue = queue
            self.model = model
            windows = model.inactivityWindows.count
        }

        deinit {
            let h = Handle(p: handle)
            queue.async { ptts_stt_session_free(h.p) }
        }

        private final class Collector: @unchecked Sendable {
            var words: [TranscribedWord] = []
        }

        private func run(_ samples: [Float], flush: Bool) async throws -> [TranscribedWord] {
            let h = Handle(p: handle)
            return try await Graphon.run(on: queue) {
                let collector = Collector()
                let user = Unmanaged.passUnretained(collector).toOpaque()
                let onWord: PttsWordFn = { text, start, end, user in
                    guard let text, let user else { return }
                    let collector = Unmanaged<Collector>.fromOpaque(user).takeUnretainedValue()
                    collector.words.append(
                        TranscribedWord(text: String(cString: text), start: start, end: end))
                }
                let ok = withExtendedLifetime(collector) {
                    flush
                        ? ptts_stt_flush(h.p, onWord, user)
                        : samples.withUnsafeBufferPointer {
                            ptts_stt_push(h.p, $0.baseAddress, $0.count, onWord, user)
                        }
                }
                guard ok else { throw Graphon.lastError() }
                return collector.words
            }
        }

        /// Feed mono samples in [-1, 1] at the session's rate, in pieces of any length. Returns
        /// the words the model finished writing, which run `Graphon.delay` behind the audio.
        public func push(_ samples: [Float]) async throws -> [TranscribedWord] {
            try await run(samples, flush: false)
        }

        /// Bring out the last words of the audio pushed so far, by running the model's delay on
        /// silence. The session carries on after it: a flush ends a turn, not the session.
        public func flush() async throws -> [TranscribedWord] {
            try await run([], flush: true)
        }

        /// The probability that the speaker stays silent for each of `Graphon.inactivityWindows`,
        /// after the last push; empty before the first step and for a model without the heads.
        public func inactivity() async -> [Float] {
            let (h, windows) = (Handle(p: handle), windows)
            return (try? await Graphon.run(on: queue) {
                var out = [Float](repeating: 0, count: windows)
                let n = ptts_stt_inactivity(h.p, &out, windows)
                return Array(out.prefix(n))
            }) ?? []
        }

        /// Whether the speaker has likely finished a turn: the longest window's probability of
        /// silence is past `threshold`. Always false for a model without end-of-turn heads.
        public func turnEnded(threshold: Float = 0.5) async -> Bool {
            (await inactivity().last ?? 0) > threshold
        }
    }
}
