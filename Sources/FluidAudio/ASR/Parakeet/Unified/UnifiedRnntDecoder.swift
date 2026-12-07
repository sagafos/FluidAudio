import CoreML
import Foundation

/// Greedy RNNT decode loop for Parakeet Unified 0.6B.
///
/// Shared by the streaming manager (persistent state across chunks) and the
/// offline batch manager (fresh state per window). Wraps the CoreML decoder
/// (RNNT prediction network) and single-step joint-decision models; argmax,
/// probability, and blank handling come from the joint-decision model itself.
final class UnifiedRnntDecoder {
    struct Emission {
        /// Emitted (non-blank) token id.
        let token: Int
        /// Encoder frame the token was emitted at, offset by the caller's
        /// global frame base.
        let frame: Int
        /// Softmax probability of the emitted token.
        let prob: Float
    }

    private let decoderModel: MLModel
    private let jointDecisionModel: MLModel
    private let config: UnifiedConfig

    // RNNT prediction-network state: (h, c) are the LSTM state BEFORE
    // `lastToken` is consumed; the first decoder call of a decode pass
    // re-derives the cached decoder output by applying `lastToken` to it.
    private var hState: MLMultiArray
    private var cState: MLMultiArray
    private var lastToken: Int32

    /// Sentence-ending punctuation ids (".", "?", "!") whose probability the
    /// decoder tracks on blank steps. Empty (the default) disables tracking.
    var terminalPunctuationIds: Set<Int> = []
    /// The likeliest terminal punctuation the joint offered since the last
    /// emitted token, on a step where blank won. Carried across decode passes
    /// like the rest of the decoder state; cleared by an emission or `reset()`.
    private(set) var trailingPunctuation: (token: Int, prob: Float)?

    init(decoderModel: MLModel, jointDecisionModel: MLModel, config: UnifiedConfig) throws {
        self.decoderModel = decoderModel
        self.jointDecisionModel = jointDecisionModel
        self.config = config
        self.hState = try Self.zeroState(config: config)
        self.cState = try Self.zeroState(config: config)
        self.lastToken = Int32(config.blankIdx)
    }

    private static func zeroState(config: UnifiedConfig) throws -> MLMultiArray {
        let state = try MLMultiArray(
            shape: [NSNumber(value: config.decoderLayers), 1, NSNumber(value: config.decoderHidden)],
            dataType: .float32
        )
        state.reset(to: 0)
        return state
    }

    func reset() throws {
        hState = try Self.zeroState(config: config)
        cState = try Self.zeroState(config: config)
        lastToken = Int32(config.blankIdx)
        trailingPunctuation = nil
    }

    /// Greedy RNNT over encoder frames `frameRange` of `encoded` [1, D, T].
    /// Emitted frames are reported as `globalFrameOffset + t`.
    func decode(
        encoded: MLMultiArray,
        frameRange: Range<Int>,
        globalFrameOffset: Int = 0
    ) throws -> [Emission] {
        var currentToken = lastToken
        var currentH = hState
        var currentC = cState
        var emissions: [Emission] = []

        var decoderStep = try runDecoder(token: currentToken, h: currentH, c: currentC)

        for t in frameRange {
            let encStep = try extractEncoderStep(from: encoded, timeIndex: t)

            for _ in 0..<config.maxSymbolsPerFrame {
                let jointOutput = try jointDecisionModel.prediction(
                    from: UnifiedJointDecisionFeatureProvider(
                        encoderStep: encStep,
                        decoderStep: decoderStep.output
                    )
                )
                guard let tokenArray = jointOutput.featureValue(for: "token_id")?.multiArrayValue else {
                    throw ASRError.processingFailed("Unified joint decision missing token_id")
                }
                let tokenId = tokenArray[0].int32Value

                if tokenId == Int32(config.blankIdx) {
                    if !terminalPunctuationIds.isEmpty { noteTrailingPunctuation(jointOutput) }
                    break
                }
                trailingPunctuation = nil
                let prob = jointOutput.featureValue(for: "token_prob")?.multiArrayValue?[0].floatValue ?? 0
                emissions.append(
                    Emission(token: Int(tokenId), frame: globalFrameOffset + t, prob: prob)
                )
                currentToken = tokenId
                currentH = decoderStep.h
                currentC = decoderStep.c
                decoderStep = try runDecoder(token: currentToken, h: currentH, c: currentC)
            }
        }

        // Persist state atomically after the pass completes.
        lastToken = currentToken
        hState = currentH
        cState = currentC
        return emissions
    }

    /// Records the likeliest terminal punctuation among the joint's top-k on a
    /// blank step, as a softmax over the returned top-k logits (the remaining
    /// vocabulary carries negligible mass next to them).
    private func noteTrailingPunctuation(_ output: MLFeatureProvider) {
        guard let ids = output.featureValue(for: "top_k_ids")?.multiArrayValue,
            let logits = output.featureValue(for: "top_k_logits")?.multiArrayValue
        else { return }
        let values = (0..<logits.count).map { logits[$0].floatValue }
        let maxLogit = values.max() ?? 0
        let total = values.reduce(Float(0)) { $0 + exp($1 - maxLogit) }
        for index in 0..<min(ids.count, values.count) {
            let token = ids[index].intValue
            guard terminalPunctuationIds.contains(token) else { continue }
            let prob = exp(values[index] - maxLogit) / total
            if prob > (trailingPunctuation?.prob ?? 0) {
                trailingPunctuation = (token, prob)
            }
        }
    }

    /// The terminal punctuation to append when a recording ends, or `nil`.
    ///
    /// Parakeet Unified often hears a sentence end yet lets blank win every
    /// remaining frame (".": 0.2 vs blank: 0.8), so greedy decoding stops
    /// without the period or question mark. At the end of the audio there are
    /// no frames left for it to win, so when the joint offered terminal
    /// punctuation with at least `threshold` probability after the last
    /// emitted token, that token is appended. Nothing is appended after a
    /// punctuation token (`punctuationIds`, which includes commas) or to an
    /// empty transcript.
    static func finalPunctuation(
        lastToken: Int?,
        candidate: (token: Int, prob: Float)?,
        threshold: Float?,
        punctuationIds: Set<Int>
    ) -> Int? {
        guard let threshold, let lastToken, let candidate, !punctuationIds.contains(lastToken),
            candidate.prob >= threshold
        else { return nil }
        return candidate.token
    }

    /// Ids of the terminal punctuation pieces (".", "?", "!") and of every
    /// punctuation-only piece (terminal ones, commas, ...) in `vocabulary`.
    static func punctuationIds(vocabulary: [Int: String]) -> (terminal: Set<Int>, all: Set<Int>) {
        var terminal = Set<Int>()
        var all = Set<Int>()
        for (id, piece) in vocabulary {
            let text = piece.replacingOccurrences(of: "\u{2581}", with: "")
            guard !text.isEmpty,
                text.unicodeScalars.allSatisfy({ CharacterSet.punctuationCharacters.contains($0) })
            else { continue }
            all.insert(id)
            if [".", "?", "!"].contains(text) { terminal.insert(id) }
        }
        return (terminal, all)
    }

    private struct DecoderStep {
        let output: MLMultiArray
        let h: MLMultiArray
        let c: MLMultiArray
    }

    private func runDecoder(token: Int32, h: MLMultiArray, c: MLMultiArray) throws -> DecoderStep {
        let targets = try MLMultiArray(shape: [1, 1], dataType: .int32)
        targets[0] = NSNumber(value: token)
        let targetLength = try MLMultiArray(shape: [1], dataType: .int32)
        targetLength[0] = 1

        let output = try decoderModel.prediction(
            from: UnifiedDecoderFeatureProvider(
                targets: targets,
                targetLength: targetLength,
                hIn: h,
                cIn: c
            )
        )
        guard let decoderOut = output.featureValue(for: "decoder")?.multiArrayValue,
            let hOut = output.featureValue(for: "h_out")?.multiArrayValue,
            let cOut = output.featureValue(for: "c_out")?.multiArrayValue
        else {
            throw ASRError.processingFailed("Unified decoder failed")
        }
        // Decoder output is [1, 640, 1] (U=1 export); h/c become the state for
        // the NEXT decoder call only after this token is accepted.
        return DecoderStep(output: decoderOut, h: hOut, c: cOut)
    }

    private func extractEncoderStep(from encoded: MLMultiArray, timeIndex: Int) throws -> MLMultiArray {
        let dim = encoded.shape[1].intValue
        let step = try MLMultiArray(shape: [1, NSNumber(value: dim), 1], dataType: .float32)

        let srcPtr = encoded.dataPointer.bindMemory(to: Float.self, capacity: encoded.count)
        let dstPtr = step.dataPointer.bindMemory(to: Float.self, capacity: step.count)
        let stride1 = encoded.strides[1].intValue
        let stride2 = encoded.strides[2].intValue

        for c in 0..<dim {
            dstPtr[c] = srcPtr[c * stride1 + timeIndex * stride2]
        }
        return step
    }
}
