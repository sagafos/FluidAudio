import Testing

@testable import FluidAudio

/// End-of-recording punctuation for Parakeet Unified: the terminal punctuation the
/// joint offered after the last token, appended when the audio ends.
struct UnifiedFinalPunctuationTests {

    private let period = 962
    private let question = 977
    private let comma = 961
    private let word = 120
    private var punctuation: Set<Int> { [period, question, comma, 1007] }

    @Test
    func appendsTheOfferedPunctuationAtOrAboveTheThreshold() {
        // "…copy me on it": "." held 0.16–0.22 on every trailing frame, blank 0.8.
        let token = UnifiedRnntDecoder.finalPunctuation(
            lastToken: word, candidate: (period, 0.22), threshold: 0.05, punctuationIds: punctuation)
        #expect(token == period)
        let exact = UnifiedRnntDecoder.finalPunctuation(
            lastToken: word, candidate: (question, 0.05), threshold: 0.05, punctuationIds: punctuation)
        #expect(exact == question)
    }

    @Test
    func keepsGreedyOutputBelowTheThreshold() {
        let token = UnifiedRnntDecoder.finalPunctuation(
            lastToken: word, candidate: (period, 0.01), threshold: 0.05, punctuationIds: punctuation)
        #expect(token == nil)
    }

    @Test
    func isOffWithoutAThreshold() {
        let token = UnifiedRnntDecoder.finalPunctuation(
            lastToken: word, candidate: (period, 0.9), threshold: nil, punctuationIds: punctuation)
        #expect(token == nil)
    }

    @Test
    func neverFollowsPunctuationOrAnEmptyTranscript() {
        for last in [period, comma] {
            let token = UnifiedRnntDecoder.finalPunctuation(
                lastToken: last, candidate: (period, 0.9), threshold: 0.05, punctuationIds: punctuation)
            #expect(token == nil)
        }
        let empty = UnifiedRnntDecoder.finalPunctuation(
            lastToken: nil, candidate: (period, 0.9), threshold: 0.05, punctuationIds: punctuation)
        #expect(empty == nil)
        let none = UnifiedRnntDecoder.finalPunctuation(
            lastToken: word, candidate: nil, threshold: 0.05, punctuationIds: punctuation)
        #expect(none == nil)
    }

    @Test
    func findsTerminalAndPunctuationOnlyPieces() {
        let vocabulary: [Int: String] = [
            period: ".", question: "?", 1007: "!", comma: ",", 5: "\u{2581}the", 6: "'", 7: "\u{2581}.", 8: "s",
            9: "$",
        ]
        let ids = UnifiedRnntDecoder.punctuationIds(vocabulary: vocabulary)
        #expect(ids.terminal == [period, question, 1007, 7])
        #expect(ids.all == [period, question, 1007, comma, 6, 7])
    }
}
