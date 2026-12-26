import Foundation
import Vision

// Read one JPEG at a time from stdin. Never retain frames on disk.
while let line = readLine() {
    autoreleasepool {
        guard let data = Data(base64Encoded: line) else { return }
        let handler = VNImageRequestHandler(data: data, options: [:])
        var result: [String: Any] = [:]
        let text = VNRecognizeTextRequest()
        text.recognitionLevel = .accurate
        text.usesLanguageCorrection = false
        let faces = VNDetectFaceRectanglesRequest()
        let labels = VNClassifyImageRequest()
        let attention = VNGenerateAttentionBasedSaliencyImageRequest()
        var failures = [String]()
        for request in [text, faces, labels, attention] as [VNRequest] {
            do { try handler.perform([request]) }
            catch { failures.append(String(describing: type(of: request))) }
        }
        func box(_ r: CGRect) -> [Double] {
            [r.minX, 1 - r.maxY, r.width, r.height]
        }
        result["text"] = (text.results ?? []).compactMap { item -> [String: Any]? in
            guard let best = item.topCandidates(1).first, best.confidence >= 0.55 else { return nil }
            return ["value": best.string, "box": box(item.boundingBox), "confidence": best.confidence]
        }
        result["faces"] = (faces.results ?? []).map { box($0.boundingBox) }
        result["labels"] = (labels.results ?? []).prefix(6).filter { $0.confidence >= 0.15 }.map {
            ["name": $0.identifier, "confidence": $0.confidence] as [String: Any]
        }
        result["attention"] = (attention.results?.first?.salientObjects ?? []).map { box($0.boundingBox) }
        result["failed"] = failures
        if let bytes = try? JSONSerialization.data(withJSONObject: result) {
            print(String(decoding: bytes, as: UTF8.self))
        } else { print("{}") }
        fflush(stdout)
    }
}
