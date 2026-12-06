// Apple Vision OCR for scanned Journal officiel pages (on-device, no network).
// Usage: swift vision_ocr.swift page1.png page2.png ... > out.txt
// Lines are grouped into right/left columns and emitted right column first,
// which is the reading order of the Arabic edition.
import Foundation
import Vision
import AppKit

struct Line { let text: String; let x: Double; let y: Double; let width: Double }

func recognize(_ path: String) -> [Line] {
    guard let image = NSImage(contentsOfFile: path),
          let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        FileHandle.standardError.write("cannot read \(path)\n".data(using: .utf8)!)
        return []
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["ar-SA", "fr-FR"]
    request.usesLanguageCorrection = true
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([request])
    return (request.results ?? []).compactMap { observation in
        guard let candidate = observation.topCandidates(1).first else { return nil }
        let box = observation.boundingBox  // normalized, origin bottom-left
        return Line(text: candidate.string, x: box.midX, y: 1 - box.maxY, width: box.width)
    }
}

if CommandLine.arguments.count > 1, CommandLine.arguments[1] == "--languages" {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    print((try? request.supportedRecognitionLanguages()) ?? [])
    exit(0)
}

for path in CommandLine.arguments.dropFirst() {
    let lines = recognize(path)
    // Full-width lines (headers, titles) stay in vertical order; the rest split by column.
    let wide = lines.filter { $0.width > 0.6 }
    let right = lines.filter { $0.width <= 0.6 && $0.x >= 0.5 }.sorted { $0.y < $1.y }
    let left = lines.filter { $0.width <= 0.6 && $0.x < 0.5 }.sorted { $0.y < $1.y }
    print("=== \((path as NSString).lastPathComponent)")
    for line in wide.sorted(by: { $0.y < $1.y }) + right + left { print(line.text) }
    print("")
}
