import ClassifierCore
import CoreML
import Foundation
import UIKit

private struct ResultRow: Codable {
    let fixture: String
    let scores: [Float]
    let top3: [String]
}

private func runParityProbe() throws -> [ResultRow] {
    let bundle = Bundle.main
    guard let modelPath = bundle.url(forResource: "Flowers", withExtension: "mlmodelc"),
          let labelsPath = bundle.url(forResource: "flowers-labels", withExtension: "txt") else {
        throw CocoaError(.fileNoSuchFile)
    }
    let labels = try String(contentsOf: labelsPath, encoding: .utf8)
        .split(whereSeparator: \.isNewline).map(String.init)
    let config = MLModelConfiguration()
    config.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: modelPath, configuration: config)
    guard let outputName = model.modelDescription.outputDescriptionsByName.keys.first,
          model.modelDescription.outputDescriptionsByName.count == 1 else {
        throw CocoaError(.fileReadCorruptFile)
    }

    return try labels.map { label in
        guard let fixtureURL = bundle.url(forResource: "flowers-\(label)", withExtension: "bin") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let tensor = try MLMultiArray(shape: [1, 96, 96, 3], dataType: .float32)
        let data = try Data(contentsOf: fixtureURL)
        guard data.count == tensor.count * MemoryLayout<UInt32>.size else {
            throw CocoaError(.fileReadCorruptFile)
        }
        data.withUnsafeBytes { bytes in
            for index in 0..<tensor.count {
                let bits = bytes.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self)
                tensor[index] = NSNumber(value: Float(bitPattern: UInt32(littleEndian: bits)))
            }
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["rgb": tensor])
        let prediction = try model.prediction(from: input)
        guard let values = prediction.featureValue(for: outputName)?.multiArrayValue,
              values.count == labels.count else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let scores = (0..<values.count).map { values[$0].floatValue }
        guard scores.allSatisfy(\.isFinite) else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let shared = KotlinFloatArray(size: Int32(scores.count))
        for (index, score) in scores.enumerated() {
            shared.set(index: Int32(index), value: score)
        }
        let predictions = ClassificationKt.topPredictions(scores: shared, labels: labels, limit: 3)
        return ResultRow(fixture: label, scores: scores, top3: predictions.map(\.label))
    }
}

@main
final class ClassifierProbe: UIResponder, UIApplicationDelegate {
    var window: UIWindow?

    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions options: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        let viewController = UIViewController()
        let message = UILabel()
        message.translatesAutoresizingMaskIntoConstraints = false
        message.numberOfLines = 0
        message.text = "Core ML 正在运行三张测试图…"
        viewController.view.backgroundColor = .systemBackground
        viewController.view.addSubview(message)
        NSLayoutConstraint.activate([
            message.leadingAnchor.constraint(equalTo: viewController.view.layoutMarginsGuide.leadingAnchor),
            message.trailingAnchor.constraint(equalTo: viewController.view.layoutMarginsGuide.trailingAnchor),
            message.centerYAnchor.constraint(equalTo: viewController.view.centerYAnchor),
        ])

        let window = UIWindow(frame: UIScreen.main.bounds)
        window.rootViewController = viewController
        window.makeKeyAndVisible()
        self.window = window

        DispatchQueue.global(qos: .userInitiated).async {
            let text: String
            do {
                let records = try runParityProbe()
                let directory = try FileManager.default.url(
                    for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true
                )
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let report = try encoder.encode(records)
                try report.write(to: directory.appendingPathComponent("parity.json"), options: .atomic)
                text = records.map { "\($0.fixture) → \($0.top3.joined(separator: ", "))" }.joined(separator: "\n")
            } catch {
                text = "Core ML 实验失败\n\(error)"
                NSLog("%@", text)
            }
            DispatchQueue.main.async { message.text = text }
        }
        return true
    }
}
