import Foundation
import MLX
import MLXNN
import XCTest
@testable import DLSSMLX

final class VideoSuperResolutionTests: XCTestCase {
  private func zeroWeights() -> [String: MLXArray] {
    VideoSuperResolver.weightShapes.mapValues { zeros($0, dtype: .float16) }
  }

  func testOutputHeadQuantizationShufflePaddingAndBatch() throws {
    var weights = zeroWeights()
    let bias = (0..<48).map { Float16(Float($0 - 24) / 24) }
    weights["output.project.bias"] = MLXArray(bias)
    let model = try VideoSuperResolver(weights: weights)
    let h = 9, w = 11
    let pixels = (0..<(2*h*w*3)).map { i in
      Float(i / (h*w*3)) * 0.5 + 0.15 + Float(i % 3) * 0.05
    }
    let output = try model.upscale(MLXArray(pixels, [2,h,w,3]))
    XCTAssertEqual(output.shape, [2,h*2,w*2,3])
    let values = output.asArray(Float.self)
    for n in 0..<2 {
      for y in 0..<(h*2) {
        for x in 0..<(w*2) {
          for c in 0..<3 {
            let color = pixels[n*h*w*3+c]
            let quantized = (color * 255).rounded(.toNearestOrEven) / 255
            let base = Float(Float16((quantized - 0.5) * 2))
            let head = Float(Float16(tanh(Float(bias[c*16+(y%4)*4+x%4]))))
            let composed = Float(Float16(min(max((base + head) * 0.5 + 0.5, 0), 1)))
            let expected = floor(composed * 255) / 255
            let i = ((n*h*2+y)*w*2+x)*3+c
            XCTAssertEqual(values[i], expected, accuracy: 1.01/255)
          }
        }
      }
    }
  }

  func testRejectsInvalidWeightsAndInputShapes() throws {
    var weights = zeroWeights()
    weights.removeValue(forKey: "encoder0.conv0.weight")
    XCTAssertThrowsError(try VideoSuperResolver(weights: weights))
    weights = zeroWeights()
    weights["output.project.bias"] = zeros([47], dtype: .float16)
    XCTAssertThrowsError(try VideoSuperResolver(weights: weights))
    weights = zeroWeights()
    weights["output.project.bias"] = MLXArray.full([48], values: MLXArray(Float.infinity))
    XCTAssertThrowsError(try VideoSuperResolver(weights: weights))
    let model = try VideoSuperResolver(weights: zeroWeights())
    XCTAssertThrowsError(try model.upscale(zeros([1,32,32,4])))
    XCTAssertThrowsError(try model.upscale(zeros([32,32,3])))
    XCTAssertThrowsError(try model.upscale(zeros([1,32,32,3], dtype: .uint8)))
  }

  func testBaselineIsUpscaleWithZeroResidual() throws {
    let model = try VideoSuperResolver(weights: zeroWeights())
    let h = 9, w = 11
    let pixels = (0..<(h*w*3)).map { Float(($0 * 37) % 255) / 255 }
    let input = MLXArray(pixels, [1,h,w,3])
    let upscaled = try model.upscale(input), baseline = try model.baseline(input)
    XCTAssertEqual(baseline.shape, [1,h*2,w*2,3])
    XCTAssertEqual(abs(upscaled - baseline).max().item(Float.self), 0)
  }

  /// A zero network residual must return the bicubic HDR frame unchanged,
  /// including values far above the proxy's SDR range.
  func testHDRZeroResidualIsBicubicNits() throws {
    let resolver = MLXHDRSuperResolver(model: try VideoSuperResolver(weights: zeroWeights()))
    let h = 10, w = 14
    let pixels: [Float] = (0..<(h*w*3)).map {
      let x = ($0/3)%w, c = $0%3
      return x < w/2 ? (c == 0 ? 1000 : 40) : Float(x) * 12 + Float(c) + 1
    }
    let frame = MLXVideoFrame(MLXArray(pixels, [1,h,w,3]))
    let result = try resolver.upscale(frame, referenceWhiteNits: 203, maximumLuminanceRatio: 2)
    XCTAssertEqual(result.width, w*2)
    XCTAssertEqual(result.height, h*2)
    let expected = maximum(Upsample(scaleFactor: 2.0, mode: .cubic())(frame.array), MLXArray(Float(0)))
    let error = abs(result.array - expected).max().item(Float.self)
    XCTAssertLessThan(error, 0.01)
    XCTAssertGreaterThan(result.array.max().item(Float.self), 900)
  }

  /// Real weights on an HDR frame: finite, 2x, and HDR highlights kept.
  func testHDRRealWeightsWhenConfigured() throws {
    guard let path = ProcessInfo.processInfo.environment["MLXDLSS_VSR_WEIGHTS"] else {
      throw XCTSkip("set MLXDLSS_VSR_WEIGHTS to vsr.safetensors")
    }
    let resolver = try MLXHDRSuperResolver(weightsURL: URL(fileURLWithPath: path))
    let h = 144, w = 256
    let pixels: [Float] = (0..<(h*w*3)).map {
      let x = ($0/3)%w, y = ($0/3)/w
      return (x/8 + y/8) % 2 == 0 ? 1000 : 5
    }
    let frame = MLXVideoFrame(MLXArray(pixels, [1,h,w,3]))
    let start = ContinuousClock.now
    let result = try resolver.upscale(frame, referenceWhiteNits: 203, maximumLuminanceRatio: 2)
    let elapsed = start.duration(to: .now)
    XCTAssertEqual(result.width, w*2)
    XCTAssertEqual(result.height, h*2)
    XCTAssertTrue(isFinite(result.array).all().item(Bool.self))
    XCTAssertGreaterThanOrEqual(result.array.min().item(Float.self), 0)
    XCTAssertGreaterThan(result.array.max().item(Float.self), 500)
    print("hdr-vsr 256x144->512x288 first-call wall=\(elapsed)")
  }

  /// The manifest and vendor captures stay outside the repository.
  func testVendorParityWhenConfigured() throws {
    struct Case: Decodable { let input: String; let output: String; let maximumError: Float? }
    struct Manifest: Decodable { let weights: String; let cases: [Case] }
    guard let path = ProcessInfo.processInfo.environment["MLXDLSS_VSR_REFERENCE"] else {
      throw XCTSkip("set MLXDLSS_VSR_REFERENCE to a private oracle manifest")
    }
    let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
    XCTAssertFalse(manifest.cases.isEmpty)
    let model = try VideoSuperResolver(weightsURL: URL(fileURLWithPath: manifest.weights))
    for item in manifest.cases {
      let input = try loadArray(url: URL(fileURLWithPath: item.input))
      let reference = try loadArray(url: URL(fileURLWithPath: item.output))
      let result = try model.upscale(input.expandedDimensions(axis: 0)).squeezed(axis: 0)
      XCTAssertEqual(result.shape, reference.shape)
      let difference = abs(result - reference)
      XCTAssertTrue(isFinite(result).all().item(Bool.self))
      XCTAssertLessThanOrEqual(difference.max().item(Float.self), item.maximumError ?? 1.01/255, item.input)
      XCTAssertLessThan(difference.mean().item(Float.self), 0.001, item.input)
    }
  }
}
