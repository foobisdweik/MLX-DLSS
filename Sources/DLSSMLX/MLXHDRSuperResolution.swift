import DLSSCore
import Foundation
import MLX
import MLXNN

/// RTX VSR 2x for linear BT.2020 frames in absolute nits.
///
/// VSR only accepts RGB8 in [0,1], so it runs on the display-codec proxy. The
/// change VSR makes over its own bicubic baseline is then transferred onto a
/// bicubic 2x of the HDR frame by the same resolve step that neural rendering
/// uses. A zero network residual therefore returns exactly the bicubic HDR frame.
public final class MLXHDRSuperResolver: @unchecked Sendable {
  public static let scale = 2

  private let model: VideoSuperResolver
  private let codec = MLXNeuralRenderingDisplayCodec()
  private let cubic = Upsample(scaleFactor: 2.0, mode: .cubic())

  public convenience init(weightsURL: URL) throws {
    try self.init(model: VideoSuperResolver(weightsURL: weightsURL))
  }

  public init(model: VideoSuperResolver) { self.model = model }

  /// Returns a frame twice as wide and tall, in the same units as `frame`.
  public func upscale(_ frame: MLXVideoFrame, referenceWhiteNits: Float,
    maximumLuminanceRatio: Float) throws -> MLXVideoFrame {
    let color = NeuralRenderingDisplayCodecConfiguration(whitePoint: referenceWhiteNits,
      transferStrength: 1, colorStrength: 1, maximumLuminanceRatio: maximumLuminanceRatio,
      workingPrimaries: .bt2020)
    let proxy = codec.encode(frame.array, configuration: color)
    let upscaled = contiguous(try model.upscale(proxy))
    let baseline = contiguous(try model.baseline(proxy))
    // Bicubic overshoot beside highlights can go below zero, which is not light.
    let original = contiguous(maximum(cubic(frame.array), MLXArray(Float(0))))
    // The transferred VSR residual can undershoot below zero beside edges.
    // Negative nits are ringing, not out-of-gamut colour, so they are clipped.
    let resolved = codec.resolve(proxy: baseline, model: upscaled, original: original, configuration: color)
    return MLXVideoFrame(maximum(resolved, MLXArray(Float(0))))
  }
}
