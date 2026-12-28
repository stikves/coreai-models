// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Accelerate
import CoreGraphics
import Foundation
import ImageIO

/// Shared CGImage conversion utilities for diffusion and other vision pipelines.
public enum CGImageUtils {
    /// Load and decode the first image in a file into a `CGImage`. Expands a leading `~`.
    ///
    /// Throws `ImagePreprocessorError.loadFailed` when the file cannot be opened or decoded.
    public static func load(from path: String) throws -> CGImage {
        try load(from: URL(fileURLWithPath: NSString(string: path).expandingTildeInPath))
    }

    /// Load and decode the first image at `url` into a `CGImage`.
    ///
    /// Throws `ImagePreprocessorError.loadFailed` when the file cannot be opened or decoded.
    public static func load(from url: URL) throws -> CGImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let image = decodeUpright(source)
        else {
            throw ImagePreprocessorError.loadFailed(url)
        }
        return image
    }

    /// Decode the first image in `data` (any format ImageIO reads) into a `CGImage`, rotated and
    /// mirrored to its EXIF orientation so it is upright.
    ///
    /// Throws `ImagePreprocessorError.decodeFailed` when the data cannot be decoded.
    public static func load(data: Data) throws -> CGImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
            let image = decodeUpright(source)
        else {
            throw ImagePreprocessorError.decodeFailed
        }
        return image
    }

    /// Decode the first image of `source`, then apply its EXIF orientation. Orientation 1 or
    /// missing returns the decoded pixels untouched.
    static func decodeUpright(_ source: CGImageSource) -> CGImage? {
        guard let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let orientation = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        guard (2...8).contains(orientation) else { return image }
        return applyOrientation(orientation, to: image)
    }

    /// Return `image` rotated and mirrored so that it displays upright under EXIF `orientation`
    /// (2...8). Pixels are rendered as sRGB RGBA8. Returns nil if the context cannot be made.
    ///
    /// For an output pixel `(x, y)`, the source pixel is `(sx, sy)` with `w`, `h` the source size:
    /// 2 `(w-1-x, y)`, 3 `(w-1-x, h-1-y)`, 4 `(x, h-1-y)`, 5 `(y, x)`, 6 `(y, h-1-x)`,
    /// 7 `(w-1-y, h-1-x)`, 8 `(w-1-y, x)`. Orientations 5 to 8 swap width and height.
    static func applyOrientation(_ orientation: Int, to image: CGImage) -> CGImage? {
        let w = image.width
        let h = image.height
        let transposes = (5...8).contains(orientation)
        let outWidth = transposes ? h : w
        let outHeight = transposes ? w : h

        // CGContext space has its origin at the bottom left. Each transform maps a point (X, Y) of
        // the source drawn at (0, 0, w, h) to the destination, with Y = h - row for the source.
        let transform: CGAffineTransform
        switch orientation {
        case 2: transform = CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: CGFloat(w), ty: 0)
        case 3: transform = CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: CGFloat(w), ty: CGFloat(h))
        case 4: transform = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: CGFloat(h))
        case 5: transform = CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: CGFloat(h), ty: CGFloat(w))
        case 6: transform = CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: CGFloat(w))
        case 7: transform = CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
        default: transform = CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: CGFloat(h), ty: 0)  // 8
        }

        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
            let context = CGContext(
                data: nil, width: outWidth, height: outHeight,
                bitsPerComponent: 8, bytesPerRow: 4 * outWidth,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        context.interpolationQuality = .none
        context.concatenate(transform)
        context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return context.makeImage()
    }

    /// Resize a CGImage to `side × side` using CGContext with high-quality interpolation.
    public static func resize(_ image: CGImage, to side: Int) -> CGImage? {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
            let ctx = CGContext(
                data: nil, width: side, height: side,
                bitsPerComponent: 8, bytesPerRow: 4 * side,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
        return ctx.makeImage()
    }

    /// Convert a CGImage to planar RGB floats in [-1, 1] with layout [3, H, W] flattened.
    ///
    /// Renders into an sRGB RGBA8 context, then vectorizes UInt8→Float32 and applies
    /// (pixel / 127.5) − 1.0 for all three channels in a single vDSP pass.
    public static func toNormalizedPlanarRGB(_ image: CGImage) throws -> [Float] {
        let width = image.width
        let height = image.height

        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
            let context = CGContext(
                data: nil, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: 4 * width,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
            let ptr = context.data?.bindMemory(to: UInt8.self, capacity: width * height * 4)
        else {
            throw ImagePreprocessorError.renderFailed
        }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        let pixelCount = height * width
        var result = [Float](repeating: 0, count: 3 * pixelCount)
        result.withUnsafeMutableBufferPointer { buf in
            let base = buf.baseAddress!
            vDSP_vfltu8(ptr, 4, base, 1, vDSP_Length(pixelCount))
            vDSP_vfltu8(ptr + 1, 4, base + pixelCount, 1, vDSP_Length(pixelCount))
            vDSP_vfltu8(ptr + 2, 4, base + 2 * pixelCount, 1, vDSP_Length(pixelCount))
            var scale: Float = 1.0 / 127.5
            var bias: Float = -1.0
            vDSP_vsmsa(base, 1, &scale, &bias, base, 1, vDSP_Length(3 * pixelCount))
        }
        return result
    }
}
