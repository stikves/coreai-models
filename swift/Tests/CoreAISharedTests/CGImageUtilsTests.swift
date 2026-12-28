// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreGraphics
import Foundation
import ImageIO
import TestUtilities
import Testing

@testable import CoreAIShared

@Suite("CGImageUtils")
struct CGImageUtilsTests {
    // MARK: - load

    @Test("load: reads a written PNG back at its original size")
    func loadRoundTrips() throws {
        let image = try #require(makeSolidCGImage(r: 10, g: 20, b: 30, side: 5))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("cgimageutils-load-\(UUID().uuidString).png")
        let dest = try #require(
            CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        #expect(CGImageDestinationFinalize(dest))
        defer { try? FileManager.default.removeItem(at: url) }

        let loaded = try CGImageUtils.load(from: url.path)
        #expect(loaded.width == 5)
        #expect(loaded.height == 5)

        let viaURL = try CGImageUtils.load(from: url)
        #expect(viaURL.width == 5)
        #expect(viaURL.height == 5)
    }

    @Test("load: a missing file throws loadFailed")
    func loadMissingThrows() {
        #expect(throws: ImagePreprocessorError.self) {
            _ = try CGImageUtils.load(from: "/nonexistent/\(UUID().uuidString).png")
        }
    }

    // MARK: - toNormalizedPlanarRGB

    @Test("White image normalizes to 1.0")
    func rgbFloatsWhite() throws {
        let image = try #require(makeSolidCGImage(r: 255, g: 255, b: 255, side: 4))
        let floats = try CGImageUtils.toNormalizedPlanarRGB(image)
        #expect(floats.count == 3 * 4 * 4)
        #expect(floats.allSatisfy { abs($0 - 1.0) < 1e-3 })
    }

    @Test("Black image normalizes to -1.0")
    func rgbFloatsBlack() throws {
        let image = try #require(makeSolidCGImage(r: 0, g: 0, b: 0, side: 4))
        let floats = try CGImageUtils.toNormalizedPlanarRGB(image)
        #expect(floats.allSatisfy { abs($0 + 1.0) < 1e-3 })
    }

    @Test("Red image has correct planar NCHW layout")
    func rgbFloatsPlanarLayout() throws {
        let side = 4
        let image = try #require(makeSolidCGImage(r: 255, g: 0, b: 0, side: side))
        let floats = try CGImageUtils.toNormalizedPlanarRGB(image)
        let pixelCount = side * side
        let rChannel = floats[0..<pixelCount]
        let gChannel = floats[pixelCount..<(2 * pixelCount)]
        let bChannel = floats[(2 * pixelCount)..<(3 * pixelCount)]
        #expect(rChannel.allSatisfy { $0 > 0.9 })
        #expect(gChannel.allSatisfy { $0 < -0.9 })
        #expect(bChannel.allSatisfy { $0 < -0.9 })
    }

    // MARK: - resize

    @Test("resize: output dimensions match requested side")
    func resizeDimensions() {
        let image = makeSolidCGImage(r: 128, g: 64, b: 32, side: 16)!
        let resized = CGImageUtils.resize(image, to: 8)!
        #expect(resized.width == 8)
        #expect(resized.height == 8)
    }
}

@Suite("EXIF orientation")
struct ExifOrientationTests {
    static let width = 3
    static let height = 2

    /// RGBA8 bytes of a 3x2 image in which each pixel encodes its own (x, y), so any rotation or
    /// mirror shows up in the pixel values.
    static func sourceBytes() -> [UInt8] {
        var bytes: [UInt8] = []
        for y in 0..<height {
            for x in 0..<width {
                bytes += [UInt8(40 * x + 10), UInt8(90 * y + 20), 77, 255]
            }
        }
        return bytes
    }

    static func makeImage(bytes: [UInt8], width: Int, height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
            let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)
        else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: 4 * width, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false,
            intent: .defaultIntent)
    }

    /// Write the source as a lossless TIFF tagged with `orientation`.
    static func writeTIFF(orientation: Int, to url: URL) -> Bool {
        guard let image = makeImage(bytes: sourceBytes(), width: width, height: height),
            let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.tiff" as CFString, 1, nil)
        else { return false }
        CGImageDestinationAddImage(dest, image, [kCGImagePropertyOrientation: orientation] as CFDictionary)
        return CGImageDestinationFinalize(dest)
    }

    static func pixels(of image: CGImage) -> [UInt8]? {
        let w = image.width
        let h = image.height
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
            let ctx = CGContext(
                data: nil, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: 4 * w, space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
            let ptr = ctx.data?.bindMemory(to: UInt8.self, capacity: 4 * w * h)
        else { return nil }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return Array(UnsafeBufferPointer(start: ptr, count: 4 * w * h))
    }

    /// The upright pixels for `orientation`, from the EXIF definition: output (x, y) reads the
    /// source pixel listed for that orientation.
    static func expected(orientation: Int) -> [UInt8] {
        let src = sourceBytes()
        let w = width
        let h = height
        let transposes = (5...8).contains(orientation)
        let outW = transposes ? h : w
        let outH = transposes ? w : h
        var out: [UInt8] = []
        for y in 0..<outH {
            for x in 0..<outW {
                let (sx, sy): (Int, Int)
                switch orientation {
                case 1: (sx, sy) = (x, y)
                case 2: (sx, sy) = (w - 1 - x, y)
                case 3: (sx, sy) = (w - 1 - x, h - 1 - y)
                case 4: (sx, sy) = (x, h - 1 - y)
                case 5: (sx, sy) = (y, x)
                case 6: (sx, sy) = (y, h - 1 - x)
                case 7: (sx, sy) = (w - 1 - y, h - 1 - x)
                default: (sx, sy) = (w - 1 - y, x)
                }
                let i = 4 * (sy * w + sx)
                out += src[i..<(i + 4)]
            }
        }
        return out
    }

    @Test("load: orientation 6 swaps width and height and rotates the pixels")
    func orientationSixRotates() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("exif-6-\(UUID().uuidString).tiff")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(Self.writeTIFF(orientation: 6, to: url))

        let loaded = try CGImageUtils.load(from: url)
        #expect(loaded.width == Self.height)
        #expect(loaded.height == Self.width)
        #expect(Self.pixels(of: loaded) == Self.expected(orientation: 6))
    }

    @Test("load: orientation 3 keeps the size and rotates 180 degrees")
    func orientationThreeRotates() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("exif-3-\(UUID().uuidString).tiff")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(Self.writeTIFF(orientation: 3, to: url))

        let loaded = try CGImageUtils.load(from: url)
        #expect(loaded.width == Self.width)
        #expect(loaded.height == Self.height)
        #expect(Self.pixels(of: loaded) == Self.expected(orientation: 3))
    }

    @Test("load: every orientation 2 to 8 matches the EXIF definition")
    func allOrientations() throws {
        for orientation in 2...8 {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("exif-\(orientation)-\(UUID().uuidString).tiff")
            defer { try? FileManager.default.removeItem(at: url) }
            #expect(Self.writeTIFF(orientation: orientation, to: url))

            let loaded = try CGImageUtils.load(from: url)
            #expect(Self.pixels(of: loaded) == Self.expected(orientation: orientation))
        }
    }

    @Test("load: orientation 1 returns the stored pixels unchanged")
    func orientationOneUnchanged() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("exif-1-\(UUID().uuidString).tiff")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(Self.writeTIFF(orientation: 1, to: url))

        let loaded = try CGImageUtils.load(from: url)
        #expect(loaded.width == Self.width)
        #expect(loaded.height == Self.height)
        #expect(Self.pixels(of: loaded) == Self.sourceBytes())
    }

    @Test("loadCGImage: the CoreImage path swaps width and height for orientation 6")
    func loadCGImageHonorsOrientation() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("exif-ci-6-\(UUID().uuidString).tiff")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(Self.writeTIFF(orientation: 6, to: url))

        let loaded = try ImagePreprocessor.loadCGImage(contentsOf: url)
        #expect(loaded.width == Self.height)
        #expect(loaded.height == Self.width)
    }
}
