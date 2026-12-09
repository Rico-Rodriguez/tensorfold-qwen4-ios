import SwiftUI
import UIKit
import ImageIO
import Vision
import UniformTypeIdentifiers

/// Zero-copy PhotosPicker Transferable that copies the compressed image to a temp URL without loading 48MP ProRAW bytes into RAM.
struct TransferableImageFile: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .image) { received in
            let dst = FileManager.default.temporaryDirectory
                .appendingPathComponent("tf_pick_\(UUID().uuidString)")
                .appendingPathExtension(received.file.pathExtension.isEmpty ? "img" : received.file.pathExtension)
            try? FileManager.default.removeItem(at: dst)
            try FileManager.default.copyItem(at: received.file, to: dst)
            return Self(url: dst)
        }
    }
}

struct CameraPicker: UIViewControllerRepresentable {
    var onImage: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = UIImagePickerController.isSourceTypeAvailable(.camera) ? .camera : .photoLibrary
        picker.delegate = context.coordinator
        picker.allowsEditing = false
        return picker
    }

    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UINavigationControllerDelegate, UIImagePickerControllerDelegate {
        let parent: CameraPicker
        init(_ parent: CameraPicker) { self.parent = parent }

        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            let small: UIImage? = autoreleasepool {
                if let url = info[.imageURL] as? URL,
                   let down = ImageRgbConverter.downsample(url: url, maxSide: 640) {
                    return down
                }
                if let img = info[.originalImage] as? UIImage {
                    return ImageRgbConverter.downsample(image: img, maxSide: 640)
                }
                return nil
            }
            if let small = small {
                parent.onImage(small)
            }
            parent.dismiss()
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            parent.dismiss()
        }
    }
}

enum ImageRgbConverter {
    /// Target longest edge matched to the Qwen4 vision token budget (each token = 32x32 pixels).
    static func maxSideForTokens(_ maxTokens: UInt32) -> CGFloat {
        switch maxTokens {
        case ...64: return 320
        case ...128: return 448
        case ...192: return 512
        default: return 640
        }
    }

    /// On-device Apple Neural Engine OCR (VNRecognizeTextRequest) to extract text in ~50ms with negligible RAM.
    static func recognizeText(in image: UIImage) async -> String {
        await Task.detached(priority: .userInitiated) {
            guard let cg = image.cgImage else { return "" }
            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .accurate
            req.usesLanguageCorrection = true
            let handler = VNImageRequestHandler(cgImage: cg, options: [:])
            do {
                try handler.perform([req])
                let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
                return lines.joined(separator: "\n")
            } catch {
                return ""
            }
        }.value
    }

    /// Decode compressed image bytes (HEIC/JPEG/PNG) directly at thumbnail scale via ImageIO without decoding a 48MP bitmap into RAM.
    static func downsample(data: Data, maxSide: CGFloat = 640) -> UIImage? {
        let srcOpts: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let src = CGImageSourceCreateWithData(data as CFData, srcOpts as CFDictionary) else {
            return nil
        }
        return makeThumbnail(from: src, maxSide: maxSide)
    }

    static func downsample(url: URL, maxSide: CGFloat = 768) -> UIImage? {
        let srcOpts: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let src = CGImageSourceCreateWithURL(url as CFURL, srcOpts as CFDictionary) else {
            return nil
        }
        return makeThumbnail(from: src, maxSide: maxSide)
    }

    static func downsample(image: UIImage, maxSide: CGFloat = 768) -> UIImage {
        let orig = image.size
        guard orig.width > 0, orig.height > 0 else { return image }
        let scale = min(1.0, maxSide / max(orig.width, orig.height))
        let w = max(16, Int(round(orig.width * scale)))
        let h = max(16, Int(round(orig.height * scale)))
        let fmt = UIGraphicsImageRendererFormat()
        fmt.scale = 1.0
        fmt.opaque = true
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: w, height: h), format: fmt)
        return renderer.image { _ in
            UIColor.white.setFill()
            UIRectFill(CGRect(x: 0, y: 0, width: w, height: h))
            image.draw(in: CGRect(x: 0, y: 0, width: w, height: h))
        }
    }

    private static func makeThumbnail(from src: CGImageSource, maxSide: CGFloat) -> UIImage? {
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceShouldCacheImmediately: false,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: Int(maxSide)
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
            return nil
        }
        return UIImage(cgImage: cg)
    }

    /// Single-pass scale + RGB extraction matched to the target vision token budget.
    static func toRgbBytes(_ image: UIImage, maxSide: CGFloat = 512) -> (data: Data, width: UInt32, height: UInt32)? {
        let origSize = image.size
        guard origSize.width > 0, origSize.height > 0 else { return nil }
        let scale = min(1.0, maxSide / max(origSize.width, origSize.height))
        let w = max(32, Int(round(origSize.width * scale)))
        let h = max(32, Int(round(origSize.height * scale)))

        let cgToDraw: CGImage?
        if image.imageOrientation == .up, let direct = image.cgImage {
            cgToDraw = direct
        } else {
            let format = UIGraphicsImageRendererFormat()
            format.scale = 1.0
            format.opaque = true
            let renderer = UIGraphicsImageRenderer(size: CGSize(width: w, height: h), format: format)
            cgToDraw = renderer.image { _ in
                UIColor.white.setFill()
                UIRectFill(CGRect(x: 0, y: 0, width: w, height: h))
                image.draw(in: CGRect(x: 0, y: 0, width: w, height: h))
            }.cgImage
        }
        guard let cg = cgToDraw else { return nil }
        let bytesPerRow = w * 4
        var rgba = [UInt8](repeating: 255, count: h * bytesPerRow)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let cgCtx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            return nil
        }
        cgCtx.interpolationQuality = .high
        cgCtx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))

        var rgb = Data(count: w * h * 3)
        rgb.withUnsafeMutableBytes { dstRaw in
            guard let dst = dstRaw.bindMemory(to: UInt8.self).baseAddress else { return }
            var si = 0
            var di = 0
            let total = w * h
            for _ in 0..<total {
                dst[di] = rgba[si]
                dst[di + 1] = rgba[si + 1]
                dst[di + 2] = rgba[si + 2]
                si += 4
                di += 3
            }
        }
        return (rgb, UInt32(w), UInt32(h))
    }
}
