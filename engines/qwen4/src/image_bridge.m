#import "image_bridge.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <stdlib.h>
#include <string.h>

static void writeErr(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0) return;
    if (!msg) msg = "unknown image error";
    strncpy(buf, msg, cap - 1);
    buf[cap - 1] = '\0';
}

// Channel layout of one decoded pixel inside the CGImage data provider.
typedef struct {
    int r, g, b; // byte offsets of the color channels (gray: all equal)
    int alpha;   // byte offset of alpha or -1
    bool premultiplied;
} PixelLayout;

static inline uint8_t unpremultiply(uint8_t c, uint8_t a) {
    if (a == 0) return 0;
    if (a == 255) return c;
    const unsigned v = ((unsigned)c * 255u + a / 2u) / a;
    return (uint8_t)(v > 255u ? 255u : v);
}

// Reads 8- or 16-bit RGB / gray / indexed samples straight from the data provider.
static bool readRaw(CGImageRef img, uint8_t *dst, size_t w, size_t h) {
    const size_t bpc = CGImageGetBitsPerComponent(img);
    const size_t bpp = CGImageGetBitsPerPixel(img);
    const size_t bpr = CGImageGetBytesPerRow(img);
    const CGBitmapInfo info = CGImageGetBitmapInfo(img);
    const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(img);
    CGColorSpaceRef cs = CGImageGetColorSpace(img);
    if (!cs) return false;
    if (info & kCGBitmapFloatComponents) return false;
    if (bpc != 8 && bpc != 16) return false;
    const CGColorSpaceModel model = CGColorSpaceGetModel(cs);
    const size_t bytes_pc = bpc / 8;
    const size_t channels = bpp / bpc;
    if (channels * bpc != bpp || channels == 0) return false;

    uint8_t palette[256 * 3];
    size_t palette_n = 0;
    size_t color_channels;
    if (model == kCGColorSpaceModelRGB) {
        color_channels = 3;
    } else if (model == kCGColorSpaceModelMonochrome) {
        color_channels = 1;
    } else if (model == kCGColorSpaceModelIndexed) {
        if (bpc != 8) return false;
        CGColorSpaceRef base = CGColorSpaceGetBaseColorSpace(cs);
        if (!base || CGColorSpaceGetModel(base) != kCGColorSpaceModelRGB) return false;
        palette_n = CGColorSpaceGetColorTableCount(cs);
        if (palette_n == 0 || palette_n > 256) return false;
        CGColorSpaceGetColorTable(cs, palette);
        color_channels = 1;
    } else {
        return false;
    }

    const bool has_alpha = !(alpha == kCGImageAlphaNone || alpha == kCGImageAlphaNoneSkipLast ||
                             alpha == kCGImageAlphaNoneSkipFirst);
    const bool skip = (alpha == kCGImageAlphaNoneSkipLast || alpha == kCGImageAlphaNoneSkipFirst);
    const size_t expect = color_channels + ((has_alpha || skip) ? 1 : 0);
    if (channels != expect) return false;
    const bool alpha_first = (alpha == kCGImageAlphaFirst || alpha == kCGImageAlphaPremultipliedFirst ||
                              alpha == kCGImageAlphaNoneSkipFirst);
    const bool premul = (alpha == kCGImageAlphaPremultipliedFirst || alpha == kCGImageAlphaPremultipliedLast);

    // Logical component order -> byte offsets (word byte order may reverse the pixel).
    int comp_off[4];
    for (size_t c = 0; c < channels; ++c) comp_off[c] = (int)(c * bytes_pc);
    const uint32_t order = info & kCGBitmapByteOrderMask;
    bool little_words = false;
    if (order == kCGBitmapByteOrder32Little && bpp == 32) little_words = true;
    if (order == kCGBitmapByteOrder16Little && bpp == 16 && bpc == 8) little_words = true;
    if (little_words) {
        for (size_t c = 0; c < channels; ++c) comp_off[c] = (int)((channels - 1 - c) * bytes_pc);
    }
    // 16-bit components: pick the most significant byte.
    int msb = 0;
    if (bytes_pc == 2) {
        const bool little16 = (order == kCGBitmapByteOrder16Little) || (order == kCGBitmapByteOrder32Little);
        msb = little16 ? 1 : 0;
    }

    PixelLayout lay;
    const size_t first_color = alpha_first ? 1 : 0;
    lay.r = comp_off[first_color] + msb;
    lay.g = comp_off[first_color + (color_channels == 3 ? 1 : 0)] + msb;
    lay.b = comp_off[first_color + (color_channels == 3 ? 2 : 0)] + msb;
    lay.alpha = has_alpha ? (comp_off[alpha_first ? 0 : color_channels] + msb) : -1;
    lay.premultiplied = premul;

    CGDataProviderRef prov = CGImageGetDataProvider(img);
    if (!prov) return false;
    CFDataRef data = CGDataProviderCopyData(prov);
    if (!data) return false;
    const uint8_t *src = CFDataGetBytePtr(data);
    const size_t src_len = (size_t)CFDataGetLength(data);
    const size_t px_bytes = bpp / 8;
    if (h == 0 || bpr < w * px_bytes || src_len < (h - 1) * bpr + w * px_bytes) {
        CFRelease(data);
        return false;
    }
    for (size_t y = 0; y < h; ++y) {
        const uint8_t *row = src + y * bpr;
        uint8_t *out = dst + y * w * 3;
        for (size_t x = 0; x < w; ++x) {
            const uint8_t *px = row + x * px_bytes;
            uint8_t r = px[lay.r], g = px[lay.g], b = px[lay.b];
            if (palette_n) {
                const size_t i = r < palette_n ? r : (palette_n - 1);
                r = palette[i * 3 + 0];
                g = palette[i * 3 + 1];
                b = palette[i * 3 + 2];
            }
            if (lay.premultiplied && lay.alpha >= 0) {
                const uint8_t a = px[lay.alpha];
                r = unpremultiply(r, a);
                g = unpremultiply(g, a);
                b = unpremultiply(b, a);
            }
            out[x * 3 + 0] = r;
            out[x * 3 + 1] = g;
            out[x * 3 + 2] = b;
        }
    }
    CFRelease(data);
    return true;
}

// Fallback for exotic encodings (CMYK, float, packed): color-managed redraw into sRGB RGBA8.
static bool readRedraw(CGImageRef img, uint8_t *dst, size_t w, size_t h) {
    CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!srgb) return false;
    uint8_t *rgba = (uint8_t *)calloc(w * h, 4);
    if (!rgba) {
        CGColorSpaceRelease(srgb);
        return false;
    }
    CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4, srgb,
                                             kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(srgb);
    if (!ctx) {
        free(rgba);
        return false;
    }
    CGContextSetBlendMode(ctx, kCGBlendModeCopy);
    CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
    CGContextRelease(ctx);
    for (size_t i = 0; i < w * h; ++i) {
        const uint8_t a = rgba[i * 4 + 3];
        dst[i * 3 + 0] = unpremultiply(rgba[i * 4 + 0], a);
        dst[i * 3 + 1] = unpremultiply(rgba[i * 4 + 1], a);
        dst[i * 3 + 2] = unpremultiply(rgba[i * 4 + 2], a);
    }
    free(rgba);
    return true;
}

// PIL `ImageOps.exif_transpose` on an RGB8 buffer.
static uint8_t *applyOrientation(const uint8_t *src, uint32_t W, uint32_t H, uint32_t orient,
                                 uint32_t *out_w, uint32_t *out_h) {
    const bool swap = orient >= 5 && orient <= 8;
    const uint32_t ow = swap ? H : W;
    const uint32_t oh = swap ? W : H;
    uint8_t *dst = (uint8_t *)malloc((size_t)ow * oh * 3);
    if (!dst) return NULL;
    for (uint32_t y = 0; y < oh; ++y) {
        for (uint32_t x = 0; x < ow; ++x) {
            uint32_t sx = x, sy = y;
            switch (orient) {
                case 2: sx = W - 1 - x; sy = y; break;
                case 3: sx = W - 1 - x; sy = H - 1 - y; break;
                case 4: sx = x; sy = H - 1 - y; break;
                case 5: sx = y; sy = x; break;
                case 6: sx = y; sy = H - 1 - x; break;
                case 7: sx = W - 1 - y; sy = H - 1 - x; break;
                case 8: sx = W - 1 - y; sy = x; break;
                default: break;
            }
            memcpy(dst + ((size_t)y * ow + x) * 3, src + ((size_t)sy * W + sx) * 3, 3);
        }
    }
    *out_w = ow;
    *out_h = oh;
    return dst;
}

bool kiln_image_decode_rgb8(
    const uint8_t *bytes,
    size_t byte_len,
    uint64_t max_pixels,
    KilnDecodedImage *out,
    char *err_buf,
    size_t err_buf_cap
) {
    if (!bytes || byte_len == 0 || !out) {
        writeErr(err_buf, err_buf_cap, "empty image payload");
        return false;
    }
    memset(out, 0, sizeof(*out));
    @autoreleasepool {
        CFDataRef cf = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, bytes, (CFIndex)byte_len, kCFAllocatorNull);
        if (!cf) {
            writeErr(err_buf, err_buf_cap, "image buffer allocation failed");
            return false;
        }
        NSDictionary *opts = @{ (__bridge NSString *)kCGImageSourceShouldCache: @NO };
        CGImageSourceRef srcRef = CGImageSourceCreateWithData(cf, (__bridge CFDictionaryRef)opts);
        CFRelease(cf);
        if (!srcRef || CGImageSourceGetCount(srcRef) < 1) {
            if (srcRef) CFRelease(srcRef);
            writeErr(err_buf, err_buf_cap, "unsupported or corrupt image data");
            return false;
        }
        uint32_t orient = 1;
        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(srcRef, 0, NULL);
        if (props) {
            CFNumberRef o = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyOrientation);
            int v = 1;
            if (o && CFNumberGetValue(o, kCFNumberIntType, &v) && v >= 1 && v <= 8) orient = (uint32_t)v;
            CFRelease(props);
        }
        CGImageRef img = CGImageSourceCreateImageAtIndex(srcRef, 0, (__bridge CFDictionaryRef)opts);
        CFRelease(srcRef);
        if (!img) {
            writeErr(err_buf, err_buf_cap, "image decode failed");
            return false;
        }
        const size_t w = CGImageGetWidth(img);
        const size_t h = CGImageGetHeight(img);
        if (w == 0 || h == 0 || w > 65535 || h > 65535 || (uint64_t)w * (uint64_t)h > max_pixels) {
            CGImageRelease(img);
            writeErr(err_buf, err_buf_cap, "image dimensions exceed the decoder limit");
            return false;
        }
        uint8_t *rgb = (uint8_t *)malloc(w * h * 3);
        if (!rgb) {
            CGImageRelease(img);
            writeErr(err_buf, err_buf_cap, "image allocation failed");
            return false;
        }
        uint32_t fmt = 1;
        if (!readRaw(img, rgb, w, h)) {
            fmt = 2;
            if (!readRedraw(img, rgb, w, h)) {
                free(rgb);
                CGImageRelease(img);
                writeErr(err_buf, err_buf_cap, "unsupported image pixel format");
                return false;
            }
        }
        CGImageRelease(img);
        uint32_t ow = (uint32_t)w, oh = (uint32_t)h;
        if (orient != 1) {
            uint8_t *rot = applyOrientation(rgb, (uint32_t)w, (uint32_t)h, orient, &ow, &oh);
            free(rgb);
            if (!rot) {
                writeErr(err_buf, err_buf_cap, "image allocation failed");
                return false;
            }
            rgb = rot;
        }
        out->rgb = rgb;
        out->width = ow;
        out->height = oh;
        out->source_format = fmt;
        out->orientation = orient;
        return true;
    }
}

void kiln_image_free(KilnDecodedImage *img) {
    if (!img) return;
    free(img->rgb);
    img->rgb = NULL;
    img->width = 0;
    img->height = 0;
}

bool kiln_image_encode_png_rgb8(
    const uint8_t *rgb,
    uint32_t width,
    uint32_t height,
    uint8_t **out_bytes,
    size_t *out_len,
    char *err_buf,
    size_t err_buf_cap
) {
    if (!rgb || width == 0 || height == 0 || !out_bytes || !out_len) {
        writeErr(err_buf, err_buf_cap, "invalid PNG encode arguments");
        return false;
    }
    *out_bytes = NULL;
    *out_len = 0;
    @autoreleasepool {
        CFDataRef pix = CFDataCreate(kCFAllocatorDefault, rgb, (CFIndex)((size_t)width * height * 3));
        CGDataProviderRef prov = pix ? CGDataProviderCreateWithCFData(pix) : NULL;
        if (pix) CFRelease(pix);
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGImageRef img = (prov && srgb)
            ? CGImageCreate(width, height, 8, 24, (size_t)width * 3, srgb,
                            kCGImageAlphaNone | kCGBitmapByteOrderDefault, prov, NULL, false,
                            kCGRenderingIntentDefault)
            : NULL;
        if (prov) CGDataProviderRelease(prov);
        if (srgb) CGColorSpaceRelease(srgb);
        if (!img) {
            writeErr(err_buf, err_buf_cap, "CGImageCreate failed");
            return false;
        }
        CFMutableDataRef outData = CFDataCreateMutable(kCFAllocatorDefault, 0);
        CGImageDestinationRef dst = outData
            ? CGImageDestinationCreateWithData(outData, (__bridge CFStringRef)@"public.png", 1, NULL)
            : NULL;
        if (!dst) {
            if (outData) CFRelease(outData);
            CGImageRelease(img);
            writeErr(err_buf, err_buf_cap, "PNG destination failed");
            return false;
        }
        CGImageDestinationAddImage(dst, img, NULL);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        if (!ok) {
            CFRelease(outData);
            writeErr(err_buf, err_buf_cap, "PNG encode failed");
            return false;
        }
        const size_t n = (size_t)CFDataGetLength(outData);
        uint8_t *buf = (uint8_t *)malloc(n);
        if (!buf) {
            CFRelease(outData);
            writeErr(err_buf, err_buf_cap, "PNG allocation failed");
            return false;
        }
        memcpy(buf, CFDataGetBytePtr(outData), n);
        CFRelease(outData);
        *out_bytes = buf;
        *out_len = n;
        return true;
    }
}
