#ifndef KILN_QWEN4_IMAGE_BRIDGE_H
#define KILN_QWEN4_IMAGE_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *rgb;    // malloc'd interleaved RGB8 [height][width][3]; release via kiln_image_free()
    uint32_t width;  // after EXIF orientation
    uint32_t height; // after EXIF orientation
    uint32_t source_format; // 1 = raw decoded samples (no color management), 2 = sRGB redraw fallback
    uint32_t orientation;   // EXIF orientation applied (1 = none)
} KilnDecodedImage;

// Zero-dependency ImageIO decoder for PNG / JPEG / WebP bytes (no Python, no libpng/libjpeg).
// Mirrors `PIL.ImageOps.exif_transpose(Image.open(...)).convert("RGB")`: decoded samples are
// read back without color management, alpha is dropped (not composited), 16-bit channels keep
// their high byte, and the EXIF orientation is applied. Rejects images above `max_pixels`.
bool kiln_image_decode_rgb8(
    const uint8_t *bytes,
    size_t byte_len,
    uint64_t max_pixels,
    KilnDecodedImage *out,
    char *err_buf,
    size_t err_buf_cap
);

void kiln_image_free(KilnDecodedImage *img);

// Encodes RGB8 pixels as PNG (ImageIO) so tests build image fixtures without binary files in git.
// Caller releases `*out_bytes` with free().
bool kiln_image_encode_png_rgb8(
    const uint8_t *rgb,
    uint32_t width,
    uint32_t height,
    uint8_t **out_bytes,
    size_t *out_len,
    char *err_buf,
    size_t err_buf_cap
);

#ifdef __cplusplus
}
#endif

#endif
