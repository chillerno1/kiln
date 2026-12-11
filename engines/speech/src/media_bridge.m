#define ACCELERATE_NEW_LAPACK 1
#import "media_bridge.h"

#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#include <stdlib.h>
#include <string.h>

static const size_t kApplePageBytes = 16384;

static size_t roundUpPage(size_t n) {
    if (n == 0) return kApplePageBytes;
    const size_t rem = n % kApplePageBytes;
    return rem == 0 ? n : (n + (kApplePageBytes - rem));
}

static void writeErr(char *buf, size_t cap, NSString *msg) {
    if (!buf || cap == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown media error";
    if (!utf8) utf8 = "unknown media error";
    strncpy(buf, utf8, cap - 1);
    buf[cap - 1] = '\0';
}

bool kiln_media_decode_16k_mono(
    const char *file_path,
    KilnDecodedAudio *out,
    char *err_buf,
    size_t err_buf_cap
) {
    if (!file_path || !out) {
        writeErr(err_buf, err_buf_cap, @"null path or output pointer");
        return false;
    }
    memset(out, 0, sizeof(*out));

    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:file_path];
        if (!nsPath || ![[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
            writeErr(err_buf, err_buf_cap, @"media file does not exist");
            return false;
        }

        NSURL *url = [NSURL fileURLWithPath:nsPath];
        NSDictionary *assetOpts = @{ AVURLAssetPreferPreciseDurationAndTimingKey: @YES };
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:assetOpts];

        NSArray<AVAssetTrack *> *tracks = [asset tracksWithMediaType:AVMediaTypeAudio];
        if (!tracks || tracks.count == 0) {
            writeErr(err_buf, err_buf_cap, @"media container has no audio track");
            return false;
        }
        AVAssetTrack *track = tracks[0];

        uint32_t srcRate = 16000;
        uint32_t srcCh = 1;
        NSArray *descList = track.formatDescriptions;
        if (descList && descList.count > 0) {
            CMAudioFormatDescriptionRef fmtDesc = (__bridge CMAudioFormatDescriptionRef)descList[0];
            const AudioStreamBasicDescription *asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc);
            if (asbd) {
                if (asbd->mSampleRate > 0.0) srcRate = (uint32_t)(asbd->mSampleRate + 0.5);
                if (asbd->mChannelsPerFrame > 0) srcCh = asbd->mChannelsPerFrame;
            }
        }

        NSError *readerErr = nil;
        AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:asset error:&readerErr];
        if (!reader || readerErr) {
            writeErr(err_buf, err_buf_cap, readerErr ? readerErr.localizedDescription : @"AVAssetReader init failed");
            return false;
        }

        NSDictionary *pcmSettings = @{
            AVFormatIDKey: @(kAudioFormatLinearPCM),
            AVSampleRateKey: @(16000.0),
            AVNumberOfChannelsKey: @(1),
            AVLinearPCMBitDepthKey: @(32),
            AVLinearPCMIsFloatKey: @YES,
            AVLinearPCMIsBigEndianKey: @NO,
            AVLinearPCMIsNonInterleaved: @NO,
        };

        AVAssetReaderTrackOutput *trackOut =
            [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:pcmSettings];
        trackOut.alwaysCopiesSampleData = NO;

        if (![reader canAddOutput:trackOut]) {
            writeErr(err_buf, err_buf_cap, @"AVAssetReader cannot attach 16 kHz float32 PCM output");
            return false;
        }
        [reader addOutput:trackOut];

        if (![reader startReading]) {
            writeErr(err_buf, err_buf_cap, reader.error ? reader.error.localizedDescription : @"AVAssetReader startReading failed");
            return false;
        }

        CMTime dur = asset.duration;
        double estSec = (CMTIME_IS_NUMERIC(dur) && dur.timescale > 0) ? CMTimeGetSeconds(dur) : 10.0;
        if (!(estSec > 0.1)) estSec = 10.0;

        size_t capBytes = roundUpPage((size_t)(estSec * 16000.0 * sizeof(float) * 1.15) + kApplePageBytes);
        void *mem = NULL;
        if (posix_memalign(&mem, kApplePageBytes, capBytes) != 0 || !mem) {
            [reader cancelReading];
            writeErr(err_buf, err_buf_cap, @"posix_memalign failed");
            return false;
        }

        size_t usedBytes = 0;
        while (reader.status == AVAssetReaderStatusReading) {
            CMSampleBufferRef sbuf = [trackOut copyNextSampleBuffer];
            if (!sbuf) break;

            CMBlockBufferRef bbuf = CMSampleBufferGetDataBuffer(sbuf);
            if (bbuf) {
                const size_t chunkLen = CMBlockBufferGetDataLength(bbuf);
                if (chunkLen > 0) {
                    if (usedBytes + chunkLen > capBytes) {
                        size_t newCap = capBytes * 2;
                        while (newCap < usedBytes + chunkLen) newCap *= 2;
                        newCap = roundUpPage(newCap);
                        void *newMem = NULL;
                        if (posix_memalign(&newMem, kApplePageBytes, newCap) != 0 || !newMem) {
                            CFRelease(sbuf);
                            free(mem);
                            [reader cancelReading];
                            writeErr(err_buf, err_buf_cap, @"posix_memalign grow failed");
                            return false;
                        }
                        if (usedBytes > 0) memcpy(newMem, mem, usedBytes);
                        free(mem);
                        mem = newMem;
                        capBytes = newCap;
                    }
                    OSStatus st = CMBlockBufferCopyDataBytes(bbuf, 0, chunkLen, (uint8_t *)mem + usedBytes);
                    if (st != kCMBlockBufferNoErr) {
                        CFRelease(sbuf);
                        free(mem);
                        [reader cancelReading];
                        writeErr(err_buf, err_buf_cap, @"CMBlockBufferCopyDataBytes failed");
                        return false;
                    }
                    usedBytes += chunkLen;
                }
            }
            CFRelease(sbuf);
        }

        if (reader.status == AVAssetReaderStatusFailed) {
            NSString *desc = reader.error ? reader.error.localizedDescription : @"AVAssetReader failed mid-stream";
            free(mem);
            writeErr(err_buf, err_buf_cap, desc);
            return false;
        }

        const size_t numSamples = usedBytes / sizeof(float);
        const size_t tightAligned = roundUpPage(numSamples * sizeof(float));
        if (tightAligned < capBytes) {
            void *shrunk = NULL;
            if (posix_memalign(&shrunk, kApplePageBytes, tightAligned) == 0 && shrunk) {
                if (usedBytes > 0) memcpy(shrunk, mem, numSamples * sizeof(float));
                free(mem);
                mem = shrunk;
                capBytes = tightAligned;
            }
        }
        if (capBytes > numSamples * sizeof(float)) {
            memset((uint8_t *)mem + numSamples * sizeof(float), 0, capBytes - numSamples * sizeof(float));
        }

        out->page_aligned_samples = (float *)mem;
        out->num_samples = numSamples;
        out->aligned_byte_len = capBytes;
        out->source_sample_rate = srcRate;
        out->source_channels = srcCh;
        out->duration_seconds = (double)numSamples / 16000.0;
        return true;
    }
}

void kiln_media_free_audio(KilnDecodedAudio *audio) {
    if (!audio) return;
    if (audio->page_aligned_samples) {
        free(audio->page_aligned_samples);
    }
    memset(audio, 0, sizeof(*audio));
}

bool kiln_media_write_aac_m4a(
    const char *file_path,
    const float *samples_16k,
    size_t num_samples,
    char *err_buf,
    size_t err_buf_cap
) {
    if (!file_path || (!samples_16k && num_samples > 0)) {
        writeErr(err_buf, err_buf_cap, @"invalid arguments to kiln_media_write_aac_m4a");
        return false;
    }

    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:file_path];
        [[NSFileManager defaultManager] removeItemAtPath:nsPath error:nil];
        NSURL *url = [NSURL fileURLWithPath:nsPath];

        NSDictionary *aacSettings = @{
            AVFormatIDKey: @(kAudioFormatMPEG4AAC),
            AVSampleRateKey: @(16000.0),
            AVNumberOfChannelsKey: @(1),
            AVEncoderBitRateKey: @(32000),
        };

        NSError *err = nil;
        AVAudioFile *audioFile = [[AVAudioFile alloc] initForWriting:url
                                                            settings:aacSettings
                                                        commonFormat:AVAudioPCMFormatFloat32
                                                         interleaved:NO
                                                               error:&err];
        if (!audioFile || err) {
            writeErr(err_buf, err_buf_cap, err ? err.localizedDescription : @"AVAudioFile initForWriting failed");
            return false;
        }

        if (num_samples > 0) {
            AVAudioFrameCount cap = (AVAudioFrameCount)num_samples;
            AVAudioPCMBuffer *pcmBuf = [[AVAudioPCMBuffer alloc] initWithPCMFormat:audioFile.processingFormat
                                                                     frameCapacity:cap];
            if (!pcmBuf || !pcmBuf.floatChannelData || !pcmBuf.floatChannelData[0]) {
                writeErr(err_buf, err_buf_cap, @"AVAudioPCMBuffer allocation failed");
                return false;
            }
            memcpy(pcmBuf.floatChannelData[0], samples_16k, num_samples * sizeof(float));
            pcmBuf.frameLength = cap;

            if (![audioFile writeFromBuffer:pcmBuf error:&err]) {
                writeErr(err_buf, err_buf_cap, err ? err.localizedDescription : @"AVAudioFile writeFromBuffer failed");
                return false;
            }
        }
        return true;
    }
}

void kiln_speech_sgemm_nn(
    int m,
    int n,
    int k,
    const float *a,
    const float *b,
    float *c
) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f, a, k, b, n, 0.0f, c, n);
}
