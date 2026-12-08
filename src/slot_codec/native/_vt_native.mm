// Native Apple Silicon VideoToolbox 10-bit HEVC shim for slot-codec.
// Eliminates ffmpeg subprocess startup, Unix pipes, and 50% wasted UV chroma I/O
// while emitting/consuming 100% standard Annex-B HEVC Main10 bitstreams.

#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr uint8_t kAnnexBStart[4] = {0x00, 0x00, 0x00, 0x01};

struct EncodeCapture final {
  std::vector<uint8_t> annexB;
  OSStatus status = noErr;
  bool emitParamSets = false;
};

void encodeCallback(void * /*outputRefCon*/, void *sourceFrameRefCon, OSStatus status,
                    VTEncodeInfoFlags /*infoFlags*/, CMSampleBufferRef sampleBuffer) {
  auto *cap = static_cast<EncodeCapture *>(sourceFrameRefCon);
  if (!cap)
    return;
  if (status != noErr || !sampleBuffer) {
    cap->status = status != noErr ? status : -1;
    return;
  }

  if (cap->emitParamSets) {
    CMFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(sampleBuffer);
    if (fmt) {
      size_t paramCount = 0;
      if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, 0, nullptr, nullptr, &paramCount, nullptr) == noErr) {
        for (size_t i = 0; i < paramCount; ++i) {
          const uint8_t *ps = nullptr;
          size_t psSize = 0;
          if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, i, &ps, &psSize, nullptr, nullptr) == noErr &&
              ps && psSize > 0) {
            cap->annexB.insert(cap->annexB.end(), kAnnexBStart, kAnnexBStart + 4);
            cap->annexB.insert(cap->annexB.end(), ps, ps + psSize);
          }
        }
      }
    }
  }

  CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sampleBuffer);
  if (!block)
    return;
  size_t totalLen = 0;
  char *dataPtr = nullptr;
  if (CMBlockBufferGetDataPointer(block, 0, nullptr, &totalLen, &dataPtr) != noErr || !dataPtr) {
    cap->status = -2;
    return;
  }

  size_t pos = 0;
  while (pos + 4 <= totalLen) {
    uint32_t naluLen = 0;
    std::memcpy(&naluLen, dataPtr + pos, 4);
    naluLen = CFSwapInt32BigToHost(naluLen);
    pos += 4;
    if (pos + naluLen > totalLen)
      break;
    cap->annexB.insert(cap->annexB.end(), kAnnexBStart, kAnnexBStart + 4);
    cap->annexB.insert(cap->annexB.end(), reinterpret_cast<const uint8_t *>(dataPtr + pos),
                       reinterpret_cast<const uint8_t *>(dataPtr + pos + naluLen));
    pos += naluLen;
  }
}

struct DecodeCapture final {
  CVPixelBufferRef pixelBuffer = nullptr;
  OSStatus status = noErr;
};

void decodeCallback(void * /*decompressionRefCon*/, void *sourceFrameRefCon, OSStatus status,
                    VTDecodeInfoFlags /*infoFlags*/, CVImageBufferRef imageBuffer, CMTime /*pts*/,
                    CMTime /*duration*/) {
  auto *cap = static_cast<DecodeCapture *>(sourceFrameRefCon);
  if (!cap)
    return;
  cap->status = status;
  if (status == noErr && imageBuffer) {
    CFRetain(imageBuffer);
    cap->pixelBuffer = imageBuffer;
  }
}

void fillNeutralChroma(CVPixelBufferRef pb) noexcept {
  if (CVPixelBufferGetPlaneCount(pb) < 2)
    return;
  const size_t uvHeight = CVPixelBufferGetHeightOfPlane(pb, 1);
  const size_t uvRowBytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
  auto *uvBase = static_cast<uint16_t *>(CVPixelBufferGetBaseAddressOfPlane(pb, 1));
  const size_t cols = uvRowBytes / sizeof(uint16_t);
  for (size_t r = 0; r < uvHeight; ++r)
    std::fill_n(uvBase + r * cols, cols, static_cast<uint16_t>(512u << 6));
}

struct GopRange final {
  uint32_t start = 0;
  uint32_t end = 0;
};

struct AccessUnit final {
  std::vector<std::vector<uint8_t>> paramSets;
  std::vector<uint8_t> hvccFrame;
  bool isKeyFrame = false;
};

// Parse Annex-B HEVC bitstream into per-frame HVCC access units using SIMD memchr.
std::vector<AccessUnit> parseAnnexBStream(const uint8_t *bytes, size_t n) {
  std::vector<AccessUnit> frames;
  std::vector<std::vector<uint8_t>> curParamSets;
  AccessUnit cur;
  bool hasVcl = false;

  auto flushFrame = [&]() {
    if (!hasVcl)
      return;
    cur.paramSets = curParamSets;
    frames.push_back(std::move(cur));
    cur = AccessUnit{};
    hasVcl = false;
  };

  auto findStart = [&](size_t from, size_t &codeLen) -> size_t {
    size_t p = from;
    while (p + 3 <= n) {
      const auto *hit = static_cast<const uint8_t *>(std::memchr(bytes + p, 0, n - p - 2));
      if (!hit)
        return n;
      p = static_cast<size_t>(hit - bytes);
      if (p + 4 <= n && bytes[p + 1] == 0 && bytes[p + 2] == 0 && bytes[p + 3] == 1) {
        codeLen = 4;
        return p;
      }
      if (p + 3 <= n && bytes[p + 1] == 0 && bytes[p + 2] == 1) {
        codeLen = 3;
        return p;
      }
      ++p;
    }
    return n;
  };

  size_t scLen = 0;
  size_t i = findStart(0, scLen);
  bool resetPsOnNext = false;
  while (i < n) {
    const size_t naluStart = i + scLen;
    size_t nextScLen = 0;
    const size_t next = findStart(naluStart, nextScLen);
    if (naluStart + 2 <= next) {
      const size_t len = next - naluStart;
      const uint8_t naluType = (bytes[naluStart] >> 1) & 0x3Fu;
      if (naluType == 32 || naluType == 33 || naluType == 34) {
        flushFrame();
        if (resetPsOnNext) {
          curParamSets.clear();
          resetPsOnNext = false;
        }
        if (naluType == 32) {
          // New VPS starts a fresh parameter set triplet.
          curParamSets.clear();
        }
        curParamSets.emplace_back(bytes + naluStart, bytes + next);
      } else if (naluType <= 31) {
        const bool firstSlice = (len >= 3) && ((bytes[naluStart + 2] & 0x80u) != 0);
        if (firstSlice && hasVcl)
          flushFrame();
        if (naluType >= 16 && naluType <= 21)
          cur.isKeyFrame = true;
        const uint32_t beLen = CFSwapInt32HostToBig(static_cast<uint32_t>(len));
        const auto *lp = reinterpret_cast<const uint8_t *>(&beLen);
        cur.hvccFrame.insert(cur.hvccFrame.end(), lp, lp + 4);
        cur.hvccFrame.insert(cur.hvccFrame.end(), bytes + naluStart, bytes + next);
        hasVcl = true;
        resetPsOnNext = true;
      }
    }
    i = next;
    scLen = nextScLen;
  }
  flushFrame();
  return frames;
}

int encodeGopRange(const uint16_t *yFrames, uint32_t width, uint32_t height, float quality,
                   const std::vector<GopRange> &gops, size_t gopBegin, size_t gopEnd,
                   std::vector<std::vector<uint8_t>> &gopOutputs) {
  const int32_t pixFmt = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
  CFNumberRef pixFmtNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pixFmt);
  CFNumberRef wNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &width);
  CFNumberRef hNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &height);
  const void *pbKeys[] = {kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey, kCVPixelBufferHeightKey};
  const void *pbVals[] = {pixFmtNum, wNum, hNum};
  CFDictionaryRef pbAttrs = CFDictionaryCreate(kCFAllocatorDefault, pbKeys, pbVals, 3,
                                               &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
  CFRelease(pixFmtNum);
  CFRelease(wNum);
  CFRelease(hNum);

  const void *specKeys[] = {kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder};
  const void *specVals[] = {kCFBooleanTrue};
  CFDictionaryRef encSpec = CFDictionaryCreate(kCFAllocatorDefault, specKeys, specVals, 1,
                                               &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);

  VTCompressionSessionRef session = nullptr;
  OSStatus st = VTCompressionSessionCreate(kCFAllocatorDefault, static_cast<int32_t>(width),
                                           static_cast<int32_t>(height), kCMVideoCodecType_HEVC, encSpec, pbAttrs,
                                           kCFAllocatorDefault, encodeCallback, nullptr, &session);
  CFRelease(pbAttrs);
  CFRelease(encSpec);
  if (st != noErr || !session)
    return st != noErr ? static_cast<int>(st) : -10;

  VTSessionSetProperty(session, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_HEVC_Main10_AutoLevel);
  VTSessionSetProperty(session, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse);
  VTSessionSetProperty(session, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
  const int32_t maxGop = 64;
  CFNumberRef gopNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &maxGop);
  VTSessionSetProperty(session, kVTCompressionPropertyKey_MaxKeyFrameInterval, gopNum);
  CFRelease(gopNum);

  const float clampedQ = std::clamp(quality, 0.05f, 1.0f);
  CFNumberRef qNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberFloat32Type, &clampedQ);
  VTSessionSetProperty(session, kVTCompressionPropertyKey_Quality, qNum);
  CFRelease(qNum);

  VTCompressionSessionPrepareToEncodeFrames(session);
  CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(session);
  if (!pool) {
    VTCompressionSessionInvalidate(session);
    CFRelease(session);
    return -11;
  }

  const void *fpKeys[] = {kVTEncodeFrameOptionKey_ForceKeyFrame};
  const void *fpVals[] = {kCFBooleanTrue};
  CFDictionaryRef keyProps = CFDictionaryCreate(kCFAllocatorDefault, fpKeys, fpVals, 1,
                                                &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);

  int err = 0;
  int64_t ptsCounter = 0;
  const size_t frameElems = static_cast<size_t>(width) * height;
  std::vector<std::vector<std::unique_ptr<EncodeCapture>>> gopCaps(gopEnd - gopBegin);

  for (size_t gi = gopBegin; gi < gopEnd && err == 0; ++gi) {
    const GopRange g = gops[gi];
    const uint32_t count = g.end - g.start;
    auto &caps = gopCaps[gi - gopBegin];
    caps.reserve(count);

    for (uint32_t offset = 0; offset < count; ++offset) {
      CVPixelBufferRef pb = nullptr;
      if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb) != kCVReturnSuccess || !pb) {
        err = -12;
        break;
      }
      CVPixelBufferLockBaseAddress(pb, 0);
      auto *yBase = static_cast<uint16_t *>(CVPixelBufferGetBaseAddressOfPlane(pb, 0));
      const size_t yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / sizeof(uint16_t);
      const uint16_t *src = yFrames + static_cast<size_t>(g.start + offset) * frameElems;
      for (uint32_t r = 0; r < height; ++r) {
        uint16_t *dstRow = yBase + static_cast<size_t>(r) * yStride;
        const uint16_t *srcRow = src + static_cast<size_t>(r) * width;
        for (uint32_t x = 0; x < width; ++x)
          dstRow[x] = static_cast<uint16_t>(srcRow[x] << 6);
      }
      fillNeutralChroma(pb);
      CVPixelBufferUnlockBaseAddress(pb, 0);

      auto cap = std::make_unique<EncodeCapture>();
      cap->emitParamSets = (offset == 0);
      const CMTime pts = CMTimeMake(ptsCounter++, 30);
      st = VTCompressionSessionEncodeFrame(session, pb, pts, kCMTimeInvalid, offset == 0 ? keyProps : nullptr,
                                           cap.get(), nullptr);
      CVPixelBufferRelease(pb);
      if (st != noErr) {
        err = static_cast<int>(st);
        break;
      }
      caps.push_back(std::move(cap));
    }
  }

  // Drain the Media Engine ONCE across all GOPs assigned to this worker.
  const OSStatus fl = VTCompressionSessionCompleteFrames(session, kCMTimeInvalid);
  if (err == 0 && fl != noErr)
    err = static_cast<int>(fl);
  if (err == 0) {
    for (size_t gi = gopBegin; gi < gopEnd && err == 0; ++gi) {
      const auto &caps = gopCaps[gi - gopBegin];
      size_t total = 0;
      for (const auto &c : caps) {
        if (c->status != noErr || c->annexB.empty()) {
          err = c->status != noErr ? static_cast<int>(c->status) : -13;
          break;
        }
        total += c->annexB.size();
      }
      if (err == 0) {
        auto &out = gopOutputs[gi];
        out.reserve(total);
        for (const auto &c : caps)
          out.insert(out.end(), c->annexB.begin(), c->annexB.end());
      }
    }
  }

  CFRelease(keyProps);
  VTCompressionSessionInvalidate(session);
  CFRelease(session);
  return err;
}

int decodeGopRange(const std::vector<AccessUnit> &frames, const std::vector<GopRange> &gops, size_t gopBegin,
                   size_t gopEnd, uint32_t width, uint32_t height, uint16_t *outY10) {
  VTDecompressionSessionRef session = nullptr;
  CMVideoFormatDescriptionRef fmt = nullptr;
  std::vector<std::vector<uint8_t>> curPs;

  auto resetDec = [&]() {
    if (session) {
      VTDecompressionSessionInvalidate(session);
      CFRelease(session);
      session = nullptr;
    }
    if (fmt) {
      CFRelease(fmt);
      fmt = nullptr;
    }
    curPs.clear();
  };

  auto ensureDec = [&](const std::vector<std::vector<uint8_t>> &ps) -> int {
    if (session && fmt && curPs == ps)
      return 0;
    if (session)
      VTDecompressionSessionWaitForAsynchronousFrames(session);
    resetDec();
    if (ps.size() < 3)
      return -20;

    std::vector<const uint8_t *> ptrs(ps.size());
    std::vector<size_t> sizes(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) {
      ptrs[i] = ps[i].data();
      sizes[i] = ps[i].size();
    }
    OSStatus st = CMVideoFormatDescriptionCreateFromHEVCParameterSets(kCFAllocatorDefault, ps.size(), ptrs.data(),
                                                                      sizes.data(), 4, nullptr, &fmt);
    if (st != noErr || !fmt)
      return st != noErr ? static_cast<int>(st) : -21;

    const int32_t pixFmt = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
    CFNumberRef pixFmtNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pixFmt);
    const void *dstKeys[] = {kCVPixelBufferPixelFormatTypeKey};
    const void *dstVals[] = {pixFmtNum};
    CFDictionaryRef dstAttrs = CFDictionaryCreate(kCFAllocatorDefault, dstKeys, dstVals, 1,
                                                  &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(pixFmtNum);

    VTDecompressionOutputCallbackRecord cb{};
    cb.decompressionOutputCallback = decodeCallback;
    cb.decompressionOutputRefCon = nullptr;

    st = VTDecompressionSessionCreate(kCFAllocatorDefault, fmt, nullptr, dstAttrs, &cb, &session);
    CFRelease(dstAttrs);
    if (st != noErr || !session) {
      resetDec();
      return st != noErr ? static_cast<int>(st) : -22;
    }
    curPs = ps;
    return 0;
  };

  int err = 0;
  const size_t frameElems = static_cast<size_t>(width) * height;
  constexpr uint32_t kBatchSize = 16;

  for (size_t gi = gopBegin; gi < gopEnd && err == 0; ++gi) {
    const GopRange g = gops[gi];
    uint32_t f = g.start;
    while (f < g.end && err == 0) {
      const uint32_t batchEnd = std::min(g.end, f + kBatchSize);
      const uint32_t n = batchEnd - f;
      std::vector<std::unique_ptr<DecodeCapture>> caps;
      caps.reserve(n);

      for (uint32_t idx = f; idx < batchEnd; ++idx) {
        const AccessUnit &au = frames[idx];
        err = ensureDec(au.paramSets);
        if (err != 0)
          break;

        CMBlockBufferRef bb = nullptr;
        OSStatus st = CMBlockBufferCreateWithMemoryBlock(
            kCFAllocatorDefault, const_cast<uint8_t *>(au.hvccFrame.data()), au.hvccFrame.size(), kCFAllocatorNull,
            nullptr, 0, au.hvccFrame.size(), 0, &bb);
        if (st != noErr || !bb) {
          err = st != noErr ? static_cast<int>(st) : -23;
          break;
        }
        CMSampleBufferRef sb = nullptr;
        const size_t ssz = au.hvccFrame.size();
        st = CMSampleBufferCreateReady(kCFAllocatorDefault, bb, fmt, 1, 0, nullptr, 1, &ssz, &sb);
        CFRelease(bb);
        if (st != noErr || !sb) {
          err = st != noErr ? static_cast<int>(st) : -24;
          break;
        }

        auto cap = std::make_unique<DecodeCapture>();
        st = VTDecompressionSessionDecodeFrame(session, sb, kVTDecodeFrame_EnableAsynchronousDecompression, cap.get(),
                                               nullptr);
        CFRelease(sb);
        if (st != noErr) {
          err = static_cast<int>(st);
          break;
        }
        caps.push_back(std::move(cap));
      }

      if (session)
        VTDecompressionSessionWaitForAsynchronousFrames(session);

      for (size_t k = 0; k < caps.size(); ++k) {
        auto &cap = caps[k];
        if (err == 0) {
          if (cap->status != noErr || !cap->pixelBuffer) {
            err = cap->status != noErr ? static_cast<int>(cap->status) : -25;
          } else {
            CVPixelBufferLockBaseAddress(cap->pixelBuffer, kCVPixelBufferLock_ReadOnly);
            const auto *yBase = static_cast<const uint16_t *>(CVPixelBufferGetBaseAddressOfPlane(cap->pixelBuffer, 0));
            const size_t yStride = CVPixelBufferGetBytesPerRowOfPlane(cap->pixelBuffer, 0) / sizeof(uint16_t);
            const size_t pbH = CVPixelBufferGetHeightOfPlane(cap->pixelBuffer, 0);
            const size_t pbW = CVPixelBufferGetWidthOfPlane(cap->pixelBuffer, 0);
            if (pbH < height || pbW < width) {
              err = -26;
            } else {
              uint16_t *dst = outY10 + static_cast<size_t>(f + k) * frameElems;
              for (uint32_t r = 0; r < height; ++r) {
                const uint16_t *srcRow = yBase + static_cast<size_t>(r) * yStride;
                uint16_t *dstRow = dst + static_cast<size_t>(r) * width;
                for (uint32_t x = 0; x < width; ++x)
                  dstRow[x] = static_cast<uint16_t>(srcRow[x] >> 6);
              }
            }
            CVPixelBufferUnlockBaseAddress(cap->pixelBuffer, kCVPixelBufferLock_ReadOnly);
          }
        }
        if (cap->pixelBuffer) {
          CVPixelBufferRelease(cap->pixelBuffer);
          cap->pixelBuffer = nullptr;
        }
      }
      f = batchEnd;
    }
  }

  resetDec();
  return err;
}

} // namespace

extern "C" {

int slot_vt_encode_y10(const uint16_t *y_frames, uint32_t num_frames, uint32_t width, uint32_t height, float quality,
                       const uint8_t *keyframe_flags, uint8_t **out_buf, size_t *out_len) {
  if (!y_frames || !out_buf || !out_len || num_frames == 0 || width == 0 || height == 0)
    return -1;
  *out_buf = nullptr;
  *out_len = 0;

  std::vector<GopRange> gops;
  uint32_t curStart = 0;
  for (uint32_t f = 1; f < num_frames; ++f) {
    const bool split = keyframe_flags ? (keyframe_flags[f] != 0) : ((f - curStart) >= 16);
    if (split) {
      gops.push_back({curStart, f});
      curStart = f;
    }
  }
  gops.push_back({curStart, num_frames});

  std::vector<std::vector<uint8_t>> gopOutputs(gops.size());
  const size_t nThreads = std::min<size_t>(2, gops.size());
  std::atomic<int> firstErr{0};

  if (nThreads <= 1) {
    firstErr.store(encodeGopRange(y_frames, width, height, quality, gops, 0, gops.size(), gopOutputs));
  } else {
    std::vector<std::thread> workers;
    workers.reserve(nThreads);
    for (size_t t = 0; t < nThreads; ++t) {
      const size_t b = gops.size() * t / nThreads;
      const size_t e = gops.size() * (t + 1) / nThreads;
      workers.emplace_back([&, b, e]() {
        const int rc = encodeGopRange(y_frames, width, height, quality, gops, b, e, gopOutputs);
        if (rc != 0) {
          int expected = 0;
          firstErr.compare_exchange_strong(expected, rc);
        }
      });
    }
    for (auto &w : workers)
      w.join();
  }

  if (firstErr.load() != 0)
    return firstErr.load();

  size_t totalBytes = 0;
  for (const auto &g : gopOutputs)
    totalBytes += g.size();
  auto *buf = static_cast<uint8_t *>(std::malloc(totalBytes));
  if (!buf)
    return -2;
  size_t off = 0;
  for (const auto &g : gopOutputs) {
    std::memcpy(buf + off, g.data(), g.size());
    off += g.size();
  }
  *out_buf = buf;
  *out_len = totalBytes;
  return 0;
}

int slot_vt_decode_y10(const uint8_t *annexb, size_t annexb_len, uint32_t expected_frames, uint32_t width,
                       uint32_t height, uint16_t *out_y10, uint32_t *out_frames) {
  if (!annexb || annexb_len == 0 || !out_y10 || !out_frames || expected_frames == 0 || width == 0 || height == 0)
    return -1;
  *out_frames = 0;

  const std::vector<AccessUnit> frames = parseAnnexBStream(annexb, annexb_len);
  if (frames.size() != expected_frames)
    return -3;

  std::vector<GopRange> gops;
  uint32_t curStart = 0;
  for (uint32_t f = 1; f < frames.size(); ++f) {
    if (frames[f].isKeyFrame) {
      gops.push_back({curStart, f});
      curStart = f;
    }
  }
  gops.push_back({curStart, static_cast<uint32_t>(frames.size())});

  const size_t nThreads = std::min<size_t>(4, gops.size());
  std::atomic<int> firstErr{0};

  if (nThreads <= 1) {
    firstErr.store(decodeGopRange(frames, gops, 0, gops.size(), width, height, out_y10));
  } else {
    std::vector<std::thread> workers;
    workers.reserve(nThreads);
    for (size_t t = 0; t < nThreads; ++t) {
      const size_t b = gops.size() * t / nThreads;
      const size_t e = gops.size() * (t + 1) / nThreads;
      workers.emplace_back([&, b, e]() {
        const int rc = decodeGopRange(frames, gops, b, e, width, height, out_y10);
        if (rc != 0) {
          int expected = 0;
          firstErr.compare_exchange_strong(expected, rc);
        }
      });
    }
    for (auto &w : workers)
      w.join();
  }

  if (firstErr.load() != 0)
    return firstErr.load();
  *out_frames = static_cast<uint32_t>(frames.size());
  return 0;
}

void slot_vt_free(void *ptr) { std::free(ptr); }

} // extern "C"
