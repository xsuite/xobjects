# SPDX-License-Identifier: Apache-2.0
"""Private, lazily compiled Metal bridge for ContextMetal."""

import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import subprocess
import tempfile
import urllib.request
import weakref

import numpy as np

VF64_REVISION = "854e76a6a9cd5aefcfdfd3c5913582fe5492ea32"
_ROOT = "Sources/VF64Metal/Shaders/IEEE/"
# VF64-metal is BSD-3-Clause. CertifiedDivision also carries the Berkeley
# SoftFloat notice. No third-party shader code is bundled in this package.
_DIGESTS = {
    "LICENSE": "a2bee73b445fe21a33eb529cf11f49b28fac1fcf83cb6186ca6ebaf9735fb8a1",
    _ROOT
    + "CertifiedDivision.metal": "e2b9cf26781f3244bcd83ee7bf123d8ec26ee42c4a954f48265678d630aa3a90",
    _ROOT
    + "Arithmetic.metal": "2bca1be3bb08dd2d91ce6408aa7aaa9b4c599075cce0edb0e2874da7299e5de2",
}


@lru_cache(maxsize=2)
def _load_vf64(path, fetch):
    if path is None and not fetch:
        raise ValueError(
            f"Supply vf64_path at VF64-metal {VF64_REVISION} or opt in "
            "to fetching the pinned sources with fetch_vf64=True."
        )
    sources = {}
    for filename, digest in _DIGESTS.items():
        if path is None:
            url = f"https://raw.githubusercontent.com/Lulzx/VF64-metal/{VF64_REVISION}/{filename}"
            with urllib.request.urlopen(url, timeout=30) as f:
                data = f.read()
        else:
            data = (Path(path) / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(
                f"Unexpected bytes in {filename} at VF64-metal {VF64_REVISION}"
            )
        sources[Path(filename).name] = data.decode()
    return sources["Arithmetic.metal"].replace(
        '#include "CertifiedDivision.metal"',
        sources["CertifiedDivision.metal"],
    )


# A program owns its pipeline, queue, and reusable shared buffers. It has at
# most one command in flight. Python keeps the host arrays separate so the
# CPU can safely update the suffix while Metal processes the prefix.
_BRIDGE = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

@interface XOProgram : NSObject {
@public
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> buffers[30];
    id<MTLCommandBuffer> pending;
}
@end
@implementation XOProgram
@end

void *xo_new(const char *source, char *error, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        XOProgram *p = [XOProgram new];
        p->queue = [device newCommandQueue];
        if (!p->queue) {
            snprintf(error, capacity, "No Metal device or queue");
            return NULL;
        }
        NSError *err = nil;
        NSString *code = [NSString stringWithUTF8String:source];
        id<MTLLibrary> lib = [device newLibraryWithSource:code options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"xo_map"];
        if (fn) p->pipeline = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p->pipeline) {
            snprintf(error, capacity, "%s", err ? err.description.UTF8String : "Missing xo_map");
            return NULL;
        }
        return (__bridge_retained void *)p;
    }
}

void xo_free(void *handle) {
    @autoreleasepool {
        XOProgram *p = (__bridge_transfer XOProgram *)handle;
        [p->pending waitUntilCompleted];
    }
}

void *xo_buffer(void *handle, unsigned index, size_t size) {
    @autoreleasepool {
        XOProgram *p = (__bridge XOProgram *)handle;
        if (index >= 30 || p->pending || !size) return NULL;
        if (p->buffers[index].length < size) {
            id<MTLDevice> device = p->queue.device;
            p->buffers[index] = [device newBufferWithLength:size
                                         options:MTLResourceStorageModeShared];
        }
        return p->buffers[index].contents;
    }
}

int xo_submit(void *handle, unsigned n, unsigned count) {
    @autoreleasepool {
        XOProgram *p = (__bridge XOProgram *)handle;
        if (p->pending || !n || count > 30) return 1;
        id<MTLCommandBuffer> cb = [p->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 2;
        [enc setComputePipelineState:p->pipeline];
        for (unsigned j = 0; j < count; ++j)
            [enc setBuffer:p->buffers[j] offset:0 atIndex:j];
        NSUInteger width = MIN(128u, p->pipeline.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(n,1,1)
             threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        [enc endEncoding];
        p->pending = cb;
        [cb commit];
        return 0;
    }
}

int xo_finish(void *handle, char *error, size_t capacity) {
    @autoreleasepool {
        XOProgram *p = (__bridge XOProgram *)handle;
        id<MTLCommandBuffer> cb = p->pending;
        [cb waitUntilCompleted];
        p->pending = nil;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSError *err = cb.error;
            snprintf(error, capacity, "%s", err ? err.description.UTF8String : "Metal command failed");
            return 1;
        }
        return 0;
    }
}
"""


@lru_cache(maxsize=1)
def _bridge():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("Metal requires native arm64 Python on macOS.")
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "xobjects.m"
        binary = source.with_suffix(".dylib")
        source.write_text(_BRIDGE)
        subprocess.run(
            [
                "xcrun",
                "--sdk",
                "macosx",
                "clang",
                "-O2",
                "-fobjc-arc",
                "-dynamiclib",
                str(source),
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-o",
                str(binary),
            ],
            check=True,
        )
        lib = ct.CDLL(str(binary))
    pointer, string, size, uint = (
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.c_uint,
    )
    lib.xo_new.argtypes = [string, string, size]
    lib.xo_new.restype = pointer
    lib.xo_free.argtypes = [pointer]
    lib.xo_free.restype = None
    lib.xo_buffer.argtypes = [pointer, uint, size]
    lib.xo_buffer.restype = pointer
    lib.xo_submit.argtypes = [pointer, uint, uint]
    lib.xo_finish.argtypes = [pointer, string, size]
    return lib


class Program:
    def __init__(self, source, vf64_path, fetch_vf64):
        self.lib = _bridge()
        code = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            + _load_vf64(vf64_path, fetch_vf64)
            + "\n"
            + source
        )
        self.error = ct.create_string_buffer(8192)
        self.handle = self.lib.xo_new(
            code.encode(), self.error, len(self.error)
        )
        if not self.handle:
            raise RuntimeError(self.error.value.decode(errors="replace"))
        weakref.finalize(self, self.lib.xo_free, self.handle)

    def submit(self, n, arrays):
        views = {}
        for index, (name, values) in enumerate(arrays.items()):
            ptr = self.lib.xo_buffer(self.handle, index, values.nbytes)
            if not ptr:
                raise MemoryError(f"Cannot allocate Metal buffer for {name}")
            raw = (ct.c_uint64 * len(values)).from_address(ptr)
            view = np.ctypeslib.as_array(raw).view(values.dtype)
            view[:] = values
            views[name] = view
        rc = self.lib.xo_submit(self.handle, n, len(arrays))
        if rc:
            raise RuntimeError(f"Metal submission failed ({rc})")
        return views

    def finish(self):
        if self.lib.xo_finish(self.handle, self.error, len(self.error)):
            raise RuntimeError(self.error.value.decode(errors="replace"))
