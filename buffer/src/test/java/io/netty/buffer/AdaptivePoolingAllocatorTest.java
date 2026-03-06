/*
 * Copyright 2024 The Netty Project
 *
 * The Netty Project licenses this file to you under the Apache License,
 * version 2.0 (the "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at:
 *
 *   https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 */
package io.netty.buffer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AdaptivePoolingAllocatorTest {
    @Test
    void sizeClassComputations() throws Exception {
        final int[] sizeClasses = AdaptivePoolingAllocator.getSizeClasses();
        for (int sizeClassIndex = 0; sizeClassIndex < sizeClasses.length; sizeClassIndex++) {
            final int previousSizeIncluded = sizeClassIndex == 0? 0 : sizeClasses[sizeClassIndex - 1] + 1;
            assertSizeClassOf(sizeClassIndex, previousSizeIncluded, sizeClasses[sizeClassIndex]);
        }
        // beyond the last size class, we return the size class array's length
        assertSizeClassOf(sizeClasses.length, sizeClasses[sizeClasses.length - 1] + 1,
                          sizeClasses[sizeClasses.length - 1] + 1);
    }

    private static void assertSizeClassOf(int expectedSizeClass, int previousSizeIncluded, int maxSizeIncluded) {
        for (int size = previousSizeIncluded; size <= maxSizeIncluded; size++) {
            int sizeToTest = size;
            assertEquals(expectedSizeClass, AdaptivePoolingAllocator.sizeClassIndexOf(size),
                         () -> "size = " + sizeToTest);
        }
    }

    /**
     * Heap-backed chunks so assertions (not OOM) signal leaks, and so the test can bypass
     * {@code AdaptiveByteBufAllocator} to reach the package-private {@code free()} seam.
     * Uses a bare {@code UnpooledByteBufAllocator} as the delegate buffer's parent — the
     * delegate's {@code alloc()} is only used by {@code AdaptiveByteBuf} when the application
     * calls {@code capacity(newCap)} on a handed-out buffer, which these tests never do.
     */
    private static final AdaptivePoolingAllocator.ChunkAllocator HEAP_CHUNK_ALLOCATOR =
            new AdaptivePoolingAllocator.ChunkAllocator() {
                @Override
                public AbstractByteBuf allocate(int initialCapacity, int maxCapacity) {
                    return new UnpooledHeapByteBuf(
                            UnpooledByteBufAllocator.DEFAULT, initialCapacity, maxCapacity);
                }
            };

    /**
     * Covers {@code ConcurrentSkipListChunkCache.pollAnyChunk()} — new method added by the
     * {@code ChunkCache} contract refactor, only reachable via {@code finalize()} →
     * {@code free()} → {@code largeBufferMagazineGroup.free()} → {@code freeChunkReuseQueue()}.
     * Without the package-private {@code free()} seam this would depend on GC timing.
     * <p>
     * {@code BuddyChunk} is ref-counted (unlike {@code SizeClassedChunk}'s state machine): the
     * cache holds an implicit +1, each buffer {@code retain()}s on alloc. If {@code pollAnyChunk()}
     * misses a cached chunk, that +1 is never released — after every buffer release the chunk
     * sits at refCnt=1 forever. The skip-list keys on {@code remainingCapacity()}; exhausted
     * chunks key at 0, and {@code pollCeilingEntry(0)} must find key=0 (ceiling is ≥, not >).
     */
    @Test
    @Timeout(value = 30, unit = TimeUnit.SECONDS)
    void largeBufferChunksMustDrainFromSkipListCacheOnFree() {
        final AdaptivePoolingAllocator alloc =
                new AdaptivePoolingAllocator(HEAP_CHUNK_ALLOCATOR, false);

        // 32KiB routes past the last size class (16896B) into largeBufferMagazineGroup.
        // Matches MIN_BUDDY_SIZE exactly so each alloc claims one leaf buddy — predictable
        // chunk exhaustion. For a 256KiB chunk that's 8 allocs; we over-allocate to guarantee
        // at least two chunks hit releaseFromMagazine() → skip-list while freed == false.
        final int bufSize = 32 * 1024;
        final int bufCount = 24;
        final ByteBuf[] held = new ByteBuf[bufCount];

        for (int i = 0; i < bufCount; i++) {
            held[i] = alloc.allocate(bufSize, bufSize);
        }

        assertTrue(alloc.usedMemory() > 0, "no chunks allocated — test precondition broken");

        // free() → largeBufferMagazineGroup.free():
        //   freed = true
        //   magazines[0].free() → current.releaseFromMagazine() → freed branch → markToDeallocate() → release()
        //   freeChunkReuseQueue() → while (pollAnyChunk() != null) markToDeallocate() → release()
        // Each release drops the cache's implicit +1. Chunks now live only via buffer retains.
        alloc.free();

        for (ByteBuf b : held) {
            b.release();
        }

        long residual = alloc.usedMemory();
        assertEquals(0, residual,
                "BuddyChunks stranded in ConcurrentSkipListChunkCache after free(): " +
                (residual >> 10) + " KiB pinned. pollAnyChunk() must find chunks keyed at " +
                "remainingCapacity() == 0; pollCeilingEntry(0) ceiling semantics are ≥ not >.");
    }

    /**
     * Covers {@code MagazineGroup.evictIfOverLimit()}: when total live chunk memory crosses
     * the configured limit, the next {@code newChunkAllocation()} evicts one cached chunk
     * via {@code pollAnyChunk()} → {@code markToDeallocate()}. Observable: after releasing
     * all buffers, residual memory is bounded by the limit (plus a couple of chunks of slack
     * for {@code current} / {@code nextInLine}), not by the queue's native capacity.
     * <p>
     * Single thread, shared magazines, deterministic. The guardrail check is on the cold
     * path right before {@code newChunkAllocation()} — gated on {@code memoryLimit > 0} so
     * disabled instances pay one predictable branch.
     */
    @Test
    @Timeout(value = 30, unit = TimeUnit.SECONDS)
    void guardrailMustEvictCachedChunksWhenOverMemoryLimit() {
        final int segmentSize = 4096;
        final int segmentsPerChunk = 32;
        final int chunkSize = segmentSize * segmentsPerChunk;   // MIN_CHUNK_SIZE = 128KiB

        // Limit at 3 chunks. Any allocation past ~4 chunks triggers eviction.
        // Deliberately far below the MpmcArrayQueue's native capacity so the guardrail's
        // effect is distinguishable from the queue's own bound.
        final long limit = 3L * chunkSize;
        final AdaptivePoolingAllocator alloc =
                new AdaptivePoolingAllocator(HEAP_CHUNK_ALLOCATOR, false, limit);

        // Allocate 12 chunks worth, hold all. Once usedMemory crosses limit, each subsequent
        // newChunkAllocation evicts one cached chunk. Net cache growth after limit: ~0.
        // Evicted chunks are marked but not freed (buffers held) — usedMemory climbs to
        // 12 × 128KiB regardless. The guardrail doesn't cap application-held memory.
        final int chunkCount = 12;
        final ByteBuf[] held = new ByteBuf[chunkCount * segmentsPerChunk];

        for (int i = 0; i < held.length; i++) {
            held[i] = alloc.allocate(segmentSize, segmentSize);
        }

        for (ByteBuf b : held) {
            b.release();
        }

        // With guardrail: cache holds ≈ (chunks present at limit-crossing), evicted chunks
        // deallocated on release. Residual ≈ 3-4 chunks.
        // Without guardrail: cache would hold min(12, queueCapacity) = 12 chunks. Every one
        // stays at state=AVAILABLE → release() never arms dealloc → residual = 12 × 128KiB.
        final long residual = alloc.usedMemory();
        final long bound = limit + 2L * chunkSize;   // + current + nextInLine slack
        final long noGuardrailResidual = (long) chunkCount * chunkSize;

        assertTrue(residual <= bound,
                "guardrail failed to evict: residual " + (residual >> 10) + " KiB " +
                "exceeds limit+slack " + (bound >> 10) + " KiB. Without the guardrail this " +
                "workload leaves " + (noGuardrailResidual >> 10) + " KiB cached; " +
                "evictIfOverLimit() should trim that to ≈ " + (limit >> 10) + " KiB.");
    }

    /**
     * Negative companion: with the guardrail disabled (limit {@code <= 0}), the allocator
     * behaves exactly as before — cache fills to its native bound, no early eviction.
     * Proves {@code isOverLimit()} short-circuits on {@code memoryLimit <= 0} and the
     * {@code evictIfOverLimit()} call is observably a no-op on the default path.
     */
    @Test
    @Timeout(value = 30, unit = TimeUnit.SECONDS)
    void guardrailDisabledMustNotEvict() {
        final int segmentSize = 4096;
        final int segmentsPerChunk = 32;
        final int chunkSize = segmentSize * segmentsPerChunk;

        // Same workload as the enabled test; only the constructor arg differs.
        final AdaptivePoolingAllocator alloc =
                new AdaptivePoolingAllocator(HEAP_CHUNK_ALLOCATOR, false, -1);

        final int chunkCount = 12;
        final ByteBuf[] held = new ByteBuf[chunkCount * segmentsPerChunk];

        for (int i = 0; i < held.length; i++) {
            held[i] = alloc.allocate(segmentSize, segmentSize);
        }

        for (ByteBuf b : held) {
            b.release();
        }

        // All 12 chunks stay cached (12 < rounded queue capacity on any realistic host).
        // This is correct pooling behaviour — the guardrail exists for operators who want
        // a tighter cap than the queue provides, not as a mandatory trim.
        final long residual = alloc.usedMemory();
        final long expected = (long) chunkCount * chunkSize;

        assertEquals(expected, residual,
                "disabled guardrail should not evict: expected " + (expected >> 10) +
                " KiB cached, got " + (residual >> 10) + " KiB. isOverLimit() must " +
                "short-circuit on memoryLimit <= 0 without calling LongAdder.sum().");
    }
}
