/*
 * Copyright 2026 The Netty Project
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

import io.netty.util.NettyRuntime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Reproduces the off-heap chunk leak reported against {@link AdaptiveByteBufAllocator} under
 * high-concurrency fragmented load.
 * <p>
 * Root cause: {@code ConcurrentQueueChunkCache.pollChunk()} rotates exhausted chunks through a
 * bounded {@code MpmcArrayQueue} via {@code queue.offer()} without checking the return value.
 * When concurrent {@code releaseFromMagazine()} calls fill the queue during the poll-to-offer
 * window, the offer silently fails and the chunk reference is dropped with
 * {@code state == AVAILABLE}. Subsequent {@code releaseSegment()} calls on that chunk see
 * {@code AVAILABLE} and therefore never arm the deallocation path — the underlying 128KiB
 * delegate buffer is never released.
 * <p>
 * This test drives the allocator hard enough to hit that race reliably. It uses heap buffers
 * (not direct) so a failing assertion — rather than a JVM {@code OutOfMemoryError} — signals
 * the leak, and the run stays deterministic across CI hardware.
 */
public class AdaptiveByteBufAllocatorChunkLeakTest {

    /**
     * 4096 bytes hits the size class where {@code chunkSize == MIN_CHUNK_SIZE} (128KiB) and
     * {@code segmentsPerChunk == 32}. Thirty-two segments is small enough that a worker can
     * exhaust a chunk in a few microseconds, which is what forces exhausted chunks into the
     * shared queue where the lossy rotation happens.
     */
    private static final int SEGMENT_SIZE = 4096;
    private static final int SEGMENTS_PER_CHUNK = 32;

    /**
     * We deliberately over-subscribe relative to {@code MAX_STRIPES} (2 * nCPU) so that threads
     * contend on the shared magazine array rather than all getting a private stripe. Plain
     * {@link Thread} (not {@code FastThreadLocalThread}) ensures the thread-local magazine path
     * is bypassed and every allocation goes through the shared {@code ConcurrentQueueChunkCache}.
     */
    private static final int WORKERS = NettyRuntime.availableProcessors() * 8;

    /**
     * Each worker keeps this many buffers in flight. With 32 segments per chunk this keeps
     * several chunks per worker fully exhausted at any given moment, so the queue is constantly
     * churning exhausted chunks — exactly the condition that widens the poll/offer race window.
     */
    private static final int IN_FLIGHT_PER_WORKER = SEGMENTS_PER_CHUNK * 3;

    @Test
    @Timeout(value = 60, unit = TimeUnit.SECONDS)
    public void chunkMemoryMustPlateauUnderSustainedFragmentedLoad() throws Exception {
        // useCacheForNonEventLoopThreads = false: plain Threads must not get private magazines.
        // Heap-backed so we can observe the leak via metric rather than crashing the JVM.
        final AdaptiveByteBufAllocator alloc = new AdaptiveByteBufAllocator(false, false);
        final ByteBufAllocatorMetric metric = alloc.metric();

        final AtomicBoolean running = new AtomicBoolean(true);
        final AtomicReference<Throwable> failure = new AtomicReference<Throwable>();
        final CountDownLatch allStarted = new CountDownLatch(WORKERS);
        final CountDownLatch allStopped = new CountDownLatch(WORKERS);

        for (int w = 0; w < WORKERS; w++) {
            Thread t = new Thread(new Runnable() {
                @Override
                public void run() {
                    // Ring buffer of live allocations. On each iteration we release the oldest
                    // slot and replace it — this mimics a fragmented packet pipeline where
                    // buffers are released out-of-order relative to the allocating magazine's
                    // current chunk, forcing segments back onto the externalFreeList.
                    final ByteBuf[] ring = new ByteBuf[IN_FLIGHT_PER_WORKER];
                    int idx = 0;
                    allStarted.countDown();
                    try {
                        while (running.get()) {
                            ByteBuf old = ring[idx];
                            if (old != null) {
                                old.release();
                            }
                            ring[idx] = alloc.heapBuffer(SEGMENT_SIZE, SEGMENT_SIZE);
                            idx = idx + 1 == ring.length ? 0 : idx + 1;
                        }
                    } catch (Throwable t) {
                        failure.compareAndSet(null, t);
                    } finally {
                        for (ByteBuf b : ring) {
                            if (b != null) {
                                b.release();
                            }
                        }
                        allStopped.countDown();
                    }
                }
            }, "adaptive-leak-worker-" + w);
            t.setDaemon(true);
            t.start();
        }

        assertTrue(allStarted.await(10, TimeUnit.SECONDS), "workers failed to start");

        // Warm up: let the magazine array expand to MAX_STRIPES and let the chunk working
        // set reach steady state. Under correct behaviour, usedHeapMemory plateaus here.
        Thread.sleep(3000);
        final long afterWarmup = metric.usedHeapMemory();

        // Sustain load. If chunks are being dropped from the rotation, every drop pins
        // 128KiB permanently — usedHeapMemory climbs linearly with no upper bound.
        Thread.sleep(8000);
        final long afterSustained = metric.usedHeapMemory();

        running.set(false);
        assertTrue(allStopped.await(10, TimeUnit.SECONDS), "workers failed to stop");

        Throwable t = failure.get();
        if (t != null) {
            fail("worker threw", t);
        }

        // A correct allocator's working set is bounded by: (MAX_STRIPES magazines
        // + CHUNK_REUSE_QUEUE cached chunks + in-flight buffers). Once that set is
        // populated during warmup, further iterations only recycle existing chunks.
        // We allow 2x headroom for scheduling jitter and late magazine expansion.
        // A leaking allocator blows past this by hundreds of MB in the sustained window.
        long growth = afterSustained - afterWarmup;
        long tolerance = Math.max(afterWarmup, 16L * 1024 * 1024);
        assertTrue(growth <= tolerance,
                "chunk memory failed to plateau: grew " + (growth >> 20) + " MiB " +
                "(warmup=" + (afterWarmup >> 20) + " MiB, sustained=" + (afterSustained >> 20) + " MiB). " +
                "SizeClassedChunks are being dropped from ConcurrentQueueChunkCache with state=AVAILABLE " +
                "and can never reach deallocate().");
    }
}
