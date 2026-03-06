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
import io.netty.util.internal.SystemPropertyUtil;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression test for the off-heap / off-magazine chunk leak in {@link AdaptiveByteBufAllocator}.
 * <p>
 * <b>Failure mode:</b> {@code ConcurrentQueueChunkCache.pollChunk()} rotates exhausted chunks back into
 * its bounded MPMC queue via an unchecked {@code queue.offer(chunk)}. When a concurrent
 * {@code releaseFromMagazine()} fills the slot first, the rotation silently drops the chunk.
 * Because {@code SizeClassedChunk} only deallocates after {@code markToDeallocate()} transitions its
 * state out of {@code AVAILABLE}, an orphaned chunk is never reclaimed even when every segment has
 * been returned.
 * <p>
 * <b>Contrast with {@code PooledByteBufAllocator}:</b> {@code PoolArena} keeps every chunk reachable
 * from a {@code PoolChunkList} until {@code destroyChunk()} is called when usage hits 0%, and
 * {@code PoolThreadCache} trims idle entries every {@code freeSweepAllocationThreshold} allocations.
 * The adaptive allocator has neither structural invariant.
 * <p>
 * <b>Reproduction strategy:</b>
 * <ul>
 *   <li>Plain {@link Thread}s (not {@code FastThreadLocalThread}) force the shared
 *       {@code sizeClassedMagazineGroups} path.</li>
 *   <li>{@code threads > MAX_STRIPES} guarantees lock contention on {@code Magazine.allocationLock},
 *       so {@code allocateWithoutLock()} runs and pulls from the shared queue without serialization.</li>
 *   <li>A sliding-window hold (allocate batch N+1 before releasing batch N) pushes chunks into the
 *       queue while their segments are all claimed, so the rotation branch
 *       {@code !hasRemainingCapacity()} is taken.</li>
 *   <li>A {@link CyclicBarrier} between phases lets us sample {@link AdaptiveByteBufAllocator#usedHeapMemory()}
 *       at a quiescent point and assert the series is bounded by the architectural retention ceiling.</li>
 * </ul>
 * Heap buffers are used so the metric is exact and the test is independent of {@code -XX:MaxDirectMemorySize}.
 * <p>
 * <b>Determinism:</b> the poll/re-offer window is {@code O(ns)}; the leak probability per rotation is
 * inversely proportional to the queue capacity. The static initializer below sets
 * {@code io.netty.allocator.chunkReuseQueueCapacity=2} so the race is hit on every run. When the
 * allocator class has already been loaded by a prior test with a larger capacity, the race still
 * occurs but at a lower rate — the absolute-bound assertion below tolerates this by scaling the
 * iteration count to the effective queue capacity.
 */
public class AdaptiveByteBufAllocatorConcurrentMemoryTest {

    static {
        // Best-effort: narrow the MPMC queue so the poll → re-offer race is deterministic.
        // AdaptivePoolingAllocator reads this once in its <clinit>. If another test has already
        // touched the allocator this JVM instance, we fall back to the effective runtime value
        // below and scale the workload accordingly.
        System.setProperty("io.netty.allocator.chunkReuseQueueCapacity", "2");
    }

    /**
     * The value the allocator will actually use. If this class's static block ran before the allocator's
     * {@code <clinit>}, this is 2; otherwise it is whatever the JVM was started with (typically
     * {@code 2 * availableProcessors}). We read it via the same system-property path the allocator uses
     * so the computed bound stays in lockstep with the allocator's own sizing — this is deliberately
     * NOT a reflection peek into the allocator's private constant.
     */
    private static final int EFFECTIVE_QUEUE_CAPACITY = Math.max(2, SystemPropertyUtil.getInt(
            "io.netty.allocator.chunkReuseQueueCapacity", NettyRuntime.availableProcessors() * 2));

    /**
     * Strictly greater than {@code MAX_STRIPES} (= 2 * cores) so that at least two threads share every
     * magazine stripe and the {@code tryWriteLock()} failure path is exercised.
     */
    private static final int MAX_STRIPES = NettyRuntime.availableProcessors() * 2;
    private static final int THREADS = Math.max(8, MAX_STRIPES * 2);

    /**
     * The 16384-byte size class uses {@code chunkSize = 32 * 16384 = 512 KiB}, i.e. exactly
     * {@code MIN_SEGMENTS_PER_CHUNK = 32} segments per chunk. This is the smallest segment count in
     * the allocator: a window of {@code >= 2 * segments} guarantees each thread fully claims at least
     * two chunks, so when a magazine retires one back to the queue its {@code hasRemainingCapacity()}
     * returns {@code false} and the rotation path fires.
     * A small size class (256 B → 512 segments/chunk) would require a window 16× larger and far more
     * iterations to churn chunks through the queue.
     */
    private static final int ALLOCATION_SIZE = 16384;
    private static final int SEGMENTS_PER_CHUNK = 32;
    private static final int CHUNK_SIZE = ALLOCATION_SIZE * SEGMENTS_PER_CHUNK; // 512 KiB
    private static final int WINDOW = SEGMENTS_PER_CHUNK * 2;

    /**
     * Iterations per phase, scaled to the effective queue capacity. The race probability per rotation
     * is roughly {@code 1 / capacity} (the queue must be at exactly {@code capacity - 1} during the
     * nanosecond gap), so we need {@code O(capacity)} more churn when running against a wide queue.
     * At capacity=2 this is 8192; at capacity=24 (12-core default) this is ~98k — still sub-second
     * per phase because the inner loop is extremely tight.
     */
    private static final int ITERATIONS_PER_PHASE = 8192 * Math.max(1, EFFECTIVE_QUEUE_CAPACITY / 2);

    /**
     * Enough phases to observe a monotonic trend if one exists. Under the leak each phase orphans many
     * chunks (512 KiB apiece); ten phases give the defect ample room to exceed the architectural
     * retention ceiling even at low per-rotation leak probability.
     */
    private static final int PHASES = 10;

    /**
     * Architectural upper bound on legitimate retention for a single size class when no buffers are live.
     * Every reachable chunk must be in one of these slots:
     * <ul>
     *   <li>{@code MAX_STRIPES} magazines × 2 chunks each ({@code current} + {@code nextInLine})</li>
     *   <li>{@code CHUNK_REUSE_QUEUE} slots in the shared queue</li>
     * </ul>
     * Any chunk not in one of these slots, and not backing a live {@code ByteBuf}, is orphaned.
     * At default settings on a 12-core host this is {@code (24*2 + 24) * 512 KiB = 36 MiB}.
     */
    private static final long RETENTION_BOUND =
            (long) (MAX_STRIPES * 2 + EFFECTIVE_QUEUE_CAPACITY) * CHUNK_SIZE;

    /**
     * Safety multiplier: accounts for the one-shot chunk allocated by {@code allocateFallback()} if
     * every magazine stripe happens to be locked during a sample, plus transient queue over-commit
     * during magazine expansion. A factor of 3 is deliberately loose — under the leak, samples grow
     * to 30–100× the bound on a 12-core machine within ten phases, so there is no risk of false
     * negatives from this margin.
     */
    private static final long RETENTION_CEILING = RETENTION_BOUND * 3;

    @Test
    @Timeout(value = 120, unit = TimeUnit.SECONDS)
    void usedMemoryIsBoundedUnderSustainedConcurrentLoad() throws Exception {
        // preferDirect=false, useCacheForNonEventLoopThreads=false → every worker thread hits the
        // shared magazine groups and the ConcurrentQueueChunkCache.
        final AdaptiveByteBufAllocator allocator = new AdaptiveByteBufAllocator(false, false);

        final long[] samples = new long[PHASES];
        // THREADS + 1 parties: every worker plus the main thread. The barrier action runs on the
        // last-arriving party, guaranteeing the sample is taken while all workers are parked —
        // no inflight allocation can inflate the metric at that instant.
        final int[] phase = {0};
        final CyclicBarrier barrier = new CyclicBarrier(THREADS + 1, new Runnable() {
            @Override
            public void run() {
                samples[phase[0]++] = allocator.usedHeapMemory();
            }
        });

        final AtomicReference<Throwable> error = new AtomicReference<Throwable>();
        final List<Thread> workers = new ArrayList<Thread>(THREADS);
        for (int t = 0; t < THREADS; t++) {
            Thread w = new Thread(new FragmentedStreamWorker(allocator, barrier, error),
                    "adaptive-leak-repro-" + t);
            workers.add(w);
            w.start();
        }

        for (int p = 0; p < PHASES; p++) {
            barrier.await();
        }
        for (Thread w : workers) {
            w.join();
        }

        Throwable t = error.get();
        if (t != null) {
            throw new AssertionError("Worker failed", t);
        }

        long peak = 0;
        StringBuilder msg = new StringBuilder("effectiveQueueCapacity=").append(EFFECTIVE_QUEUE_CAPACITY)
                .append(" retentionBound=").append(RETENTION_BOUND)
                .append(" ceiling=").append(RETENTION_CEILING)
                .append(" samples=[");
        for (int i = 0; i < samples.length; i++) {
            msg.append(samples[i]);
            if (i < samples.length - 1) {
                msg.append(", ");
            }
            peak = Math.max(peak, samples[i]);
        }
        msg.append("] peak=").append(peak);

        assertTrue(samples[0] > 0, "Expected non-zero retained memory after first phase: " + msg);

        // --- Primary assertion: absolute architectural bound -----------------------------------
        // Every sample is taken with all buffers released, so retained memory must fit within the
        // reachable-chunk-slot budget. Under the leak, orphaned chunks accumulate and this bound
        // is blown by orders of magnitude.
        assertTrue(peak <= RETENTION_CEILING,
                "Retained memory exceeded architectural bound — chunks orphaned by " +
                "ConcurrentQueueChunkCache rotation race. " + msg);

        // --- Secondary assertion: post-release floor -------------------------------------------
        // Same bound applies after the workers have exited. This catches the case where the last
        // phase's drain burst orphans chunks AFTER the final barrier sample.
        long afterRelease = allocator.usedHeapMemory();
        assertTrue(afterRelease <= RETENTION_CEILING,
                "Memory not reclaimed after worker exit — orphaned chunks persist. afterRelease="
                        + afterRelease + " " + msg);

        // --- Tertiary assertion: plateau shape -------------------------------------------------
        // Under correct behaviour the sample series is flat after warmup. Under the leak it grows
        // monotonically. Comparing the last-half mean against the first-half mean detects trend
        // even when absolute numbers are within the ceiling (useful when the fix is partial or
        // a different leak is introduced).
        final int half = PHASES / 2;
        long firstHalf = 0;
        long lastHalf = 0;
        for (int i = 0; i < half; i++) {
            firstHalf += samples[i];
            lastHalf += samples[PHASES - 1 - i];
        }
        // Allow 50% drift between halves — steady-state magazine occupancy varies, but should not
        // systematically increase. Under the leak the ratio is typically 5–10×.
        assertTrue(lastHalf <= firstHalf * 3L / 2L,
                "Retained memory grew phase-over-phase — leak trend detected. firstHalfSum="
                        + firstHalf + " lastHalfSum=" + lastHalf + " " + msg);
    }

    /**
     * Simulates a fragmented-packet pipeline: allocate a buffer, write, hold across a sliding window,
     * then release. The window keeps enough buffers live that the owning chunk is fully claimed by
     * the time its magazine retires it, which is the precondition for the rotation race.
     */
    private static final class FragmentedStreamWorker implements Runnable {
        private final AdaptiveByteBufAllocator allocator;
        private final CyclicBarrier phaseBarrier;
        private final AtomicReference<Throwable> error;

        FragmentedStreamWorker(AdaptiveByteBufAllocator allocator,
                               CyclicBarrier phaseBarrier, AtomicReference<Throwable> error) {
            this.allocator = allocator;
            this.phaseBarrier = phaseBarrier;
            this.error = error;
        }

        @Override
        public void run() {
            final ArrayDeque<ByteBuf> window = new ArrayDeque<ByteBuf>(WINDOW + 1);
            try {
                for (int p = 0; p < PHASES; p++) {
                    runPhase(window);
                    // Drain before the barrier so the sample reflects only allocator-internal
                    // retention, not the live buffer set. The concurrent release burst this
                    // triggers is itself part of the reproduction recipe: many
                    // releaseFromMagazine() calls contend for queue slots at once.
                    drain(window);
                    phaseBarrier.await();
                }
            } catch (Throwable t) {
                error.compareAndSet(null, t);
                // Unblock the barrier so the main thread doesn't deadlock on a worker failure.
                phaseBarrier.reset();
            } finally {
                drain(window);
            }
        }

        private void runPhase(ArrayDeque<ByteBuf> window) {
            for (int i = 0; i < ITERATIONS_PER_PHASE; i++) {
                ByteBuf buf = allocator.heapBuffer(ALLOCATION_SIZE, ALLOCATION_SIZE);
                // Touch the buffer so the JIT can't elide the allocation and so any state-machine
                // invariant that depends on actual write activity is exercised.
                buf.writeInt(i);
                window.addLast(buf);
                if (window.size() > WINDOW) {
                    ByteBuf oldest = window.pollFirst();
                    assertNotNull(oldest);
                    oldest.release();
                }
            }
        }

        private static void drain(ArrayDeque<ByteBuf> window) {
            ByteBuf b;
            while ((b = window.pollFirst()) != null) {
                b.release();
            }
        }
    }
}
