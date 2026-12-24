using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

namespace LinAlg;

internal static class MatrixScalarMultiplier
{
    // Parallelism and non-temporal store thresholds tuned via benchmarks:
    // - Below ~2 MB/array, single-threaded SIMD avoids thread-pool scheduling overhead.
    // - Above ~8 MB/array (16 MB+ combined read+write), aligned NT stores bypass RFO
    //   DRAM reads and avoid thrashing L3 cache.
    private const long ParallelThresholdBytes = 2L * 1024 * 1024;
    private const long NonTemporalThresholdBytes = 8L * 1024 * 1024;
    private const int MinParallelChunkBytes = 512 * 1024;
    private const int GenericParallelThresholdElements = 32_768;

    /// <summary>
    /// Multiplies every element of <paramref name="values"/> by <paramref name="scalar"/>
    /// and returns a new array containing the scaled values.
    /// </summary>
    /// <typeparam name="T">The numeric element type.</typeparam>
    /// <param name="values">The non-empty flat array of matrix elements.</param>
    /// <param name="scalar">The scalar multiplier.</param>
    /// <returns>A new array containing each element multiplied by <paramref name="scalar"/>.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T[] Multiply<T>(T[] values, T scalar) where T : INumberBase<T>
    {
        if (typeof(T) == typeof(float))
        {
            var result = MultiplyFloat(
                Unsafe.As<T[], float[]>(ref values),
                Unsafe.As<T, float>(ref scalar));
            return Unsafe.As<float[], T[]>(ref result);
        }

        if (typeof(T) == typeof(double))
        {
            var result = MultiplyDouble(
                Unsafe.As<T[], double[]>(ref values),
                Unsafe.As<T, double>(ref scalar));
            return Unsafe.As<double[], T[]>(ref result);
        }

        if (typeof(T) == typeof(int))
        {
            var result = MultiplyInt32(
                Unsafe.As<T[], int[]>(ref values),
                Unsafe.As<T, int>(ref scalar));
            return Unsafe.As<int[], T[]>(ref result);
        }

        if (typeof(T) == typeof(uint))
        {
            // Two's-complement wraparound multiplication is bit-identical for int and uint.
            var result = MultiplyInt32(
                Unsafe.As<T[], int[]>(ref values),
                Unsafe.As<T, int>(ref scalar));
            return Unsafe.As<int[], T[]>(ref result);
        }

        if (typeof(T) == typeof(long))
        {
            var result = MultiplyInt64(
                Unsafe.As<T[], long[]>(ref values),
                Unsafe.As<T, long>(ref scalar));
            return Unsafe.As<long[], T[]>(ref result);
        }

        if (typeof(T) == typeof(ulong))
        {
            // Two's-complement wraparound multiplication is bit-identical for long and ulong.
            var result = MultiplyInt64(
                Unsafe.As<T[], long[]>(ref values),
                Unsafe.As<T, long>(ref scalar));
            return Unsafe.As<long[], T[]>(ref result);
        }

        if (typeof(T) == typeof(short) || typeof(T) == typeof(ushort))
        {
            // Two's-complement wraparound multiplication is bit-identical for short and ushort.
            var result = MultiplyInt16(
                Unsafe.As<T[], short[]>(ref values),
                Unsafe.As<T, short>(ref scalar));
            return Unsafe.As<short[], T[]>(ref result);
        }

        if (typeof(T) == typeof(byte) || typeof(T) == typeof(sbyte))
        {
            // Two's-complement wraparound multiplication is bit-identical for byte and sbyte.
            var result = MultiplyByte(
                Unsafe.As<T[], byte[]>(ref values),
                Unsafe.As<T, byte>(ref scalar));
            return Unsafe.As<byte[], T[]>(ref result);
        }

        if (typeof(T) == typeof(nint) || typeof(T) == typeof(nuint))
        {
            if (IntPtr.Size is 8)
            {
                var result = MultiplyInt64(
                    Unsafe.As<T[], long[]>(ref values),
                    Unsafe.As<T, long>(ref scalar));
                return Unsafe.As<long[], T[]>(ref result);
            }
            else
            {
                var result = MultiplyInt32(
                    Unsafe.As<T[], int[]>(ref values),
                    Unsafe.As<T, int>(ref scalar));
                return Unsafe.As<int[], T[]>(ref result);
            }
        }

        return MultiplyGeneric(values, scalar);
    }

    // -------------------------------------------------------------------------
    // FLOAT
    // -------------------------------------------------------------------------

    private static float[] MultiplyFloat(float[] values, float scalar)
    {
        int length = values.Length;

        // Multiplying by +1.0f is an identity for finite values, ±0.0f, ±Inf, and quiet NaNs.
        if (scalar is 1.0f)
            return CopyUnmanagedArray(values);

        float[] result = GC.AllocateUninitializedArray<float>(length);

        if (scalar is -1.0f)
        {
            if (ShouldUseNonTemporal(length, sizeof(float)))
            {
                ParallelForChunks(length, sizeof(float), (start, count) =>
                    NegateFloatRangeNonTemporal(values, result, start, count));
            }
            else if (ShouldParallelize(length, sizeof(float)))
            {
                ParallelForChunks(length, sizeof(float), (start, count) =>
                    NegateFloatRange(values, result, start, count));
            }
            else
            {
                NegateFloatRange(values, result, 0, length);
            }

            return result;
        }

        if (ShouldUseNonTemporal(length, sizeof(float)))
        {
            ParallelForChunks(length, sizeof(float), (start, count) =>
                ScaleFloatRangeNonTemporal(values, result, scalar, start, count));
        }
        else if (ShouldParallelize(length, sizeof(float)))
        {
            ParallelForChunks(length, sizeof(float), (start, count) =>
                ScaleFloatRange(values, result, scalar, start, count));
        }
        else
        {
            ScaleFloatRange(values, result, scalar, 0, length);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleFloatRange(float[] values, float[] result, float scalar, int start, int count)
    {
        ref float src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref float dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 16;
            if (count >= width)
            {
                var sVec = Vector512.Create(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector512.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector512.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector512.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<float>.IsSupported)
        {
            int width = Vector<float>.Count;
            if (count >= width)
            {
                var sVec = new Vector<float>(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scalar;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ScaleFloatRangeNonTemporal(float[] values, float[] result, float scalar, int start, int count)
    {
        fixed (float* pSrc = &values[start])
        fixed (float* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(float);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] * scalar;
            }

            var sVec = Vector256.Create(scalar);
            for (; i <= count - 32; i += 32)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 8, Vector256.Load(pSrc + i + 8) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 16, Vector256.Load(pSrc + i + 16) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 24, Vector256.Load(pSrc + i + 24) * sVec);
            }

            for (; i <= count - 8; i += 8)
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) * sVec);

            for (; i < count; i++)
                pDst[i] = pSrc[i] * scalar;

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NegateFloatRange(float[] values, float[] result, int start, int count)
    {
        ref uint src = ref Unsafe.As<float, uint>(ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start));
        ref uint dst = ref Unsafe.As<float, uint>(ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start));
        const uint signMask = 0x8000_0000u;
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 16;
            if (count >= width)
            {
                var mask = Vector512.Create(signMask);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector512.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector512.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector512.LoadUnsafe(ref src, last) ^ mask).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<uint>.IsSupported)
        {
            int width = Vector<uint>.Count;
            if (count >= width)
            {
                var mask = new Vector<uint>(signMask);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) ^ mask).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) ^ signMask;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void NegateFloatRangeNonTemporal(float[] values, float[] result, int start, int count)
    {
        const uint signMask = 0x8000_0000u;
        fixed (float* pSrcF = &values[start])
        fixed (float* pDstF = &result[start])
        {
            uint* pSrc = (uint*)pSrcF;
            uint* pDst = (uint*)pDstF;
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(uint);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] ^ signMask;
            }

            var mask = Vector256.Create(signMask);
            for (; i <= count - 32; i += 32)
            {
                Avx.StoreAlignedNonTemporal((float*)(pDst + i), (Vector256.Load(pSrc + i) ^ mask).AsSingle());
                Avx.StoreAlignedNonTemporal((float*)(pDst + i + 8), (Vector256.Load(pSrc + i + 8) ^ mask).AsSingle());
                Avx.StoreAlignedNonTemporal((float*)(pDst + i + 16), (Vector256.Load(pSrc + i + 16) ^ mask).AsSingle());
                Avx.StoreAlignedNonTemporal((float*)(pDst + i + 24), (Vector256.Load(pSrc + i + 24) ^ mask).AsSingle());
            }

            for (; i <= count - 8; i += 8)
                Avx.StoreAlignedNonTemporal((float*)(pDst + i), (Vector256.Load(pSrc + i) ^ mask).AsSingle());

            for (; i < count; i++)
                pDst[i] = pSrc[i] ^ signMask;

            Sse.StoreFence();
        }
    }

    // -------------------------------------------------------------------------
    // DOUBLE
    // -------------------------------------------------------------------------

    private static double[] MultiplyDouble(double[] values, double scalar)
    {
        int length = values.Length;

        // Multiplying by +1.0 is an identity for finite values, ±0.0, ±Inf, and quiet NaNs.
        if (scalar is 1.0)
            return CopyUnmanagedArray(values);

        double[] result = GC.AllocateUninitializedArray<double>(length);

        if (scalar is -1.0)
        {
            if (ShouldUseNonTemporal(length, sizeof(double)))
            {
                ParallelForChunks(length, sizeof(double), (start, count) =>
                    NegateDoubleRangeNonTemporal(values, result, start, count));
            }
            else if (ShouldParallelize(length, sizeof(double)))
            {
                ParallelForChunks(length, sizeof(double), (start, count) =>
                    NegateDoubleRange(values, result, start, count));
            }
            else
            {
                NegateDoubleRange(values, result, 0, length);
            }

            return result;
        }

        if (ShouldUseNonTemporal(length, sizeof(double)))
        {
            ParallelForChunks(length, sizeof(double), (start, count) =>
                ScaleDoubleRangeNonTemporal(values, result, scalar, start, count));
        }
        else if (ShouldParallelize(length, sizeof(double)))
        {
            ParallelForChunks(length, sizeof(double), (start, count) =>
                ScaleDoubleRange(values, result, scalar, start, count));
        }
        else
        {
            ScaleDoubleRange(values, result, scalar, 0, length);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleDoubleRange(double[] values, double[] result, double scalar, int start, int count)
    {
        ref double src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref double dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 8;
            if (count >= width)
            {
                var sVec = Vector512.Create(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector512.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector512.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector512.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<double>.IsSupported)
        {
            int width = Vector<double>.Count;
            if (count >= width)
            {
                var sVec = new Vector<double>(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scalar;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ScaleDoubleRangeNonTemporal(double[] values, double[] result, double scalar, int start, int count)
    {
        fixed (double* pSrc = &values[start])
        fixed (double* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(double);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] * scalar;
            }

            var sVec = Vector256.Create(scalar);
            for (; i <= count - 16; i += 16)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 4, Vector256.Load(pSrc + i + 4) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 8, Vector256.Load(pSrc + i + 8) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 12, Vector256.Load(pSrc + i + 12) * sVec);
            }

            for (; i <= count - 4; i += 4)
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) * sVec);

            for (; i < count; i++)
                pDst[i] = pSrc[i] * scalar;

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NegateDoubleRange(double[] values, double[] result, int start, int count)
    {
        ref ulong src = ref Unsafe.As<double, ulong>(ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start));
        ref ulong dst = ref Unsafe.As<double, ulong>(ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start));
        const ulong signMask = 0x8000_0000_0000_0000ul;
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 8;
            if (count >= width)
            {
                var mask = Vector512.Create(signMask);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector512.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector512.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector512.LoadUnsafe(ref src, last) ^ mask).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<ulong>.IsSupported)
        {
            int width = Vector<ulong>.Count;
            if (count >= width)
            {
                var mask = new Vector<ulong>(signMask);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) ^ mask).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) ^ mask).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) ^ mask).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) ^ signMask;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void NegateDoubleRangeNonTemporal(double[] values, double[] result, int start, int count)
    {
        const ulong signMask = 0x8000_0000_0000_0000ul;
        fixed (double* pSrcD = &values[start])
        fixed (double* pDstD = &result[start])
        {
            ulong* pSrc = (ulong*)pSrcD;
            ulong* pDst = (ulong*)pDstD;
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(ulong);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] ^ signMask;
            }

            var mask = Vector256.Create(signMask);
            for (; i <= count - 16; i += 16)
            {
                Avx.StoreAlignedNonTemporal((double*)(pDst + i), (Vector256.Load(pSrc + i) ^ mask).AsDouble());
                Avx.StoreAlignedNonTemporal((double*)(pDst + i + 4), (Vector256.Load(pSrc + i + 4) ^ mask).AsDouble());
                Avx.StoreAlignedNonTemporal((double*)(pDst + i + 8), (Vector256.Load(pSrc + i + 8) ^ mask).AsDouble());
                Avx.StoreAlignedNonTemporal((double*)(pDst + i + 12), (Vector256.Load(pSrc + i + 12) ^ mask).AsDouble());
            }

            for (; i <= count - 4; i += 4)
                Avx.StoreAlignedNonTemporal((double*)(pDst + i), (Vector256.Load(pSrc + i) ^ mask).AsDouble());

            for (; i < count; i++)
                pDst[i] = pSrc[i] ^ signMask;

            Sse.StoreFence();
        }
    }

    // -------------------------------------------------------------------------
    // INT32 / UINT32
    // -------------------------------------------------------------------------

    private static int[] MultiplyInt32(int[] values, int scalar)
    {
        int length = values.Length;

        if (scalar is 0)
            return new int[length];

        if (scalar is 1)
            return CopyUnmanagedArray(values);

        int[] result = GC.AllocateUninitializedArray<int>(length);

        if (scalar is -1)
        {
            if (ShouldUseNonTemporal(length, sizeof(int)))
            {
                ParallelForChunks(length, sizeof(int), (start, count) =>
                    NegateInt32RangeNonTemporal(values, result, start, count));
            }
            else if (ShouldParallelize(length, sizeof(int)))
            {
                ParallelForChunks(length, sizeof(int), (start, count) =>
                    NegateInt32Range(values, result, start, count));
            }
            else
            {
                NegateInt32Range(values, result, 0, length);
            }

            return result;
        }

        uint uScalar = (uint)scalar;
        if (BitOperations.IsPow2(uScalar))
        {
            int shift = BitOperations.TrailingZeroCount(uScalar);
            if (ShouldUseNonTemporal(length, sizeof(int)))
            {
                ParallelForChunks(length, sizeof(int), (start, count) =>
                    ShiftLeftInt32RangeNonTemporal(values, result, shift, start, count));
            }
            else if (ShouldParallelize(length, sizeof(int)))
            {
                ParallelForChunks(length, sizeof(int), (start, count) =>
                    ShiftLeftInt32Range(values, result, shift, start, count));
            }
            else
            {
                ShiftLeftInt32Range(values, result, shift, 0, length);
            }

            return result;
        }

        if (ShouldUseNonTemporal(length, sizeof(int)))
        {
            ParallelForChunks(length, sizeof(int), (start, count) =>
                ScaleInt32RangeNonTemporal(values, result, scalar, start, count));
        }
        else if (ShouldParallelize(length, sizeof(int)))
        {
            ParallelForChunks(length, sizeof(int), (start, count) =>
                ScaleInt32Range(values, result, scalar, start, count));
        }
        else
        {
            ScaleInt32Range(values, result, scalar, 0, length);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleInt32Range(int[] values, int[] result, int scalar, int start, int count)
    {
        ref int src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref int dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 16;
            if (count >= width)
            {
                var sVec = Vector512.Create(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector512.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector512.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector512.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<int>.IsSupported)
        {
            int width = Vector<int>.Count;
            if (count >= width)
            {
                var sVec = new Vector<int>(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scalar;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ScaleInt32RangeNonTemporal(int[] values, int[] result, int scalar, int start, int count)
    {
        fixed (int* pSrc = &values[start])
        fixed (int* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(int);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] * scalar;
            }

            var sVec = Vector256.Create(scalar);
            for (; i <= count - 32; i += 32)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 8, Vector256.Load(pSrc + i + 8) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 16, Vector256.Load(pSrc + i + 16) * sVec);
                Avx.StoreAlignedNonTemporal(pDst + i + 24, Vector256.Load(pSrc + i + 24) * sVec);
            }

            for (; i <= count - 8; i += 8)
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) * sVec);

            for (; i < count; i++)
                pDst[i] = pSrc[i] * scalar;

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NegateInt32Range(int[] values, int[] result, int start, int count)
    {
        ref int src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref int dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 16;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (-Vector512.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
                    (-Vector512.LoadUnsafe(ref src, (nuint)(i + width))).StoreUnsafe(ref dst, (nuint)(i + width));
                    (-Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width))).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (-Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width))).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (-Vector512.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (-Vector512.LoadUnsafe(ref src, last)).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<int>.IsSupported)
        {
            int width = Vector<int>.Count;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (-Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + width))).StoreUnsafe(ref dst, (nuint)(i + width));
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width))).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width))).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (-Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (-Vector.LoadUnsafe(ref src, last)).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = -Unsafe.Add(ref src, i);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void NegateInt32RangeNonTemporal(int[] values, int[] result, int start, int count)
    {
        fixed (int* pSrc = &values[start])
        fixed (int* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(int);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = -pSrc[i];
            }

            var zero = Vector256<int>.Zero;
            for (; i <= count - 32; i += 32)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));
                Avx.StoreAlignedNonTemporal(pDst + i + 8, zero - Vector256.Load(pSrc + i + 8));
                Avx.StoreAlignedNonTemporal(pDst + i + 16, zero - Vector256.Load(pSrc + i + 16));
                Avx.StoreAlignedNonTemporal(pDst + i + 24, zero - Vector256.Load(pSrc + i + 24));
            }

            for (; i <= count - 8; i += 8)
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));

            for (; i < count; i++)
                pDst[i] = -pSrc[i];

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ShiftLeftInt32Range(int[] values, int[] result, int shift, int start, int count)
    {
        ref int src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref int dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 16;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector512.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + width)) << shift).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector512.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector512.LoadUnsafe(ref src, last) << shift).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<int>.IsSupported)
        {
            int width = Vector<int>.Count;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) << shift).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) << shift).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) << shift;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ShiftLeftInt32RangeNonTemporal(int[] values, int[] result, int shift, int start, int count)
    {
        fixed (int* pSrc = &values[start])
        fixed (int* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(int);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] << shift;
            }

            for (; i <= count - 32; i += 32)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 8, Vector256.Load(pSrc + i + 8) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 16, Vector256.Load(pSrc + i + 16) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 24, Vector256.Load(pSrc + i + 24) << shift);
            }

            for (; i <= count - 8; i += 8)
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) << shift);

            for (; i < count; i++)
                pDst[i] = pSrc[i] << shift;

            Sse.StoreFence();
        }
    }

    // -------------------------------------------------------------------------
    // INT64 / UINT64
    // -------------------------------------------------------------------------

    private static long[] MultiplyInt64(long[] values, long scalar)
    {
        int length = values.Length;

        if (scalar is 0)
            return new long[length];

        if (scalar is 1)
            return CopyUnmanagedArray(values);

        long[] result = GC.AllocateUninitializedArray<long>(length);

        if (scalar is -1)
        {
            if (ShouldUseNonTemporal(length, sizeof(long)))
            {
                ParallelForChunks(length, sizeof(long), (start, count) =>
                    NegateInt64RangeNonTemporal(values, result, start, count));
            }
            else if (ShouldParallelize(length, sizeof(long)))
            {
                ParallelForChunks(length, sizeof(long), (start, count) =>
                    NegateInt64Range(values, result, start, count));
            }
            else
            {
                NegateInt64Range(values, result, 0, length);
            }

            return result;
        }

        ulong uScalar = (ulong)scalar;
        if (BitOperations.IsPow2(uScalar))
        {
            int shift = BitOperations.TrailingZeroCount(uScalar);
            if (ShouldUseNonTemporal(length, sizeof(long)))
            {
                ParallelForChunks(length, sizeof(long), (start, count) =>
                    ShiftLeftInt64RangeNonTemporal(values, result, shift, start, count));
            }
            else if (ShouldParallelize(length, sizeof(long)))
            {
                ParallelForChunks(length, sizeof(long), (start, count) =>
                    ShiftLeftInt64Range(values, result, shift, start, count));
            }
            else
            {
                ShiftLeftInt64Range(values, result, shift, 0, length);
            }

            return result;
        }

        if (ShouldUseNonTemporal(length, sizeof(long)))
        {
            ParallelForChunks(length, sizeof(long), (start, count) =>
                ScaleInt64RangeNonTemporal(values, result, scalar, start, count));
        }
        else if (ShouldParallelize(length, sizeof(long)))
        {
            ParallelForChunks(length, sizeof(long), (start, count) =>
                ScaleInt64Range(values, result, scalar, start, count));
        }
        else
        {
            ScaleInt64Range(values, result, scalar, 0, length);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleInt64Range(long[] values, long[] result, long scalar, int start, int count)
    {
        ref long src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref long dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Avx512DQ.IsSupported)
        {
            const int width = 8;
            if (count >= width)
            {
                var sVec = Vector512.Create(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    Avx512DQ.MultiplyLow(Vector512.LoadUnsafe(ref src, (nuint)i), sVec).StoreUnsafe(ref dst, (nuint)i);
                    Avx512DQ.MultiplyLow(Vector512.LoadUnsafe(ref src, (nuint)(i + width)), sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    Avx512DQ.MultiplyLow(Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)), sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    Avx512DQ.MultiplyLow(Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)), sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    Avx512DQ.MultiplyLow(Vector512.LoadUnsafe(ref src, (nuint)i), sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    Avx512DQ.MultiplyLow(Vector512.LoadUnsafe(ref src, last), sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Avx2.IsSupported)
        {
            const int width = 4;
            if (count >= width)
            {
                ulong uScalar = (ulong)scalar;
                uint sLo = (uint)uScalar;
                uint sHi = (uint)(uScalar >> 32);
                var sLoVec = Vector256.Create(sLo);

                if (sHi is 0)
                {
                    for (; i <= count - 2 * width; i += 2 * width)
                    {
                        var v0 = Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt64();
                        var v1 = Vector256.LoadUnsafe(ref src, (nuint)(i + width)).AsUInt64();
                        var p0 = Avx2.Multiply(v0.AsUInt32(), sLoVec) + (Avx2.Multiply(Avx2.ShiftRightLogical(v0, 32).AsUInt32(), sLoVec) << 32);
                        var p1 = Avx2.Multiply(v1.AsUInt32(), sLoVec) + (Avx2.Multiply(Avx2.ShiftRightLogical(v1, 32).AsUInt32(), sLoVec) << 32);
                        p0.AsInt64().StoreUnsafe(ref dst, (nuint)i);
                        p1.AsInt64().StoreUnsafe(ref dst, (nuint)(i + width));
                    }

                    for (; i <= count - width; i += width)
                    {
                        var v = Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt64();
                        var p = Avx2.Multiply(v.AsUInt32(), sLoVec) + (Avx2.Multiply(Avx2.ShiftRightLogical(v, 32).AsUInt32(), sLoVec) << 32);
                        p.AsInt64().StoreUnsafe(ref dst, (nuint)i);
                    }

                    if (i < count)
                    {
                        nuint last = (nuint)(count - width);
                        var v = Vector256.LoadUnsafe(ref src, last).AsUInt64();
                        var p = Avx2.Multiply(v.AsUInt32(), sLoVec) + (Avx2.Multiply(Avx2.ShiftRightLogical(v, 32).AsUInt32(), sLoVec) << 32);
                        p.AsInt64().StoreUnsafe(ref dst, last);
                    }
                }
                else
                {
                    var sHiVec = Vector256.Create(sHi);
                    for (; i <= count - 2 * width; i += 2 * width)
                    {
                        var v0 = Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt64();
                        var v1 = Vector256.LoadUnsafe(ref src, (nuint)(i + width)).AsUInt64();
                        var v0u = v0.AsUInt32();
                        var v1u = v1.AsUInt32();
                        var p0 = Avx2.Multiply(v0u, sLoVec) +
                                 ((Avx2.Multiply(Avx2.ShiftRightLogical(v0, 32).AsUInt32(), sLoVec) +
                                   Avx2.Multiply(v0u, sHiVec)) << 32);
                        var p1 = Avx2.Multiply(v1u, sLoVec) +
                                 ((Avx2.Multiply(Avx2.ShiftRightLogical(v1, 32).AsUInt32(), sLoVec) +
                                   Avx2.Multiply(v1u, sHiVec)) << 32);
                        p0.AsInt64().StoreUnsafe(ref dst, (nuint)i);
                        p1.AsInt64().StoreUnsafe(ref dst, (nuint)(i + width));
                    }

                    for (; i <= count - width; i += width)
                    {
                        var v = Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt64();
                        var vu = v.AsUInt32();
                        var p = Avx2.Multiply(vu, sLoVec) +
                                ((Avx2.Multiply(Avx2.ShiftRightLogical(v, 32).AsUInt32(), sLoVec) +
                                  Avx2.Multiply(vu, sHiVec)) << 32);
                        p.AsInt64().StoreUnsafe(ref dst, (nuint)i);
                    }

                    if (i < count)
                    {
                        nuint last = (nuint)(count - width);
                        var v = Vector256.LoadUnsafe(ref src, last).AsUInt64();
                        var vu = v.AsUInt32();
                        var p = Avx2.Multiply(vu, sLoVec) +
                                ((Avx2.Multiply(Avx2.ShiftRightLogical(v, 32).AsUInt32(), sLoVec) +
                                  Avx2.Multiply(vu, sHiVec)) << 32);
                        p.AsInt64().StoreUnsafe(ref dst, last);
                    }
                }

                return;
            }
        }

        for (; i <= count - 4; i += 4)
        {
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scalar;
            Unsafe.Add(ref dst, i + 1) = Unsafe.Add(ref src, i + 1) * scalar;
            Unsafe.Add(ref dst, i + 2) = Unsafe.Add(ref src, i + 2) * scalar;
            Unsafe.Add(ref dst, i + 3) = Unsafe.Add(ref src, i + 3) * scalar;
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scalar;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ScaleInt64RangeNonTemporal(long[] values, long[] result, long scalar, int start, int count)
    {
        fixed (long* pSrc = &values[start])
        fixed (long* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(long);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] * scalar;
            }

            ulong uScalar = (ulong)scalar;
            uint sLo = (uint)uScalar;
            uint sHi = (uint)(uScalar >> 32);
            var sLoVec = Vector256.Create(sLo);

            if (sHi is 0)
            {
                for (; i <= count - 8; i += 8)
                {
                    var v0 = Vector256.Load(pSrc + i).AsUInt64();
                    var v1 = Vector256.Load(pSrc + i + 4).AsUInt64();
                    var p0 = Avx2.Multiply(v0.AsUInt32(), sLoVec) + (Avx2.Multiply(Avx2.ShiftRightLogical(v0, 32).AsUInt32(), sLoVec) << 32);
                    var p1 = Avx2.Multiply(v1.AsUInt32(), sLoVec) + (Avx2.Multiply(Avx2.ShiftRightLogical(v1, 32).AsUInt32(), sLoVec) << 32);
                    Avx.StoreAlignedNonTemporal(pDst + i, p0.AsInt64());
                    Avx.StoreAlignedNonTemporal(pDst + i + 4, p1.AsInt64());
                }

                for (; i <= count - 4; i += 4)
                {
                    var v = Vector256.Load(pSrc + i).AsUInt64();
                    var p = Avx2.Multiply(v.AsUInt32(), sLoVec) + (Avx2.Multiply(Avx2.ShiftRightLogical(v, 32).AsUInt32(), sLoVec) << 32);
                    Avx.StoreAlignedNonTemporal(pDst + i, p.AsInt64());
                }
            }
            else
            {
                var sHiVec = Vector256.Create(sHi);
                for (; i <= count - 8; i += 8)
                {
                    var v0 = Vector256.Load(pSrc + i).AsUInt64();
                    var v1 = Vector256.Load(pSrc + i + 4).AsUInt64();
                    var v0u = v0.AsUInt32();
                    var v1u = v1.AsUInt32();
                    var p0 = Avx2.Multiply(v0u, sLoVec) +
                             ((Avx2.Multiply(Avx2.ShiftRightLogical(v0, 32).AsUInt32(), sLoVec) +
                               Avx2.Multiply(v0u, sHiVec)) << 32);
                    var p1 = Avx2.Multiply(v1u, sLoVec) +
                             ((Avx2.Multiply(Avx2.ShiftRightLogical(v1, 32).AsUInt32(), sLoVec) +
                               Avx2.Multiply(v1u, sHiVec)) << 32);
                    Avx.StoreAlignedNonTemporal(pDst + i, p0.AsInt64());
                    Avx.StoreAlignedNonTemporal(pDst + i + 4, p1.AsInt64());
                }

                for (; i <= count - 4; i += 4)
                {
                    var v = Vector256.Load(pSrc + i).AsUInt64();
                    var vu = v.AsUInt32();
                    var p = Avx2.Multiply(vu, sLoVec) +
                            ((Avx2.Multiply(Avx2.ShiftRightLogical(v, 32).AsUInt32(), sLoVec) +
                              Avx2.Multiply(vu, sHiVec)) << 32);
                    Avx.StoreAlignedNonTemporal(pDst + i, p.AsInt64());
                }
            }

            for (; i < count; i++)
                pDst[i] = pSrc[i] * scalar;

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NegateInt64Range(long[] values, long[] result, int start, int count)
    {
        ref long src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref long dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 8;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (-Vector512.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
                    (-Vector512.LoadUnsafe(ref src, (nuint)(i + width))).StoreUnsafe(ref dst, (nuint)(i + width));
                    (-Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width))).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (-Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width))).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (-Vector512.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (-Vector512.LoadUnsafe(ref src, last)).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<long>.IsSupported)
        {
            int width = Vector<long>.Count;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (-Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + width))).StoreUnsafe(ref dst, (nuint)(i + width));
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width))).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width))).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (-Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (-Vector.LoadUnsafe(ref src, last)).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = -Unsafe.Add(ref src, i);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void NegateInt64RangeNonTemporal(long[] values, long[] result, int start, int count)
    {
        fixed (long* pSrc = &values[start])
        fixed (long* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(long);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = -pSrc[i];
            }

            var zero = Vector256<long>.Zero;
            for (; i <= count - 16; i += 16)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));
                Avx.StoreAlignedNonTemporal(pDst + i + 4, zero - Vector256.Load(pSrc + i + 4));
                Avx.StoreAlignedNonTemporal(pDst + i + 8, zero - Vector256.Load(pSrc + i + 8));
                Avx.StoreAlignedNonTemporal(pDst + i + 12, zero - Vector256.Load(pSrc + i + 12));
            }

            for (; i <= count - 4; i += 4)
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));

            for (; i < count; i++)
                pDst[i] = -pSrc[i];

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ShiftLeftInt64Range(long[] values, long[] result, int shift, int start, int count)
    {
        ref long src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref long dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            const int width = 8;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector512.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + width)) << shift).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 2 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector512.LoadUnsafe(ref src, (nuint)(i + 3 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector512.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector512.LoadUnsafe(ref src, last) << shift).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<long>.IsSupported)
        {
            int width = Vector<long>.Count;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) << shift).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) << shift).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) << shift;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ShiftLeftInt64RangeNonTemporal(long[] values, long[] result, int shift, int start, int count)
    {
        fixed (long* pSrc = &values[start])
        fixed (long* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(long);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i] << shift;
            }

            for (; i <= count - 16; i += 16)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 4, Vector256.Load(pSrc + i + 4) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 8, Vector256.Load(pSrc + i + 8) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 12, Vector256.Load(pSrc + i + 12) << shift);
            }

            for (; i <= count - 4; i += 4)
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) << shift);

            for (; i < count; i++)
                pDst[i] = pSrc[i] << shift;

            Sse.StoreFence();
        }
    }

    // -------------------------------------------------------------------------
    // INT16 / UINT16
    // -------------------------------------------------------------------------

    private static short[] MultiplyInt16(short[] values, short scalar)
    {
        int length = values.Length;

        if (scalar is 0)
            return new short[length];

        if (scalar is 1)
            return CopyUnmanagedArray(values);

        short[] result = GC.AllocateUninitializedArray<short>(length);

        if (scalar is -1)
        {
            if (ShouldUseNonTemporal(length, sizeof(short)))
            {
                ParallelForChunks(length, sizeof(short), (start, count) =>
                    NegateInt16RangeNonTemporal(values, result, start, count));
            }
            else if (ShouldParallelize(length, sizeof(short)))
            {
                ParallelForChunks(length, sizeof(short), (start, count) =>
                    NegateInt16Range(values, result, start, count));
            }
            else
            {
                NegateInt16Range(values, result, 0, length);
            }

            return result;
        }

        ushort uScalar = (ushort)scalar;
        if (BitOperations.IsPow2(uScalar))
        {
            int shift = BitOperations.TrailingZeroCount(uScalar);
            if (ShouldUseNonTemporal(length, sizeof(short)))
            {
                ParallelForChunks(length, sizeof(short), (start, count) =>
                    ShiftLeftInt16RangeNonTemporal(values, result, shift, start, count));
            }
            else if (ShouldParallelize(length, sizeof(short)))
            {
                ParallelForChunks(length, sizeof(short), (start, count) =>
                    ShiftLeftInt16Range(values, result, shift, start, count));
            }
            else
            {
                ShiftLeftInt16Range(values, result, shift, 0, length);
            }

            return result;
        }

        if (ShouldUseNonTemporal(length, sizeof(short)))
        {
            ParallelForChunks(length, sizeof(short), (start, count) =>
                ScaleInt16RangeNonTemporal(values, result, scalar, start, count));
        }
        else if (ShouldParallelize(length, sizeof(short)))
        {
            ParallelForChunks(length, sizeof(short), (start, count) =>
                ScaleInt16Range(values, result, scalar, start, count));
        }
        else
        {
            ScaleInt16Range(values, result, scalar, 0, length);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleInt16Range(short[] values, short[] result, short scalar, int start, int count)
    {
        ref short src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref short dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector.IsHardwareAccelerated && Vector<short>.IsSupported)
        {
            int width = Vector<short>.Count;
            if (count >= width)
            {
                var sVec = new Vector<short>(scalar);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) * sVec).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = unchecked((short)(Unsafe.Add(ref src, i) * scalar));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ScaleInt16RangeNonTemporal(short[] values, short[] result, short scalar, int start, int count)
    {
        fixed (short* pSrc = &values[start])
        fixed (short* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(short);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = unchecked((short)(pSrc[i] * scalar));
            }

            var sVec = Vector256.Create(scalar);
            for (; i <= count - 64; i += 64)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Avx2.MultiplyLow(Vector256.Load(pSrc + i), sVec));
                Avx.StoreAlignedNonTemporal(pDst + i + 16, Avx2.MultiplyLow(Vector256.Load(pSrc + i + 16), sVec));
                Avx.StoreAlignedNonTemporal(pDst + i + 32, Avx2.MultiplyLow(Vector256.Load(pSrc + i + 32), sVec));
                Avx.StoreAlignedNonTemporal(pDst + i + 48, Avx2.MultiplyLow(Vector256.Load(pSrc + i + 48), sVec));
            }

            for (; i <= count - 16; i += 16)
                Avx.StoreAlignedNonTemporal(pDst + i, Avx2.MultiplyLow(Vector256.Load(pSrc + i), sVec));

            for (; i < count; i++)
                pDst[i] = unchecked((short)(pSrc[i] * scalar));

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NegateInt16Range(short[] values, short[] result, int start, int count)
    {
        ref short src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref short dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector.IsHardwareAccelerated && Vector<short>.IsSupported)
        {
            int width = Vector<short>.Count;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (-Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + width))).StoreUnsafe(ref dst, (nuint)(i + width));
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width))).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (-Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width))).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (-Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (-Vector.LoadUnsafe(ref src, last)).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = unchecked((short)(-Unsafe.Add(ref src, i)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void NegateInt16RangeNonTemporal(short[] values, short[] result, int start, int count)
    {
        fixed (short* pSrc = &values[start])
        fixed (short* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(short);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = unchecked((short)(-pSrc[i]));
            }

            var zero = Vector256<short>.Zero;
            for (; i <= count - 64; i += 64)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));
                Avx.StoreAlignedNonTemporal(pDst + i + 16, zero - Vector256.Load(pSrc + i + 16));
                Avx.StoreAlignedNonTemporal(pDst + i + 32, zero - Vector256.Load(pSrc + i + 32));
                Avx.StoreAlignedNonTemporal(pDst + i + 48, zero - Vector256.Load(pSrc + i + 48));
            }

            for (; i <= count - 16; i += 16)
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));

            for (; i < count; i++)
                pDst[i] = unchecked((short)(-pSrc[i]));

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ShiftLeftInt16Range(short[] values, short[] result, int shift, int start, int count)
    {
        ref short src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref short dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector.IsHardwareAccelerated && Vector<short>.IsSupported)
        {
            int width = Vector<short>.Count;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (Vector.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);
                    (Vector.LoadUnsafe(ref src, (nuint)(i + width)) << shift).StoreUnsafe(ref dst, (nuint)(i + width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width)) << shift).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) << shift).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = unchecked((short)(Unsafe.Add(ref src, i) << shift));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ShiftLeftInt16RangeNonTemporal(short[] values, short[] result, int shift, int start, int count)
    {
        fixed (short* pSrc = &values[start])
        fixed (short* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = (32 - misalign) / sizeof(short);
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = unchecked((short)(pSrc[i] << shift));
            }

            for (; i <= count - 64; i += 64)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 16, Vector256.Load(pSrc + i + 16) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 32, Vector256.Load(pSrc + i + 32) << shift);
                Avx.StoreAlignedNonTemporal(pDst + i + 48, Vector256.Load(pSrc + i + 48) << shift);
            }

            for (; i <= count - 16; i += 16)
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i) << shift);

            for (; i < count; i++)
                pDst[i] = unchecked((short)(pSrc[i] << shift));

            Sse.StoreFence();
        }
    }

    // -------------------------------------------------------------------------
    // BYTE / SBYTE
    // -------------------------------------------------------------------------

    private static byte[] MultiplyByte(byte[] values, byte scalar)
    {
        int length = values.Length;

        if (scalar is 0)
            return new byte[length];

        if (scalar is 1)
            return CopyUnmanagedArray(values);

        byte[] result = GC.AllocateUninitializedArray<byte>(length);

        if (scalar is 255)
        {
            if (ShouldUseNonTemporal(length, sizeof(byte)))
            {
                ParallelForChunks(length, sizeof(byte), (start, count) =>
                    NegateByteRangeNonTemporal(values, result, start, count));
            }
            else if (ShouldParallelize(length, sizeof(byte)))
            {
                ParallelForChunks(length, sizeof(byte), (start, count) =>
                    NegateByteRange(values, result, start, count));
            }
            else
            {
                NegateByteRange(values, result, 0, length);
            }

            return result;
        }

        if (scalar is 2)
        {
            if (ShouldUseNonTemporal(length, sizeof(byte)))
            {
                ParallelForChunks(length, sizeof(byte), (start, count) =>
                    DoubleByteRangeNonTemporal(values, result, start, count));
            }
            else if (ShouldParallelize(length, sizeof(byte)))
            {
                ParallelForChunks(length, sizeof(byte), (start, count) =>
                    DoubleByteRange(values, result, start, count));
            }
            else
            {
                DoubleByteRange(values, result, 0, length);
            }

            return result;
        }

        if (BitOperations.IsPow2(scalar))
        {
            int shift = BitOperations.TrailingZeroCount(scalar);
            if (ShouldUseNonTemporal(length, sizeof(byte)))
            {
                ParallelForChunks(length, sizeof(byte), (start, count) =>
                    ShiftLeftByteRangeNonTemporal(values, result, shift, start, count));
            }
            else if (ShouldParallelize(length, sizeof(byte)))
            {
                ParallelForChunks(length, sizeof(byte), (start, count) =>
                    ShiftLeftByteRange(values, result, shift, start, count));
            }
            else
            {
                ShiftLeftByteRange(values, result, shift, 0, length);
            }

            return result;
        }

        if (ShouldUseNonTemporal(length, sizeof(byte)))
        {
            ParallelForChunks(length, sizeof(byte), (start, count) =>
                ScaleByteRangeNonTemporal(values, result, scalar, start, count));
        }
        else if (ShouldParallelize(length, sizeof(byte)))
        {
            ParallelForChunks(length, sizeof(byte), (start, count) =>
                ScaleByteRange(values, result, scalar, start, count));
        }
        else
        {
            ScaleByteRange(values, result, scalar, 0, length);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DoubleByteRange(byte[] values, byte[] result, int start, int count)
    {
        ref byte src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref byte dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector.IsHardwareAccelerated && Vector<byte>.IsSupported)
        {
            int width = Vector<byte>.Count;
            if (count >= width)
            {
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    var v0 = Vector.LoadUnsafe(ref src, (nuint)i);
                    var v1 = Vector.LoadUnsafe(ref src, (nuint)(i + width));
                    var v2 = Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width));
                    var v3 = Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width));
                    (v0 + v0).StoreUnsafe(ref dst, (nuint)i);
                    (v1 + v1).StoreUnsafe(ref dst, (nuint)(i + width));
                    (v2 + v2).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (v3 + v3).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                {
                    var v = Vector.LoadUnsafe(ref src, (nuint)i);
                    (v + v).StoreUnsafe(ref dst, (nuint)i);
                }

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    var v = Vector.LoadUnsafe(ref src, last);
                    (v + v).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
        {
            byte b = Unsafe.Add(ref src, i);
            Unsafe.Add(ref dst, i) = unchecked((byte)(b + b));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void DoubleByteRangeNonTemporal(byte[] values, byte[] result, int start, int count)
    {
        fixed (byte* pSrc = &values[start])
        fixed (byte* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = 32 - misalign;
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = unchecked((byte)(pSrc[i] + pSrc[i]));
            }

            for (; i <= count - 128; i += 128)
            {
                var v0 = Vector256.Load(pSrc + i);
                var v1 = Vector256.Load(pSrc + i + 32);
                var v2 = Vector256.Load(pSrc + i + 64);
                var v3 = Vector256.Load(pSrc + i + 96);
                Avx.StoreAlignedNonTemporal(pDst + i, v0 + v0);
                Avx.StoreAlignedNonTemporal(pDst + i + 32, v1 + v1);
                Avx.StoreAlignedNonTemporal(pDst + i + 64, v2 + v2);
                Avx.StoreAlignedNonTemporal(pDst + i + 96, v3 + v3);
            }

            for (; i <= count - 32; i += 32)
            {
                var v = Vector256.Load(pSrc + i);
                Avx.StoreAlignedNonTemporal(pDst + i, v + v);
            }

            for (; i < count; i++)
                pDst[i] = unchecked((byte)(pSrc[i] + pSrc[i]));

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleByteRange(byte[] values, byte[] result, byte scalar, int start, int count)
    {
        ref byte src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref byte dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Avx2.IsSupported)
        {
            const int width = 32;
            if (count >= width)
            {
                var sVec = Vector256.Create((ushort)scalar);
                var lowMask = Vector256.Create((ushort)0x00FF);

                for (; i <= count - 2 * width; i += 2 * width)
                {
                    var v0 = Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt16();
                    var even0 = Avx2.MultiplyLow(v0, sVec) & lowMask;
                    var odd0 = Avx2.ShiftLeftLogical(Avx2.MultiplyLow(Avx2.ShiftRightLogical(v0, 8), sVec), 8);
                    (even0 | odd0).AsByte().StoreUnsafe(ref dst, (nuint)i);

                    var v1 = Vector256.LoadUnsafe(ref src, (nuint)(i + width)).AsUInt16();
                    var even1 = Avx2.MultiplyLow(v1, sVec) & lowMask;
                    var odd1 = Avx2.ShiftLeftLogical(Avx2.MultiplyLow(Avx2.ShiftRightLogical(v1, 8), sVec), 8);
                    (even1 | odd1).AsByte().StoreUnsafe(ref dst, (nuint)(i + width));
                }

                for (; i <= count - width; i += width)
                {
                    var v = Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt16();
                    var even = Avx2.MultiplyLow(v, sVec) & lowMask;
                    var odd = Avx2.ShiftLeftLogical(Avx2.MultiplyLow(Avx2.ShiftRightLogical(v, 8), sVec), 8);
                    (even | odd).AsByte().StoreUnsafe(ref dst, (nuint)i);
                }

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    var v = Vector256.LoadUnsafe(ref src, last).AsUInt16();
                    var even = Avx2.MultiplyLow(v, sVec) & lowMask;
                    var odd = Avx2.ShiftLeftLogical(Avx2.MultiplyLow(Avx2.ShiftRightLogical(v, 8), sVec), 8);
                    (even | odd).AsByte().StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<byte>.IsSupported)
        {
            int width = Vector<byte>.Count;
            if (count >= width)
            {
                var sVec = new Vector<byte>(scalar);
                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) * sVec).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) * sVec).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = unchecked((byte)(Unsafe.Add(ref src, i) * scalar));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ScaleByteRangeNonTemporal(byte[] values, byte[] result, byte scalar, int start, int count)
    {
        fixed (byte* pSrc = &values[start])
        fixed (byte* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = 32 - misalign;
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = unchecked((byte)(pSrc[i] * scalar));
            }

            var sVec = Vector256.Create((ushort)scalar);
            var lowMask = Vector256.Create((ushort)0x00FF);

            for (; i <= count - 64; i += 64)
            {
                var v0 = Vector256.Load(pSrc + i).AsUInt16();
                var even0 = Avx2.MultiplyLow(v0, sVec) & lowMask;
                var odd0 = Avx2.ShiftLeftLogical(Avx2.MultiplyLow(Avx2.ShiftRightLogical(v0, 8), sVec), 8);
                Avx.StoreAlignedNonTemporal(pDst + i, (even0 | odd0).AsByte());

                var v1 = Vector256.Load(pSrc + i + 32).AsUInt16();
                var even1 = Avx2.MultiplyLow(v1, sVec) & lowMask;
                var odd1 = Avx2.ShiftLeftLogical(Avx2.MultiplyLow(Avx2.ShiftRightLogical(v1, 8), sVec), 8);
                Avx.StoreAlignedNonTemporal(pDst + i + 32, (even1 | odd1).AsByte());
            }

            for (; i <= count - 32; i += 32)
            {
                var v = Vector256.Load(pSrc + i).AsUInt16();
                var even = Avx2.MultiplyLow(v, sVec) & lowMask;
                var odd = Avx2.ShiftLeftLogical(Avx2.MultiplyLow(Avx2.ShiftRightLogical(v, 8), sVec), 8);
                Avx.StoreAlignedNonTemporal(pDst + i, (even | odd).AsByte());
            }

            for (; i < count; i++)
                pDst[i] = unchecked((byte)(pSrc[i] * scalar));

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NegateByteRange(byte[] values, byte[] result, int start, int count)
    {
        ref byte src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref byte dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        if (Vector.IsHardwareAccelerated && Vector<byte>.IsSupported)
        {
            int width = Vector<byte>.Count;
            if (count >= width)
            {
                var zero = Vector<byte>.Zero;
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    (zero - Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
                    (zero - Vector.LoadUnsafe(ref src, (nuint)(i + width))).StoreUnsafe(ref dst, (nuint)(i + width));
                    (zero - Vector.LoadUnsafe(ref src, (nuint)(i + 2 * width))).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    (zero - Vector.LoadUnsafe(ref src, (nuint)(i + 3 * width))).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    (zero - Vector.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (zero - Vector.LoadUnsafe(ref src, last)).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = unchecked((byte)(-Unsafe.Add(ref src, i)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void NegateByteRangeNonTemporal(byte[] values, byte[] result, int start, int count)
    {
        fixed (byte* pSrc = &values[start])
        fixed (byte* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = 32 - misalign;
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = unchecked((byte)(-pSrc[i]));
            }

            var zero = Vector256<byte>.Zero;
            for (; i <= count - 128; i += 128)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));
                Avx.StoreAlignedNonTemporal(pDst + i + 32, zero - Vector256.Load(pSrc + i + 32));
                Avx.StoreAlignedNonTemporal(pDst + i + 64, zero - Vector256.Load(pSrc + i + 64));
                Avx.StoreAlignedNonTemporal(pDst + i + 96, zero - Vector256.Load(pSrc + i + 96));
            }

            for (; i <= count - 32; i += 32)
                Avx.StoreAlignedNonTemporal(pDst + i, zero - Vector256.Load(pSrc + i));

            for (; i < count; i++)
                pDst[i] = unchecked((byte)(-pSrc[i]));

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ShiftLeftByteRange(byte[] values, byte[] result, int shift, int start, int count)
    {
        ref byte src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref byte dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        byte maskByte = unchecked((byte)(0xFF << shift));
        int i = 0;

        if (Avx2.IsSupported)
        {
            const int width = 32;
            if (count >= width)
            {
                var mask = Vector256.Create(maskByte);
                for (; i <= count - 4 * width; i += 4 * width)
                {
                    ((Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt16() << shift).AsByte() & mask).StoreUnsafe(ref dst, (nuint)i);
                    ((Vector256.LoadUnsafe(ref src, (nuint)(i + width)).AsUInt16() << shift).AsByte() & mask).StoreUnsafe(ref dst, (nuint)(i + width));
                    ((Vector256.LoadUnsafe(ref src, (nuint)(i + 2 * width)).AsUInt16() << shift).AsByte() & mask).StoreUnsafe(ref dst, (nuint)(i + 2 * width));
                    ((Vector256.LoadUnsafe(ref src, (nuint)(i + 3 * width)).AsUInt16() << shift).AsByte() & mask).StoreUnsafe(ref dst, (nuint)(i + 3 * width));
                }

                for (; i <= count - width; i += width)
                    ((Vector256.LoadUnsafe(ref src, (nuint)i).AsUInt16() << shift).AsByte() & mask).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    ((Vector256.LoadUnsafe(ref src, last).AsUInt16() << shift).AsByte() & mask).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }
        else if (Vector.IsHardwareAccelerated && Vector<byte>.IsSupported)
        {
            int width = Vector<byte>.Count;
            if (count >= width)
            {
                for (; i <= count - width; i += width)
                    (Vector.LoadUnsafe(ref src, (nuint)i) << shift).StoreUnsafe(ref dst, (nuint)i);

                if (i < count)
                {
                    nuint last = (nuint)(count - width);
                    (Vector.LoadUnsafe(ref src, last) << shift).StoreUnsafe(ref dst, last);
                }

                return;
            }
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = unchecked((byte)(Unsafe.Add(ref src, i) << shift));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ShiftLeftByteRangeNonTemporal(byte[] values, byte[] result, int shift, int start, int count)
    {
        byte maskByte = unchecked((byte)(0xFF << shift));
        fixed (byte* pSrc = &values[start])
        fixed (byte* pDst = &result[start])
        {
            int i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = 32 - misalign;
                if (lead > count)
                    lead = count;
                for (; i < lead; i++)
                    pDst[i] = unchecked((byte)(pSrc[i] << shift));
            }

            var mask = Vector256.Create(maskByte);
            for (; i <= count - 128; i += 128)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, (Vector256.Load(pSrc + i).AsUInt16() << shift).AsByte() & mask);
                Avx.StoreAlignedNonTemporal(pDst + i + 32, (Vector256.Load(pSrc + i + 32).AsUInt16() << shift).AsByte() & mask);
                Avx.StoreAlignedNonTemporal(pDst + i + 64, (Vector256.Load(pSrc + i + 64).AsUInt16() << shift).AsByte() & mask);
                Avx.StoreAlignedNonTemporal(pDst + i + 96, (Vector256.Load(pSrc + i + 96).AsUInt16() << shift).AsByte() & mask);
            }

            for (; i <= count - 32; i += 32)
                Avx.StoreAlignedNonTemporal(pDst + i, (Vector256.Load(pSrc + i).AsUInt16() << shift).AsByte() & mask);

            for (; i < count; i++)
                pDst[i] = unchecked((byte)(pSrc[i] << shift));

            Sse.StoreFence();
        }
    }

    // -------------------------------------------------------------------------
    // GENERIC FALLBACK (Half, decimal, Complex, BigInteger, custom INumberBase<T>)
    // -------------------------------------------------------------------------

    private static T[] MultiplyGeneric<T>(T[] values, T scalar) where T : INumberBase<T>
    {
        int length = values.Length;
        T[] result = GC.AllocateUninitializedArray<T>(length);

        if (Environment.ProcessorCount > 1 && length >= GenericParallelThresholdElements)
        {
            int chunkCount = Math.Min(Environment.ProcessorCount * 2, length / (GenericParallelThresholdElements / 2));
            if (chunkCount > 1)
            {
                int chunkSize = (length + chunkCount - 1) / chunkCount;
                try
                {
                    Parallel.For(0, chunkCount, chunk =>
                    {
                        int start = chunk * chunkSize;
                        int count = Math.Min(chunkSize, length - start);
                        if (count > 0)
                            ScaleGenericRange(values, result, scalar, start, count);
                    });
                }
                catch (AggregateException ex) when (ex.InnerExceptions.Count > 0)
                {
                    ExceptionDispatchInfo.Capture(ex.InnerExceptions[0]).Throw();
                }

                return result;
            }
        }

        ScaleGenericRange(values, result, scalar, 0, length);
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleGenericRange<T>(T[] values, T[] result, T scalar, int start, int count) where T : INumberBase<T>
    {
        ref T src = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(values), start);
        ref T dst = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(result), start);
        int i = 0;

        for (; i <= count - 4; i += 4)
        {
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scalar;
            Unsafe.Add(ref dst, i + 1) = Unsafe.Add(ref src, i + 1) * scalar;
            Unsafe.Add(ref dst, i + 2) = Unsafe.Add(ref src, i + 2) * scalar;
            Unsafe.Add(ref dst, i + 3) = Unsafe.Add(ref src, i + 3) * scalar;
        }

        for (; i < count; i++)
            Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scalar;
    }

    // -------------------------------------------------------------------------
    // SHARED HELPERS
    // -------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T[] CopyUnmanagedArray<T>(T[] values) where T : unmanaged
    {
        int length = values.Length;
        T[] result = GC.AllocateUninitializedArray<T>(length);

        if (ShouldUseNonTemporal(length, Unsafe.SizeOf<T>()))
        {
            ParallelForChunks(length, Unsafe.SizeOf<T>(), (start, count) =>
                CopyRangeNonTemporal(values, result, start, count));
        }
        else
        {
            values.AsSpan().CopyTo(result);
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void CopyRangeNonTemporal<T>(T[] values, T[] result, int start, int count) where T : unmanaged
    {
        long byteCount = (long)count * Unsafe.SizeOf<T>();
        fixed (T* pSrcT = &values[start])
        fixed (T* pDstT = &result[start])
        {
            byte* pSrc = (byte*)pSrcT;
            byte* pDst = (byte*)pDstT;
            long i = 0;
            int misalign = (int)((nuint)pDst & 31);
            if (misalign != 0)
            {
                int lead = 32 - misalign;
                if (lead > byteCount)
                    lead = (int)byteCount;
                for (; i < lead; i++)
                    pDst[i] = pSrc[i];
            }

            for (; i <= byteCount - 128; i += 128)
            {
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i));
                Avx.StoreAlignedNonTemporal(pDst + i + 32, Vector256.Load(pSrc + i + 32));
                Avx.StoreAlignedNonTemporal(pDst + i + 64, Vector256.Load(pSrc + i + 64));
                Avx.StoreAlignedNonTemporal(pDst + i + 96, Vector256.Load(pSrc + i + 96));
            }

            for (; i <= byteCount - 32; i += 32)
                Avx.StoreAlignedNonTemporal(pDst + i, Vector256.Load(pSrc + i));

            for (; i < byteCount; i++)
                pDst[i] = pSrc[i];

            Sse.StoreFence();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ShouldParallelize(int length, int elementSize)
    {
        return Environment.ProcessorCount > 1 && (long)length * elementSize >= ParallelThresholdBytes;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ShouldUseNonTemporal(int length, int elementSize)
    {
        return Avx2.IsSupported &&
               Environment.ProcessorCount > 1 &&
               (long)length * elementSize >= NonTemporalThresholdBytes;
    }

    private static void ParallelForChunks(int length, int elementSize, Action<int, int> rangeAction)
    {
        long totalBytes = (long)length * elementSize;
        int maxChunks = (int)Math.Min(Environment.ProcessorCount, Math.Max(1L, totalBytes / MinParallelChunkBytes));
        int align = 64 / elementSize;
        if (align < 1)
            align = 1;

        int rawChunk = (length + maxChunks - 1) / maxChunks;
        int chunkSize = ((rawChunk + align - 1) / align) * align;
        int chunkCount = (length + chunkSize - 1) / chunkSize;

        Parallel.For(0, chunkCount, chunk =>
        {
            int start = chunk * chunkSize;
            int count = Math.Min(chunkSize, length - start);
            if (count > 0)
                rangeAction(start, count);
        });
    }
}
