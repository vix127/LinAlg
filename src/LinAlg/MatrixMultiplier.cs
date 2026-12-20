using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

namespace LinAlg;

internal static class MatrixMultiplier
{
    private const long FloatParallelThresholdFlops = 2_000_000;
    private const long DoubleParallelThresholdFlops = 1_500_000;
    private const long IntParallelThresholdFlops = 2_000_000;
    private const long LongParallelThresholdOps = 250_000;
    private const long VectorParallelThresholdOps = 250_000;
    private const long GenericParallelThresholdOps = 100_000;

    // Upper bound on packed B slab size (in bytes) when pre-packing B across all K
    // so a single Parallel.For can run over output rows without exceeding L3 cache.
    private const long MaxFullPackBBytes = 16L * 1024 * 1024;

    /// <summary>
    /// Multiplies two matrices represented as flat arrays.
    /// </summary>
    /// <remarks>Elements are stored in row-major order.</remarks>
    /// <typeparam name="T">The numeric element type.</typeparam>
    /// <param name="a">The first matrix, containing m rows and k columns.</param>
    /// <param name="b">The second matrix, containing k rows and n columns.</param>
    /// <param name="m">The number of rows in the first matrix.</param>
    /// <param name="k">The number of columns in the first matrix and rows in the second matrix.</param>
    /// <param name="n">The number of columns in the second matrix.</param>
    /// <returns>The product matrix, represented as a flat array,
    /// containing m rows and n columns, stored in row major order.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T[] Multiply<T>(T[] a, T[] b, int m, int k, int n) where T : INumberBase<T>
    {
        if (typeof(T) == typeof(float))
        {
            var result = MultiplyFloat(
                Unsafe.As<T[], float[]>(ref a),
                Unsafe.As<T[], float[]>(ref b),
                m, k, n);
            return Unsafe.As<float[], T[]>(ref result);
        }

        if (typeof(T) == typeof(double))
        {
            var result = MultiplyDouble(
                Unsafe.As<T[], double[]>(ref a),
                Unsafe.As<T[], double[]>(ref b),
                m, k, n);
            return Unsafe.As<double[], T[]>(ref result);
        }

        if (typeof(T) == typeof(int))
        {
            var result = MultiplyInt32(
                Unsafe.As<T[], int[]>(ref a),
                Unsafe.As<T[], int[]>(ref b),
                m, k, n);
            return Unsafe.As<int[], T[]>(ref result);
        }

        if (typeof(T) == typeof(uint))
        {
            // Two's-complement wraparound multiplication and addition are bit-identical for int and uint.
            var result = MultiplyInt32(
                Unsafe.As<T[], int[]>(ref a),
                Unsafe.As<T[], int[]>(ref b),
                m, k, n);
            return Unsafe.As<int[], T[]>(ref result);
        }

        if (typeof(T) == typeof(long))
        {
            var result = MultiplyInt64(
                Unsafe.As<T[], long[]>(ref a),
                Unsafe.As<T[], long[]>(ref b),
                m, k, n);
            return Unsafe.As<long[], T[]>(ref result);
        }

        if (typeof(T) == typeof(ulong))
        {
            // Two's-complement wraparound multiplication and addition are bit-identical for long and ulong.
            var result = MultiplyInt64(
                Unsafe.As<T[], long[]>(ref a),
                Unsafe.As<T[], long[]>(ref b),
                m, k, n);
            return Unsafe.As<long[], T[]>(ref result);
        }

        if (Vector.IsHardwareAccelerated && Vector<T>.IsSupported)
        {
            return MultiplyVectorized(a, b, m, k, n);
        }

        return MultiplyGeneric(a, b, m, k, n);
    }

    // -------------------------------------------------------------------------
    // FLOAT (AVX2 + FMA BLIS 6x16, unpacked 4x16 small fast path, portable fallback)
    // -------------------------------------------------------------------------
    /// <summary>
    /// Multiplies two single-precision matrices.
    /// </summary>
    /// <remarks>Uses an available hardware-optimized (AVX2 + FMA BLIS 6x16, unpacked 4x16 small fast path)
    /// or portable fallback multiplication path based on the matrix
    /// dimensions and processor capabilities.</remarks>
    /// <param name="a">The left matrix stored in row-major order.</param>
    /// <param name="b">The right matrix stored in row-major order.</param>
    /// <param name="m">The number of rows in the left matrix.</param>
    /// <param name="k">The number of columns in the left matrix which is
    /// equal to the number of rows in the right matrix.</param>
    /// <param name="n">The number of columns in the right matrix.</param>
    /// <returns>The resulting matrix stored in row-major order, represented as a flat array.</returns>
    private static float[] MultiplyFloat(float[] a, float[] b, int m, int k, int n)
    {
        float[] c = GC.AllocateUninitializedArray<float>(checked(m * n));

        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            MultiplyVectorizedOverwrite(a, b, c, m, k, n);
            return c;
        }

        if (m is 1)
        {
            FloatRowVectorByMatrix(a, b, c, k, n);
            return c;
        }

        if (n is 1)
        {
            FloatMatrixByColVector(a, b, c, m, k);
            return c;
        }

        if (m <= 64 && k <= 64 && n <= 64)
        {
            FloatUnpacked4x16(a, b, c, m, k, n);
            return c;
        }

        bool useParallel = Environment.ProcessorCount > 1 &&
                           (m >= 12 || n >= 32) &&
                           2L * m * k * n >= FloatParallelThresholdFlops;

        FloatBlis6x16(a, b, c, m, k, n, useParallel);
        return c;
    }

    /// <summary>
    /// Multiplies a float row vector by a matrix and writes the resulting row vector.
    /// </summary>
    /// <param name="a">The row vector.</param>
    /// <param name="b">The matrix.</param>
    /// <param name="c">The resulting row vector.</param>
    /// <param name="k">The number of rows in the matrix and elements in the row vector.</param>
    /// <param name="n">The number of columns in the matrix.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FloatRowVectorByMatrix(float[] a, float[] b, float[] c, int k, int n)
    {
        ref float rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref float rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref float rC = ref MemoryMarshal.GetArrayDataReference(c);

        float a0 = rA;
        var a0Vec = Vector256.Create(a0);
        int j = 0;
        for (; j <= n - 32; j += 32)
        {
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)(j + 8))).StoreUnsafe(ref rC, (nuint)(j + 8));
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)(j + 16))).StoreUnsafe(ref rC, (nuint)(j + 16));
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)(j + 24))).StoreUnsafe(ref rC, (nuint)(j + 24));
        }
        for (; j <= n - 8; j += 8)
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
        for (; j < n; j++)
            Unsafe.Add(ref rC, j) = a0 * Unsafe.Add(ref rB, j);

        for (int p = 1; p < k; p++)
        {
            float ap = Unsafe.Add(ref rA, p);
            var apVec = Vector256.Create(ap);
            ref float bRow = ref Unsafe.Add(ref rB, p * n);
            j = 0;
            for (; j <= n - 32; j += 32)
            {
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)j), Vector256.LoadUnsafe(ref rC, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)(j + 8)), Vector256.LoadUnsafe(ref rC, (nuint)(j + 8))).StoreUnsafe(ref rC, (nuint)(j + 8));
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)(j + 16)), Vector256.LoadUnsafe(ref rC, (nuint)(j + 16))).StoreUnsafe(ref rC, (nuint)(j + 16));
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)(j + 24)), Vector256.LoadUnsafe(ref rC, (nuint)(j + 24))).StoreUnsafe(ref rC, (nuint)(j + 24));
            }
            for (; j <= n - 8; j += 8)
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)j), Vector256.LoadUnsafe(ref rC, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
            for (; j < n; j++)
                Unsafe.Add(ref rC, j) = MathF.FusedMultiplyAdd(ap, Unsafe.Add(ref bRow, j), Unsafe.Add(ref rC, j));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FloatMatrixByColVector(float[] a, float[] b, float[] c, int m, int k)
    {
        ref float rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref float rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref float rC = ref MemoryMarshal.GetArrayDataReference(c);

        for (int i = 0; i < m; i++)
        {
            ref float aRow = ref Unsafe.Add(ref rA, i * k);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            int p = 0;
            for (; p <= k - 16; p += 16)
            {
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRow, (nuint)p), Vector256.LoadUnsafe(ref rB, (nuint)p), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRow, (nuint)(p + 8)), Vector256.LoadUnsafe(ref rB, (nuint)(p + 8)), acc1);
            }
            acc0 += acc1;
            for (; p <= k - 8; p += 8)
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRow, (nuint)p), Vector256.LoadUnsafe(ref rB, (nuint)p), acc0);
            float sum = Vector256.Sum(acc0);
            for (; p < k; p++)
                sum = MathF.FusedMultiplyAdd(Unsafe.Add(ref aRow, p), Unsafe.Add(ref rB, p), sum);
            Unsafe.Add(ref rC, i) = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FloatUnpacked4x16(float[] a, float[] b, float[] c, int m, int k, int n)
    {
        ref float rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref float rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref float rC = ref MemoryMarshal.GetArrayDataReference(c);

        int i = 0;
        for (; i <= m - 4; i += 4)
        {
            int j = 0;
            for (; j <= n - 16; j += 16)
            {
                var c00 = Vector256<float>.Zero;
                var c01 = Vector256<float>.Zero;
                var c10 = Vector256<float>.Zero;
                var c11 = Vector256<float>.Zero;
                var c20 = Vector256<float>.Zero;
                var c21 = Vector256<float>.Zero;
                var c30 = Vector256<float>.Zero;
                var c31 = Vector256<float>.Zero;

                ref float a0 = ref Unsafe.Add(ref rA, i * k);
                ref float bPtr = ref Unsafe.Add(ref rB, j);

                for (int p = 0; p < k; p++)
                {
                    var b0 = Vector256.LoadUnsafe(ref bPtr);
                    var b1 = Vector256.LoadUnsafe(ref bPtr, 8);
                    var av0 = Vector256.Create(Unsafe.Add(ref a0, p));
                    c00 = Fma.MultiplyAdd(av0, b0, c00);
                    c01 = Fma.MultiplyAdd(av0, b1, c01);
                    var av1 = Vector256.Create(Unsafe.Add(ref a0, k + p));
                    c10 = Fma.MultiplyAdd(av1, b0, c10);
                    c11 = Fma.MultiplyAdd(av1, b1, c11);
                    var av2 = Vector256.Create(Unsafe.Add(ref a0, 2 * k + p));
                    c20 = Fma.MultiplyAdd(av2, b0, c20);
                    c21 = Fma.MultiplyAdd(av2, b1, c21);
                    var av3 = Vector256.Create(Unsafe.Add(ref a0, 3 * k + p));
                    c30 = Fma.MultiplyAdd(av3, b0, c30);
                    c31 = Fma.MultiplyAdd(av3, b1, c31);
                    bPtr = ref Unsafe.Add(ref bPtr, n);
                }

                ref float cPtr = ref Unsafe.Add(ref rC, i * n + j);
                c00.StoreUnsafe(ref cPtr);
                c01.StoreUnsafe(ref cPtr, 8);
                c10.StoreUnsafe(ref cPtr, (nuint)n);
                c11.StoreUnsafe(ref cPtr, (nuint)(n + 8));
                c20.StoreUnsafe(ref cPtr, (nuint)(2 * n));
                c21.StoreUnsafe(ref cPtr, (nuint)(2 * n + 8));
                c30.StoreUnsafe(ref cPtr, (nuint)(3 * n));
                c31.StoreUnsafe(ref cPtr, (nuint)(3 * n + 8));
            }

            if (j < n)
            {
                for (int r = i; r < i + 4; r++)
                    FloatIkjRowTail(ref rA, ref rB, ref rC, r, k, n, j);
            }
        }

        for (; i < m; i++)
            FloatIkjRowTail(ref rA, ref rB, ref rC, i, k, n, 0);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FloatIkjRowTail(ref float rA, ref float rB, ref float rC, int row, int k, int n, int jStart)
    {
        ref float aRow = ref Unsafe.Add(ref rA, row * k);
        ref float cRow = ref Unsafe.Add(ref rC, row * n);

        float a0 = aRow;
        var a0Vec = Vector256.Create(a0);
        int j = jStart;
        for (; j <= n - 8; j += 8)
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)j)).StoreUnsafe(ref cRow, (nuint)j);
        for (; j < n; j++)
            Unsafe.Add(ref cRow, j) = a0 * Unsafe.Add(ref rB, j);

        for (int p = 1; p < k; p++)
        {
            float ap = Unsafe.Add(ref aRow, p);
            var apVec = Vector256.Create(ap);
            ref float bRow = ref Unsafe.Add(ref rB, p * n);
            j = jStart;
            for (; j <= n - 8; j += 8)
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)j), Vector256.LoadUnsafe(ref cRow, (nuint)j)).StoreUnsafe(ref cRow, (nuint)j);
            for (; j < n; j++)
                Unsafe.Add(ref cRow, j) = MathF.FusedMultiplyAdd(ap, Unsafe.Add(ref bRow, j), Unsafe.Add(ref cRow, j));
        }
    }

    private static void FloatBlis6x16(float[] a, float[] b, float[] c, int m, int k, int n, bool parallel)
    {
        const int MR = 6;
        const int NR = 16;
        const int KC = 256;
        const int NC = 2048;
        const int MC = 192;

        int nPadded = ((n + NR - 1) / NR) * NR;
        if (parallel && (long)k * nPadded * sizeof(float) <= MaxFullPackBBytes)
        {
            FloatBlis6x16FullPackBParallel(a, b, c, m, k, n, nPadded, MR, NR, KC);
            return;
        }

        int ncMax = Math.Min(NC, nPadded);
        int kcMax = Math.Min(KC, k);
        int numBlocks = (m + MC - 1) / MC;
        Span<float> outerTmp = stackalloc float[MR * NR];
        float[] packB = ArrayPool<float>.Shared.Rent(checked(kcMax * ncMax));
        try
        {
            for (int jc = 0; jc < n; jc += NC)
            {
                int nc = Math.Min(NC, n - jc);
                int numB = (nc + NR - 1) / NR;
                for (int pc = 0; pc < k; pc += KC)
                {
                    int kc = Math.Min(KC, k - pc);
                    bool first = pc == 0;

                    if (parallel && numB >= 16)
                    {
                        Parallel.For(0, numB, jb =>
                        {
                            int jr = jb * NR;
                            PackBPanelFloat(
                                ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(b), pc * n + jc + jr),
                                n,
                                ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(packB), jr * kc),
                                kc,
                                Math.Min(NR, nc - jr));
                        });
                    }
                    else
                    {
                        ref float rB = ref MemoryMarshal.GetArrayDataReference(b);
                        ref float rPB = ref MemoryMarshal.GetArrayDataReference(packB);
                        for (int jb = 0; jb < numB; jb++)
                        {
                            int jr = jb * NR;
                            PackBPanelFloat(
                                ref Unsafe.Add(ref rB, pc * n + jc + jr),
                                n,
                                ref Unsafe.Add(ref rPB, jr * kc),
                                kc,
                                Math.Min(NR, nc - jr));
                        }
                    }

                    const int ParPanelRows = 24;
                    int parBlocks = (m + ParPanelRows - 1) / ParPanelRows;
                    if (parallel && parBlocks > 1)
                    {
                        Parallel.For(
                            0,
                            parBlocks,
                            () => ArrayPool<float>.Shared.Rent(((ParPanelRows + MR - 1) / MR) * MR * kc),
                            (blk, _, localPackA) =>
                            {
                                Span<float> tmp = stackalloc float[MR * NR];
                                ref float rTmp = ref MemoryMarshal.GetReference(tmp);
                                ref float rA = ref MemoryMarshal.GetArrayDataReference(a);
                                ref float rC = ref MemoryMarshal.GetArrayDataReference(c);
                                ref float rPA = ref MemoryMarshal.GetArrayDataReference(localPackA);
                                ref float rPB = ref MemoryMarshal.GetArrayDataReference(packB);

                                int ic = blk * ParPanelRows;
                                int mc = Math.Min(ParPanelRows, m - ic);
                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    PackAPanelFloat(
                                        ref Unsafe.Add(ref rA, (ic + ir) * k + pc),
                                        k,
                                        ref Unsafe.Add(ref rPA, ir * kc),
                                        kc,
                                        Math.Min(MR, mc - ir));
                                }

                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    int rm = Math.Min(MR, mc - ir);
                                    for (int jr = 0; jr < nc; jr += NR)
                                    {
                                        int rn = Math.Min(NR, nc - jr);
                                        if (rm == MR && rn == NR)
                                        {
                                            Micro6x16Float(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref Unsafe.Add(ref rC, (ic + ir) * n + (jc + jr)),
                                                n, kc, first);
                                        }
                                        else
                                        {
                                            Micro6x16FloatTail(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref rC, ic + ir, jc + jr, n, rm, rn, kc, first, ref rTmp);
                                        }
                                    }
                                }

                                return localPackA;
                            },
                            localPackA => ArrayPool<float>.Shared.Return(localPackA));
                    }
                    else
                    {
                        float[] packA = ArrayPool<float>.Shared.Rent(((Math.Min(MC, m) + MR - 1) / MR) * MR * kc);
                        try
                        {
                            ref float rTmp = ref MemoryMarshal.GetReference(outerTmp);
                            ref float rA = ref MemoryMarshal.GetArrayDataReference(a);
                            ref float rC = ref MemoryMarshal.GetArrayDataReference(c);
                            ref float rPA = ref MemoryMarshal.GetArrayDataReference(packA);
                            ref float rPB = ref MemoryMarshal.GetArrayDataReference(packB);

                            for (int blk = 0; blk < numBlocks; blk++)
                            {
                                int ic = blk * MC;
                                int mc = Math.Min(MC, m - ic);
                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    PackAPanelFloat(
                                        ref Unsafe.Add(ref rA, (ic + ir) * k + pc),
                                        k,
                                        ref Unsafe.Add(ref rPA, ir * kc),
                                        kc,
                                        Math.Min(MR, mc - ir));
                                }

                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    int rm = Math.Min(MR, mc - ir);
                                    for (int jr = 0; jr < nc; jr += NR)
                                    {
                                        int rn = Math.Min(NR, nc - jr);
                                        if (rm == MR && rn == NR)
                                        {
                                            Micro6x16Float(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref Unsafe.Add(ref rC, (ic + ir) * n + (jc + jr)),
                                                n, kc, first);
                                        }
                                        else
                                        {
                                            Micro6x16FloatTail(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref rC, ic + ir, jc + jr, n, rm, rn, kc, first, ref rTmp);
                                        }
                                    }
                                }
                            }
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(packA);
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(packB);
        }
    }

    private static void FloatBlis6x16FullPackBParallel(
        float[] a, float[] b, float[] c, int m, int k, int n, int nPadded, int mr, int nr, int kcStep)
    {
        int numK = (k + kcStep - 1) / kcStep;
        int numB = nPadded / nr;
        int numPanels = (m + mr - 1) / mr;
        float[] packB = ArrayPool<float>.Shared.Rent(checked(k * nPadded));
        try
        {
            Parallel.For(0, numK * numB, idx =>
            {
                int kb = idx / numB;
                int jb = idx % numB;
                int pc = kb * kcStep;
                int kc = Math.Min(kcStep, k - pc);
                int jr = jb * nr;
                int offset = pc * nPadded + jr * kc;
                PackBPanelFloat(
                    ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(b), pc * n + jr),
                    n,
                    ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(packB), offset),
                    kc,
                    Math.Min(nr, n - jr));
            });

            if (numPanels >= 4 || numB < 4)
            {
                Parallel.For(
                    0,
                    numPanels,
                    () => ArrayPool<float>.Shared.Rent(mr * Math.Min(kcStep, k)),
                    (panel, _, localPackA) =>
                    {
                        Span<float> tmp = stackalloc float[6 * 16];
                        ref float rTmp = ref MemoryMarshal.GetReference(tmp);
                        ref float rA = ref MemoryMarshal.GetArrayDataReference(a);
                        ref float rC = ref MemoryMarshal.GetArrayDataReference(c);
                        ref float rPA = ref MemoryMarshal.GetArrayDataReference(localPackA);
                        ref float rPB = ref MemoryMarshal.GetArrayDataReference(packB);

                        int ir = panel * mr;
                        int rm = Math.Min(mr, m - ir);
                        for (int pc = 0; pc < k; pc += kcStep)
                        {
                            int kc = Math.Min(kcStep, k - pc);
                            bool first = pc == 0;
                            PackAPanelFloat(ref Unsafe.Add(ref rA, ir * k + pc), k, ref rPA, kc, rm);
                            int bBase = pc * nPadded;
                            for (int jr = 0; jr < n; jr += nr)
                            {
                                int rn = Math.Min(nr, n - jr);
                                if (rm == mr && rn == nr)
                                {
                                    Micro6x16Float(
                                        ref rPA,
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref Unsafe.Add(ref rC, ir * n + jr),
                                        n, kc, first);
                                }
                                else
                                {
                                    Micro6x16FloatTail(
                                        ref rPA,
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref rC, ir, jr, n, rm, rn, kc, first, ref rTmp);
                                }
                            }
                        }

                        return localPackA;
                    },
                    localPackA => ArrayPool<float>.Shared.Return(localPackA));
            }
            else
            {
                // Tall-and-skinny output (very few rows, many columns): parallelize over column panels.
                float[] packA = ArrayPool<float>.Shared.Rent(checked(numPanels * mr * Math.Min(kcStep, k)));
                try
                {
                    for (int pc = 0; pc < k; pc += kcStep)
                    {
                        int kc = Math.Min(kcStep, k - pc);
                        bool first = pc == 0;
                        ref float rA = ref MemoryMarshal.GetArrayDataReference(a);
                        ref float rPA = ref MemoryMarshal.GetArrayDataReference(packA);
                        for (int ir = 0; ir < m; ir += mr)
                            PackAPanelFloat(ref Unsafe.Add(ref rA, ir * k + pc), k, ref Unsafe.Add(ref rPA, ir * kc), kc, Math.Min(mr, m - ir));

                        int bBase = pc * nPadded;
                        Parallel.For(0, numB, jb =>
                        {
                            Span<float> tmp = stackalloc float[6 * 16];
                            ref float rTmp = ref MemoryMarshal.GetReference(tmp);
                            ref float rC = ref MemoryMarshal.GetArrayDataReference(c);
                            ref float rPALocal = ref MemoryMarshal.GetArrayDataReference(packA);
                            ref float rPB = ref MemoryMarshal.GetArrayDataReference(packB);
                            int jr = jb * nr;
                            int rn = Math.Min(nr, n - jr);
                            for (int ir = 0; ir < m; ir += mr)
                            {
                                int rm = Math.Min(mr, m - ir);
                                if (rm == mr && rn == nr)
                                {
                                    Micro6x16Float(
                                        ref Unsafe.Add(ref rPALocal, ir * kc),
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref Unsafe.Add(ref rC, ir * n + jr),
                                        n, kc, first);
                                }
                                else
                                {
                                    Micro6x16FloatTail(
                                        ref Unsafe.Add(ref rPALocal, ir * kc),
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref rC, ir, jr, n, rm, rn, kc, first, ref rTmp);
                                }
                            }
                        });
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(packA);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(packB);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Micro6x16FloatTail(
        ref float pa, ref float pb, ref float rC, int row, int col, int ldc, int rm, int rn, int kc, bool first, ref float rTmp)
    {
        if (!first)
        {
            for (int r = 0; r < rm; r++)
            {
                ref float cSrc = ref Unsafe.Add(ref rC, (row + r) * ldc + col);
                ref float tDst = ref Unsafe.Add(ref rTmp, r * 16);
                for (int jj = 0; jj < rn; jj++)
                    Unsafe.Add(ref tDst, jj) = Unsafe.Add(ref cSrc, jj);
            }
        }

        Micro6x16Float(ref pa, ref pb, ref rTmp, 16, kc, first);

        for (int r = 0; r < rm; r++)
        {
            ref float cDst = ref Unsafe.Add(ref rC, (row + r) * ldc + col);
            ref float tSrc = ref Unsafe.Add(ref rTmp, r * 16);
            for (int jj = 0; jj < rn; jj++)
                Unsafe.Add(ref cDst, jj) = Unsafe.Add(ref tSrc, jj);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackBPanelFloat(ref float b, int ldb, ref float dst, int kc, int cols)
    {
        const int NR = 16;
        if (cols == NR)
        {
            for (int p = 0; p < kc; p++)
            {
                ref float src = ref Unsafe.Add(ref b, p * ldb);
                Vector256.LoadUnsafe(ref src).StoreUnsafe(ref dst);
                Vector256.LoadUnsafe(ref src, 8).StoreUnsafe(ref dst, 8);
                dst = ref Unsafe.Add(ref dst, NR);
            }
        }
        else
        {
            for (int p = 0; p < kc; p++)
            {
                ref float src = ref Unsafe.Add(ref b, p * ldb);
                for (int jj = 0; jj < cols; jj++)
                    Unsafe.Add(ref dst, jj) = Unsafe.Add(ref src, jj);
                for (int jj = cols; jj < NR; jj++)
                    Unsafe.Add(ref dst, jj) = 0f;
                dst = ref Unsafe.Add(ref dst, NR);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackAPanelFloat(ref float a, int lda, ref float dst, int kc, int rows)
    {
        const int MR = 6;
        if (rows == MR)
        {
            for (int p = 0; p < kc; p++)
            {
                ref float src = ref Unsafe.Add(ref a, p);
                Unsafe.Add(ref dst, 0) = src;
                Unsafe.Add(ref dst, 1) = Unsafe.Add(ref src, lda);
                Unsafe.Add(ref dst, 2) = Unsafe.Add(ref src, 2 * lda);
                Unsafe.Add(ref dst, 3) = Unsafe.Add(ref src, 3 * lda);
                Unsafe.Add(ref dst, 4) = Unsafe.Add(ref src, 4 * lda);
                Unsafe.Add(ref dst, 5) = Unsafe.Add(ref src, 5 * lda);
                dst = ref Unsafe.Add(ref dst, MR);
            }
        }
        else
        {
            for (int p = 0; p < kc; p++)
            {
                ref float src = ref Unsafe.Add(ref a, p);
                for (int ii = 0; ii < rows; ii++)
                    Unsafe.Add(ref dst, ii) = Unsafe.Add(ref src, ii * lda);
                for (int ii = rows; ii < MR; ii++)
                    Unsafe.Add(ref dst, ii) = 0f;
                dst = ref Unsafe.Add(ref dst, MR);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Micro6x16Float(ref float pa, ref float pb, ref float c, int ldc, int k, bool first)
    {
        Vector256<float> c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (first)
        {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = Vector256<float>.Zero;
        }
        else
        {
            c00 = Vector256.LoadUnsafe(ref c);
            c01 = Vector256.LoadUnsafe(ref c, 8);
            c10 = Vector256.LoadUnsafe(ref c, (nuint)ldc);
            c11 = Vector256.LoadUnsafe(ref c, (nuint)(ldc + 8));
            c20 = Vector256.LoadUnsafe(ref c, (nuint)(2 * ldc));
            c21 = Vector256.LoadUnsafe(ref c, (nuint)(2 * ldc + 8));
            c30 = Vector256.LoadUnsafe(ref c, (nuint)(3 * ldc));
            c31 = Vector256.LoadUnsafe(ref c, (nuint)(3 * ldc + 8));
            c40 = Vector256.LoadUnsafe(ref c, (nuint)(4 * ldc));
            c41 = Vector256.LoadUnsafe(ref c, (nuint)(4 * ldc + 8));
            c50 = Vector256.LoadUnsafe(ref c, (nuint)(5 * ldc));
            c51 = Vector256.LoadUnsafe(ref c, (nuint)(5 * ldc + 8));
        }

        int p = 0;
        for (; p <= k - 4; p += 4)
        {
            Vector256<float> b0, b1, av;
            b0 = Vector256.LoadUnsafe(ref pb);
            b1 = Vector256.LoadUnsafe(ref pb, 8);
            av = Vector256.Create(Unsafe.Add(ref pa, 0)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 1)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 2)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 3)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 4)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 5)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            b0 = Vector256.LoadUnsafe(ref pb, 16);
            b1 = Vector256.LoadUnsafe(ref pb, 24);
            av = Vector256.Create(Unsafe.Add(ref pa, 6)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 7)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 8)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 9)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 10)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 11)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            b0 = Vector256.LoadUnsafe(ref pb, 32);
            b1 = Vector256.LoadUnsafe(ref pb, 40);
            av = Vector256.Create(Unsafe.Add(ref pa, 12)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 13)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 14)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 15)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 16)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 17)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            b0 = Vector256.LoadUnsafe(ref pb, 48);
            b1 = Vector256.LoadUnsafe(ref pb, 56);
            av = Vector256.Create(Unsafe.Add(ref pa, 18)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 19)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 20)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 21)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 22)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 23)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            pa = ref Unsafe.Add(ref pa, 24);
            pb = ref Unsafe.Add(ref pb, 64);
        }

        for (; p < k; p++)
        {
            var b0 = Vector256.LoadUnsafe(ref pb);
            var b1 = Vector256.LoadUnsafe(ref pb, 8);
            var av = Vector256.Create(Unsafe.Add(ref pa, 0)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 1)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 2)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 3)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 4)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 5)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);
            pa = ref Unsafe.Add(ref pa, 6);
            pb = ref Unsafe.Add(ref pb, 16);
        }

        c00.StoreUnsafe(ref c);
        c01.StoreUnsafe(ref c, 8);
        c10.StoreUnsafe(ref c, (nuint)ldc);
        c11.StoreUnsafe(ref c, (nuint)(ldc + 8));
        c20.StoreUnsafe(ref c, (nuint)(2 * ldc));
        c21.StoreUnsafe(ref c, (nuint)(2 * ldc + 8));
        c30.StoreUnsafe(ref c, (nuint)(3 * ldc));
        c31.StoreUnsafe(ref c, (nuint)(3 * ldc + 8));
        c40.StoreUnsafe(ref c, (nuint)(4 * ldc));
        c41.StoreUnsafe(ref c, (nuint)(4 * ldc + 8));
        c50.StoreUnsafe(ref c, (nuint)(5 * ldc));
        c51.StoreUnsafe(ref c, (nuint)(5 * ldc + 8));
    }

    // -------------------------------------------------------------------------
    // DOUBLE (AVX2 + FMA BLIS 6x8, unpacked 4x8 small fast path, portable fallback)
    // -------------------------------------------------------------------------

    private static double[] MultiplyDouble(double[] a, double[] b, int m, int k, int n)
    {
        double[] c = GC.AllocateUninitializedArray<double>(checked(m * n));

        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            MultiplyVectorizedOverwrite(a, b, c, m, k, n);
            return c;
        }

        if (m == 1)
        {
            DoubleRowVectorByMatrix(a, b, c, k, n);
            return c;
        }

        if (n == 1)
        {
            DoubleMatrixByColVector(a, b, c, m, k);
            return c;
        }

        if (m <= 48 && k <= 48 && n <= 48)
        {
            DoubleUnpacked4x8(a, b, c, m, k, n);
            return c;
        }

        bool useParallel = Environment.ProcessorCount > 1 &&
                           (m >= 12 || n >= 16) &&
                           2L * m * k * n >= DoubleParallelThresholdFlops;

        DoubleBlis6x8(a, b, c, m, k, n, useParallel);
        return c;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DoubleRowVectorByMatrix(double[] a, double[] b, double[] c, int k, int n)
    {
        ref double rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref double rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref double rC = ref MemoryMarshal.GetArrayDataReference(c);

        double a0 = rA;
        var a0Vec = Vector256.Create(a0);
        int j = 0;
        for (; j <= n - 16; j += 16)
        {
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)(j + 4))).StoreUnsafe(ref rC, (nuint)(j + 4));
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)(j + 8))).StoreUnsafe(ref rC, (nuint)(j + 8));
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)(j + 12))).StoreUnsafe(ref rC, (nuint)(j + 12));
        }
        for (; j <= n - 4; j += 4)
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
        for (; j < n; j++)
            Unsafe.Add(ref rC, j) = a0 * Unsafe.Add(ref rB, j);

        for (int p = 1; p < k; p++)
        {
            double ap = Unsafe.Add(ref rA, p);
            var apVec = Vector256.Create(ap);
            ref double bRow = ref Unsafe.Add(ref rB, p * n);
            j = 0;
            for (; j <= n - 16; j += 16)
            {
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)j), Vector256.LoadUnsafe(ref rC, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)(j + 4)), Vector256.LoadUnsafe(ref rC, (nuint)(j + 4))).StoreUnsafe(ref rC, (nuint)(j + 4));
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)(j + 8)), Vector256.LoadUnsafe(ref rC, (nuint)(j + 8))).StoreUnsafe(ref rC, (nuint)(j + 8));
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)(j + 12)), Vector256.LoadUnsafe(ref rC, (nuint)(j + 12))).StoreUnsafe(ref rC, (nuint)(j + 12));
            }
            for (; j <= n - 4; j += 4)
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)j), Vector256.LoadUnsafe(ref rC, (nuint)j)).StoreUnsafe(ref rC, (nuint)j);
            for (; j < n; j++)
                Unsafe.Add(ref rC, j) = Math.FusedMultiplyAdd(ap, Unsafe.Add(ref bRow, j), Unsafe.Add(ref rC, j));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DoubleMatrixByColVector(double[] a, double[] b, double[] c, int m, int k)
    {
        ref double rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref double rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref double rC = ref MemoryMarshal.GetArrayDataReference(c);

        for (int i = 0; i < m; i++)
        {
            ref double aRow = ref Unsafe.Add(ref rA, i * k);
            var acc0 = Vector256<double>.Zero;
            var acc1 = Vector256<double>.Zero;
            int p = 0;
            for (; p <= k - 8; p += 8)
            {
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRow, (nuint)p), Vector256.LoadUnsafe(ref rB, (nuint)p), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRow, (nuint)(p + 4)), Vector256.LoadUnsafe(ref rB, (nuint)(p + 4)), acc1);
            }
            acc0 += acc1;
            for (; p <= k - 4; p += 4)
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRow, (nuint)p), Vector256.LoadUnsafe(ref rB, (nuint)p), acc0);
            double sum = Vector256.Sum(acc0);
            for (; p < k; p++)
                sum = Math.FusedMultiplyAdd(Unsafe.Add(ref aRow, p), Unsafe.Add(ref rB, p), sum);
            Unsafe.Add(ref rC, i) = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DoubleUnpacked4x8(double[] a, double[] b, double[] c, int m, int k, int n)
    {
        ref double rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref double rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref double rC = ref MemoryMarshal.GetArrayDataReference(c);

        int i = 0;
        for (; i <= m - 4; i += 4)
        {
            int j = 0;
            for (; j <= n - 8; j += 8)
            {
                var c00 = Vector256<double>.Zero;
                var c01 = Vector256<double>.Zero;
                var c10 = Vector256<double>.Zero;
                var c11 = Vector256<double>.Zero;
                var c20 = Vector256<double>.Zero;
                var c21 = Vector256<double>.Zero;
                var c30 = Vector256<double>.Zero;
                var c31 = Vector256<double>.Zero;

                ref double a0 = ref Unsafe.Add(ref rA, i * k);
                ref double bPtr = ref Unsafe.Add(ref rB, j);

                for (int p = 0; p < k; p++)
                {
                    var b0 = Vector256.LoadUnsafe(ref bPtr);
                    var b1 = Vector256.LoadUnsafe(ref bPtr, 4);
                    var av0 = Vector256.Create(Unsafe.Add(ref a0, p));
                    c00 = Fma.MultiplyAdd(av0, b0, c00);
                    c01 = Fma.MultiplyAdd(av0, b1, c01);
                    var av1 = Vector256.Create(Unsafe.Add(ref a0, k + p));
                    c10 = Fma.MultiplyAdd(av1, b0, c10);
                    c11 = Fma.MultiplyAdd(av1, b1, c11);
                    var av2 = Vector256.Create(Unsafe.Add(ref a0, 2 * k + p));
                    c20 = Fma.MultiplyAdd(av2, b0, c20);
                    c21 = Fma.MultiplyAdd(av2, b1, c21);
                    var av3 = Vector256.Create(Unsafe.Add(ref a0, 3 * k + p));
                    c30 = Fma.MultiplyAdd(av3, b0, c30);
                    c31 = Fma.MultiplyAdd(av3, b1, c31);
                    bPtr = ref Unsafe.Add(ref bPtr, n);
                }

                ref double cPtr = ref Unsafe.Add(ref rC, i * n + j);
                c00.StoreUnsafe(ref cPtr);
                c01.StoreUnsafe(ref cPtr, 4);
                c10.StoreUnsafe(ref cPtr, (nuint)n);
                c11.StoreUnsafe(ref cPtr, (nuint)(n + 4));
                c20.StoreUnsafe(ref cPtr, (nuint)(2 * n));
                c21.StoreUnsafe(ref cPtr, (nuint)(2 * n + 4));
                c30.StoreUnsafe(ref cPtr, (nuint)(3 * n));
                c31.StoreUnsafe(ref cPtr, (nuint)(3 * n + 4));
            }

            if (j < n)
            {
                for (int r = i; r < i + 4; r++)
                    DoubleIkjRowTail(ref rA, ref rB, ref rC, r, k, n, j);
            }
        }

        for (; i < m; i++)
            DoubleIkjRowTail(ref rA, ref rB, ref rC, i, k, n, 0);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DoubleIkjRowTail(ref double rA, ref double rB, ref double rC, int row, int k, int n, int jStart)
    {
        ref double aRow = ref Unsafe.Add(ref rA, row * k);
        ref double cRow = ref Unsafe.Add(ref rC, row * n);

        double a0 = aRow;
        var a0Vec = Vector256.Create(a0);
        int j = jStart;
        for (; j <= n - 4; j += 4)
            (a0Vec * Vector256.LoadUnsafe(ref rB, (nuint)j)).StoreUnsafe(ref cRow, (nuint)j);
        for (; j < n; j++)
            Unsafe.Add(ref cRow, j) = a0 * Unsafe.Add(ref rB, j);

        for (int p = 1; p < k; p++)
        {
            double ap = Unsafe.Add(ref aRow, p);
            var apVec = Vector256.Create(ap);
            ref double bRow = ref Unsafe.Add(ref rB, p * n);
            j = jStart;
            for (; j <= n - 4; j += 4)
                Fma.MultiplyAdd(apVec, Vector256.LoadUnsafe(ref bRow, (nuint)j), Vector256.LoadUnsafe(ref cRow, (nuint)j)).StoreUnsafe(ref cRow, (nuint)j);
            for (; j < n; j++)
                Unsafe.Add(ref cRow, j) = Math.FusedMultiplyAdd(ap, Unsafe.Add(ref bRow, j), Unsafe.Add(ref cRow, j));
        }
    }

    private static void DoubleBlis6x8(double[] a, double[] b, double[] c, int m, int k, int n, bool parallel)
    {
        const int MR = 6;
        const int NR = 8;
        const int KC = 256;
        const int NC = 1024;
        const int MC = 120;

        int nPadded = ((n + NR - 1) / NR) * NR;
        if (parallel && (long)k * nPadded * sizeof(double) <= MaxFullPackBBytes)
        {
            DoubleBlis6x8FullPackBParallel(a, b, c, m, k, n, nPadded, MR, NR, KC);
            return;
        }

        int ncMax = Math.Min(NC, nPadded);
        int kcMax = Math.Min(KC, k);
        int numBlocks = (m + MC - 1) / MC;
        Span<double> outerTmp = stackalloc double[MR * NR];
        double[] packB = ArrayPool<double>.Shared.Rent(checked(kcMax * ncMax));
        try
        {
            for (int jc = 0; jc < n; jc += NC)
            {
                int nc = Math.Min(NC, n - jc);
                int numB = (nc + NR - 1) / NR;
                for (int pc = 0; pc < k; pc += KC)
                {
                    int kc = Math.Min(KC, k - pc);
                    bool first = pc == 0;

                    if (parallel && numB >= 16)
                    {
                        Parallel.For(0, numB, jb =>
                        {
                            int jr = jb * NR;
                            PackBPanelDouble(
                                ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(b), pc * n + jc + jr),
                                n,
                                ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(packB), jr * kc),
                                kc,
                                Math.Min(NR, nc - jr));
                        });
                    }
                    else
                    {
                        ref double rB = ref MemoryMarshal.GetArrayDataReference(b);
                        ref double rPB = ref MemoryMarshal.GetArrayDataReference(packB);
                        for (int jb = 0; jb < numB; jb++)
                        {
                            int jr = jb * NR;
                            PackBPanelDouble(
                                ref Unsafe.Add(ref rB, pc * n + jc + jr),
                                n,
                                ref Unsafe.Add(ref rPB, jr * kc),
                                kc,
                                Math.Min(NR, nc - jr));
                        }
                    }

                    const int ParPanelRows = 24;
                    int parBlocks = (m + ParPanelRows - 1) / ParPanelRows;
                    if (parallel && parBlocks > 1)
                    {
                        Parallel.For(
                            0,
                            parBlocks,
                            () => ArrayPool<double>.Shared.Rent(((ParPanelRows + MR - 1) / MR) * MR * kc),
                            (blk, _, localPackA) =>
                            {
                                Span<double> tmp = stackalloc double[MR * NR];
                                ref double rTmp = ref MemoryMarshal.GetReference(tmp);
                                ref double rA = ref MemoryMarshal.GetArrayDataReference(a);
                                ref double rC = ref MemoryMarshal.GetArrayDataReference(c);
                                ref double rPA = ref MemoryMarshal.GetArrayDataReference(localPackA);
                                ref double rPB = ref MemoryMarshal.GetArrayDataReference(packB);

                                int ic = blk * ParPanelRows;
                                int mc = Math.Min(ParPanelRows, m - ic);
                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    PackAPanelDouble(
                                        ref Unsafe.Add(ref rA, (ic + ir) * k + pc),
                                        k,
                                        ref Unsafe.Add(ref rPA, ir * kc),
                                        kc,
                                        Math.Min(MR, mc - ir));
                                }

                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    int rm = Math.Min(MR, mc - ir);
                                    for (int jr = 0; jr < nc; jr += NR)
                                    {
                                        int rn = Math.Min(NR, nc - jr);
                                        if (rm == MR && rn == NR)
                                        {
                                            Micro6x8Double(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref Unsafe.Add(ref rC, (ic + ir) * n + (jc + jr)),
                                                n, kc, first);
                                        }
                                        else
                                        {
                                            Micro6x8DoubleTail(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref rC, ic + ir, jc + jr, n, rm, rn, kc, first, ref rTmp);
                                        }
                                    }
                                }

                                return localPackA;
                            },
                            localPackA => ArrayPool<double>.Shared.Return(localPackA));
                    }
                    else
                    {
                        double[] packA = ArrayPool<double>.Shared.Rent(((Math.Min(MC, m) + MR - 1) / MR) * MR * kc);
                        try
                        {
                            ref double rTmp = ref MemoryMarshal.GetReference(outerTmp);
                            ref double rA = ref MemoryMarshal.GetArrayDataReference(a);
                            ref double rC = ref MemoryMarshal.GetArrayDataReference(c);
                            ref double rPA = ref MemoryMarshal.GetArrayDataReference(packA);
                            ref double rPB = ref MemoryMarshal.GetArrayDataReference(packB);

                            for (int blk = 0; blk < numBlocks; blk++)
                            {
                                int ic = blk * MC;
                                int mc = Math.Min(MC, m - ic);
                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    PackAPanelDouble(
                                        ref Unsafe.Add(ref rA, (ic + ir) * k + pc),
                                        k,
                                        ref Unsafe.Add(ref rPA, ir * kc),
                                        kc,
                                        Math.Min(MR, mc - ir));
                                }

                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    int rm = Math.Min(MR, mc - ir);
                                    for (int jr = 0; jr < nc; jr += NR)
                                    {
                                        int rn = Math.Min(NR, nc - jr);
                                        if (rm == MR && rn == NR)
                                        {
                                            Micro6x8Double(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref Unsafe.Add(ref rC, (ic + ir) * n + (jc + jr)),
                                                n, kc, first);
                                        }
                                        else
                                        {
                                            Micro6x8DoubleTail(
                                                ref Unsafe.Add(ref rPA, ir * kc),
                                                ref Unsafe.Add(ref rPB, jr * kc),
                                                ref rC, ic + ir, jc + jr, n, rm, rn, kc, first, ref rTmp);
                                        }
                                    }
                                }
                            }
                        }
                        finally
                        {
                            ArrayPool<double>.Shared.Return(packA);
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(packB);
        }
    }

    private static void DoubleBlis6x8FullPackBParallel(
        double[] a, double[] b, double[] c, int m, int k, int n, int nPadded, int mr, int nr, int kcStep)
    {
        int numK = (k + kcStep - 1) / kcStep;
        int numB = nPadded / nr;
        int numPanels = (m + mr - 1) / mr;
        double[] packB = ArrayPool<double>.Shared.Rent(checked(k * nPadded));
        try
        {
            Parallel.For(0, numK * numB, idx =>
            {
                int kb = idx / numB;
                int jb = idx % numB;
                int pc = kb * kcStep;
                int kc = Math.Min(kcStep, k - pc);
                int jr = jb * nr;
                int offset = pc * nPadded + jr * kc;
                PackBPanelDouble(
                    ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(b), pc * n + jr),
                    n,
                    ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(packB), offset),
                    kc,
                    Math.Min(nr, n - jr));
            });

            if (numPanels >= 4 || numB < 4)
            {
                Parallel.For(
                    0,
                    numPanels,
                    () => ArrayPool<double>.Shared.Rent(mr * Math.Min(kcStep, k)),
                    (panel, _, localPackA) =>
                    {
                        Span<double> tmp = stackalloc double[6 * 8];
                        ref double rTmp = ref MemoryMarshal.GetReference(tmp);
                        ref double rA = ref MemoryMarshal.GetArrayDataReference(a);
                        ref double rC = ref MemoryMarshal.GetArrayDataReference(c);
                        ref double rPA = ref MemoryMarshal.GetArrayDataReference(localPackA);
                        ref double rPB = ref MemoryMarshal.GetArrayDataReference(packB);

                        int ir = panel * mr;
                        int rm = Math.Min(mr, m - ir);
                        for (int pc = 0; pc < k; pc += kcStep)
                        {
                            int kc = Math.Min(kcStep, k - pc);
                            bool first = pc == 0;
                            PackAPanelDouble(ref Unsafe.Add(ref rA, ir * k + pc), k, ref rPA, kc, rm);
                            int bBase = pc * nPadded;
                            for (int jr = 0; jr < n; jr += nr)
                            {
                                int rn = Math.Min(nr, n - jr);
                                if (rm == mr && rn == nr)
                                {
                                    Micro6x8Double(
                                        ref rPA,
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref Unsafe.Add(ref rC, ir * n + jr),
                                        n, kc, first);
                                }
                                else
                                {
                                    Micro6x8DoubleTail(
                                        ref rPA,
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref rC, ir, jr, n, rm, rn, kc, first, ref rTmp);
                                }
                            }
                        }

                        return localPackA;
                    },
                    localPackA => ArrayPool<double>.Shared.Return(localPackA));
            }
            else
            {
                double[] packA = ArrayPool<double>.Shared.Rent(checked(numPanels * mr * Math.Min(kcStep, k)));
                try
                {
                    for (int pc = 0; pc < k; pc += kcStep)
                    {
                        int kc = Math.Min(kcStep, k - pc);
                        bool first = pc == 0;
                        ref double rA = ref MemoryMarshal.GetArrayDataReference(a);
                        ref double rPA = ref MemoryMarshal.GetArrayDataReference(packA);
                        for (int ir = 0; ir < m; ir += mr)
                            PackAPanelDouble(ref Unsafe.Add(ref rA, ir * k + pc), k, ref Unsafe.Add(ref rPA, ir * kc), kc, Math.Min(mr, m - ir));

                        int bBase = pc * nPadded;
                        Parallel.For(0, numB, jb =>
                        {
                            Span<double> tmp = stackalloc double[6 * 8];
                            ref double rTmp = ref MemoryMarshal.GetReference(tmp);
                            ref double rC = ref MemoryMarshal.GetArrayDataReference(c);
                            ref double rPALocal = ref MemoryMarshal.GetArrayDataReference(packA);
                            ref double rPB = ref MemoryMarshal.GetArrayDataReference(packB);
                            int jr = jb * nr;
                            int rn = Math.Min(nr, n - jr);
                            for (int ir = 0; ir < m; ir += mr)
                            {
                                int rm = Math.Min(mr, m - ir);
                                if (rm == mr && rn == nr)
                                {
                                    Micro6x8Double(
                                        ref Unsafe.Add(ref rPALocal, ir * kc),
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref Unsafe.Add(ref rC, ir * n + jr),
                                        n, kc, first);
                                }
                                else
                                {
                                    Micro6x8DoubleTail(
                                        ref Unsafe.Add(ref rPALocal, ir * kc),
                                        ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                        ref rC, ir, jr, n, rm, rn, kc, first, ref rTmp);
                                }
                            }
                        });
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(packA);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(packB);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Micro6x8DoubleTail(
        ref double pa, ref double pb, ref double rC, int row, int col, int ldc, int rm, int rn, int kc, bool first, ref double rTmp)
    {
        if (!first)
        {
            for (int r = 0; r < rm; r++)
            {
                ref double cSrc = ref Unsafe.Add(ref rC, (row + r) * ldc + col);
                ref double tDst = ref Unsafe.Add(ref rTmp, r * 8);
                for (int jj = 0; jj < rn; jj++)
                    Unsafe.Add(ref tDst, jj) = Unsafe.Add(ref cSrc, jj);
            }
        }

        Micro6x8Double(ref pa, ref pb, ref rTmp, 8, kc, first);

        for (int r = 0; r < rm; r++)
        {
            ref double cDst = ref Unsafe.Add(ref rC, (row + r) * ldc + col);
            ref double tSrc = ref Unsafe.Add(ref rTmp, r * 8);
            for (int jj = 0; jj < rn; jj++)
                Unsafe.Add(ref cDst, jj) = Unsafe.Add(ref tSrc, jj);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackBPanelDouble(ref double b, int ldb, ref double dst, int kc, int cols)
    {
        const int NR = 8;
        if (cols == NR)
        {
            for (int p = 0; p < kc; p++)
            {
                ref double src = ref Unsafe.Add(ref b, p * ldb);
                Vector256.LoadUnsafe(ref src).StoreUnsafe(ref dst);
                Vector256.LoadUnsafe(ref src, 4).StoreUnsafe(ref dst, 4);
                dst = ref Unsafe.Add(ref dst, NR);
            }
        }
        else
        {
            for (int p = 0; p < kc; p++)
            {
                ref double src = ref Unsafe.Add(ref b, p * ldb);
                for (int jj = 0; jj < cols; jj++)
                    Unsafe.Add(ref dst, jj) = Unsafe.Add(ref src, jj);
                for (int jj = cols; jj < NR; jj++)
                    Unsafe.Add(ref dst, jj) = 0d;
                dst = ref Unsafe.Add(ref dst, NR);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackAPanelDouble(ref double a, int lda, ref double dst, int kc, int rows)
    {
        const int MR = 6;
        if (rows == MR)
        {
            for (int p = 0; p < kc; p++)
            {
                ref double src = ref Unsafe.Add(ref a, p);
                Unsafe.Add(ref dst, 0) = src;
                Unsafe.Add(ref dst, 1) = Unsafe.Add(ref src, lda);
                Unsafe.Add(ref dst, 2) = Unsafe.Add(ref src, 2 * lda);
                Unsafe.Add(ref dst, 3) = Unsafe.Add(ref src, 3 * lda);
                Unsafe.Add(ref dst, 4) = Unsafe.Add(ref src, 4 * lda);
                Unsafe.Add(ref dst, 5) = Unsafe.Add(ref src, 5 * lda);
                dst = ref Unsafe.Add(ref dst, MR);
            }
        }
        else
        {
            for (int p = 0; p < kc; p++)
            {
                ref double src = ref Unsafe.Add(ref a, p);
                for (int ii = 0; ii < rows; ii++)
                    Unsafe.Add(ref dst, ii) = Unsafe.Add(ref src, ii * lda);
                for (int ii = rows; ii < MR; ii++)
                    Unsafe.Add(ref dst, ii) = 0d;
                dst = ref Unsafe.Add(ref dst, MR);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Micro6x8Double(ref double pa, ref double pb, ref double c, int ldc, int k, bool first)
    {
        Vector256<double> c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (first)
        {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = Vector256<double>.Zero;
        }
        else
        {
            c00 = Vector256.LoadUnsafe(ref c);
            c01 = Vector256.LoadUnsafe(ref c, 4);
            c10 = Vector256.LoadUnsafe(ref c, (nuint)ldc);
            c11 = Vector256.LoadUnsafe(ref c, (nuint)(ldc + 4));
            c20 = Vector256.LoadUnsafe(ref c, (nuint)(2 * ldc));
            c21 = Vector256.LoadUnsafe(ref c, (nuint)(2 * ldc + 4));
            c30 = Vector256.LoadUnsafe(ref c, (nuint)(3 * ldc));
            c31 = Vector256.LoadUnsafe(ref c, (nuint)(3 * ldc + 4));
            c40 = Vector256.LoadUnsafe(ref c, (nuint)(4 * ldc));
            c41 = Vector256.LoadUnsafe(ref c, (nuint)(4 * ldc + 4));
            c50 = Vector256.LoadUnsafe(ref c, (nuint)(5 * ldc));
            c51 = Vector256.LoadUnsafe(ref c, (nuint)(5 * ldc + 4));
        }

        int p = 0;
        for (; p <= k - 4; p += 4)
        {
            Vector256<double> b0, b1, av;
            b0 = Vector256.LoadUnsafe(ref pb);
            b1 = Vector256.LoadUnsafe(ref pb, 4);
            av = Vector256.Create(Unsafe.Add(ref pa, 0)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 1)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 2)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 3)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 4)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 5)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            b0 = Vector256.LoadUnsafe(ref pb, 8);
            b1 = Vector256.LoadUnsafe(ref pb, 12);
            av = Vector256.Create(Unsafe.Add(ref pa, 6)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 7)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 8)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 9)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 10)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 11)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            b0 = Vector256.LoadUnsafe(ref pb, 16);
            b1 = Vector256.LoadUnsafe(ref pb, 20);
            av = Vector256.Create(Unsafe.Add(ref pa, 12)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 13)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 14)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 15)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 16)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 17)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            b0 = Vector256.LoadUnsafe(ref pb, 24);
            b1 = Vector256.LoadUnsafe(ref pb, 28);
            av = Vector256.Create(Unsafe.Add(ref pa, 18)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 19)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 20)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 21)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 22)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 23)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);

            pa = ref Unsafe.Add(ref pa, 24);
            pb = ref Unsafe.Add(ref pb, 32);
        }

        for (; p < k; p++)
        {
            var b0 = Vector256.LoadUnsafe(ref pb);
            var b1 = Vector256.LoadUnsafe(ref pb, 4);
            var av = Vector256.Create(Unsafe.Add(ref pa, 0)); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
            av = Vector256.Create(Unsafe.Add(ref pa, 1)); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
            av = Vector256.Create(Unsafe.Add(ref pa, 2)); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
            av = Vector256.Create(Unsafe.Add(ref pa, 3)); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
            av = Vector256.Create(Unsafe.Add(ref pa, 4)); c40 = Fma.MultiplyAdd(av, b0, c40); c41 = Fma.MultiplyAdd(av, b1, c41);
            av = Vector256.Create(Unsafe.Add(ref pa, 5)); c50 = Fma.MultiplyAdd(av, b0, c50); c51 = Fma.MultiplyAdd(av, b1, c51);
            pa = ref Unsafe.Add(ref pa, 6);
            pb = ref Unsafe.Add(ref pb, 8);
        }

        c00.StoreUnsafe(ref c);
        c01.StoreUnsafe(ref c, 4);
        c10.StoreUnsafe(ref c, (nuint)ldc);
        c11.StoreUnsafe(ref c, (nuint)(ldc + 4));
        c20.StoreUnsafe(ref c, (nuint)(2 * ldc));
        c21.StoreUnsafe(ref c, (nuint)(2 * ldc + 4));
        c30.StoreUnsafe(ref c, (nuint)(3 * ldc));
        c31.StoreUnsafe(ref c, (nuint)(3 * ldc + 4));
        c40.StoreUnsafe(ref c, (nuint)(4 * ldc));
        c41.StoreUnsafe(ref c, (nuint)(4 * ldc + 4));
        c50.StoreUnsafe(ref c, (nuint)(5 * ldc));
        c51.StoreUnsafe(ref c, (nuint)(5 * ldc + 4));
    }

    // -------------------------------------------------------------------------
    // INT32 / UINT32 (AVX2 BLIS 6x16, portable fallback)
    // -------------------------------------------------------------------------

    private static int[] MultiplyInt32(int[] a, int[] b, int m, int k, int n)
    {
        int[] c = GC.AllocateUninitializedArray<int>(checked(m * n));

        if (!Avx2.IsSupported)
        {
            MultiplyVectorizedOverwrite(a, b, c, m, k, n);
            return c;
        }

        if (m == 1 || n == 1 || (m <= 32 && k <= 32 && n <= 32))
        {
            MultiplyVectorizedOverwrite(a, b, c, m, k, n);
            return c;
        }

        bool useParallel = Environment.ProcessorCount > 1 &&
                           (m >= 12 || n >= 32) &&
                           2L * m * k * n >= IntParallelThresholdFlops;

        Int32Blis6x16(a, b, c, m, k, n, useParallel);
        return c;
    }

    private static void Int32Blis6x16(int[] a, int[] b, int[] c, int m, int k, int n, bool parallel)
    {
        const int MR = 6;
        const int NR = 16;
        const int KC = 256;
        const int NC = 2048;
        const int MC = 192;

        int nPadded = ((n + NR - 1) / NR) * NR;
        if (parallel && (long)k * nPadded * sizeof(int) <= MaxFullPackBBytes)
        {
            int numK = (k + KC - 1) / KC;
            int numB = nPadded / NR;
            int numPanels = (m + MR - 1) / MR;
            int[] packBFull = ArrayPool<int>.Shared.Rent(checked(k * nPadded));
            try
            {
                Parallel.For(0, numK * numB, idx =>
                {
                    int kb = idx / numB;
                    int jb = idx % numB;
                    int pc = kb * KC;
                    int kc = Math.Min(KC, k - pc);
                    int jr = jb * NR;
                    int offset = pc * nPadded + jr * kc;
                    PackBPanelInt32(
                        ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(b), pc * n + jr),
                        n,
                        ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(packBFull), offset),
                        kc,
                        Math.Min(NR, n - jr));
                });

                if (numPanels >= 4 || numB < 4)
                {
                    Parallel.For(
                        0,
                        numPanels,
                        () => ArrayPool<int>.Shared.Rent(MR * Math.Min(KC, k)),
                        (panel, _, localPackA) =>
                        {
                            Span<int> tmp = stackalloc int[MR * NR];
                            ref int rTmp = ref MemoryMarshal.GetReference(tmp);
                            ref int rA = ref MemoryMarshal.GetArrayDataReference(a);
                            ref int rC = ref MemoryMarshal.GetArrayDataReference(c);
                            ref int rPA = ref MemoryMarshal.GetArrayDataReference(localPackA);
                            ref int rPB = ref MemoryMarshal.GetArrayDataReference(packBFull);

                            int ir = panel * MR;
                            int rm = Math.Min(MR, m - ir);
                            for (int pc = 0; pc < k; pc += KC)
                            {
                                int kc = Math.Min(KC, k - pc);
                                bool first = pc == 0;
                                PackAPanelInt32(ref Unsafe.Add(ref rA, ir * k + pc), k, ref rPA, kc, rm);
                                int bBase = pc * nPadded;
                                for (int jr = 0; jr < n; jr += NR)
                                {
                                    int rn = Math.Min(NR, n - jr);
                                    if (rm == MR && rn == NR)
                                    {
                                        Micro6x16Int32(
                                            ref rPA,
                                            ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                            ref Unsafe.Add(ref rC, ir * n + jr),
                                            n, kc, first);
                                    }
                                    else
                                    {
                                        Micro6x16Int32Tail(
                                            ref rPA,
                                            ref Unsafe.Add(ref rPB, bBase + jr * kc),
                                            ref rC, ir, jr, n, rm, rn, kc, first, ref rTmp);
                                    }
                                }
                            }

                            return localPackA;
                        },
                        localPackA => ArrayPool<int>.Shared.Return(localPackA));
                    return;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(packBFull);
            }
        }

        int ncMax = Math.Min(NC, nPadded);
        int kcMax = Math.Min(KC, k);
        int numBlocks = (m + MC - 1) / MC;
        Span<int> outerTmp = stackalloc int[MR * NR];
        int[] packB = ArrayPool<int>.Shared.Rent(checked(kcMax * ncMax));
        try
        {
            for (int jc = 0; jc < n; jc += NC)
            {
                int nc = Math.Min(NC, n - jc);
                int numB = (nc + NR - 1) / NR;
                for (int pc = 0; pc < k; pc += KC)
                {
                    int kc = Math.Min(KC, k - pc);
                    bool first = pc == 0;
                    ref int rB = ref MemoryMarshal.GetArrayDataReference(b);
                    ref int rPB = ref MemoryMarshal.GetArrayDataReference(packB);
                    for (int jb = 0; jb < numB; jb++)
                    {
                        int jr = jb * NR;
                        PackBPanelInt32(
                            ref Unsafe.Add(ref rB, pc * n + jc + jr),
                            n,
                            ref Unsafe.Add(ref rPB, jr * kc),
                            kc,
                            Math.Min(NR, nc - jr));
                    }

                    const int ParPanelRows = 24;
                    int parBlocks = (m + ParPanelRows - 1) / ParPanelRows;
                    if (parallel && parBlocks > 1)
                    {
                        Parallel.For(
                            0,
                            parBlocks,
                            () => ArrayPool<int>.Shared.Rent(((ParPanelRows + MR - 1) / MR) * MR * kc),
                            (blk, _, localPackA) =>
                            {
                                Span<int> tmp = stackalloc int[MR * NR];
                                ref int rTmp = ref MemoryMarshal.GetReference(tmp);
                                ref int rA = ref MemoryMarshal.GetArrayDataReference(a);
                                ref int rC = ref MemoryMarshal.GetArrayDataReference(c);
                                ref int rPA = ref MemoryMarshal.GetArrayDataReference(localPackA);
                                ref int rPBLocal = ref MemoryMarshal.GetArrayDataReference(packB);

                                int ic = blk * ParPanelRows;
                                int mc = Math.Min(ParPanelRows, m - ic);
                                for (int ir = 0; ir < mc; ir += MR)
                                    PackAPanelInt32(ref Unsafe.Add(ref rA, (ic + ir) * k + pc), k, ref Unsafe.Add(ref rPA, ir * kc), kc, Math.Min(MR, mc - ir));

                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    int rm = Math.Min(MR, mc - ir);
                                    for (int jr = 0; jr < nc; jr += NR)
                                    {
                                        int rn = Math.Min(NR, nc - jr);
                                        if (rm == MR && rn == NR)
                                            Micro6x16Int32(ref Unsafe.Add(ref rPA, ir * kc), ref Unsafe.Add(ref rPBLocal, jr * kc), ref Unsafe.Add(ref rC, (ic + ir) * n + (jc + jr)), n, kc, first);
                                        else
                                            Micro6x16Int32Tail(ref Unsafe.Add(ref rPA, ir * kc), ref Unsafe.Add(ref rPBLocal, jr * kc), ref rC, ic + ir, jc + jr, n, rm, rn, kc, first, ref rTmp);
                                    }
                                }

                                return localPackA;
                            },
                            localPackA => ArrayPool<int>.Shared.Return(localPackA));
                    }
                    else
                    {
                        int[] packA = ArrayPool<int>.Shared.Rent(((Math.Min(MC, m) + MR - 1) / MR) * MR * kc);
                        try
                        {
                            ref int rTmp = ref MemoryMarshal.GetReference(outerTmp);
                            ref int rA = ref MemoryMarshal.GetArrayDataReference(a);
                            ref int rC = ref MemoryMarshal.GetArrayDataReference(c);
                            ref int rPA = ref MemoryMarshal.GetArrayDataReference(packA);
                            for (int blk = 0; blk < numBlocks; blk++)
                            {
                                int ic = blk * MC;
                                int mc = Math.Min(MC, m - ic);
                                for (int ir = 0; ir < mc; ir += MR)
                                    PackAPanelInt32(ref Unsafe.Add(ref rA, (ic + ir) * k + pc), k, ref Unsafe.Add(ref rPA, ir * kc), kc, Math.Min(MR, mc - ir));

                                for (int ir = 0; ir < mc; ir += MR)
                                {
                                    int rm = Math.Min(MR, mc - ir);
                                    for (int jr = 0; jr < nc; jr += NR)
                                    {
                                        int rn = Math.Min(NR, nc - jr);
                                        if (rm == MR && rn == NR)
                                            Micro6x16Int32(ref Unsafe.Add(ref rPA, ir * kc), ref Unsafe.Add(ref rPB, jr * kc), ref Unsafe.Add(ref rC, (ic + ir) * n + (jc + jr)), n, kc, first);
                                        else
                                            Micro6x16Int32Tail(ref Unsafe.Add(ref rPA, ir * kc), ref Unsafe.Add(ref rPB, jr * kc), ref rC, ic + ir, jc + jr, n, rm, rn, kc, first, ref rTmp);
                                    }
                                }
                            }
                        }
                        finally
                        {
                            ArrayPool<int>.Shared.Return(packA);
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(packB);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Micro6x16Int32Tail(
        ref int pa, ref int pb, ref int rC, int row, int col, int ldc, int rm, int rn, int kc, bool first, ref int rTmp)
    {
        if (!first)
        {
            for (int r = 0; r < rm; r++)
            {
                ref int cSrc = ref Unsafe.Add(ref rC, (row + r) * ldc + col);
                ref int tDst = ref Unsafe.Add(ref rTmp, r * 16);
                for (int jj = 0; jj < rn; jj++)
                    Unsafe.Add(ref tDst, jj) = Unsafe.Add(ref cSrc, jj);
            }
        }

        Micro6x16Int32(ref pa, ref pb, ref rTmp, 16, kc, first);

        for (int r = 0; r < rm; r++)
        {
            ref int cDst = ref Unsafe.Add(ref rC, (row + r) * ldc + col);
            ref int tSrc = ref Unsafe.Add(ref rTmp, r * 16);
            for (int jj = 0; jj < rn; jj++)
                Unsafe.Add(ref cDst, jj) = Unsafe.Add(ref tSrc, jj);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackBPanelInt32(ref int b, int ldb, ref int dst, int kc, int cols)
    {
        const int NR = 16;
        if (cols == NR)
        {
            for (int p = 0; p < kc; p++)
            {
                ref int src = ref Unsafe.Add(ref b, p * ldb);
                Vector256.LoadUnsafe(ref src).StoreUnsafe(ref dst);
                Vector256.LoadUnsafe(ref src, 8).StoreUnsafe(ref dst, 8);
                dst = ref Unsafe.Add(ref dst, NR);
            }
        }
        else
        {
            for (int p = 0; p < kc; p++)
            {
                ref int src = ref Unsafe.Add(ref b, p * ldb);
                for (int jj = 0; jj < cols; jj++)
                    Unsafe.Add(ref dst, jj) = Unsafe.Add(ref src, jj);
                for (int jj = cols; jj < NR; jj++)
                    Unsafe.Add(ref dst, jj) = 0;
                dst = ref Unsafe.Add(ref dst, NR);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackAPanelInt32(ref int a, int lda, ref int dst, int kc, int rows)
    {
        const int MR = 6;
        if (rows == MR)
        {
            for (int p = 0; p < kc; p++)
            {
                ref int src = ref Unsafe.Add(ref a, p);
                Unsafe.Add(ref dst, 0) = src;
                Unsafe.Add(ref dst, 1) = Unsafe.Add(ref src, lda);
                Unsafe.Add(ref dst, 2) = Unsafe.Add(ref src, 2 * lda);
                Unsafe.Add(ref dst, 3) = Unsafe.Add(ref src, 3 * lda);
                Unsafe.Add(ref dst, 4) = Unsafe.Add(ref src, 4 * lda);
                Unsafe.Add(ref dst, 5) = Unsafe.Add(ref src, 5 * lda);
                dst = ref Unsafe.Add(ref dst, MR);
            }
        }
        else
        {
            for (int p = 0; p < kc; p++)
            {
                ref int src = ref Unsafe.Add(ref a, p);
                for (int ii = 0; ii < rows; ii++)
                    Unsafe.Add(ref dst, ii) = Unsafe.Add(ref src, ii * lda);
                for (int ii = rows; ii < MR; ii++)
                    Unsafe.Add(ref dst, ii) = 0;
                dst = ref Unsafe.Add(ref dst, MR);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Micro6x16Int32(ref int pa, ref int pb, ref int c, int ldc, int k, bool first)
    {
        Vector256<int> c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (first)
        {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = Vector256<int>.Zero;
        }
        else
        {
            c00 = Vector256.LoadUnsafe(ref c);
            c01 = Vector256.LoadUnsafe(ref c, 8);
            c10 = Vector256.LoadUnsafe(ref c, (nuint)ldc);
            c11 = Vector256.LoadUnsafe(ref c, (nuint)(ldc + 8));
            c20 = Vector256.LoadUnsafe(ref c, (nuint)(2 * ldc));
            c21 = Vector256.LoadUnsafe(ref c, (nuint)(2 * ldc + 8));
            c30 = Vector256.LoadUnsafe(ref c, (nuint)(3 * ldc));
            c31 = Vector256.LoadUnsafe(ref c, (nuint)(3 * ldc + 8));
            c40 = Vector256.LoadUnsafe(ref c, (nuint)(4 * ldc));
            c41 = Vector256.LoadUnsafe(ref c, (nuint)(4 * ldc + 8));
            c50 = Vector256.LoadUnsafe(ref c, (nuint)(5 * ldc));
            c51 = Vector256.LoadUnsafe(ref c, (nuint)(5 * ldc + 8));
        }

        int p = 0;
        for (; p <= k - 4; p += 4)
        {
            Vector256<int> b0, b1, av;
            b0 = Vector256.LoadUnsafe(ref pb);
            b1 = Vector256.LoadUnsafe(ref pb, 8);
            av = Vector256.Create(Unsafe.Add(ref pa, 0)); c00 += av * b0; c01 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 1)); c10 += av * b0; c11 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 2)); c20 += av * b0; c21 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 3)); c30 += av * b0; c31 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 4)); c40 += av * b0; c41 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 5)); c50 += av * b0; c51 += av * b1;

            b0 = Vector256.LoadUnsafe(ref pb, 16);
            b1 = Vector256.LoadUnsafe(ref pb, 24);
            av = Vector256.Create(Unsafe.Add(ref pa, 6)); c00 += av * b0; c01 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 7)); c10 += av * b0; c11 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 8)); c20 += av * b0; c21 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 9)); c30 += av * b0; c31 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 10)); c40 += av * b0; c41 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 11)); c50 += av * b0; c51 += av * b1;

            b0 = Vector256.LoadUnsafe(ref pb, 32);
            b1 = Vector256.LoadUnsafe(ref pb, 40);
            av = Vector256.Create(Unsafe.Add(ref pa, 12)); c00 += av * b0; c01 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 13)); c10 += av * b0; c11 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 14)); c20 += av * b0; c21 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 15)); c30 += av * b0; c31 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 16)); c40 += av * b0; c41 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 17)); c50 += av * b0; c51 += av * b1;

            b0 = Vector256.LoadUnsafe(ref pb, 48);
            b1 = Vector256.LoadUnsafe(ref pb, 56);
            av = Vector256.Create(Unsafe.Add(ref pa, 18)); c00 += av * b0; c01 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 19)); c10 += av * b0; c11 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 20)); c20 += av * b0; c21 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 21)); c30 += av * b0; c31 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 22)); c40 += av * b0; c41 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 23)); c50 += av * b0; c51 += av * b1;

            pa = ref Unsafe.Add(ref pa, 24);
            pb = ref Unsafe.Add(ref pb, 64);
        }

        for (; p < k; p++)
        {
            var b0 = Vector256.LoadUnsafe(ref pb);
            var b1 = Vector256.LoadUnsafe(ref pb, 8);
            var av = Vector256.Create(Unsafe.Add(ref pa, 0)); c00 += av * b0; c01 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 1)); c10 += av * b0; c11 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 2)); c20 += av * b0; c21 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 3)); c30 += av * b0; c31 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 4)); c40 += av * b0; c41 += av * b1;
            av = Vector256.Create(Unsafe.Add(ref pa, 5)); c50 += av * b0; c51 += av * b1;
            pa = ref Unsafe.Add(ref pa, 6);
            pb = ref Unsafe.Add(ref pb, 16);
        }

        c00.StoreUnsafe(ref c);
        c01.StoreUnsafe(ref c, 8);
        c10.StoreUnsafe(ref c, (nuint)ldc);
        c11.StoreUnsafe(ref c, (nuint)(ldc + 8));
        c20.StoreUnsafe(ref c, (nuint)(2 * ldc));
        c21.StoreUnsafe(ref c, (nuint)(2 * ldc + 8));
        c30.StoreUnsafe(ref c, (nuint)(3 * ldc));
        c31.StoreUnsafe(ref c, (nuint)(3 * ldc + 8));
        c40.StoreUnsafe(ref c, (nuint)(4 * ldc));
        c41.StoreUnsafe(ref c, (nuint)(4 * ldc + 8));
        c50.StoreUnsafe(ref c, (nuint)(5 * ldc));
        c51.StoreUnsafe(ref c, (nuint)(5 * ldc + 8));
    }

    // -------------------------------------------------------------------------
    // INT64 / UINT64 (cache-blocked + parallel SIMD i-k-j)
    // -------------------------------------------------------------------------

    private static long[] MultiplyInt64(long[] a, long[] b, int m, int k, int n)
    {
        long[] c = GC.AllocateUninitializedArray<long>(checked(m * n));
        MultiplyVectorizedOverwrite(a, b, c, m, k, n, LongParallelThresholdOps);
        return c;
    }

    // -------------------------------------------------------------------------
    // PORTABLE SIMD (Vector<T> for short, ushort, byte, sbyte, nint, nuint, and non-AVX2 hosts)
    // -------------------------------------------------------------------------

    private static T[] MultiplyVectorized<T>(T[] a, T[] b, int m, int k, int n) where T : INumberBase<T>
    {
        T[] c = GC.AllocateUninitializedArray<T>(checked(m * n));
        MultiplyVectorizedOverwrite(a, b, c, m, k, n, VectorParallelThresholdOps);
        return c;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplyVectorizedOverwrite<T>(
        T[] a, T[] b, T[] c, int m, int k, int n, long parallelThreshold = VectorParallelThresholdOps)
        where T : INumberBase<T>
    {
        bool parallel = Environment.ProcessorCount > 1 && m >= 2 && (long)m * k * n >= parallelThreshold;
        int vecCount = Vector<T>.Count;
        const int BlockK = 64;
        const int BlockN = 256;

        if (parallel)
        {
            Parallel.For(0, m, i =>
                MultiplyVectorizedRow(a, b, c, i, k, n, vecCount, BlockK, BlockN));
        }
        else
        {
            for (int i = 0; i < m; i++)
                MultiplyVectorizedRow(a, b, c, i, k, n, vecCount, BlockK, BlockN);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplyVectorizedRow<T>(
        T[] a, T[] b, T[] c, int row, int k, int n, int vecCount, int blockK, int blockN)
        where T : INumberBase<T>
    {
        ref T rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref T rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref T rC = ref MemoryMarshal.GetArrayDataReference(c);
        ref T aRow = ref Unsafe.Add(ref rA, row * k);
        ref T cRow = ref Unsafe.Add(ref rC, row * n);

        // First k-element initializes C so callers may pass uninitialized storage.
        T a0 = aRow;
        var a0Vec = new Vector<T>(a0);
        int j = 0;
        for (; j <= n - vecCount; j += vecCount)
            (a0Vec * Vector.LoadUnsafe(ref rB, (nuint)j)).StoreUnsafe(ref cRow, (nuint)j);
        for (; j < n; j++)
            Unsafe.Add(ref cRow, j) = a0 * Unsafe.Add(ref rB, j);

        for (int jc = 0; jc < n; jc += blockN)
        {
            int jEnd = Math.Min(jc + blockN, n);
            int jVecEnd = jEnd - vecCount;
            for (int pc = 1; pc < k; pc += blockK)
            {
                int pEnd = Math.Min(pc + blockK, k);
                for (int p = pc; p < pEnd; p++)
                {
                    T ap = Unsafe.Add(ref aRow, p);
                    var apVec = new Vector<T>(ap);
                    ref T bRow = ref Unsafe.Add(ref rB, p * n);
                    j = jc;
                    for (; j <= jVecEnd; j += vecCount)
                    {
                        var cv = Vector.LoadUnsafe(ref cRow, (nuint)j);
                        var bv = Vector.LoadUnsafe(ref bRow, (nuint)j);
                        (cv + apVec * bv).StoreUnsafe(ref cRow, (nuint)j);
                    }
                    for (; j < jEnd; j++)
                        Unsafe.Add(ref cRow, j) += ap * Unsafe.Add(ref bRow, j);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // GENERIC FALLBACK (Half, decimal, Complex, BigInteger, custom INumberBase<T>)
    // -------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static T[] MultiplyGeneric<T>(T[] a, T[] b, int m, int k, int n) where T : INumberBase<T>
    {
        T[] c = new T[checked(m * n)];
        bool parallel = Environment.ProcessorCount > 1 && m >= 2 && (long)m * k * n >= GenericParallelThresholdOps;
        const int BlockK = 64;
        const int BlockN = 256;

        if (parallel)
        {
            Parallel.For(0, m, i =>
                MultiplyGenericRow(a, b, c, i, k, n, BlockK, BlockN));
        }
        else
        {
            for (int i = 0; i < m; i++)
                MultiplyGenericRow(a, b, c, i, k, n, BlockK, BlockN);
        }

        return c;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplyGenericRow<T>(
        T[] a, T[] b, T[] c, int row, int k, int n, int blockK, int blockN)
        where T : INumberBase<T>
    {
        ref T rA = ref MemoryMarshal.GetArrayDataReference(a);
        ref T rB = ref MemoryMarshal.GetArrayDataReference(b);
        ref T rC = ref MemoryMarshal.GetArrayDataReference(c);
        ref T aRow = ref Unsafe.Add(ref rA, row * k);
        ref T cRow = ref Unsafe.Add(ref rC, row * n);

        // Initialize with p = 0 so non-zero-default custom INumberBase<T> types stay correct.
        T a0 = aRow;
        if (T.IsZero(a0))
        {
            for (int j = 0; j < n; j++)
                Unsafe.Add(ref cRow, j) = T.Zero;
        }
        else
        {
            for (int j = 0; j < n; j++)
                Unsafe.Add(ref cRow, j) = a0 * Unsafe.Add(ref rB, j);
        }

        for (int jc = 0; jc < n; jc += blockN)
        {
            int jEnd = Math.Min(jc + blockN, n);
            for (int pc = 1; pc < k; pc += blockK)
            {
                int pEnd = Math.Min(pc + blockK, k);
                for (int p = pc; p < pEnd; p++)
                {
                    T ap = Unsafe.Add(ref aRow, p);
                    if (T.IsZero(ap))
                        continue;

                    ref T bRow = ref Unsafe.Add(ref rB, p * n);
                    for (int j = jc; j < jEnd; j++)
                        Unsafe.Add(ref cRow, j) += ap * Unsafe.Add(ref bRow, j);
                }
            }
        }
    }
}
