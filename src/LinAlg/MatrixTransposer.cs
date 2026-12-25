using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LinAlg;

internal static class MatrixTransposer
{
    private const int GenericBlockSize = 32;

    /// <summary>
    /// Transposes a square matrix in place.
    /// </summary>
    /// <remarks>
    /// The caller is responsible for ensuring that <paramref name="values"/> contains
    /// exactly <paramref name="size"/> squared elements.
    /// </remarks>
    /// <typeparam name="T">The numeric element type.</typeparam>
    /// <param name="values">The matrix elements in row-major order.</param>
    /// <param name="size">The number of rows and columns in the matrix.</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Transpose<T>(Span<T> values, int size) where T : INumberBase<T>
    {
        if (size is <= 1)
            return;

        if (Avx.IsSupported)
        {
            if (typeof(T) == typeof(float) || typeof(T) == typeof(int) || typeof(T) == typeof(uint))
            {
                ref float valuesRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values));
                Transpose32Bit(ref valuesRef, size);
                return;
            }

            if (typeof(T) == typeof(double) || typeof(T) == typeof(long) || typeof(T) == typeof(ulong))
            {
                ref double valuesRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values));
                Transpose64Bit(ref valuesRef, size);
                return;
            }
        }

        TransposeGeneric(values, size);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Transpose32Bit(ref float values, int size)
    {
        const int TileSize = 8;
        int fullSize = size - (size % TileSize);

        Span<float> temp = stackalloc float[TileSize * TileSize];
        ref float tempRef = ref MemoryMarshal.GetReference(temp);

        for (int rowBlock = 0; rowBlock < fullSize; rowBlock += TileSize)
        {
            ref float diagonal = ref Unsafe.Add(ref values, rowBlock * size + rowBlock);
            TransposeTile8x8(ref diagonal, size, ref diagonal, size);

            for (int columnBlock = rowBlock + TileSize; columnBlock < fullSize; columnBlock += TileSize)
            {
                int offsetA = rowBlock * size + columnBlock;
                int offsetB = columnBlock * size + rowBlock;
                SwapTranspose8x8(ref values, offsetA, offsetB, size, ref tempRef);
            }
        }

        TransposeRemainder(ref values, size, fullSize);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Transpose64Bit(ref double values, int size)
    {
        const int TileSize = 4;
        int fullSize = size - (size % TileSize);

        Span<double> temp = stackalloc double[TileSize * TileSize];
        ref double tempRef = ref MemoryMarshal.GetReference(temp);

        for (int rowBlock = 0; rowBlock < fullSize; rowBlock += TileSize)
        {
            ref double diagonal = ref Unsafe.Add(ref values, rowBlock * size + rowBlock);
            TransposeTile4x4(ref diagonal, size, ref diagonal, size);

            for (int columnBlock = rowBlock + TileSize; columnBlock < fullSize; columnBlock += TileSize)
            {
                int offsetA = rowBlock * size + columnBlock;
                int offsetB = columnBlock * size + rowBlock;
                SwapTranspose4x4(ref values, offsetA, offsetB, size, ref tempRef);
            }
        }

        TransposeRemainder(ref values, size, fullSize);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SwapTranspose8x8(
        ref float values,
        int offsetA,
        int offsetB,
        int stride,
        ref float temp)
    {
        // Store A's transpose in temp, move B's transpose into A, then copy temp into B.
        ref float a = ref Unsafe.Add(ref values, offsetA);
        ref float b = ref Unsafe.Add(ref values, offsetB);

        TransposeTile8x8(ref a, stride, ref temp, 8);
        TransposeTile8x8(ref b, stride, ref a, stride);
        CopyTile8x8(ref temp, ref b, stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SwapTranspose4x4(
        ref double values,
        int offsetA,
        int offsetB,
        int stride,
        ref double temp)
    {
        ref double a = ref Unsafe.Add(ref values, offsetA);
        ref double b = ref Unsafe.Add(ref values, offsetB);

        TransposeTile4x4(ref a, stride, ref temp, 4);
        TransposeTile4x4(ref b, stride, ref a, stride);
        CopyTile4x4(ref temp, ref b, stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposeTile8x8(
        ref float source,
        int sourceStride,
        ref float destination,
        int destinationStride)
    {
        var r0 = Vector256.LoadUnsafe(ref source, (nuint)(0 * sourceStride));
        var r1 = Vector256.LoadUnsafe(ref source, (nuint)(1 * sourceStride));
        var r2 = Vector256.LoadUnsafe(ref source, (nuint)(2 * sourceStride));
        var r3 = Vector256.LoadUnsafe(ref source, (nuint)(3 * sourceStride));
        var r4 = Vector256.LoadUnsafe(ref source, (nuint)(4 * sourceStride));
        var r5 = Vector256.LoadUnsafe(ref source, (nuint)(5 * sourceStride));
        var r6 = Vector256.LoadUnsafe(ref source, (nuint)(6 * sourceStride));
        var r7 = Vector256.LoadUnsafe(ref source, (nuint)(7 * sourceStride));

        var t0 = Avx.UnpackLow(r0, r1);
        var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3);
        var t3 = Avx.UnpackHigh(r2, r3);
        var t4 = Avx.UnpackLow(r4, r5);
        var t5 = Avx.UnpackHigh(r4, r5);
        var t6 = Avx.UnpackLow(r6, r7);
        var t7 = Avx.UnpackHigh(r6, r7);

        var s0 = Avx.Shuffle(t0, t2, 0x44);
        var s1 = Avx.Shuffle(t0, t2, 0xEE);
        var s2 = Avx.Shuffle(t1, t3, 0x44);
        var s3 = Avx.Shuffle(t1, t3, 0xEE);
        var s4 = Avx.Shuffle(t4, t6, 0x44);
        var s5 = Avx.Shuffle(t4, t6, 0xEE);
        var s6 = Avx.Shuffle(t5, t7, 0x44);
        var s7 = Avx.Shuffle(t5, t7, 0xEE);

        Avx.Permute2x128(s0, s4, 0x20).StoreUnsafe(ref destination, (nuint)(0 * destinationStride));
        Avx.Permute2x128(s1, s5, 0x20).StoreUnsafe(ref destination, (nuint)(1 * destinationStride));
        Avx.Permute2x128(s2, s6, 0x20).StoreUnsafe(ref destination, (nuint)(2 * destinationStride));
        Avx.Permute2x128(s3, s7, 0x20).StoreUnsafe(ref destination, (nuint)(3 * destinationStride));
        Avx.Permute2x128(s0, s4, 0x31).StoreUnsafe(ref destination, (nuint)(4 * destinationStride));
        Avx.Permute2x128(s1, s5, 0x31).StoreUnsafe(ref destination, (nuint)(5 * destinationStride));
        Avx.Permute2x128(s2, s6, 0x31).StoreUnsafe(ref destination, (nuint)(6 * destinationStride));
        Avx.Permute2x128(s3, s7, 0x31).StoreUnsafe(ref destination, (nuint)(7 * destinationStride));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposeTile4x4(
        ref double source,
        int sourceStride,
        ref double destination,
        int destinationStride)
    {
        var r0 = Vector256.LoadUnsafe(ref source, (nuint)(0 * sourceStride));
        var r1 = Vector256.LoadUnsafe(ref source, (nuint)(1 * sourceStride));
        var r2 = Vector256.LoadUnsafe(ref source, (nuint)(2 * sourceStride));
        var r3 = Vector256.LoadUnsafe(ref source, (nuint)(3 * sourceStride));

        var t0 = Avx.UnpackLow(r0, r1);
        var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3);
        var t3 = Avx.UnpackHigh(r2, r3);

        Avx.Permute2x128(t0, t2, 0x20).StoreUnsafe(ref destination, (nuint)(0 * destinationStride));
        Avx.Permute2x128(t1, t3, 0x20).StoreUnsafe(ref destination, (nuint)(1 * destinationStride));
        Avx.Permute2x128(t0, t2, 0x31).StoreUnsafe(ref destination, (nuint)(2 * destinationStride));
        Avx.Permute2x128(t1, t3, 0x31).StoreUnsafe(ref destination, (nuint)(3 * destinationStride));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyTile8x8(ref float source, ref float destination, int destinationStride)
    {
        for (int row = 0; row < 8; row++)
        {
            Vector256.LoadUnsafe(ref source, (nuint)(row * 8))
                .StoreUnsafe(ref destination, (nuint)(row * destinationStride));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyTile4x4(ref double source, ref double destination, int destinationStride)
    {
        for (int row = 0; row < 4; row++)
        {
            Vector256.LoadUnsafe(ref source, (nuint)(row * 4))
                .StoreUnsafe(ref destination, (nuint)(row * destinationStride));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposeRemainder<T>(ref T values, int size, int fullSize)
    {
        for (int row = 0; row < size; row++)
        {
            int firstColumn = row < fullSize ? fullSize : row + 1;
            for (int column = firstColumn; column < size; column++)
            {
                ref T a = ref Unsafe.Add(ref values, row * size + column);
                ref T b = ref Unsafe.Add(ref values, column * size + row);
                (a, b) = (b, a);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposeGeneric<T>(Span<T> values, int size) where T : INumberBase<T>
    {
        if (size <= GenericBlockSize)
        {
            ref T valuesRef = ref MemoryMarshal.GetReference(values);
            TransposeRemainder(ref valuesRef, size, 0);
            return;
        }

        int bufferLength = GenericBlockSize * GenericBlockSize;
        T[] bufferA = ArrayPool<T>.Shared.Rent(bufferLength);
        T[] bufferB = ArrayPool<T>.Shared.Rent(bufferLength);

        try
        {
            for (int rowBlock = 0; rowBlock < size; rowBlock += GenericBlockSize)
            {
                int blockHeight = Math.Min(GenericBlockSize, size - rowBlock);

                // The diagonal block is square and can be transposed in place.
                for (int row = 0; row < blockHeight; row++)
                {
                    for (int column = row + 1; column < blockHeight; column++)
                    {
                        ref T a = ref values[(rowBlock + row) * size + rowBlock + column];
                        ref T b = ref values[(rowBlock + column) * size + rowBlock + row];
                        (a, b) = (b, a);
                    }
                }

                // Off-diagonal block pairs are swapped and transposed through small
                // cache-resident buffers to avoid strided accesses across the matrix.
                for (int columnBlock = rowBlock + GenericBlockSize; columnBlock < size; columnBlock += GenericBlockSize)
                {
                    int blockWidth = Math.Min(GenericBlockSize, size - columnBlock);

                    CopyTile(values, size, rowBlock, columnBlock, blockHeight, blockWidth, bufferA);
                    CopyTile(values, size, columnBlock, rowBlock, blockWidth, blockHeight, bufferB);

                    WriteTransposedTile(values, size, columnBlock, rowBlock, blockWidth, blockHeight, bufferA, blockWidth);
                    WriteTransposedTile(values, size, rowBlock, columnBlock, blockHeight, blockWidth, bufferB, blockHeight);
                }
            }
        }
        finally
        {
            bool clearArray = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
            ArrayPool<T>.Shared.Return(bufferA, clearArray);
            ArrayPool<T>.Shared.Return(bufferB, clearArray);
        }
    }

    private static void CopyTile<T>(
        Span<T> values,
        int matrixSize,
        int rowStart,
        int columnStart,
        int rows,
        int columns,
        T[] buffer)
    {
        for (int row = 0; row < rows; row++)
        {
            values.Slice((rowStart + row) * matrixSize + columnStart, columns)
                .CopyTo(buffer.AsSpan(row * columns, columns));
        }
    }

    private static void WriteTransposedTile<T>(
        Span<T> values,
        int matrixSize,
        int rowStart,
        int columnStart,
        int destinationRows,
        int destinationColumns,
        T[] sourceBuffer,
        int sourceRowStride)
    {
        for (int row = 0; row < destinationRows; row++)
        {
            int destinationOffset = (rowStart + row) * matrixSize + columnStart;
            for (int column = 0; column < destinationColumns; column++)
            {
                values[destinationOffset + column] = sourceBuffer[column * sourceRowStride + row];
            }
        }
    }
}
