using System.Numerics;

namespace LinAlg.Tests;

public class TransposeInPlaceTests
{
    // Square transposition is shared by RowMajorMatrix and RowMajorSquareMatrix
    // (both delegate to MatrixTransposer.Transpose), so one matrix-shaped theory
    // covers both implementations instead of duplicating it per class.
    public static TheoryData<int> TransposeSizes =>
        new() { 0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65 };

    [Theory]
    [MemberData(nameof(TransposeSizes))]
    public void TransposeInPlace_VariousSizesAndTypes_MatchesReference(int size)
    {
        VerifyRowMajor<int>(size);
        VerifyRowMajor<uint>(size);
        VerifyRowMajor<float>(size);
        VerifyRowMajor<double>(size);
        VerifyRowMajor<long>(size);
        VerifyRowMajor<ulong>(size);
        VerifyRowMajor<short>(size);
        VerifyRowMajor<decimal>(size);

        VerifySquare<int>(size);
        VerifySquare<uint>(size);
        VerifySquare<float>(size);
        VerifySquare<double>(size);
        VerifySquare<long>(size);
        VerifySquare<ulong>(size);
        VerifySquare<short>(size);
        VerifySquare<decimal>(size);
    }

    private static void VerifyRowMajor<T>(int size) where T : INumberBase<T>
    {
        var matrix = new RowMajorMatrix<T>(size, size);
        Span<T> values = matrix.AsSpan();
        var original = new T[size * size];

        for (int i = 0; i < original.Length; i++)
        {
            T value = T.CreateChecked(i + 1);
            values[i] = value;
            original[i] = value;
        }

        matrix.TransposeInPlace();

        Assert.Equal(size, matrix.RowCount);
        Assert.Equal(size, matrix.ColumnCount);
        AssertTransposed(original, values, size);
    }

    private static void VerifySquare<T>(int size) where T : INumberBase<T>
    {
        var matrix = new RowMajorSquareMatrix<T>(size);
        Span<T> values = matrix.AsSpan();
        var original = new T[size * size];

        for (int i = 0; i < original.Length; i++)
        {
            T value = T.CreateChecked(i + 1);
            values[i] = value;
            original[i] = value;
        }

        matrix.TransposeInPlace();

        Assert.Equal(size, matrix.Size);
        AssertTransposed(original, values, size);
    }

    private static void AssertTransposed<T>(T[] original, Span<T> values, int size) where T : INumberBase<T>
    {
        for (int row = 0; row < size; row++)
        {
            for (int column = 0; column < size; column++)
            {
                Assert.Equal(original[column * size + row], values[row * size + column]);
            }
        }
    }
}