using System.Numerics;

namespace LinAlg.Tests;

public class MatrixMultiplyTests
{
    [Fact]
    public void MultiplyBy_IncompatibleDimensions_ThrowsArgumentException()
    {
        var a = new RowMajorMatrix<int>(2, 3);
        var b = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<ArgumentException>(() => a.MultiplyBy(b));
    }

    [Fact]
    public void MultiplyBy_NullOperand_ThrowsArgumentNullException()
    {
        var a = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<ArgumentNullException>(() => a.MultiplyBy(null!));
    }

    [Theory]
    [InlineData(0, 0, 0)]
    [InlineData(0, 3, 2)]
    [InlineData(2, 3, 0)]
    public void MultiplyBy_EmptyOutputDimension_ReturnsEmptyMatrix(int m, int k, int n)
    {
        var a = new RowMajorMatrix<float>(m, k);
        var b = new RowMajorMatrix<float>(k, n);

        var c = a.MultiplyBy(b);

        Assert.Equal(m, c.RowCount);
        Assert.Equal(n, c.ColumnCount);
        Assert.Equal(0, c.AsSpan().Length);
    }

    [Fact]
    public void MultiplyBy_ZeroInnerDimension_ReturnsZeroMatrix()
    {
        var a = new RowMajorMatrix<double>(3, 0);
        var b = new RowMajorMatrix<double>(0, 4);

        var c = a.MultiplyBy(b);

        Assert.Equal(3, c.RowCount);
        Assert.Equal(4, c.ColumnCount);
        foreach (var value in c.AsSpan())
            Assert.Equal(0.0, value);
    }

    [Fact]
    public void MultiplyBy_KnownIntMatrix_ReturnsExpectedProduct()
    {
        var a = new RowMajorMatrix<int>(2, 3);
        a[0, 0] = 1; a[0, 1] = 2; a[0, 2] = 3;
        a[1, 0] = 4; a[1, 1] = 5; a[1, 2] = 6;

        var b = new RowMajorMatrix<int>(3, 2);
        b[0, 0] = 7; b[0, 1] = 8;
        b[1, 0] = 9; b[1, 1] = 10;
        b[2, 0] = 11; b[2, 1] = 12;

        var c = a.MultiplyBy(b);

        Assert.Equal(2, c.RowCount);
        Assert.Equal(2, c.ColumnCount);
        Assert.Equal(58, c[0, 0]);
        Assert.Equal(64, c[0, 1]);
        Assert.Equal(139, c[1, 0]);
        Assert.Equal(154, c[1, 1]);
    }

    [Fact]
    public void MultiplyOperator_ReturnsMatrixProduct()
    {
        var a = new RowMajorMatrix<int>(2, 3);
        a[0, 0] = 1; a[0, 1] = 2; a[0, 2] = 3;
        a[1, 0] = 4; a[1, 1] = 5; a[1, 2] = 6;

        var b = new RowMajorMatrix<int>(3, 2);
        b[0, 0] = 7; b[0, 1] = 8;
        b[1, 0] = 9; b[1, 1] = 10;
        b[2, 0] = 11; b[2, 1] = 12;

        var c = a * b;

        Assert.Equal(2, c.RowCount);
        Assert.Equal(2, c.ColumnCount);
        Assert.Equal(58, c[0, 0]);
        Assert.Equal(64, c[0, 1]);
        Assert.Equal(139, c[1, 0]);
        Assert.Equal(154, c[1, 1]);
    }

    [Fact]
    public void MultiplyOperator_NullOperand_ThrowsArgumentNullException()
    {
        RowMajorMatrix<int>? nullMatrix = null;
        var matrix = new RowMajorMatrix<int>(1, 1);

        Assert.Throws<ArgumentNullException>(() => nullMatrix! * matrix);
        Assert.Throws<ArgumentNullException>(() => matrix * nullMatrix!);
    }

    [Fact]
    public void MultiplyBy_SelfAliased_ReturnsSquare()
    {
        var a = CreateRandomFloatMatrix(37, 37, seed: 42);

        var actual = a.MultiplyBy(a);
        var expected = ReferenceMultiplyFloat(a, a);

        AssertMatricesClose(expected, actual, tolerance: 1e-4f);
    }

    [Fact]
    public void MultiplyBy_Identity_PreservesMatrix()
    {
        var a = CreateRandomDoubleMatrix(29, 29, seed: 7);
        var identity = Matrix.IdentityMatrixOf(a);

        var left = identity.MultiplyBy(a);
        var right = a.MultiplyBy(identity);

        AssertMatricesClose(a, left, tolerance: 1e-12);
        AssertMatricesClose(a, right, tolerance: 1e-12);
    }

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 37, 53)]   // row vector * matrix
    [InlineData(37, 53, 1)]   // matrix * col vector
    [InlineData(7, 19, 23)]   // small unpacked with tails
    [InlineData(17, 33, 19)]  // small unpacked mixed tails
    [InlineData(64, 64, 64)]  // unpacked upper boundary
    [InlineData(7, 70, 70)]   // single-threaded BLIS with tails
    [InlineData(73, 65, 81)]  // BLIS with non-multiple MR/NR/KC
    [InlineData(5, 300, 300)] // tall-skinny output (column-parallel path)
    [InlineData(193, 257, 211)] // full-packB parallel BLIS with tails
    [InlineData(30, 4100, 1025)] // chunked parallel BLIS (>16 MB packed B)
    [InlineData(13, 4100, 1025)] // chunked single/few-row BLIS (>16 MB packed B)
    public void MultiplyBy_Float_MatchesReference(int m, int k, int n)
    {
        var a = CreateRandomFloatMatrix(m, k, seed: m * 31 + k * 17 + n);
        var b = CreateRandomFloatMatrix(k, n, seed: m * 13 + k * 29 + n * 7);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiplyFloat(a, b);

        float tolerance = 1e-4f * MathF.Max(1f, MathF.Sqrt(k));
        AssertMatricesClose(expected, actual, tolerance);
    }

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 29, 37)]   // row vector * matrix
    [InlineData(29, 37, 1)]   // matrix * col vector
    [InlineData(7, 19, 13)]   // small unpacked with tails
    [InlineData(48, 48, 48)]  // unpacked upper boundary
    [InlineData(7, 55, 55)]   // single-threaded BLIS with tails
    [InlineData(73, 65, 81)]  // BLIS with non-multiple MR/NR
    [InlineData(5, 300, 300)] // tall-skinny output (column-parallel path)
    [InlineData(193, 257, 211)] // full-packB parallel BLIS with tails
    [InlineData(30, 2050, 1025)] // chunked parallel BLIS (>16 MB packed B)
    public void MultiplyBy_Double_MatchesReference(int m, int k, int n)
    {
        var a = CreateRandomDoubleMatrix(m, k, seed: m * 31 + k * 17 + n);
        var b = CreateRandomDoubleMatrix(k, n, seed: m * 13 + k * 29 + n * 7);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiplyDouble(a, b);

        double tolerance = 1e-12 * Math.Max(1.0, Math.Sqrt(k));
        AssertMatricesClose(expected, actual, tolerance);
    }

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 33, 41)]
    [InlineData(33, 41, 1)]
    [InlineData(17, 25, 19)]
    [InlineData(7, 70, 70)]
    [InlineData(131, 145, 159)]
    [InlineData(30, 4100, 1025)]
    public void MultiplyBy_Int_MatchesReference(int m, int k, int n)
    {
        var a = CreateRandomIntMatrix(m, k, seed: m * 19 + k * 11 + n);
        var b = CreateRandomIntMatrix(k, n, seed: m * 23 + k * 7 + n * 5);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiply(a, b);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyBy_UInt_MatchesWraparoundReference()
    {
        var a = CreateRandomUIntMatrix(73, 69, seed: 101);
        var b = CreateRandomUIntMatrix(69, 83, seed: 202);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiply(a, b);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyBy_Long_MatchesReference()
    {
        var a = CreateRandomLongMatrix(67, 71, seed: 303);
        var b = CreateRandomLongMatrix(71, 63, seed: 404);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiply(a, b);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyBy_ULong_MatchesWraparoundReference()
    {
        var a = CreateRandomULongMatrix(65, 67, seed: 505);
        var b = CreateRandomULongMatrix(67, 73, seed: 606);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiply(a, b);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyBy_Short_MatchesVectorizedReference()
    {
        var rng = new Random(707);
        var a = new RowMajorMatrix<short>(45, 53);
        var b = new RowMajorMatrix<short>(53, 49);
        for (int i = 0; i < a.AsSpan().Length; i++) a.AsSpan()[i] = (short)rng.Next(-50, 50);
        for (int i = 0; i < b.AsSpan().Length; i++) b.AsSpan()[i] = (short)rng.Next(-50, 50);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiply(a, b);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyBy_Byte_MatchesVectorizedReference()
    {
        var rng = new Random(808);
        var a = new RowMajorMatrix<byte>(39, 47);
        var b = new RowMajorMatrix<byte>(47, 51);
        for (int i = 0; i < a.AsSpan().Length; i++) a.AsSpan()[i] = (byte)rng.Next(0, 256);
        for (int i = 0; i < b.AsSpan().Length; i++) b.AsSpan()[i] = (byte)rng.Next(0, 256);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiply(a, b);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyBy_Decimal_MatchesGenericReference()
    {
        var rng = new Random(909);
        var a = new RowMajorMatrix<decimal>(37, 43);
        var b = new RowMajorMatrix<decimal>(43, 31);
        for (int i = 0; i < a.AsSpan().Length; i++) a.AsSpan()[i] = rng.Next(0, 3) == 0 ? 0m : (decimal)(rng.Next(-20, 20) / 4.0);
        for (int i = 0; i < b.AsSpan().Length; i++) b.AsSpan()[i] = (decimal)(rng.Next(-20, 20) / 4.0);

        var actual = a.MultiplyBy(b);
        var expected = ReferenceMultiply(a, b);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyBy_Decimal_FirstRowZero_ProducesExactResult()
    {
        var a = new RowMajorMatrix<decimal>(2, 3);
        a[0, 0] = 0m; a[0, 1] = 2m; a[0, 2] = 0m;
        a[1, 0] = 0m; a[1, 1] = 0m; a[1, 2] = 0m;

        var b = new RowMajorMatrix<decimal>(3, 2);
        b[0, 0] = 10m; b[0, 1] = 20m;
        b[1, 0] = 3m; b[1, 1] = 4m;
        b[2, 0] = 5m; b[2, 1] = 6m;

        var actual = a.MultiplyBy(b);

        Assert.Equal(6m, actual[0, 0]);
        Assert.Equal(8m, actual[0, 1]);
        Assert.Equal(0m, actual[1, 0]);
        Assert.Equal(0m, actual[1, 1]);
    }

    private static RowMajorMatrix<float> CreateRandomFloatMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<float>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (float)(rng.NextDouble() * 2 - 1);
        return m;
    }

    private static RowMajorMatrix<double> CreateRandomDoubleMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<double>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = rng.NextDouble() * 2 - 1;
        return m;
    }

    private static RowMajorMatrix<int> CreateRandomIntMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<int>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = rng.Next(-1000, 1000);
        return m;
    }

    private static RowMajorMatrix<uint> CreateRandomUIntMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<uint>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = unchecked((uint)rng.NextInt64(0, uint.MaxValue));
        return m;
    }

    private static RowMajorMatrix<long> CreateRandomLongMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<long>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = rng.Next(-10_000, 10_000);
        return m;
    }

    private static RowMajorMatrix<ulong> CreateRandomULongMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<ulong>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
        return m;
    }

    private static RowMajorMatrix<float> ReferenceMultiplyFloat(RowMajorMatrix<float> a, RowMajorMatrix<float> b)
    {
        var c = new RowMajorMatrix<float>(a.RowCount, b.ColumnCount);
        for (int i = 0; i < a.RowCount; i++)
        {
            for (int k = 0; k < a.ColumnCount; k++)
            {
                float aik = a.UncheckedGet(i, k);
                for (int j = 0; j < b.ColumnCount; j++)
                    c.UncheckedSet(i, j, c.UncheckedGet(i, j) + aik * b.UncheckedGet(k, j));
            }
        }
        return c;
    }

    private static RowMajorMatrix<double> ReferenceMultiplyDouble(RowMajorMatrix<double> a, RowMajorMatrix<double> b)
    {
        var c = new RowMajorMatrix<double>(a.RowCount, b.ColumnCount);
        for (int i = 0; i < a.RowCount; i++)
        {
            for (int k = 0; k < a.ColumnCount; k++)
            {
                double aik = a.UncheckedGet(i, k);
                for (int j = 0; j < b.ColumnCount; j++)
                    c.UncheckedSet(i, j, c.UncheckedGet(i, j) + aik * b.UncheckedGet(k, j));
            }
        }
        return c;
    }

    private static RowMajorMatrix<T> ReferenceMultiply<T>(RowMajorMatrix<T> a, RowMajorMatrix<T> b) where T : INumberBase<T>
    {
        var c = new RowMajorMatrix<T>(a.RowCount, b.ColumnCount);
        for (int i = 0; i < a.RowCount; i++)
        {
            for (int k = 0; k < a.ColumnCount; k++)
            {
                T aik = a.UncheckedGet(i, k);
                for (int j = 0; j < b.ColumnCount; j++)
                    c.UncheckedSet(i, j, c.UncheckedGet(i, j) + aik * b.UncheckedGet(k, j));
            }
        }
        return c;
    }

    private static void AssertMatricesClose(RowMajorMatrix<float> expected, RowMajorMatrix<float> actual, float tolerance)
    {
        Assert.Equal(expected.RowCount, actual.RowCount);
        Assert.Equal(expected.ColumnCount, actual.ColumnCount);
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            float diff = MathF.Abs(eSpan[i] - aSpan[i]);
            Assert.True(diff <= tolerance, $"Mismatch at index {i}: expected {eSpan[i]}, actual {aSpan[i]}, diff {diff} > {tolerance}");
        }
    }

    private static void AssertMatricesClose(RowMajorMatrix<double> expected, RowMajorMatrix<double> actual, double tolerance)
    {
        Assert.Equal(expected.RowCount, actual.RowCount);
        Assert.Equal(expected.ColumnCount, actual.ColumnCount);
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            double diff = Math.Abs(eSpan[i] - aSpan[i]);
            Assert.True(diff <= tolerance, $"Mismatch at index {i}: expected {eSpan[i]}, actual {aSpan[i]}, diff {diff} > {tolerance}");
        }
    }

    private static void AssertMatricesEqual<T>(RowMajorMatrix<T> expected, RowMajorMatrix<T> actual) where T : INumberBase<T>
    {
        Assert.Equal(expected.RowCount, actual.RowCount);
        Assert.Equal(expected.ColumnCount, actual.ColumnCount);
        Assert.True(expected.AsSpan().SequenceEqual(actual.AsSpan()));
    }
}
