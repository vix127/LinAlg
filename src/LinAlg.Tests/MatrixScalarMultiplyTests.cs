using System.Numerics;

namespace LinAlg.Tests;

public class MatrixScalarMultiplyTests
{
    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 5)]
    [InlineData(5, 0)]
    public void MultiplyByScalar_EmptyMatrix_ReturnsEmptyMatrixWithSameDimensions(int rows, int columns)
    {
        var m = new RowMajorMatrix<float>(rows, columns);

        var result = m.MultiplyBy(3.5f);

        Assert.Equal(rows, result.RowCount);
        Assert.Equal(columns, result.ColumnCount);
        Assert.Equal(0, result.FlattenedLength);
    }

    [Fact]
    public void MultiplyByScalar_DoesNotModifySourceMatrix()
    {
        var m = new RowMajorMatrix<int>(2, 3);
        m[0, 0] = 1; m[0, 1] = 2; m[0, 2] = 3;
        m[1, 0] = 4; m[1, 1] = 5; m[1, 2] = 6;

        var result = m.MultiplyBy(10);

        Assert.Equal(1, m[0, 0]);
        Assert.Equal(2, m[0, 1]);
        Assert.Equal(6, m[1, 2]);
        Assert.Equal(10, result[0, 0]);
        Assert.Equal(20, result[0, 1]);
        Assert.Equal(60, result[1, 2]);
    }

    [Fact]
    public void MultiplyByScalar_IdentityScalar_ReturnsDistinctCopy()
    {
        var m = new RowMajorMatrix<double>(3, 4);
        m[0, 0] = 1.5;
        m[2, 3] = -2.5;

        var result = m.MultiplyBy(1.0);
        result[0, 0] = 999.0;

        Assert.Equal(1.5, m[0, 0]);
        Assert.Equal(-2.5, result[2, 3]);
    }

    [Fact]
    public void MultiplyOperator_ScalarOnEitherSide_ReturnsScaledMatrix()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 1; m[0, 1] = 2;
        m[1, 0] = 3; m[1, 1] = 4;

        var right = m * 3;
        var left = 3 * m;

        Assert.Equal(2, right.RowCount);
        Assert.Equal(2, right.ColumnCount);
        Assert.Equal(3, right[0, 0]);
        Assert.Equal(6, right[0, 1]);
        Assert.Equal(9, right[1, 0]);
        Assert.Equal(12, right[1, 1]);

        Assert.Equal(2, left.RowCount);
        Assert.Equal(2, left.ColumnCount);
        Assert.Equal(3, left[0, 0]);
        Assert.Equal(6, left[0, 1]);
        Assert.Equal(9, left[1, 0]);
        Assert.Equal(12, left[1, 1]);

        Assert.Equal(1, m[0, 0]);
        Assert.Equal(4, m[1, 1]);
    }

    [Fact]
    public void MultiplyOperator_NullMatrix_ThrowsArgumentNullException()
    {
        RowMajorMatrix<int>? nullMatrix = null;

        Assert.Throws<ArgumentNullException>(() => nullMatrix! * 2);
        Assert.Throws<ArgumentNullException>(() => 2 * nullMatrix!);
    }

    [Theory]
    [InlineData(1, 0.0f)]
    [InlineData(7, -1.0f)]
    [InlineData(8, 1.0f)]
    [InlineData(9, 2.5f)]
    [InlineData(31, -3.25f)]
    [InlineData(32, 0.5f)]
    [InlineData(33, 7.0f)]
    [InlineData(100, -1.0f)]
    [InlineData(100, 1.0f)]
    [InlineData(100, 3.14159f)]
    public void MultiplyByScalar_Float_MatchesReference(int length, float scalar)
    {
        var m = CreateRandomFloatMatrix(1, length, seed: length * 17 + 3);

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyByScalar_Float_PreservesIeee754EdgeCases()
    {
        var m = new RowMajorMatrix<float>(1, 7);
        m[0, 0] = 0.0f;
        m[0, 1] = -0.0f;
        m[0, 2] = 5.0f;
        m[0, 3] = -5.0f;
        m[0, 4] = float.PositiveInfinity;
        m[0, 5] = float.NegativeInfinity;
        m[0, 6] = float.NaN;

        foreach (float scalar in new[] { 0.0f, -0.0f, 1.0f, -1.0f, 2.0f, float.NaN })
        {
            var actual = m.MultiplyBy(scalar);
            for (int i = 0; i < 7; i++)
            {
                float e = m[0, i] * scalar;
                float a = actual[0, i];
                if (float.IsNaN(e))
                    Assert.True(float.IsNaN(a), $"Expected NaN at index {i} for scalar {scalar}, got {a}");
                else
                    Assert.Equal(BitConverter.SingleToInt32Bits(e), BitConverter.SingleToInt32Bits(a));
            }
        }
    }

    [Theory]
    [InlineData(1, 0.0)]
    [InlineData(3, -1.0)]
    [InlineData(4, 1.0)]
    [InlineData(5, 2.5)]
    [InlineData(15, -3.25)]
    [InlineData(16, 0.5)]
    [InlineData(17, 7.0)]
    [InlineData(100, -1.0)]
    [InlineData(100, 1.0)]
    [InlineData(100, 2.718281828459045)]
    public void MultiplyByScalar_Double_MatchesReference(int length, double scalar)
    {
        var m = CreateRandomDoubleMatrix(1, length, seed: length * 23 + 5);

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyByScalar_Double_PreservesIeee754EdgeCases()
    {
        var m = new RowMajorMatrix<double>(1, 7);
        m[0, 0] = 0.0;
        m[0, 1] = -0.0;
        m[0, 2] = 5.0;
        m[0, 3] = -5.0;
        m[0, 4] = double.PositiveInfinity;
        m[0, 5] = double.NegativeInfinity;
        m[0, 6] = double.NaN;

        foreach (double scalar in new[] { 0.0, -0.0, 1.0, -1.0, 2.0, double.NaN })
        {
            var actual = m.MultiplyBy(scalar);
            for (int i = 0; i < 7; i++)
            {
                double e = m[0, i] * scalar;
                double a = actual[0, i];
                if (double.IsNaN(e))
                    Assert.True(double.IsNaN(a), $"Expected NaN at index {i} for scalar {scalar}, got {a}");
                else
                    Assert.Equal(BitConverter.DoubleToInt64Bits(e), BitConverter.DoubleToInt64Bits(a));
            }
        }
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(7, 1)]
    [InlineData(8, -1)]
    [InlineData(9, 8)]
    [InlineData(31, -8)]
    [InlineData(32, 3)]
    [InlineData(33, int.MinValue)]
    [InlineData(65, int.MaxValue)]
    [InlineData(100, -17)]
    public void MultiplyByScalar_Int_MatchesReference(int length, int scalar)
    {
        var m = CreateRandomIntMatrix(1, length, seed: length * 31 + 7);
        if (length > 0)
            m[0, 0] = int.MinValue;
        if (length > 1)
            m[0, 1] = int.MaxValue;

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    [InlineData(16u)]
    [InlineData(0x8000_0000u)]
    [InlineData(uint.MaxValue)]
    [InlineData(1234567u)]
    public void MultiplyByScalar_UInt_MatchesWraparoundReference(uint scalar)
    {
        var rng = new Random(101);
        var m = new RowMajorMatrix<uint>(7, 13);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = unchecked((uint)rng.NextInt64(0, (long)uint.MaxValue + 1));

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Theory]
    [InlineData(1, 0L)]
    [InlineData(3, 1L)]
    [InlineData(4, -1L)]
    [InlineData(5, 16L)]
    [InlineData(7, 7L)]
    [InlineData(8, -7L)]
    [InlineData(9, 0x0000_0001_0000_0003L)]
    [InlineData(17, long.MinValue)]
    [InlineData(33, long.MaxValue)]
    public void MultiplyByScalar_Long_MatchesReference(int length, long scalar)
    {
        var rng = new Random(length * 13 + 11);
        var m = new RowMajorMatrix<long>(1, length);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = rng.NextInt64(long.MinValue, long.MaxValue);
        if (length > 0)
            span[0] = long.MinValue;
        if (length > 1)
            span[1] = long.MaxValue;

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Theory]
    [InlineData(0UL)]
    [InlineData(1UL)]
    [InlineData(64UL)]
    [InlineData(0x8000_0000_0000_0000UL)]
    [InlineData(ulong.MaxValue)]
    [InlineData(0x0000_0000_FFFF_FFFDUL)]
    [InlineData(0x1234_5678_9ABC_DEF1UL)]
    public void MultiplyByScalar_ULong_MatchesWraparoundReference(ulong scalar)
    {
        var rng = new Random(202);
        var m = new RowMajorMatrix<ulong>(5, 11);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Theory]
    [InlineData((short)0)]
    [InlineData((short)1)]
    [InlineData((short)-1)]
    [InlineData((short)8)]
    [InlineData((short)-16)]
    [InlineData((short)3)]
    [InlineData(short.MinValue)]
    public void MultiplyByScalar_Short_MatchesReference(short scalar)
    {
        var rng = new Random(303);
        var m = new RowMajorMatrix<short>(5, 19);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (short)rng.Next(short.MinValue, short.MaxValue + 1);

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Theory]
    [InlineData((ushort)0)]
    [InlineData((ushort)1)]
    [InlineData((ushort)32)]
    [InlineData((ushort)5)]
    [InlineData(ushort.MaxValue)]
    public void MultiplyByScalar_UShort_MatchesReference(ushort scalar)
    {
        var rng = new Random(304);
        var m = new RowMajorMatrix<ushort>(5, 19);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (ushort)rng.Next(0, ushort.MaxValue + 1);

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Theory]
    [InlineData(1, (byte)0)]
    [InlineData(31, (byte)1)]
    [InlineData(32, (byte)255)]
    [InlineData(33, (byte)2)]
    [InlineData(63, (byte)4)]
    [InlineData(64, (byte)128)]
    [InlineData(65, (byte)3)]
    [InlineData(100, (byte)17)]
    public void MultiplyByScalar_Byte_MatchesReference(int length, byte scalar)
    {
        var rng = new Random(length * 7 + 404);
        var m = new RowMajorMatrix<byte>(1, length);
        rng.NextBytes(m.AsSpan());

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Theory]
    [InlineData((sbyte)0)]
    [InlineData((sbyte)1)]
    [InlineData((sbyte)-1)]
    [InlineData((sbyte)4)]
    [InlineData((sbyte)-3)]
    [InlineData(sbyte.MinValue)]
    public void MultiplyByScalar_SByte_MatchesReference(sbyte scalar)
    {
        var rng = new Random(405);
        var m = new RowMajorMatrix<sbyte>(5, 29);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (sbyte)rng.Next(sbyte.MinValue, sbyte.MaxValue + 1);

        var actual = m.MultiplyBy(scalar);
        var expected = ReferenceScale(m, scalar);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyByScalar_NIntAndNUInt_MatchReference()
    {
        var rng = new Random(505);
        var mNInt = new RowMajorMatrix<nint>(5, 13);
        var mNUInt = new RowMajorMatrix<nuint>(5, 13);
        for (int i = 0; i < mNInt.AsSpan().Length; i++)
        {
            mNInt.AsSpan()[i] = rng.Next(-1000, 1000);
            mNUInt.AsSpan()[i] = (nuint)rng.Next(0, 1000);
        }

        AssertMatricesEqual(ReferenceScale(mNInt, (nint)(-7)), mNInt.MultiplyBy((nint)(-7)));
        AssertMatricesEqual(ReferenceScale(mNUInt, (nuint)8), mNUInt.MultiplyBy((nuint)8));
    }

    [Fact]
    public void MultiplyByScalar_Decimal_MatchesGenericReference()
    {
        var rng = new Random(606);
        var m = new RowMajorMatrix<decimal>(9, 11);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (decimal)(rng.Next(-500, 500) / 8.0);

        var actual = m.MultiplyBy(-2.5m);
        var expected = ReferenceScale(m, -2.5m);

        AssertMatricesEqual(expected, actual);
    }

    [Fact]
    public void MultiplyByScalar_LargeParallelPaths_MatchReference()
    {
        // Exceeds ParallelThresholdBytes (2 MB) across multiple types.
        const int rows = 512;
        const int floatCols = 1025; // ~2.1 MB
        var f = CreateRandomFloatMatrix(rows, floatCols, seed: 707);
        AssertMatricesEqual(ReferenceScale(f, 3.5f), f.MultiplyBy(3.5f));
        AssertMatricesEqual(ReferenceScale(f, -1.0f), f.MultiplyBy(-1.0f));

        var iMat = CreateRandomIntMatrix(rows, floatCols, seed: 808);
        AssertMatricesEqual(ReferenceScale(iMat, 5), iMat.MultiplyBy(5));
        AssertMatricesEqual(ReferenceScale(iMat, 8), iMat.MultiplyBy(8));
        AssertMatricesEqual(ReferenceScale(iMat, -1), iMat.MultiplyBy(-1));
        AssertMatricesEqual(ReferenceScale(iMat, 0), iMat.MultiplyBy(0));
        AssertMatricesEqual(ReferenceScale(iMat, 1), iMat.MultiplyBy(1));

        const int longCols = 513; // ~2.1 MB
        var rng = new Random(909);
        var lMat = new RowMajorMatrix<long>(rows, longCols);
        var lSpan = lMat.AsSpan();
        for (int i = 0; i < lSpan.Length; i++)
            lSpan[i] = rng.NextInt64(-100_000, 100_000);
        AssertMatricesEqual(ReferenceScale(lMat, 0x0000_0002_0000_0005L), lMat.MultiplyBy(0x0000_0002_0000_0005L));
        AssertMatricesEqual(ReferenceScale(lMat, 7L), lMat.MultiplyBy(7L));
        AssertMatricesEqual(ReferenceScale(lMat, 16L), lMat.MultiplyBy(16L));

        const int byteCols = 4101; // ~2.1 MB
        var bMat = new RowMajorMatrix<byte>(rows, byteCols);
        rng.NextBytes(bMat.AsSpan());
        AssertMatricesEqual(ReferenceScale(bMat, (byte)2), bMat.MultiplyBy((byte)2));
        AssertMatricesEqual(ReferenceScale(bMat, (byte)3), bMat.MultiplyBy((byte)3));
        AssertMatricesEqual(ReferenceScale(bMat, (byte)4), bMat.MultiplyBy((byte)4));
        AssertMatricesEqual(ReferenceScale(bMat, (byte)255), bMat.MultiplyBy((byte)255));
    }

    [Fact]
    public void MultiplyByScalar_NonTemporalLargePaths_MatchReference()
    {
        // Exceeds NonTemporalThresholdBytes (8 MB) with odd dimensions to exercise
        // leading alignment peel, streaming SIMD body, and scalar tail.
        const int floatCount = 2_100_003; // ~8.4 MB
        var f = CreateRandomFloatMatrix(1, floatCount, seed: 1111);
        AssertMatricesEqual(ReferenceScale(f, 3.5f), f.MultiplyBy(3.5f));
        AssertMatricesEqual(ReferenceScale(f, 1.0f), f.MultiplyBy(1.0f));
        AssertMatricesEqual(ReferenceScale(f, -1.0f), f.MultiplyBy(-1.0f));

        const int doubleCount = 1_050_005; // ~8.4 MB
        var d = CreateRandomDoubleMatrix(1, doubleCount, seed: 1112);
        AssertMatricesEqual(ReferenceScale(d, -2.25), d.MultiplyBy(-2.25));
        AssertMatricesEqual(ReferenceScale(d, -1.0), d.MultiplyBy(-1.0));

        var iMat = CreateRandomIntMatrix(1, floatCount, seed: 1113);
        AssertMatricesEqual(ReferenceScale(iMat, 5), iMat.MultiplyBy(5));
        AssertMatricesEqual(ReferenceScale(iMat, 8), iMat.MultiplyBy(8));
        AssertMatricesEqual(ReferenceScale(iMat, -1), iMat.MultiplyBy(-1));

        var rng = new Random(1114);
        var lMat = new RowMajorMatrix<long>(1, doubleCount);
        var lSpan = lMat.AsSpan();
        for (int i = 0; i < lSpan.Length; i++)
            lSpan[i] = rng.NextInt64(-100_000, 100_000);
        AssertMatricesEqual(ReferenceScale(lMat, 7L), lMat.MultiplyBy(7L));
        AssertMatricesEqual(ReferenceScale(lMat, 0x0000_0002_0000_0005L), lMat.MultiplyBy(0x0000_0002_0000_0005L));
        AssertMatricesEqual(ReferenceScale(lMat, 16L), lMat.MultiplyBy(16L));
        AssertMatricesEqual(ReferenceScale(lMat, -1L), lMat.MultiplyBy(-1L));

        const int shortCount = 4_200_007; // ~8.4 MB
        var sMat = new RowMajorMatrix<short>(1, shortCount);
        var sSpan = sMat.AsSpan();
        for (int i = 0; i < sSpan.Length; i++)
            sSpan[i] = (short)(i * 31 - 123);
        AssertMatricesEqual(ReferenceScale(sMat, (short)3), sMat.MultiplyBy((short)3));
        AssertMatricesEqual(ReferenceScale(sMat, (short)4), sMat.MultiplyBy((short)4));
        AssertMatricesEqual(ReferenceScale(sMat, (short)-1), sMat.MultiplyBy((short)-1));

        const int byteCount = 8_400_011; // ~8.4 MB
        var bMat = new RowMajorMatrix<byte>(1, byteCount);
        rng.NextBytes(bMat.AsSpan());
        AssertMatricesEqual(ReferenceScale(bMat, (byte)2), bMat.MultiplyBy((byte)2));
        AssertMatricesEqual(ReferenceScale(bMat, (byte)3), bMat.MultiplyBy((byte)3));
        AssertMatricesEqual(ReferenceScale(bMat, (byte)4), bMat.MultiplyBy((byte)4));
        AssertMatricesEqual(ReferenceScale(bMat, (byte)255), bMat.MultiplyBy((byte)255));
    }

    [Fact]
    public void MultiplyByScalar_LargeDecimalParallelPath_MatchesReference()
    {
        var rng = new Random(1010);
        var m = new RowMajorMatrix<decimal>(200, 200); // 40,000 elements >= generic parallel threshold
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (decimal)(rng.Next(-100, 100) / 4.0);

        AssertMatricesEqual(ReferenceScale(m, 1.25m), m.MultiplyBy(1.25m));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(199, 199)]
    public void MultiplyByScalar_LargeDecimalOverflow_ThrowsOverflowException(int row, int col)
    {
        var m = new RowMajorMatrix<decimal>(200, 200); // 40,000 elements >= generic parallel threshold
        m[row, col] = decimal.MaxValue;

        Assert.Throws<OverflowException>(() => m.MultiplyBy(2m));
    }

    private static RowMajorMatrix<float> CreateRandomFloatMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<float>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (float)(rng.NextDouble() * 20 - 10);
        return m;
    }

    private static RowMajorMatrix<double> CreateRandomDoubleMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<double>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = rng.NextDouble() * 20 - 10;
        return m;
    }

    private static RowMajorMatrix<int> CreateRandomIntMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new RowMajorMatrix<int>(rows, cols);
        var span = m.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = rng.Next(-100_000, 100_000);
        return m;
    }

    private static RowMajorMatrix<T> ReferenceScale<T>(RowMajorMatrix<T> m, T scalar) where T : INumberBase<T>
    {
        var result = new RowMajorMatrix<T>(m.RowCount, m.ColumnCount);
        for (int r = 0; r < m.RowCount; r++)
        {
            for (int c = 0; c < m.ColumnCount; c++)
                result.UncheckedSet(r, c, m.UncheckedGet(r, c) * scalar);
        }
        return result;
    }

    private static void AssertMatricesEqual<T>(RowMajorMatrix<T> expected, RowMajorMatrix<T> actual) where T : INumberBase<T>
    {
        Assert.Equal(expected.RowCount, actual.RowCount);
        Assert.Equal(expected.ColumnCount, actual.ColumnCount);
        Assert.True(expected.AsSpan().SequenceEqual(actual.AsSpan()));
    }
}
