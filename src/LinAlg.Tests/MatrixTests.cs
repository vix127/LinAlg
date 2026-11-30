using LinAlg;

namespace LinAlg.Tests;

public class MatrixTests
{
    [Fact]
    public void Constructor_ValidDimensions_SetsProperties()
    {
        const int rows = 2;
        const int columns = 3;
        const int flattenedLength = rows * columns;

        var m = new Matrix<int>(rows, columns);

        Assert.Equal(rows, m.RowCount);
        Assert.Equal(columns, m.ColumnCount);
        Assert.Equal(flattenedLength, m.FlattenedLength);
    }

    [Fact]
    public void Constructor_ZeroDimensions_CreatesEmptyMatrix()
    {
        const int rows = 0;
        const int columns = 5;
        const int flattenedLength = rows * columns;

        var m = new Matrix<int>(rows, columns);

        Assert.Equal(rows, m.RowCount);
        Assert.Equal(columns, m.ColumnCount);
        Assert.Equal(flattenedLength, m.FlattenedLength);
    }

    [Theory]
    [InlineData(-1, 2)]
    [InlineData(2, -1)]
    [InlineData(-1, -1)]
    public void Constructor_NegativeDimension_Throws(int rows, int columns)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new Matrix<int>(rows, columns));
    }

    [Fact]
    public void Constructor_Overflow_Throws()
    {
        Assert.Throws<OverflowException>(() => new Matrix<int>(50000, 50000));
    }

    [Fact]
    public void Indexer_SetAndGet_ReturnsValue()
    {
        var m = new Matrix<int>(2, 2);

        m[0, 0] = 42;
        m[1, 1] = 7;

        Assert.Equal(42, m[0, 0]);
        Assert.Equal(7, m[1, 1]);
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, -1)]
    [InlineData(2, 0)]
    [InlineData(0, 2)]
    public void Indexer_GetOutOfBounds_Throws(int row, int column)
    {
        var m = new Matrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[row, column]);
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, -1)]
    [InlineData(2, 0)]
    [InlineData(0, 2)]
    public void Indexer_SetOutOfBounds_Throws(int row, int column)
    {
        var m = new Matrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => m[row, column] = 1);
    }

    [Fact]
    public void UncheckedGetSet_WritesAndReadsValue()
    {
        var m = new Matrix<int>(2, 2);

        m.UncheckedSet(1, 0, 99);

        Assert.Equal(99, m.UncheckedGet(1, 0));
    }

    [Fact]
    public void AsSpan_HasCorrectLength()
    {
        var m = new Matrix<int>(2, 3);

        Assert.Equal(6, m.AsSpan().Length);
    }

    [Fact]
    public void AsSpan_MutationReflectsInMatrix()
    {
        var m = new Matrix<int>(1, 2);
        m[0, 0] = 1;
        m[0, 1] = 2;

        var span = m.AsSpan();
        span[0] = 10;
        span[1] = 20;

        Assert.Equal(10, m[0, 0]);
        Assert.Equal(20, m[0, 1]);
    }

    [Fact]
    public void AsSpan_MatrixMutationReflectsInSpan()
    {
        var m = new Matrix<int>(1, 2);
        var span = m.AsSpan();

        m[0, 1] = 5;

        Assert.Equal(5, span[1]);
    }
}