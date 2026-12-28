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

        var m = new RowMajorMatrix<int>(rows, columns);

        Assert.Equal(rows, m.RowCount);
        Assert.Equal(columns, m.ColumnCount);
        Assert.Equal(flattenedLength, m.FlattenedLength);
    }

    [Theory]
    [InlineData(2, 2, true)]
    [InlineData(2, 3, false)]
    [InlineData(3, 2, false)]
    [InlineData(0, 0, true)]
    public void IsSquare_ReflectsDimensions(int rows, int columns, bool expected)
    {
        var m = new RowMajorMatrix<int>(rows, columns);

        Assert.Equal(expected, m.IsSquare);
    }

    [Fact]
    public void Constructor_ZeroDimensions_CreatesEmptyMatrix()
    {
        const int rows = 0;
        const int columns = 5;
        const int flattenedLength = rows * columns;

        var m = new RowMajorMatrix<int>(rows, columns);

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
        Assert.Throws<ArgumentOutOfRangeException>(() => new RowMajorMatrix<int>(rows, columns));
    }

    [Fact]
    public void Constructor_Overflow_Throws()
    {
        Assert.Throws<OverflowException>(() => new RowMajorMatrix<int>(50000, 50000));
    }

    [Fact]
    public void Indexer_SetAndGet_ReturnsValue()
    {
        var m = new RowMajorMatrix<int>(2, 2);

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
        var m = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[row, column]);
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, -1)]
    [InlineData(2, 0)]
    [InlineData(0, 2)]
    public void Indexer_SetOutOfBounds_Throws(int row, int column)
    {
        var m = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => m[row, column] = 1);
    }

    [Fact]
    public void RowIndexer_Get_ReturnsRowElementsInOrder()
    {
        var m = new RowMajorMatrix<int>(3, 2);
        m[0, 0] = 1; m[0, 1] = 2;
        m[1, 0] = 3; m[1, 1] = 4;
        m[2, 0] = 5; m[2, 1] = 6;

        Span<int> row = m[1];

        Assert.Equal(2, row.Length);
        Assert.Equal(3, row[0]);
        Assert.Equal(4, row[1]);
    }

    [Fact]
    public void RowIndexer_Get_ReflectsMatrixMutation()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        Span<int> row = m[0];

        m[0, 1] = 42;

        Assert.Equal(42, row[1]);
    }

    [Fact]
    public void RowIndexer_Get_WritesThroughToMatrix()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        Span<int> row = m[1];

        row[0] = 5;
        row[1] = 6;

        Assert.Equal(5, m[1, 0]);
        Assert.Equal(6, m[1, 1]);
        Assert.Equal(0, m[0, 0]);
    }

    [Fact]
    public void RowIndexer_Set_ReplacesEntireRow()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[1, 0] = 9; m[1, 1] = 9; m[1, 2] = 9;

        m[1] = new[] { 1, 2, 3 };

        Assert.Equal(1, m[1, 0]);
        Assert.Equal(2, m[1, 1]);
        Assert.Equal(3, m[1, 2]);
        Assert.Equal(0, m[0, 0]);
        Assert.Equal(0, m[2, 2]);
    }

    [Fact]
    public void RowIndexer_SetFromAnotherRow_CopiesValues()
    {
        var m = new RowMajorMatrix<int>(2, 3);
        m[0, 0] = 1; m[0, 1] = 2; m[0, 2] = 3;

        m[1] = m[0];
        m[0] = new[] { 4, 5, 6 };

        Assert.Equal(4, m[0, 0]);
        Assert.Equal(1, m[1, 0]);
        Assert.Equal(2, m[1, 1]);
        Assert.Equal(3, m[1, 2]);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void RowIndexer_GetOutOfBounds_Throws(int row)
    {
        var m = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[row]);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void RowIndexer_SetOutOfBounds_Throws(int row)
    {
        var m = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => m[row] = new[] { 1, 2 });
    }

    [Theory]
    [InlineData(1)] // shorter than row
    [InlineData(3)] // longer than row
    public void RowIndexer_SetWrongLength_ThrowsAndLeavesRowUnchanged(int length)
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 1; m[0, 1] = 2;

        Assert.Throws<ArgumentException>(() => m[0] = new int[length]);

        Assert.Equal(1, m[0, 0]);
        Assert.Equal(2, m[0, 1]);
    }

    [Fact]
    public void RowIndexer_ZeroColumns_GetReturnsEmptySpan()
    {
        var m = new RowMajorMatrix<int>(2, 0);

        Assert.Empty(m[0].ToArray());
    }

    [Fact]
    public void RowIndexer_ZeroColumns_SetEmpty_DoesNotThrow()
    {
        var m = new RowMajorMatrix<int>(2, 0);

        m[0] = Array.Empty<int>();
    }

    [Fact]
    public void IndexRowIndexer_GetFromStart_ReturnsRow()
    {
        var m = new RowMajorMatrix<int>(3, 2);
        m[0, 0] = 1; m[0, 1] = 2;
        m[1, 0] = 3; m[1, 1] = 4;
        m[2, 0] = 5; m[2, 1] = 6;

        Span<int> row = m[new Index(1)];

        Assert.Equal(2, row.Length);
        Assert.Equal(3, row[0]);
        Assert.Equal(4, row[1]);
    }

    [Fact]
    public void IndexRowIndexer_GetFromEnd_ReturnsRow()
    {
        var m = new RowMajorMatrix<int>(3, 2);
        m[0, 0] = 1; m[0, 1] = 2;
        m[1, 0] = 3; m[1, 1] = 4;
        m[2, 0] = 5; m[2, 1] = 6;

        Span<int> last = m[^1];
        Span<int> secondLast = m[^2];

        Assert.Equal(5, last[0]);
        Assert.Equal(6, last[1]);
        Assert.Equal(3, secondLast[0]);
        Assert.Equal(4, secondLast[1]);
    }

    [Fact]
    public void IndexRowIndexer_Get_WritesThroughToMatrix()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        Span<int> row = m[^1];

        row[0] = 5;
        row[1] = 6;

        Assert.Equal(5, m[1, 0]);
        Assert.Equal(6, m[1, 1]);
        Assert.Equal(0, m[0, 0]);
    }

    [Fact]
    public void IndexRowIndexer_Set_ReplacesEntireRow()
    {
        var m = new RowMajorMatrix<int>(3, 2);
        m[2, 0] = 9; m[2, 1] = 9;

        m[^1] = new[] { 1, 2 };

        Assert.Equal(1, m[2, 0]);
        Assert.Equal(2, m[2, 1]);
        Assert.Equal(0, m[0, 0]);
        Assert.Equal(0, m[1, 0]);
    }

    [Fact]
    public void IndexRowIndexer_SetFromStart_ReplacesEntireRow()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 9; m[0, 1] = 9;

        m[new Index(0)] = new[] { 4, 5 };

        Assert.Equal(4, m[0, 0]);
        Assert.Equal(5, m[0, 1]);
        Assert.Equal(0, m[1, 0]);
    }

    [Fact]
    public void IndexRowIndexer_FromEndZero_Throws()
    {
        var m = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[^0]);
        Assert.Throws<IndexOutOfRangeException>(() => m[^0] = new[] { 1, 2 });
    }

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    public void IndexRowIndexer_FromEndOutOfBounds_Throws(int fromEnd)
    {
        var m = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[new Index(fromEnd, fromEnd: true)]);
        Assert.Throws<IndexOutOfRangeException>(() => m[new Index(fromEnd, fromEnd: true)] = new[] { 1, 2 });
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void IndexRowIndexer_FromStartOutOfBounds_Throws(int row)
    {
        var m = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[new Index(row)]);
        Assert.Throws<IndexOutOfRangeException>(() => m[new Index(row)] = new[] { 1, 2 });
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void IndexRowIndexer_SetWrongLength_ThrowsAndLeavesRowUnchanged(int length)
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[1, 0] = 1; m[1, 1] = 2;

        Assert.Throws<ArgumentException>(() => m[^1] = new int[length]);

        Assert.Equal(1, m[1, 0]);
        Assert.Equal(2, m[1, 1]);
    }

    [Fact]
    public void IndexRowIndexer_ZeroColumns_GetReturnsEmptySpan()
    {
        var m = new RowMajorMatrix<int>(2, 0);

        Assert.Empty(m[^1].ToArray());
    }

    [Fact]
    public void UncheckedGetSet_WritesAndReadsValue()
    {
        var m = new RowMajorMatrix<int>(2, 2);

        m.UncheckedSet(1, 0, 99);

        Assert.Equal(99, m.UncheckedGet(1, 0));
    }

    [Fact]
    public void AsSpan_HasCorrectLength()
    {
        var m = new RowMajorMatrix<int>(2, 3);

        Assert.Equal(6, m.AsSpan().Length);
    }

    [Fact]
    public void AsSpan_MutationReflectsInMatrix()
    {
        var m = new RowMajorMatrix<int>(1, 2);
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
        var m = new RowMajorMatrix<int>(1, 2);
        var span = m.AsSpan();

        m[0, 1] = 5;

        Assert.Equal(5, span[1]);
    }

    [Fact]
    public void Transpose_NonSquareMatrix_SwapsDimensionsAndValues()
    {
        var m = new RowMajorMatrix<int>(2, 3);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[0, 2] = 3;
        m[1, 0] = 4;
        m[1, 1] = 5;
        m[1, 2] = 6;

        var transposed = m.Transpose();

        Assert.Equal(3, transposed.RowCount);
        Assert.Equal(2, transposed.ColumnCount);

        Assert.Equal(1, transposed[0, 0]);
        Assert.Equal(4, transposed[0, 1]);
        Assert.Equal(2, transposed[1, 0]);
        Assert.Equal(5, transposed[1, 1]);
        Assert.Equal(3, transposed[2, 0]);
        Assert.Equal(6, transposed[2, 1]);
    }

    [Fact]
    public void Transpose_SquareMatrix_SwapsElements()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[1, 0] = 3;
        m[1, 1] = 4;

        var transposed = m.Transpose();

        Assert.Equal(2, transposed.RowCount);
        Assert.Equal(2, transposed.ColumnCount);

        Assert.Equal(1, transposed[0, 0]);
        Assert.Equal(3, transposed[0, 1]);
        Assert.Equal(2, transposed[1, 0]);
        Assert.Equal(4, transposed[1, 1]);
    }

    [Theory]
    [InlineData(0, 5)]
    [InlineData(5, 0)]
    [InlineData(0, 0)]
    public void Transpose_EmptyMatrix_ReturnsEmptyMatrixWithSwappedDimensions(int rows, int columns)
    {
        var m = new RowMajorMatrix<int>(rows, columns);

        var transposed = m.Transpose();

        Assert.Equal(columns, transposed.RowCount);
        Assert.Equal(rows, transposed.ColumnCount);
        Assert.Equal(0, transposed.FlattenedLength);
    }

    [Fact]
    public void Transpose_DoesNotModifyOriginal()
    {
        var m = new RowMajorMatrix<int>(1, 2);
        m[0, 0] = 1;
        m[0, 1] = 2;

        var transposed = m.Transpose();

        Assert.Equal(1, m.RowCount);
        Assert.Equal(2, m.ColumnCount);
        Assert.Equal(1, m[0, 0]);
        Assert.Equal(2, m[0, 1]);

        transposed[0, 0] = 10;
        Assert.Equal(1, m[0, 0]);
    }

    [Fact]
    public void TransposeInPlace_SquareMatrix_SwapsElements()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1; m[0, 1] = 2; m[0, 2] = 3;
        m[1, 0] = 4; m[1, 1] = 5; m[1, 2] = 6;
        m[2, 0] = 7; m[2, 1] = 8; m[2, 2] = 9;

        m.TransposeInPlace();

        Assert.Equal(1, m[0, 0]);
        Assert.Equal(4, m[0, 1]);
        Assert.Equal(7, m[0, 2]);
        Assert.Equal(2, m[1, 0]);
        Assert.Equal(5, m[1, 1]);
        Assert.Equal(8, m[1, 2]);
        Assert.Equal(3, m[2, 0]);
        Assert.Equal(6, m[2, 1]);
        Assert.Equal(9, m[2, 2]);
    }

    [Fact]
    public void TransposeInPlace_EmptySquareMatrix_DoesNothing()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        m.TransposeInPlace();

        Assert.Equal(0, m.RowCount);
        Assert.Equal(0, m.ColumnCount);
    }

    [Fact]
    public void TransposeInPlace_NonSquareMatrix_Throws()
    {
        var m = new RowMajorMatrix<int>(2, 3);

        Assert.Throws<InvalidOperationException>(() => m.TransposeInPlace());
    }

    [Fact]
    public void Add_SameDimensions_ReturnsElementWiseSum()
    {
        var a = new RowMajorMatrix<int>(2, 3);
        a[0, 0] = 1; a[0, 1] = 2; a[0, 2] = 3;
        a[1, 0] = 4; a[1, 1] = 5; a[1, 2] = 6;

        var b = new RowMajorMatrix<int>(2, 3);
        b[0, 0] = 10; b[0, 1] = 20; b[0, 2] = 30;
        b[1, 0] = 40; b[1, 1] = 50; b[1, 2] = 60;

        var result = a.Add(b);

        Assert.Equal(2, result.RowCount);
        Assert.Equal(3, result.ColumnCount);
        Assert.Equal(11, result[0, 0]);
        Assert.Equal(22, result[0, 1]);
        Assert.Equal(33, result[0, 2]);
        Assert.Equal(44, result[1, 0]);
        Assert.Equal(55, result[1, 1]);
        Assert.Equal(66, result[1, 2]);
    }

    [Fact]
    public void Add_ForeignMatrixOperand_UsesElementWisePath()
    {
        IMatrix<int> other = new RowMajorSquareMatrix<int>(2);
        other[0, 0] = 5; other[0, 1] = 6;
        other[1, 0] = 7; other[1, 1] = 8;

        var a = new RowMajorMatrix<int>(2, 2);
        a[0, 0] = 1; a[0, 1] = 2;
        a[1, 0] = 3; a[1, 1] = 4;

        IMatrix<int> result = a.Add(other);

        Assert.Equal(6, result[0, 0]);
        Assert.Equal(8, result[0, 1]);
        Assert.Equal(10, result[1, 0]);
        Assert.Equal(12, result[1, 1]);
    }

    [Fact]
    public void Add_NullOperand_ThrowsArgumentNullException()
    {
        var a = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<ArgumentNullException>(() => a.Add(null!));
    }

    [Fact]
    public void Add_DoesNotModifyOperands()
    {
        var a = new RowMajorMatrix<int>(2, 2);
        a[0, 0] = 1; a[0, 1] = 2;
        a[1, 0] = 3; a[1, 1] = 4;

        var b = new RowMajorMatrix<int>(2, 2);
        b[0, 0] = 5; b[0, 1] = 6;
        b[1, 0] = 7; b[1, 1] = 8;

        _ = a.Add(b);

        Assert.Equal(1, a[0, 0]);
        Assert.Equal(5, b[0, 0]);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 3)]
    [InlineData(3, 0)]
    public void Add_EmptyMatrices_ReturnsEmptyMatrix(int rows, int columns)
    {
        var a = new RowMajorMatrix<int>(rows, columns);
        var b = new RowMajorMatrix<int>(rows, columns);

        var result = a.Add(b);

        Assert.Equal(rows, result.RowCount);
        Assert.Equal(columns, result.ColumnCount);
        Assert.Equal(0, result.FlattenedLength);
    }

    [Theory]
    [InlineData(2, 3, 3, 2)]
    [InlineData(2, 2, 2, 3)]
    [InlineData(2, 2, 3, 2)]
    public void Add_MismatchedDimensions_ThrowsArgumentException(int rowsA, int colsA, int rowsB, int colsB)
    {
        var a = new RowMajorMatrix<int>(rowsA, colsA);
        var b = new RowMajorMatrix<int>(rowsB, colsB);

        Assert.Throws<ArgumentException>(() => a.Add(b));
    }

    [Fact]
    public void Subtract_SameDimensions_ReturnsElementWiseDifference()
    {
        var a = new RowMajorMatrix<int>(2, 3);
        a[0, 0] = 10; a[0, 1] = 20; a[0, 2] = 30;
        a[1, 0] = 40; a[1, 1] = 50; a[1, 2] = 60;

        var b = new RowMajorMatrix<int>(2, 3);
        b[0, 0] = 1; b[0, 1] = 2; b[0, 2] = 3;
        b[1, 0] = 4; b[1, 1] = 5; b[1, 2] = 6;

        var result = a.Subtract(b);

        Assert.Equal(2, result.RowCount);
        Assert.Equal(3, result.ColumnCount);
        Assert.Equal(9, result[0, 0]);
        Assert.Equal(18, result[0, 1]);
        Assert.Equal(27, result[0, 2]);
        Assert.Equal(36, result[1, 0]);
        Assert.Equal(45, result[1, 1]);
        Assert.Equal(54, result[1, 2]);
    }

    [Fact]
    public void Subtract_ForeignMatrixOperand_UsesElementWisePath()
    {
        IMatrix<int> other = new RowMajorSquareMatrix<int>(2);
        other[0, 0] = 1; other[0, 1] = 2;
        other[1, 0] = 3; other[1, 1] = 4;

        var a = new RowMajorMatrix<int>(2, 2);
        a[0, 0] = 10; a[0, 1] = 20;
        a[1, 0] = 30; a[1, 1] = 40;

        IMatrix<int> result = a.Subtract(other);

        Assert.Equal(9, result[0, 0]);
        Assert.Equal(18, result[0, 1]);
        Assert.Equal(27, result[1, 0]);
        Assert.Equal(36, result[1, 1]);
    }

    [Fact]
    public void Subtract_NullOperand_ThrowsArgumentNullException()
    {
        var a = new RowMajorMatrix<int>(2, 2);

        Assert.Throws<ArgumentNullException>(() => a.Subtract(null!));
    }

    [Fact]
    public void Subtract_DoesNotModifyOperands()
    {
        var a = new RowMajorMatrix<int>(2, 2);
        a[0, 0] = 5; a[0, 1] = 6;
        a[1, 0] = 7; a[1, 1] = 8;

        var b = new RowMajorMatrix<int>(2, 2);
        b[0, 0] = 1; b[0, 1] = 2;
        b[1, 0] = 3; b[1, 1] = 4;

        _ = a.Subtract(b);

        Assert.Equal(5, a[0, 0]);
        Assert.Equal(1, b[0, 0]);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 3)]
    [InlineData(3, 0)]
    public void Subtract_EmptyMatrices_ReturnsEmptyMatrix(int rows, int columns)
    {
        var a = new RowMajorMatrix<int>(rows, columns);
        var b = new RowMajorMatrix<int>(rows, columns);

        var result = a.Subtract(b);

        Assert.Equal(rows, result.RowCount);
        Assert.Equal(columns, result.ColumnCount);
        Assert.Equal(0, result.FlattenedLength);
    }

    [Theory]
    [InlineData(2, 3, 3, 2)]
    [InlineData(2, 2, 2, 3)]
    [InlineData(2, 2, 3, 2)]
    public void Subtract_MismatchedDimensions_ThrowsArgumentException(int rowsA, int colsA, int rowsB, int colsB)
    {
        var a = new RowMajorMatrix<int>(rowsA, colsA);
        var b = new RowMajorMatrix<int>(rowsB, colsB);

        Assert.Throws<ArgumentException>(() => a.Subtract(b));
    }

    [Fact]
    public void AdditionOperator_ReturnsElementWiseSum()
    {
        var a = new RowMajorMatrix<int>(2, 2);
        a[0, 0] = 1; a[0, 1] = 2;
        a[1, 0] = 3; a[1, 1] = 4;

        var b = new RowMajorMatrix<int>(2, 2);
        b[0, 0] = 5; b[0, 1] = 6;
        b[1, 0] = 7; b[1, 1] = 8;

        var result = a + b;

        Assert.Equal(2, result.RowCount);
        Assert.Equal(2, result.ColumnCount);
        Assert.Equal(6, result[0, 0]);
        Assert.Equal(8, result[0, 1]);
        Assert.Equal(10, result[1, 0]);
        Assert.Equal(12, result[1, 1]);
    }

    [Fact]
    public void SubtractionOperator_ReturnsElementWiseDifference()
    {
        var a = new RowMajorMatrix<int>(2, 2);
        a[0, 0] = 10; a[0, 1] = 20;
        a[1, 0] = 30; a[1, 1] = 40;

        var b = new RowMajorMatrix<int>(2, 2);
        b[0, 0] = 1; b[0, 1] = 2;
        b[1, 0] = 3; b[1, 1] = 4;

        var result = a - b;

        Assert.Equal(2, result.RowCount);
        Assert.Equal(2, result.ColumnCount);
        Assert.Equal(9, result[0, 0]);
        Assert.Equal(18, result[0, 1]);
        Assert.Equal(27, result[1, 0]);
        Assert.Equal(36, result[1, 1]);
    }

    [Fact]
    public void AdditionAndSubtractionOperators_NullOperand_ThrowArgumentNullException()
    {
        RowMajorMatrix<int>? nullMatrix = null;
        var matrix = new RowMajorMatrix<int>(1, 1);

        Assert.Throws<ArgumentNullException>(() => nullMatrix! + matrix);
        Assert.Throws<ArgumentNullException>(() => matrix + nullMatrix!);
        Assert.Throws<ArgumentNullException>(() => nullMatrix! - matrix);
        Assert.Throws<ArgumentNullException>(() => matrix - nullMatrix!);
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
    public void IsDiagonal_DiagonalMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[1, 1] = 2;
        m[2, 2] = 3;

        Assert.True(m.IsDiagonal());
    }

    [Fact]
    public void IsDiagonal_ZeroMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);

        Assert.True(m.IsDiagonal());
    }

    [Fact]
    public void IsDiagonal_OffDiagonalNonZero_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 1] = 1;

        Assert.False(m.IsDiagonal());
    }

    [Fact]
    public void IsDiagonal_SingleElement_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 5;

        Assert.True(m.IsDiagonal());
    }

    [Fact]
    public void IsDiagonal_EmptyMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        Assert.True(m.IsDiagonal());
    }

    [Fact]
    public void IsDiagonal_RectangularMatrixWithOnlyDiagonalNonZero_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(2, 3);
        m[0, 0] = 1;
        m[1, 1] = 2;

        Assert.True(m.IsDiagonal());
    }

    [Fact]
    public void IsDiagonal_RectangularMatrixWithOffDiagonalNonZero_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(2, 3);
        m[0, 0] = 1;
        m[0, 2] = 2;

        Assert.False(m.IsDiagonal());
    }

    [Fact]
    public void IsIdentity_IdentityMatrix_ReturnsTrue()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<int>(3, 3));

        Assert.True(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_DoubleIdentity_ReturnsTrue()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<double>(2, 2));

        Assert.True(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_ZeroMatrix_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(3, 3);

        Assert.False(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_MissingDiagonalOne_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[1, 1] = 1;
        m[2, 2] = 2;

        Assert.False(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_OffDiagonalNonZero_ReturnsFalse()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<int>(3, 3));
        m[0, 1] = 1;

        Assert.False(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_NonSquareMatrix_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(2, 3);

        Assert.False(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_SingleOne_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 1;

        Assert.True(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_SingleNonOne_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 2;

        Assert.False(m.IsIdentity());
    }

    [Fact]
    public void IsIdentity_EmptyMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        Assert.True(m.IsIdentity());
    }

    [Fact]
    public void IsSymmetric_SymmetricMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[0, 2] = 3;
        m[1, 0] = 2;
        m[1, 1] = 4;
        m[1, 2] = 5;
        m[2, 0] = 3;
        m[2, 1] = 5;
        m[2, 2] = 6;

        Assert.True(m.IsSymmetric());
    }

    [Fact]
    public void IsSymmetric_IdentityMatrix_ReturnsTrue()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<int>(3, 3));

        Assert.True(m.IsSymmetric());
    }

    [Fact]
    public void IsSymmetric_DiagonalMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[1, 1] = 2;
        m[2, 2] = 3;

        Assert.True(m.IsSymmetric());
    }

    [Fact]
    public void IsSymmetric_AsymmetricMatrix_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 1] = 1;
        m[1, 0] = 2;

        Assert.False(m.IsSymmetric());
    }

    [Fact]
    public void IsSymmetric_NonSquareMatrix_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(2, 3);

        Assert.False(m.IsSymmetric());
    }

    [Fact]
    public void IsSymmetric_SingleElement_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 5;

        Assert.True(m.IsSymmetric());
    }

    [Fact]
    public void IsSymmetric_EmptyMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        Assert.True(m.IsSymmetric());
    }

    [Fact]
    public void IsSymmetric_DoubleMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<double>(2, 2);
        m[0, 0] = 1.5;
        m[0, 1] = -2.5;
        m[1, 0] = -2.5;
        m[1, 1] = 3.5;

        Assert.True(m.IsSymmetric());
    }

    [Fact]
    public void IsUpperTriangular_UpperTriangularMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[0, 2] = 3;
        m[1, 1] = 4;
        m[1, 2] = 5;
        m[2, 2] = 6;

        Assert.True(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_IdentityMatrix_ReturnsTrue()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<int>(3, 3));

        Assert.True(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_DiagonalMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[1, 1] = 2;
        m[2, 2] = 3;

        Assert.True(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_ZeroMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);

        Assert.True(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_LowerTriangularMatrix_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[1, 0] = 2;
        m[1, 1] = 3;
        m[2, 0] = 4;
        m[2, 1] = 5;
        m[2, 2] = 6;

        Assert.False(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_SingleElement_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 5;

        Assert.True(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_EmptyMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        Assert.True(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_WideRectangularMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(2, 3);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[0, 2] = 3;
        m[1, 1] = 4;
        m[1, 2] = 5;

        Assert.True(m.IsUpperTriangular());
    }

    [Fact]
    public void IsUpperTriangular_TallRectangularMatrixWithBelowDiagonalValue_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(3, 2);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[1, 1] = 3;
        m[2, 0] = 4;
        m[2, 1] = 5;

        Assert.False(m.IsUpperTriangular());
    }

    [Fact]
    public void IsLowerTriangular_LowerTriangularMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[1, 0] = 2;
        m[1, 1] = 3;
        m[2, 0] = 4;
        m[2, 1] = 5;
        m[2, 2] = 6;

        Assert.True(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_IdentityMatrix_ReturnsTrue()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<int>(3, 3));

        Assert.True(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_DiagonalMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[1, 1] = 2;
        m[2, 2] = 3;

        Assert.True(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_ZeroMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);

        Assert.True(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_UpperTriangularMatrix_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[0, 2] = 3;
        m[1, 1] = 4;
        m[1, 2] = 5;
        m[2, 2] = 6;

        Assert.False(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_SingleElement_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 5;

        Assert.True(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_EmptyMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        Assert.True(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_TallRectangularMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 2);
        m[0, 0] = 1;
        m[1, 0] = 2;
        m[1, 1] = 3;
        m[2, 0] = 4;
        m[2, 1] = 5;

        Assert.True(m.IsLowerTriangular());
    }

    [Fact]
    public void IsLowerTriangular_WideRectangularMatrixWithAboveDiagonalValue_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(2, 3);
        m[0, 0] = 1;
        m[0, 1] = 2;
        m[0, 2] = 3;
        m[1, 1] = 4;
        m[1, 2] = 5;

        Assert.False(m.IsLowerTriangular());
    }

    [Fact]
    public void IsScalar_ScalarMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 5;
        m[1, 1] = 5;
        m[2, 2] = 5;

        Assert.True(m.IsScalar());
    }

    [Fact]
    public void IsScalar_DoubleScalarMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<double>(2, 2);
        m[0, 0] = 2.5;
        m[1, 1] = 2.5;

        Assert.True(m.IsScalar());
    }

    [Fact]
    public void IsScalar_IdentityMatrix_ReturnsTrue()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<int>(3, 3));

        Assert.True(m.IsScalar());
    }

    [Fact]
    public void IsScalar_ZeroMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(3, 3);

        Assert.True(m.IsScalar());
    }

    [Fact]
    public void IsScalar_SingleElement_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 7;

        Assert.True(m.IsScalar());
    }

    [Fact]
    public void IsScalar_EmptyMatrix_ReturnsTrue()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        Assert.True(m.IsScalar());
    }

    [Fact]
    public void IsScalar_DiagonalElementsNotEqual_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 5;
        m[1, 1] = 6;
        m[2, 2] = 5;

        Assert.False(m.IsScalar());
    }

    [Fact]
    public void IsScalar_OffDiagonalNonZero_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 5;
        m[0, 1] = 1;
        m[1, 1] = 5;

        Assert.False(m.IsScalar());
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    [InlineData(1, 2)]
    public void IsScalar_NonSquareMatrix_ReturnsFalse(int rows, int columns)
    {
        var m = new RowMajorMatrix<int>(rows, columns);
        int diagonal = Math.Min(rows, columns);

        for (int i = 0; i < diagonal; i++)
        {
            m[i, i] = 5;
        }

        Assert.False(m.IsScalar());
    }

    [Fact]
    public void Trace_SquareMatrix_ReturnsSumOfMainDiagonal()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 1; m[0, 1] = 10; m[0, 2] = 20;
        m[1, 0] = 30; m[1, 1] = 2; m[1, 2] = 40;
        m[2, 0] = 50; m[2, 1] = 60; m[2, 2] = 3;

        Assert.Equal(6, m.Trace());
    }

    [Fact]
    public void Trace_DoubleMatrix_ReturnsSumOfMainDiagonal()
    {
        var m = new RowMajorMatrix<double>(2, 2);
        m[0, 0] = 1.5;
        m[0, 1] = 100.0;
        m[1, 0] = -100.0;
        m[1, 1] = 2.5;

        Assert.Equal(4.0, m.Trace());
    }

    [Fact]
    public void Trace_IdentityMatrix_ReturnsDimension()
    {
        var m = Matrix.IdentityMatrixOf(new RowMajorMatrix<int>(3, 3));

        Assert.Equal(3, m.Trace());
    }

    [Fact]
    public void Trace_SingleElement_ReturnsElement()
    {
        var m = new RowMajorMatrix<int>(1, 1);
        m[0, 0] = 7;

        Assert.Equal(7, m.Trace());
    }

    [Fact]
    public void Trace_EmptyMatrix_ReturnsZero()
    {
        var m = new RowMajorMatrix<int>(0, 0);

        Assert.Equal(0, m.Trace());
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    public void Trace_NonSquareMatrix_Throws(int rows, int columns)
    {
        var m = new RowMajorMatrix<int>(rows, columns);

        Assert.Throws<InvalidOperationException>(() => m.Trace());
    }

    [Fact]
    public void Determinant_2x2_ReturnsDet()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 1; m[0, 1] = 2;
        m[1, 0] = 3; m[1, 1] = 4;

        Assert.Equal(-2, m.Determinant());
    }

    [Fact]
    public void Determinant_3x3_ReturnsDet()
    {
        var m = new RowMajorMatrix<int>(3, 3);
        m[0, 0] = 6; m[0, 1] = 1; m[0, 2] = 1;
        m[1, 0] = 4; m[1, 1] = -2; m[1, 2] = 5;
        m[2, 0] = 2; m[2, 1] = 8; m[2, 2] = 7;

        Assert.Equal(-306, m.Determinant());
    }

    [Fact]
    public void Determinant_4x4_ThrowsNotImplementedException()
    {
        var m = new RowMajorMatrix<int>(4, 4);

        Assert.Throws<NotImplementedException>(() => m.Determinant());
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    public void Determinant_NonSquareMatrix_ThrowsInvalidOperationException(int rows, int columns)
    {
        var m = new RowMajorMatrix<int>(rows, columns);

        Assert.Throws<InvalidOperationException>(() => m.Determinant());
    }

    [Theory]
    [InlineData(1, 2)]
    [InlineData(2, 4)]
    [InlineData(3, 6)]
    public void IsSingular_SquareMatrixWithZeroDeterminant_ReturnsTrue(int firstRowValue, int secondRowValue)
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 1; m[0, 1] = 2;
        m[1, 0] = firstRowValue; m[1, 1] = secondRowValue;

        Assert.True(m.IsSingular());
    }

    [Fact]
    public void IsSingular_SquareMatrixWithNonZeroDeterminant_ReturnsFalse()
    {
        var m = new RowMajorMatrix<int>(2, 2);
        m[0, 0] = 1; m[0, 1] = 2;
        m[1, 0] = 3; m[1, 1] = 4;

        Assert.False(m.IsSingular());
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    public void IsSingular_NonSquareMatrix_ThrowsInvalidOperationException(int rows, int columns)
    {
        var m = new RowMajorMatrix<int>(rows, columns);

        Assert.Throws<InvalidOperationException>(() => m.IsSingular());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(63)]
    [InlineData(64)]
    [InlineData(65)]
    [InlineData(100)]
    public void IsZero_ZeroMatrix_ReturnsTrue(int length)
    {
        var m = new RowMajorMatrix<int>(1, length);

        Assert.True(m.IsZero());
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(7, 0)]
    [InlineData(7, 6)]
    [InlineData(8, 0)]
    [InlineData(8, 7)]
    [InlineData(9, 0)]
    [InlineData(9, 8)]
    [InlineData(32, 0)]
    [InlineData(32, 31)]
    [InlineData(33, 0)]
    [InlineData(33, 16)]
    [InlineData(33, 32)]
    [InlineData(100, 50)]
    public void IsZero_SingleNonZeroElement_ReturnsFalse(int length, int index)
    {
        var m = new RowMajorMatrix<int>(1, length);
        m[0, index] = 1;

        Assert.False(m.IsZero());
    }

    [Fact]
    public void IsZero_DoubleNegativeZero_ReturnsTrue()
    {
        var m = new RowMajorMatrix<double>(2, 2);
        m[0, 0] = -0.0;
        m[1, 1] = -0.0;

        Assert.True(m.IsZero());
    }

    [Fact]
    public void IsZero_DoubleNaN_ReturnsFalse()
    {
        var m = new RowMajorMatrix<double>(1, 1);
        m[0, 0] = double.NaN;

        Assert.False(m.IsZero());
    }
}