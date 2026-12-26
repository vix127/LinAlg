using System.Numerics;
using LinAlg;

namespace LinAlg.Tests;

public class RowMajorSquareMatrixTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    public void Constructor_ValidSize_SetsPropertiesAndInitializesElementsToZero(int size)
    {
        var m = new RowMajorSquareMatrix<int>(size);

        Assert.Equal(size, m.Size);
        Assert.Equal(size, m.RowCount);
        Assert.Equal(size, m.ColumnCount);
        Assert.Equal(size * size, m.FlattenedLength);
        Assert.True(m.IsSquare);
        Assert.All(ReadValues(m), value => Assert.Equal(0, value));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(int.MinValue)]
    public void Constructor_NegativeSize_Throws(int size)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new RowMajorSquareMatrix<int>(size));
    }

    [Fact]
    public void Constructor_Overflow_Throws()
    {
        Assert.Throws<OverflowException>(() => new RowMajorSquareMatrix<int>(50000));
    }

    [Fact]
    public void Indexer_SetAndGet_ReturnsValue()
    {
        var m = new RowMajorSquareMatrix<int>(2);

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
        var m = new RowMajorSquareMatrix<int>(2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[row, column]);
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, -1)]
    [InlineData(2, 0)]
    [InlineData(0, 2)]
    public void Indexer_SetOutOfBounds_Throws(int row, int column)
    {
        var m = new RowMajorSquareMatrix<int>(2);

        Assert.Throws<IndexOutOfRangeException>(() => m[row, column] = 1);
    }

    [Fact]
    public void RowIndexer_Get_ReturnsRowElementsInOrder()
    {
        var m = CreateSquare(3,
            1, 2, 3,
            4, 5, 6,
            7, 8, 9);

        Span<int> row = m[1];

        Assert.Equal([4, 5, 6], row.ToArray());
    }

    [Fact]
    public void RowIndexer_Get_ReflectsMatrixMutation()
    {
        var m = new RowMajorSquareMatrix<int>(2);
        Span<int> row = m[0];

        m[0, 1] = 42;

        Assert.Equal(42, row[1]);
    }

    [Fact]
    public void RowIndexer_Get_WritesThroughToMatrix()
    {
        var m = new RowMajorSquareMatrix<int>(2);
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
        var m = CreateSquare(3,
            1, 1, 1,
            9, 9, 9,
            1, 1, 1);

        m[1] = [2, 3, 4];

        Assert.Equal([2, 3, 4], m[1].ToArray());
        Assert.Equal(1, m[0, 0]);
        Assert.Equal(1, m[2, 2]);
    }

    [Fact]
    public void RowIndexer_SetFromAnotherRow_CopiesValues()
    {
        var m = new RowMajorSquareMatrix<int>(2);
        m[0, 0] = 1; m[0, 1] = 2;

        m[1] = m[0];
        m[0] = [4, 5];

        Assert.Equal(4, m[0, 0]);
        Assert.Equal(1, m[1, 0]);
        Assert.Equal(2, m[1, 1]);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void RowIndexer_GetOutOfBounds_Throws(int row)
    {
        var m = new RowMajorSquareMatrix<int>(2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[row]);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void RowIndexer_SetOutOfBounds_Throws(int row)
    {
        var m = new RowMajorSquareMatrix<int>(2);

        Assert.Throws<IndexOutOfRangeException>(() => m[row] = [1, 2]);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void RowIndexer_SetWrongLength_ThrowsAndLeavesRowUnchanged(int length)
    {
        var m = new RowMajorSquareMatrix<int>(2);
        m[0, 0] = 1; m[0, 1] = 2;

        Assert.Throws<ArgumentException>(() => m[0] = new int[length]);

        Assert.Equal(1, m[0, 0]);
        Assert.Equal(2, m[0, 1]);
    }

    [Fact]
    public void IndexRowIndexer_GetFromEnd_ReturnsCorrectRow()
    {
        var m = CreateSquare(2,
            1, 2,
            3, 4);

        Assert.Equal([3, 4], m[^1].ToArray());
        Assert.Equal([1, 2], m[^2].ToArray());
    }

    [Fact]
    public void IndexRowIndexer_SetFromEnd_ReplacesCorrectRow()
    {
        var m = CreateSquare(2,
            1, 2,
            3, 4);

        m[^1] = [7, 8];

        Assert.Equal([1, 2], m[0].ToArray());
        Assert.Equal([7, 8], m[1].ToArray());
    }

    [Fact]
    public void IndexRowIndexer_InvalidIndexes_Throw()
    {
        var m = new RowMajorSquareMatrix<int>(2);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[^0]);
        Assert.Throws<IndexOutOfRangeException>(() => _ = m[^3]);
        Assert.Throws<IndexOutOfRangeException>(() => m[^0] = [1, 2]);
        Assert.Throws<IndexOutOfRangeException>(() => m[^3] = [1, 2]);
    }

    [Fact]
    public void ZeroSize_IndexersAndRowAccess_Throw()
    {
        var m = new RowMajorSquareMatrix<int>(0);

        Assert.Throws<IndexOutOfRangeException>(() => _ = m[0, 0]);
        Assert.Throws<IndexOutOfRangeException>(() => m[0, 0] = 1);
        Assert.Throws<IndexOutOfRangeException>(() => _ = m[0]);
        Assert.Throws<IndexOutOfRangeException>(() => m[0] = []);
        Assert.Empty(m.AsSpan().ToArray());
    }

    [Fact]
    public void UncheckedGetSet_WritesAndReadsValue()
    {
        var m = new RowMajorSquareMatrix<int>(2);

        m.UncheckedSet(1, 0, 99);

        Assert.Equal(99, m.UncheckedGet(1, 0));
        Assert.Equal(99, m[1, 0]);
    }

    [Fact]
    public void AsSpan_HasCorrectLengthAndReflectsMutations()
    {
        var m = new RowMajorSquareMatrix<int>(2);

        var span = m.AsSpan();

        Assert.Equal(4, span.Length);

        span[3] = 10;
        Assert.Equal(10, m[1, 1]);

        m[0, 1] = 5;
        Assert.Equal(5, span[1]);
    }

    [Fact]
    public void Transpose_SwapsElementsAndDoesNotModifyOriginal()
    {
        var m = CreateSquare(3,
            1, 2, 3,
            4, 5, 6,
            7, 8, 9);

        RowMajorSquareMatrix<int> transposed = m.Transpose();

        Assert.Equal(3, transposed.Size);
        Assert.Equal([
            1, 4, 7,
            2, 5, 8,
            3, 6, 9
        ], ReadValues(transposed));
        Assert.Equal([
            1, 2, 3,
            4, 5, 6,
            7, 8, 9
        ], ReadValues(m));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void Transpose_EmptyAndSingleElementMatrices_ReturnSquareMatrix(int size)
    {
        var m = size is 1 ? CreateSquare(1, 7) : CreateSquare(0);

        var transposed = m.Transpose();

        Assert.Equal(size, transposed.Size);
        Assert.Equal(ReadValues(m), ReadValues(transposed));
    }

    [Fact]
    public void TransposeInPlace_SwapsElements()
    {
        var m = CreateSquare(3,
            1, 2, 3,
            4, 5, 6,
            7, 8, 9);

        m.TransposeInPlace();

        Assert.Equal([
            1, 4, 7,
            2, 5, 8,
            3, 6, 9
        ], ReadValues(m));
    }

    [Fact]
    public void TransposeInPlace_EmptyMatrix_DoesNothing()
    {
        var m = new RowMajorSquareMatrix<int>(0);

        m.TransposeInPlace();

        Assert.Equal(0, m.Size);
        Assert.Empty(ReadValues(m));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(65)]
    public void TransposeInPlace_VariousSizesAndTypes_MatchesReference(int size)
    {
        VerifyTransposeInPlace<int>(size);
        VerifyTransposeInPlace<uint>(size);
        VerifyTransposeInPlace<float>(size);
        VerifyTransposeInPlace<double>(size);
        VerifyTransposeInPlace<long>(size);
        VerifyTransposeInPlace<ulong>(size);
        VerifyTransposeInPlace<short>(size);
        VerifyTransposeInPlace<decimal>(size);
    }

    [Fact]
    public void MultiplyBy_SquareMatrices_ReturnsProduct()
    {
        var a = CreateSquare(2,
            1, 2,
            3, 4);
        var b = CreateSquare(2,
            5, 6,
            7, 8);

        RowMajorSquareMatrix<int> result = a.MultiplyBy(b);

        Assert.Equal(2, result.Size);
        Assert.Equal([
            19, 22,
            43, 50
        ], ReadValues(result));
    }

    [Fact]
    public void MultiplyBy_DoesNotModifyOperands()
    {
        var a = CreateSquare(2,
            1, 2,
            3, 4);
        var b = CreateSquare(2,
            5, 6,
            7, 8);

        _ = a.MultiplyBy(b);

        Assert.Equal([1, 2, 3, 4], ReadValues(a));
        Assert.Equal([5, 6, 7, 8], ReadValues(b));
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    public void MultiplyBy_DifferentSizes_ThrowsArgumentException(int sizeA, int sizeB)
    {
        var a = new RowMajorSquareMatrix<int>(sizeA);
        var b = new RowMajorSquareMatrix<int>(sizeB);

        Assert.Throws<ArgumentException>(() => a.MultiplyBy(b));
    }

    [Fact]
    public void MultiplyBy_EmptyMatrices_ReturnsEmptyMatrix()
    {
        var a = new RowMajorSquareMatrix<int>(0);
        var b = new RowMajorSquareMatrix<int>(0);

        var result = a.MultiplyBy(b);

        Assert.Equal(0, result.Size);
    }

    [Fact]
    public void MultiplyByScalar_ScalesEveryElement()
    {
        var m = CreateSquare(2,
            1, -2,
            3, 4);

        RowMajorSquareMatrix<int> result = m.Multiply(3);

        Assert.Equal([
            3, -6,
            9, 12
        ], ReadValues(result));
        Assert.Equal([1, -2, 3, 4], ReadValues(m));
    }

    [Fact]
    public void MultiplyByScalar_EmptyMatrix_ReturnsEmptyMatrix()
    {
        var result = new RowMajorSquareMatrix<int>(0).Multiply(3);

        Assert.Equal(0, result.Size);
    }

    [Fact]
    public void ScalarOperators_MultiplyEveryElementOnEitherSide()
    {
        var m = CreateSquare(2,
            1, 2,
            3, 4);

        RowMajorSquareMatrix<int> rightScaled = m * 3;
        RowMajorSquareMatrix<int> leftScaled = 3 * m;

        Assert.Equal([3, 6, 9, 12], ReadValues(rightScaled));
        Assert.Equal([3, 6, 9, 12], ReadValues(leftScaled));
    }

    [Fact]
    public void AdditionOperator_ReturnsElementWiseSum()
    {
        var a = CreateSquare(2,
            1, 2,
            3, 4);
        var b = CreateSquare(2,
            5, 6,
            7, 8);

        RowMajorSquareMatrix<int> result = a + b;

        Assert.Equal([
            6, 8,
            10, 12
        ], ReadValues(result));
    }

    [Fact]
    public void SubtractionOperator_ReturnsElementWiseDifference()
    {
        var a = CreateSquare(2,
            10, 20,
            30, 40);
        var b = CreateSquare(2,
            1, 2,
            3, 4);

        RowMajorSquareMatrix<int> result = a - b;

        Assert.Equal([
            9, 18,
            27, 36
        ], ReadValues(result));
    }

    [Fact]
    public void MultiplyOperator_ReturnsMatrixProduct()
    {
        var a = CreateSquare(2,
            1, 2,
            3, 4);
        var b = CreateSquare(2,
            5, 6,
            7, 8);

        RowMajorSquareMatrix<int> result = a * b;

        Assert.Equal([
            19, 22,
            43, 50
        ], ReadValues(result));
    }

    [Fact]
    public void Add_ReturnsElementWiseSum()
    {
        var a = CreateSquare(2,
            1, 2,
            3, 4);
        var b = CreateSquare(2,
            5, 6,
            7, 8);

        RowMajorSquareMatrix<int> result = a.Add(b);

        Assert.Equal([6, 8, 10, 12], ReadValues(result));
        Assert.Equal([1, 2, 3, 4], ReadValues(a));
        Assert.Equal([5, 6, 7, 8], ReadValues(b));
    }

    [Fact]
    public void Add_DifferentSizes_ThrowsArgumentException()
    {
        var a = new RowMajorSquareMatrix<int>(2);
        var b = new RowMajorSquareMatrix<int>(3);

        Assert.Throws<ArgumentException>(() => a.Add(b));
    }

    [Fact]
    public void Add_EmptyMatrices_ReturnsEmptyMatrix()
    {
        var result = new RowMajorSquareMatrix<int>(0).Add(new RowMajorSquareMatrix<int>(0));

        Assert.Equal(0, result.Size);
    }

    [Fact]
    public void Subtract_ReturnsElementWiseDifference()
    {
        var a = CreateSquare(2,
            10, 20,
            30, 40);
        var b = CreateSquare(2,
            1, 2,
            3, 4);

        RowMajorSquareMatrix<int> result = a.Subtract(b);

        Assert.Equal([9, 18, 27, 36], ReadValues(result));
        Assert.Equal([10, 20, 30, 40], ReadValues(a));
        Assert.Equal([1, 2, 3, 4], ReadValues(b));
    }

    [Fact]
    public void Subtract_DifferentSizes_ThrowsArgumentException()
    {
        var a = new RowMajorSquareMatrix<int>(2);
        var b = new RowMajorSquareMatrix<int>(3);

        Assert.Throws<ArgumentException>(() => a.Subtract(b));
    }

    [Fact]
    public void Subtract_EmptyMatrices_ReturnsEmptyMatrix()
    {
        var result = new RowMajorSquareMatrix<int>(0).Subtract(new RowMajorSquareMatrix<int>(0));

        Assert.Equal(0, result.Size);
    }

    [Fact]
    public void Predicates_EmptyMatrix_MatchRowMajorMatrixConventions()
    {
        var m = new RowMajorSquareMatrix<int>(0);

        Assert.True(m.IsZero());
        Assert.True(m.IsDiagonal());
        Assert.True(m.IsIdentity());
        Assert.True(m.IsScalar());
        Assert.True(m.IsSymmetric());
        Assert.True(m.IsUpperTriangular());
        Assert.True(m.IsLowerTriangular());
        Assert.False(m.IsSingular());
        Assert.Equal(0, m.Trace());
        Assert.Equal(1, m.Determinant());
    }

    [Fact]
    public void IsZero_ReflectsAllElements()
    {
        var zero = new RowMajorSquareMatrix<int>(2);
        var nonZero = CreateSquare(2,
            0, 0,
            0, 1);

        Assert.True(zero.IsZero());
        Assert.False(nonZero.IsZero());
    }

    [Fact]
    public void IsDiagonal_ReflectsOffDiagonalElements()
    {
        var diagonal = CreateSquare(3,
            1, 0, 0,
            0, 2, 0,
            0, 0, 3);
        var nonDiagonal = CreateSquare(3,
            1, 0, 0,
            0, 2, 4,
            0, 0, 3);

        Assert.True(diagonal.IsDiagonal());
        Assert.False(nonDiagonal.IsDiagonal());
    }

    [Fact]
    public void IsIdentity_ReflectsDiagonalAndOffDiagonalElements()
    {
        var identity = CreateSquare(2,
            1, 0,
            0, 1);
        var wrongDiagonal = CreateSquare(2,
            1, 0,
            0, 2);
        var nonZeroOffDiagonal = CreateSquare(2,
            1, 3,
            0, 1);

        Assert.True(identity.IsIdentity());
        Assert.False(wrongDiagonal.IsIdentity());
        Assert.False(nonZeroOffDiagonal.IsIdentity());
        Assert.True(CreateSquare(1, 1).IsIdentity());
        Assert.False(CreateSquare(1, 2).IsIdentity());
    }

    [Fact]
    public void IsScalar_RequiresEqualDiagonalAndZeroOffDiagonalElements()
    {
        var scalar = CreateSquare(2,
            3, 0,
            0, 3);
        var unequalDiagonal = CreateSquare(2,
            3, 0,
            0, 4);
        var nonZeroOffDiagonal = CreateSquare(2,
            3, 1,
            0, 3);

        Assert.True(scalar.IsScalar());
        Assert.True(new RowMajorSquareMatrix<int>(2).IsScalar());
        Assert.False(unequalDiagonal.IsScalar());
        Assert.False(nonZeroOffDiagonal.IsScalar());
    }

    [Fact]
    public void IsSymmetric_ReflectsElementsAcrossMainDiagonal()
    {
        var symmetric = CreateSquare(3,
            1, 2, 3,
            2, 4, 5,
            3, 5, 6);
        var asymmetric = CreateSquare(3,
            1, 2, 3,
            4, 5, 6,
            7, 8, 9);

        Assert.True(symmetric.IsSymmetric());
        Assert.False(asymmetric.IsSymmetric());
    }

    [Fact]
    public void TriangularPredicates_ReflectElementsRelativeToMainDiagonal()
    {
        var upper = CreateSquare(3,
            1, 2, 3,
            0, 4, 5,
            0, 0, 6);
        var lower = CreateSquare(3,
            1, 0, 0,
            2, 3, 0,
            4, 5, 6);
        var diagonal = CreateSquare(2,
            1, 0,
            0, 2);
        var dense = CreateSquare(2,
            1, 2,
            3, 4);

        Assert.True(upper.IsUpperTriangular());
        Assert.False(upper.IsLowerTriangular());
        Assert.False(lower.IsUpperTriangular());
        Assert.True(lower.IsLowerTriangular());
        Assert.True(diagonal.IsUpperTriangular());
        Assert.True(diagonal.IsLowerTriangular());
        Assert.False(dense.IsUpperTriangular());
        Assert.False(dense.IsLowerTriangular());
    }

    [Fact]
    public void Trace_SumsMainDiagonal()
    {
        var m = CreateSquare(3,
            1, 2, 3,
            4, 5, 6,
            7, 8, 9);

        Assert.Equal(15, m.Trace());
    }

    [Fact]
    public void Determinant_ReturnsExpectedValueForSupportedSizes()
    {
        Assert.Equal(1, CreateSquare(0).Determinant());
        Assert.Equal(7, CreateSquare(1, 7).Determinant());
        Assert.Equal(-2, CreateSquare(2,
            1, 2,
            3, 4).Determinant());
        Assert.Equal(-306, CreateSquare(3,
            6, 1, 1,
            4, -2, 5,
            2, 8, 7).Determinant());
    }

    [Fact]
    public void Determinant_LargerThanThree_ThrowsNotImplementedException()
    {
        var m = new RowMajorSquareMatrix<int>(4);

        Assert.Throws<NotImplementedException>(() => m.Determinant());
    }

    [Fact]
    public void IsSingular_ReflectsDeterminant()
    {
        var singular = CreateSquare(2,
            1, 2,
            2, 4);
        var invertible = CreateSquare(2,
            1, 2,
            3, 4);

        Assert.True(singular.IsSingular());
        Assert.False(invertible.IsSingular());
        Assert.Throws<NotImplementedException>(() => new RowMajorSquareMatrix<int>(4).IsSingular());
    }

    [Fact]
    public void InterfaceShapeAndAccess_ExposeSquareMatrix()
    {
        IMatrix<int> m = CreateSquare(2,
            1, 2,
            3, 4);

        Assert.Equal(2, m.RowCount);
        Assert.Equal(2, m.ColumnCount);
        Assert.Equal(4, m.FlattenedLength);
        Assert.True(m.IsSquare);
        Assert.Equal(1, m[0, 0]);
        Assert.Equal(4, m[1, 1]);
    }

    [Fact]
    public void InterfaceTranspose_ReturnsSquareMatrix()
    {
        IMatrix<int> m = CreateSquare(2,
            1, 2,
            3, 4);

        var result = Assert.IsType<RowMajorSquareMatrix<int>>(m.Transpose());

        Assert.Equal([1, 3, 2, 4], ReadValues(result));
    }

    [Fact]
    public void InterfaceAddAndSubtract_WithRowMajorSquareMatrix_ReturnSquareMatrix()
    {
        IMatrix<int> left = CreateSquare(2,
            10, 20,
            30, 40);
        var right = CreateRowMajor(2, 2,
            1, 2,
            3, 4);

        var sum = Assert.IsType<RowMajorSquareMatrix<int>>(left.Add(right));
        var difference = Assert.IsType<RowMajorSquareMatrix<int>>(left.Subtract(right));

        Assert.Equal([11, 22, 33, 44], ReadValues(sum));
        Assert.Equal([9, 18, 27, 36], ReadValues(difference));
    }

    [Fact]
    public void InterfaceAddAndSubtract_MismatchedDimensions_ThrowArgumentException()
    {
        IMatrix<int> left = new RowMajorSquareMatrix<int>(2);
        var right = new RowMajorMatrix<int>(2, 3);

        Assert.Throws<ArgumentException>(() => left.Add(right));
        Assert.Throws<ArgumentException>(() => left.Subtract(right));
    }

    [Fact]
    public void InterfaceMultiply_WithSquareMatrix_ReturnsSquareMatrix()
    {
        IMatrix<int> left = CreateSquare(2,
            1, 2,
            3, 4);
        var right = CreateSquare(2,
            5, 6,
            7, 8);

        var result = Assert.IsType<RowMajorSquareMatrix<int>>(left.Multiply(right));

        Assert.Equal([19, 22, 43, 50], ReadValues(result));
    }

    [Fact]
    public void InterfaceMultiply_WithRowMajorMatrixOfSameSize_ReturnsSquareMatrix()
    {
        IMatrix<int> left = CreateSquare(2,
            1, 2,
            3, 4);
        var right = CreateRowMajor(2, 2,
            5, 6,
            7, 8);

        var result = Assert.IsType<RowMajorSquareMatrix<int>>(left.Multiply(right));

        Assert.Equal([19, 22, 43, 50], ReadValues(result));
    }

    [Fact]
    public void InterfaceMultiply_WithRectangularMatrix_ReturnsRowMajorProduct()
    {
        IMatrix<int> left = CreateSquare(2,
            1, 2,
            3, 4);
        var right = CreateRowMajor(2, 3,
            1, 0, 2,
            0, 1, 3);

        var result = Assert.IsType<RowMajorMatrix<int>>(left.Multiply(right));

        Assert.Equal(2, result.RowCount);
        Assert.Equal(3, result.ColumnCount);
        Assert.Equal([1, 2, 8, 3, 4, 18], ReadValues(result));
    }

    [Fact]
    public void InterfaceMultiply_WithZeroSizedOperands_ReturnsCorrectShapesAndTypes()
    {
        IMatrix<int> empty = new RowMajorSquareMatrix<int>(0);
        IMatrix<int> square = new RowMajorSquareMatrix<int>(2);
        var emptyRectangular = new RowMajorMatrix<int>(0, 3);
        var emptyColumns = new RowMajorMatrix<int>(2, 0);

        var emptyByRectangular = empty.Multiply(emptyRectangular);
        var emptyBySquare = empty.Multiply(new RowMajorSquareMatrix<int>(0));
        var squareByEmptyColumns = square.Multiply(emptyColumns);

        var rectangularResult = Assert.IsType<RowMajorMatrix<int>>(emptyByRectangular);
        Assert.Equal(0, rectangularResult.RowCount);
        Assert.Equal(3, rectangularResult.ColumnCount);

        Assert.IsType<RowMajorSquareMatrix<int>>(emptyBySquare);

        var emptyColumnsResult = Assert.IsType<RowMajorMatrix<int>>(squareByEmptyColumns);
        Assert.Equal(2, emptyColumnsResult.RowCount);
        Assert.Equal(0, emptyColumnsResult.ColumnCount);
    }

    [Fact]
    public void InterfaceMultiply_MismatchedDimensions_ThrowsArgumentException()
    {
        IMatrix<int> left = new RowMajorSquareMatrix<int>(2);
        var right = new RowMajorMatrix<int>(3, 2);

        Assert.Throws<ArgumentException>(() => left.Multiply(right));
    }

    [Fact]
    public void InterfaceScalarMultiply_ReturnsSquareMatrix()
    {
        IMatrix<int> m = CreateSquare(2,
            1, 2,
            3, 4);

        var result = Assert.IsType<RowMajorSquareMatrix<int>>(m.Multiply(3));

        Assert.Equal([3, 6, 9, 12], ReadValues(result));
    }

    [Fact]
    public void UnsupportedPublicOperations_ThrowNotImplementedException()
    {
        var m = new RowMajorSquareMatrix<int>(2);

        Assert.Throws<NotImplementedException>(() => m.IsSkewSymmetric());
        Assert.Throws<NotImplementedException>(() => m.IsInvertible());
        Assert.Throws<NotImplementedException>(() => m.IsOrthogonal());
        Assert.Throws<NotImplementedException>(() => m.IsIdempotent());
        Assert.Throws<NotImplementedException>(() => m.IsNilpotent());
        Assert.Throws<NotImplementedException>(() => m.IsInvolutory());
        Assert.Throws<NotImplementedException>(() => m.Rank());
        Assert.Throws<NotImplementedException>(() => m.Nullity());
        Assert.Throws<NotImplementedException>(() => m.Inverse());
        Assert.Throws<NotImplementedException>(() => m.Minor(0, 0));
        Assert.Throws<NotImplementedException>(() => m.Cofactor(0, 0));
        Assert.Throws<NotImplementedException>(() => m.Adjugate());
    }

    [Fact]
    public void UnsupportedInterfaceOperations_ThrowNotImplementedException()
    {
        IMatrix<int> m = new RowMajorSquareMatrix<int>(2);

        Assert.Throws<NotImplementedException>(() => m.IsSkewSymmetric());
        Assert.Throws<NotImplementedException>(() => m.IsInvertible());
        Assert.Throws<NotImplementedException>(() => m.IsOrthogonal());
        Assert.Throws<NotImplementedException>(() => m.IsIdempotent());
        Assert.Throws<NotImplementedException>(() => m.IsNilpotent());
        Assert.Throws<NotImplementedException>(() => m.IsInvolutory());
        Assert.Throws<NotImplementedException>(() => m.Rank());
        Assert.Throws<NotImplementedException>(() => m.Nullity());
        Assert.Throws<NotImplementedException>(() => m.Inverse());
        Assert.Throws<NotImplementedException>(() => m.Minor(0, 0));
        Assert.Throws<NotImplementedException>(() => m.Cofactor(0, 0));
        Assert.Throws<NotImplementedException>(() => m.Adjugate());
    }

    private static RowMajorSquareMatrix<int> CreateSquare(int size, params int[] values)
    {
        Assert.Equal(size * size, values.Length);

        var matrix = new RowMajorSquareMatrix<int>(size);

        for (int i = 0; i < values.Length; i++)
        {
            matrix[i / size, i % size] = values[i];
        }

        return matrix;
    }

    private static void VerifyTransposeInPlace<T>(int size) where T : INumberBase<T>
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
        for (int row = 0; row < size; row++)
        {
            for (int column = 0; column < size; column++)
            {
                Assert.Equal(original[column * size + row], values[row * size + column]);
            }
        }
    }

    private static RowMajorMatrix<int> CreateRowMajor(int rows, int columns, params int[] values)
    {
        Assert.Equal(rows * columns, values.Length);

        var matrix = new RowMajorMatrix<int>(rows, columns);

        for (int i = 0; i < values.Length; i++)
        {
            matrix[i / columns, i % columns] = values[i];
        }

        return matrix;
    }

    private static int[] ReadValues(IMatrix<int> matrix)
    {
        var values = new int[matrix.RowCount * matrix.ColumnCount];

        for (int row = 0; row < matrix.RowCount; row++)
        {
            for (int column = 0; column < matrix.ColumnCount; column++)
            {
                values[row * matrix.ColumnCount + column] = matrix[row, column];
            }
        }

        return values;
    }
}
